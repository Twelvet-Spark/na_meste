"""Paired report API with two synthetic sources and a temporary operator database."""
import sys
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from struct import pack
from threading import Event, Thread
from time import sleep
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from sqlalchemy import select

from app.ai.face_detector import ALIGNMENT_ID
from app.api.face_evaluation import router
from app.api.face_labels import router as labels_router
from app.database.database import immediate_session, read_snapshot
from app.database.models import (
    AttendanceRuntime, Camera, CameraProfile, Employee, EmployeeFace, FaceCollectionGroup, FaceCollectionOrigin,
    FaceCollectionReportFace, FaceCollectionSession, FaceCollectionSessionCamera, FaceModelMetadata,
)
from app.services import face_evaluation
from app.services.face_collection import _iso
from operator_test_support import Client
from test_face_collection_writer import (
    MODEL, VECTOR, capture, collection, commit_unrelated_metadata, jpeg, observed, samples, start,
)

API = "/api/face-collection"
REPORTS = f"{API}/reports"
OTHER_VECTOR = pack("<512f", 0., 1., *([0.] * 510))


class FaceEvaluationAPI(unittest.TestCase):
    def setUp(self):
        self.service, self.engine, self.root, self.settings, self.clock, self.incarnation = self.enterContext(
            collection(is_connected=lambda *_: True, face_collection_max_bytes=4 * 1024**2))
        with self.engine.connect() as db:
            db.exec_driver_sql("PRAGMA journal_mode=WAL").scalar_one()
        with immediate_session(self.engine) as db:
            db.add(Camera(id=2, name="Second camera", nvr_host="unused.example", username="test", password="test",
                          channel=2))
            db.add_all([Employee(id=1, name="Baseline owner"), Employee(id=2, name="New reference owner"),
                        Employee(id=3, name="Inactive employee", active=False)])
            db.flush()
            db.add(CameraProfile(camera_id=2, ai_enabled=True, time_tracking=False))
            self.add_face(db, 1, 1, VECTOR)
            self.add_face(db, 2, 2, OTHER_VECTOR)
        with self.engine.connect() as db:
            token = db.exec_driver_sql("SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=2").scalar_one()
        self.cameras = [dict(camera_id=1, incarnation=self.incarnation, source_revision=1),
                        dict(camera_id=2, incarnation=token, source_revision=1)]
        app = FastAPI()
        app.state.face_collection = self.service
        app.include_router(router)
        app.include_router(labels_router)
        self.client = Client(app)
        self.seq = 0

    @staticmethod
    def add_face(db, face_id, owner, embedding):
        db.add(EmployeeFace(id=face_id, employee_id=owner, embedding=embedding))
        db.flush()
        db.add(FaceModelMetadata(face_id=face_id, model_id=MODEL, alignment_id=ALIGNMENT_ID))

    def window(self, role="REFERENCE", pilot_id=None):
        return start(self.service, self.incarnation, role=role, pilot_id=pilot_id, cameras=self.cameras)

    def stop(self, window):
        self.clock.now += timedelta(seconds=1)
        self.service.stop_session(window["session_id"])

    def shot(self, *, camera=1, track=None, level=None, vector=VECTOR, camera_name=None):
        self.seq += 1
        token = self.service.capture_token(camera, 1)
        shot = capture(token, self.clock, self.seq, level=level)
        shot = replace(shot, track_id=self.seq if track is None else track,
                       camera_name=camera_name or ("Test camera" if camera == 1 else "Second camera"), vector=vector)
        self.assertTrue(self.service.submit(token, shot))
        return observed(lambda: next((row for row in samples(self.engine) if row.seq == shot.seq), None))

    def label(self, sample, decision="NON_EMPLOYEE", employee_id=None, revision=0):
        body = dict(request_id=str(uuid4()), group_id=sample.group_id, decision=decision,
                    samples=[dict(id=sample.id, label_revision=revision)])
        if employee_id is not None:
            token = read_snapshot(self.engine, lambda db: _iso(db.get(Employee, employee_id).created_at))
            body.update(employee_id=str(employee_id), employee_created_at=token)
        self.client.json("POST", f"{API}/labels", body)

    def command(self, pilot, **kwargs):
        return self.client.json("POST", REPORTS, {"request_id": str(uuid4()), "pilot_id": pilot}, **kwargs)

    def reports(self, report=None):
        return self.client.json("GET", f"{REPORTS}/{report['id']}" if report else REPORTS)

    def add_origin(self, db, face_id, pilot, sample):
        self.add_face(db, face_id, 2, VECTOR)
        db.add(FaceCollectionOrigin(face_id=face_id, employee_id=2, origin_key=str(uuid4()), pilot_id=pilot,
                                    source_sample_id=sample.id,
                                    source_track_id=db.get(FaceCollectionGroup, sample.group_id).track_key_id,
                                    crop_sha256=sample.crop_sha256, camera_name=sample.camera_name))
        db.get(AttendanceRuntime, 1).gallery_revision += 1

    def prepare(self):
        ref = self.window()
        reference = self.shot(track=100)
        self.label(reference, "EMPLOYEE", 2)
        self.stop(ref)
        evaluation = self.window("EVALUATION", ref["pilot_id"])
        return ref["pilot_id"], reference, evaluation

    def test_same_faces_two_cameras_and_only_this_pilots_promotions(self):
        foreign = self.window()
        foreign_ref = self.shot()
        self.label(foreign_ref, "EMPLOYEE", 2)
        self.stop(foreign)
        pilot, reference, window = self.prepare()
        a = self.shot(level=80)
        self.label(a, "EMPLOYEE", 1)
        duplicate = self.shot(camera=2, level=80)
        self.label(duplicate, "EMPLOYEE", 1)
        b = self.shot(camera=2, level=81)
        self.label(b)
        skipped = self.shot(camera=2)
        self.label(skipped, "SKIPPED")
        self.shot()
        self.stop(window)
        with immediate_session(self.engine) as db:
            self.add_origin(db, 3, pilot, reference)
            self.add_origin(db, 4, foreign["pilot_id"], foreign_ref)
            self.add_face(db, 5, 1, VECTOR)  # Unrelated live gallery change.
        report = self.command(pilot, status=201)
        first, second = (camera["incarnation"] for camera in self.cameras)
        self.assertEqual(report["camera_names"], {first: "Test camera", second: "Second camera"})
        site, cameras = report["aggregate"]["site"], report["aggregate"]["cameras"]
        self.assertEqual((site["employee_attempts"], site["outsider_attempts"], site["distinct_employees"]), (1, 1, 1))
        self.assertEqual(cameras[first]["employee_attempts"], 1)
        self.assertEqual(cameras[second]["outsider_attempts"], 1)
        self.assertEqual(cameras[second]["exclusions"]["duplicate_evaluation"], 1)
        self.assertEqual(site["exclusions"]["unlabeled_or_skipped"], 2)
        for row in site["thresholds"]:
            self.assertEqual((row["g0"]["employee_correct"], row["g0"]["outsider_false_accept"]), (1, 1))
            self.assertEqual((row["g1"]["employee_no_decision"], row["g1"]["outsider_rejected"]), (1, 1))
        memberships = read_snapshot(self.engine, lambda db: set(db.execute(select(
            FaceCollectionReportFace.gallery, FaceCollectionReportFace.face_id))))
        self.assertEqual(memberships, {("G0", 1), ("G0", 2), ("G1", 1), ("G1", 2), ("G1", 3)})
        for secret in (a.id, str(a.material_key), "Baseline owner", "New reference owner", "embedding", "best_score"):
            self.assertNotIn(secret, str(report))
        repeated = self.command(pilot, status=201)
        self.assertEqual(repeated["input_sha256"], report["input_sha256"])
        self.assertEqual(repeated["aggregate"], report["aggregate"])

    def test_active_windows_and_missing_roles_are_not_reportable_but_empty_stopped_pair_is(self):
        window = self.window()
        self.command(window["pilot_id"], status=409)
        self.stop(window)
        self.command(window["pilot_id"], status=409)
        eval_window = self.window("EVALUATION", window["pilot_id"])
        self.command(window["pilot_id"], status=409)
        self.stop(eval_window)
        report = self.command(window["pilot_id"], status=201)
        site = report["aggregate"]["site"]
        self.assertEqual((site["employee_attempts"], site["outsider_attempts"]), (0, 0))
        self.assertEqual(set(report["aggregate"]["cameras"]), {camera["incarnation"] for camera in self.cameras})
        self.assertTrue(report["reproducible"])

    def test_broken_and_missing_material_counts_as_excluded_without_rescuing_from_top1(self):
        pilot, _, window = self.prepare()
        broken, missing = self.shot(), self.shot()
        for sample in (broken, missing):
            self.label(sample)
        self.stop(window)
        file = next(self.root.rglob(f"nmcrop-{broken.material_key}.fcm"))
        contents = file.read_bytes()
        file.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
        self.assertTrue(self.service.material.delete(missing.material_key))
        report = self.command(pilot, status=201)
        self.assertEqual(report["aggregate"]["site"]["exclusions"]["damaged_or_incompatible"], 2)
        self.assertEqual(report["aggregate"]["site"]["outsider_attempts"], 0)
        self.assertFalse(report["reproducible"])

    def test_storage_ownership_outage_cannot_publish_a_partial_aggregate_or_receipt(self):
        pilot, _, window = self.prepare()
        self.label(self.shot())
        self.stop(window)
        marker, = self.settings.face_collection_root.glob("nmcrop-owner-v1-*")
        marker.rmdir()
        command = {"request_id": str(uuid4()), "pilot_id": pilot}
        failed = self.client.json("POST", REPORTS, command, status=503)
        self.assertEqual(failed["detail"]["code"], "REPORT_MATERIAL_UNAVAILABLE")
        self.assertEqual(self.reports(), [])
        marker.mkdir()
        report = self.client.json("POST", REPORTS, command, status=201)
        self.assertEqual(report["aggregate"]["site"]["outsider_attempts"], 1)

    def test_initially_missing_material_does_not_hide_a_later_change_in_usable_material(self):
        pilot, _, window = self.prepare()
        missing, usable = self.shot(), self.shot()
        for sample in (missing, usable):
            self.label(sample)
        self.stop(window)
        self.assertTrue(self.service.material.delete(missing.material_key))
        report = self.command(pilot, status=201)
        self.assertTrue(self.reports(report)["is_current"])
        self.assertFalse(report["reproducible"])
        self.assertTrue(self.service.material.delete(usable.material_key))
        self.assertFalse(self.reports(report)["is_current"])

    def test_reports_do_not_block_the_capture_storage_lease_during_material_reads(self):
        pilot, _, window = self.prepare()
        self.label(self.shot())
        self.stop(window)
        original = self.service.material.read

        def read(*args, **kwargs):
            leased = Event()

            def take_lease():
                with self.service.storage_guard():
                    leased.set()

            worker = Thread(target=take_lease)
            worker.start()
            try:
                self.assertTrue(leased.wait(1), "report held the capture storage lease across I/O")
            finally:
                worker.join(timeout=1)
            return original(*args, **kwargs)

        with patch.object(self.service.material, "read", side_effect=read):
            report = self.command(pilot, status=201)
            self.assertTrue(self.reports(report)["is_current"])

    def test_write_after_validation_snapshot_cannot_publish_stale_labels(self):
        pilot, _, window = self.prepare()
        sample = self.shot()
        self.label(sample)
        self.stop(window)
        verify = face_evaluation._same_material

        def concurrent(*args, **kwargs):
            self.label(sample, "SKIPPED", revision=1)
            return verify(*args, **kwargs)

        with patch.object(face_evaluation, "_same_material", side_effect=concurrent):
            conflict = self.command(pilot, status=409)
        self.assertEqual(conflict["detail"]["code"], "REPORT_INPUTS_CHANGED")
        self.assertEqual(self.reports(), [])

    def test_inputs_changed_after_material_verification_still_conflict(self):
        pilot, _, window = self.prepare()
        sample = self.shot()
        self.label(sample)
        self.stop(window)
        verify = face_evaluation._same_material

        def verify_then_change(*args, **kwargs):
            result = verify(*args, **kwargs)
            self.label(sample, "SKIPPED", revision=1)
            return result

        with patch.object(face_evaluation, "_same_material", side_effect=verify_then_change):
            conflict = self.command(pilot, status=409)
        self.assertEqual(conflict["detail"]["code"], "REPORT_INPUTS_CHANGED")
        self.assertEqual(self.reports(), [])

    def test_unrelated_commits_during_material_reads_do_not_fail_report_creation(self):
        pilot, _, window = self.prepare()
        for level in (80, 81, 82):
            self.label(self.shot(level=level))
        self.stop(window)
        original = self.service.material.read
        done, commits, errors = Event(), [], []

        def commit_unrelated():
            while not done.is_set():
                try:
                    with self.engine.begin() as connection:
                        connection.exec_driver_sql("UPDATE cameras SET name=? WHERE id=2",
                                                   (f"Second camera {len(commits)}",))
                    commits.append(1)
                except Exception as exc:  # Reported on the test thread after the join.
                    errors.append(exc)
                    return
                sleep(.002)

        def slow_read(*args, **kwargs):
            sleep(.02)
            return original(*args, **kwargs)

        writer = Thread(target=commit_unrelated)
        writer.start()
        try:
            with patch.object(self.service.material, "read", side_effect=slow_read):
                report = self.command(pilot, status=201)
        finally:
            done.set()
            writer.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertGreater(len(commits), 5, "the background writer never overlapped the report")
        self.assertEqual(report["aggregate"]["site"]["outsider_attempts"], 3)
        self.assertTrue(self.reports(report)["is_current"])

    def test_material_reads_never_hold_the_sqlite_writer_lock(self):
        pilot, _, window = self.prepare()
        self.label(self.shot())
        self.stop(window)
        original = self.service.material.read
        blocked = []

        def read(*args, **kwargs):
            try:  # Zero busy timeout: this fails if the report owns a write transaction.
                commit_unrelated_metadata(self.engine, "UPDATE cameras SET name='Probe' WHERE id=2")
            except Exception as exc:
                blocked.append(exc)
            return original(*args, **kwargs)

        with patch.object(self.service.material, "read", side_effect=read):
            report = self.command(pilot, status=201)
            self.assertTrue(self.reports(report)["is_current"])
        self.assertEqual(blocked, [])

    def test_expiration_and_label_revision_leave_immutable_history_and_replay(self):
        pilot, _, window = self.prepare()
        sample = self.shot()
        self.label(sample)
        self.stop(window)
        command = {"request_id": str(uuid4()), "pilot_id": pilot}
        first = self.client.json("POST", REPORTS, command, status=201)
        self.assertTrue(first["is_current"])
        self.assertTrue(first["reproducible"])
        self.assertEqual(self.client.json("POST", REPORTS, command, status=201)["id"], first["id"])
        self.client.json("POST", REPORTS, {**command, "pilot_id": str(uuid4())}, status=409)
        self.label(sample, "SKIPPED", revision=1)
        revised = self.reports(first)
        self.assertFalse(revised["is_current"])
        self.assertFalse(revised["reproducible"])
        self.assertEqual(revised["aggregate"], first["aggregate"])
        second = self.command(pilot, status=201)
        self.service.close()
        self.clock.now += timedelta(days=31)
        expired = self.reports(second)
        self.assertFalse(expired["reproducible"])
        self.assertFalse(expired["is_current"])
        self.assertEqual({row["id"] for row in self.client.json("GET", f"{REPORTS}?pilot_id={pilot}")},
                         {first["id"], second["id"]})
        self.assertEqual(self.reports(), [
            {key: row[key] for key in ("id", "pilot_id", "created_at")} for row in
            sorted((first, second), key=lambda row: (row["created_at"], row["id"]), reverse=True)
        ])
        self.assertEqual(self.client.json("POST", REPORTS, command, status=201)["id"], first["id"])

    def test_expired_labeled_face_is_excluded_before_maintenance_purges_it(self):
        pilot, _, window = self.prepare()
        sample = self.shot()
        self.label(sample)
        self.stop(window)
        self.service.close()
        self.clock.now = sample.captured_at + timedelta(days=self.settings.face_collection_labeled_days)
        report = self.command(pilot, status=201)
        self.assertEqual(report["aggregate"]["site"]["exclusions"]["damaged_or_incompatible"], 1)
        self.assertEqual(report["aggregate"]["site"]["outsider_attempts"], 0)
        self.assertFalse(report["reproducible"])

    def test_reference_track_crosses_session_boundary_and_reference_crop_crosses_cameras(self):
        evaluation = self.window("EVALUATION")
        continued_track = self.shot(track=200)
        same_crop_other_camera = self.shot(camera=2, track=201, level=100)
        different_track_other_camera = self.shot(camera=2, track=200)
        for sample in (continued_track, same_crop_other_camera, different_track_other_camera):
            self.label(sample)
        self.stop(evaluation)
        ref = self.window(pilot_id=evaluation["pilot_id"])
        self.shot(track=200, level=100)
        self.stop(ref)
        site = self.command(evaluation["pilot_id"], status=201)["aggregate"]["site"]
        self.assertEqual(site["exclusions"]["reference_overlap"], 2)
        self.assertEqual((site["outsider_attempts"], site["distinct_tracks"]), (1, 1))

    def test_unlabeled_overlap_track_taints_its_exact_duplicates_across_cameras(self):
        evaluation = self.window("EVALUATION")
        self.shot(track=200, level=80)
        self.label(self.shot(camera=2, level=80))
        self.stop(evaluation)
        ref = self.window(pilot_id=evaluation["pilot_id"])
        self.shot(track=200, level=100)
        self.stop(ref)
        site = self.command(evaluation["pilot_id"], status=201)["aggregate"]["site"]
        self.assertEqual(site["exclusions"]["reference_overlap"], 2)
        self.assertEqual(site["outsider_attempts"], 0)

    def test_g0_thumbnail_pixels_cover_ordinary_and_imported_camera_faces(self):
        with immediate_session(self.engine) as db:
            db.get(EmployeeFace, 1).thumbnail = jpeg(80)
            db.get(EmployeeFace, 2).thumbnail = jpeg(81)
            db.add(FaceCollectionOrigin(face_id=2, employee_id=2, origin_key=str(uuid4())))
        pilot, _, evaluation = self.prepare()
        for level in (80, 81):
            self.label(self.shot(level=level))
        self.stop(evaluation)
        site = self.command(pilot, status=201)["aggregate"]["site"]
        self.assertEqual(site["exclusions"]["reference_overlap"], 2)
        self.assertEqual(site["outsider_attempts"], 0)

    def test_conflicting_labels_exclude_every_exact_copy_instead_of_picking_a_winner(self):
        pilot, _, evaluation = self.prepare()
        self.label(self.shot(level=80), "EMPLOYEE", 1)
        self.label(self.shot(camera=2, level=80))
        self.shot(level=80)
        self.label(self.shot(level=81))
        self.stop(evaluation)
        aggregate = self.command(pilot, status=201)["aggregate"]
        self.assertEqual(aggregate["site"]["exclusions"]["conflicting_labels"], 3)
        self.assertEqual(aggregate["cameras"][self.incarnation]["exclusions"]["conflicting_labels"], 2)
        self.assertEqual(aggregate["site"]["employee_attempts"], 0)
        self.assertEqual(aggregate["site"]["outsider_attempts"], 1)

    def test_reused_numeric_camera_id_has_two_independent_historical_scopes(self):
        pilot, _, original = self.prepare()
        self.label(self.shot())
        self.stop(original)
        with immediate_session(self.engine) as db:
            db.delete(db.get(Camera, 1))
            db.flush()
            db.add(Camera(id=1, name="Replacement", nvr_host="unused.example", username="test", password="test",
                          channel=1))
            db.flush()
            db.add(CameraProfile(camera_id=1, ai_enabled=True, time_tracking=False))
            replacement = db.connection().exec_driver_sql(
                "SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=1").scalar_one()
        self.cameras[0]["incarnation"] = replacement
        later = self.window("EVALUATION", pilot)
        self.label(self.shot(camera_name="Replacement"))
        self.stop(later)
        report = self.command(pilot, status=201)
        self.assertEqual(report["camera_names"][self.incarnation], "Test camera")
        self.assertEqual(report["camera_names"][replacement], "Replacement")
        for key in (self.incarnation, replacement):
            self.assertEqual(report["aggregate"]["cameras"][key]["outsider_attempts"], 1)

    def test_capture_on_actual_camera_cutoff_is_excluded(self):
        pilot, _, window = self.prepare()
        sample = self.shot(camera=2)
        self.label(sample)
        with immediate_session(self.engine) as db:
            camera = db.get(FaceCollectionSessionCamera, (window["session_id"], 2))
            camera.released_at, camera.release_reason = sample.captured_at, "SOURCE_CHANGED"
        self.stop(window)
        report = self.command(pilot, status=201)
        scope = report["aggregate"]["cameras"][self.cameras[1]["incarnation"]]
        self.assertEqual(scope["exclusions"]["damaged_or_incompatible"], 1)
        self.assertEqual(scope["outsider_attempts"], 0)

    def test_overlapping_window_rows_do_not_produce_a_comparison(self):
        pilot, _, evaluation = self.prepare()
        self.stop(evaluation)
        with immediate_session(self.engine) as db:
            window = db.get(FaceCollectionSession, evaluation["session_id"])
            db.add(FaceCollectionSession(id=str(uuid4()), pilot_id=pilot, role="REFERENCE", state="STOPPED",
                                         start_utc=window.start_utc, end_utc=window.end_utc,
                                         stopped_at=window.stopped_at, stop_reason="OPERATOR_STOP"))
        conflict = self.command(pilot, status=409)
        self.assertEqual(conflict["detail"]["code"], "PILOT_WINDOW_CONFLICT")

    def test_missing_material_after_calculation_changes_flags_not_counts(self):
        pilot, _, window = self.prepare()
        sample = self.shot()
        self.label(sample)
        self.stop(window)
        report = self.command(pilot, status=201)
        self.assertEqual(report["aggregate"]["site"]["outsider_attempts"], 1)
        self.assertTrue(self.service.material.delete(sample.material_key))
        historical = self.reports(report)
        self.assertFalse(historical["reproducible"])
        self.assertFalse(historical["is_current"])
        self.assertEqual(historical["aggregate"], report["aggregate"])

    def test_label_for_employee_outside_frozen_owners_does_not_count_as_an_outsider(self):
        pilot, _, window = self.prepare()
        sample = self.shot()
        self.stop(window)
        with immediate_session(self.engine) as db:
            db.get(Employee, 3).active = True
        self.label(sample, "EMPLOYEE", 3)
        with immediate_session(self.engine) as db:
            db.get(Employee, 3).active = False
        site = self.command(pilot, status=201)["aggregate"]["site"]
        self.assertEqual(site["exclusions"]["employee_outside"], 1)
        self.assertEqual((site["employee_attempts"], site["outsider_attempts"]), (0, 0))

    def test_owner_incarnation_change_invalidates_baseline_even_without_any_of_their_faces(self):
        with immediate_session(self.engine) as db:
            db.add(Employee(id=4, name="Owner without a face", created_at=self.clock()))
        pilot, _, window = self.prepare()
        self.stop(window)
        with immediate_session(self.engine) as db:
            db.delete(db.get(Employee, 4))
            db.flush()
            db.add(Employee(id=4, name="Different owner", created_at=self.clock()))
        self.assertEqual(self.command(pilot, status=409)["detail"]["code"], "BASELINE_CHANGED")

    def test_baseline_alignment_must_match_even_when_the_vector_is_unchanged(self):
        pilot, _, window = self.prepare()
        self.stop(window)
        with immediate_session(self.engine) as db:
            db.get(FaceModelMetadata, 1).alignment_id = "other-alignment"
        self.assertEqual(self.command(pilot, status=409)["detail"]["code"], "BASELINE_CHANGED")

    def test_baseline_drift_fails_closed_and_revocation_keeps_old_aggregates(self):
        pilot, reference, window = self.prepare()
        self.stop(window)
        with immediate_session(self.engine) as db:
            self.add_origin(db, 3, pilot, reference)
        report = self.command(pilot, status=201)
        with immediate_session(self.engine) as db:
            db.delete(db.get(FaceCollectionOrigin, 3))
            db.flush()
            db.delete(db.get(EmployeeFace, 3))
        revoked = self.reports(report)
        self.assertFalse(revoked["is_current"])
        self.assertFalse(revoked["reproducible"])
        self.assertEqual(revoked["aggregate"], report["aggregate"])
        with immediate_session(self.engine) as db:
            db.get(EmployeeFace, 1).embedding = OTHER_VECTOR
        self.command(pilot, status=409)

    def test_label_change_during_scoring_cannot_commit_stale_inputs(self):
        pilot, _, window = self.prepare()
        sample = self.shot()
        self.label(sample)
        self.stop(window)
        score = face_evaluation.score_paired

        def concurrent(*args, **kwargs):
            self.label(sample, "SKIPPED", revision=1)
            return score(*args, **kwargs)

        with patch.object(face_evaluation, "score_paired", side_effect=concurrent):
            self.command(pilot, status=409)
        self.assertEqual(self.reports(), [])
        self.assertEqual(self.command(pilot, status=201)["aggregate"]["site"]["exclusions"]["unlabeled_or_skipped"], 1)

    def test_material_removed_during_scoring_cannot_commit_stale_inputs(self):
        pilot, _, window = self.prepare()
        sample = self.shot()
        self.label(sample)
        self.stop(window)
        score = face_evaluation.score_paired

        def concurrent(*args, **kwargs):
            self.assertTrue(self.service.material.delete(sample.material_key))
            return score(*args, **kwargs)

        with patch.object(face_evaluation, "score_paired", side_effect=concurrent):
            conflict = self.command(pilot, status=409)
        self.assertEqual(conflict["detail"]["code"], "REPORT_INPUTS_CHANGED")
        self.assertEqual(self.reports(), [])

    def test_new_window_and_new_promotion_make_existing_report_stale_not_unreproducible(self):
        pilot, reference, window = self.prepare()
        self.stop(window)
        original = self.command(pilot, status=201)
        extra = self.window("EVALUATION", pilot)
        self.stop(extra)
        changed = self.reports(original)
        self.assertFalse(changed["is_current"])
        self.assertTrue(changed["reproducible"])
        second = self.command(pilot, status=201)
        with immediate_session(self.engine) as db:
            self.add_origin(db, 3, pilot, reference)
        changed = self.reports(second)
        self.assertFalse(changed["is_current"])
        self.assertTrue(changed["reproducible"])

    def test_operator_guard_cannot_be_bypassed_by_replay(self):
        pilot, _, window = self.prepare()
        self.stop(window)
        command = {"request_id": str(uuid4()), "pilot_id": pilot}
        self.client.json("POST", REPORTS, command, status=201)
        self.client.json("POST", REPORTS, command, status=403, operator=False)
        self.client.json("POST", REPORTS, {**command, "threshold": 0.7}, status=422)


if __name__ == "__main__":
    unittest.main(verbosity=2)
