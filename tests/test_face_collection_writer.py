"""Collection writer contracts with a temporary DB, local synthetic crops and no cameras."""
import sys
import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from struct import pack
from threading import Event, Thread
from types import SimpleNamespace
from time import monotonic, sleep
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from fastapi import FastAPI
from sqlalchemy import event, select
from sqlalchemy.exc import SQLAlchemyError

from app.api.face_collection import router as collection_router
from app.database.attendance_schema import initialize_attendance_schema
from app.database.database import immediate_session, read_snapshot
from app.database.face_collection_schema import ROOT_BOUND_ID
from app.database.models import (
    Camera, CameraProfile, Employee, EmployeeFace, FaceCollectionGroup, FaceCollectionOrigin,
    FaceCollectionReport, FaceCollectionReportInput, FaceCollectionRequest, FaceCollectionSample,
    FaceCollectionSessionCamera,
)
from app.services import face_collection
from app.services.face_collection import CaptureSample, FaceCollection, FaceCollectionError
from app.services.face_evaluation import create_report
from app.services.face_labels import save_labels
from app.services.face_material import MaterialUnavailable, _Root
from operator_test_support import Client
from test_operator_storage import database

MODEL = "a" * 64
VECTOR = pack("<512f", 1.0, *([0.0] * 511))


class Clock:
    now = datetime(2026, 12, 3, 10)

    def __call__(self):
        return self.now


def jpeg(level):
    ok, encoded = cv2.imencode(".jpg", np.full((112, 112, 3), level, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


@contextmanager
def collection(*, is_connected=None, **config):
    with database() as (engine, root):
        initialize_attendance_schema(engine)
        with immediate_session(engine) as db:
            db.add(Camera(id=1, name="Test camera", nvr_host="unused.example", username="test",
                          password="test", channel=1))
            db.flush()
            db.add(CameraProfile(camera_id=1, ai_enabled=True, time_tracking=False))
        with engine.connect() as conn:
            incarnation = conn.exec_driver_sql(
                "SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=1").scalar_one()
        defaults = dict(
            ai_enabled=True, face_collection_enabled=True, face_collection_root=root / "material",
            face_collection_max_bytes=1024**2, face_collection_min_free_bytes=0, face_collection_top_n=3,
            face_collection_unlabeled_days=7, face_collection_labeled_days=30, live_face_min_size=48,
            live_face_margin=.1, min_recognition_confidence=.60, min_confirmations=3,
            face_recognition_retry_interval=.5, live_face_window=2., live_face_recheck_interval=2.,
        )
        settings = SimpleNamespace(**(defaults | config))
        clock = Clock()
        service = FaceCollection(engine, settings, clock=clock, is_connected=is_connected)
        service.startup()
        try:
            yield service, engine, root, settings, clock, incarnation
        finally:
            service.close()


def start(service, incarnation, **overrides):
    payload = dict(request_id=str(uuid4()), duration_minutes=1, role="REFERENCE", pilot_id=None,
                   cameras=[dict(camera_id=1, incarnation=incarnation, source_revision=1)])
    payload.update(overrides)
    return service.start_session(payload, MODEL)


def capture(token, clock, seq, *, width=60, level=None):
    return CaptureSample(captured_at=clock(), stream_id="test-stream", tracking_generation="test-generation",
                         camera_name="Test camera",
                         track_id=1, seq=seq, native_width=width, native_height=100, sharpness=40.0,
                         det_score=0.99, selection_reason="NO_CANDIDATE", model_id=token.model_id,
                         alignment_id=token.alignment_id, gallery_revision=token.gallery_revision,
                         jpeg=jpeg(32 + seq if level is None else level), vector=VECTOR)


def observed(assertion):
    deadline = monotonic() + 2
    while True:
        result = assertion()
        if result:
            return result
        if monotonic() >= deadline:
            raise AssertionError("writer did not reach the expected visible state")
        sleep(0.01)


def samples(engine):
    return read_snapshot(engine, lambda db: db.scalars(
        select(FaceCollectionSample).order_by(FaceCollectionSample.seq)).all())


def commit_unrelated_metadata(engine, statement):
    # An independent writer may not wait behind disk I/O.
    with engine.connect() as connection:
        previous = connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one()
        try:
            connection.exec_driver_sql("PRAGMA busy_timeout=0")
            connection.exec_driver_sql(statement)
            connection.commit()
        finally:
            connection.rollback()
            connection.exec_driver_sql(f"PRAGMA busy_timeout={previous}")


def test_attendance_database_remains_writable_during_reconcile():
    with collection() as (service, engine, _root, settings, clock, _incarnation):
        service.close()
        restarted = FaceCollection(engine, settings, clock=clock)
        original_reconcile = restarted.material.reconcile

        def reconcile_with_concurrent_commit(references):
            commit_unrelated_metadata(engine, "UPDATE cameras SET name='New catalog name' WHERE id=1")
            return original_reconcile(references)

        restarted.material.reconcile = reconcile_with_concurrent_commit
        try:
            restarted.startup()
            assert read_snapshot(engine, lambda db: db.get(Camera, 1).name) == "New catalog name"
        finally:
            restarted.close()


def test_source_can_change_during_put_and_new_file_is_not_committed():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        original_put = service.material.put

        def put_with_concurrent_commit(*args):
            commit_unrelated_metadata(engine, "UPDATE camera_profiles SET source_revision=2 WHERE camera_id=1")
            return original_put(*args)

        service.material.put = put_with_concurrent_commit
        assert service.submit(token, capture(token, clock, 1))
        observed(lambda: service.list_sessions()[0]["losses"].get("SOURCE_CHANGED"))
        assert not samples(engine)
        assert service.material.used_bytes == 0


def test_disconnect_during_sample_insert_discards_published_file():
    online = True
    with collection(is_connected=lambda _camera, _revision: online) as (
        service, engine, _root, _settings, clock, incarnation,
    ):
        start(service, incarnation)
        token = service.capture_token(1, 1)

        def disconnect_after_insert(_connection, _cursor, statement, _params, _context, _many):
            nonlocal online
            if statement.startswith("INSERT INTO face_collection_samples "):
                online = False

        event.listen(engine, "after_cursor_execute", disconnect_after_insert)
        try:
            assert service.submit(token, capture(token, clock, 1))
            observed(lambda: service.list_sessions()[0]["losses"].get("CAMERA_OFFLINE"))
            assert not samples(engine)
            assert service.material.used_bytes == 0
        finally:
            event.remove(engine, "after_cursor_execute", disconnect_after_insert)


def test_failed_stop_stays_paused_and_retry_keeps_first_operator_cutoff():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        session_id = start(service, incarnation)["session_id"]
        token = service.capture_token(1, 1)
        sample = capture(token, clock, 1)
        clock.now += timedelta(seconds=10)
        with engine.begin() as connection:
            connection.exec_driver_sql("CREATE TRIGGER block_stop BEFORE UPDATE OF state ON face_collection_sessions "
                                       "WHEN NEW.state='STOPPED' "
                                       "BEGIN SELECT RAISE(ABORT, 'stop write unavailable'); END")
        try:
            service.stop_session(session_id)
        except FaceCollectionError as error:
            assert error.code == "STOP_PENDING" and error.status_code == 503
        else:
            raise AssertionError("failed DB stop was acknowledged")
        assert service.capture_token(1, 1) is None and not service.submit(token, sample)
        row, = service.list_sessions()
        assert (row["state"], row["reason"]) == ("PAUSED", "STOP_PENDING")
        assert not samples(engine)
        expected = clock.now
        clock.now += timedelta(minutes=1)
        with engine.begin() as connection:
            connection.exec_driver_sql("DROP TRIGGER block_stop")
        with service.storage_guard():
            service._maintain()
        saved, = service.list_sessions()
        assert saved["state"] == "STOPPED"
        assert datetime.fromisoformat(saved["stopped_at"]).replace(tzinfo=None) == expected


def test_shutdown_persists_both_pending_operator_stops_at_original_cutoffs():
    # Keep the ordinary retry out of this scenario: shutdown must resolve both.
    with patch.object(face_collection, "_MAINTENANCE_SECONDS", 60), collection() as (
        service, engine, _root, _settings, clock, incarnation,
    ):
        with immediate_session(engine) as db:
            db.add(Camera(id=2, name="Second camera", nvr_host="unused.example", username="test",
                          password="test", channel=2))
            db.flush()
            db.add(CameraProfile(camera_id=2, ai_enabled=True, time_tracking=False))
        with engine.begin() as connection:
            incarnation2 = connection.exec_driver_sql(
                "SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=2").scalar_one()
            connection.exec_driver_sql("CREATE TRIGGER block_stop BEFORE UPDATE OF state ON face_collection_sessions "
                                       "WHEN NEW.state='STOPPED' "
                                       "BEGIN SELECT RAISE(ABORT, 'stop write unavailable'); END")
        first = start(service, incarnation)["session_id"]
        second = start(service, incarnation, cameras=[
            dict(camera_id=2, incarnation=incarnation2, source_revision=1),
        ])["session_id"]
        cutoffs = {}
        for session_id in (first, second):
            clock.now += timedelta(seconds=10)
            cutoffs[session_id] = clock.now
            try:
                service.stop_session(session_id)
            except FaceCollectionError as error:
                assert error.code == "STOP_PENDING"
            else:
                raise AssertionError("failed DB stop was acknowledged")
        with engine.begin() as connection:
            connection.exec_driver_sql("DROP TRIGGER block_stop")
        clock.now += timedelta(minutes=1)
        service.close()
        for row in service.list_sessions():
            assert (row["state"], row["reason"]) == ("STOPPED", "OPERATOR_STOP")
            assert datetime.fromisoformat(row["stopped_at"]).replace(tzinfo=None) == cutoffs[row["session_id"]]


def test_wrong_database_cannot_reconcile_or_claim_material_root():
    with collection() as (service, engine, root, settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        sample, = observed(lambda: samples(engine))
        service.close()
        with database() as (other, _):
            initialize_attendance_schema(other)
            foreign = FaceCollection(other, settings, clock=clock)
            try:
                foreign.startup()
            except MaterialUnavailable:
                pass
            else:
                raise AssertionError("another database opened an owned material root")
            finally:
                foreign.close()
        assert service.material.read_jpeg(sample.material_key) == jpeg(33)
        wrong = SimpleNamespace(**(vars(settings) | {"face_collection_root": root / "empty-other-root"}))
        displaced = FaceCollection(engine, wrong, clock=clock)
        try:
            displaced.startup()
        except MaterialUnavailable:
            pass
        else:
            raise AssertionError("an empty replacement root changed existing database references")
        finally:
            displaced.close()
        assert [row.id for row in samples(engine)] == [sample.id]
        assert service.material.read_jpeg(sample.material_key) == jpeg(33)


def test_bootstrap_retries_if_marker_was_written_but_confirmation_did_not_commit():
    with collection() as (_ready, _engine, root, settings, clock, _incarnation):
        settings = SimpleNamespace(**(vars(settings) | {"face_collection_root": root / "bootstrap"}))
        with database() as (engine, _):
            initialize_attendance_schema(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql(
                    "CREATE TRIGGER interrupt_binding BEFORE INSERT ON face_collection_requests "
                    f"WHEN NEW.id = '{ROOT_BOUND_ID}' BEGIN SELECT RAISE(ABORT, 'interrupt first start'); END",
                )
            interrupted = FaceCollection(engine, settings, clock=clock)
            try:
                interrupted.startup()
            except SQLAlchemyError:
                pass
            else:
                raise AssertionError("started without durably confirming the root marker")
            finally:
                interrupted.close()
            with engine.begin() as connection:
                connection.exec_driver_sql("DROP TRIGGER interrupt_binding")
            recovered = FaceCollection(engine, settings, clock=clock)
            try:
                recovered.startup()
                assert recovered.material.used_bytes == 0
            finally:
                recovered.close()


def test_maintenance_processes_one_expiry_batch_and_preserves_next_batch():
    with collection(face_collection_unlabeled_days=1) as (service, engine, _root, _settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        for seq in (1, 2, 3):
            assert service.submit(token, capture(token, clock, seq))
        observed(lambda: len(samples(engine)) == 3)
        with service.storage_guard(), patch.object(face_collection, "_CLEANUP_BATCH", 2):
            clock.now += timedelta(days=1)
            service._maintain()
            remaining, = samples(engine)
            assert service.material.used_bytes == remaining.material_bytes
            service._maintain()
            assert not samples(engine)
            assert service.material.used_bytes == 0


def test_loss_cache_eviction_distinguishes_unknown_from_partial_counts():
    with collection() as (service, _engine, _root, _settings, clock, incarnation):
        with patch.object(face_collection, "_LOSS_SESSIONS", 1):
            first = start(service, incarnation)
            token = service.capture_token(1, 1)
            service.stop_session(first["session_id"])
            second = start(service, incarnation)
            rows = {row["session_id"]: row for row in service.list_sessions()}
            assert rows[first["session_id"]]["losses_status"] == "UNKNOWN"
            assert rows[first["session_id"]]["losses"] is None
            assert rows[second["session_id"]]["losses_status"] == "COMPLETE"
            assert not service.submit(token, capture(token, clock, 1))
            rows = {row["session_id"]: row for row in service.list_sessions()}
            assert rows[first["session_id"]]["losses_status"] == "PARTIAL"
            assert rows[first["session_id"]]["losses"] == {"SESSION_INACTIVE": 1}


def test_reconcile_rejects_an_intact_different_crop_with_same_length():
    with collection() as (service, engine, root, settings, clock, incarnation):
        session_id = start(service, incarnation)["session_id"]
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        sample, = observed(lambda: samples(engine))
        service.close()
        other = service.material.put(jpeg(34), VECTOR)
        assert sample.material_bytes == other.size_bytes and sample.crop_sha256 != other.crop_sha256
        (root / "material" / f"nmcrop-{other.key}.fcm").replace(
            root / "material" / f"nmcrop-{sample.material_key}.fcm",
        )
        restarted = FaceCollection(engine, settings, clock=clock)
        try:
            restarted.startup()
            assert not samples(engine) and restarted.material.used_bytes == 0
            row, = restarted.list_sessions()
            assert row["session_id"] == session_id
            assert row["losses"] is None and row["losses_status"] == "UNKNOWN"
        finally:
            restarted.close()


def test_write_failure_does_not_clear_until_a_real_write_is_possible():
    with collection() as (service, _engine, _root, _settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        with patch.object(_Root, "create", side_effect=PermissionError):
            assert service.submit(token, capture(token, clock, 1))
            observed(lambda: service.list_sessions()[0]["losses"].get("MATERIAL_UNAVAILABLE"))
            with service.storage_guard():
                service._maintain()
            assert service.capture_token(1, 1) is None
            assert service.list_sessions()[0]["reason"] == "MATERIAL_UNAVAILABLE"
        with service.storage_guard():
            service._maintain()
        assert service.capture_token(1, 1) is token
        assert service.list_sessions()[0]["state"] == "ACTIVE"


def test_best_three_keep_earlier_tie_and_do_not_keep_identical_crop():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        assert token is not None
        for seq, width in enumerate((55, 60, 60, 60, 80), 1):
            assert service.submit(token, capture(token, clock, seq, width=width))
        assert service.submit(token, capture(token, clock, 6, width=99, level=37))  # Same JPEG as seq 5.
        observed(lambda: service.list_sessions()[0]["losses"].get("DUPLICATE"))
        rows = samples(engine)
        assert [row.seq for row in rows] == [2, 3, 5]
        assert sum(row.material_bytes for row in rows) == service.material.used_bytes
        for row in rows:
            assert service.material.read_jpeg(row.material_key, expected_bytes=row.material_bytes) == jpeg(32 + row.seq)
            assert (row.best_candidate_id, row.second_candidate_id, row.margin) == (None, None, None)


def test_queued_samples_keep_capture_time_names_across_camera_renames():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        with service.storage_guard():
            assert service.submit(token, capture(token, clock, 1))
            with immediate_session(engine) as db:
                db.get(Camera, 1).name = "Renamed source"
            assert service.submit(token, replace(capture(token, clock, 2), camera_name="Renamed source"))
            with immediate_session(engine) as db:
                db.get(Camera, 1).name = "Later catalog name"
        rows = observed(lambda: (result if len(result := samples(engine)) == 2 else None))
        assert [(row.seq, row.camera_name) for row in rows] == [(1, "Test camera"), (2, "Renamed source")]


def test_stop_discards_full_queue_and_rolls_back_inflight_publish():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        session = start(service, incarnation)
        token = service.capture_token(1, 1)
        first = capture(token, clock, 1)
        entered, release = Event(), Event()
        original_put = service.material.put

        def hold_after_rename(*args):
            result = original_put(*args)
            entered.set()
            assert release.wait(3)
            return result

        service.material.put = hold_after_rename
        stopped = []
        stopper = Thread(target=lambda: stopped.append(service.stop_session(session["session_id"])))
        try:
            assert service.submit(token, first)
            assert entered.wait(2)
            for seq in range(2, 65):
                assert service.submit(token, replace(first, seq=seq))
            assert not service.submit(token, replace(first, seq=65))
            stopper.start()
            observed(lambda: service.capture_token(1, 1) is None)
            assert stopper.is_alive()  # Stop cannot acknowledge before the file/transaction barrier.
        finally:
            release.set()
            if stopper.ident is not None:
                stopper.join(3)
        assert stopped[0]["state"] == "STOPPED"
        assert stopped[0]["losses"]["QUEUE_FULL"] == 1
        assert not service.submit(token, first)
        assert not samples(engine)
        assert service.material.used_bytes == 0


def test_exact_deadline_rejects_queued_sample_after_rename():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        original_put = service.material.put

        def advance_after_rename(*args):
            result = original_put(*args)
            clock.now += timedelta(minutes=1)
            return result

        service.material.put = advance_after_rename
        assert service.submit(token, capture(token, clock, 1))
        observed(lambda: service.list_sessions()[0]["losses"].get("EXPIRED"))
        assert service.list_sessions()[0]["state"] == "EXPIRED"
        assert service.capture_token(1, 1) is None
        assert not samples(engine)
        assert service.material.used_bytes == 0


def test_too_little_space_pauses_without_changing_the_window():
    with collection(face_collection_max_bytes=3200, face_collection_top_n=1) as (
        service, engine, _root, _settings, clock, incarnation,
    ):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        original, = observed(lambda: samples(engine))
        assert service.submit(token, capture(token, clock, 2, width=90))
        row = observed(lambda: next((row for row in service.list_sessions() if row["state"] == "PAUSED"), None))
        assert row["reason"] == "MATERIAL_FULL" and row["remaining_seconds"] == 60
        assert service.capture_token(1, 1) is None
        assert [row.id for row in samples(engine)] == [original.id]
        assert service.material.used_bytes == original.material_bytes


def test_failed_database_insert_does_not_leave_new_material_or_retire_a_good_sample():
    with collection(face_collection_top_n=1) as (service, engine, _root, _settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        original, = observed(lambda: samples(engine))
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE TRIGGER reject_writer_insert BEFORE INSERT ON face_collection_samples "
                                 "BEGIN SELECT RAISE(ABORT, 'forced insert failure'); END")
        assert service.submit(token, capture(token, clock, 2, width=90))
        observed(lambda: service.list_sessions()[0]["losses"].get("WRITE_FAILED"))
        assert [row.id for row in samples(engine)] == [original.id]
        assert service.material.used_bytes == original.material_bytes
        assert service.material.read_jpeg(original.material_key) == jpeg(33)


def test_policy_edit_while_publishing_rolls_back_capture_and_pauses_session():
    with collection() as (service, engine, _root, settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        original_put = service.material.put

        def edit_after_rename(*args):
            result = original_put(*args)
            settings.live_face_min_size = 90
            return result

        service.material.put = edit_after_rename
        assert service.submit(token, capture(token, clock, 1))
        observed(lambda: service.list_sessions()[0]["losses"].get("POLICY_CHANGED"))
        session, = service.list_sessions()
        assert (session["state"], session["reason"], session["remaining_seconds"]) == ("PAUSED", "POLICY_CHANGED", 60)
        assert not samples(engine)
        assert service.material.used_bytes == 0


def test_pilot_reference_and_holdout_windows_cannot_overlap_on_distinct_cameras():
    with collection() as (service, engine, _root, _settings, _clock, incarnation):
        with immediate_session(engine) as db:
            db.add(Camera(id=2, name="Second camera", nvr_host="unused.example", username="test",
                          password="test", channel=2))
            db.flush()
            db.add(CameraProfile(camera_id=2, ai_enabled=True, time_tracking=False))
        with engine.connect() as conn:
            second = conn.exec_driver_sql(
                "SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=2").scalar_one()
        reference = start(service, incarnation)
        request = dict(role="EVALUATION", pilot_id=reference["pilot_id"],
                       cameras=[dict(camera_id=2, incarnation=second, source_revision=1)])
        try:
            start(service, incarnation, **request)
        except FaceCollectionError as error:
            assert error.code == "PILOT_WINDOW_CONFLICT"
        else:
            raise AssertionError("started holdout during the same pilot's reference window")
        service.stop_session(reference["session_id"])
        assert start(service, incarnation, **request)["pilot_id"] == reference["pilot_id"]


def test_label_closes_group_before_a_better_capture_can_replace_sample():
    with collection(face_collection_top_n=1) as (service, engine, _root, _settings, clock, incarnation):
        start(service, incarnation)
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        original, = observed(lambda: samples(engine))
        clock.now += timedelta(seconds=1)
        with service.storage_guard(), immediate_session(engine) as db:
            sample = db.get(FaceCollectionSample, original.id)
            sample.decision, sample.label_revision, sample.labeled_at = "NON_EMPLOYEE", 1, clock()
        assert service.submit(token, capture(token, clock, 2, width=95))
        observed(lambda: service.list_sessions()[0]["losses"].get("GROUP_CLOSED"))
        labeled, = samples(engine)
        assert (labeled.id, labeled.label_revision, labeled.decision) == (original.id, 1, "NON_EMPLOYEE")
        assert service.material.read_jpeg(labeled.material_key) == jpeg(33)


def test_reference_track_and_crop_cannot_enter_holdout_after_session_deletion():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        first = start(service, incarnation)
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        observed(lambda: samples(engine))
        service.delete_session(first["session_id"])
        clock.now += timedelta(seconds=1)
        second = start(service, incarnation, role="EVALUATION", pilot_id=first["pilot_id"])
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 2))
        assert service.submit(token, replace(capture(token, clock, 1), stream_id="new-stream"))
        assert service.submit(token, replace(capture(token, clock, 3), stream_id="new-stream"))
        sample, = observed(lambda: samples(engine))
        assert sample.seq == 3
        state = next(row for row in service.list_sessions() if row["session_id"] == second["session_id"])
        assert state["losses"] == {"REFERENCE_TRACK": 1, "REFERENCE_CROP": 1}


def test_intact_eval_to_reference_transition_excludes_cross_camera_copy_after_purge():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        with immediate_session(engine) as db:
            db.add(Camera(id=2, name="Second camera", nvr_host="unused.example", username="test",
                          password="test", channel=2))
            db.flush()
            db.add(CameraProfile(camera_id=2, ai_enabled=True, time_tracking=False))
        with engine.connect() as connection:
            second = connection.exec_driver_sql(
                "SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=2").scalar_one()
        first = start(service, incarnation, role="EVALUATION")
        copy = start(service, incarnation, role="EVALUATION", pilot_id=first["pilot_id"],
                     cameras=[dict(camera_id=2, incarnation=second, source_revision=1)])
        for camera in (1, 2):
            token = service.capture_token(camera, 1)
            assert service.submit(token, capture(token, clock, camera, level=33))
        observed(lambda: len(samples(engine)) == 2)
        source, duplicated = samples(engine)
        assert source.crop_sha256 == duplicated.crop_sha256
        label = {"request_id": str(uuid4()), "group_id": duplicated.group_id, "decision": "NON_EMPLOYEE",
                 "employee_id": None, "employee_created_at": None,
                 "samples": [{"id": duplicated.id, "label_revision": 0}]}
        assert save_labels(service, label) == {"changed": 1}
        clock.now += timedelta(seconds=1)
        service.stop_session(first["session_id"])
        service.stop_session(copy["session_id"])
        reference = start(service, incarnation, pilot_id=first["pilot_id"])
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 3))
        observed(lambda: any(row.seq == 3 for row in samples(engine)))
        clock.now += timedelta(seconds=1)
        service.stop_session(reference["session_id"])
        service.delete_session(first["session_id"])
        assert [row.seq for row in samples(engine)] == [2, 3]
        report = create_report(service, str(uuid4()), first["pilot_id"])
        assert report["aggregate"]["site"]["exclusions"]["reference_overlap"] == 1


def check_purged_evaluation_track_does_not_turn_into_reference(purge):
    with collection(face_collection_top_n=1, face_collection_unlabeled_days=1) as (
        service, engine, _root, _settings, clock, incarnation,
    ):
        evaluation = start(service, incarnation, role="EVALUATION")
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        original, = observed(lambda: samples(engine))
        if purge == "top_n":
            assert service.submit(token, capture(token, clock, 2, width=99))
            observed(lambda: any(row.seq == 2 for row in samples(engine)))
            service.stop_session(evaluation["session_id"])
        elif purge == "expiry":
            clock.now += timedelta(days=1)
            with service.storage_guard():
                service._maintain()
        elif purge == "reconcile":
            service.close()
            service.material.delete(original.material_key)
            service.startup()
        else:
            label = {"request_id": str(uuid4()), "group_id": original.group_id, "decision": "NON_EMPLOYEE",
                     "employee_id": None, "employee_created_at": None,
                     "samples": [{"id": original.id, "label_revision": 0}]}
            assert save_labels(service, label) == {"changed": 1}
            service.delete_session(evaluation["session_id"])
            assert save_labels(service, label) == {"changed": 1}  # Replay does not resurrect private material.
        assert all(row.id != original.id for row in samples(engine))
        receipt, = read_snapshot(engine, lambda db: db.scalars(select(FaceCollectionRequest).where(
            FaceCollectionRequest.operation == "TRACK_LINEAGE_INCOMPLETE")).all())
        assert receipt.id.startswith("tl:") and receipt.result == {"incomplete": True}
        assert original.crop_sha256 not in json.dumps([receipt.id, receipt.payload_sha256, receipt.result])

        clock.now += timedelta(seconds=1)
        reference = start(service, incarnation, pilot_id=evaluation["pilot_id"])
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 3))
        assert service.submit(token, replace(capture(token, clock, 4), track_id=2))
        observed(lambda: any(row.seq == 4 for row in samples(engine)))
        assert all(row.seq != 3 for row in samples(engine))
        current = next(row for row in service.list_sessions() if row["session_id"] == reference["session_id"])
        assert current["losses"] == {"REFERENCE_LINEAGE_INCOMPLETE": 1}


def test_top_n_replacement_closes_only_the_affected_track_to_future_reference():
    check_purged_evaluation_track_does_not_turn_into_reference("top_n")


def test_expiry_closes_only_the_affected_track_to_future_reference():
    check_purged_evaluation_track_does_not_turn_into_reference("expiry")


def test_startup_reconcile_closes_only_the_affected_track_to_future_reference():
    check_purged_evaluation_track_does_not_turn_into_reference("reconcile")


def test_session_deletion_closes_only_the_affected_track_to_future_reference():
    check_purged_evaluation_track_does_not_turn_into_reference("delete")


def test_report_attachment_requires_explicit_http_acknowledgment_before_purge():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        session = start(service, incarnation, role="EVALUATION")
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        original, = observed(lambda: samples(engine))
        report_id = str(uuid4())
        totals = {"site": {"samples": 1}}
        with immediate_session(engine) as db:
            db.add(FaceCollectionReport(id=report_id, pilot_id=session["pilot_id"], input_sha256="a" * 64,
                                        input_manifest={}, aggregates=totals, created_at=clock()))
            db.flush()
            db.add(FaceCollectionReportInput(report_id=report_id, sample_id=original.id, label_revision=0))
        app = FastAPI()
        app.include_router(collection_router)
        app.state.face_collection = service
        client = Client(app)
        url = f"/api/face-collection/sessions/{session['session_id']}"
        purge = url + "?acknowledge_report_loss=true"
        client.json("DELETE", purge, status=403, operator=False)
        detail = client.json("DELETE", url, status=409)["detail"]
        assert set(detail) == {"code", "message"} and detail["code"] == "REPORT_DEPENDENCY"
        assert original.material_key not in detail["message"]
        assert client.json("DELETE", url + "?acknowledge_report_loss=false", status=409)["detail"]["code"] == (
            "REPORT_DEPENDENCY"
        )
        assert service.capture_token(1, 1) is token
        assert [row.id for row in samples(engine)] == [original.id]
        assert service.material.read_jpeg(original.material_key) == jpeg(33)
        assert client.json("DELETE", purge, status=204) is None
        assert service.capture_token(1, 1) is None and not service.list_sessions()
        assert not samples(engine) and service.material.used_bytes == 0
        report = read_snapshot(engine, lambda db: db.get(FaceCollectionReport, report_id))
        assert report.aggregates == totals and not report.is_current and not report.reproducible
        assert read_snapshot(engine, lambda db: db.get(FaceCollectionReportInput, (report_id, original.id))) is not None


def test_purge_invalidates_exact_report_window_without_losing_accepted_origin_or_totals():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        with immediate_session(engine) as db:
            db.add(Employee(id=1, name="Synthetic owner"))
        reference = start(service, incarnation)
        token = service.capture_token(1, 1)
        jpg = jpeg(33)
        assert service.submit(token, capture(token, clock, 1))
        sample, = observed(lambda: samples(engine))
        clock.now += timedelta(seconds=1)
        stopped = service.stop_session(reference["session_id"])
        holdout = start(service, incarnation, role="EVALUATION", pilot_id=reference["pilot_id"])
        clock.now += timedelta(seconds=1)
        service.stop_session(holdout["session_id"])
        session_id, pilot_id = reference["session_id"], reference["pilot_id"]
        report_id, unrelated_id = str(uuid4()), str(uuid4())
        totals = {"site": {"samples": 0}}
        with immediate_session(engine) as db:
            labeled = db.get(FaceCollectionSample, sample.id)
            labeled.decision, labeled.labeled_employee_id, labeled.label_revision = "EMPLOYEE", 1, 1
            labeled.labeled_at = clock()
            db.add(EmployeeFace(id=1, employee_id=1, embedding=VECTOR, thumbnail=jpg))
            db.flush()
            track_id = db.get(FaceCollectionGroup, sample.group_id).track_key_id
            db.add(FaceCollectionOrigin(face_id=1, employee_id=1, origin_key=str(uuid4()), pilot_id=pilot_id,
                                        source_sample_id=sample.id, source_track_id=track_id,
                                        crop_sha256=sample.crop_sha256, camera_name=sample.camera_name))
            db.add_all(FaceCollectionReport(id=identifier, pilot_id=pilot_id, input_sha256="a" * 64,
                                           input_manifest={"periods": [period]}, aggregates=totals, created_at=clock())
                       for identifier, period in (
                           (report_id, {"session_id": session_id, "role": "REFERENCE",
                                        "start_utc": stopped["start_utc"], "end_utc": stopped["stopped_at"]}),
                           (unrelated_id, {"session_id": holdout["session_id"], "role": "EVALUATION"}),
                       ))

        try:
            service.delete_session(session_id)
        except FaceCollectionError as error:
            assert error.code == "REPORT_DEPENDENCY"
        else:
            raise AssertionError("removed a report window without considering manifest periods")
        service.delete_session(session_id, acknowledge_report_loss=True)
        assert not samples(engine) and service.material.used_bytes == 0
        with immediate_session(engine) as db:
            report = db.get(FaceCollectionReport, report_id)
            assert report.aggregates == totals and not report.is_current and not report.reproducible
            other = db.get(FaceCollectionReport, unrelated_id)
            assert other.aggregates == totals and other.is_current and other.reproducible
            assert db.get(EmployeeFace, 1).thumbnail == jpg
            assert db.get(FaceCollectionOrigin, 1).source_sample_id == sample.id

        # This second window had no samples at all, but its period is still report input.
        empty_id = holdout["session_id"]
        try:
            service.delete_session(empty_id)
        except FaceCollectionError as error:
            assert error.code == "REPORT_DEPENDENCY"
        else:
            raise AssertionError("removed a report window with no samples without acknowledgment")
        service.delete_session(empty_id, acknowledge_report_loss=True)
        other = read_snapshot(engine, lambda db: db.get(FaceCollectionReport, unrelated_id))
        assert other.aggregates == totals and not other.is_current and not other.reproducible
        assert not service.list_sessions()


def test_recovery_removes_broken_rows_without_removing_foreign_files():
    with collection() as (service, engine, root, settings, clock, incarnation):
        session_id = start(service, incarnation)["session_id"]
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        sample, = observed(lambda: samples(engine))
        service.close()
        service.material.delete(sample.material_key)
        service.material.put(jpeg(150), VECTOR)  # Crash left an object without a committed row.
        foreign = root / "material" / "unrelated.bin"
        foreign.write_bytes(b"preserve me")
        outside = root / "unrelated.bin"
        outside.write_bytes(b"outside material")
        # Simulate a close that never ran by adding a new active session from persisted source identity.
        interrupted = str(uuid4())
        with engine.begin() as conn:
            conn.exec_driver_sql("DROP TRIGGER face_collection_samples_immutable_capture")
            conn.exec_driver_sql("UPDATE face_collection_samples SET material_key=? WHERE id=?",
                                 ("../unrelated.bin", sample.id))
            conn.exec_driver_sql("INSERT INTO face_collection_sessions (id,pilot_id,role,start_utc,end_utc) "
                                 "SELECT ?,pilot_id,role,start_utc,end_utc FROM face_collection_sessions WHERE id=?",
                                 (interrupted, session_id))
            conn.exec_driver_sql("INSERT INTO face_collection_session_cameras "
                                 "(session_id,camera_id,incarnation,source_revision,camera_name) "
                                 "SELECT ?,camera_id,incarnation,source_revision,camera_name "
                                 "FROM face_collection_session_cameras WHERE session_id=?", (interrupted, session_id))
        restarted = FaceCollection(engine, settings, clock=clock)
        try:
            restarted.startup()
            assert not samples(engine)
            assert restarted.material.used_bytes == 0
            assert foreign.read_bytes() == b"preserve me"
            assert outside.read_bytes() == b"outside material"
            assert restarted.capture_token(1, 1) is None
            old = {row["session_id"]: row for row in restarted.list_sessions()}
            assert old[interrupted]["state"] == "INTERRUPTED"
        finally:
            restarted.close()


def test_disabled_maintenance_expires_material_and_leaves_pilot_history():
    with collection(face_collection_unlabeled_days=1, face_collection_labeled_days=2) as (
        service, engine, _root, settings, clock, incarnation,
    ):
        started = start(service, incarnation)
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        assert service.submit(token, capture(token, clock, 2))
        observed(lambda: len(samples(engine)) == 2)
        labeled = samples(engine)[1]
        with service.storage_guard(), immediate_session(engine) as db:
            sample = db.get(FaceCollectionSample, labeled.id)
            sample.decision, sample.label_revision, sample.labeled_at = "NON_EMPLOYEE", 1, clock()
            sample.expires_at = service.sample_expiry(sample.captured_at, sample.decision)
        service.close()
        settings.face_collection_enabled = False
        clock.now += timedelta(days=1)
        maintenance = FaceCollection(engine, settings, clock=clock)
        try:
            maintenance.startup()
            remaining, = samples(engine)
            assert remaining.id == labeled.id
            assert maintenance.material.read_jpeg(remaining.material_key) == jpeg(34)
            assert maintenance.list_sessions()[0]["pilot_id"] == started["pilot_id"]
            maintenance.close()
            clock.now += timedelta(days=1)
            maintenance.startup()
            assert not samples(engine)
            assert maintenance.material.used_bytes == 0
        finally:
            maintenance.close()


def test_offline_pauses_then_resumes_without_extending_or_replacing_camera_identity():
    online = False
    with collection(is_connected=lambda _camera, _revision: online) as (
        service, engine, _root, _settings, clock, incarnation,
    ):
        start(service, incarnation)
        row, = service.list_sessions()
        assert (row["state"], row["reason"], row["remaining_seconds"]) == ("PAUSED", "CAMERA_OFFLINE", 60)
        clock.now += timedelta(seconds=15)
        online = True
        row, = service.list_sessions()
        assert (row["state"], row["remaining_seconds"]) == ("ACTIVE", 45)
        token = service.capture_token(1, 1)
        assert token is not None
        with immediate_session(engine) as db:
            db.get(CameraProfile, 1).source_revision = 2
        assert service.submit(token, capture(token, clock, 1))
        observed(lambda: service.list_sessions()[0]["losses"].get("SOURCE_CHANGED"))
        assert service.list_sessions()[0]["cameras"][0]["reason"] == "SOURCE_CHANGED"
        expected = read_snapshot(engine, lambda db: db.scalar(select(FaceCollectionSessionCamera.release_reason)))
        assert expected == "SOURCE_CHANGED"
        assert not samples(engine)


def test_deletion_retries_failed_unlink_without_reexposing_material():
    with collection() as (service, engine, _root, _settings, clock, incarnation):
        session_id = start(service, incarnation)["session_id"]
        token = service.capture_token(1, 1)
        assert service.submit(token, capture(token, clock, 1))
        sample, = observed(lambda: samples(engine))
        with patch.object(_Root, "unlink", side_effect=PermissionError):
            try:
                service.delete_session(session_id)
            except FaceCollectionError as error:
                assert error.code == "MATERIAL_DELETE_PENDING"
            else:
                raise AssertionError("physical deletion failure was not reported")
        assert not service.list_sessions() and not samples(engine)
        assert service.material.read_jpeg(sample.material_key) == jpeg(33)
        assert service.material.retry_deletes() == 0
        assert service.material.used_bytes == 0


if __name__ == "__main__":
    import unittest

    functions = [fn for name, fn in globals().copy().items() if name.startswith("test_")]
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(unittest.TestSuite(unittest.FunctionTestCase(fn) for fn in functions))
    sys.exit(not result.wasSuccessful())
