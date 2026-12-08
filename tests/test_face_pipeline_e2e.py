"""Stage 2 end-to-end stand check: temporary DB/files, synthetic faces and vectors only.

No camera, model, Telegram or network is touched. The recognizer is a one-line double (as in the other
Stage 2 tests); sessions, the writer, labels, promotion/revocation, the paired report, purge, diagnostics,
setup transfer and the operator-v12 migration are the real functions and HTTP routes.

What a pass means: the functions work on the stand. It says nothing about recognition accuracy.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .worktrees/simple-checkin/.venv/Scripts/python.exe tests/test_face_pipeline_e2e.py
"""
import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from shutil import copyfile, copytree
from types import SimpleNamespace
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from fastapi import FastAPI
from sqlalchemy import create_engine, delete, event, func, select
from sqlalchemy.orm import Session

from app.ai.face_probe import FaceStatistics
from app.api import debug as debug_api
from app.api import face_collection as collection_api
from app.api import face_labels as labels_api
from app.api import face_evaluation as evaluation_api
from app.api.setup_transfer import router as transfer_router
from app.database import attendance_schema as schema
from app.database.database import immediate_session, register_sqlite_collations
from app.database.models import (
    AttendanceRuntime, Employee, EmployeeFace, FaceCollectionGroup, FaceCollectionOrigin, FaceCollectionPilot,
    FaceCollectionReport, FaceCollectionReportFace, FaceCollectionReportInput, FaceCollectionSample,
    FaceCollectionSession, HumanJournalGap, HumanVisit, HumanVisitEvent, PresenceSegment,
)
from app.ai.face_recognition import EmbeddingStore
from app.services.attendance_reports import build_report
from app.services.face_collection import FaceCollection
from app.services.face_material import MaterialUnavailable
from app.services.diagnostics_service import DiagnosticsService
from app.services.setup_transfer_service import SetupTransferService
from app.setup_transfer import decode_transfer
from test_face_collection_storage import FIRST_COLLECTION_DDL, collection_tables, old_rows
from test_face_collection_writer import MODEL, capture, collection, observed, samples, start
from test_face_evaluation import REPORTS
from test_face_references import BASE, api, promote, promote_body, revoke, revoke_body
from test_face_statistics import sequence
from test_operator_employees import create, detail, gallery_revision, metadata
from test_operator_storage import (
    assert_operator_current, catalog, committed_late_operator, database as operator_database, dump,
)
from test_setup_transfer import form
from test_setup_transfer import database as transfer_database
from test_setup_transfer_format import PASSWORD
from operator_test_support import Client


def unit(coordinates: dict[int, float]) -> np.ndarray:
    result = np.zeros(512, np.float32)
    for index, value in coordinates.items():
        result[index] = value
    return result / np.linalg.norm(result)


# Standard photos: employee A = axis 0, employee B = axis 1 (the Faces double enrolls these).
A_STANDARD, B_STANDARD = unit({0: 1}), unit({1: 1})
# Camera references: 0.5 similar to their own owner's photo, orthogonal to everything else.
A_CAMERA, B_CAMERA = unit({0: .5, 2: .866}), unit({1: .5, 3: .866})
# Held-out faces: below every threshold on the standard photo alone, ~0.98 on the camera reference.
A_HELD_OUT, B_HELD_OUT = unit({0: .3, 2: .954}), unit({1: .3, 3: .954})
OUTSIDER = unit({4: 1})
THRESHOLDS = (.50, .55, .60, .65)

CONTROL_TABLES = ("human_visits", "human_visit_events", "human_journal_gaps", "attendance_presence_segments",
                  "cameras", "camera_profiles")


# ---- control database --------------------------------------------------------------------------------------

def seed_control(engine, employees):
    """Past records, visits and hours inputs that no Stage 2 operation may rewrite."""
    first, second = employees
    day = datetime(2026, 12, 1)
    with immediate_session(engine) as db:
        visit = str(uuid4())
        db.add(HumanVisit(
            id=visit, camera_id=1, tracking_generation=str(uuid4()), track_id=7, source_revision=1,
            stream_id=str(uuid4()), started_at=day.replace(hour=9), last_seen_at=day.replace(hour=9, minute=30),
            ended_at=day.replace(hour=9, minute=31), end_reason="TRACK_LOST", status="CLOSED", employee_id=first,
            identity_state="FACE_CONFIRMED", last_bbox=[.1, .2, .3, .8], max_person_score=.9,
            face_thumbnail=b"visit-face", image_expires_at=day + timedelta(days=30)))
        db.flush()
        db.add(HumanVisitEvent(id=str(uuid4()), visit_id=visit, dedupe_key="e2e-first-seen", type="IDENTIFIED",
                               occurred_at=day.replace(hour=9), payload={"employee_id": first}))
        db.add(HumanJournalGap(id=str(uuid4()), camera_id=1, tracking_generation=str(uuid4()),
                               started_at=day.replace(hour=10), ended_at=day.replace(hour=10, minute=5),
                               reason="WRITER_BACKLOG"))
        # Hours inputs: two blocks for A on 1 Dec, one for B on 2 Dec; all face-confirmed.
        for owner, start_at, end_at in ((first, 9, 12), (first, 15, 18)):
            db.add(PresenceSegment(employee_id=owner, camera_id=1, started_at=day.replace(hour=start_at),
                                   last_seen_at=day.replace(hour=end_at), face_seen=True))
        db.add(PresenceSegment(employee_id=second, camera_id=1, started_at=(day + timedelta(days=1)).replace(hour=8),
                               last_seen_at=(day + timedelta(days=1)).replace(hour=13), face_seen=True))


def control(engine) -> dict:
    """Every table whose content must be identical, plus the computed hours (the attendance-hours input)."""
    with engine.connect() as connection:
        state = {name: connection.exec_driver_sql(f'SELECT * FROM "{name}" ORDER BY rowid').all()
                 for name in CONTROL_TABLES}
        # Revisions and update stamps legitimately move on promotion; identity and spelling may not.
        state["employees (identity columns)"] = connection.exec_driver_sql(
            "SELECT id,name,external_id,active,created_at,first_name,last_name FROM employees ORDER BY id").all()
        state["employee_faces (ordinary photos)"] = connection.exec_driver_sql(
            "SELECT f.id,f.employee_id,f.embedding,f.thumbnail,f.created_at FROM employee_faces f "
            "WHERE NOT EXISTS (SELECT 1 FROM face_collection_origins o WHERE o.face_id=f.id) ORDER BY f.id").all()
    with Session(engine) as db:
        report = build_report(db, date(2026, 12, 1), date(2026, 12, 3), None, datetime(2026, 12, 4), group="total")
    state["attendance hours (build_report totals)"] = json.dumps(report["totals"], sort_keys=True, default=str)
    return state


def digest(state: dict) -> str:
    return hashlib.sha256(repr(state).encode()).hexdigest()


class Control:
    def __init__(self, test, engine, ids):
        self.test, self.engine, self.baseline = test, engine, control(engine)
        self.checkpoints = {}
        test.assertTrue(all(self.baseline[name] for name in (*CONTROL_TABLES, "employees (identity columns)",
                                                             "employee_faces (ordinary photos)",
                                                             "attendance hours (build_report totals)")),
                        "the control database must exercise every compared table")
        hours = json.loads(self.baseline["attendance hours (build_report totals)"])
        test.assertEqual({row["employee_id"]: row["worked_ms"] for row in hours},
                         {ids[0]: 6 * 3600_000, ids[1]: 5 * 3600_000})

    def unchanged(self, stage: str) -> None:
        current = control(self.engine)
        for name, before in self.baseline.items():
            self.test.assertEqual(current[name], before, f"{name} changed after {stage}")
        self.checkpoints[stage] = digest(current)
        self.test.assertEqual(self.checkpoints[stage], digest(self.baseline))


# ---- helpers -----------------------------------------------------------------------------------------------

def employees(client, model):
    """Two real employees through the real upload route; the double enrolls axis 0, then axis 1."""
    first = create(client)
    model.observations = [replace(model.observations[0], embedding=B_STANDARD)]
    second = create(client, {**metadata(), "first_name": "Мария", "last_name": "Иванова"})
    return detail(client, first["id"]), detail(client, second["id"])


def person_token(client, employee):
    return next(row for row in client.json("GET", f"{BASE}/employees")["employees"]
                if int(row["id"]) == employee["id"])


def label_group(client, group_id, decision, employee=None):
    cards = client.json("GET", f"{BASE}/groups/{group_id}/samples")["samples"]
    body = {"request_id": str(uuid4()), "group_id": group_id, "decision": decision,
            "samples": [{"id": card["id"], "label_revision": card["label_revision"]} for card in cards]}
    if employee is not None:
        owner = person_token(client, employee)
        body.update(employee_id=owner["id"], employee_created_at=owner["created_at"])
    result = client.json("POST", f"{BASE}/labels", body)
    assert result == {"changed": len(cards)}, result
    return cards


def window_body(fixture, role, pilot=None, minutes=30):
    body = {"request_id": str(uuid4()), "role": role, "duration_minutes": minutes,
            "cameras": [{"camera_id": 1, "incarnation": fixture[5], "source_revision": 1}]}
    if pilot is not None:
        body["pilot_id"] = pilot
    return body


def start_window(client, fixture, role, pilot=None, minutes=30):
    body = window_body(fixture, role, pilot, minutes)
    return client.json("POST", f"{BASE}/sessions", body, status=201), body


def view(client, session_id):
    return next(item for item in client.json("GET", f"{BASE}/sessions") if item["session_id"] == session_id)


def stop(client, fixture, session_id):
    fixture[4].now += timedelta(seconds=1)  # A sample is only inside the window if captured before the cutoff.
    return client.json("POST", f"{BASE}/sessions/{session_id}/stop")


class Shooter:
    """Synthetic aligned faces entering through the real bounded writer, one global sequence number."""

    def __init__(self, fixture):
        self.service, self.engine, _root, _config, self.clock, _incarnation = fixture
        self.sent = {}

    def shoot(self, seq, track, width, vector, *, candidate=None, level=None):
        token = self.service.capture_token(1, 1)
        assert token is not None
        crop = replace(capture(token, self.clock, seq, width=width, level=level), track_id=track,
                       vector=vector.tobytes(), best_candidate_id=candidate,
                       best_score=None if candidate is None else .45)
        assert self.service.submit(token, crop)
        self.sent[seq] = crop
        return crop

    def row(self, seq):
        return observed(lambda: next((row for row in samples(self.engine) if row.seq == seq), None))


def material_files(root):
    return sorted((root / "material").glob("nmcrop-*.fcm"))


class FacePipelineE2E(unittest.TestCase):
    def test_collection_to_purge_pipeline_keeps_past_records_and_hours_identical(self):
        with api(face_collection_max_bytes=4 * 1024**2) as (client, fixture, model, store):
            service, engine, root, _config, clock, incarnation = fixture
            app = client.app
            app.include_router(collection_api.router)
            app.include_router(evaluation_api.router)
            app.include_router(debug_api.router)
            statistics = FaceStatistics()
            app.state.settings_service.snapshot = lambda: {}
            app.state.ai_worker = SimpleNamespace(
                is_alive=lambda: True, service=SimpleNamespace(faces=model, store=store),
                inference_snapshot=lambda: {}, face_inference_unavailable=lambda: False,
                face_statistics_snapshot=lambda: statistics.snapshot(10.))
            app.state.manager = SimpleNamespace(ffmpeg=None, ffprobe=None, status=lambda _camera: {"status": "ONLINE"})
            app.state.diagnostics = DiagnosticsService(
                app.state, engine, SimpleNamespace(ai_enabled=True, ai_fps=4, frame_stall_timeout=10,
                                                   telegram_enabled=False))

            # ---- control database: employees, ordinary photos, visits, events, presence, hours inputs -------
            first, second = employees(client, model)
            seed_control(engine, (first["id"], second["id"]))
            control_db = Control(self, engine, (first["id"], second["id"]))
            standard_ids = sorted(face["id"] for owner in (first, second) for face in owner["faces"])
            self.assertEqual((len(first["faces"]), len(second["faces"]), model.calls), (1, 1, 2))
            self.assertEqual(gallery_revision(engine), 2)
            match_before = {name: store.match(vector) for name, vector in (("a", A_HELD_OUT), ("b", B_HELD_OUT))}
            self.assertTrue(all(found.score < THRESHOLDS[0] for found in match_before.values()))

            # ---- bounded reference session; G0 is captured here, before any promotion -----------------------
            for bad in (0, 481):
                client.json("POST", f"{BASE}/sessions", window_body(fixture, "REFERENCE", minutes=bad), status=422)
            reference, request = start_window(client, fixture, "REFERENCE")
            pilot_id = reference["pilot_id"]
            self.assertEqual(client.json("POST", f"{BASE}/sessions", request, status=201), reference)  # lost reply
            self.assertEqual(client.json("POST", f"{BASE}/sessions", {**request, "duration_minutes": 31},
                                         status=409)["detail"]["code"], "REQUEST_CONFLICT")
            opened = view(client, reference["session_id"])
            self.assertEqual((opened["state"], opened["role"], opened["cameras"][0]["state"]),
                             ("ACTIVE", "REFERENCE", "ACTIVE"))
            self.assertEqual(datetime.fromisoformat(opened["end_utc"]) - datetime.fromisoformat(opened["start_utc"]),
                             timedelta(minutes=30))
            with Session(engine) as db:
                pilot = db.get(FaceCollectionPilot, pilot_id)
                g0 = (pilot.g0_revision, pilot.g0_faces, pilot.active_owners, pilot.created_at)
                self.assertEqual((pilot.g0_revision, sorted(item["face_id"] for item in pilot.g0_faces)),
                                 (2, standard_ids))
                self.assertEqual(sorted(item["employee_id"] for item in pilot.active_owners),
                                 sorted((first["id"], second["id"])))
                self.assertEqual(db.scalar(select(func.count()).select_from(FaceCollectionOrigin)), 0)
            control_db.unchanged("session start")

            # ---- fill top-N: 5 faces of one track keep the best 3; every rejection is a visible loss ---------
            shooter = Shooter(fixture)
            for seq, width in enumerate((55, 65, 75, 85, 95), 1):
                shooter.shoot(seq, 100, width, A_CAMERA, candidate=first["id"])
            shooter.shoot(6, 100, 50, A_CAMERA)                 # not better than the kept three
            shooter.shoot(5, 100, 100, A_CAMERA, level=200)     # same seq again
            shooter.shoot(7, 104, 47, A_CAMERA)                 # below the 48 px floor
            shooter.shoot(8, 101, 70, OUTSIDER)
            shooter.shoot(9, 102, 70, unit({5: 1}))
            shooter.shoot(10, 103, 70, unit({6: 1}))
            shooter.shoot(11, 105, 70, B_CAMERA)
            shooter.row(11)  # the single writer is FIFO: everything sent before is decided
            rows = {row.seq: row for row in samples(engine)}
            self.assertEqual(sorted(rows), [3, 4, 5, 8, 9, 10, 11])
            self.assertEqual(view(client, reference["session_id"])["losses"],
                             {"OUTSIDE_TOP_N": 1, "DUPLICATE": 1, "QUALITY_REJECTED": 1})
            self.assertEqual({row.group_id for seq, row in rows.items() if seq in (3, 4, 5)}, {rows[3].group_id})
            self.assertEqual({row.decision for row in rows.values()}, {"UNLABELED"})  # never labeled by default
            self.assertTrue(all(row.labeled_employee_id is None and row.label_revision == 0 for row in rows.values()))
            self.assertEqual(rows[3].best_candidate_name, first["name"])  # the hint exists but is only a hint
            self.assertEqual(sorted(path.name for path in material_files(root)),
                             sorted(f"nmcrop-{row.material_key}.fcm" for row in rows.values()))
            self.assertGreater(service.material.used_bytes, 0)
            control_db.unchanged("capture")

            # ---- stop: nothing new is accepted; a second stop changes nothing ---------------------------------
            token = service.capture_token(1, 1)
            self.assertEqual(stop(client, fixture, reference["session_id"])["state"], "STOPPED")
            self.assertEqual(client.json("POST", f"{BASE}/sessions/{reference['session_id']}/stop")["state"], "STOPPED")
            self.assertIsNone(service.capture_token(1, 1))
            self.assertFalse(service.submit(token, shooter.sent[3]))
            self.assertEqual(len(samples(engine)), 7)

            # ---- label: EMPLOYEE / NON_EMPLOYEE / SKIPPED; one group stays UNLABELED ---------------------------
            cards = label_group(client, rows[3].group_id, "EMPLOYEE", first)
            self.assertEqual(len(cards), 3)
            label_group(client, rows[8].group_id, "NON_EMPLOYEE")
            label_group(client, rows[9].group_id, "SKIPPED")
            label_group(client, rows[11].group_id, "EMPLOYEE", second)
            by_seq = {row.seq: row for row in samples(engine)}
            self.assertEqual([by_seq[seq].decision for seq in (3, 4, 5, 8, 9, 10, 11)],
                             ["EMPLOYEE"] * 3 + ["NON_EMPLOYEE", "SKIPPED", "UNLABELED", "EMPLOYEE"])
            self.assertEqual([by_seq[seq].labeled_employee_id for seq in (3, 8, 9, 10, 11)],
                             [first["id"], None, None, None, second["id"]])
            waiting = client.json("GET", f"{BASE}/groups?session_id={reference['session_id']}&status=UNLABELED")
            self.assertEqual([group["id"] for group in waiting["groups"]], [by_seq[10].group_id])
            # Evaluation-only labels never reach the gallery: nothing was promoted by labeling.
            self.assertEqual(gallery_revision(engine), 2)
            self.assertEqual(store.revision, 2)
            control_db.unchanged("labeling")

            # ---- held-out window, same pilot and the same G0 (nothing was promoted yet) -----------------------
            clock.now += timedelta(seconds=1)
            evaluation, _ = start_window(client, fixture, "EVALUATION", pilot_id)
            self.assertEqual(evaluation["pilot_id"], pilot_id)
            held_out = Shooter(fixture)
            held_out.shoot(21, 200, 80, A_HELD_OUT)
            held_out.shoot(22, 201, 80, B_HELD_OUT)
            held_out.shoot(23, 202, 80, OUTSIDER)
            held_out.shoot(24, 203, 80, unit({5: 1}), level=90)
            held_out.shoot(25, 204, 80, unit({6: 1}), level=91)
            held_out.row(25)
            eval_rows = {row.seq: row for row in samples(engine) if row.seq >= 21}
            self.assertEqual(sorted(eval_rows), [21, 22, 23, 24, 25])
            self.assertEqual({row.best_candidate_id for row in eval_rows.values()}, {None})
            stop(client, fixture, evaluation["session_id"])
            label_group(client, eval_rows[21].group_id, "EMPLOYEE", first)
            label_group(client, eval_rows[22].group_id, "EMPLOYEE", second)
            label_group(client, eval_rows[23].group_id, "NON_EMPLOYEE")
            label_group(client, eval_rows[24].group_id, "SKIPPED")      # 25 stays UNLABELED
            with Session(engine) as db:
                self.assertEqual(db.scalar(select(func.count()).select_from(FaceCollectionPilot)), 1)
                pilot = db.get(FaceCollectionPilot, pilot_id)
                self.assertEqual((pilot.g0_revision, pilot.g0_faces, pilot.active_owners, pilot.created_at), g0)
            # A held-out sample can never become a reference, even with a confirmed label.
            held_card = client.json("GET", f"{BASE}/groups/{eval_rows[21].group_id}/samples")["samples"][0]
            self.assertEqual(promote(client, eval_rows[21], promote_body(first, label_revision=held_card["label_revision"]),
                                     status=409)["detail"]["code"], "SAMPLE_NOT_REFERENCE")
            self.assertEqual(gallery_revision(engine), 2)
            control_db.unchanged("held-out labeling")

            # ---- promote two camera references; ordinary photos stay exactly as they were ---------------------
            ordinary = {owner["id"]: owner["faces"] for owner in (first, second)}
            best = by_seq[5]
            first_now = detail(client, first["id"])
            best_card = next(card for card in client.json("GET", f"{BASE}/groups/{best.group_id}/samples")["samples"]
                             if card["id"] == best.id)
            promoted_a = promote(client, best, promote_body(first_now, label_revision=best_card["label_revision"]))
            self.assertTrue(promoted_a["committed"] and promoted_a["published"])
            second_now = detail(client, second["id"])
            promoted_b = promote(client, by_seq[11], promote_body(second_now, label_revision=1))
            self.assertTrue(promoted_b["committed"] and promoted_b["published"])
            first_now, second_now = detail(client, first["id"]), detail(client, second["id"])
            self.assertEqual((first_now["camera_faces_count"], second_now["camera_faces_count"]), (1, 1))
            self.assertEqual((first_now["faces"], second_now["faces"]), (ordinary[first["id"]], ordinary[second["id"]]))
            self.assertEqual(gallery_revision(engine), 4)
            self.assertEqual(store.revision, 4)
            improved = {name: store.match(vector) for name, vector in (("a", A_HELD_OUT), ("b", B_HELD_OUT))}
            self.assertEqual([improved["a"].employee_id, improved["b"].employee_id], [first["id"], second["id"]])
            self.assertTrue(all(found.score > .95 for found in improved.values()))
            self.assertEqual(model.calls, 2, "collection, labeling and promotion never run the recognizer")
            with Session(engine) as db:
                pilot = db.get(FaceCollectionPilot, pilot_id)
                self.assertEqual(pilot.g0_faces, g0[1])  # G0 is not recomputed from the live gallery
                self.assertNotIn(promoted_a["face_id"], [item["face_id"] for item in pilot.g0_faces])
                self.assertEqual({(origin.face_id, origin.pilot_id, origin.source_sample_id)
                                  for origin in db.scalars(select(FaceCollectionOrigin))},
                                 {(promoted_a["face_id"], pilot_id, best.id), (promoted_b["face_id"], pilot_id, by_seq[11].id)})
            control_db.unchanged("promotion")

            # ---- paired report for the held-out window -------------------------------------------------------
            report = client.json("POST", REPORTS, {"request_id": str(uuid4()), "pilot_id": pilot_id}, status=201)
            self.assertTrue(report["is_current"] and report["reproducible"])
            site = report["aggregate"]["site"]
            self.assertEqual((site["employee_attempts"], site["outsider_attempts"], site["distinct_employees"],
                              site["distinct_tracks"]), (2, 1, 2, 3))
            self.assertEqual(site["exclusions"]["unlabeled_or_skipped"], 2)
            self.assertEqual([row["threshold"] for row in site["thresholds"]], list(THRESHOLDS))
            for row in site["thresholds"]:
                self.assertEqual(row["g0"], {
                    "employee_correct": 0, "employee_wrong": 0, "employee_no_decision": 2,
                    "outsider_false_accept": 0, "outsider_rejected": 1, "distinct_employees_correct": 0})
                self.assertEqual(row["g1"], {
                    "employee_correct": 2, "employee_wrong": 0, "employee_no_decision": 0,
                    "outsider_false_accept": 0, "outsider_rejected": 1, "distinct_employees_correct": 2})
            with Session(engine) as db:
                members = db.execute(select(FaceCollectionReportFace.gallery, FaceCollectionReportFace.face_id)
                                     .where(FaceCollectionReportFace.report_id == report["id"])).all()
                self.assertEqual({gallery: sorted(face for g, face in members if g == gallery) for gallery in ("G0", "G1")},
                                 {"G0": standard_ids,
                                  "G1": sorted([*standard_ids, promoted_a["face_id"], promoted_b["face_id"]])})
                # Report inputs are the held-out samples only; no reference-window sample enters.
                inputs = set(db.scalars(select(FaceCollectionReportInput.sample_id)
                                        .where(FaceCollectionReportInput.report_id == report["id"])))
                self.assertEqual(inputs, {row.id for row in eval_rows.values()})
            blob = json.dumps(report)
            for secret in (first["name"], second["name"], "embedding", str(eval_rows[21].material_key)):
                self.assertNotIn(secret, blob)
            self.assertEqual(client.json("GET", f"{REPORTS}/{report['id']}"), report)
            control_db.unchanged("report")
            self.assertEqual(gallery_revision(engine), 4, "a report never edits the gallery")

            # ---- diagnostics: attempt stages from the shared counting core ------------------------------------
            statistics.update({1: (incarnation, 1)}, (MODEL, "arcface-5pt-112-v1", (48, .6)), .6, 0.)
            identity = (incarnation, 1)
            for outcome in sequence():
                statistics.observe(1, identity, outcome, 5.)
            projected = next(item for item in client.json("GET", "/api/debug/status")["cameras"] if item["id"] == 1)
            stages = projected["face_statistics"]
            self.assertEqual((stages["state"], stages["frames"], stages["unavailable_frames"], stages["deferred"],
                              stages["attempts"], stages["threshold"]), ("MEASURED", 5, 1, 2, 6, .6))
            self.assertEqual(stages["outcomes"], {"no_face": 1, "face_rejected": 1, "no_match_available": 1,
                                                  "below_threshold": 1, "pending": 1, "confirmed": 1})
            self.assertEqual(sum(stages["outcomes"].values()), stages["attempts"])
            self.assertNotIn(first["name"], json.dumps(client.json("GET", "/api/debug/status")))
            self.assertNotIn("Never exported", json.dumps(client.json("GET", "/api/debug/export")["status"]))

            # ---- revoke one camera reference; the matcher returns to the original gallery for that person -----
            current = detail(client, first["id"])
            camera = next(face for face in current["camera_faces"] if face["id"] == promoted_a["face_id"])
            removal = revoke(client, current, camera, revoke_body(current, camera))
            self.assertTrue(removal["committed"] and removal["published"])
            after_a = store.match(A_HELD_OUT)
            self.assertEqual((after_a.employee_id, after_a.score, after_a.margin),
                             (match_before["a"].employee_id, match_before["a"].score, match_before["a"].margin))
            self.assertGreater(store.match(B_HELD_OUT).score, .95)  # the other person's reference is untouched
            self.assertEqual(detail(client, first["id"])["camera_faces"], [])
            self.assertEqual(detail(client, first["id"])["faces"], ordinary[first["id"]])
            self.assertEqual(gallery_revision(engine), 5)
            self.assertEqual(store.revision, 5)
            client.json("GET", camera["thumbnail_url"], status=404)
            with Session(engine) as db:
                self.assertIsNone(db.get(EmployeeFace, promoted_a["face_id"]))
                self.assertIsNone(db.get(FaceCollectionOrigin, promoted_a["face_id"]))
                self.assertFalse(db.get(FaceCollectionSample, best.id).promoted)
                self.assertTrue(db.get(FaceCollectionSample, by_seq[11].id).promoted)
            control_db.unchanged("revocation")
            stale = client.json("GET", f"{REPORTS}/{report['id']}")
            self.assertFalse(stale["is_current"])  # the gallery it compared changed
            self.assertEqual(stale["aggregate"], report["aggregate"])  # old numbers are never rewritten
            second_report = client.json("POST", REPORTS, {"request_id": str(uuid4()), "pilot_id": pilot_id}, status=201)
            self.assertTrue(second_report["is_current"])
            self.assertEqual([(row["g1"]["employee_correct"], row["g1"]["distinct_employees_correct"])
                              for row in second_report["aggregate"]["site"]["thresholds"]], [(1, 1)] * 4)
            control_db.unchanged("second report")

            # ---- stop and purge with explicit acknowledgement of the report loss ------------------------------
            self.assertEqual(len(samples(engine)), 12)
            for window in (evaluation, reference):
                path = f"{BASE}/sessions/{window['session_id']}"
                self.assertEqual(client.json("DELETE", path, status=409)["detail"]["code"], "REPORT_DEPENDENCY")
            self.assertEqual(len(samples(engine)), 12)
            self.assertEqual(len(material_files(root)), 12)
            for window in (evaluation, reference):
                client.json("DELETE", f"{BASE}/sessions/{window['session_id']}?acknowledge_report_loss=true", status=204)
            with Session(engine) as db:
                for model_class in (FaceCollectionSession, FaceCollectionGroup, FaceCollectionSample):
                    self.assertEqual(db.scalar(select(func.count()).select_from(model_class)), 0, model_class)
            self.assertEqual(material_files(root), [])
            self.assertEqual(service.material.used_bytes, 0)
            self.assertEqual(client.json("GET", f"{BASE}/sessions"), [])
            client.json("GET", f"{BASE}/samples/{best.id}/image", status=404)
            # The accepted reference of B outlives its source session and works without the collection.
            client.app.state.face_collection = None
            survivor = detail(client, second["id"])
            self.assertEqual([face["id"] for face in survivor["camera_faces"]], [promoted_b["face_id"]])
            self.assertEqual(client.request("GET", survivor["camera_faces"][0]["thumbnail_url"])[0], 200)
            self.assertEqual((store.match(B_HELD_OUT).employee_id, store.revision), (second["id"], 5))
            with Session(engine) as db:
                origin = db.get(FaceCollectionOrigin, promoted_b["face_id"])
                self.assertEqual((origin.employee_id, origin.pilot_id), (second["id"], pilot_id))
                # Saved reports keep their numbers but say the primary data is gone.
                for saved in (report, second_report):
                    row = db.get(FaceCollectionReport, saved["id"])
                    self.assertEqual((row.aggregates, row.is_current, row.reproducible),
                                     (saved["aggregate"], False, False))
            self.assertEqual(gallery_revision(engine), 5)
            control_db.unchanged("purge")
            # The comparison itself must be able to fail: each kind of past record is sensitive to one edit.
            for statement, undo in (
                ("UPDATE attendance_presence_segments SET last_seen_at='2026-12-01 19:00:00.000000' WHERE id=2",
                 "UPDATE attendance_presence_segments SET last_seen_at='2026-12-01 18:00:00.000000' WHERE id=2"),
                ("UPDATE human_visits SET end_reason='EDITED'", "UPDATE human_visits SET end_reason='TRACK_LOST'"),
                ("UPDATE employee_faces SET thumbnail=x'00' WHERE id=%d" % standard_ids[0],
                 None),
            ):
                with engine.begin() as connection:
                    original = connection.exec_driver_sql(
                        "SELECT thumbnail FROM employee_faces WHERE id=?", (standard_ids[0],)).scalar_one()
                    connection.exec_driver_sql(statement)
                with self.assertRaises(AssertionError):
                    control_db.unchanged("deliberate edit")
                with engine.begin() as connection:
                    if undo is None:
                        connection.exec_driver_sql("UPDATE employee_faces SET thumbnail=? WHERE id=?",
                                                   (original, standard_ids[0]))
                    else:
                        connection.exec_driver_sql(undo)
                control_db.unchanged("deliberate edit undone")
            print("control tables compared at", ", ".join(control_db.checkpoints), "->", digest(control_db.baseline)[:16])
            print("compared:", ", ".join(control_db.baseline))


def _transfer_client(engine):
    app = FastAPI()
    app.state.setup_transfer = SetupTransferService(engine, face_model_id=MODEL)
    app.state.embedding_store = EmbeddingStore(MODEL)
    app.include_router(transfer_router)
    return Client(app)


class FacePipelineTransfer(unittest.TestCase):
    def accepted_reference(self, client, fixture, model, store):
        """A real camera reference for B, produced by the real capture -> label -> promote path."""
        service, _engine, _root, _config, clock, _incarnation = fixture
        client.app.include_router(collection_api.router)
        client.app.state.ai_worker = SimpleNamespace(is_alive=lambda: True,
                                                     service=SimpleNamespace(faces=model, store=store))
        _first, second = employees(client, model)
        window, _ = start_window(client, fixture, "REFERENCE")
        shot = Shooter(fixture)
        shot.shoot(1, 1, 70, B_CAMERA)
        row = shot.row(1)
        stop(client, fixture, window["session_id"])
        label_group(client, row.group_id, "EMPLOYEE", second)
        receipt = promote(client, row, promote_body(detail(client, second["id"])))
        return second, receipt

    def test_v8_export_import_into_empty_database_keeps_camera_references(self):
        with api(face_collection_max_bytes=4 * 1024**2) as (client, fixture, model, store), transfer_database() as target:
            source = fixture[1]
            second, receipt = self.accepted_reference(client, fixture, model, store)
            standard_before = control(source)["employee_faces (ordinary photos)"]
            blob = SetupTransferService(source, face_model_id=MODEL).export(PASSWORD)
            wire = decode_transfer(blob, PASSWORD, expected_face_model_id=MODEL).model_dump()
            self.assertEqual(wire["transfer_version"], 8)
            origins = {face["id"]: face["camera_origin"] for face in wire["faces"]}
            self.assertEqual([face_id for face_id, origin in origins.items() if origin], [receipt["face_id"]])
            leaked = json.dumps(wire)
            for hidden in ("pilot", "session", "sample", "track", "report"):
                self.assertNotIn(f'"{hidden}', leaked)

            transfer = _transfer_client(target)
            body, headers = form(blob, request_id=uuid4())
            result = transfer.json("POST", "/api/setup-transfer/import", body=body, headers=headers, status=201)
            self.assertTrue(result["committed"])
            self.assertEqual(result["faces_reencoded"], 0)
            with Session(target) as db:
                imported = db.get(FaceCollectionOrigin, receipt["face_id"])
                self.assertEqual((imported.employee_id, imported.pilot_id, imported.source_sample_id,
                                  imported.source_track_id, imported.crop_sha256),
                                 (second["id"], None, None, None, None))
                with Session(source) as origin_db:
                    original = origin_db.get(FaceCollectionOrigin, receipt["face_id"])
                    self.assertEqual((imported.origin_key, imported.camera_name), (original.origin_key, original.camera_name))
                with Session(source) as origin_db:
                    expected = sorted((face.id, face.employee_id, face.embedding, face.thumbnail)
                                      for face in origin_db.scalars(select(EmployeeFace)))
                self.assertEqual(sorted((face.id, face.employee_id, face.embedding, face.thumbnail)
                                        for face in db.scalars(select(EmployeeFace))), expected)
                for model_class in (FaceCollectionPilot, FaceCollectionSession, FaceCollectionGroup,
                                    FaceCollectionSample, FaceCollectionReport):
                    self.assertEqual(db.scalar(select(func.count()).select_from(model_class)), 0, model_class)
                self.assertEqual(db.scalar(select(AttendanceRuntime.gallery_revision)), 1)
            # The imported camera reference matches without any collection session or material.
            imported_store = transfer.app.state.embedding_store
            self.assertEqual((imported_store.match(B_HELD_OUT).employee_id, imported_store.match(B_STANDARD).employee_id),
                             (second["id"], second["id"]))
            self.assertGreater(imported_store.match(B_HELD_OUT).score, .95)
            self.assertEqual(standard_before, control(source)["employee_faces (ordinary photos)"])

    def test_import_is_refused_with_the_cleanup_code_while_collection_data_exists(self):
        code = "TRANSFER_FACE_COLLECTION_CLEANUP_REQUIRED"
        with api(face_collection_max_bytes=4 * 1024**2) as (client, fixture, model, store), transfer_database() as target:
            source = fixture[1]
            self.accepted_reference(client, fixture, model, store)
            blob = SetupTransferService(source, face_model_id=MODEL).export(PASSWORD)
            # The source itself still holds a session, samples, a pilot and requests.
            busy = _transfer_client(source)
            body, headers = form(blob)
            status = busy.json("GET", "/api/setup-transfer/status", headers={"host": "localhost"})
            self.assertFalse(status["destination_empty"])
            self.assertEqual(status["destination_blocker"], code)
            self.assertEqual(busy.json("POST", "/api/setup-transfer/preview", body=body, headers=headers)
                             ["destination_blocker"], code)
            body, headers = form(blob, request_id=uuid4())
            self.assertEqual(busy.json("POST", "/api/setup-transfer/import", body=body, headers=headers, status=409),
                             {"detail": code})
            with Session(source) as db:
                self.assertEqual(db.scalar(select(func.count()).select_from(FaceCollectionSession)), 1)
                self.assertEqual(db.scalar(select(func.count()).select_from(Employee)), 2)
            # An otherwise empty database with only a leftover pilot is refused the same way, then accepted once that data is explicitly removed.
            with Session(target) as db, db.begin():
                db.add(FaceCollectionPilot(id=str(uuid4()), created_at=datetime(2026, 12, 3), g0_revision=0, g0_faces=[],
                                           active_owners=[], model_id=MODEL, alignment_id="arcface-5pt-112-v1",
                                           min_margin=.1, capture_policy={}))
            cleanup = _transfer_client(target)
            body, headers = form(blob, request_id=uuid4())
            self.assertEqual(cleanup.json("POST", "/api/setup-transfer/import", body=body, headers=headers, status=409),
                             {"detail": code})
            with Session(target) as db:
                self.assertEqual(db.scalar(select(func.count()).select_from(Employee)), 0)
                db.execute(delete(FaceCollectionPilot))  # explicit cleanup of the leftover collection data
                db.commit()
            body, headers = form(blob, request_id=uuid4())
            self.assertTrue(cleanup.json("POST", "/api/setup-transfer/import", body=body, headers=headers,
                                         status=201)["committed"])


def _copied_engine(path: Path):
    engine = create_engine(f"sqlite:///{path.as_posix()}", connect_args={"timeout": 30, "check_same_thread": False})

    @event.listens_for(engine, "connect")
    def foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    return engine


class FacePipelineRestore(unittest.TestCase):
    def test_copied_database_and_material_folder_are_adopted_but_a_foreign_or_unmarked_folder_is_refused(self):
        with collection(face_collection_max_bytes=4 * 1024**2) as fixture, tempfile.TemporaryDirectory() as scratch:
            service, engine, root, config, clock, _incarnation = fixture
            with immediate_session(engine) as db:
                db.add(Employee(id=1, name="Restored owner", created_at=clock()))
            app = FastAPI()
            app.state.face_collection = service
            app.include_router(labels_api.router)
            client = Client(app)
            window = start(service, fixture[5])
            shooter = Shooter(fixture)
            crop = shooter.shoot(1, 1, 70, A_CAMERA)
            row = shooter.row(1)
            clock.now += timedelta(seconds=1)
            service.stop_session(window["session_id"])
            label_group(client, row.group_id, "EMPLOYEE", {"id": 1})
            original = {sample.id: (sample.decision, sample.labeled_employee_id, sample.label_revision,
                                    sample.material_key, sample.crop_sha256) for sample in samples(engine)}
            self.assertEqual(list(original.values())[0][:3], ("EMPLOYEE", 1, 1))
            old_marker, = (root / "material").glob("nmcrop-owner-v1-*")
            service.close()
            with engine.connect() as connection:  # fold the WAL into the main file before copying it
                connection.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)").all()
            engine.dispose()

            moved = Path(scratch) / "restored"
            moved.mkdir()
            copyfile(root / "operator.db", moved / "operator.db")
            copytree(root / "material", moved / "material")
            self.assertNotEqual((root / "material").stat().st_ino, (moved / "material").stat().st_ino)
            restored_engine = _copied_engine(moved / "operator.db")
            restored = FaceCollection(restored_engine, SimpleNamespace(**{**vars(config),
                                      "face_collection_root": moved / "material"}), clock=clock)
            try:
                restored.startup()  # the same call main.open_collection makes
                self.assertEqual({sample.id: (sample.decision, sample.labeled_employee_id, sample.label_revision,
                                              sample.material_key, sample.crop_sha256)
                                  for sample in samples(restored_engine)}, original)
                self.assertEqual(restored.material.read_jpeg(row.material_key), crop.jpeg)
                markers = list((moved / "material").glob("nmcrop-owner-v1-*"))
                self.assertEqual(len(markers), 1)
                self.assertEqual(markers[0].name.split("-")[3], old_marker.name.split("-")[3])  # same database UUID
                self.assertNotEqual(markers[0].name, old_marker.name)  # re-attested to the new folder identity
                self.assertEqual(restored.material.used_bytes, service.material.used_bytes)
            finally:
                restored.close()
                restored_engine.dispose()

            # Wrong DB's folder, and a folder with no marker at all: refused; rows and files stay as they were.
            foreign_uuid = uuid4().hex
            for name, change in (("foreign", lambda folder: next(folder.glob("nmcrop-owner-v1-*")).rename(
                                      folder / f"nmcrop-owner-v1-{foreign_uuid}-1-1")),
                                 ("unmarked", lambda folder: next(folder.glob("nmcrop-owner-v1-*")).rmdir())):
                with self.subTest(folder=name):
                    case = Path(scratch) / name
                    case.mkdir()
                    copyfile(root / "operator.db", case / "operator.db")
                    copytree(root / "material", case / "material")
                    change(case / "material")
                    case_engine = _copied_engine(case / "operator.db")
                    files_before = sorted(path.name for path in (case / "material").iterdir())
                    rows_before = dump(case_engine)
                    refused = FaceCollection(case_engine, SimpleNamespace(**{**vars(config),
                                             "face_collection_root": case / "material"}), clock=clock)
                    try:
                        with self.assertRaises(MaterialUnavailable):
                            refused.startup()
                        self.assertEqual(dump(case_engine), rows_before)
                        self.assertEqual(sorted(path.name for path in (case / "material").iterdir()), files_before)
                        self.assertEqual({sample.id for sample in samples(case_engine)}, set(original))
                    finally:
                        refused.close()
                        case_engine.dispose()


class FacePipelineBackup(unittest.TestCase):
    def test_operator_v11_backup_restores_after_an_interrupted_upgrade_and_then_upgrades_to_v12(self):
        class Interrupted(RuntimeError):
            pass

        with operator_database() as (engine, root):
            committed_late_operator(engine, 11)
            before = dump(engine)
            predecessor = catalog(engine)
            history = old_rows(engine, predecessor)
            self.assertTrue(all(history.values()))

            def interrupt(_conn, _cursor, statement, _args, _context, _many):
                if FIRST_COLLECTION_DDL.match(statement):
                    raise Interrupted

            event.listen(engine, "after_cursor_execute", interrupt)
            try:
                with self.assertRaises(Interrupted):
                    schema.initialize_attendance_schema(engine)
            finally:
                event.remove(engine, "after_cursor_execute", interrupt)
            self.assertEqual(dump(engine), before)  # the failed upgrade left the v11 file exactly as it was
            self.assertEqual(collection_tables(engine), [])
            backup, = (root / "backups").glob("*.db")
            with closing(sqlite3.connect(backup)) as raw:
                register_sqlite_collations(raw)
                self.assertEqual(raw.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                self.assertEqual(raw.execute("SELECT version FROM operator_schema").fetchone(), (11,))

            # Lose the live file: restore only the backup into a fresh location and upgrade there.
            with operator_database() as (restored, restore_root):
                copyfile(backup, restore_root / "operator.db")
                self.assertEqual(dump(restored), before)
                with restored.connect() as connection:
                    self.assertEqual(connection.exec_driver_sql("PRAGMA foreign_key_check").all(), [])
                schema.initialize_attendance_schema(restored)
                assert_operator_current(restored)
                self.assertEqual(old_rows(restored, predecessor), history)
                with restored.connect() as connection:
                    for name in collection_tables(restored):
                        self.assertEqual(connection.exec_driver_sql(f'SELECT count(*) FROM "{name}"').scalar_one(), 0)
                # The original, retried after the interruption, ends in the same catalog.
                engine.dispose()
                schema.initialize_attendance_schema(engine)
                assert_operator_current(engine)
                self.assertEqual(catalog(restored), catalog(engine))


if __name__ == "__main__":
    unittest.main(verbosity=2)
