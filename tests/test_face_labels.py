"""Camera-face labeling over ASGI with synthetic crops and temporary SQLite."""
import sys
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlencode
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from sqlalchemy.exc import IntegrityError

from app.api.face_labels import router
from app.database.database import immediate_session, read_snapshot
from app.database.models import (
    Employee, EmployeeFace, FaceCollectionGroup, FaceCollectionOrigin, FaceCollectionReport,
    FaceCollectionReportInput, FaceCollectionSession,
)
from operator_test_support import Client
from test_face_collection_writer import capture, collection, commit_unrelated_metadata, observed, samples, start

API = "/api/face-collection"
LARGE_ID = 2**53 + 1


class FaceLabelsAPI(unittest.TestCase):
    def setUp(self):
        self.service, self.engine, self.root, _, self.clock, self.incarnation = self.enterContext(collection())
        self.app = FastAPI()
        self.app.state.face_collection = self.service
        self.app.include_router(router)
        self.client = Client(self.app)
        with immediate_session(self.engine) as db:
            db.add_all([
                Employee(id=1, name="Анна", created_at=self.clock()),
                Employee(id=LARGE_ID, name="Яна", created_at=self.clock()),
                Employee(id=3, name="Бывший сотрудник", active=False, created_at=self.clock()),
            ])

    def window(self, role="REFERENCE"):
        return start(self.service, self.incarnation, role=role)["session_id"]

    def add_capture(self, seq, *, track=1, candidate_id=None, width=60):
        token = self.service.capture_token(1, 1)
        shot = replace(capture(token, self.clock, seq, width=width), track_id=track,
                       best_candidate_id=candidate_id, best_score=.8 if candidate_id is not None else None)
        assert self.service.submit(token, shot)
        row = observed(lambda: next((row for row in samples(self.engine) if row.seq == seq), None))
        return row, shot.jpeg

    def groups(self, **filters):
        return self.client.json("GET", f"{API}/groups?{urlencode(filters)}")

    def cards(self, group_id):
        return self.client.json("GET", f"{API}/groups/{group_id}/samples")["samples"]

    def image(self, row):
        return self.client.request("GET", f"{API}/samples/{row.id}/image")

    def people(self):
        return {p["id"]: p for p in self.client.json("GET", f"{API}/employees")["employees"]}

    def body(self, *rows, decision="NON_EMPLOYEE", employee=None):
        data = dict(request_id=str(uuid4()), group_id=rows[0].group_id, decision=decision,
                    samples=[dict(id=row.id, label_revision=row.label_revision) for row in rows])
        if employee is not None:
            data.update(employee_id=employee["id"], employee_created_at=employee["created_at"])
        return data

    def label(self, data, **kwargs):
        return self.client.json("POST", f"{API}/labels", data, **kwargs)

    def conflict(self, data, code):
        self.assertEqual(self.label(data, status=409)["detail"]["code"], code)

    def test_real_routes_require_collection_and_label_origin(self):
        self.app.state.face_collection = None
        for path in ("groups", f"groups/{uuid4()}/samples", f"samples/{uuid4()}/image", "employees", "candidates"):
            self.client.json("GET", f"{API}/{path}", status=503)
        self.app.state.face_collection = self.service
        self.window()
        row, _ = self.add_capture(1)
        body = self.body(row)
        self.label(body, status=403, operator=False)
        self.label(body, status=403, headers={"Origin": "http://other.example"})
        self.assertEqual(self.cards(row.group_id)[0]["label_revision"], 0)
        self.assertEqual(self.label(body, headers={"Origin": "http://test"}), {"changed": 1})

    def test_explicit_selection_rejects_duplicate_ids_and_missing_employee_identity(self):
        self.window()
        row, _ = self.add_capture(1)
        self.label(self.body(row, row), status=422)
        self.label({**self.body(row, decision="EMPLOYEE"), "employee_id": 1}, status=422)
        self.label(self.body(row, employee=self.people()["1"]), status=422)
        self.assertEqual(self.cards(row.group_id)[0]["label_revision"], 0)

    def test_candidate_and_status_filters_are_applied_before_cursor(self):
        session = self.window()
        late, _ = self.add_capture(1, track=1, candidate_id=LARGE_ID, width=70)
        mixed, _ = self.add_capture(2, track=1, candidate_id=1)
        early, _ = self.add_capture(3, track=2, candidate_id=1)
        none, _ = self.add_capture(4, track=3)
        self.label(self.body(early, decision="SKIPPED"))
        # The historical name stays searchable after this employee is removed.
        with immediate_session(self.engine) as db:
            db.delete(db.get(Employee, LARGE_ID))
        options = self.client.json("GET", f"{API}/candidates?session_id={session}")["candidates"]
        self.assertEqual([option["name"] for option in options], ["Анна", "Яна"])
        first = self.groups(camera_id=1, session_id=session, limit=1)
        self.assertEqual(first["groups"][0]["id"], early.group_id)
        second = self.groups(camera_id=1, session_id=session, limit=1, cursor=first["next_cursor"])
        self.assertEqual([(g["id"], g["count"], g["candidate_name"]) for g in second["groups"]],
                         [(late.group_id, 2, "Яна")])
        last = self.groups(camera_id=1, session_id=session, limit=1, cursor=second["next_cursor"])
        self.assertEqual([g["id"] for g in last["groups"]], [none.group_id])
        self.assertIsNone(last["next_cursor"])
        match = self.groups(candidate_id=options[0]["id"], status="UNLABELED", limit=1)
        self.assertEqual([g["id"] for g in match["groups"]], [mixed.group_id])
        self.assertEqual([g["id"] for g in self.groups(candidate_id="none")["groups"]], [none.group_id])
        self.assertEqual(self.groups(camera_id=2)["groups"], [])
        self.assertEqual(self.groups(session_id=str(uuid4()))["groups"], [])
        self.client.json("GET", f"{API}/groups?cursor=invalid", status=422)
        self.assertEqual([card["id"] for card in self.cards(late.group_id)], [late.id, mixed.id])
        focused = self.groups(group_id=late.group_id, candidate_id=options[0]["id"], status="UNLABELED")
        self.assertEqual([(g["id"], g["count"]) for g in focused["groups"]], [(late.group_id, 2)])
        self.assertIsNone(focused["next_cursor"])
        self.assertEqual(self.groups(group_id=early.group_id, status="UNLABELED"),
                         {"groups": [], "next_cursor": None})

    def test_candidate_options_isolate_reused_employee_ids_across_pilots(self):
        first = self.window()
        original, _ = self.add_capture(1, candidate_id=LARGE_ID)
        self.clock.now += timedelta(seconds=1)
        self.service.stop_session(first)
        with immediate_session(self.engine) as db:
            db.delete(db.get(Employee, LARGE_ID))
            db.flush()
            db.add(Employee(id=LARGE_ID, name="Юлия", created_at=self.clock()))
        second = self.window()
        newer, _ = self.add_capture(2, candidate_id=LARGE_ID)
        choices = {item["name"]: item for item in self.client.json("GET", f"{API}/candidates")["candidates"]}
        self.assertEqual(set(choices), {"Юлия", "Яна"})
        prior, later = choices["Яна"], choices["Юлия"]
        self.assertEqual(prior["employee_id"], later["employee_id"])
        self.assertEqual(prior["employee_id"], str(LARGE_ID))
        self.assertLess(prior["pilot_started_at"], later["pilot_started_at"])
        self.assertNotEqual(prior["id"], later["id"])
        self.assertEqual([g["id"] for g in self.groups(candidate_id=prior["id"])["groups"]], [original.group_id])
        self.assertEqual([g["id"] for g in self.groups(candidate_id=later["id"])["groups"]], [newer.group_id])
        self.assertEqual(self.groups(session_id=second, candidate_id=prior["id"])["groups"], [])
        self.client.json("GET", f"{API}/groups?candidate_id={LARGE_ID}", status=422)

    def test_evaluation_guesses_do_not_affect_any_visible_order_filter_or_metadata(self):
        reference = start(self.service, self.incarnation)
        self.add_capture(4, track=4, candidate_id=LARGE_ID)
        key = self.client.json("GET", f"{API}/candidates")["candidates"][0]["id"]
        self.clock.now += timedelta(seconds=1)
        self.service.stop_session(reference["session_id"])
        session = start(self.service, self.incarnation, role="EVALUATION", pilot_id=reference["pilot_id"])["session_id"]
        a, _ = self.add_capture(1, track=1, candidate_id=LARGE_ID)
        b, _ = self.add_capture(2, track=2, candidate_id=1)
        c, _ = self.add_capture(3, track=3)
        self.assertEqual(self.client.json("GET", f"{API}/candidates?session_id={session}"), {"candidates": []})
        for candidate in (key, "none"):
            self.assertEqual(self.groups(session_id=session, candidate_id=candidate), {"groups": [], "next_cursor": None})
        cursor = None
        for group_id in sorted((a.group_id, b.group_id, c.group_id)):
            page = self.groups(session_id=session, limit=1, **({"cursor": cursor} if cursor else {}))
            group, = page["groups"]
            self.assertEqual((group["id"], group["role"], group["candidate_name"]), (group_id, "EVALUATION", None))
            card, = self.cards(group_id)
            self.assertIsNone(card["candidate_name"])
            self.assertEqual(set(card), {"id", "group_id", "label_revision", "decision", "labeled_employee_id",
                                         "native_width", "native_height", "sharpness", "det_score", "captured_at",
                                         "candidate_name", "promoted", "labeled_employee_name"})
            cursor = page["next_cursor"]
        self.assertIsNone(cursor)
        self.label(self.body(a, decision="SKIPPED"))
        self.assertIsNone(self.cards(a.group_id)[0]["candidate_name"])

    def test_mixed_track_conflicts_roll_back_and_committed_retry_is_durable(self):
        session = self.window()
        selected, _ = self.add_capture(1)
        unselected, _ = self.add_capture(2)
        other, _ = self.add_capture(3, track=2)
        owner = self.people()["1"]
        state = self.attendance_state()
        self.conflict(self.body(selected, other), "LABEL_CONFLICT")
        self.assertEqual(self.label(self.body(selected, decision="SKIPPED")), {"changed": 1})
        stale = self.body(unselected, selected)
        self.conflict(stale, "LABEL_CONFLICT")
        self.assertEqual([(c["decision"], c["label_revision"]) for c in self.cards(selected.group_id)],
                         [("SKIPPED", 1), ("UNLABELED", 0)])
        correct = self.body(replace_label(selected, 1), decision="EMPLOYEE", employee=owner)
        self.assertEqual(self.label(correct), {"changed": 1})
        self.assertEqual(self.label(correct), {"changed": 1})
        self.conflict({**correct, "employee_id": str(LARGE_ID)}, "REQUEST_CONFLICT")
        self.assertEqual([(c["decision"], c["label_revision"], c["labeled_employee_id"]) for c in self.cards(selected.group_id)],
                         [("EMPLOYEE", 2, "1"), ("UNLABELED", 0, None)])
        self.assertEqual(self.attendance_state(), state)
        self.service.delete_session(session)
        self.assertEqual(self.label(correct), {"changed": 1})
        self.conflict({**stale, "samples": correct["samples"]}, "LABEL_CONFLICT")

    def test_reconfirming_identical_label_does_not_change_revision_expiry_or_report(self):
        session = self.window("EVALUATION")
        selected, _ = self.add_capture(1)
        other, _ = self.add_capture(2)
        self.label(self.body(selected))
        before, _ = samples(self.engine)
        with immediate_session(self.engine) as db:
            report_id = str(uuid4())
            db.add(FaceCollectionReport(id=report_id, pilot_id=db.get(FaceCollectionSession, session).pilot_id,
                   input_sha256="a" * 64, input_manifest={}, aggregates={}, created_at=self.clock()))
            db.flush()
            db.add(FaceCollectionReportInput(report_id=report_id, sample_id=selected.id, label_revision=1))
        self.clock.now += timedelta(seconds=1)
        self.service.config.face_collection_labeled_days += 1
        fresh = self.body(replace_label(selected, 1))
        self.assertEqual(self.label(fresh), {"changed": 0})
        self.assertEqual(self.label(fresh), {"changed": 0})
        self.conflict({**fresh, "decision": "SKIPPED"}, "REQUEST_CONFLICT")
        self.conflict(self.body(selected, other), "LABEL_CONFLICT")
        self.assertEqual(self.label(self.body(replace_label(selected, 1), other)), {"changed": 1})
        unchanged, changed = samples(self.engine)
        self.assertEqual((unchanged.label_revision, unchanged.labeled_at, unchanged.expires_at),
                         (1, before.labeled_at, before.expires_at))
        self.assertEqual((changed.decision, changed.label_revision), ("NON_EMPLOYEE", 1))
        report = read_snapshot(self.engine, lambda db: db.get(FaceCollectionReport, report_id))
        self.assertTrue(report.is_current and report.reproducible)

    def test_employee_identity_rechecked_after_jpeg_io_without_a_db_write_lock(self):
        self.window()
        row, _ = self.add_capture(1)
        people = self.people()
        assert set(people) == {"1", str(LARGE_ID)}
        body = self.body(row, decision="EMPLOYEE", employee=people[str(LARGE_ID)])
        original_read = self.service.material.read_jpeg

        def deactivate_during_read(*args, **kwargs):
            result = original_read(*args, **kwargs)
            commit_unrelated_metadata(self.engine, f"UPDATE employees SET active=0 WHERE id={LARGE_ID}")
            return result

        with patch.object(self.service.material, "read_jpeg", side_effect=deactivate_during_read):
            self.conflict(body, "EMPLOYEE_UNAVAILABLE")
        with immediate_session(self.engine) as db:
            db.delete(db.get(Employee, LARGE_ID))
            db.flush()
            db.add(Employee(id=LARGE_ID, name="Другой сотрудник", active=True,
                            created_at=self.clock() + timedelta(microseconds=1)))
        self.conflict(body, "EMPLOYEE_UNAVAILABLE")
        self.assertEqual(self.cards(row.group_id)[0]["label_revision"], 0)
        corrected = self.body(row, decision="EMPLOYEE", employee=self.people()[str(LARGE_ID)])
        self.assertEqual(self.label(corrected), {"changed": 1})
        self.assertEqual(self.cards(row.group_id)[0]["labeled_employee_id"], str(LARGE_ID))
        commit_unrelated_metadata(self.engine, f"UPDATE employees SET active=0 WHERE id={LARGE_ID}")
        self.assertNotIn(str(LARGE_ID), self.people())
        self.assertEqual(self.cards(row.group_id)[0]["labeled_employee_name"], "Другой сотрудник")

    def test_database_abort_rolls_back_both_rows_and_does_not_commit_a_receipt(self):
        self.window()
        a, _ = self.add_capture(1)
        b, _ = self.add_capture(2)
        body = self.body(a, b)
        last = max(a.id, b.id)
        with self.engine.begin() as connection:
            connection.exec_driver_sql(f"""
                CREATE TRIGGER test_abort_second_label AFTER UPDATE OF label_revision ON face_collection_samples
                WHEN NEW.id = '{last}' BEGIN SELECT RAISE(ABORT, 'test rollback'); END
            """)
        with self.assertRaises(IntegrityError):
            self.label(body)
        self.assertEqual([c["label_revision"] for c in self.cards(a.group_id)], [0, 0])
        with self.engine.begin() as connection:
            connection.exec_driver_sql("DROP TRIGGER test_abort_second_label")
        self.assertEqual(self.label(body), {"changed": 2})
        self.assertEqual(self.label({**body, "samples": body["samples"][::-1]}), {"changed": 2})
        self.assertEqual([(c["decision"], c["label_revision"]) for c in self.cards(a.group_id)],
                         [("NON_EMPLOYEE", 1), ("NON_EMPLOYEE", 1)])

    def test_expired_and_replaced_crops_never_return_an_image_or_accept_a_label(self):
        self.service.config.face_collection_top_n = 1
        self.service.config.face_collection_unlabeled_days = 1
        self.window()
        old, jpeg = self.add_capture(1)
        status, headers, data = self.image(old)
        self.assertEqual((status, headers[b"content-type"], headers[b"cache-control"], data),
                         (200, b"image/jpeg", b"no-store", jpeg))
        new, _ = self.add_capture(2, width=90)
        self.assertEqual(self.image(old)[0], 404)
        self.conflict(self.body(old), "LABEL_CONFLICT")
        self.clock.now = new.expires_at
        self.assertEqual(self.image(new)[0], 404)
        self.assertEqual(self.groups()["groups"], [])
        self.conflict(self.body(new), "LABEL_CONFLICT")

    def test_missing_or_wrong_file_rejects_whole_selection(self):
        self.window()
        intact, _ = self.add_capture(1)
        missing, _ = self.add_capture(2)
        store = self.root / "material"
        target = store / f"nmcrop-{missing.material_key}.fcm"
        wrong_crop = (store / f"nmcrop-{intact.material_key}.fcm").read_bytes()
        self.assertEqual(len(wrong_crop), missing.material_bytes)
        with self.service.storage_guard():
            target.write_bytes(wrong_crop)
        status, headers, _ = self.image(missing)
        self.assertEqual((status, headers[b"cache-control"]), (404, b"no-store"))
        body = self.body(intact, missing)
        self.conflict(body, "LABEL_CONFLICT")
        with self.service.storage_guard():
            target.unlink()
        self.assertEqual(self.image(missing)[0], 404)
        self.conflict(body, "LABEL_CONFLICT")
        self.assertEqual([c["label_revision"] for c in self.cards(intact.group_id)], [0, 0])

    def test_promoted_label_is_locked_until_camera_origin_is_removed(self):
        self.window()
        row, _ = self.add_capture(1)
        self.label(self.body(row, decision="EMPLOYEE", employee=self.people()["1"]))
        with immediate_session(self.engine) as db:
            group = db.get(FaceCollectionGroup, row.group_id)
            face = EmployeeFace(employee_id=1, embedding=bytes(2048))
            db.add(face)
            db.flush()
            face_id = face.id
            db.add(FaceCollectionOrigin(face_id=face_id, employee_id=1, origin_key=str(uuid4()),
                   pilot_id=db.get(FaceCollectionSession, group.session_id).pilot_id, source_sample_id=row.id,
                   source_track_id=group.track_key_id, crop_sha256=row.crop_sha256, camera_name=row.camera_name,
                   created_at=self.clock()))
        correction = self.body(replace_label(row, 1))
        self.conflict(correction, "SAMPLE_PROMOTED")
        self.assertTrue(self.cards(row.group_id)[0]["promoted"])
        with immediate_session(self.engine) as db:
            db.delete(db.get(FaceCollectionOrigin, face_id))
        self.assertEqual(self.label(correction), {"changed": 1})
        self.assertFalse(self.cards(row.group_id)[0]["promoted"])

    def attendance_state(self):
        state_queries = ("SELECT * FROM attendance_runtime", "SELECT * FROM attendance_presence_segments",
                         "SELECT * FROM human_visits", "SELECT * FROM human_visit_events", "SELECT * FROM employee_faces")
        return read_snapshot(self.engine, lambda db: [db.connection().exec_driver_sql(sql).all() for sql in state_queries])


def replace_label(row, revision):
    return SimpleNamespace(id=row.id, group_id=row.group_id, label_revision=revision)


if __name__ == "__main__":
    unittest.main(verbosity=2)
