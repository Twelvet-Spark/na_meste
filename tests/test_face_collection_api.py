"""Face collection HTTP and baseline contracts using temporary SQLite only."""
import sys
import unittest
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.ai.face_detector import ALIGNMENT_ID
from app.ai.face_recognition import EmbeddingStore
from app.api.face_collection import router
from app.database.database import read_snapshot
from app.database.models import (
    AttendanceRuntime, Camera, CameraProfile, Employee, EmployeeFace, FaceCollectionPilot, FaceModelMetadata,
)
from app.services.face_baseline import snapshot
from app.services.face_collection import FaceCollection
from operator_test_support import Client
from test_operator_storage import database, schema

SESSIONS = "/api/face-collection/sessions"
MODEL_ID = "a" * 64
CAMERA_ID = (1 << 53) + 1
SOURCE_REVISION = (1 << 53) + 3
NOW = datetime(2026, 12, 4, 10)
VECTOR = pack("<512f", 1., *([0.] * 511))
OTHER_VECTOR = pack("<512f", 0., 1., *([0.] * 510))


class FaceCollectionAPI(unittest.TestCase):
    def setUp(self):
        self.engine, root = self.enterContext(database())
        schema.initialize_attendance_schema(self.engine)
        self.config = SimpleNamespace(
            ai_enabled=True, face_collection_enabled=True, face_collection_root=root / "collection",
            face_collection_max_bytes=1024**2, face_collection_min_free_bytes=0,
            face_collection_top_n=3, face_collection_unlabeled_days=7, face_collection_labeled_days=30,
            live_face_min_size=37, live_face_margin=.16, min_recognition_confidence=.59,
            min_confirmations=3, face_recognition_retry_interval=.5,
            live_face_window=2., live_face_recheck_interval=2.,
        )
        with Session(self.engine) as db, db.begin():
            db.add(Camera(id=CAMERA_ID, name="Original camera", nvr_host="unused", username="camera-user",
                          password="camera-password", channel=1, enabled=True))
            db.flush()
            db.add(CameraProfile(camera_id=CAMERA_ID, ai_enabled=True, time_tracking=False,
                                 source_revision=SOURCE_REVISION))
            self.camera = {
                "camera_id": CAMERA_ID,
                "incarnation": db.scalar(text("SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=:id"),
                                         {"id": CAMERA_ID}),
                "source_revision": SOURCE_REVISION,
            }
        with Session(self.engine) as db:
            self.store = EmbeddingStore(MODEL_ID)
            self.store.refresh(db)
        self.now = NOW
        self.connected = True
        self.collection = FaceCollection(self.engine, self.config, clock=lambda: self.now,
                                         is_connected=lambda _id, _revision: self.connected)
        self.collection.startup()
        self.addCleanup(self.collection.close)
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.state.face_collection = self.collection
        self.app.state.face_model_id = MODEL_ID
        self.app.state.ai_worker = SimpleNamespace(
            is_alive=lambda: True,
            service=SimpleNamespace(faces=SimpleNamespace(model_id=MODEL_ID, alignment_id=ALIGNMENT_ID), store=self.store),
        )
        self.client = Client(self.app)

    def body(self, **overrides):
        return {"request_id": str(uuid4()), "role": "REFERENCE", "duration_minutes": 5,
                "cameras": [self.camera], **overrides}

    def test_lifecycle_preserves_source_tokens_and_stop_is_idempotent(self):
        started = self.client.json("POST", SESSIONS, self.body(), status=201)
        session_url = f"{SESSIONS}/{started['session_id']}"
        self.assertEqual(set(started), {"session_id", "pilot_id"})
        current, = self.client.json("GET", SESSIONS, operator=False)
        self.assertEqual(current["session_id"], started["session_id"])
        self.assertEqual(current["pilot_id"], started["pilot_id"])
        self.assertEqual(current["state"], "ACTIVE")
        self.assertEqual(current["role"], "REFERENCE")
        self.assertEqual(current["remaining_seconds"], 300)
        self.assertEqual(datetime.fromisoformat(current["end_utc"]) - datetime.fromisoformat(current["start_utc"]),
                         timedelta(minutes=5))
        camera, = current["cameras"]
        self.assertEqual({key: camera[key] for key in self.camera}, self.camera)
        self.assertEqual(camera["camera_name"], "Original camera")
        self.assertNotIn("password", camera)
        self.now += timedelta(seconds=1)
        self.connected = False
        paused, = self.client.json("GET", SESSIONS)
        self.assertEqual((paused["state"], paused["reason"], paused["remaining_seconds"]),
                         ("PAUSED", "CAMERA_OFFLINE", 299))
        self.assertEqual(paused["cameras"][0]["state"], "PAUSED")
        self.connected = True
        self.assertEqual(self.client.json("GET", SESSIONS)[0]["state"], "ACTIVE")
        stopped = self.client.json("POST", session_url + "/stop")
        self.assertEqual(stopped["state"], "STOPPED")
        self.assertEqual(stopped, self.client.json("POST", session_url + "/stop"))
        self.client.json("DELETE", session_url, status=204)
        self.assertEqual(self.client.json("GET", SESSIONS), [])
        self.client.json("POST", session_url + "/stop", status=404)

    def test_mutations_require_operator_and_absent_collection_has_no_read_endpoint(self):
        session_url = f"{SESSIONS}/{uuid4()}"
        for method, url, payload in (("POST", SESSIONS, self.body()), ("POST", session_url + "/stop", None),
                                     ("DELETE", session_url, None)):
            with self.subTest(method=method, url=url):
                self.client.json(method, url, payload, status=403, operator=False)
                self.client.json(method, url, payload, status=403, headers={"Origin": "https://elsewhere.invalid"})
        self.app.state.face_collection = None
        self.client.json("GET", SESSIONS, status=503)
        self.client.json("POST", SESSIONS, self.body(), status=503)
        self.client.json("POST", session_url + "/stop", status=503)
        self.client.json("DELETE", session_url, status=503)

    def test_replay_survives_missing_runtime_and_changed_body_conflicts(self):
        request = self.body()
        started = self.client.json("POST", SESSIONS, request, status=201)
        self.app.state.ai_worker = None
        self.assertEqual(self.client.json("POST", SESSIONS, request, status=201), started)
        self.client.json("POST", SESSIONS, {**request, "duration_minutes": 6}, status=409)
        self.client.json("POST", SESSIONS, self.body(), status=503)
        self.assertEqual([row["session_id"] for row in self.client.json("GET", SESSIONS)], [started["session_id"]])

    def test_invalid_payload_does_not_create_any_sessions(self):
        for custom in (
            {"request_id": "not-a-uuid"}, {"request_id": None}, {"pilot_id": "not-a-uuid"},
            {"role": "reference"}, {"duration_minutes": 0}, {"duration_minutes": 481},
            {"duration_minutes": "5"}, {"duration_minutes": True}, {"duration_minutes": 5.0},
            {"cameras": []}, {"cameras": [self.camera, self.camera]}, {"extra": "not accepted"},
        ):
            with self.subTest(custom=custom):
                self.client.json("POST", SESSIONS, self.body(**custom), status=422)
        for field, value in (("camera_id", 0), ("camera_id", True), ("camera_id", 1 << 63),
                             ("incarnation", "INVALID"), ("source_revision", "1"),
                             ("source_revision", 0), ("source_revision", 1 << 63)):
            with self.subTest(field=field, value=value):
                self.client.json("POST", SESSIONS, self.body(cameras=[{**self.camera, field: value}]), status=422)
        self.assertEqual(self.client.json("GET", SESSIONS), [])

    def test_stale_source_rejects_entire_selection(self):
        with Session(self.engine) as db, db.begin():
            db.add(Camera(id=2, name="Other camera", nvr_host="unused", username="u", password="p", channel=2))
            db.flush()
            db.add(CameraProfile(camera_id=2, ai_enabled=True, time_tracking=False))
            current_incarnation = db.scalar(text("SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=2"))
        cameras = [self.camera, {"camera_id": 2, "incarnation": current_incarnation, "source_revision": 2}]
        self.client.json("POST", SESSIONS, self.body(cameras=cameras), status=409)
        other_incarnation = ("1" if current_incarnation[0] == "0" else "0") + current_incarnation[1:]
        cameras[1].update(incarnation=other_incarnation, source_revision=1)
        self.client.json("POST", SESSIONS, self.body(cameras=cameras), status=409)
        self.assertEqual(self.client.json("GET", SESSIONS), [])
        self.client.json("POST", SESSIONS, self.body(), status=201)

    def test_baseline_excludes_invalid_incompatible_and_inactive_faces_and_is_fixed(self):
        with Session(self.engine) as db, db.begin():
            db.add_all([Employee(id=i, name=f"Employee {i}", active=i != 3) for i in (3, 2, 1)])
            db.flush()
            for face_id, owner, vector, model, alignment in (
                (17, 1, VECTOR, MODEL_ID, ALIGNMENT_ID),
                (21, 1, VECTOR, None, None),
                (22, 1, VECTOR, "b" * 64, ALIGNMENT_ID),
                (23, 1, VECTOR, MODEL_ID, "wrong-alignment"),
                (24, 1, bytes(len(VECTOR)), MODEL_ID, ALIGNMENT_ID),
                (25, 3, VECTOR, MODEL_ID, ALIGNMENT_ID),
            ):
                db.add(EmployeeFace(id=face_id, employee_id=owner, embedding=vector))
                db.flush()
                if model is not None:
                    db.add(FaceModelMetadata(face_id=face_id, model_id=model, alignment_id=alignment))
            db.get(AttendanceRuntime, 1).gallery_revision = 11
        with Session(self.engine) as db:
            self.store.refresh(db)
        started = self.client.json("POST", SESSIONS, self.body(), status=201)
        self.now += timedelta(seconds=1)
        self.client.json("POST", f"{SESSIONS}/{started['session_id']}/stop")
        with Session(self.engine) as db:
            baseline = db.get(FaceCollectionPilot, started["pilot_id"])
            self.assertEqual(baseline.g0_revision, 11)
            self.assertEqual(baseline.model_id, MODEL_ID)
            self.assertEqual(baseline.alignment_id, ALIGNMENT_ID)
            self.assertEqual(baseline.min_margin, .16)
            self.assertEqual(baseline.g0_faces,
                             [{"face_id": 17, "employee_id": 1, "embedding_sha256": sha256(VECTOR).hexdigest()}])
            self.assertEqual([owner["employee_id"] for owner in baseline.active_owners], [1, 2])
            self.assertEqual(baseline.capture_policy["min_face_size"], 48)
            self.assertEqual(baseline.capture_policy["live_threshold"], .59)

        with Session(self.engine) as db, db.begin():
            db.get(EmployeeFace, 17).embedding = OTHER_VECTOR
            db.get(AttendanceRuntime, 1).gallery_revision = 12
        continuation = self.body(role="EVALUATION", pilot_id=started["pilot_id"])
        stale = self.client.json("POST", SESSIONS, continuation, status=503)
        self.assertEqual(stale["detail"]["code"], "GALLERY_UNAVAILABLE")
        with Session(self.engine) as db:
            self.store.refresh(db)
        changed = self.snapshot()
        self.assertEqual(changed["g0_faces"][0]["embedding_sha256"], sha256(OTHER_VECTOR).hexdigest())
        incompatible = self.client.json("POST", SESSIONS, continuation, status=409)
        self.assertEqual(incompatible["detail"]["code"], "BASELINE_CHANGED")
        with Session(self.engine) as db:
            baseline = db.scalars(select(FaceCollectionPilot)).one()
            self.assertEqual(baseline.g0_revision, 11)
            self.assertEqual(baseline.g0_faces[0]["embedding_sha256"], sha256(VECTOR).hexdigest())

    def test_operator_threshold_change_makes_pilot_windows_incomparable(self):
        original = self.client.json("POST", SESSIONS, self.body(), status=201)
        self.now += timedelta(seconds=1)
        self.client.json("POST", f"{SESSIONS}/{original['session_id']}/stop")
        self.config.live_face_min_size = 64
        self.assertEqual(self.snapshot()["capture_policy"]["min_face_size"], 64)
        self.config.live_face_min_size = 37
        self.config.min_recognition_confidence = .62
        self.client.json("POST", SESSIONS, self.body(role="EVALUATION", pilot_id=original["pilot_id"]), status=409)
        self.config.min_recognition_confidence = .59
        second = self.client.json("POST", SESSIONS, self.body(role="EVALUATION", pilot_id=original["pilot_id"]),
                                  status=201)
        self.assertEqual(second["pilot_id"], original["pilot_id"])

    def test_reused_active_owner_id_changes_baseline_even_without_a_face(self):
        with Session(self.engine) as db, db.begin():
            db.add(Employee(id=7, name="Original employee", active=True, created_at=NOW))
        baseline = self.snapshot()
        with Session(self.engine) as db, db.begin():
            db.get(Employee, 7).name = "Changed spelling"
        self.assertEqual(self.snapshot()["active_owners"], baseline["active_owners"])
        with Session(self.engine) as db, db.begin():
            db.delete(db.get(Employee, 7))
            db.flush()
            db.add(Employee(id=7, name="Different employee", active=True, created_at=NOW + timedelta(seconds=1)))
        self.assertNotEqual(self.snapshot()["active_owners"], baseline["active_owners"])

    def snapshot(self):
        return read_snapshot(self.engine, lambda db: snapshot(db, MODEL_ID, self.config))


if __name__ == "__main__":
    unittest.main(verbosity=2)
