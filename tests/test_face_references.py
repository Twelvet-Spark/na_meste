"""Camera reference HTTP/SQLite contracts with synthetic crops and no model inference."""
import sys
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import BoundedSemaphore
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from sqlalchemy.orm import Session

from app.ai.face_recognition import EmbeddingStore
from app.api import employees, face_labels, face_references
from app.database.database import get_db, immediate_session
from app.database.models import Employee, EmployeeFace, FaceCollectionOrigin, FaceModelMetadata
from operator_test_support import Client
from test_face_collection_writer import MODEL, capture, collection, jpeg, observed, samples, start
from test_operator_employees import ALIGNMENT, Faces, create, detail, files, gallery_revision, save_faces, vector

BASE = "/api/face-collection"


@contextmanager
def api(**config):
    config = {"face_collection_camera_reference_limit": 5, **config}
    with collection(**config) as fixture:
        service, engine, _root, active, _clock, _incarnation = fixture
        app = FastAPI()
        model, store = Faces(), EmbeddingStore(MODEL)
        with Session(engine) as db:
            store.refresh(db)
        app.state.face_collection = service
        app.state.face_model_id = MODEL
        app.state.face_engine = model
        app.state.embedding_store = store
        app.state.ai_worker = SimpleNamespace(service=SimpleNamespace(faces=model, store=store))
        app.state.enrollment_lock = BoundedSemaphore(1)
        app.state.settings_service = SimpleNamespace(active=active)
        app.include_router(employees.router)
        app.include_router(face_labels.router)
        app.include_router(face_references.router)

        def get_isolated_db():
            with Session(engine) as db:
                yield db

        app.dependency_overrides[get_db] = get_isolated_db
        yield Client(app), fixture, model, store


def record(fixture, dimensions, *, role="REFERENCE", embedding=None):
    service, engine, _root, _active, clock, incarnation = fixture
    session = start(service, incarnation, role=role)
    token = service.capture_token(1, 1)
    for seq, (width, height) in enumerate(dimensions, 1):
        crop = capture(token, clock, seq, width=width)
        assert service.submit(token, replace(crop, native_height=height, track_id=seq,
                                               vector=crop.vector if embedding is None else embedding))
    count = sum(min(width, height) >= 48 for width, height in dimensions)
    return observed(lambda: (rows if len(rows := samples(engine)) == count else None)), session


def label(client, sample, employee, *, expected=0):
    owner = next(row for row in client.json("GET", f"{BASE}/employees")["employees"]
                 if int(row["id"]) == employee["id"])
    return client.json("POST", f"{BASE}/labels", {
        "request_id": str(uuid4()), "group_id": sample.group_id, "decision": "EMPLOYEE",
        "employee_id": owner["id"], "employee_created_at": owner["created_at"],
        "samples": [{"id": sample.id, "label_revision": expected}],
    })


def promote_body(employee, *, label_revision=1):
    return {"request_id": str(uuid4()), "expected_label_revision": label_revision,
            "expected_employee_revision": employee["revision"]}


def promote(client, sample, body, *, status=200):
    return client.json("POST", f"{BASE}/samples/{sample.id}/promote", body, status=status)


def revoke_body(employee, camera_face):
    return {"request_id": str(uuid4()), "expected_employee_revision": employee["revision"],
            "owner_token": camera_face["owner_token"]}


def revoke(client, employee, camera_face, body, *, status=200):
    path = f"/api/employees/{employee['id']}/camera-faces/{camera_face['id']}"
    return client.json("DELETE", path, body, status=status)


class FaceReferences(unittest.TestCase):
    def test_native_size_and_actual_matcher_parity_after_revocation(self):
        with api() as (client, fixture, model, store):
            service, engine, *_ = fixture
            employee = create(client)
            camera_vector = vector(0., 1.)
            rows, session = record(fixture, [(47, 100), (100, 47), (48, 48), (79, 79), (80, 80)],
                                   embedding=camera_vector.tobytes())
            self.assertEqual([(row.native_width, row.native_height) for row in rows], [(48, 48), (79, 79), (80, 80)])
            self.assertEqual(service.list_sessions()[0]["losses"], {"QUALITY_REJECTED": 2})
            self.assertEqual(service.stop_session(session["session_id"])["state"], "STOPPED")
            before = store.match(camera_vector)
            for row in rows:
                self.assertEqual(label(client, row, employee), {"changed": 1})
            self.assertEqual(store.match(camera_vector), before)
            for row in rows:
                body = promote_body(employee)
                receipt = promote(client, row, body)
                self.assertTrue(receipt["committed"] and receipt["published"])
                employee = detail(client, employee["id"])
                self.assertEqual(receipt["employee_revision"], employee["revision"])
                self.assertEqual(receipt["gallery_revision"], employee["gallery_revision"])
                camera = next(face for face in employee["camera_faces"] if face["id"] == receipt["face_id"])
                code, headers, content = client.request("GET", camera["thumbnail_url"])
                self.assertEqual((code, headers[b"cache-control"], content),
                                 (200, b"no-store", service.material.read_jpeg(row.material_key)))
                client.json("GET", camera["thumbnail_url"].replace(f"/{employee['id']}/", "/123456/"), status=404)
                with Session(engine) as db:
                    face = db.get(EmployeeFace, camera["id"])
                    provenance = db.get(FaceModelMetadata, face.id)
                    self.assertEqual((face.embedding, provenance.model_id, provenance.alignment_id),
                                     (camera_vector.tobytes(), MODEL, ALIGNMENT))
                    self.assertEqual(db.get(FaceCollectionOrigin, face.id).source_sample_id, row.id)
            self.assertEqual(model.calls, 1)
            self.assertEqual(store.match(camera_vector).score, 1.)
            self.assertEqual(store.match(camera_vector).employee_id, employee["id"])
            self.assertEqual(employee["faces_count"], 1)
            self.assertEqual(employee["camera_faces_count"], 3)
            client.app.state.face_collection = None
            for camera in employee["camera_faces"]:
                current = detail(client, employee["id"])
                receipt = revoke(client, current, camera, revoke_body(current, camera))
                self.assertTrue(receipt["published"])
                client.json("GET", camera["thumbnail_url"], status=404)
            after = store.match(camera_vector)
            self.assertEqual((after.employee_id, after.score, after.margin), (before.employee_id, before.score, before.margin))
            self.assertTrue(all(not row.promoted and row.label_revision == 1 for row in samples(engine)))

    def test_owner_limit_does_not_count_manual_photos_and_cannot_be_evaded_by_put(self):
        with api() as (client, fixture, _model, _store):
            _service, engine, *_ = fixture
            employee = create(client, photos=files(15))
            rows, _ = record(fixture, [(60, 60)] * 6)
            for row in rows:
                label(client, row, employee)
            for row in rows[:5]:
                promote(client, row, promote_body(employee))
                employee = detail(client, employee["id"])
            self.assertEqual((employee["faces_count"], employee["camera_faces_count"], employee["camera_faces_limit"]), (15, 5, 5))
            self.assertEqual(promote(client, rows[5], promote_body(employee), status=409)["detail"]["code"],
                             "CAMERA_REFERENCE_LIMIT")
            self.assertEqual(gallery_revision(engine), employee["gallery_revision"])
            self.assertEqual(samples(engine)[-1].decision, "EMPLOYEE")
            camera = employee["camera_faces"][0]
            save_faces(client, employee, [camera["id"]], status=422)
            saved = save_faces(client, employee, [employee["faces"][0]["id"]])
            self.assertEqual(saved["faces"], employee["faces"][:1])
            self.assertEqual(saved["camera_faces"], employee["camera_faces"])

    def test_configured_limit_and_confirmed_owner_conflict_keep_the_labels(self):
        with api(face_collection_camera_reference_limit=1) as (client, fixture, model, _store):
            employee = create(client)
            model.observations = [replace(model.observations[0], embedding=vector(0., 1.))]
            other = create(client)
            rows, _ = record(fixture, [(60, 60)] * 3)
            for row, owner in zip(rows, (other, employee, employee)):
                label(client, row, owner)
            conflict = promote(client, rows[0], promote_body(other), status=409)
            self.assertEqual(conflict["detail"]["code"], "CAMERA_REFERENCE_IDENTITY_CONFLICT")
            promote(client, rows[1], promote_body(employee))
            self.assertEqual(promote(client, rows[2], promote_body(employee), status=409)["detail"]["code"],
                             "EMPLOYEE_REVISION_CONFLICT")
            current = detail(client, employee["id"])
            self.assertEqual(current["camera_faces_limit"], 1)
            self.assertEqual(promote(client, rows[2], promote_body(current), status=409)["detail"]["code"],
                             "CAMERA_REFERENCE_LIMIT")

    def test_lost_reply_and_publication_failure_replay_even_after_material_loss(self):
        with api() as (client, fixture, _model, store):
            service, engine, *_ = fixture
            employee = create(client)
            (row,), _ = record(fixture, [(60, 60)])
            label(client, row, employee)
            body = promote_body(employee)
            with patch.object(store, "refresh", side_effect=RuntimeError("unavailable")):
                persisted = promote(client, row, body)
            self.assertTrue(persisted["committed"])
            self.assertFalse(persisted["published"])
            self.assertEqual(gallery_revision(engine), 2)
            self.assertEqual(store.revision, 1)
            service.delete_session(service.list_sessions()[0]["session_id"])
            client.app.state.face_collection = None
            self.assertEqual(promote(client, row, body), {**persisted, "published": True})
            self.assertEqual(store.revision, 2)
            self.assertEqual(promote(client, row, {**body, "expected_label_revision": 2}, status=409)
                             ["detail"]["code"], "REQUEST_CONFLICT")
            employee = detail(client, employee["id"])
            camera, = employee["camera_faces"]
            removal = revoke_body(employee, camera)
            with patch.object(store, "refresh", side_effect=RuntimeError("unavailable")):
                removed = revoke(client, employee, camera, removal)
            self.assertTrue(removed["committed"])
            self.assertFalse(removed["published"])
            self.assertEqual(revoke(client, employee, camera, removal), {**removed, "published": True})
            self.assertEqual(gallery_revision(engine), 3)
            self.assertEqual(store.revision, 3)

    def test_commit_rechecks_label_employee_and_active_model_after_material_read(self):
        for case, expected in (("label", "LABEL_REVISION_CONFLICT"), ("employee", "EMPLOYEE_REVISION_CONFLICT"),
                               ("inactive", "EMPLOYEE_UNAVAILABLE"), ("model", "FACE_MODEL_CONFLICT"),
                               ("alignment", "FACE_MODEL_CONFLICT"),
                               ("conflicting_owner", "CAMERA_REFERENCE_IDENTITY_CONFLICT")):
            with self.subTest(case=case), api() as (client, fixture, model, _store):
                service, engine, *_ = fixture
                employee = create(client)
                (row,), _ = record(fixture, [(60, 60)], embedding=vector(0., 1.).tobytes())
                label(client, row, employee)
                actual_read = service.material.read

                def read_then_change(*args, **kwargs):
                    material = actual_read(*args, **kwargs)
                    if case in ("model", "alignment"):
                        with client.app.state.enrollment_lock:
                            if case == "model":
                                model_id = "b" * 64
                                client.app.state.face_model_id = model_id
                                client.app.state.face_engine = SimpleNamespace(model_id=model_id, alignment_id=ALIGNMENT)
                            else:
                                model.alignment_id = "different"
                    elif case == "conflicting_owner":
                        model.observations = [replace(model.observations[0], embedding=vector(0., 1.))]
                        create(client)
                    else:
                        with immediate_session(engine) as db:
                            if case == "label":
                                sample = db.get(type(row), row.id)
                                sample.decision, sample.labeled_employee_id = "SKIPPED", None
                                sample.label_revision += 1
                            elif case == "employee":
                                db.get(Employee, employee["id"]).revision += 1
                            else:
                                db.get(Employee, employee["id"]).active = False
                    return material

                with patch.object(service.material, "read", side_effect=read_then_change):
                    result = promote(client, row, promote_body(employee), status=409)
                self.assertEqual(result["detail"]["code"], expected)
                self.assertFalse(samples(engine)[0].promoted)
                self.assertEqual(gallery_revision(engine), 2 if case == "conflicting_owner" else 1)

    def test_evaluation_unconfirmed_and_wrong_owner_cannot_mutate(self):
        with api() as (client, fixture, _model, _store):
            employee = create(client)
            (row,), _ = record(fixture, [(60, 60)], role="EVALUATION")
            label(client, row, employee)
            self.assertEqual(promote(client, row, promote_body(employee), status=409)["detail"]["code"],
                             "SAMPLE_NOT_REFERENCE")
        with api() as (client, fixture, _model, _store):
            _service, engine, *_ = fixture
            employee = create(client)
            (row,), _ = record(fixture, [(60, 60)])
            self.assertEqual(promote(client, row, promote_body(employee, label_revision=0), status=409)["detail"]["code"],
                             "SAMPLE_NOT_EMPLOYEE")
            label(client, row, employee)
            path = f"{BASE}/samples/{row.id}/promote"
            body = promote_body(employee)
            client.json("POST", path, body, operator=False, status=403)
            client.json("POST", path, {**body, "employee_id": employee["id"]}, status=422)
            promote(client, row, body)
            self.assertEqual(promote(client, row, promote_body(employee), status=409)["detail"]["code"],
                             "SAMPLE_ALREADY_PROMOTED")
            current = detail(client, employee["id"])
            camera, = current["camera_faces"]
            stale = revoke_body(employee, camera)
            self.assertEqual(revoke(client, current, camera, stale, status=409)["detail"]["code"],
                             "EMPLOYEE_REVISION_CONFLICT")
            wrong = {**revoke_body(current, camera), "owner_token": str(uuid4())}
            self.assertEqual(revoke(client, current, camera, wrong, status=409)["detail"]["code"], "FACE_OWNER_CONFLICT")
            self.assertTrue(samples(engine)[0].promoted)
            self.assertEqual(gallery_revision(engine), 2)

    def test_imported_faces_can_be_removed_with_capture_disabled(self):
        with api(face_collection_enabled=False) as (client, fixture, model, _store):
            _service, engine, *_ = fixture
            client.app.state.face_collection = None
            employee = create(client)
            origin_key = str(uuid4())
            thumbnail = jpeg(35)
            with immediate_session(engine) as db:
                face = EmployeeFace(employee_id=employee["id"], embedding=vector(0., 1.).tobytes(), thumbnail=thumbnail)
                db.add(face)
                db.flush()
                db.add(FaceModelMetadata(face_id=face.id, model_id=MODEL, alignment_id=ALIGNMENT))
                db.add(FaceCollectionOrigin(face_id=face.id, employee_id=employee["id"], origin_key=origin_key))
            employee = client.json("PUT", f"/api/employees/{employee['id']}", {
                "expected_revision": employee["revision"], "active": False,
            })
            camera, = employee["camera_faces"]
            self.assertEqual(camera["owner_token"], origin_key)
            self.assertEqual(client.request("GET", camera["thumbnail_url"])[2], thumbnail)
            removal = revoke(client, employee, camera, revoke_body(employee, camera))
            self.assertIsNone(removal["sample_id"])
            self.assertTrue(removal["committed"] and removal["published"])
            current = detail(client, employee["id"])
            self.assertEqual(current["camera_faces"], [])
            self.assertEqual(current["faces"], employee["faces"])
            self.assertEqual(model.calls, 1)

    def test_expired_or_corrupted_material_is_not_admitted(self):
        for case in ("expired", "damaged"):
            with self.subTest(case=case), api() as (client, fixture, _model, _store):
                _service, engine, root, _config, clock, _incarnation = fixture
                employee = create(client)
                (row,), _ = record(fixture, [(60, 60)])
                label(client, row, employee)
                if case == "expired":
                    clock.now = samples(engine)[0].expires_at
                else:
                    path = root / "material" / f"nmcrop-{row.material_key}.fcm"
                    payload = bytearray(path.read_bytes())
                    payload[120] ^= 1
                    path.write_bytes(payload)
                self.assertEqual(promote(client, row, promote_body(employee), status=409)["detail"]["code"],
                                 "SAMPLE_UNAVAILABLE")
                self.assertEqual(detail(client, employee["id"])["camera_faces"], [])
                self.assertEqual(gallery_revision(engine), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
