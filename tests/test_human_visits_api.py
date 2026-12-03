"""Read-only visit HTTP contracts on isolated SQLite; no models/devices/lifespan.

Run: .venv/Scripts/python.exe tests/test_human_visits_api.py
Controller owns execution during the shared-checkout integration wave.
"""
import base64
import hashlib
import json
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from uuid import UUID, uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI
from sqlalchemy.orm import Session

from app.api.human_visits import router
from app.database.database import get_db
from app.database.models import Camera, CameraGroup, CameraProfile, Employee, HumanVisit, HumanVisitEvent
from app.time_utils import utcnow
from operator_test_support import Client
from test_operator_storage import database, schema

TESTS = []
PHOTO = b"\xff\xd8saved-person\xff\xd9"
FACE = b"\xff\xd8saved-aligned-face\xff\xd9"
STAMP = datetime(2026, 11, 12, 12, 0, 0, 123456)


def test(fn):
    TESTS.append(fn)
    return fn


@contextmanager
def api():
    with database() as (engine, _root):
        schema.initialize_attendance_schema(engine)
        with Session(engine) as db:
            db.add_all([
                Camera(id=1, name="Camera <one>", nvr_host="unused", username="unused", password="secret", channel=1),
                Camera(id=2, name="Camera two", nvr_host="unused", username="unused", password="secret", channel=2),
                Employee(id=7, name="Verified employee", revision=4),
            ])
            db.commit()
        app = FastAPI()
        app.include_router(router, prefix="/api/global-persons")

        def isolated_db():
            with Session(engine) as db:
                yield db

        app.dependency_overrides[get_db] = isolated_db
        yield Client(app), engine


def visit(engine, number=1, **changes):
    identifier = str(UUID(int=number))
    values = dict(id=identifier, camera_id=1, tracking_generation=str(UUID(int=100)),
                  track_id=number, source_revision=1, stream_id=str(UUID(int=200)),
                  started_at=STAMP - timedelta(seconds=7), last_seen_at=STAMP,
                  ended_at=None, end_reason=None, status="PROVISIONAL", employee_id=None,
                  identity_state="UNKNOWN", last_bbox=[.1, .2, .4, .9],
                  max_person_score=.85, snapshot=PHOTO, face_thumbnail=FACE,
                  face_quality={"min_size": 90., "det_score": .92, "blur": 45., "aligned": True,
                                "unambiguous": True, "embedding": [1.] * 512},
                  image_expires_at=utcnow() + timedelta(days=2), images_purged_at=None)
    values.update(changes)
    with Session(engine) as db:
        db.add(HumanVisit(**values))
        db.commit()
    return identifier


@test
def test_first_hit_unknown_visit_is_listed_without_images_or_vectors():
    with api() as (client, engine):
        identifier = visit(engine, snapshot=None, face_thumbnail=None)
        page = client.json("GET", "/api/global-persons/visits")
        assert page["next_cursor"] is None
        assert len(page["items"]) == 1
        item = page["items"][0]
        assert item["id"] == identifier and item["status"] == "PROVISIONAL"
        assert item["identity_state"] == "UNKNOWN" and item["employee_id"] is None
        assert item["duration_seconds"] == 7
        assert item["camera_name"] == "Camera <one>"
        assert item["photo_status"] == item["face_status"] == "MISSING"
        assert not ({"snapshot", "face_thumbnail", "embedding", "face_quality"} & item.keys())
        assert item["last_seen_at"] == "2026-11-12T12:00:00.123456Z"
        assert not ({"global_id", "identity_revision", "identity_source", "ai_employee_id"} & item.keys())


@test
def test_cursor_orders_equal_timestamps_by_uuid_and_preserves_microseconds():
    with api() as (client, engine):
        identifiers = [visit(engine, number) for number in (1, 2, 3)]
        older = visit(engine, 4, last_seen_at=STAMP - timedelta(microseconds=1))
        page = client.json("GET", "/api/global-persons/visits?limit=2")
        assert [item["id"] for item in page["items"]] == [identifiers[2], identifiers[1]]
        assert page["next_cursor"]
        second = client.json("GET", "/api/global-persons/visits?" + urlencode({"limit": 2, "cursor": page["next_cursor"]}))
        assert [item["id"] for item in second["items"]] == [identifiers[0], older]
        assert second["next_cursor"] is None


@test
def test_camera_employee_unknown_and_offset_normalized_time_filters():
    with api() as (client, engine):
        unknown = visit(engine)
        known = visit(engine, 2, camera_id=2, employee_id=7, identity_state="FACE_CONFIRMED")
        for filters, expected in [
            ({"camera_id": 1}, [unknown]), ({"employee_id": 7}, [known]),
            ({"unknown_only": "true"}, [unknown]),
            ({"from": "2026-11-12T15:00:00+03:00", "to": "2026-11-12T12:00:01Z"}, [known, unknown]),
            ({"from": "2026-11-12T12:00:01Z"}, []),
            ({"to": "2026-11-12T11:59:59Z"}, []),
        ]:
            page = client.json("GET", "/api/global-persons/visits?" + urlencode(filters))
            assert [item["id"] for item in page["items"]] == expected


@test
def test_group_cursor_includes_hidden_disabled_cameras_and_skips_other_groups():
    with api() as (client, engine):
        with Session(engine) as db:
            db.add(CameraGroup(id=7, name="Склад"))
            db.flush()
            db.get(Camera, 1).enabled = False
            db.add(CameraProfile(camera_id=1, group_id=7, hidden=True, ai_enabled=False, time_tracking=False))
            db.commit()
        first = visit(engine, 4)
        older = visit(engine, 1)
        ungrouped = visit(engine, 5, camera_id=2)
        visit(engine, 3, camera_id=2)
        query = "/api/global-persons/visits?"
        page = client.json("GET", query + "limit=1&group_id=7")
        assert [item["id"] for item in page["items"]] == [first]
        assert page["next_cursor"]
        page = client.json("GET", query + urlencode({"limit": 1, "group_id": 7, "cursor": page["next_cursor"]}))
        assert [item["id"] for item in page["items"]] == [older]
        assert page["next_cursor"] is None
        assert client.json("GET", query + "group_id=7&camera_id=2")["items"] == []
        page = client.json("GET", query + "limit=1&group_id=none")
        assert [item["id"] for item in page["items"]] == [ungrouped]


@test
def test_invalid_filters_uuid_ranges_and_opaque_cursors_are_rejected():
    invalid = [
        {"group_id": 0}, {"group_id": 2**53}, {"group_id": "invalid"},
        {"camera_id": 0}, {"employee_id": -1}, {"limit": 0}, {"limit": 201},
        {"from": "2026-11-12T12:00:00"}, {"to": "not-a-date"},
        {"from": "2026-11-12T13:00:00Z", "to": "2026-11-12T12:00:00Z"},
        {"cursor": "!"}, {"cursor": "a" * 513}, {"cursor": "bnVsbA"},
    ]
    for value in [["2026-11-12T12:00:00", str(UUID(int=1))],
                  ["2026-11-12T12:00:00Z", "not-a-uuid"], {"offset": 10}]:
        invalid.append({"cursor": base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")})
    with api() as (client, _engine):
        for filters in invalid:
            client.json("GET", "/api/global-persons/visits?" + urlencode(filters), status=422)
        client.json("GET", "/api/global-persons/visits/not-a-uuid", status=422)
        client.json("GET", f"/api/global-persons/visits/{uuid4()}", status=404)


@test
def test_detail_reports_face_digest_quality_and_no_vectors():
    with api() as (client, engine):
        identifier = visit(engine, ended_at=STAMP, status="CLOSED", end_reason="PROCESS_RESTART")
        result = client.json("GET", f"/api/global-persons/visits/{identifier}")
        assert result["face_sha256"] == hashlib.sha256(FACE).hexdigest()
        assert result["face_quality"]["min_size"] == 90.
        assert "embedding" not in result["face_quality"]
        assert not ({"snapshot", "face_thumbnail", "embedding"} & result.keys())
        assert not ({"employee_sample_eligible", "learning_available", "enrollment_available"} & result.keys())
        assert result["ended_at"] == result["last_seen_at"] and result["end_reason"] == "PROCESS_RESTART"
        assert result["photo_status"] == result["face_status"] == "AVAILABLE"


@test
def test_image_endpoints_return_exact_saved_bytes_and_bind_face_digest():
    with api() as (client, engine):
        identifier = visit(engine)
        for suffix, saved in [("photo", PHOTO), ("face", FACE)]:
            status, headers, content = client.request("GET", f"/api/global-persons/visits/{identifier}/{suffix}")
            assert status == 200 and content == saved
            assert headers[b"content-type"] == b"image/jpeg"
            assert headers[b"cache-control"] == b"no-store"
            assert headers[b"etag"].decode() == '"' + hashlib.sha256(saved).hexdigest() + '"'


@test
def test_expired_and_purged_images_never_leak_even_before_blob_purge():
    with api() as (client, engine):
        expired = visit(engine, image_expires_at=utcnow() - timedelta(seconds=1))
        purged = visit(engine, 2, images_purged_at=utcnow())
        missing = visit(engine, 3, snapshot=None, face_thumbnail=None)
        for identifier, expected in [(expired, 410), (purged, 410), (missing, 404)]:
            for suffix in ["photo", "face"]:
                status, headers, data = client.request("GET", f"/api/global-persons/visits/{identifier}/{suffix}")
                assert status == expected and data != PHOTO and data != FACE
                assert headers[b"cache-control"] == b"no-store"
        page = client.json("GET", "/api/global-persons/visits")
        statuses = {item["id"]: item["face_status"] for item in page["items"]}
        assert statuses == {expired: "EXPIRED", purged: "PURGED", missing: "MISSING"}
        result = client.json("GET", f"/api/global-persons/visits/{expired}")
        assert result["face_sha256"] is None and result["id"] == expired


@test
def test_events_stay_visit_scoped_and_omit_internal_vectors():
    with api() as (client, engine):
        first, second = visit(engine), visit(engine, 2)
        with Session(engine) as db:
            for visit_id, event_type, at in [(first, "FIRST_SEEN", STAMP), (first, "CLOSED", STAMP + timedelta(seconds=2)),
                                              (second, "FIRST_SEEN", STAMP)]:
                identifier = str(uuid4())
                db.add(HumanVisitEvent(id=identifier, visit_id=visit_id, type=event_type, dedupe_key=identifier,
                                      occurred_at=at, payload={"version": 1, "reason": "PROCESS_RESTART", "embedding": [1.] * 512}))
            db.commit()
        events = client.json("GET", f"/api/global-persons/visits/{first}/events")
        assert [event["type"] for event in events] == ["CLOSED", "FIRST_SEEN"]
        assert all("embedding" not in event["payload"] for event in events)
        assert events[0]["occurred_at"] == "2026-11-12T12:00:02.123456Z"
        client.json("GET", f"/api/global-persons/visits/{uuid4()}/events", status=404)
        client.json("GET", f"/api/global-persons/visits/{first}/events?limit=0", status=422)


@test
def test_removed_identity_sample_learning_and_time_routes_are_gone():
    with api() as (client, engine):
        identifier = visit(engine)
        base = f"/api/global-persons/visits/{identifier}"
        for method, suffix in [("POST", "/identity"), ("POST", "/identity/restore"), ("GET", "/identity/history"),
                               ("POST", "/employee-sample"), ("POST", "/employee-photo"),
                               ("POST", "/employee-sample/remove"), ("GET", "/employee-samples"),
                               ("POST", "/learning/analyze"), ("POST", "/learning/feedback"),
                               ("GET", "/learning/history"), ("POST", "/time/preview"), ("POST", "/time/apply"),
                               ("POST", "/time/undo"), ("GET", "/time/history")]:
            status, _headers, _body = client.request(method, base + suffix)
            assert status in (404, 405), (method, suffix, status)
        for path in ("/api/global-persons/99", "/api/global-persons", "/api/recognition-learning/examples"):
            status, _headers, _body = client.request("GET", path)
            assert status == 404, (path, status)


if __name__ == "__main__":
    failures = 0
    for case in TESTS:
        try:
            case()
            print(f"PASS {case.__name__}")
        except Exception:
            failures += 1
            print(f"FAIL {case.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - failures}/{len(TESTS)} passed")
    raise SystemExit(bool(failures))
