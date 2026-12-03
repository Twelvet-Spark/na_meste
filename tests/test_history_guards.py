"""Deleting a camera or employee is refused while stored global-person history references it.

Run: .venv/Scripts/python.exe tests/test_history_guards.py
"""
import json
import sys
import traceback
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Camera, Employee, GlobalEvent, GlobalObservation, GlobalPerson
from app.time_utils import utcnow

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


@contextmanager
def archived_database():
    """Real file SQLite/FKs with independent person, observation and event links."""
    from app.database.database import immediate_session
    from app.database.models import AttendanceCamera
    from attendance_test_support import database

    with database() as (engine, service):
        recent, old = utcnow(), utcnow() - timedelta(days=999)
        with immediate_session(engine) as db:
            for identifier in (11, 12, 13, 14):
                db.add(Camera(id=identifier, name=f"Archive camera {identifier}",
                              nvr_host="unused", username="u", password="p",
                              channel=identifier, enabled=False))
            db.flush()
            db.add_all([AttendanceCamera(camera_id=identifier) for identifier in (11, 12, 13, 14)])
            db.add_all([
                GlobalPerson(id=41, employee_id=1, last_camera_id=11, last_track_id=8,
                             status="ACTIVE", created_at=recent, last_seen_at=recent),
                GlobalPerson(id=9001, status="LOST", created_at=old, last_seen_at=old),
            ])
            db.flush()
            db.add_all([
                GlobalObservation(id=51, global_id=41, camera_id=12, track_id=8,
                                  embedding=b"\0" * 2048, snapshot=b"archived-photo", created_at=recent),
                GlobalObservation(id=52, global_id=9001, camera_id=12, track_id=9,
                                  embedding=b"\0" * 2048, snapshot=b"old-photo", created_at=old),
                GlobalEvent(id=61, global_id=41, camera_id=13, track_id=8,
                            event_type="person_seen", payload='{"score":0.9}', created_at=recent),
                GlobalEvent(id=62, global_id=9001, camera_id=13, track_id=9,
                            event_type="person_lost", payload='{"duration_seconds":10}',
                            created_at=old),
            ])
        yield engine, service


def archive_rows(engine):
    """All persisted column values, including bytes, links and timestamps."""
    with engine.connect() as connection:
        return tuple(tuple(connection.execute(
            select(model.__table__).order_by(model.id)).all())
            for model in (GlobalPerson, GlobalObservation, GlobalEvent))


def archive_client(engine, service):
    from fastapi import FastAPI
    from app.api import cameras, employees
    from app.database.database import get_db
    from app.rtsp.manager import ReaderManager
    from operator_test_support import Client

    app = FastAPI()
    app.state.presence = service
    app.state.manager = ReaderManager()
    for router in (cameras.router, employees.router):
        app.include_router(router)

    def isolated_db():
        with Session(engine) as db:
            yield db

    app.dependency_overrides[get_db] = isolated_db
    return Client(app)


def assert_camera_archive_guard(camera_id):
    with archived_database() as (engine, service):
        client = archive_client(engine, service)
        before = archive_rows(engine)
        with patch.object(client.app.state.manager, "stop") as stop:
            client.json("DELETE", f"/api/cameras/{camera_id}", status=409)
            stop.assert_not_called()
        assert archive_rows(engine) == before
        with Session(engine) as db:
            assert db.get(Camera, camera_id) is not None


@test
def test_camera_with_only_global_person_link_cannot_be_deleted():
    assert_camera_archive_guard(11)


@test
def test_camera_with_only_global_observation_link_cannot_be_deleted():
    assert_camera_archive_guard(12)


@test
def test_camera_with_only_global_event_reference_cannot_be_deleted():
    assert_camera_archive_guard(13)


@test
def test_camera_referenced_only_in_global_event_payload_cannot_be_deleted():
    from app.database.database import immediate_session

    for key, event_type in (("from_camera", "camera_transition"),
                            ("to_camera", "camera_transition"), ("last_camera", "person_lost")):
        with archived_database() as (engine, service):
            with immediate_session(engine) as db:
                db.add(GlobalEvent(global_id=41, camera_id=None, event_type=event_type,
                                   payload=json.dumps({key: 14})))
            before = archive_rows(engine)
            client = archive_client(engine, service)
            with patch.object(client.app.state.manager, "stop") as stop:
                client.json("DELETE", "/api/cameras/14", status=409)
                stop.assert_not_called()
            assert archive_rows(engine) == before
            with Session(engine) as db:
                assert db.get(Camera, 14) is not None


@test
def test_employee_with_only_global_assignment_cannot_be_deleted():
    with archived_database() as (engine, service):
        client = archive_client(engine, service)
        before = archive_rows(engine)
        client.json("DELETE", "/api/employees/1", status=409)
        assert archive_rows(engine) == before
        with Session(engine) as db:
            assert db.get(Employee, 1) is not None


@test
def test_unused_camera_and_employee_remain_deletable_with_global_archive():
    with archived_database() as (engine, service):
        client = archive_client(engine, service)
        before = archive_rows(engine)
        client.json("DELETE", "/api/cameras/14", status=204)
        client.json("DELETE", "/api/employees/2", status=204)
        assert archive_rows(engine) == before
        with Session(engine) as db:
            assert db.get(Camera, 14) is None and db.get(Employee, 2) is None


@test
def test_employee_referenced_only_by_a_visit_identity_revision_cannot_be_deleted():
    from app.database.database import immediate_session
    from app.database.models import HumanVisit, HumanVisitIdentityRevision
    from uuid import UUID

    with archived_database() as (engine, service):
        identifier = str(UUID(int=1))
        now = utcnow()
        with immediate_session(engine) as db:
            db.add(HumanVisit(
                id=identifier, camera_id=11, tracking_generation=str(UUID(int=100)), track_id=1,
                source_revision=1, stream_id=str(UUID(int=200)), started_at=now, last_seen_at=now,
                status="CLOSED", ended_at=now, end_reason="TRACK_EXPIRED", employee_id=None,
                identity_state="UNKNOWN", last_bbox=[.1, .1, .5, .9], max_person_score=.9,
                image_expires_at=now - timedelta(days=1)))
            db.flush()
            db.add(HumanVisitIdentityRevision(
                visit_id=identifier, revision=1, mode="EMPLOYEE", employee_id=2, actor="Operator",
                reason="Historical correction", created_at=now, request_id=str(UUID(int=7))))
        client = archive_client(engine, service)
        client.json("DELETE", "/api/employees/2", status=409)
        with Session(engine) as db:
            assert db.get(Employee, 2) is not None


def main() -> int:
    print("Защита истории при удалении камеры и сотрудника")
    failures = 0
    for fn in TESTS:
        try:
            fn()
            print(f"  ok   {fn.__name__}")
        except Exception:
            traceback.print_exc()
            print(f"  FAIL {fn.__name__}")
            failures += 1
    total = len(TESTS)
    print(f"\n{'FAIL' if failures else 'PASS'}: {total - failures}/{total}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
