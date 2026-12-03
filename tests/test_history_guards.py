"""Deleting a camera is refused while a journal gap still refers to it.

Run: .venv/Scripts/python.exe tests/test_history_guards.py
"""
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlalchemy.orm import Session

from app.database.database import immediate_session
from app.database.models import Camera, Employee, HumanJournalGap
from attendance_test_support import database
from app.time_utils import utcnow

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def history_client(engine, service):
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


@test
def test_journal_gap_alone_protects_its_camera_but_not_unrelated_ids():
    with database() as (engine, service):
        with immediate_session(engine) as db:
            db.add(HumanJournalGap(id="gap", camera_id=1, tracking_generation="generation",
                                   started_at=utcnow(), reason="PROCESS_RESTART"))
        client = history_client(engine, service)
        with patch.object(client.app.state.manager, "stop") as stop:
            client.json("DELETE", "/api/cameras/1", status=409)
            stop.assert_not_called()
        client.json("DELETE", "/api/cameras/2", status=204)
        client.json("DELETE", "/api/employees/2", status=204)
        with Session(engine) as db:
            assert db.get(Camera, 1) is not None and db.get(HumanJournalGap, "gap").camera_id == 1
            assert db.get(Camera, 2) is None and db.get(Employee, 2) is None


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
