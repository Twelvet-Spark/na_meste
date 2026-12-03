"""Work-time HTTP contracts over direct ASGI and a real temporary SQLite database.

Run: .venv/Scripts/python.exe tests/test_attendance_api.py
Local workplace offset is +05:00 (the default); 2026-03-10 local = 03-09 19:00 .. 03-10 19:00 UTC.
"""
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI
from sqlalchemy.orm import Session

from app.api import attendance
from app.config import settings
from app.database.database import get_db
from app.database.models import PresenceSegment
from app.services import attendance_reports
from app.services.presence_recorder import PresenceRecorder
from operator_test_support import Client
from test_presence_recorder import database

TESTS = []
DAY_START = datetime(2026, 3, 9, 19, 0)         # 2026-03-10 00:00 local
FINISHED = datetime(2026, 3, 11, 10, 0)          # the day is over
EVENING = datetime(2026, 3, 10, 14, 0)           # 19:00 local, the day is running


def test(fn):
    TESTS.append(fn)
    return fn


def local(hours, minutes=0):
    return DAY_START + timedelta(hours=hours, minutes=minutes)


def iso(value):
    return value.strftime("%Y-%m-%dT%H:%M:%S+00:00")


@contextmanager
def api(as_of=FINISHED):
    with database() as engine:
        app = FastAPI()
        app.state.presence = PresenceRecorder(engine)
        app.include_router(attendance.router)

        def isolated_db():
            with Session(engine) as db:
                yield db

        app.dependency_overrides[get_db] = isolated_db
        with patch("app.api.attendance._now", return_value=as_of):
            yield Client(app), engine


def seed(engine, employee=1, camera=1, start=local(9), end=local(12), face=True):
    with Session(engine) as db:
        db.add(PresenceSegment(employee_id=employee, camera_id=camera, started_at=start, last_seen_at=end,
                               face_seen=face))
        db.commit()


def seed_day(engine, employee=1):
    seed(engine, employee, 1, local(9), local(12))
    seed(engine, employee, 2, local(15), local(18))


def get(client, url, status=200):
    code, _headers, data = client.request("GET", url)
    assert code == status, (url, code, data)
    return data


DAY_URL = "from_date=2026-03-10&to_date=2026-03-10"


@test
def report_gives_final_day_hours_and_live_hours_for_a_running_day():
    with api() as (client, engine):
        seed_day(engine)
        seed(engine, 1, 1, local(12, 30), local(14, 30), face=False)  # must not bridge the 3-hour gap
        seed(engine, 2, 1, local(9), local(10), face=False)
        report = get(client, f"/api/attendance/report?{DAY_URL}")
        (row,) = report["rows"]
        assert row["worked_ms"] == 21600000 and row["method"] == "FINAL" and row["sessions"] == 2
        assert (row["employee_name"], row["face_seen"]) == ("Анна", True)
        assert row["first_seen_at"] == "2026-03-10T09:00:00+05:00" and row["last_seen_at"] == "2026-03-10T18:00:00+05:00"
        assert report["totals"] == [{"employee_id": 1, "employee_name": "Анна", "worked_ms": 21600000, "days": 1}]
        assert (report["live_gap_minutes"], report["day_gap_minutes"], report["utc_offset_minutes"]) == (35, 120, 300)
    with api(EVENING) as (client, engine):
        seed_day(engine)
        seed(engine, 1, 1, local(12, 30), local(14, 30), face=False)
        (row,) = get(client, f"/api/attendance/report?{DAY_URL}")["rows"]
        assert row["method"] == "LIVE" and row["worked_ms"] == 21600000


@test
def report_filters_by_employee_skips_empty_days_and_future_days():
    with api(EVENING) as (client, engine):
        seed(engine, 1, 1, local(9), local(10))
        seed(engine, 2, 1, local(9), local(11))
        both = get(client, f"/api/attendance/report?from_date=2026-03-09&to_date=2026-03-12")["rows"]
        assert [(r["date"], r["employee_name"]) for r in both] == [("2026-03-10", "Анна"), ("2026-03-10", "Борис")]
        only = get(client, f"/api/attendance/report?{DAY_URL}&employee_id=2")["rows"]
        assert [r["employee_id"] for r in only] == [2]
        get(client, f"/api/attendance/report?{DAY_URL}&employee_id=99", 404)


@test
def reports_reject_reversed_and_overlong_periods_with_a_range_code():
    with api() as (client, _engine):
        for range_ in ("from_date=2026-03-10&to_date=2026-03-09", "from_date=2000-01-01&to_date=2026-03-10"):
            for endpoint in ("report?group=total&", "report.csv?", "report.xlsx?"):
                data = get(client, f"/api/attendance/{endpoint}{range_}", 422)
                assert data["detail"]["code"] == "REPORT_RANGE_INVALID"
        assert get(client, "/api/attendance/report?from_date=2006-03-11&to_date=2026-03-10")["rows"] == []


@test
def multiyear_report_groups_preserve_face_only_totals_and_month_boundaries():
    midnight = datetime(2026, 3, 31, 19)  # local April 1, exactly
    first = datetime(2023, 3, 31, 19)     # local April 1, three years earlier
    with api(midnight + timedelta(hours=18)) as (client, engine):
        seed(engine, start=first - timedelta(hours=1), end=first + timedelta(minutes=30))
        seed(engine, start=midnight - timedelta(hours=15), end=midnight - timedelta(hours=14))
        seed(engine, start=midnight - timedelta(hours=13), end=midnight - timedelta(hours=12))
        seed(engine, start=midnight - timedelta(minutes=30), end=midnight + timedelta(minutes=30))
        seed(engine, start=midnight + timedelta(hours=9), end=midnight + timedelta(hours=10))
        seed(engine, start=midnight + timedelta(hours=11), end=midnight + timedelta(hours=12))
        seed(engine, start=midnight + timedelta(hours=10), end=midnight + timedelta(hours=11), face=False)
        seed(engine, start=midnight + timedelta(days=1), end=midnight + timedelta(days=1, hours=1))
        seed(engine, employee=2, start=midnight - timedelta(minutes=10), end=midnight)

        url = "/api/attendance/report?from_date=2023-04-01&to_date=2026-04-02"
        day = get(client, url)
        month = get(client, url + "&group=month")
        total = get(client, url + "&group=total")
        assert [(r["date"], r["employee_id"], r["worked_ms"], r["method"]) for r in day["rows"]] == [
            ("2023-04-01", 1, 1_800_000, "FINAL"),
            ("2026-03-31", 1, 12_600_000, "FINAL"), ("2026-03-31", 2, 600_000, "FINAL"),
            ("2026-04-01", 1, 9_000_000, "LIVE"), ("2026-04-01", 2, 0, "LIVE"),
        ]
        assert [(r["month"], r["employee_id"], r["worked_ms"], r["days"]) for r in month["rows"]] == [
            ("2023-04", 1, 1_800_000, 1),
            ("2026-03", 1, 12_600_000, 1), ("2026-03", 2, 600_000, 1),
            ("2026-04", 1, 9_000_000, 1), ("2026-04", 2, 0, 1),
        ]
        assert month["rows"][-1]["first_seen_at"] == month["rows"][-1]["last_seen_at"] == "2026-04-01T00:00:00+05:00"
        assert total["rows"] == [
            {**day["totals"][0], "first_seen_at": "2023-04-01T00:00:00+05:00",
             "last_seen_at": "2026-04-01T12:00:00+05:00"},
            {**day["totals"][1], "first_seen_at": "2026-03-31T23:50:00+05:00",
             "last_seen_at": "2026-04-01T00:00:00+05:00"},
        ]
        for employee_id, minutes in ((1, 390), (2, 10)):
            assert sum(r["worked_ms"] for r in day["rows"] if r["employee_id"] == employee_id) == minutes * 60_000
            assert sum(r["worked_ms"] for r in month["rows"] if r["employee_id"] == employee_id) == minutes * 60_000
            assert next(r["worked_ms"] for r in total["rows"] if r["employee_id"] == employee_id) == minutes * 60_000
        get(client, url + "&group=invalid", 422)


@test
def a_report_uses_one_gap_policy_even_if_operator_settings_change_during_calculation():
    with api(EVENING) as (client, engine):
        for start, end in ((local(-15), local(-14)), (local(-13, 50), local(-12, 50)),
                           (local(9), local(10)), (local(11), local(12))):
            seed(engine, start=start, end=end)
        original = attendance_reports.compute_day

        def publish_changed_gaps(**kwargs):
            object.__setattr__(settings, "__dict__", {
                **vars(settings), "attendance_live_gap_minutes": 90, "attendance_day_gap_minutes": 90,
            })
            return original(**kwargs)

        original_values = vars(settings)
        object.__setattr__(settings, "__dict__", {
            **original_values, "attendance_live_gap_minutes": 35, "attendance_day_gap_minutes": 120,
        })
        try:
            with patch.object(attendance_reports, "compute_day", side_effect=publish_changed_gaps):
                report = get(client, "/api/attendance/report?from_date=2026-03-09&to_date=2026-03-10")
        finally:
            object.__setattr__(settings, "__dict__", original_values)
        assert [r["worked_ms"] for r in report["rows"]] == [230 * 60_000, 120 * 60_000]
        assert (report["live_gap_minutes"], report["day_gap_minutes"]) == (35, 120)


@test
def active_only_counts_face_confirmed_segments_within_the_live_gap():
    with api(datetime(2026, 3, 10, 13, 10)) as (client, engine):
        seed(engine, 1, 1, local(9), local(12), face=True)
        seed(engine, 1, 2, local(15), local(18), face=True)      # ends 13:00 UTC, 10 min before as_of
        seed(engine, 2, 2, local(17), local(18), face=False)
        seed(engine, 1, 1, local(18), local(18, 5), face=False)  # must not replace the last confirmed camera
        active = get(client, "/api/attendance/active")
        assert [(i["employee_name"], i["source"], i["last_camera_name"]) for i in active["items"]] == [
            ("Анна", "FACE", "Зал")]
        anna = active["items"][0]
        assert anna["today_ms"] == 21600000 and anna["since"] == "2026-03-10T15:00:00+05:00"
        assert anna["last_seen_at"] == "2026-03-10T18:00:00+05:00"
    with api(EVENING) as (client, engine):
        seed(engine, 1, 1, local(15), local(18), face=True)       # last seen 60 min ago
        seed(engine, 1, 1, local(18, 30), local(18, 55), face=False)
        assert get(client, "/api/attendance/active")["items"] == []


@test
def csv_export_has_bom_header_and_rows():
    with api() as (client, engine):
        seed_day(engine)
        seed(engine, 2, 1, local(9), local(10), face=False)
        code, headers, body = client.request("GET", f"/api/attendance/report.csv?{DAY_URL}")
        assert code == 200 and headers[b"content-type"].startswith(b"text/csv")
        assert b"work-time-2026-03-10-2026-03-10.csv" in headers[b"content-disposition"]
        assert body.startswith(b"\xef\xbb\xbf")
        lines = body.decode("utf-8-sig").splitlines()
        assert lines[0] == ('"Дата";"Сотрудник";"Отработано (ч:мм)";"Минут";"Первое появление";'
                            '"Последнее появление";"Сессий";"Расчёт";"Примечания"')
        assert '"2026-03-10";"Анна";"6:00";"360";"09:00";"18:00";"2";"Итог дня";""' in lines
        assert len(lines) == 2


@test
def timeline_shows_one_bridged_session_with_face_sightings_only():
    with api() as (client, engine):
        seed(engine, 1, 1, local(9), local(11, 40))
        seed(engine, 1, 2, local(12), local(15))
        seed(engine, 1, 1, local(15), local(16), face=False)
        seed(engine, 2, 1, local(9), local(10), face=False)
        line = get(client, "/api/attendance/timeline?employee_id=1&date=2026-03-10")
        assert line["worked_ms"] == 21600000 and line["method"] == "FINAL"
        assert line["sessions"] == [{"started_at": "2026-03-10T09:00:00+05:00",
                                     "ended_at": "2026-03-10T15:00:00+05:00"}]
        assert [s["camera_name"] for s in line["segments"]] == ["Вход", "Зал"]
        assert not {"door_gaps", "crossings", "manual", "exclusions"} & line.keys()
        empty = get(client, "/api/attendance/timeline?employee_id=2&date=2026-03-10")
        assert empty["worked_ms"] == 0 and empty["sessions"] == empty["segments"] == []
        with Session(engine) as db:
            assert db.query(PresenceSegment).filter(PresenceSegment.face_seen.is_(False)).count() == 2
        get(client, "/api/attendance/timeline?employee_id=99&date=2026-03-10", 404)


@test
def status_reports_cameras_workers_and_recorder_state():
    with api() as (client, _engine):
        status = get(client, "/api/attendance/status")
        assert [(c["camera_id"], c["time_tracking"], c["status"]) for c in status["cameras"]] == [
            (1, False, "OFFLINE"), (2, False, "OFFLINE")]
        assert "appearance_available" not in status
        assert (status["worker_alive"], status["face_available"]) == (False, False)
        assert status["recorder"]["open_segments"] == 0 and status["recorder"]["last_error"] is None
        assert (status["live_gap_minutes"], status["day_gap_minutes"]) == (35, 120)
        assert status["as_of"] == "2026-03-11T15:00:00+05:00"


@test
def endpoints_report_503_without_the_recorder():
    with api() as (client, _engine):
        client.app.state.presence = None
        assert get(client, "/api/attendance/status", 503)


@test
def report_and_period_totals_preserve_exact_millisecond_durations():
    with api() as (client, engine):
        previous = local(9) - timedelta(days=1)
        seed(engine, start=previous, end=previous + timedelta(milliseconds=1001))
        seed(engine, start=local(9), end=local(9) + timedelta(milliseconds=58999))
        report = get(client, "/api/attendance/report?from_date=2026-03-09&to_date=2026-03-10")
        assert [row["worked_ms"] for row in report["rows"]] == [1001, 58999]
        assert report["totals"][0]["worked_ms"] == 60000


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
