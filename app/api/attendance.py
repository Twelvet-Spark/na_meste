"""Work-time views over presence segments."""
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.attendance_types import AttendanceDate, milliseconds
from app.config import attendance_gaps, settings
from app.database.database import read_snapshot
from app.database.models import Camera, CameraProfile
from app.services import attendance_reports as reports
from app.time_utils import attendance_iso, utcnow

router = APIRouter(prefix="/api/attendance", tags=["attendance"])


def _presence(request: Request):
    presence = getattr(request.app.state, "presence", None)
    if presence is None:
        raise HTTPException(503, "Учёт рабочего времени недоступен")
    return presence


def _read(request: Request, reader):
    try:
        return read_snapshot(_presence(request).engine, reader)
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Хранилище рабочего времени недоступно") from exc


def _now():
    return milliseconds(utcnow())


@router.get("/status")
def attendance_status(request: Request):
    presence = _presence(request)
    state = request.app.state
    manager = getattr(state, "manager", None)
    worker = getattr(state, "ai_worker", None)

    def read(db):
        rows = db.query(Camera, CameraProfile).outerjoin(
            CameraProfile, CameraProfile.camera_id == Camera.id).order_by(Camera.channel, Camera.id).all()
        return [{"camera_id": camera.id, "name": camera.name, "enabled": camera.enabled,
                 "time_tracking": bool(profile is not None and profile.time_tracking),
                 "ai_enabled": bool(profile is not None and profile.ai_enabled),
                 "status": manager.status(camera.id)["status"] if manager is not None else "OFFLINE"}
                for camera, profile in rows]
    cameras = _read(request, read)
    live_gap, day_gap = attendance_gaps()
    return {"as_of": attendance_iso(_now()), "utc_offset_minutes": settings.attendance_utc_offset_minutes,
            "live_gap_minutes": live_gap, "day_gap_minutes": day_gap,
            "ai_enabled": settings.ai_enabled, "worker_alive": worker is not None and worker.is_alive(),
            "face_available": getattr(state, "embedding_store", None) is not None,
            "cameras": cameras, "recorder": presence.snapshot()}


@router.get("/calendar")
def attendance_calendar():
    return {"as_of": attendance_iso(_now()), "utc_offset_minutes": settings.attendance_utc_offset_minutes}


@router.get("/active")
def attendance_active(request: Request):
    as_of = _now()

    def read(db):
        view = reports.active_view(db, as_of)
        tracked = select(Camera.id).join(CameraProfile, CameraProfile.camera_id == Camera.id).where(
            Camera.enabled.is_(True), CameraProfile.time_tracking.is_(True), CameraProfile.ai_enabled.is_(True))
        view["has_tracking_cameras"] = db.scalar(select(tracked.exists()))
        return view

    view = _read(request, read)
    worker = getattr(request.app.state, "ai_worker", None)
    view["worker_alive"] = worker is not None and worker.is_alive()
    view["recorder_error"] = bool(_presence(request).snapshot()["last_error"])
    return view


@router.get("/report")
def attendance_report(request: Request, from_date: AttendanceDate, to_date: AttendanceDate,
                      employee_id: int | None = None, workplace_id: int | None = None,
                      employee_status: Literal["ALL", "ACTIVE", "INACTIVE"] = "ALL",
                      group: reports.ReportGroup = "day"):
    as_of = _now()
    return _read(request, lambda db: reports.build_report(
        db, from_date, to_date, employee_id, as_of, workplace_id=workplace_id, employee_status=employee_status,
        group=group))


@router.get("/report.csv")
def attendance_report_csv(request: Request, from_date: AttendanceDate, to_date: AttendanceDate,
                          employee_id: int | None = None, workplace_id: int | None = None,
                          employee_status: Literal["ALL", "ACTIVE", "INACTIVE"] = "ALL"):
    as_of = _now()
    report = _read(request, lambda db: reports.build_report(
        db, from_date, to_date, employee_id, as_of, workplace_id=workplace_id, employee_status=employee_status))
    return Response(reports.report_csv(report), media_type="text/csv; charset=utf-8", headers={
        "Content-Disposition": f'attachment; filename="work-time-{from_date}-{to_date}.csv"',
        "Cache-Control": "no-store",
    })


@router.get("/report.xlsx")
def attendance_report_xlsx(request: Request, from_date: AttendanceDate, to_date: AttendanceDate,
                           employee_id: int | None = None, workplace_id: int | None = None,
                           employee_status: Literal["ALL", "ACTIVE", "INACTIVE"] = "ALL"):
    as_of = _now()
    report = _read(request, lambda db: reports.build_report(
        db, from_date, to_date, employee_id, as_of, workplace_id=workplace_id, employee_status=employee_status))
    return Response(reports.report_xlsx(report),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={
                        "Content-Disposition": f'attachment; filename="work-time-{from_date}-{to_date}.xlsx"',
                        "Cache-Control": "no-store",
                    })


@router.get("/timeline")
def attendance_timeline(request: Request, employee_id: int, date: AttendanceDate):
    as_of = _now()
    return _read(request, lambda db: reports.timeline(db, employee_id, date, as_of))
