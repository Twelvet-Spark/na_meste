"""Durable camera-local visits; image retention never removes journal metadata."""
import base64
import binascii
import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from app.api.operator_security import require_operator_request
from app.database.database import get_db
from app.database.models import Camera, Employee, HumanVisit, HumanVisitEvent
from app.services.visit_time_service import VisitTimeService, VisitTimeInput, VisitTimeApplyInput, VisitTimeUndoInput
from app.attendance_types import milliseconds
from app.time_utils import attendance_iso, utcnow

router = APIRouter(prefix="/visits", tags=["human-visits"])

# Explicit projections keep even the largest list independent of image BLOB size.
_METADATA = (
    "id", "camera_id", "tracking_generation", "track_id", "source_revision",
    "stream_id", "started_at", "last_seen_at", "ended_at", "end_reason",
    "status", "employee_id", "identity_state", "image_expires_at",
    "images_purged_at",
)
_FACE_QUALITY = frozenset({
    "min_size", "det_score", "blur", "aligned", "unambiguous", "sha256",
    "frame_seq", "received_at",
})
_EVENT_FIELDS = frozenset({
    "version", "transition_seq", "reason", "employee_id", "previous_employee_id",
    "score", "identity_state",
})


def _iso(value):
    if value is None:
        return None
    aware = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
    return aware.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _utc_query(value, field):
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("Timezone is required")
        return parsed.astimezone(timezone.utc).replace(tzinfo=None)
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(422, {"code": "INVALID_VISIT_TIME", "field": field}) from exc


def _cursor(value):
    if value is None:
        return None
    try:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,512}", value):
            raise ValueError("Invalid cursor encoding")
        raw = base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
        if base64.urlsafe_b64encode(raw).decode().rstrip("=") != value:
            raise ValueError("Noncanonical cursor")
        pair = json.loads(raw)
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(v, str) for v in pair):
            raise ValueError("Invalid cursor tuple")
        timestamp = _utc_query(pair[0], "cursor")
        identifier = str(UUID(pair[1]))
        if identifier != pair[1]:
            raise ValueError("Invalid cursor UUID")
        return timestamp, identifier
    except (ValueError, TypeError, UnicodeDecodeError, binascii.Error, HTTPException) as exc:
        raise HTTPException(422, {"code": "INVALID_VISIT_CURSOR"}) from exc


def _encode_cursor(row):
    raw = json.dumps([_iso(row.last_seen_at), row.id], separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _image_status(present, expires_at, purged_at, now):
    if purged_at is not None:
        return "PURGED"
    if expires_at <= now:
        return "EXPIRED"
    return "AVAILABLE" if present else "MISSING"


def _metadata(row, now):
    values = {key: getattr(row, key) for key in _METADATA}
    for key in ("started_at", "last_seen_at", "ended_at", "image_expires_at", "images_purged_at"):
        values[key] = _iso(values[key])
    values.update(
        camera_name=row.camera_name, employee_name=row.employee_name,
        duration_seconds=max(0., (row.last_seen_at - row.started_at).total_seconds()),
        photo_status=_image_status(row.has_photo, row.image_expires_at, row.images_purged_at, now),
        face_status=_image_status(row.has_face, row.image_expires_at, row.images_purged_at, now),
    )
    return values


def _query(db):
    return db.query(
        *(getattr(HumanVisit, name) for name in _METADATA),
        Camera.name.label("camera_name"), Employee.name.label("employee_name"),
        HumanVisit.snapshot.isnot(None).label("has_photo"),
        HumanVisit.face_thumbnail.isnot(None).label("has_face"),
    ).join(Camera, Camera.id == HumanVisit.camera_id).outerjoin(Employee, Employee.id == HumanVisit.employee_id)


def _visit_or_404(db, visit_id):
    visit = db.get(HumanVisit, str(visit_id))
    if visit is None:
        raise HTTPException(404, {"code": "VISIT_NOT_FOUND"})
    return visit


def _public_scalars(value, allowed):
    # Never let a future internal vector/crop field become an accidental API field.
    return {key: item for key, item in (value or {}).items()
            if key in allowed and (item is None or isinstance(item, (str, bool, int, float)))}


@router.get("")
def api_list_visits(
    camera_id: Annotated[int | None, Query(gt=0)] = None,
    employee_id: Annotated[int | None, Query(gt=0)] = None,
    unknown_only: bool = False,
    from_time: Annotated[str | None, Query(alias="from", max_length=64)] = None,
    to_time: Annotated[str | None, Query(alias="to", max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
    db: Session = Depends(get_db),
):
    since, until = _utc_query(from_time, "from"), _utc_query(to_time, "to")
    if since is not None and until is not None and since > until:
        raise HTTPException(422, {"code": "INVALID_VISIT_TIME_RANGE"})
    position = _cursor(cursor)
    query = _query(db)
    if camera_id is not None:
        query = query.filter(HumanVisit.camera_id == camera_id)
    if employee_id is not None:
        query = query.filter(HumanVisit.employee_id == employee_id)
    if unknown_only:
        query = query.filter(HumanVisit.identity_state == "UNKNOWN", HumanVisit.employee_id.is_(None))
    if since is not None:
        query = query.filter(HumanVisit.last_seen_at >= since)
    if until is not None:
        query = query.filter(HumanVisit.last_seen_at <= until)
    if position is not None:
        timestamp, identifier = position
        query = query.filter(or_(HumanVisit.last_seen_at < timestamp,
                                 and_(HumanVisit.last_seen_at == timestamp, HumanVisit.id < identifier)))
    rows = query.order_by(HumanVisit.last_seen_at.desc(), HumanVisit.id.desc()).limit(limit + 1).all()
    now = utcnow()
    return {"items": [_metadata(row, now) for row in rows[:limit]],
            "next_cursor": _encode_cursor(rows[limit - 1]) if len(rows) > limit else None}


@router.get("/{visit_id}")
def api_get_visit(visit_id: UUID, db: Session = Depends(get_db)):
    visit = _visit_or_404(db, visit_id)
    row = _query(db).filter(HumanVisit.id == str(visit_id)).one()
    result = _metadata(row, utcnow())
    result.update(face_sha256=(hashlib.sha256(visit.face_thumbnail).hexdigest()
                               if result["face_status"] == "AVAILABLE" and visit.face_thumbnail else None),
                  face_quality=_public_scalars(visit.face_quality, _FACE_QUALITY))
    result["photo_sha256"] = (hashlib.sha256(visit.snapshot).hexdigest()
                              if result["photo_status"] == "AVAILABLE" and visit.snapshot else None)
    result["time_bounds"] = {"started_at": attendance_iso(milliseconds(visit.started_at)),
                             "ended_at": attendance_iso(milliseconds(visit.last_seen_at))}
    return result


def _image(db, visit_id, field):
    row = db.query(getattr(HumanVisit, field), HumanVisit.image_expires_at,
                   HumanVisit.images_purged_at).filter(HumanVisit.id == str(visit_id)).first()
    if row is None:
        raise HTTPException(404, {"code": "VISIT_NOT_FOUND"})
    image, expires_at, purged_at = row
    if purged_at is not None or expires_at <= utcnow():
        raise HTTPException(410, {"code": "VISIT_IMAGE_EXPIRED"}, headers={"Cache-Control": "no-store"})
    if not image:
        raise HTTPException(404, {"code": "VISIT_IMAGE_MISSING"}, headers={"Cache-Control": "no-store"})
    return Response(image, media_type="image/jpeg", headers={
        "Cache-Control": "no-store", "ETag": f'"{hashlib.sha256(image).hexdigest()}"',
    })


@router.get("/{visit_id}/photo")
def api_visit_photo(visit_id: UUID, db: Session = Depends(get_db)):
    return _image(db, visit_id, "snapshot")


@router.get("/{visit_id}/face")
def api_visit_face(visit_id: UUID, db: Session = Depends(get_db)):
    return _image(db, visit_id, "face_thumbnail")


@router.get("/{visit_id}/events")
def api_visit_events(visit_id: UUID, limit: Annotated[int, Query(ge=1, le=1000)] = 200,
                     db: Session = Depends(get_db)):
    if db.query(HumanVisit.id).filter(HumanVisit.id == str(visit_id)).first() is None:
        raise HTTPException(404, {"code": "VISIT_NOT_FOUND"})
    rows = db.query(HumanVisitEvent.id, HumanVisitEvent.type, HumanVisitEvent.occurred_at,
                    HumanVisitEvent.payload).filter(HumanVisitEvent.visit_id == str(visit_id)).order_by(
                        HumanVisitEvent.occurred_at.desc(), HumanVisitEvent.id.desc()).limit(limit).all()
    return [{"id": row.id, "type": row.type, "occurred_at": _iso(row.occurred_at),
             "payload": _public_scalars(row.payload, _EVENT_FIELDS)} for row in rows]


def _time_service(request, db):
    return VisitTimeService(db.get_bind(), getattr(request.app.state, "presence", None), now=utcnow)


@router.post("/{visit_id}/time/preview", dependencies=[Depends(require_operator_request)])
def api_preview_visit_time(visit_id: UUID, payload: VisitTimeInput, request: Request,
                           db: Session = Depends(get_db)):
    return _time_service(request, db).preview(visit_id, payload)


@router.post("/{visit_id}/time/apply", dependencies=[Depends(require_operator_request)])
def api_apply_visit_time(visit_id: UUID, payload: VisitTimeApplyInput, request: Request,
                         db: Session = Depends(get_db)):
    return _time_service(request, db).apply(visit_id, payload)


@router.post("/{visit_id}/time/undo", dependencies=[Depends(require_operator_request)])
def api_undo_visit_time(visit_id: UUID, payload: VisitTimeUndoInput, request: Request,
                        db: Session = Depends(get_db)):
    return _time_service(request, db).undo(visit_id, payload)


@router.get("/{visit_id}/time/history")
def api_visit_time_history(visit_id: UUID, request: Request, db: Session = Depends(get_db)):
    return _time_service(request, db).history(visit_id)
