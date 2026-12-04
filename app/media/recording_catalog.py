"""Read-only local media catalog. Playback admission and leases stay separate."""
from datetime import date, timedelta

from fastapi import HTTPException
from sqlalchemy import DateTime, func, literal, or_, select, type_coerce, union_all

from app.config import settings
from app.database.models import Camera, CameraProfile, RecordingGap, RecordingSegment, RecordingSession
from app.media.playback import bounds, iso, iso_start, timestamp
from app.time_utils import local_date


def catalog_range(start, end):
    start, end = timestamp(start), timestamp(end)
    if not timedelta(0) < end - start <= timedelta(days=366):
        raise HTTPException(422, "RANGE_MUST_BE_POSITIVE_AT_MOST_366_DAYS")
    return start, end


def camera_scope(group_id, hidden):
    """Catalog filter applied by SQL before any page. `None` means every camera."""
    if group_id is None and hidden is None:
        return None
    scope = select(CameraProfile.camera_id)
    if group_id is not None:
        scope = scope.where(CameraProfile.group_id.is_(None) if group_id == "none" else CameraProfile.group_id == group_id)
    if hidden is not None:
        scope = scope.where(CameraProfile.hidden.is_(hidden))
    return scope


def _selected(db, camera_ids):
    if not camera_ids:
        return {}
    names = dict(db.query(Camera.id, Camera.name).filter(Camera.id.in_(camera_ids)).all())
    if names.keys() != set(camera_ids):
        raise HTTPException(404, "CAMERA_NOT_FOUND")
    return names


def _stamp(column):
    # Compare SQLite TEXT instants exactly, including older rows without the
    # ORM's six fractional digits. strftime would round away microseconds.
    fraction = func.substr(func.substr(column, 21).concat("000000"), 1, 6)
    return type_coerce(func.substr(column, 1, 19).concat(".").concat(fraction), DateTime)


def _coverage(start, end, camera_ids, scope=None):
    """Sweep clipped endpoints per camera: playable iff READY count > 0 and gap count == 0.

    Sum all changes at the same instant before opening the next half-open
    span. Overlapping/adjacent/open gaps need no special cases or segment × gap join.
    """
    segment, gap = RecordingSegment, RecordingGap
    spans = select(segment.camera_id.label("camera_id"), func.max(_stamp(segment.started_at), start).label("lo"),
                   func.min(_stamp(segment.ended_at), end).label("hi")).where(
        segment.state == "READY", segment.started_at < end, segment.ended_at > start,
        segment.started_at < segment.ended_at)
    gaps = select(RecordingSession.camera_id.label("camera_id"), func.max(_stamp(gap.started_at), start).label("lo"),
                  func.min(func.coalesce(_stamp(gap.ended_at), end), end).label("hi")).join(
        RecordingSession, RecordingSession.id == gap.session_id).where(gap.started_at < end,
        or_(gap.ended_at.is_(None), (gap.ended_at > start) & (gap.ended_at > gap.started_at)))
    if camera_ids:
        spans = spans.where(segment.camera_id.in_(camera_ids))
        gaps = gaps.where(RecordingSession.camera_id.in_(camera_ids))
    if scope is not None:
        spans = spans.where(segment.camera_id.in_(scope))
        gaps = gaps.where(RecordingSession.camera_id.in_(scope))

    def edges(intervals, ready, missing):
        row = intervals.cte().c
        return (select(row.camera_id, point.label("at"), literal(sign * ready).label("ready"),
                       literal(sign * missing).label("missing")) for point, sign in ((row.lo, 1), (row.hi, -1)))

    event = union_all(*edges(spans, 1, 0), *edges(gaps, 0, 1)).subquery().c
    delta = select(event.camera_id, event.at, func.sum(event.ready).label("ready"),
                   func.sum(event.missing).label("missing")).group_by(event.camera_id, event.at).subquery().c
    window = {"partition_by": delta.camera_id, "order_by": delta.at}
    span = select(delta.camera_id, delta.at.label("lo"),
        type_coerce(func.lead(delta.at).over(**window), DateTime).label("hi"),
        func.sum(delta.ready).over(**window).label("ready"),
        func.sum(delta.missing).over(**window).label("missing")).subquery().c
    return select(span.camera_id, span.lo, span.hi).where(
        span.ready > 0, span.missing == 0, span.hi.is_not(None)).subquery()


def timeline(db, camera_ids, start, end, *, grouped, limit, offset, scope=None):
    start, end = bounds(start, end)
    names = _selected(db, camera_ids)
    segment = select(RecordingSegment.camera_id, RecordingSegment.id,
        RecordingSegment.started_at.label("lower"), RecordingSegment.ended_at.label("upper"),
        RecordingSegment.state.label("label"), literal("intervals").label("kind")).where(
        RecordingSegment.started_at < end, RecordingSegment.ended_at > start)
    gap = select(RecordingSession.camera_id, RecordingGap.id, RecordingGap.started_at,
        RecordingGap.ended_at, RecordingGap.reason_code, literal("gaps")).join(
        RecordingSession, RecordingSession.id == RecordingGap.session_id).where(
        RecordingGap.started_at < end, or_(RecordingGap.ended_at.is_(None),
            (RecordingGap.ended_at > start) & (RecordingGap.ended_at > RecordingGap.started_at)))
    if camera_ids:
        segment = segment.where(RecordingSegment.camera_id.in_(camera_ids))
        gap = gap.where(RecordingSession.camera_id.in_(camera_ids))
    if scope is not None:
        segment = segment.where(RecordingSegment.camera_id.in_(scope))
        gap = gap.where(RecordingSession.camera_id.in_(scope))
    entry = union_all(segment, gap).subquery()
    page = db.execute(select(entry, Camera.name).join(Camera, Camera.id == entry.c.camera_id).order_by(
        entry.c.lower, entry.c.camera_id, entry.c.kind, entry.c.id).offset(offset).limit(limit + 1)).all()
    lanes = {key: {"camera_id": key, "camera_name": name, "intervals": [], "gaps": []}
             for key, name in names.items()}
    more = len(page) > limit
    if more:
        page.pop()
    for camera_id, identifier, lower, upper, label, kind, name in page:
        lane = lanes.get(camera_id)
        if lane is None:
            lane = lanes[camera_id] = {"camera_id": camera_id, "camera_name": name, "intervals": [], "gaps": []}
        item = {"from": iso_start(max(start, lower)), "to": iso(min(end, upper or end))}
        if kind == "intervals":
            item.update(id=identifier, state=label)
        else:
            item["reason"] = label
        lane[kind].append(item)
    result = {"from": iso(start), "to": iso(end), "time_basis": "approximate_server_recording_time",
              "next_offset": offset + limit if more else None}
    if grouped or len(names) != 1:
        result["cameras"] = [lanes[key] for key in sorted(lanes)]
    else:
        lane = next(iter(lanes.values()))
        result.update(camera_id=lane["camera_id"], intervals=lane["intervals"], gaps=lane["gaps"])
    return result


def days(db, camera_ids, start, end, *, limit, offset, scope=None):
    start, end = catalog_range(start, end)
    _selected(db, camera_ids)
    utc_offset = settings.attendance_utc_offset_minutes
    # Group every local start-date once. The latest ending segment in that group
    # covers any days it crosses. Floor SQL's input to seconds; SQLite's rounded
    # fractional seconds could otherwise move a segment into the next date.
    coverage = _coverage(start, end, camera_ids, scope)
    started = func.date(func.substr(coverage.c.lo, 1, 19), f"{utc_offset:+d} minutes")
    values = db.query(coverage.c.camera_id, started, func.max(coverage.c.hi)).group_by(
        coverage.c.camera_id, started).order_by(coverage.c.camera_id, started)
    by_camera = {}
    first_day, one_day = local_date(start), timedelta(days=1)
    cursor, previous_id, last_day = 0, None, None
    next_offset = None
    for camera_id, start_day, last_end in values.yield_per(128):
        day = max(first_day, date.fromisoformat(start_day))
        if previous_id == camera_id and day <= last_day:
            day = last_day + one_day
        through = local_date(min(end, last_end) - timedelta(microseconds=1))
        while day <= through:
            if cursor >= offset + limit:
                next_offset = cursor
                break
            if cursor >= offset:
                by_camera.setdefault(camera_id, []).append(day.isoformat())
            cursor += 1
            day += one_day
        if next_offset is not None:
            break
        last_day = max(last_day, through) if previous_id == camera_id else through
        previous_id = camera_id
    return {"from": iso(start), "to": iso(end), "utc_offset_minutes": utc_offset, "next_offset": next_offset,
            "cameras": [{"camera_id": camera_id, "days": active_days} for camera_id, active_days in by_camera.items()]}


def cameras(db, camera_ids, start, end, *, limit, offset, scope=None):
    start, end = catalog_range(start, end)
    _selected(db, camera_ids)
    coverage = _coverage(start, end, camera_ids, scope)
    page = db.query(Camera.id, Camera.name).filter(Camera.id.in_(select(coverage.c.camera_id))).order_by(
        Camera.id).offset(offset).limit(limit + 1).all()
    more = len(page) > limit
    if more:
        page.pop()
    return {"from": iso(start), "to": iso(end), "next_offset": offset + limit if more else None,
            "cameras": [{"camera_id": camera_id, "camera_name": name} for camera_id, name in page]}
