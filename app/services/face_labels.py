"""Operator queue and label revisions for private camera-face crops."""
import json
from base64 import b64decode, urlsafe_b64encode
from hashlib import sha256
from uuid import UUID

from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.orm import Session

from app.database.database import immediate_session, read_snapshot
from app.database.models import (
    Employee, FaceCollectionGroup as Group, FaceCollectionPilot as Pilot,
    FaceCollectionRequest, FaceCollectionSample as Sample,
    FaceCollectionSession as CaptureSession, FaceCollectionTrack as Track,
)
from app.services.face_collection import FaceCollection, FaceCollectionError, _iso
from app.services.face_material import InvalidMaterial, MaterialUnavailable, _crop_digest

_LABEL_OPERATION = "LABEL_SAMPLES"
_CANDIDATE_NAME = case((CaptureSession.role == "REFERENCE", Sample.best_candidate_name))
_SQLITE_MAX = 2**63 - 1


def _available(stmt, now, camera_id=None, session_id=None):
    stmt = (stmt.select_from(Sample).join(Group, Group.id == Sample.group_id)
            .join(CaptureSession, CaptureSession.id == Group.session_id).where(Sample.expires_at > now))
    if camera_id is not None:
        stmt = stmt.where(Group.camera_id == camera_id)
    if session_id is not None:
        stmt = stmt.where(Group.session_id == session_id)
    return stmt


def _cursor(value: str, scope: list) -> tuple[str | None, str]:
    try:
        decoded = b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
        name, group_id, saved_scope = json.loads(decoded)
        if ((name is not None and (not isinstance(name, str) or len(name) > 150))
                or not isinstance(group_id, str) or str(UUID(group_id)) != group_id or saved_scope != scope):
            raise ValueError
    except (ValueError, TypeError):
        raise FaceCollectionError("INVALID_CURSOR", "Неверная страница. Обновите очередь.", 422) from None
    return name, group_id


def _candidate_identity(key: str) -> tuple[str, int]:
    pilot, separator, employee = key.partition(":")
    try:
        if (not separator or str(UUID(pilot)) != pilot or not employee.isascii() or not employee.isdecimal()
                or employee.startswith("0") or not 1 <= int(employee) <= _SQLITE_MAX):
            raise ValueError
    except ValueError:
        raise FaceCollectionError("INVALID_CANDIDATE", "Неверный кандидат.", 422) from None
    return pilot, int(employee)


def list_groups(collection: FaceCollection, *, camera_id, session_id, group_id, status,
                candidate_id, cursor, limit) -> dict:
    scope = [camera_id, session_id, status, candidate_id]
    predicates = []
    if status is not None:
        predicates.append(Sample.decision == status)
    if candidate_id == "none":
        predicates.append(Sample.best_candidate_id.is_(None))
    elif candidate_id is not None:
        pilot_id, employee_id = _candidate_identity(candidate_id)
        predicates.extend((CaptureSession.pilot_id == pilot_id, Sample.best_candidate_id == employee_id))
    quality = (func.min(Sample.native_width, Sample.native_height).desc(), Sample.sharpness.desc(),
               Sample.det_score.desc(), Sample.seq)
    columns = [Group.id, Group.session_id, CaptureSession.role, Group.camera_id, Sample.camera_name,
               Track.track_id, _CANDIDATE_NAME.label("candidate_name"),
               func.count().over(partition_by=Group.id).label("count")]
    if predicates:
        matched = and_(*predicates)
        columns.append(matched.label("matched"))
        quality = (matched.desc(), *quality)
    columns.append(func.row_number().over(partition_by=Group.id, order_by=quality).label("position"))

    query = _available(select(*columns), collection.clock(), camera_id, session_id)
    query = query.join(Track, Track.id == Group.track_key_id)
    if group_id is not None:
        if cursor is not None:
            raise FaceCollectionError("INVALID_CURSOR", "Курсор не применяется к отдельной группе.", 422)
        query = query.where(Group.id == group_id)
    if candidate_id is not None:
        # A candidate filter may not select or reject an evaluation row based on its guess.
        query = query.where(CaptureSession.role == "REFERENCE")
    ranked = query.subquery()
    c = ranked.c
    name = c.candidate_name.collate("UNICODE_NOCASE")
    stmt = select(c.id, c.session_id, c.role, c.camera_id, c.camera_name, c.track_id,
                  c["count"], c.candidate_name).where(c.position == 1)
    if predicates:
        stmt = stmt.where(c.matched)
    if cursor is not None:
        last_name, last_id = _cursor(cursor, scope)
        # Null names sort last. The same collation must be used for ordering and seeking.
        if last_name is None:
            stmt = stmt.where(name.is_(None), c.id > last_id)
        else:
            stmt = stmt.where(or_(name.is_(None), name > last_name, and_(name == last_name, c.id > last_id)))
    stmt = stmt.order_by(name.is_(None), name, c.id).limit(limit + 1)
    rows = read_snapshot(collection.engine, lambda db: db.execute(stmt).all())
    next_cursor = None
    if len(rows) > limit:
        rows.pop()
        anchor = rows[-1]
        encoded = json.dumps([anchor.candidate_name, anchor.id, scope], ensure_ascii=False, separators=(",", ":"))
        next_cursor = urlsafe_b64encode(encoded.encode()).decode().rstrip("=")
    return {"groups": [dict(row._mapping, camera_id=str(row.camera_id), track_id=str(row.track_id)) for row in rows],
            "next_cursor": next_cursor}


def list_candidates(collection: FaceCollection, *, camera_id, session_id) -> list[dict]:
    # A pilot freezes employee incarnations; the same numeric ID in a later pilot can name someone else.
    name = func.min(Sample.best_candidate_name.collate("UNICODE_NOCASE"))
    stmt = _available(select(Pilot.id, Pilot.created_at, Sample.best_candidate_id, name),
                      collection.clock(), camera_id, session_id)
    stmt = (stmt.join(Pilot, Pilot.id == CaptureSession.pilot_id)
            .where(CaptureSession.role == "REFERENCE", Sample.best_candidate_id.is_not(None))
            .group_by(Pilot.id, Pilot.created_at, Sample.best_candidate_id)
            .order_by(name.collate("UNICODE_NOCASE"), Pilot.created_at, Pilot.id, Sample.best_candidate_id))
    return read_snapshot(collection.engine, lambda db: [
        {"id": f"{pilot_id}:{employee_id}", "name": candidate_name, "employee_id": str(employee_id),
         "pilot_started_at": _iso(pilot_started_at)}
        for pilot_id, pilot_started_at, employee_id, candidate_name in db.execute(stmt)
    ])


def list_employees(collection: FaceCollection) -> list[dict]:
    stmt = (select(Employee.id, Employee.name, Employee.created_at).where(Employee.active.is_(True))
            .order_by(Employee.name.collate("UNICODE_NOCASE"), Employee.id))
    return read_snapshot(collection.engine, lambda db: [{"id": str(row.id), "name": row.name,
                                                        "created_at": _iso(row.created_at)}
                                                       for row in db.execute(stmt)])


def list_samples(collection: FaceCollection, group_id: str) -> list[dict]:
    stmt = select(Sample.id, Sample.group_id, Sample.label_revision, Sample.decision, Sample.labeled_employee_id,
                  Sample.native_width, Sample.native_height, Sample.sharpness, Sample.det_score, Sample.captured_at,
                  _CANDIDATE_NAME.label("candidate_name"), Sample.promoted,
                  Employee.name.label("labeled_employee_name"))
    stmt = (_available(stmt, collection.clock()).outerjoin(Employee, Employee.id == Sample.labeled_employee_id)
            .where(Group.id == group_id).order_by(Sample.seq))
    rows = read_snapshot(collection.engine, lambda db: db.execute(stmt).all())
    if not rows:
        raise FaceCollectionError("GROUP_NOT_FOUND", "Образцы этой группы больше недоступны.", 404)
    return [dict(row._mapping, captured_at=_iso(row.captured_at),
                 labeled_employee_id=None if row.labeled_employee_id is None else str(row.labeled_employee_id))
            for row in rows]


def _read_crop(collection: FaceCollection, row) -> bytes | None:
    try:
        jpeg = collection.material.read_jpeg(row.material_key, expected_bytes=row.material_bytes)
        # The file checksum alone would also accept a different intact object with the same length.
        return jpeg if _crop_digest(jpeg).hex() == row.crop_sha256 else None
    except (InvalidMaterial, MaterialUnavailable):
        return None


def sample_image(collection: FaceCollection, sample_id: str) -> bytes | None:
    with collection.storage_guard():
        stmt = select(Sample.material_key, Sample.material_bytes, Sample.crop_sha256, Sample.expires_at).where(
            Sample.id == sample_id, Sample.expires_at > collection.clock(),
        )
        row = read_snapshot(collection.engine, lambda db: db.execute(stmt).one_or_none())
        if row is None:
            return None
        jpeg = _read_crop(collection, row)
        return jpeg if row.expires_at > collection.clock() else None


def _label_conflict() -> FaceCollectionError:
    return FaceCollectionError("LABEL_CONFLICT", "Выбранные образцы изменились или недоступны. Обновите группу.", 409)


def _receipt(db: Session, request_id: str, fingerprint: str) -> dict | None:
    receipt = db.get(FaceCollectionRequest, request_id)
    if receipt is None:
        return None
    if receipt.operation != _LABEL_OPERATION or receipt.payload_sha256 != fingerprint:
        raise FaceCollectionError("REQUEST_CONFLICT", "Этот запрос уже использован с другими данными.", 409)
    return receipt.result


def _selection(db: Session, group_id: str, revisions: dict[str, int], now) -> list[Sample]:
    rows = list(db.scalars(select(Sample).where(Sample.group_id == group_id, Sample.id.in_(revisions),
                                               Sample.expires_at > now)))
    if len(rows) != len(revisions) or any(row.label_revision != revisions[row.id] for row in rows):
        raise _label_conflict()
    return rows


def save_labels(collection: FaceCollection, payload: dict) -> dict:
    request_id, group_id = payload["request_id"], payload["group_id"]
    decision, employee_id = payload["decision"], payload["employee_id"]
    revisions = {item["id"]: item["label_revision"] for item in payload["samples"]}
    canonical = [group_id, decision, employee_id, payload["employee_created_at"], sorted(revisions.items())]
    fingerprint = sha256(json.dumps(canonical, separators=(",", ":")).encode()).hexdigest()

    def prepare(db: Session):
        replay = _receipt(db, request_id, fingerprint)
        if replay is not None:
            return replay, ()
        return None, _selection(db, group_id, revisions, collection.clock())

    # Acquisition order matches the capture writer/cleanup. No file access is permitted
    # from the write transaction; capture metadata and operator revisions are rechecked there.
    with collection.storage_guard():
        replay, selected = read_snapshot(collection.engine, prepare)
        if replay is not None:
            return replay
        for row in selected:
            if _read_crop(collection, row) is None:
                raise _label_conflict()

        with immediate_session(collection.engine) as db:
            replay = _receipt(db, request_id, fingerprint)
            if replay is not None:
                return replay
            now = collection.clock()
            rows = _selection(db, group_id, revisions, now)
            if decision == "EMPLOYEE":
                created_at = db.scalar(select(Employee.created_at).where(Employee.id == employee_id,
                                                                         Employee.active.is_(True)))
                if created_at is None or _iso(created_at) != payload["employee_created_at"]:
                    raise FaceCollectionError("EMPLOYEE_UNAVAILABLE", "Сотрудник изменился или больше недоступен.", 409)
            changed = [row for row in rows if row.decision != decision or row.labeled_employee_id != employee_id]
            if any(row.promoted for row in changed):
                raise FaceCollectionError("SAMPLE_PROMOTED", "Сначала отзовите опубликованный эталон.", 409)
            for row in changed:
                row.decision = decision
                row.labeled_employee_id = employee_id
                row.label_revision += 1
                row.labeled_at = max(now, row.captured_at)
                row.expires_at = collection.sample_expiry(row.captured_at, decision)
            result = {"changed": len(changed)}
            db.add(FaceCollectionRequest(id=request_id, operation=_LABEL_OPERATION, payload_sha256=fingerprint,
                                         result=result, created_at=now))
            return result
