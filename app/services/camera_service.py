"""CRUD камер и реальная проверка RTSP-подключения (ffprobe)."""
import hashlib
import json
import logging
import subprocess
from datetime import datetime, timedelta
from itertools import count
from typing import Optional
from uuid import UUID
from typing import Literal

from fastapi import HTTPException
from sqlalchemy import column, or_, select, table
from sqlalchemy.exc import SQLAlchemyError
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StrictBool, StrictInt, field_validator, model_validator
from sqlalchemy.orm import Session

from app.config import settings
from app.database.database import immediate_session
from app.database.models import (
    Camera, CameraGroup, CameraProfile, CameraRecordingInterval, HumanJournalGap, HumanVisit, OperatorRequest,
    PresenceSegment, RecordingSession, RecordingSegment, Workplace,
)
from app.services.camera_group_service import GroupId
from app.rtsp.source import CONNECTION_FIELDS, CameraDeletion, CameraSource
from app.rtsp.dahua import build_rtsp_url, normalize_host
from app.rtsp.reader import parse_frame_rate
from app.media.process_guard import MediaProcessGuard
from app.time_utils import utcnow

logger = logging.getLogger("app.services.cameras")

# Captured under the DB write lock, so delayed publications retain commit order.
_publication_sequences = count(1)


# ------------------------------------------------------------------- схемы

class HostInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("nvr_host", mode="before", check_fields=False)
    @classmethod
    def bare_host(cls, value):
        return normalize_host(value) if isinstance(value, str) else value

    @field_validator("name", mode="before", check_fields=False)
    @classmethod
    def trimmed_name(cls, value):
        return value.strip() if isinstance(value, str) else value


class CameraCreate(HostInput):
    name: str = Field(min_length=1, max_length=100)
    nvr_host: str = Field(min_length=1, max_length=255)
    rtsp_port: StrictInt = Field(default=554, ge=1, le=65535)
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=255, repr=False)
    channel: StrictInt = Field(default=1, ge=1, le=64)
    stream_type: Literal["main", "sub"] = "main"
    enabled: StrictBool = True


class CameraUpdate(HostInput):
    """Blank or absent password keeps the stored secret for the same RTSP authority."""
    name: str | None = Field(default=None, min_length=1, max_length=100)
    nvr_host: str | None = Field(default=None, min_length=1, max_length=255)
    rtsp_port: StrictInt | None = Field(default=None, ge=1, le=65535)
    username: str | None = Field(default=None, min_length=1, max_length=100)
    password: str | None = Field(default=None, max_length=255, repr=False)
    channel: StrictInt | None = Field(default=None, ge=1, le=64)
    stream_type: Literal["main", "sub"] | None = None
    enabled: StrictBool | None = None

    @model_validator(mode="after")
    def validate_update(self):
        for name in self.model_fields_set - {"password"}:
            if getattr(self, name) is None:
                raise ValueError(f"{name} не может быть null")
        return self


class BatchChannel(HostInput):
    channel: StrictInt = Field(ge=1, le=64)
    name: str = Field(min_length=1, max_length=100)
    stream_type: Literal["main", "sub"] = "main"
    enabled: StrictBool = True


class CameraBatch(HostInput):
    request_id: UUID
    nvr_host: str = Field(min_length=1, max_length=255)
    rtsp_port: StrictInt = Field(default=554, ge=1, le=65535)
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=255, repr=False)
    channels: list[BatchChannel] = Field(min_length=1, max_length=64)

    _legacy_archive_null: bool = PrivateAttr(default=False)

    @model_validator(mode="wrap")
    @classmethod
    def validate_legacy_replay(cls, value, handler):
        if isinstance(value, dict) and "archive" in value and value["archive"] is None:
            fields = dict(value)
            del fields["archive"]
            batch = handler(fields)
            batch._legacy_archive_null = True
            return batch
        return handler(value)

    @field_validator("channels")
    @classmethod
    def unique_channels(cls, value):
        if len({item.channel for item in value}) != len(value):
            raise ValueError("Каналы регистратора должны быть уникальными")
        return value

class CameraOut(BaseModel):
    """Ответ API. Пароль никогда не возвращается — только факт его наличия."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    nvr_host: str
    rtsp_port: int
    username: str
    channel: int
    stream_type: str
    enabled: bool
    has_password: bool
    created_at: datetime
    updated_at: datetime


class ConnectionTestRequest(HostInput):
    """Параметры для проверки подключения без сохранения камеры.

    Пароль можно не указывать только при совпадении адреса, RTSP-порта и
    логина с сохранённой камерой, указанной в camera_id.
    """
    nvr_host: str = Field(min_length=1, max_length=255)
    rtsp_port: int = Field(default=554, ge=1, le=65535)
    username: str = Field(min_length=1, max_length=100)
    password: Optional[str] = Field(default=None, max_length=255, repr=False)
    camera_id: Optional[int] = None
    channel: int = Field(ge=1, le=64)
    stream_type: str = Field(pattern="^(main|sub)$")


class DiscoveryRequest(HostInput):
    nvr_host: str = Field(min_length=1, max_length=255)
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=255, repr=False)
    camera_id: int | None = None
    http_scheme: Literal["http", "https"] = "http"
    http_port: StrictInt = Field(default=80, ge=1, le=65535)

class ConnectionTestResult(BaseModel):
    success: bool
    error: Optional[str] = None
    codec: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    resolution: Optional[str] = None


# ------------------------------------------------------- проверка подключения

def rtsp_authority_matches(camera: Camera, *, nvr_host: str, rtsp_port: int, username: str) -> bool:
    if (rtsp_port, username) != (camera.rtsp_port, camera.username):
        return False
    if nvr_host == camera.nvr_host:
        return True
    try:
        return nvr_host == normalize_host(camera.nvr_host)
    except ValueError:
        return False


def test_rtsp_connection(
    *,
    nvr_host: str,
    rtsp_port: int,
    username: str,
    password: str,
    channel: int,
    stream_type: str,
    ffprobe_path: Optional[str],
    timeout: int = 10,
) -> ConnectionTestResult:
    """Реально открывает RTSP-поток через ffprobe.

    Ошибки наружу отдаются generic-текстом: без пароля, без URL, без
    деталей stderr (они могут содержать URL с учётными данными).
    """
    try:
        MediaProcessGuard.require()
    except HTTPException:
        return ConnectionTestResult(success=False, error="MEDIA_PROCESS_CONTAINMENT_UNAVAILABLE")
    if not ffprobe_path:
        return ConnectionTestResult(
            success=False, error="FFmpeg/ffprobe не найден на сервере"
        )

    url = build_rtsp_url(nvr_host, rtsp_port, username, password, channel, stream_type)
    cmd = [
        ffprobe_path, "-v", "error",
        "-rtsp_transport", "tcp",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate",
        "-of", "json",
        url,
    ]
    logger.info(
        "Проверка подключения: %s:%s канал %d (%s)",
        nvr_host, rtsp_port, channel, stream_type,
    )
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=timeout + 5, close_fds=True)
    except subprocess.TimeoutExpired:
        return ConnectionTestResult(
            success=False, error="Unable to connect to RTSP stream (timeout)"
        )

    if result.returncode != 0:
        # External stderr may contain credentials outside a URL. Do not log it.
        logger.warning("STREAM_UNAVAILABLE")
        return ConnectionTestResult(
            success=False, error="Unable to connect to RTSP stream."
        )

    try:
        stream = json.loads(result.stdout.decode("utf-8", "replace"))["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError):
        return ConnectionTestResult(
            success=False, error="Unable to connect to RTSP stream."
        )

    return ConnectionTestResult(
        success=True,
        codec=str(stream.get("codec_name") or "unknown"),
        width=width,
        height=height,
        fps=parse_frame_rate(stream.get("avg_frame_rate")),
        resolution=f"{width}x{height}",
    )


# -------------------------------------------------------------------- CRUD

_camera_incarnations = table("operator_camera_incarnations", column("camera_id"), column("incarnation"))


def _incarnation(db: Session, camera_id: int) -> str:
    return db.execute(select(_camera_incarnations.c.incarnation).where(
        _camera_incarnations.c.camera_id == camera_id)).scalar_one()


def _require_camera_incarnation(writer: Session, camera_id: int, expected: str | None) -> None:
    if expected is None:
        return
    identity = writer.scalar(select(_camera_incarnations.c.incarnation).where(
        _camera_incarnations.c.camera_id == camera_id))
    if identity != expected:
        raise HTTPException(409, "Состав камер изменился. Выберите камеру заново.")


def get_camera(db: Session, camera_id: int) -> Optional[Camera]:
    return db.get(Camera, camera_id)


def _profile_query(db: Session, *entities):
    identity = _camera_incarnations.c
    return db.query(*entities, CameraProfile, Workplace.name, Workplace.active, CameraGroup.name,
                    identity.incarnation).select_from(CameraProfile).outerjoin(
        Workplace, Workplace.id == CameraProfile.workplace_id).outerjoin(
        CameraGroup, CameraGroup.id == CameraProfile.group_id).outerjoin(
        _camera_incarnations, identity.camera_id == CameraProfile.camera_id)


def camera_catalog(db: Session, *, group_id: int | Literal["none"] | None, hidden: bool | None,
                   ai: bool | None, q: str | None) -> tuple[list[Camera], dict[int, dict]]:
    query = _profile_query(db, Camera).join(Camera, Camera.id == CameraProfile.camera_id)
    if group_id is not None:
        query = query.filter(CameraProfile.group_id == (None if group_id == "none" else group_id))
    if hidden is not None:
        query = query.filter(CameraProfile.hidden == hidden)
    if ai is not None:
        query = query.filter(CameraProfile.ai_enabled == ai)
    needle = q.strip().casefold() if q else ""
    cameras, profiles = [], {}
    for camera, profile, workplace_name, workplace_active, group_name, incarnation in query.order_by(Camera.channel, Camera.id):
        # SQLite LIKE/LOWER are ASCII-only. This catalog search is literal, not glob syntax.
        if needle and not (needle in camera.name.casefold() or needle in camera.nvr_host.casefold()
                           or needle in str(camera.channel)):
            continue
        cameras.append(camera)
        profiles[camera.id] = _profile_view(profile, workplace_name, workplace_active, group_name, incarnation)
    _add_recording_intervals(db, profiles)
    return cameras, profiles


def _add_recording_intervals(db: Session, profiles: dict[int, dict]) -> None:
    if not profiles:
        return
    for camera_id, weekday, start, end in db.query(
        CameraRecordingInterval.camera_id, CameraRecordingInterval.weekday,
        CameraRecordingInterval.start_minute, CameraRecordingInterval.end_minute,
    ).filter(CameraRecordingInterval.camera_id.in_(profiles)).order_by(
        CameraRecordingInterval.camera_id, CameraRecordingInterval.weekday,
        CameraRecordingInterval.start_minute,
    ):
        profiles[camera_id]["profile"]["recording_intervals"].append(
            {"weekday": weekday, "start_minute": start, "end_minute": end})


def _profile_view(profile, workplace_name, workplace_active, group_name, incarnation) -> dict:
    return {
        "profile": {"workplace_id": profile.workplace_id, "workplace_name": workplace_name,
                    "workplace_active": workplace_active,
                    "group_id": profile.group_id, "group_name": group_name, "hidden": profile.hidden,
                    "ai_enabled": profile.ai_enabled, "ai_fps": profile.ai_fps,
                    "time_tracking": profile.time_tracking, "revision": profile.revision,
                    "continuous_recording": profile.continuous_recording, "recording_intervals": []},
        "attendance": {"source_revision": profile.source_revision},
        "incarnation": incarnation,
    }


def profiles_by_camera(db: Session, ids) -> dict[int, dict]:
    profiles = {profile.camera_id: _profile_view(profile, workplace_name, workplace_active, group_name, incarnation)
                for profile, workplace_name, workplace_active, group_name, incarnation in
                _profile_query(db).filter(CameraProfile.camera_id.in_(ids))}
    _add_recording_intervals(db, profiles)
    return profiles


def camera_out(db: Session, camera: Camera | CameraSource, profiles: dict | None = None) -> dict:
    data = CameraOut.model_validate(camera).model_dump(mode="json")
    if profiles is None:
        profiles = profiles_by_camera(db, [camera.id])
    data.update(profiles.get(camera.id, {"profile": None, "attendance": None, "incarnation": None}))
    return data


class RecordingIntervalInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weekday: StrictInt = Field(ge=0, le=6)
    start_minute: StrictInt = Field(ge=0, lt=1440)
    end_minute: StrictInt = Field(ge=0, le=1440)


class CameraProfileUpdate(BaseModel):
    """Partial profile update; null group/workplace unassigns, null AI rate restores its default."""
    model_config = ConfigDict(extra="forbid")

    workplace_id: StrictInt | None = Field(default=None, gt=0, le=2**63 - 1)
    group_id: GroupId | None = None
    hidden: StrictBool | None = None
    ai_enabled: StrictBool | None = None
    ai_fps: float | None = Field(default=None, gt=0, le=30, allow_inf_nan=False)
    time_tracking: StrictBool | None = None
    continuous_recording: StrictBool | None = None
    recording_intervals: list[RecordingIntervalInput] | None = Field(default=None, max_length=10080)

    @field_validator("recording_intervals")
    @classmethod
    def normalize_recording_intervals(cls, intervals):
        if intervals is None:
            return None
        canonical = []
        for interval in intervals:
            if interval.start_minute == interval.end_minute:
                raise ValueError("Интервал записи не может иметь нулевую длину")
            if interval.start_minute < interval.end_minute:
                canonical.append(interval)
            else:
                canonical.append(RecordingIntervalInput(
                    weekday=interval.weekday, start_minute=interval.start_minute, end_minute=1440))
                if interval.end_minute:
                    canonical.append(RecordingIntervalInput(
                        weekday=(interval.weekday + 1) % 7, start_minute=0, end_minute=interval.end_minute))
        canonical.sort(key=lambda item: (item.weekday, item.start_minute))
        for before, after in zip(canonical, canonical[1:]):
            if before.weekday == after.weekday and before.end_minute > after.start_minute:
                raise ValueError("Интервалы записи не могут пересекаться")
        return canonical

    @model_validator(mode="after")
    def validate_update(self):
        for name in ("ai_enabled", "time_tracking", "continuous_recording", "recording_intervals", "hidden"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} не может быть null")
        return self


class CameraProfileInput(CameraProfileUpdate):
    expected_revision: StrictInt = Field(ge=0)


def update_profile(db: Session, camera_id: int, data: CameraProfileUpdate, *,
                   expected_revision: int | None, expected_incarnation: str | None = None) -> None:
    """One compare-and-set transaction; bulk actions pass None because they are not stale-draft saves."""
    engine = db.get_bind().engine
    db.rollback()
    changes = data.model_dump(exclude_unset=True, exclude={"expected_revision"})
    recording_intervals = changes.pop("recording_intervals", None)
    try:
        with immediate_session(engine, publish=True) as writer:
            if writer.get(Camera, camera_id) is None:
                raise HTTPException(404, "Camera not found")
            _require_camera_incarnation(writer, camera_id, expected_incarnation)
            row = writer.get(CameraProfile, camera_id)
            if row is None:
                raise HTTPException(503, "Camera profile unavailable")
            if expected_revision is not None and row.revision != expected_revision:
                raise HTTPException(409, "Настройки камеры изменились; обновите страницу")
            group_id = changes.get("group_id")
            if group_id is not None and writer.get(CameraGroup, group_id) is None:
                raise HTTPException(422, "Группа камер не найдена")
            workplace_id = changes.get("workplace_id")
            if workplace_id is not None:
                workplace = writer.get(Workplace, workplace_id)
                if workplace is None:
                    raise HTTPException(422, "Рабочее место не найдено")
                if not workplace.active and workplace_id != row.workplace_id:
                    raise HTTPException(422, "Выберите активное рабочее место")
            # Time tracking needs AI; the two switches never contradict each other.
            if changes.get("time_tracking") is True:
                changes["ai_enabled"] = True
            if changes.get("ai_enabled") is False:
                changes["time_tracking"] = False
            changed = False
            for name, value in changes.items():
                if getattr(row, name) != value:
                    setattr(row, name, value)
                    changed = True
            if recording_intervals is not None:
                existing = writer.query(CameraRecordingInterval).filter_by(camera_id=camera_id).order_by(
                    CameraRecordingInterval.weekday, CameraRecordingInterval.start_minute)
                if recording_intervals != [
                    {"weekday": entry.weekday, "start_minute": entry.start_minute, "end_minute": entry.end_minute}
                    for entry in existing
                ]:
                    existing.order_by(None).delete(synchronize_session=False)
                    writer.add_all(CameraRecordingInterval(camera_id=camera_id, **entry)
                                   for entry in recording_intervals)
                    changed = True
            if changed:
                row.revision += 1
                row.updated_at = utcnow()
        db.expire_all()
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable; camera settings were not saved") from exc


def recording_clock(now: datetime) -> tuple[int, int]:
    local = now + timedelta(minutes=settings.attendance_utc_offset_minutes)
    return local.weekday(), local.hour * 60 + local.minute


def scheduled_recording_sources(db: Session, now: datetime, *, camera_id: int | None = None):
    """Eligible enabled cameras; callers may narrow the query inside admission."""
    weekday, minute = recording_clock(now)
    interval = db.query(CameraRecordingInterval.camera_id).filter(
        CameraRecordingInterval.camera_id == Camera.id,
        CameraRecordingInterval.weekday == weekday,
        CameraRecordingInterval.start_minute <= minute,
        CameraRecordingInterval.end_minute > minute,
    ).exists()
    query = db.query(Camera.id, CameraProfile.source_revision).join(
        CameraProfile, CameraProfile.camera_id == Camera.id).filter(
        Camera.enabled.is_(True), or_(CameraProfile.continuous_recording.is_(True), interval))
    return query if camera_id is None else query.filter(Camera.id == camera_id)


def _sources(db):
    return db.query(Camera, CameraProfile.source_revision, _camera_incarnations.c.incarnation).join(
        CameraProfile, CameraProfile.camera_id == Camera.id).join(
        _camera_incarnations, _camera_incarnations.c.camera_id == Camera.id)


def enabled_camera_sources(db: Session) -> list[CameraSource]:
    return [CameraSource.from_camera(camera, source_revision=revision, incarnation=identity)
            for camera, revision, identity in _sources(db).filter(Camera.enabled.is_(True))]


def camera_snapshot(db: Session, camera_id: int) -> CameraSource | None:
    row = _sources(db).filter(Camera.id == camera_id).populate_existing().one_or_none()
    if row is None:
        return None
    camera, source_revision, identity = row
    return CameraSource.from_camera(camera, source_revision=source_revision, incarnation=identity)


def _create_camera(writer: Session, data: CameraCreate) -> CameraSource:
    """Shared transactional core; the caller alone commits/publishes."""
    camera = Camera(**data.model_dump())
    writer.add(camera)
    writer.flush()
    profile = CameraProfile(camera_id=camera.id, ai_enabled=True, time_tracking=False, revision=0)
    writer.add(profile)
    writer.flush()
    return CameraSource.from_camera(camera, source_revision=profile.source_revision,
                                    publication_sequence=next(_publication_sequences),
                                    is_creation=True, incarnation=_incarnation(writer, camera.id))


def create_camera(db: Session, data: CameraCreate) -> CameraSource:
    engine = db.get_bind().engine
    db.rollback()
    try:
        with immediate_session(engine, publish=True) as writer:
            snapshot = _create_camera(writer, data)
        db.expire_all()
        return snapshot
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable; camera was not created") from exc


def _camera_batch_digest(canonical: dict) -> str:
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def _batch_result(result: dict) -> dict:
    cameras = []
    for row in result["cameras"]:
        camera = CameraOut.model_validate(row).model_dump(mode="json")
        profile = row.get("profile")
        camera["profile"] = ({key: profile[key] for key in (
            "workplace_id", "workplace_name", "workplace_active",
            "ai_enabled", "ai_fps", "time_tracking", "revision",
        )} if profile is not None else None)
        if profile is not None:
            # A batch creates new, manual-only profiles. Replay the creation
            # snapshot, never today's schedule or arbitrary keys from an old receipt.
            camera["profile"].update(group_id=None, group_name=None, hidden=False,
                                     continuous_recording=False, recording_intervals=[])
        attendance = row.get("attendance")
        camera["attendance"] = ({"source_revision": attendance["source_revision"]}
                                if attendance is not None else None)
        cameras.append(camera)
    return {"cameras": cameras}


def create_camera_batch(db: Session, data: CameraBatch) -> tuple[dict, list[CameraSource], bool]:
    canonical = data.model_dump(mode="json", exclude={"request_id"})
    digest = None if data._legacy_archive_null else _camera_batch_digest(canonical)
    engine = db.get_bind().engine
    db.rollback()
    try:
        with immediate_session(engine, publish=True) as writer:
            prior = writer.get(OperatorRequest, str(data.request_id))
            if prior is not None:
                if prior.operation == "camera.batch":
                    if digest is not None and prior.payload_sha256 == digest:
                        return _batch_result(prior.result), [], True
                    # A pre-T3 live-only batch serialized the removed optional field as null.
                    if prior.payload_sha256 == _camera_batch_digest(dict(canonical, archive=None)):
                        return _batch_result(prior.result), [], True
                raise HTTPException(409, "Этот request_id уже использован с другими данными")
            if digest is None:
                raise HTTPException(422, "Устаревший формат допустим только для повтора сохранённого запроса")
            # Existing legacy hosts may not yet be normalized in storage.
            candidates = writer.query(Camera).filter_by(rtsp_port=data.rtsp_port, username=data.username).all()
            existing = set()
            for camera in candidates:
                try:
                    host = normalize_host(camera.nvr_host)
                except ValueError:
                    continue
                existing.add((host, camera.channel, camera.stream_type))
            if any((data.nvr_host, item.channel, item.stream_type) in existing for item in data.channels):
                raise HTTPException(409, "Этот канал и поток уже добавлены")
            shared = data.model_dump(exclude={"request_id", "channels"})
            snapshots = [_create_camera(writer, CameraCreate(**shared, **item.model_dump())) for item in data.channels]
            result = _batch_result({"cameras": [camera_out(writer, source) for source in snapshots]})
            writer.add(OperatorRequest(id=str(data.request_id), operation="camera.batch",
                                       payload_sha256=digest, result=result))
        db.expire_all()
        return result, snapshots, False
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable; recorder was not created") from exc


def update_camera(db: Session, camera: Camera, data: CameraUpdate, *,
                  expected_incarnation: str | None = None) -> tuple[CameraSource, set[str]]:
    """Capture the source/revision pair under the write lock, then commit it."""
    camera_id = camera.id
    engine = db.get_bind().engine
    db.rollback()
    changed: set[str] = set()
    try:
        with immediate_session(engine, publish=True) as writer:
            current = writer.get(Camera, camera_id)
            if current is None:
                raise HTTPException(404, "Camera not found")
            identity = _incarnation(writer, camera_id)
            if expected_incarnation is not None and expected_incarnation != identity:
                raise HTTPException(409, "Состав камер изменился. Выберите камеру заново.")
            profile = writer.get(CameraProfile, camera_id)
            if profile is None:
                raise HTTPException(503, "Camera profile unavailable")
            changes = data.model_dump(exclude_unset=True)
            if (not data.password and changes.keys() & {"nvr_host", "rtsp_port", "username"}
                    and not rtsp_authority_matches(
                        current, nvr_host=changes.get("nvr_host", current.nvr_host),
                        rtsp_port=changes.get("rtsp_port", current.rtsp_port),
                        username=changes.get("username", current.username))):
                raise HTTPException(422, "При смене адреса, RTSP-порта или логина введите пароль на шаге «Подключение»")
            for field, value in changes.items():
                if field == "password" and not value:
                    continue
                if getattr(current, field) != value:
                    setattr(current, field, value)
                    changed.add(field)
            if changed & CONNECTION_FIELDS:
                profile.source_revision += 1
            writer.flush()
            snapshot = CameraSource.from_camera(
                current, source_revision=profile.source_revision, incarnation=identity,
                publication_sequence=next(_publication_sequences))
        db.expire_all()
        return snapshot, changed
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable; camera was not changed") from exc


def delete_camera(db: Session, camera: Camera | CameraSource, *, has_pending=None) -> CameraDeletion:
    """Delete without history loss and capture the ordered publication tombstone."""
    camera_id, name = camera.id, camera.name
    bind = db.get_bind().engine
    db.rollback()
    try:
        with immediate_session(bind, publish=True) as writer:
            # The same publication fence protects worker admission. Keep this
            # check inside the transaction, not around post-commit publication.
            if has_pending is not None and has_pending(camera_id):
                raise HTTPException(409, "Camera has pending journal work; disable instead")
            current = writer.get(Camera, camera_id)
            if current is None:
                raise HTTPException(status_code=404, detail="Camera not found")
            history = (
                writer.query(PresenceSegment.id).filter_by(camera_id=camera_id).first()
                or writer.query(HumanVisit.id).filter_by(camera_id=camera_id).first()
                or writer.query(HumanJournalGap.id).filter_by(camera_id=camera_id).first()
                or writer.query(RecordingSession.id).filter_by(camera_id=camera_id).first()
                or writer.query(RecordingSegment.id).filter_by(camera_id=camera_id).first()
            )
            if history:
                raise HTTPException(status_code=409, detail="Camera has history; disable instead")
            writer.delete(current)
            deletion = CameraDeletion(camera_id, next(_publication_sequences))
        db.expire_all()
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    logger.info("Удалена камера #%d «%s»", camera_id, name)
    return deletion
