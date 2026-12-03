"""CRUD камер и реальная проверка RTSP-подключения (ffprobe)."""
import hashlib
import json
import logging
import subprocess
from datetime import datetime
from itertools import count
from typing import Optional
from uuid import UUID
from typing import Literal

from fastapi import HTTPException
from sqlalchemy import case, func, or_
from sqlalchemy.exc import SQLAlchemyError
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StrictBool, StrictInt, field_validator, model_validator
from sqlalchemy.orm import Session

from app.database.database import immediate_session
from app.database.models import (
    AttendanceCamera, Camera, CameraArchive, CameraProfile,
    DoorCrossing, GlobalEvent, GlobalObservation, GlobalPerson, OperatorRequest, PresenceSegment,
    HumanVisit, HumanJournalGap, Workplace,
)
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

def get_camera(db: Session, camera_id: int) -> Optional[Camera]:
    return db.get(Camera, camera_id)


def list_cameras(db: Session) -> list[Camera]:
    return db.query(Camera).order_by(Camera.channel, Camera.id).all()


def profiles_by_camera(db: Session, ids) -> dict[int, dict]:
    """Profile and source revision for many cameras in one query."""
    rows = db.query(CameraProfile, Workplace.name, Workplace.active, AttendanceCamera.source_revision).outerjoin(
        Workplace, Workplace.id == CameraProfile.workplace_id).outerjoin(
        AttendanceCamera, AttendanceCamera.camera_id == CameraProfile.camera_id).filter(
        CameraProfile.camera_id.in_(list(ids))).all()
    return {profile.camera_id: {
        "profile": {"workplace_id": profile.workplace_id, "workplace_name": workplace_name,
                    "workplace_active": workplace_active, "zone": profile.zone,
                    "ai_enabled": profile.ai_enabled, "ai_fps": profile.ai_fps,
                    "time_tracking": profile.time_tracking, "revision": profile.revision},
        "attendance": {"source_revision": source_revision}}
        for profile, workplace_name, workplace_active, source_revision in rows}


def camera_out(db: Session, camera: Camera | CameraSource, profiles: dict | None = None) -> dict:
    data = CameraOut.model_validate(camera).model_dump(mode="json")
    if profiles is None:
        profiles = profiles_by_camera(db, [camera.id])
    data.update(profiles.get(camera.id, {"profile": None, "attendance": None}))
    return data


class CameraProfileUpdate(BaseModel):
    """Only supplied fields change; null workplace unassigns and null ai_fps restores the default rate."""
    model_config = ConfigDict(extra="forbid")

    workplace_id: StrictInt | None = Field(default=None, gt=0)
    zone: Literal["INTERIOR", "ENTRANCE"] | None = None
    ai_enabled: StrictBool | None = None
    ai_fps: float | None = Field(default=None, gt=0, le=30, allow_inf_nan=False)
    time_tracking: StrictBool | None = None

    @model_validator(mode="after")
    def validate_update(self):
        for name in ("zone", "ai_enabled", "time_tracking"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} не может быть null")
        return self


class CameraProfileInput(CameraProfileUpdate):
    expected_revision: StrictInt = Field(ge=0)


def update_profile(db: Session, camera_id: int, data: CameraProfileUpdate, *,
                   expected_revision: int | None) -> None:
    """One compare-and-set transaction; bulk actions pass None because they are not stale-draft saves."""
    engine = db.get_bind().engine
    db.rollback()
    changes = data.model_dump(exclude_unset=True, exclude={"expected_revision"})
    try:
        with immediate_session(engine, publish=True) as writer:
            if writer.get(Camera, camera_id) is None:
                raise HTTPException(404, "Camera not found")
            row = writer.get(CameraProfile, camera_id)
            if row is None:
                raise HTTPException(503, "Camera profile unavailable")
            if expected_revision is not None and row.revision != expected_revision:
                raise HTTPException(409, "Настройки камеры изменились; обновите страницу")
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
            if changed:
                row.revision += 1
                row.updated_at = utcnow()
        db.expire_all()
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable; camera settings were not saved") from exc


def camera_snapshot(db: Session, camera_id: int) -> CameraSource | None:
    row = db.query(Camera, AttendanceCamera.source_revision).join(
        AttendanceCamera, AttendanceCamera.camera_id == Camera.id
    ).filter(Camera.id == camera_id).populate_existing().one_or_none()
    if row is None:
        return None
    camera, source_revision = row
    return CameraSource.from_camera(camera, source_revision=source_revision)


def _create_camera(writer: Session, data: CameraCreate) -> CameraSource:
    """Shared transactional core; the caller alone commits/publishes."""
    camera = Camera(**data.model_dump())
    writer.add(camera)
    writer.flush()
    config = AttendanceCamera(camera_id=camera.id)
    writer.add(config)
    writer.add(CameraProfile(camera_id=camera.id, zone="INTERIOR", ai_enabled=True, time_tracking=False,
                             revision=0))
    writer.flush()
    return CameraSource.from_camera(camera, source_revision=config.source_revision,
                                    publication_sequence=next(_publication_sequences),
                                    is_creation=True)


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


def _legacy_batch_result(result: dict) -> dict:
    cameras = []
    for row in result["cameras"]:
        camera = CameraOut.model_validate(row).model_dump(mode="json")
        profile = row.get("profile")
        camera["profile"] = ({key: profile[key] for key in (
            "workplace_id", "workplace_name", "workplace_active", "zone",
            "ai_enabled", "ai_fps", "time_tracking", "revision",
        )} if profile is not None else None)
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
                        return prior.result, [], True
                    # A pre-T3 live-only batch serialized the removed optional field as null.
                    if prior.payload_sha256 == _camera_batch_digest(dict(canonical, archive=None)):
                        return _legacy_batch_result(prior.result), [], True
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
            result = {"cameras": [camera_out(writer, source) for source in snapshots]}
            writer.add(OperatorRequest(id=str(data.request_id), operation="camera.batch",
                                       payload_sha256=digest, result=result))
        db.expire_all()
        return result, snapshots, False
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable; recorder was not created") from exc


def update_camera(db: Session, camera: Camera, data: CameraUpdate) -> tuple[CameraSource, set[str]]:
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
            config = writer.get(AttendanceCamera, camera_id)
            if config is None:
                raise HTTPException(503, "Attendance configuration unavailable")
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
                config.source_revision += 1
            writer.flush()
            snapshot = CameraSource.from_camera(
                current, source_revision=config.source_revision,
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
            from app.database.models import RecordingSession, RecordingSegment
            current = writer.get(Camera, camera_id)
            if current is None:
                raise HTTPException(status_code=404, detail="Camera not found")
            config = writer.get(AttendanceCamera, camera_id)
            # Old global events use a text JSON payload, not normalized FKs.
            # Transition endpoints are still used to name historical cameras.
            payload = case((func.json_valid(GlobalEvent.payload), GlobalEvent.payload), else_="{}")
            history = (
                writer.query(PresenceSegment.id).filter_by(camera_id=camera_id).first()
                or writer.query(HumanVisit.id).filter_by(camera_id=camera_id).first()
                or writer.query(HumanJournalGap.id).filter_by(camera_id=camera_id).first()
                or writer.query(RecordingSession.id).filter_by(camera_id=camera_id).first()
                or writer.query(RecordingSegment.id).filter_by(camera_id=camera_id).first()
                or writer.query(DoorCrossing.id).filter_by(camera_id=camera_id).first()
                or writer.query(GlobalPerson.id).filter_by(last_camera_id=camera_id).first()
                or writer.query(GlobalObservation.id).filter_by(camera_id=camera_id).first()
                or writer.query(GlobalEvent.id).filter(or_(
                    GlobalEvent.camera_id == camera_id,
                    func.json_extract(payload, "$.from_camera") == camera_id,
                    func.json_extract(payload, "$.to_camera") == camera_id,
                    func.json_extract(payload, "$.last_camera") == camera_id,
                )).first()
                or (config is not None and config.role is not None)
            )
            if history:
                raise HTTPException(status_code=409, detail="Camera has history; disable instead")
            if config is not None:
                writer.delete(config)
                writer.flush()
            profile = writer.get(CameraProfile, camera_id)
            if profile is not None:
                writer.delete(profile)
                writer.flush()
            # Legacy rows still restrict camera deletion until the T4 migration.
            archive = writer.get(CameraArchive, camera_id)
            if archive is not None:
                writer.delete(archive)
                writer.flush()
            writer.delete(current)
            deletion = CameraDeletion(camera_id, next(_publication_sequences))
        db.expire_all()
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    logger.info("Удалена камера #%d «%s»", camera_id, name)
    return deletion
