"""Модели данных.

RTSP URL в базе НЕ хранится — генерируется из параметров.
AI-таблицы (сотрудники, лица, присутствие) хранят эмбеддинги в BLOB.
"""
from datetime import datetime, timezone

from sqlalchemy import (
    DDL, JSON, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer,
    LargeBinary, String, UniqueConstraint, event, text,
)
from sqlalchemy.ext.hybrid import hybrid_property
from sqlalchemy.orm import Mapped, mapped_column

from app.database import operator_schema
from app.database.database import Base
from app.time_utils import utcnow


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    nvr_host: Mapped[str] = mapped_column(String(255))
    rtsp_port: Mapped[int] = mapped_column(Integer, default=554)
    username: Mapped[str] = mapped_column(String(100))
    # Пароль хранится в БД (не в .env), но никогда не отдаётся наружу через API
    password: Mapped[str] = mapped_column(String(255))
    channel: Mapped[int] = mapped_column(Integer)
    stream_type: Mapped[str] = mapped_column(String(10), default="main")  # 'main' | 'sub'
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)

    @hybrid_property
    def has_password(self) -> bool:
        return bool(self.password)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Camera id={self.id} name={self.name!r} host={self.nvr_host} ch={self.channel}>"


class RecordingSession(Base):
    __tablename__ = "recording_sessions"
    __table_args__ = (
        CheckConstraint("status IN ('STARTING','RECORDING','RECONNECTING','STOPPING','STOPPED','COMPLETED','FAILED','INTERRUPTED')"),
        Index("uq_recording_active_camera", "camera_id", unique=True,
              sqlite_where=text("status IN ('STARTING','RECORDING','RECONNECTING','STOPPING')")),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="RESTRICT"))
    camera_name: Mapped[str] = mapped_column(String(100))
    source_revision: Mapped[int] = mapped_column(Integer)
    requested_at: Mapped[datetime] = mapped_column(DateTime)
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    deadline_at: Mapped[datetime] = mapped_column(DateTime)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime)
    status: Mapped[str] = mapped_column(String(20))
    reason_code: Mapped[str | None] = mapped_column(String(64))


class RecordingConnection(Base):
    __tablename__ = "recording_connections"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("recording_sessions.id", ondelete="RESTRICT"))
    directory: Mapped[str] = mapped_column(String(200), unique=True)
    source_revision: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    anchor_utc: Mapped[datetime | None] = mapped_column(DateTime)
    media_origin_seconds: Mapped[float | None] = mapped_column(Float)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime)


class RecordingSegment(Base):
    __tablename__ = "recording_segments"
    __table_args__ = (
        CheckConstraint("state IN ('READY','EXPIRED','MISSING','CORRUPT','DELETING','UNINDEXED')"),
        CheckConstraint("state != 'READY' OR (started_at IS NOT NULL AND ended_at IS NOT NULL AND duration_ms > 0)"),
        CheckConstraint("duration_ms >= 0"), CheckConstraint("bytes >= 0"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("recording_sessions.id", ondelete="RESTRICT"))
    connection_id: Mapped[str] = mapped_column(ForeignKey("recording_connections.id", ondelete="RESTRICT"))
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="RESTRICT"))
    source_revision: Mapped[int] = mapped_column(Integer)
    storage_key: Mapped[str] = mapped_column(String(250), unique=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    bytes: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    codec: Mapped[str | None] = mapped_column(String(32))
    state: Mapped[str] = mapped_column(String(20))


class RecordingGap(Base):
    __tablename__ = "recording_gaps"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("recording_sessions.id", ondelete="RESTRICT"))
    started_at: Mapped[datetime] = mapped_column(DateTime)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime)
    reason_code: Mapped[str] = mapped_column(String(64))


class Employee(Base):
    __tablename__ = "employees"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(150))
    external_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)
    first_name: Mapped[str | None] = mapped_column(String(74), nullable=True)
    last_name: Mapped[str | None] = mapped_column(String(74), nullable=True)
    revision: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))

    __table_args__ = (CheckConstraint("revision >= 0"),)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Employee id={self.id} name={self.name!r}>"


class EmployeeFace(Base):
    """Эмбеддинг лица сотрудника (ArcFace, 512-d float32 → BLOB).

    Один сотрудник может иметь несколько эмбеддингов (разные углы, очки,
    освещение). thumbnail — маленький JPEG 112x112 выровненного лица
    для управления в UI; исходные фотографии не хранятся.
    """
    __tablename__ = "employee_faces"

    id: Mapped[int] = mapped_column(primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="CASCADE"), index=True
    )
    embedding: Mapped[bytes] = mapped_column(LargeBinary)  # float32 × 512
    thumbnail: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class OperatorSchema(Base):
    __tablename__ = "operator_schema"
    __table_args__ = (CheckConstraint("id = 1"), CheckConstraint("version >= 0"))

    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Workplace(Base):
    __tablename__ = "workplaces"
    __table_args__ = (
        CheckConstraint("length(name) BETWEEN 1 AND 150 AND name = trim(name)"),
        CheckConstraint("active IN (0, 1)"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(150))
    name_key: Mapped[str] = mapped_column(String(450), unique=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=text("1"))


class EmployeeWorkplace(Base):
    __tablename__ = "employee_workplaces"

    employee_id: Mapped[int] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"), primary_key=True)
    workplace_id: Mapped[int] = mapped_column(ForeignKey("workplaces.id", ondelete="RESTRICT"), primary_key=True)


class OperatorRequest(Base):
    __tablename__ = "operator_requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    operation: Mapped[str] = mapped_column(String(100))
    payload_sha256: Mapped[str] = mapped_column(String(64))
    result: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)



class AttendanceRuntime(Base):
    __tablename__ = "attendance_runtime"
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_attendance_runtime_singleton"),
        CheckConstraint("schema_version = 4", name="ck_attendance_runtime_version"),
        CheckConstraint("gallery_revision >= 0", name="ck_attendance_runtime_gallery"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    schema_version: Mapped[int] = mapped_column(Integer, default=4, server_default=text("4"))
    gallery_revision: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))


class PresenceSegment(Base):
    """One employee seen on one camera: consecutive sightings no more than 60 s apart."""
    __tablename__ = "attendance_presence_segments"
    __table_args__ = (
        CheckConstraint("last_seen_at >= started_at", name="ck_presence_segment_order"),
        CheckConstraint("face_seen IN (0, 1)", name="ck_presence_segment_face"),
        Index("ix_presence_segments_employee_start", "employee_id", "started_at"),
        Index("ix_presence_segments_start", "started_at"),
        Index("ix_presence_segments_employee_last_seen", "employee_id", "last_seen_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    employee_id: Mapped[int] = mapped_column(ForeignKey("employees.id", ondelete="RESTRICT"))
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="RESTRICT"))
    started_at: Mapped[datetime] = mapped_column(DateTime)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime)
    face_seen: Mapped[bool] = mapped_column(Boolean)


class FaceModelMetadata(Base):
    __tablename__ = "face_model_metadata"
    face_id: Mapped[int] = mapped_column(ForeignKey("employee_faces.id", ondelete="CASCADE"), primary_key=True)
    model_id: Mapped[str] = mapped_column(String(64))
    alignment_id: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    __table_args__ = (CheckConstraint("length(model_id) = 64"),
                      CheckConstraint("length(alignment_id) BETWEEN 1 AND 40"))


class CameraGroup(Base):
    __tablename__ = "camera_groups"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80, collation="UNICODE_NOCASE"), unique=True)
    sort_order: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
    revision: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    __table_args__ = (
        CheckConstraint(operator_schema._GROUP_NAME_CHECK),
        CheckConstraint("typeof(sort_order) = 'integer'"),
        CheckConstraint("typeof(revision) = 'integer' AND revision >= 0"),
        CheckConstraint(operator_schema._GROUP_ID_CHECK),
        {"sqlite_autoincrement": True},
    )


class CameraProfile(Base):
    """Per-camera settings and source generation; production DDL is frozen in operator_schema."""
    __tablename__ = "camera_profiles"
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"), primary_key=True)
    workplace_id: Mapped[int | None] = mapped_column(ForeignKey("workplaces.id", ondelete="RESTRICT"), nullable=True)
    ai_enabled: Mapped[bool] = mapped_column(Boolean)
    ai_fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    time_tracking: Mapped[bool] = mapped_column(Boolean)
    revision: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
    source_revision: Mapped[int] = mapped_column(Integer, server_default=text("1"))
    group_id: Mapped[int | None] = mapped_column(ForeignKey("camera_groups.id", ondelete="SET NULL"))
    hidden: Mapped[bool] = mapped_column(Boolean, server_default=text("0"))
    continuous_recording: Mapped[bool] = mapped_column(Boolean, server_default=text("0"))
    __table_args__ = (
        CheckConstraint("ai_enabled IN (0,1)"),
        CheckConstraint("ai_fps IS NULL OR (ai_fps > 0 AND ai_fps <= 30)"),
        CheckConstraint("time_tracking IN (0,1) AND (time_tracking = 0 OR ai_enabled = 1)"),
        CheckConstraint("revision >= 0"),
        CheckConstraint("typeof(source_revision) = 'integer' AND source_revision >= 1"),
        CheckConstraint("hidden IN (0,1)"),
        CheckConstraint("continuous_recording IN (0,1)"),
        Index("ix_camera_profiles_workplace", "workplace_id"),
        Index("ix_camera_profiles_group", "group_id"),
    )


class CameraRecordingInterval(Base):
    """One half-open interval of local time; Monday=0, Sunday=6, midnight at end=1440."""
    __tablename__ = "camera_recording_intervals"
    camera_id: Mapped[int] = mapped_column(ForeignKey("camera_profiles.camera_id", ondelete="CASCADE"),
                                         primary_key=True)
    weekday: Mapped[int] = mapped_column(Integer, primary_key=True)
    start_minute: Mapped[int] = mapped_column(Integer, primary_key=True)
    end_minute: Mapped[int] = mapped_column(Integer)
    __table_args__ = (CheckConstraint(operator_schema._INTERVAL_DAY_CHECK),
                      CheckConstraint(operator_schema._INTERVAL_TIME_CHECK))


for _ddl in operator_schema.V9_TRIGGERS.values():
    event.listen(CameraRecordingInterval.__table__, "after_create", DDL(_ddl).execute_if(dialect="sqlite"))


class HumanVisit(Base):
    __tablename__ = "human_visits"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="RESTRICT"))
    tracking_generation: Mapped[str] = mapped_column(String(36))
    track_id: Mapped[int] = mapped_column(Integer)
    source_revision: Mapped[int] = mapped_column(Integer)
    stream_id: Mapped[str] = mapped_column(String(36))
    started_at: Mapped[datetime] = mapped_column(DateTime)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime)
    end_reason: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), default="PROVISIONAL")
    employee_id: Mapped[int | None] = mapped_column(ForeignKey("employees.id", ondelete="RESTRICT"))
    identity_state: Mapped[str] = mapped_column(String(20), default="UNKNOWN")
    last_bbox: Mapped[list] = mapped_column(JSON)
    max_person_score: Mapped[float] = mapped_column(Float)
    snapshot: Mapped[bytes | None] = mapped_column(LargeBinary)
    face_thumbnail: Mapped[bytes | None] = mapped_column(LargeBinary)
    face_quality: Mapped[dict | None] = mapped_column(JSON)
    image_expires_at: Mapped[datetime] = mapped_column(DateTime)
    images_purged_at: Mapped[datetime | None] = mapped_column(DateTime)
    __table_args__ = (
        UniqueConstraint("camera_id", "tracking_generation", "track_id"),
        CheckConstraint("source_revision >= 1"),
        CheckConstraint("last_seen_at >= started_at"),
        CheckConstraint("ended_at IS NULL OR ended_at >= last_seen_at"),
        CheckConstraint("status IN ('PROVISIONAL','ACTIVE','CLOSED')"),
        CheckConstraint("status != 'CLOSED' OR ended_at IS NOT NULL"),
        CheckConstraint("identity_state IN ('UNKNOWN','FACE_CONFIRMED','CONFLICT')"),
        CheckConstraint("json_valid(last_bbox) AND json_type(last_bbox) = 'array' AND json_array_length(last_bbox) = 4"),
        CheckConstraint("max_person_score BETWEEN 0 AND 1"),
        CheckConstraint("snapshot IS NULL OR length(snapshot) <= 262144"),
        CheckConstraint("face_thumbnail IS NULL OR length(face_thumbnail) <= 262144"),
        Index("ix_human_visits_last_seen_id", "last_seen_at", "id"),
        Index("ix_human_visits_camera_last_seen", "camera_id", "last_seen_at"),
        Index("ix_human_visits_employee_last_seen", "employee_id", "last_seen_at"),
    )


class HumanVisitEvent(Base):
    __tablename__ = "human_visit_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    visit_id: Mapped[str] = mapped_column(ForeignKey("human_visits.id", ondelete="CASCADE"))
    dedupe_key: Mapped[str] = mapped_column(String(200), unique=True)
    type: Mapped[str] = mapped_column(String(24))
    occurred_at: Mapped[datetime] = mapped_column(DateTime)
    payload: Mapped[dict] = mapped_column(JSON)
    __table_args__ = (
        CheckConstraint("length(dedupe_key) BETWEEN 1 AND 200"),
        CheckConstraint("type IN ('FIRST_SEEN','IDENTIFIED','IDENTITY_CONFLICT','LOST','RECOVERED','CLOSED','LINKED')"),
        CheckConstraint("json_valid(payload) AND json_type(payload) = 'object' AND length(CAST(payload AS BLOB)) <= 16384"),
        Index("ix_human_visit_events_visit_occurred", "visit_id", "occurred_at", "id"),
    )


class HumanJournalGap(Base):
    __tablename__ = "human_journal_gaps"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="RESTRICT"))
    tracking_generation: Mapped[str] = mapped_column(String(36))
    started_at: Mapped[datetime] = mapped_column(DateTime)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime)
    reason: Mapped[str] = mapped_column(String(64))
    __table_args__ = (
        CheckConstraint("ended_at IS NULL OR ended_at >= started_at"),
        Index("ix_human_journal_gaps_camera_started", "camera_id", "started_at"),
    )


