"""Explicit collection windows and a single, bounded writer for private face material."""
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import logging
from math import ceil
from threading import Condition, Lock, RLock, Thread
from time import monotonic
from uuid import uuid4

from sqlalchemy import column, delete, func, select, table, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.database import immediate_session, read_snapshot
from app.database.face_collection_schema import ROOT_BINDING_ID, ROOT_BOUND_ID
from app.database.models import (
    AttendanceRuntime, Camera, CameraProfile, Employee, FaceCollectionGroup, FaceCollectionPilot,
    FaceCollectionReferenceCrop, FaceCollectionReport, FaceCollectionReportInput, FaceCollectionRequest,
    FaceCollectionSample, FaceCollectionSession, FaceCollectionSessionCamera, FaceCollectionTrack,
)
from app.services import face_baseline
from app.services.face_material import FaceMaterialStore, InvalidMaterial, MaterialFull, MaterialUnavailable
from app.time_utils import utcnow

logger = logging.getLogger(__name__)
_QUEUE_ITEMS = 64
_QUEUE_BYTES = 8 * 1024**2
_MAINTENANCE_SECONDS = 5
_LOSS_SESSIONS = 256
_CLEANUP_BATCH = 128
_START_OPERATION = "START_SESSION"
_BIND_OPERATION = "MATERIAL_ROOT_BINDING"
_LINEAGE_OPERATION = "TRACK_LINEAGE_INCOMPLETE"
_IN_CHUNK = 400

_identity = table("operator_camera_incarnations", column("camera_id"), column("incarnation"))
_catalog = (select(Camera.id, Camera.name, Camera.enabled, CameraProfile.ai_enabled,
                   CameraProfile.source_revision, _identity.c.incarnation)
            .join(CameraProfile, CameraProfile.camera_id == Camera.id)
            .join(_identity, _identity.c.camera_id == Camera.id))


class FaceCollectionError(Exception):
    """Safe operator-facing error; never contains material or its filesystem path."""

    def __init__(self, code: str, message: str, status_code: int):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class CaptureToken:
    """An in-process lease. Callers must not substitute it when a window or source changes."""

    session_id: str
    pilot_id: str
    camera_id: int
    incarnation: str
    source_revision: int
    start_utc: datetime
    end_utc: datetime
    model_id: str
    alignment_id: str
    gallery_revision: int
    inference_policy: tuple[int, float, float, int, float, float, float]


@dataclass(frozen=True, slots=True)
class CaptureSample:
    """Trusted inference result; only the aligned JPEG and unit float32 little-endian vector."""

    captured_at: datetime
    camera_name: str
    stream_id: str
    tracking_generation: str
    track_id: int
    seq: int
    native_width: int
    native_height: int
    sharpness: float
    det_score: float
    selection_reason: str
    model_id: str
    alignment_id: str
    gallery_revision: int
    jpeg: bytes = field(repr=False)
    vector: bytes = field(repr=False)
    best_candidate_id: int | None = None
    best_score: float | None = None
    second_candidate_id: int | None = None
    second_score: float | None = None
    margin: float | None = None


@dataclass(frozen=True, slots=True)
class _Queued:
    token: CaptureToken
    sample: CaptureSample
    size: int
    capture_guard: Callable[[], AbstractContextManager[bool]] | None


class _Discard(Exception):
    """A rejected capture; raising also rolls back any uncommitted metadata."""


def _iso(value: datetime | None) -> str | None:
    return value.replace(tzinfo=timezone.utc).isoformat() if value is not None else None


def _lineage_id(track_id: str) -> str:
    """Internal, non-UUID receipt key; it names no image, vector, hash, camera or person."""
    return "tl:" + track_id.replace("-", "")


def _rank(sample: CaptureSample | FaceCollectionSample) -> tuple[int, float, float, int]:
    return min(sample.native_width, sample.native_height), sample.sharpness, sample.det_score, -sample.seq


def _source_reason(camera, selected) -> str | None:
    if camera is None or (camera.incarnation, camera.source_revision) != (
        selected.incarnation, selected.source_revision,
    ):
        return "SOURCE_CHANGED"
    if not camera.enabled:
        return "CAMERA_DISABLED"
    if not camera.ai_enabled:
        return "CAMERA_AI_DISABLED"
    return None


class FaceCollection:
    def __init__(self, engine: Engine, config: Settings, *, clock: Callable[[], datetime] = utcnow,
                 is_connected: Callable[[int, int], bool] | None = None):
        self.engine = engine
        self.config = config
        self.clock = clock
        self.material = FaceMaterialStore(config.face_collection_root, max_bytes=config.face_collection_max_bytes,
                                          min_free_bytes=config.face_collection_min_free_bytes)
        self._is_connected = is_connected
        self._lifecycle = Lock()
        self._capture_commit = Lock()
        self._storage = RLock()
        self._condition = Condition()
        self._thread: Thread | None = None
        self._running = False
        self._tokens: dict[int, CaptureToken] = {}
        self._queue: deque[_Queued] = deque()
        self._pending_bytes = 0  # Includes the in-flight item until its material leaves memory.
        self._inflight = False
        self._losses: OrderedDict[str, tuple[Counter[str], str]] = OrderedDict()
        self._pending_stops: OrderedDict[str, datetime] = OrderedDict()
        self._pressure: tuple[str, int] | None = None

    @contextmanager
    def storage_guard(self):
        """Acquire before label/read transactions that inspect or depend on material.

        Do not acquire this guard from inside a DB or inference-publication transaction.
        The queue mutex never protects DB writes or filesystem work.
        """
        with self._storage:
            yield

    @contextmanager
    def capture_policy_guard(self):
        """Fence in-memory settings publication against the durable capture commit."""
        with self._capture_commit:
            yield

    def sample_expiry(self, captured_at: datetime, decision: str) -> datetime:
        """Set expires_at on capture and atomically with every future label change."""
        days = (self.config.face_collection_labeled_days if decision in ("EMPLOYEE", "NON_EMPLOYEE")
                else self.config.face_collection_unlabeled_days)
        return captured_at + timedelta(days=days)

    def startup(self) -> None:
        with self._lifecycle, self.storage_guard():
            if self._thread is not None:
                return
            self._bind_material_root()
            self._reconcile()
            self._maintain(interrupt="RESTART")
            worker = Thread(target=self._run, name="face-collection-writer", daemon=True)
            with self._condition:
                self._pressure = None
                self._losses.clear()
                worker.start()
                self._running = True
                self._thread = worker

    def close(self) -> None:
        with self._lifecycle:
            if self._thread is None:
                return
            with self._capture_commit, self._condition:
                self._running = False
                self._tokens.clear()
                self._drop_pending_locked(None, "SHUTDOWN")
                self._condition.notify_all()
            self._thread.join()
            with self.storage_guard():
                with self._condition:
                    pending = sorted(self._pending_stops.items(), key=lambda item: item[1])
                with immediate_session(self.engine) as db:
                    for session_id, cutoff in pending:
                        row = db.get(FaceCollectionSession, session_id)
                        if row is not None:
                            self._apply_stop(row, cutoff)
                    db.flush()
                    now = self.clock()
                    self._expire(db, now)
                    self._interrupt(db, now, "SHUTDOWN")
            with self._condition:
                self._pending_stops.clear()
            self._thread = None

    def start_session(self, payload: dict, model_id: str | None, *,
                      gallery_revision: int | None = None) -> dict:
        fingerprint = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                        ensure_ascii=False).encode()).hexdigest()
        with self.storage_guard():
            with immediate_session(self.engine) as db:
                receipt = db.get(FaceCollectionRequest, payload["request_id"])
                if receipt is not None:
                    if receipt.operation != _START_OPERATION or receipt.payload_sha256 != fingerprint:
                        raise FaceCollectionError("REQUEST_CONFLICT", "Этот запрос уже использован с другими данными.", 409)
                    return receipt.result
                if not self._running or not self.config.face_collection_enabled:
                    raise FaceCollectionError("COLLECTION_UNAVAILABLE", "Сбор лиц недоступен.", 503)
                if not self.config.ai_enabled:
                    raise FaceCollectionError("AI_DISABLED", "AI-обработка выключена.", 409)
                if model_id is None:
                    raise FaceCollectionError("MODEL_UNAVAILABLE", "Модель распознавания недоступна.", 503)

                cameras = self._start_cameras(db, payload["cameras"], self.clock())
                baseline = face_baseline.snapshot(db, model_id, self.config)
                policy = baseline["capture_policy"]
                inference_policy = (policy["min_face_size"], policy["live_threshold"], baseline["min_margin"],
                                    policy["min_confirmations"], policy["retry_interval"], policy["face_window"],
                                    policy["recheck_interval"])
                if gallery_revision is not None and gallery_revision != baseline["g0_revision"]:
                    raise FaceCollectionError("GALLERY_UNAVAILABLE", "Галерея распознавания ещё не готова.", 503)
                now = self.clock()
                end = now + timedelta(minutes=payload["duration_minutes"])
                role = payload["role"]
                pilot_id = payload.get("pilot_id")
                if pilot_id is not None:
                    pilot = db.get(FaceCollectionPilot, pilot_id)
                    if pilot is None:
                        raise FaceCollectionError("PILOT_NOT_FOUND", "Пилот не найден.", 404)
                    if any(getattr(pilot, key) != value for key, value in baseline.items()):
                        raise FaceCollectionError("BASELINE_CHANGED", "Галерея, модель или правила сбора изменились.", 409)
                    self._require_separate_roles(db, pilot_id, role, now, end)
                else:
                    pilot_id = str(uuid4())
                    db.add(FaceCollectionPilot(id=pilot_id, created_at=now, **baseline))
                    db.flush()

                session_id = str(uuid4())
                db.add(FaceCollectionSession(id=session_id, pilot_id=pilot_id, role=role,
                                             start_utc=now, end_utc=end))
                db.flush()
                for camera in cameras:
                    db.add(FaceCollectionSessionCamera(session_id=session_id, camera_id=camera.id,
                                                       incarnation=camera.incarnation, source_revision=camera.source_revision,
                                                       camera_name=camera.name))
                result = {"session_id": session_id, "pilot_id": pilot_id}
                db.add(FaceCollectionRequest(id=payload["request_id"], operation=_START_OPERATION,
                                             payload_sha256=fingerprint, result=result, created_at=now))
            with self._condition:
                if self._running:
                    self._record_losses_locked(session_id, "COMPLETE")
                    for camera in cameras:
                        self._tokens[camera.id] = CaptureToken(
                            session_id, pilot_id, camera.id, camera.incarnation, camera.source_revision, now, end,
                            baseline["model_id"], baseline["alignment_id"], baseline["g0_revision"],
                            inference_policy,
                        )
            return result

    def _start_cameras(self, db: Session, selected: list[dict], now: datetime):
        ids = {item["camera_id"] for item in selected}
        if not ids or len(ids) != len(selected):
            raise FaceCollectionError("INVALID_CAMERAS", "Выберите неповторяющиеся камеры.", 422)
        catalog = {row.id: row for row in db.execute(_catalog.where(Camera.id.in_(ids)))}
        self._expire(db, now)
        conflicts = db.scalar(select(FaceCollectionSessionCamera.camera_id).where(
            FaceCollectionSessionCamera.released_at.is_(None), FaceCollectionSessionCamera.camera_id.in_(ids),
        ).limit(1))
        for item in selected:
            row = catalog.get(item["camera_id"])
            if row is None or (row.incarnation, row.source_revision) != (item["incarnation"], item["source_revision"]):
                raise FaceCollectionError("SOURCE_CHANGED", "Состав камер изменился. Выберите камеры заново.", 409)
            if not row.enabled:
                raise FaceCollectionError("CAMERA_DISABLED", "Одна из выбранных камер выключена.", 409)
            if not row.ai_enabled:
                raise FaceCollectionError("CAMERA_AI_DISABLED", "Для одной из выбранных камер выключена AI-обработка.", 409)
        if conflicts is not None:
            raise FaceCollectionError("CAMERA_BUSY", "Одна из выбранных камер уже участвует в сборе.", 409)
        return catalog.values()

    @staticmethod
    def _require_separate_roles(db: Session, pilot_id: str, role: str, start: datetime, end: datetime) -> None:
        other = FaceCollectionSession
        overlap = db.scalar(select(other.id).where(other.pilot_id == pilot_id, other.role != role,
                            other.start_utc < end, other.end_utc > start,
                            (other.state == "ACTIVE") | (other.stopped_at > start)).limit(1))
        if overlap is not None:
            raise FaceCollectionError("PILOT_WINDOW_CONFLICT",
                                      "Окна сбора эталонов и проверки не должны пересекаться.", 409)

    def list_sessions(self) -> list[dict]:
        return read_snapshot(self.engine, self._views)

    def stop_session(self, session_id: str) -> dict:
        # Revoke capture immediately, even if a writer is inside material.put().
        with self._capture_commit, self._condition:
            cutoff = self.clock()
            if any(token.session_id == session_id for token in self._tokens.values()):
                self._pending_stops.setdefault(session_id, cutoff)
                self._withdraw_locked(session_id, "STOPPED")
        with self.storage_guard():  # Barrier includes cleanup of any already published object.
            with self._condition:
                known = session_id in self._pending_stops
            if not known:
                # A camera may have been released; do not queue unrecognized API UUIDs.
                row = read_snapshot(self.engine, lambda db: self._get_session(db, session_id))
                if row.state != "ACTIVE":
                    return read_snapshot(self.engine, lambda db: self._views(db, session_id)[0])
                with self._condition:
                    self._pending_stops.setdefault(session_id, cutoff)
            try:
                self._persist_stop(session_id)
            except SQLAlchemyError:
                raise FaceCollectionError("STOP_PENDING", "Приём остановлен. Запись остановки будет повторена.", 503) from None
            return read_snapshot(self.engine, lambda db: self._views(db, session_id)[0])

    def _persist_stop(self, session_id: str, *, required: bool = True) -> None:
        with self._condition:
            cutoff = self._pending_stops.get(session_id)
        with immediate_session(self.engine) as db:
            row = db.get(FaceCollectionSession, session_id)
            if cutoff is not None and row is not None:
                self._apply_stop(row, cutoff)
        with self._condition:
            self._pending_stops.pop(session_id, None)
        if required and row is None:
            raise FaceCollectionError("SESSION_NOT_FOUND", "Сеанс не найден.", 404)

    @staticmethod
    def _apply_stop(row: FaceCollectionSession, cutoff: datetime) -> None:
        if row.state != "ACTIVE":
            return
        if cutoff >= row.end_utc:
            row.state, row.stop_reason, row.stopped_at = "EXPIRED", "DEADLINE", row.end_utc
        else:
            row.state, row.stop_reason = "STOPPED", "OPERATOR_STOP"
            row.stopped_at = max(cutoff, row.start_utc)

    def _retry_stop(self) -> None:
        with self._condition:
            session_id = next(iter(self._pending_stops), None)
        if session_id is not None:
            try:
                self._persist_stop(session_id, required=False)
            except SQLAlchemyError:
                with self._condition:
                    self._pending_stops.move_to_end(session_id)
                logger.warning("Face collection stop is not yet durable")

    def delete_session(self, session_id: str, *, acknowledge_report_loss: bool = False) -> None:
        with self.storage_guard():
            with immediate_session(self.engine) as db:
                row = self._get_session(db, session_id)
                sample_ids = (select(FaceCollectionSample.id).join(FaceCollectionGroup)
                              .where(FaceCollectionGroup.session_id == session_id))
                reports = set(db.scalars(select(FaceCollectionReportInput.report_id).where(
                    FaceCollectionReportInput.sample_id.in_(sample_ids),
                )))
                # Even zero-sample windows are part of a report's frozen comparison.
                periods = db.execute(select(FaceCollectionReport.id,
                                            func.json_extract(FaceCollectionReport.input_manifest, "$.periods"))
                                     .where(FaceCollectionReport.pilot_id == row.pilot_id))
                reports.update(report_id for report_id, windows in periods if windows is not None
                               and any(window["session_id"] == session_id for window in json.loads(windows)))
                if reports:
                    if not acknowledge_report_loss:
                        raise FaceCollectionError("REPORT_DEPENDENCY", "Подтвердите удаление сеанса: сохранённые "
                                                  "итоги останутся, но связанные отчёты нельзя будет воспроизвести.", 409)
                    db.execute(update(FaceCollectionReport).where(FaceCollectionReport.id.in_(reports))
                               .values(is_current=False, reproducible=False))
                keys = db.scalars(select(FaceCollectionSample.material_key).where(
                    FaceCollectionSample.id.in_(sample_ids),
                )).all()
                # Same transaction as the cascade: a purged unreferenced track keeps no image data,
                # only a bit that it can no longer become reference evidence.
                self._record_incomplete_tracks(db, FaceCollectionGroup.session_id == session_id, self.clock())
                db.delete(row)  # Permanent origins and gallery faces do not cascade with a session.
            with self._condition:
                self._withdraw_locked(session_id, "DELETED")
                self._pending_stops.pop(session_id, None)
            if not self._delete_files(keys):
                raise FaceCollectionError("MATERIAL_DELETE_PENDING",
                                          "Сеанс удалён. Удаление локальных файлов будет повторено.", 503)

    @staticmethod
    def _get_session(db: Session, session_id: str) -> FaceCollectionSession:
        row = db.get(FaceCollectionSession, session_id)
        if row is None:
            raise FaceCollectionError("SESSION_NOT_FOUND", "Сеанс не найден.", 404)
        return row

    def _views(self, db: Session, session_id: str | None = None) -> list[dict]:
        now = self.clock()
        stmt = (select(FaceCollectionSession, FaceCollectionPilot.g0_revision,
                       FaceCollectionPilot.capture_policy, FaceCollectionPilot.min_margin)
                .join(FaceCollectionPilot).order_by(FaceCollectionSession.start_utc.desc(), FaceCollectionSession.id))
        camera_stmt = select(FaceCollectionSessionCamera).order_by(FaceCollectionSessionCamera.camera_id)
        if session_id is not None:
            stmt = stmt.where(FaceCollectionSession.id == session_id)
            camera_stmt = camera_stmt.where(FaceCollectionSessionCamera.session_id == session_id)
        sessions = db.execute(stmt).all()
        if not sessions:
            return []
        sources = defaultdict(list)
        ids = set()
        for source in db.scalars(camera_stmt):
            sources[source.session_id].append(source)
            if source.released_at is None:
                ids.add(source.camera_id)
        catalog = {row.id: row for row in db.execute(_catalog.where(Camera.id.in_(ids)))} if ids else {}
        revision = self._gallery_revision(db) if ids else None
        policy = face_baseline.capture_policy(self.config) if ids else None
        with self._condition:
            pressure = self._pressure
            pending = set(self._pending_stops)
            losses = {session: (dict(counts), status) for session, (counts, status) in self._losses.items()}
        result = []
        for row, g0, saved_policy, margin in sessions:
            state, reason, stopped = row.state, row.stop_reason, row.stopped_at
            stop_pending = state == "ACTIVE" and row.id in pending
            if state == "ACTIVE" and not stop_pending and now >= row.end_utc:
                state, reason, stopped = "EXPIRED", "DEADLINE", row.end_utc
            selected = sources[row.id]
            pause = None
            if stop_pending:
                pause = "STOP_PENDING"
            elif state == "ACTIVE" and any(source.released_at is None for source in selected):
                if not self.config.ai_enabled:
                    pause = "AI_DISABLED"
                elif revision != g0:
                    pause = "GALLERY_CHANGED"
                elif policy != saved_policy or self.config.live_face_margin != margin:
                    pause = "POLICY_CHANGED"
                elif pressure is not None:
                    pause = pressure[0]
            cameras = [self._camera_view(source, catalog.get(source.camera_id), pause, reason, stopped)
                       for source in selected]
            if state == "ACTIVE" and not any(camera["state"] == "ACTIVE" for camera in cameras):
                state, reason = "PAUSED", (pause or cameras[0]["reason"])
            counts, loss_status = losses.get(row.id, (None, "UNKNOWN"))
            result.append({"session_id": row.id, "pilot_id": row.pilot_id, "role": row.role,
                           "start_utc": _iso(row.start_utc), "end_utc": _iso(row.end_utc), "state": state,
                           "reason": reason, "stopped_at": _iso(stopped), "cameras": cameras,
                           "remaining_seconds": max(0, ceil((row.end_utc - now).total_seconds()))
                           if state in ("ACTIVE", "PAUSED") else 0,
                           "losses": counts, "losses_status": loss_status})
        return result

    def _camera_view(self, source, catalog, pause, terminal_reason, stopped) -> dict:
        released = source.released_at or stopped
        if released is not None:
            state, reason = "RELEASED", source.release_reason or terminal_reason
        else:
            reason = _source_reason(catalog, source) or pause
            if reason is None and not self._connected(source.camera_id, source.source_revision):
                reason = "CAMERA_OFFLINE"
            state = "ACTIVE" if reason is None else "PAUSED"
        return {"camera_id": source.camera_id, "incarnation": source.incarnation,
                "source_revision": source.source_revision, "camera_name": source.camera_name,
                "released_at": _iso(released), "state": state, "reason": reason}

    def _connected(self, camera_id: int, revision: int) -> bool:
        return self._is_connected is None or self._is_connected(camera_id, revision)

    def capture_token(self, camera_id: int, source_revision: int) -> CaptureToken | None:
        """Cheap, in-memory admission probe before allocating capture material in inference."""
        with self._condition:
            token = self._tokens.get(camera_id)
            if (token is not None and token.source_revision == source_revision and self._pressure is None
                    and self.config.face_collection_enabled and self.config.ai_enabled
                    and token.start_utc <= self.clock() < token.end_utc):
                return token
        return None

    def submit(self, token: CaptureToken, sample: CaptureSample, *,
               capture_guard: Callable[[], AbstractContextManager[bool]] | None = None) -> bool:
        """Enqueue without waiting for space or I/O; only the writer rechecks the live source."""
        size = len(sample.jpeg) + len(sample.vector)
        with self._condition:
            reason = self._admission_reason_locked(token, sample)
            if reason is None and (len(self._queue) + self._inflight >= _QUEUE_ITEMS
                                   or self._pending_bytes + size > _QUEUE_BYTES):
                reason = "QUEUE_FULL"
            if reason is not None:
                self._lose_locked(token.session_id, reason)
                return False
            self._pending_bytes += size
            self._queue.append(_Queued(token, sample, size, capture_guard))
            self._condition.notify()
            return True

    def _admission_reason_locked(self, token: CaptureToken, sample: CaptureSample) -> str | None:
        if not self._running or self._tokens.get(token.camera_id) is not token:
            return "SESSION_INACTIVE"
        if not self.config.face_collection_enabled or not self.config.ai_enabled:
            return "AI_DISABLED"
        if not token.start_utc <= sample.captured_at <= self.clock() < token.end_utc:
            return "EXPIRED"
        if (sample.model_id, sample.alignment_id, sample.gallery_revision) != (
            token.model_id, token.alignment_id, token.gallery_revision,
        ):
            return "BASELINE_CHANGED"
        return self._pressure[0] if self._pressure is not None else None

    def _ensure_token(self, item: _Queued) -> None:
        with self._condition:
            reason = self._admission_reason_locked(item.token, item.sample)
        if reason is not None:
            raise _Discard(reason)

    def _ensure_source(self, item: _Queued, commit: ExitStack) -> None:
        # Do not run runtime source checks under the inference queue mutex.
        if item.capture_guard is not None:
            if not commit.enter_context(item.capture_guard()):
                raise _Discard("CAPTURE_STALE")
        elif not self._connected(item.token.camera_id, item.token.source_revision):
            raise _Discard("CAMERA_OFFLINE")

    def _record_losses_locked(self, session_id: str, status: str) -> Counter[str]:
        if len(self._losses) >= _LOSS_SESSIONS:
            self._losses.popitem(last=False)
        counts = Counter()
        self._losses[session_id] = (counts, status)
        return counts

    def _lose_locked(self, session_id: str, reason: str) -> None:
        entry = self._losses.get(session_id)
        counts = entry[0] if entry is not None else self._record_losses_locked(session_id, "PARTIAL")
        counts[reason] += 1
        self._losses.move_to_end(session_id)

    def _drop_pending_locked(self, session_id: str | None, reason: str) -> None:
        retained = deque()
        while self._queue:
            item = self._queue.popleft()
            if session_id is None or item.token.session_id == session_id:
                self._pending_bytes -= item.size
                self._lose_locked(item.token.session_id, reason)
            else:
                retained.append(item)
        self._queue = retained

    def _withdraw_locked(self, session_id: str, reason: str) -> None:
        for camera_id, token in tuple(self._tokens.items()):
            if token.session_id == session_id:
                del self._tokens[camera_id]
        self._drop_pending_locked(session_id, reason)

    def _run(self) -> None:
        maintain_at = monotonic() + _MAINTENANCE_SECONDS
        while True:
            with self._condition:
                while self._running and not self._queue and monotonic() < maintain_at:
                    self._condition.wait(timeout=max(0, maintain_at - monotonic()))
                if not self._running:
                    return
                item = None
                if monotonic() < maintain_at and self._queue:
                    item = self._queue.popleft()
                    self._inflight = True
            if item is None:
                try:
                    with self.storage_guard():
                        self._maintain()
                except (SQLAlchemyError, MaterialUnavailable):
                    logger.warning("Face collection maintenance failed")
                maintain_at = monotonic() + _MAINTENANCE_SECONDS
            else:
                try:
                    self._consume(item)
                finally:
                    with self._condition:
                        self._pending_bytes -= item.size
                        self._inflight = False
                    del item

    def _consume(self, item: _Queued) -> None:
        token, sample = item.token, item.sample
        with self.storage_guard():
            try:
                self._write_sample(item)
            except _Discard as exc:
                reason = str(exc)
            except InvalidMaterial:
                reason = "INVALID_MATERIAL"
            except (MaterialFull, MaterialUnavailable) as exc:
                reason = "MATERIAL_FULL" if isinstance(exc, MaterialFull) else "MATERIAL_UNAVAILABLE"
                size = exc.size_bytes if isinstance(exc, MaterialFull) else self.material.estimate_bytes(len(sample.jpeg))
                with self._condition:
                    self._pressure = (reason, size)
                    self._drop_pending_locked(None, reason)
            except SQLAlchemyError:
                reason = "WRITE_FAILED"
                logger.warning("Face collection capture transaction failed")
            else:
                return
            with self._condition:
                self._lose_locked(token.session_id, reason)

    def _write_sample(self, item: _Queued) -> None:
        self._ensure_token(item)
        with ExitStack() as check:
            self._ensure_source(item, check)
        token, sample = item.token, item.sample
        track_key = dict(
            pilot_id=token.pilot_id, camera_incarnation=token.incarnation, source_revision=token.source_revision,
            stream_id=sample.stream_id, tracking_generation=sample.tracking_generation, track_id=sample.track_id,
        )
        # Skip obviously ineligible work before touching disk. Do not retain a
        # SQLite transaction (including the read snapshot) across file I/O.
        def screen(db: Session) -> None:
            self._sample_slot(db, token, sample, track_key)

        read_snapshot(self.engine, screen)
        self._ensure_token(item)
        with ExitStack() as check:
            self._ensure_source(item, check)
        published = self.material.put(sample.jpeg, sample.vector)
        replaced_key = None
        try:
            # Acquire the commit fences only after SQLite has acquired its write
            # lock and flushed the rows. ExitStack keeps them through COMMIT.
            with ExitStack() as commit, immediate_session(self.engine) as db:
                self._ensure_token(item)
                role, policy, margin, track, group, existing, worst = self._sample_slot(db, token, sample, track_key)
                if any(old.crop_sha256 == published.crop_sha256 for old in existing):
                    raise _Discard("DUPLICATE")
                if role == "EVALUATION" and db.get(
                    FaceCollectionReferenceCrop, (token.pilot_id, published.crop_sha256),
                ) is not None:
                    raise _Discard("REFERENCE_CROP")
                if role == "REFERENCE" and track is not None and not track.reference_seen:
                    self._retain_track_crops(db, token.pilot_id, track.id)
                candidates = self._candidates(db, token.pilot_id, sample)
                if track is None:
                    track = FaceCollectionTrack(id=str(uuid4()), **track_key)
                    db.add(track)
                    db.flush()
                if group is None:
                    group = FaceCollectionGroup(id=str(uuid4()), session_id=token.session_id, camera_id=token.camera_id,
                                                track_key_id=track.id, created_at=sample.captured_at)
                    db.add(group)
                    db.flush()
                if worst is not None:
                    replaced_key = worst.material_key
                    if not track.reference_seen:
                        self._mark_incomplete(db, (track.id,), self.clock())
                    db.delete(worst)
                db.add(FaceCollectionSample(id=str(uuid4()), group_id=group.id, seq=sample.seq,
                    captured_at=sample.captured_at, camera_name=sample.camera_name, native_width=sample.native_width,
                    native_height=sample.native_height, sharpness=sample.sharpness, det_score=sample.det_score,
                    selection_reason=sample.selection_reason, model_id=sample.model_id, alignment_id=sample.alignment_id,
                    gallery_revision=sample.gallery_revision, best_score=sample.best_score,
                    second_score=sample.second_score, margin=sample.margin, crop_sha256=published.crop_sha256,
                    material_key=published.key, material_bytes=published.size_bytes,
                    expires_at=self.sample_expiry(sample.captured_at, "UNLABELED"),
                    **candidates))
                db.flush()
                commit.enter_context(self.capture_policy_guard())
                self._ensure_source(item, commit)
                self._check_policy(policy, margin)
                self._ensure_token(item)
        except BaseException:
            self.material.delete(published.key)
            raise
        if replaced_key is not None and not self.material.delete(replaced_key):
            with self._condition:
                self._lose_locked(token.session_id, "MATERIAL_DELETE_PENDING")

    def _sample_slot(self, db: Session, token: CaptureToken, sample: CaptureSample, track_key: dict):
        slot = db.get(FaceCollectionSessionCamera, (token.session_id, token.camera_id))
        row = db.get(FaceCollectionSession, token.session_id)
        if row is None or row.state != "ACTIVE" or slot is None:
            raise _Discard("SESSION_INACTIVE")
        if slot.released_at is not None:
            raise _Discard(slot.release_reason or "SOURCE_CHANGED")
        camera = db.execute(_catalog.where(Camera.id == token.camera_id)).one_or_none()
        reason = _source_reason(camera, slot)
        if reason is not None:
            raise _Discard(reason)
        if self._gallery_revision(db) != token.gallery_revision:
            raise _Discard("GALLERY_CHANGED")
        policy, margin = db.execute(select(FaceCollectionPilot.capture_policy, FaceCollectionPilot.min_margin)
                                    .where(FaceCollectionPilot.id == token.pilot_id)).one()
        self._check_policy(policy, margin)
        if (min(sample.native_width, sample.native_height) < policy["min_face_size"]
                or sample.det_score < policy["min_det_score"] or sample.sharpness < policy["min_blur"]):
            raise _Discard("QUALITY_REJECTED")

        track = db.scalar(select(FaceCollectionTrack).filter_by(**track_key))
        group, existing, worst = None, (), None
        if track is not None:
            if row.role == "EVALUATION" and track.reference_seen:
                raise _Discard("REFERENCE_TRACK")
            if (row.role == "REFERENCE" and not track.reference_seen
                    and db.get(FaceCollectionRequest, _lineage_id(track.id)) is not None):
                raise _Discard("REFERENCE_LINEAGE_INCOMPLETE")
            group = db.scalar(select(FaceCollectionGroup).where(FaceCollectionGroup.session_id == row.id,
                              FaceCollectionGroup.camera_id == slot.camera_id,
                              FaceCollectionGroup.track_key_id == track.id))
            if group is not None:
                if group.closed_at is not None:
                    raise _Discard("GROUP_CLOSED")
                existing = db.scalars(select(FaceCollectionSample).where(
                    FaceCollectionSample.group_id == group.id,
                )).all()
                if any(old.seq == sample.seq for old in existing):
                    raise _Discard("DUPLICATE")
                if len(existing) >= policy["top_n"]:
                    worst = min(existing, key=_rank)
                    if _rank(sample) <= _rank(worst):
                        raise _Discard("OUTSIDE_TOP_N")
        return row.role, policy, margin, track, group, existing, worst

    def _check_policy(self, policy: dict, margin: float) -> None:
        if policy != face_baseline.capture_policy(self.config) or margin != self.config.live_face_margin:
            raise _Discard("POLICY_CHANGED")

    @staticmethod
    def _retain_track_crops(db: Session, pilot_id: str, track_id: str) -> None:
        """On the first reference observation, keep the hashes already collected for this exact track."""
        digests = set(db.scalars(
            select(FaceCollectionSample.crop_sha256).select_from(FaceCollectionSample)
            .join(FaceCollectionGroup, FaceCollectionGroup.id == FaceCollectionSample.group_id)
            .where(FaceCollectionGroup.track_key_id == track_id)))
        digests.difference_update(db.scalars(select(FaceCollectionReferenceCrop.crop_sha256).where(
            FaceCollectionReferenceCrop.pilot_id == pilot_id,
            FaceCollectionReferenceCrop.crop_sha256.in_(sorted(digests)))))
        db.add_all(FaceCollectionReferenceCrop(pilot_id=pilot_id, crop_sha256=digest) for digest in sorted(digests))

    @staticmethod
    def _record_incomplete_tracks(db: Session, sample_filter, now: datetime) -> None:
        """Call before removing samples: only unreferenced tracks need a durable incomplete-history bit."""
        track_ids = db.scalars(
            select(FaceCollectionGroup.track_key_id).distinct().select_from(FaceCollectionSample)
            .join(FaceCollectionGroup, FaceCollectionGroup.id == FaceCollectionSample.group_id)
            .join(FaceCollectionTrack, FaceCollectionTrack.id == FaceCollectionGroup.track_key_id)
            .where(sample_filter, FaceCollectionTrack.reference_seen.is_(False))).all()
        FaceCollection._mark_incomplete(db, track_ids, now)

    @staticmethod
    def _mark_incomplete(db: Session, track_ids, now: datetime) -> None:
        keys = sorted({_lineage_id(track_id) for track_id in track_ids})
        for offset in range(0, len(keys), _IN_CHUNK):
            chunk = keys[offset:offset + _IN_CHUNK]
            known = set(db.scalars(select(FaceCollectionRequest.id).where(FaceCollectionRequest.id.in_(chunk))))
            db.add_all(FaceCollectionRequest(
                id=key, operation=_LINEAGE_OPERATION, payload_sha256=sha256(key.encode()).hexdigest(),
                result={"incomplete": True}, created_at=now) for key in chunk if key not in known)

    @staticmethod
    def _candidates(db: Session, pilot_id: str, sample: CaptureSample) -> dict:
        if sample.best_candidate_id is None:
            return {}
        ids = [sample.best_candidate_id]
        if sample.second_candidate_id is not None:
            ids.append(sample.second_candidate_id)
        frozen = db.scalar(select(FaceCollectionPilot.active_owners).where(FaceCollectionPilot.id == pilot_id))
        owners = {owner["employee_id"]: owner["created_at"] for owner in frozen if owner["employee_id"] in ids}
        employees = {row.id: row for row in db.execute(select(Employee.id, Employee.name, Employee.created_at)
                                                       .where(Employee.id.in_(ids), Employee.active.is_(True)))}
        result = {}
        for position, employee_id in zip(("best", "second"), ids):
            employee = employees.get(employee_id)
            if employee is None or _iso(employee.created_at) != owners.get(employee_id):
                raise _Discard("GALLERY_CHANGED")
            result[f"{position}_candidate_id"] = employee_id
            result[f"{position}_candidate_name"] = employee.name
            result[f"{position}_employee_id"] = employee_id
        return result

    @staticmethod
    def _gallery_revision(db: Session) -> int:
        return db.scalar(select(AttendanceRuntime.gallery_revision).where(AttendanceRuntime.id == 1))

    def _expire(self, db: Session, now: datetime) -> None:
        with self._condition:
            pending = tuple(self._pending_stops)
        stmt = update(FaceCollectionSession).where(FaceCollectionSession.state == "ACTIVE",
                                                   FaceCollectionSession.end_utc <= now)
        if pending:
            stmt = stmt.where(FaceCollectionSession.id.not_in(pending))
        db.execute(stmt.values(state="EXPIRED", stop_reason="DEADLINE", stopped_at=FaceCollectionSession.end_utc))

    @staticmethod
    def _interrupt(db: Session, now: datetime, reason: str) -> None:
        for row in db.scalars(select(FaceCollectionSession).where(FaceCollectionSession.state == "ACTIVE")):
            row.state, row.stop_reason, row.stopped_at = "INTERRUPTED", reason, max(now, row.start_utc)

    def _bind_material_root(self) -> None:
        # Two immutable receipts make a crash between the DB reservation and
        # marker creation recoverable without letting an initialized DB
        # silently adopt a different empty folder.
        with immediate_session(self.engine) as db:
            binding = db.get(FaceCollectionRequest, ROOT_BINDING_ID)
            bound = db.get(FaceCollectionRequest, ROOT_BOUND_ID)
            if bound is None and db.scalar(select(FaceCollectionSample.id).limit(1)) is not None:
                raise MaterialUnavailable("Face material database binding is missing")
            if binding is None:
                if bound is not None:
                    raise MaterialUnavailable("Invalid face material database binding")
                owner = uuid4().hex
                db.add(self._binding_receipt(ROOT_BINDING_ID, owner))
            else:
                owner = self._binding_owner(binding)
                if bound is not None and self._binding_owner(bound) != owner:
                    raise MaterialUnavailable("Invalid face material database binding")
        self.material.bind(owner, allow_create=bound is None)
        if bound is None:
            with immediate_session(self.engine) as db:
                bound = db.get(FaceCollectionRequest, ROOT_BOUND_ID)
                if bound is None:
                    db.add(self._binding_receipt(ROOT_BOUND_ID, owner))
                elif self._binding_owner(bound) != owner:
                    raise MaterialUnavailable("Invalid face material database binding")

    def _binding_receipt(self, identifier: str, owner: str) -> FaceCollectionRequest:
        return FaceCollectionRequest(id=identifier, operation=_BIND_OPERATION,
                                     payload_sha256=sha256(owner.encode()).hexdigest(),
                                     result={"owner_id": owner}, created_at=self.clock())

    @staticmethod
    def _binding_owner(row: FaceCollectionRequest) -> str:
        owner = row.result.get("owner_id") if isinstance(row.result, dict) else None
        if (row.operation != _BIND_OPERATION or not isinstance(owner, str)
                or row.payload_sha256 != sha256(owner.encode()).hexdigest()):
            raise MaterialUnavailable("Invalid face material database binding")
        return owner

    def _reconcile(self) -> None:
        references = read_snapshot(self.engine, lambda db: {
            key: (size, digest) for key, size, digest in db.execute(select(
                FaceCollectionSample.material_key, FaceCollectionSample.material_bytes, FaceCollectionSample.crop_sha256,
            ))
        })
        missing = sorted(self.material.reconcile(references).missing_keys)
        for offset in range(0, len(missing), _CLEANUP_BATCH):
            batch = missing[offset:offset + _CLEANUP_BATCH]
            with immediate_session(self.engine) as db:
                self._record_incomplete_tracks(db, FaceCollectionSample.material_key.in_(batch), self.clock())
                db.execute(delete(FaceCollectionSample).where(FaceCollectionSample.material_key.in_(batch)))
            self._delete_files(batch)

    def _maintain(self, *, interrupt: str | None = None) -> None:
        self._retry_stop()
        now = self.clock()
        with immediate_session(self.engine) as db:
            self._expire(db, now)
            if interrupt is not None:
                self._interrupt(db, now, interrupt)
            live = {(session_id, camera_id) for session_id, camera_id in db.execute(
                select(FaceCollectionSessionCamera.session_id, FaceCollectionSessionCamera.camera_id)
                .where(FaceCollectionSessionCamera.released_at.is_(None))
            )}
            expired = db.execute(select(FaceCollectionSample.id, FaceCollectionSample.material_key)
                                 .where(FaceCollectionSample.expires_at <= now)
                                 .order_by(FaceCollectionSample.expires_at, FaceCollectionSample.id)
                                 .limit(_CLEANUP_BATCH)).all()
            if expired:
                expired_ids = [row.id for row in expired]
                self._record_incomplete_tracks(db, FaceCollectionSample.id.in_(expired_ids), now)
                db.execute(delete(FaceCollectionSample).where(FaceCollectionSample.id.in_(expired_ids)))
        with self._condition:
            for camera_id, token in tuple(self._tokens.items()):
                if (token.session_id, camera_id) not in live:
                    del self._tokens[camera_id]
            pressure = self._pressure
        self.material.retry_deletes(limit=_CLEANUP_BATCH)
        self._delete_files(row.material_key for row in expired)
        if pressure is not None:
            reason, size = pressure
            try:
                if reason == "MATERIAL_UNAVAILABLE":
                    self.material.probe_write(size)
                else:
                    self.material.check_capacity(size)
            except (MaterialFull, MaterialUnavailable):
                return
            with self._condition:
                self._pressure = None

    def _delete_files(self, keys) -> bool:
        complete = True
        for key in keys:
            try:
                if not self.material.delete(key):
                    complete = False
            except InvalidMaterial:
                # A corrupt reference is already gone. Never interpret its key as a path.
                continue
        return complete
