"""Manual and scheduled local recording, independent of live readers and attendance."""
import hashlib
import json
import logging
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, PrivateAttr
from sqlalchemy import case, func
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.database.database import immediate_session
from app.database.models import (CameraProfile, OperatorRequest, RecordingConnection, RecordingGap,
                                 RecordingSegment, RecordingSession)
from app.media.process_guard import MediaProcessGuard
from app.media.recorder import SegmentRecorder
from app.media.storage import ACTIVE, RecordingStorage
from app.rtsp.reader import Backoff
from app.services import camera_service
from app.time_utils import utcnow

logger = logging.getLogger("app.recordings")


def aware(value):
    return value.replace(tzinfo=timezone.utc) if value is not None and value.tzinfo is None else value

AUTOMATIC_SLICE_SECONDS = 86400  # Bound each connection's FFmpeg CSV/index, not the recording policy.


class SessionView(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    camera_id: int
    camera_name: str
    source_revision: int
    requested_at: datetime
    started_at: datetime | None
    deadline_at: datetime
    ended_at: datetime | None
    status: str
    reason_code: str | None
    automatic: bool
    bytes_recorded: int
    available_from: datetime | None
    available_to: datetime | None
    _replayed: bool = PrivateAttr(default=False)


@dataclass(slots=True)
class _SourcePublication:
    deleted_at: int = 0
    sequence: int = 0
    revision: int | None = None
    activated: bool = False


@dataclass
class _Job:
    session_id: str
    source: object = field(repr=False)
    admission: int
    requested_at: datetime
    deadline: datetime
    started_mono: float
    duration: int
    automatic: bool = False
    backoff: Backoff = field(default_factory=lambda: Backoff(settings.rtsp_reconnect_max_delay))
    retry_at: float | None = None
    recorder: SegmentRecorder | None = None
    thread: threading.Thread | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    final_status: str = "STOPPED"
    reason: str | None = None
    stop_requested_at: datetime | None = None
    ended_at: datetime | None = None
    gap_id: str | None = None


class RecordingManager:
    def __init__(self, engine, root, ffmpeg_path, ffprobe_path, *, now=utcnow, monotonic=time.monotonic):
        self.engine, self.ffmpeg, self.ffprobe = engine, ffmpeg_path, ffprobe_path
        self.now, self.monotonic = now, monotonic
        self.lock = threading.RLock()
        self.jobs = {}
        self.closing = False
        self.storage_error = None
        self.automatic_error = None
        self._automatic_retry = {}  # camera -> (source revision, monotonic retry time, backoff)
        self.storage = RecordingStorage(engine, root, now=now, monotonic=monotonic)
        self._maintenance_stop = threading.Event()
        # Boot is the only bulk activation. Importing a setup commits profiles,
        # not permission to connect; new incarnations require a CRUD publication.
        try:
            with Session(engine) as db:
                self._published = {key: _SourcePublication(revision=rev, activated=True) for key, rev in
                                   db.query(CameraProfile.camera_id, CameraProfile.source_revision)}
            self._recover()
            self._maintenance = threading.Thread(target=self._maintain, daemon=True, name="recording-storage")
            self._maintenance.start()
        except BaseException:
            self.storage.close()
            raise

    @staticmethod
    def _session_view(row, automatic, total, first, last):
        return SessionView(id=row.id, camera_id=row.camera_id, camera_name=row.camera_name,
            source_revision=row.source_revision, requested_at=aware(row.requested_at), started_at=aware(row.started_at),
            deadline_at=aware(row.deadline_at), ended_at=aware(row.ended_at), status=row.status,
            reason_code=row.reason_code, automatic=automatic,
            bytes_recorded=total, available_from=aware(first), available_to=aware(last))

    def _views(self, db, rows):
        if not rows:
            return []
        ids = [row.id for row in rows]
        ready = RecordingSegment.state == "READY"
        stats = {session_id: (total, first, last) for session_id, total, first, last in db.query(
            RecordingSegment.session_id, func.sum(RecordingSegment.bytes),
            func.min(case((ready, RecordingSegment.started_at))), func.max(case((ready, RecordingSegment.ended_at))),
        ).filter(RecordingSegment.session_id.in_(ids)).group_by(RecordingSegment.session_id)}
        # Manual sessions always commit their idempotency receipt in the same transaction.
        manual = {key for key, in db.query(OperatorRequest.id).filter(
            OperatorRequest.id.in_(ids), OperatorRequest.operation == "recording.start")}
        return [self._session_view(row, row.id not in manual, *stats.get(row.id, (0, None, None))) for row in rows]

    def _view(self, db, row):
        if row is None:
            raise HTTPException(404, "RECORDING_NOT_FOUND")
        return self._views(db, [row])[0]

    @staticmethod
    def _session_order():
        # A new session after a clock correction can predate finished history.
        return (RecordingSession.status.in_(ACTIVE).desc(), RecordingSession.requested_at.desc(), RecordingSession.id)

    def latest_sessions(self, camera_ids):
        with Session(self.engine) as db:
            rank = db.query(RecordingSession.id, func.row_number().over(
                partition_by=RecordingSession.camera_id, order_by=self._session_order()).label("n"),
            ).filter(RecordingSession.camera_id.in_(camera_ids)).subquery()
            rows = db.query(RecordingSession).join(rank, RecordingSession.id == rank.c.id).filter(rank.c.n == 1).all()
            return {item.camera_id: item for item in self._views(db, rows)}

    def get(self, session_id):
        with Session(self.engine) as db:
            return self._view(db, db.get(RecordingSession, str(session_id)))

    def list_sessions(self, *, camera_ids=None, scope=None, period=None, limit=50, offset=0):
        with Session(self.engine) as db:
            query = db.query(RecordingSession)
            if camera_ids:
                query = query.filter(RecordingSession.camera_id.in_(camera_ids))
            if scope is not None:
                query = query.filter(RecordingSession.camera_id.in_(scope))
            if period is not None:
                # Admission, not first frame, starts the interval; connection gaps belong to it.
                start, end = period
                ended = func.max(func.coalesce(RecordingSession.ended_at, self.now()), RecordingSession.requested_at)
                query = query.filter(RecordingSession.requested_at < end, ended > start)
            return self._views(db, query.order_by(*self._session_order()).offset(offset).limit(limit).all())

    def start(self, camera_id, request_id, duration_seconds=86400) -> SessionView:
        if type(duration_seconds) is not int or not 60 <= duration_seconds <= 86400:
            raise HTTPException(422, "RECORDING_DURATION_INVALID")
        if type(camera_id) is not int or camera_id <= 0:
            raise HTTPException(422, "CAMERA_ID_INVALID")
        try:
            request_id = str(UUID(str(request_id)))
        except (TypeError, ValueError, AttributeError):
            raise HTTPException(422, "REQUEST_ID_INVALID") from None
        payload = {"camera_id": camera_id, "duration_seconds": duration_seconds}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with self.lock:
            if self.closing:
                raise HTTPException(503, "MEDIA_SHUTTING_DOWN")
            # Replay precedes infrastructure checks: lost-response retries never relaunch.
            with Session(self.engine) as db:
                prior = db.get(OperatorRequest, request_id)
                if prior:
                    if prior.operation != "recording.start" or prior.payload_sha256 != digest:
                        raise HTTPException(409, "REQUEST_ID_CONFLICT")
                    result = self._view(db, db.get(RecordingSession, request_id))
                    result._replayed = True
                    return result
            MediaProcessGuard.require()
            if not self.ffmpeg or not self.ffprobe:
                raise HTTPException(503, "FFMPEG_UNAVAILABLE")
            try:
                if not self.storage.enforce():
                    raise HTTPException(503, "STORAGE_FULL")
                with immediate_session(self.engine) as db:
                    prior = db.get(OperatorRequest, request_id)
                    if prior:
                        if prior.operation != "recording.start" or prior.payload_sha256 != digest:
                            raise HTTPException(409, "REQUEST_ID_CONFLICT")
                        result = self._view(db, db.get(RecordingSession, request_id))
                        result._replayed = True
                        return result
                    source = camera_service.camera_snapshot(db, camera_id)
                    if source is None:
                        raise HTTPException(404, "CAMERA_NOT_FOUND")
                    if not source.enabled:
                        raise HTTPException(409, "CAMERA_DISABLED")
                    if not self._published_source(camera_id, source.source_revision):
                        raise HTTPException(409, "CAMERA_RESTART_REQUIRED")
                    if db.query(RecordingSession.id).filter(RecordingSession.camera_id == camera_id,
                                                           RecordingSession.status.in_(ACTIVE)).first():
                        raise HTTPException(409, "RECORDING_ALREADY_ACTIVE")
                    job = self._admit(db, source, request_id, duration_seconds, digest=digest)
                self.jobs[request_id] = job
                try:
                    job.recorder = self._launch(job)
                except Exception as exc:
                    reason = (exc.detail if isinstance(exc, HTTPException) and isinstance(exc.detail, str)
                              else "MEDIA_LAUNCH_FAILED")
                    self._request_stop(job, "FAILED", reason)
                    if not self._finalize(job):
                        reason = "MEDIA_STOP_PENDING"
                    status = 409 if reason in ("SOURCE_CHANGED", "CAMERA_DISABLED") else 503
                    raise HTTPException(status, reason) from None
                job.thread = threading.Thread(target=self._run, args=(job,), daemon=True,
                                               name=f"recording-{camera_id}")
                try:
                    job.thread.start()
                except RuntimeError:
                    job.thread = None
                    self._request_stop(job, "FAILED", "MEDIA_LAUNCH_FAILED")
                    self._finalize(job)
                    raise HTTPException(503, "MEDIA_LAUNCH_FAILED") from None
            except IntegrityError:
                raise HTTPException(409, "RECORDING_ALREADY_ACTIVE") from None
            except SQLAlchemyError:
                raise HTTPException(503, "MEDIA_DATABASE_UNAVAILABLE") from None
            except OSError:
                raise HTTPException(503, "MEDIA_STORAGE_UNAVAILABLE") from None
        return self.get(request_id)

    def _admit(self, db, source, session_id, duration, *, digest=None):
        requested = self.now()
        deadline = requested + timedelta(seconds=duration)
        # Sequence and source are captured under the same write lock as camera edits.
        admission = next(camera_service._publication_sequences)
        db.add(RecordingSession(id=session_id, camera_id=source.id, camera_name=source.name,
            source_revision=source.source_revision, requested_at=requested, deadline_at=deadline, status="STARTING"))
        if digest is not None:
            db.add(OperatorRequest(id=session_id, operation="recording.start", payload_sha256=digest,
                                   result={"id": session_id}))
        db.flush()
        gap_id = str(uuid4())
        db.add(RecordingGap(id=gap_id, session_id=session_id, started_at=requested, reason_code="CONNECTING"))
        return _Job(session_id, source, admission, requested, deadline, self.monotonic(), duration,
                    automatic=digest is None, gap_id=gap_id)


    def _launch(self, job):
        connection_id = str(uuid4())
        directory = f"{job.session_id}/{connection_id}"
        with self.storage.lock:
            self.storage.path(job.session_id, exists=False, directory=True).mkdir(exist_ok=True)
            self.storage.path(directory, exists=False, directory=True).mkdir()
        with immediate_session(self.engine) as db:
            db.add(RecordingConnection(id=connection_id, session_id=job.session_id, directory=directory,
                                      source_revision=job.source.source_revision, created_at=self.now()))
        recorder = SegmentRecorder(self.engine, self.storage, connection_id, self.ffmpeg, self.ffprobe,
                                   now=self.now, monotonic=self.monotonic)
        job.recorder = recorder
        try:
            # Connection row is already durable. Hold SQLite's writer lock through
            # launch admission so a camera edit cannot slip between check and spawn.
            with immediate_session(self.engine) as db:
                current = camera_service.camera_snapshot(db, job.source.id)
                if current is None or not current.enabled:
                    raise HTTPException(409, "CAMERA_DISABLED")
                if current.source_revision != job.source.source_revision:
                    raise HTTPException(409, "SOURCE_CHANGED")
                if not self._published_source(current.id, current.source_revision):
                    raise HTTPException(409, "SOURCE_CHANGED")
                if job.stop_event.is_set():
                    raise HTTPException(409, job.reason or "RECORDING_STOPPED")
                if job.automatic and not camera_service.scheduled_recording_sources(
                    db, self.now(), camera_id=job.source.id,
                ).first():
                    raise HTTPException(409, "RECORDING_OUTSIDE_SCHEDULE")
                remaining = min(job.duration - (self.monotonic() - job.started_mono),
                                (job.deadline - self.now()).total_seconds())
                if remaining <= 0:
                    raise HTTPException(409, "RECORDING_DEADLINE")
                recorder.start(job.source, remaining)
            return recorder
        except BaseException:
            recorder.finish()
            raise

    def _request_stop(self, job, status, reason):
        with self.lock:
            if not job.stop_event.is_set():
                job.final_status, job.reason = status, reason
                job.stop_requested_at = self.now()
                job.stop_event.set()

    def _clock_stop(self, job):
        mono_elapsed = self.monotonic() - job.started_mono
        utc_elapsed = (self.now() - job.requested_at).total_seconds()
        if abs(utc_elapsed - mono_elapsed) > 2:
            self._request_stop(job, "INTERRUPTED", "CLOCK_DISCONTINUITY")
        elif mono_elapsed >= job.duration or self.now() >= job.deadline:
            self._request_stop(job, "COMPLETED", None)

    def _run(self, job):
        backoff = job.backoff
        retry_at = job.started_mono if job.automatic else None
        gap_id = job.gap_id
        try:
            while not job.stop_event.is_set():
                self._clock_stop(job)
                if job.stop_event.is_set():
                    break
                recorder = job.recorder
                if recorder is None:
                    if self.monotonic() < retry_at:
                        job.stop_event.wait(.25)
                        continue
                    try:
                        with self.lock:
                            if job.stop_event.is_set():
                                break
                            if job.automatic and self.storage_error:
                                self._request_stop(job, "INTERRUPTED", self.storage_error)
                                break
                            job.recorder = self._launch(job)
                        retry_at = None
                    except HTTPException as exc:
                        if exc.detail in ("SOURCE_CHANGED", "CAMERA_DISABLED"):
                            self._request_stop(job, "INTERRUPTED", exc.detail)
                        elif exc.detail == "RECORDING_OUTSIDE_SCHEDULE":
                            self._request_stop(job, "STOPPED", exc.detail)
                        else:
                            retry_at = self.monotonic() + backoff.next()
                    except (OSError, SQLAlchemyError):
                        retry_at = self.monotonic() + backoff.next()
                    if job.recorder is not None and job.recorder.closed:
                        job.recorder = None
                    if retry_at is not None and self._alive(job):
                        self._request_stop(job, "INTERRUPTED", "MEDIA_STOP_PENDING")
                    elif retry_at is not None and not job.stop_event.is_set():
                        with immediate_session(self.engine) as db:
                            row = db.get(RecordingSession, job.session_id)
                            row.status = "RECONNECTING"
                            if job.automatic:
                                row.reason_code = "MEDIA_LAUNCH_FAILED"
                else:
                    recorder.scan()
                    if recorder.first_output_mono is not None and gap_id:
                        with immediate_session(self.engine) as db:
                            gap = db.get(RecordingGap, gap_id)
                            connection = db.get(RecordingConnection, recorder.connection_id)
                            gap.ended_at = connection.anchor_utc
                            db.get(RecordingSession, job.session_id).reason_code = None
                        gap_id = None
                        backoff.reset()
                    stall = (settings.frame_stall_timeout if recorder.first_output_mono is not None
                             else max(30, settings.rtsp_connect_timeout * 3))
                    if (recorder.process.poll() is not None
                            or self.monotonic() - recorder.last_progress >= stall):
                        gap_start = recorder.last_progress_utc
                        recorder.finish()
                        if self._alive(job):
                            self._request_stop(job, "INTERRUPTED", "MEDIA_STOP_PENDING")
                            break
                        with Session(self.engine) as db:
                            last_end = db.query(func.max(RecordingSegment.ended_at)).filter_by(
                                connection_id=recorder.connection_id, state="READY").scalar()
                        if last_end is not None:
                            gap_start = min(last_end, self.now())
                        job.recorder = None
                        retry_at = self.monotonic() + backoff.next()
                        with immediate_session(self.engine) as db:
                            db.get(RecordingSession, job.session_id).status = "RECONNECTING"
                            if gap_id is None:
                                gap_id = str(uuid4())
                                db.add(RecordingGap(id=gap_id, session_id=job.session_id,
                                                    started_at=gap_start, reason_code="CONNECTION_LOST"))
                            else:
                                db.get(RecordingGap, gap_id).reason_code = "CONNECTION_LOST"
                job.stop_event.wait(.25)
        except Exception:
            self._request_stop(job, "FAILED", "MEDIA_PROCESS_FAILED")
            logger.warning("Recording worker failed: MEDIA_PROCESS_FAILED")
        finally:
            if job.automatic and job.final_status == "COMPLETED":
                job.retry_at = retry_at
                if retry_at is None and job.recorder and job.recorder.first_output_mono is None:
                    job.retry_at = self.monotonic() + backoff.next()
            self._finalize(job)

    def _finalize(self, job):
        """Keep ownership and the original stop intent until death AND a durable terminal commit.

        Called by the worker, or (only after the worker exits) under the manager lock.
        """
        try:
            if self._alive(job):
                try:
                    self._terminal(job, "STOPPING", None)
                except SQLAlchemyError:
                    # An unavailable DB must never prevent stopping an owned child.
                    logger.warning("Recording stopping: MEDIA_DATABASE_UNAVAILABLE")
            if job.recorder:
                try:
                    job.recorder.finish(recovering=job.reason == "CLOCK_DISCONTINUITY")
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, HTTPException):
                    if not self._alive(job):
                        job.final_status, job.reason = "FAILED", "MEDIA_FINALIZATION_FAILED"
                    logger.warning("Recording finalization failed: MEDIA_FINALIZATION_FAILED")
            if self._alive(job):
                self._terminal(job, "STOPPING", "MEDIA_STOP_PENDING")
                return False
            if job.ended_at is None:
                job.ended_at = (job.recorder.stopped_at if job.recorder else None) or self.now()
            self._terminal(job, job.final_status, job.reason)
        except SQLAlchemyError:
            logger.warning("Recording finalization pending: MEDIA_DATABASE_UNAVAILABLE")
            return False
        with self.lock:
            if job.automatic:
                retry_at = job.retry_at
                if job.final_status == "FAILED":
                    retry_at = self.monotonic() + job.backoff.next()
                if retry_at is not None:
                    self._automatic_retry[job.source.id] = (job.source.source_revision, retry_at, job.backoff)
            self.jobs.pop(job.session_id, None)
        return True

    @staticmethod
    def _alive(job):
        return job.recorder is not None and job.recorder.process is not None and job.recorder.process.poll() is None

    def _terminal(self, job, status, reason):
        ended = job.ended_at or self.now()
        with immediate_session(self.engine) as db:
            row = db.get(RecordingSession, job.session_id)
            row.status, row.reason_code, row.ended_at = status, reason, ended
            if status == "STOPPING":
                row.ended_at = None
                return
            # A dead child whose directory cannot be indexed still has a
            # terminal, failed connection. Never run this on a pending index commit.
            db.query(RecordingConnection).filter_by(session_id=job.session_id, closed_at=None).update(
                {RecordingConnection.closed_at: ended}, synchronize_session=False)
            for gap in db.query(RecordingGap).filter_by(session_id=job.session_id, ended_at=None).all():
                gap.ended_at = ended
            if reason in ("STORAGE_FULL", "MEDIA_PROCESS_FAILED", "MEDIA_LAUNCH_FAILED"):
                db.add(RecordingGap(id=str(uuid4()), session_id=job.session_id,
                                    started_at=job.stop_requested_at or ended, ended_at=ended, reason_code=reason))

    def stop(self, session_id) -> SessionView:
        return self._stop(session_id)

    def _stop(self, session_id, *, shutdown=False):
        session_id = str(session_id)
        with self.lock:
            job = self.jobs.get(session_id)
            if job:
                if job.automatic and not shutdown:
                    raise HTTPException(409, "AUTOMATIC_RECORDING_CONTROLLED_BY_PROFILE")
                self._request_stop(job, "STOPPED", None)
        if job and job.thread and job.thread is not threading.current_thread():
            job.thread.join(timeout=35)  # Never join while holding the lock its finally needs.
            if job.thread.is_alive():
                raise HTTPException(503, "MEDIA_STOP_PENDING")
        with self.lock:
            if job and session_id in self.jobs and not self._finalize(job):
                raise HTTPException(503, "MEDIA_STOP_PENDING")
        return self.get(session_id)

    def _published_source(self, camera_id, revision):
        current = self._published.get(camera_id)
        return current is not None and current.activated and current.revision == revision

    def source_deleted(self, deletion):
        with self.lock:
            self._published[deletion.id] = _SourcePublication(deleted_at=deletion.publication_sequence)

    def source_changed(self, snapshot) -> None:
        with self.lock:
            publication = self._published.get(snapshot.id)
            if publication is None:
                publication = self._published[snapshot.id] = _SourcePublication()
            if snapshot.publication_sequence > publication.deleted_at:
                # CREATE can arrive after its first UPDATE. Keep the latest
                # revision, but only an actual CREATE can activate an unknown ID.
                if snapshot.is_creation:
                    publication.activated = True
                if snapshot.publication_sequence > publication.sequence:
                    publication.sequence, publication.revision = snapshot.publication_sequence, snapshot.source_revision
            for job in self.jobs.values():
                if snapshot.id != job.source.id or snapshot.publication_sequence <= job.admission:
                    continue
                if not snapshot.enabled:
                    self._request_stop(job, "INTERRUPTED", "CAMERA_DISABLED")
                elif snapshot.source_revision > job.source.source_revision:
                    self._request_stop(job, "INTERRUPTED", "SOURCE_CHANGED")
                # A newer enable does not erase a pending older disable after admission.

    def _reconcile_automatic(self):
        with self.lock:
            if self.closing:
                return
            with Session(self.engine) as db:
                desired = dict(camera_service.scheduled_recording_sources(db, self.now()).all())
            for camera_id in self._automatic_retry.keys() - desired.keys():
                del self._automatic_retry[camera_id]
            occupied = set()
            for job in tuple(self.jobs.values()):
                if ((job.thread is None or not job.thread.is_alive()) and not self._alive(job)
                        and self._finalize(job)):
                    continue
                camera_id = job.source.id
                occupied.add(camera_id)
                if not job.automatic:
                    continue
                revision = desired.get(camera_id)
                if revision is None:
                    self._request_stop(job, "STOPPED", "RECORDING_OUTSIDE_SCHEDULE")
                elif revision != job.source.source_revision:
                    self._request_stop(job, "INTERRUPTED", "SOURCE_CHANGED")
            pending = [key for key, revision in desired.items()
                       if key not in occupied and self._published_source(key, revision)]
            if self.storage_error or not pending:
                return
            if not self.ffmpeg or not self.ffprobe:
                self.automatic_error = "FFMPEG_UNAVAILABLE"
                return
            try:
                MediaProcessGuard.require()
            except HTTPException as exc:
                self.automatic_error = exc.detail
                return
            self.automatic_error = None
            for camera_id in pending:
                previous = self._automatic_retry.get(camera_id)
                if previous and previous[0] == desired[camera_id]:
                    if self.monotonic() < previous[1]:
                        continue
                else:
                    previous = None
                try:
                    with immediate_session(self.engine) as db:
                        scheduled = camera_service.scheduled_recording_sources(db, self.now(), camera_id=camera_id).first()
                        if scheduled is None or not self._published_source(camera_id, scheduled.source_revision):
                            continue
                        if db.query(RecordingSession.id).filter(
                            RecordingSession.camera_id == camera_id, RecordingSession.status.in_(ACTIVE),
                        ).first():
                            continue
                        source = camera_service.camera_snapshot(db, camera_id)
                        job = self._admit(db, source, str(uuid4()), AUTOMATIC_SLICE_SECONDS)
                    if previous:
                        job.backoff = previous[2]
                    self._automatic_retry.pop(camera_id, None)
                    job.thread = threading.Thread(target=self._run, args=(job,), daemon=True,
                                                  name=f"recording-{camera_id}")
                    self.jobs[job.session_id] = job
                    try:
                        job.thread.start()
                    except RuntimeError:
                        job.thread = None
                        self._request_stop(job, "FAILED", "MEDIA_LAUNCH_FAILED")
                        self._finalize(job)
                except SQLAlchemyError:
                    logger.warning("Automatic recording admission failed: MEDIA_DATABASE_UNAVAILABLE")

    def _maintain(self):
        while not self._maintenance_stop.is_set():
            try:
                self.storage_error = None if self.storage.enforce() else "STORAGE_FULL"
            except Exception:
                self.storage_error = "MEDIA_STORAGE_UNAVAILABLE"
            if self.storage_error:
                with self.lock:
                    for job in self.jobs.values():
                        self._request_stop(job, "INTERRUPTED", self.storage_error)
            try:
                self._reconcile_automatic()
            except SQLAlchemyError:
                logger.warning("Automatic recording scheduling failed: MEDIA_DATABASE_UNAVAILABLE")
            self._maintenance_stop.wait(1)

    def _recover(self):
        with immediate_session(self.engine) as db:
            for row in db.query(RecordingSession).filter(RecordingSession.status.in_(ACTIVE)).all():
                row.status, row.reason_code, row.ended_at = "INTERRUPTED", "APPLICATION_RESTART", self.now()
            for gap in db.query(RecordingGap).filter_by(ended_at=None).all():
                gap.ended_at = self.now()
        try:
            MediaProcessGuard.require()
        except HTTPException:
            return  # Nonmedia UI remains available; don't mislabel files corrupt without a probe.
        if not self.ffprobe:
            return
        with Session(self.engine) as db:
            connections = [(row.id, row.directory) for row in db.query(RecordingConnection).all()]
        for connection_id, directory in connections:
            try:
                self.storage.path(directory, directory=True)
                recorder = SegmentRecorder(self.engine, self.storage, connection_id, self.ffmpeg, self.ffprobe,
                                           now=self.now, monotonic=self.monotonic)
                recorder.finish(recovering=True)
            except (OSError, ValueError):
                with immediate_session(self.engine) as db:
                    db.query(RecordingSegment).filter(
                        RecordingSegment.connection_id == connection_id,
                        RecordingSegment.state.notin_(("EXPIRED", "DELETING")),
                    ).update({RecordingSegment.state: "MISSING"}, synchronize_session=False)
        self.storage.enforce()

    def snapshot(self) -> dict:
        policy = self.storage.snapshot()
        policy["oldest_available"] = aware(policy["oldest_available"])
        policy["reason_code"] = self.storage_error
        with Session(self.engine) as db:
            rows = db.query(RecordingSession).filter(RecordingSession.status.in_(ACTIVE)).all()
            sessions = [item.model_dump(mode="json") for item in self._views(db, rows)]
        return {"sessions": sessions, "storage": policy, "time_basis": "approximate_server_recording_time"}

    def shutdown(self) -> None:
        with self.lock:
            if self.closing:
                return
            self.closing = True
            jobs = list(self.jobs.values())
            for job in jobs:
                self._request_stop(job, "INTERRUPTED", "APPLICATION_SHUTDOWN")
        self._maintenance_stop.set()
        self._maintenance.join(timeout=35)
        for job in jobs:
            if job.thread:
                job.thread.join(timeout=35)
                if job.thread.is_alive():
                    raise RuntimeError("MEDIA_STOP_PENDING")
            if job.session_id in self.jobs:
                self._stop(job.session_id, shutdown=True)
        if self._maintenance.is_alive():
            raise RuntimeError("MEDIA_STOP_PENDING")
        self.storage.close()
