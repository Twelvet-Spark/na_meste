"""Scalar diagnostic projections and a pre-sanitized, bounded support ring.

Never buffer LogRecords, formatted arbitrary messages, exception objects or
tracebacks. Unknown messages become generic event codes before retention.
"""
import logging
import math
import re
import threading
from collections import deque
from datetime import datetime, timezone
from urllib.parse import unquote, urlsplit
from uuid import UUID

from app.ai.providers import PROVIDER_KEYS

SAFE_CODES = frozenset({
    "OPERATOR_SETTINGS_SAVED", "OPERATOR_EVENT", "RUNTIME_WARNING", "UNEXPECTED_ERROR",
    "DIAGNOSTICS_UNAVAILABLE", "STREAM_UNAVAILABLE", "FFMPEG_UNAVAILABLE", "LIBX264_UNAVAILABLE",
    "MEDIA_PROCESS_CONTAINMENT_UNAVAILABLE", "MEDIA_ROOT_UNAVAILABLE", "MEDIA_STORAGE_UNAVAILABLE",
    "MEDIA_DATABASE_UNAVAILABLE", "MEDIA_LAUNCH_FAILED", "MEDIA_PROCESS_FAILED", "MEDIA_STOP_PENDING",
    "MEDIA_SHUTTING_DOWN", "MEDIA_STORAGE_CLOSED", "STORAGE_FULL", "SOURCE_CHANGED", "CAMERA_DISABLED",
    "CAMERA_NOT_FOUND", "CAMERA_OFFLINE", "CAMERA_UNCONFIGURED", "AI_UNAVAILABLE", "AI_EXCLUDED",
    "FRAME_GAP", "PERFORMANCE_DEGRADED",
    "PERFORMANCE_WARMUP", "PERSISTENCE_ERROR", "APPLICATION_SHUTDOWN", "APPLICATION_RESTART",
    "PLAYBACK_UNAVAILABLE", "PLAYBACK_STORAGE_UNAVAILABLE", "PLAYBACK_BUSY", "PLAYBACK_CLOSED",
    "PLAYBACK_FAILED", "PLAYBACK_TIMEOUT", "PLAYBACK_PARTIAL", "PLAYBACK_EXPIRED", "PLAYBACK_CANCELLED",
    "NO_RECORDING_AT_TIME", "RECORDING_UNAVAILABLE", "RECORDING_STOPPED", "RECORDING_ALREADY_ACTIVE",
    "CONNECTING", "CONNECTION_LOST", "NO_PROGRESS", "ENCODER_FAILED", "PARTIAL_OUTPUT",
    "MODEL_MISSING", "MODEL_HASH_MISMATCH", "MODEL_CONTRACT_INVALID",
    "FACE_MODEL_UNAVAILABLE", "GALLERY_UNAVAILABLE", "GALLERY_CHANGED",
    "JOURNAL_DEGRADED", "CAPACITY_DEGRADED", "DECODE_SOFTWARE_FALLBACK",
    "JOURNAL_WRITE_FAILED", "JOURNAL_CAPACITY_EXCEEDED", "JOURNAL_GAP", "JOURNAL_UNFLUSHED",
    "DECODE_HARDWARE_INIT_FAILED",
    "ENROLLMENT_BUSY",
})
PROVIDERS = frozenset({"CPUExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider",
                      "DmlExecutionProvider", "OpenVINOExecutionProvider", "CoreMLExecutionProvider"})
CAMERA_STATES = frozenset({"ONLINE", "OFFLINE", "CONNECTING", "RECONNECTING", "ERROR"})
SESSION_STATES = frozenset({"STARTING", "RECORDING", "RECONNECTING", "STOPPING", "STOPPED",
                            "COMPLETED", "FAILED", "INTERRUPTED"})
PLAYBACK_STATES = frozenset({"PREPARING", "READY", "ENDED", "FAILED", "CANCELLED", "EXPIRED"})
MODEL_COMPONENTS = ("person", "face_detection", "face_recognition")
MODEL_STATUSES = frozenset({"READY", "MODEL_MISSING", "MODEL_HASH_MISMATCH", "MODEL_CONTRACT_INVALID"})
FACE_OUTCOMES = ("no_face", "face_rejected", "no_match_available", "below_threshold", "pending", "confirmed")
# Overlapping detail codes only; anything else is dropped, never echoed.
FACE_REASONS = frozenset({
    "NO_FACE", "FACE_TOO_SMALL", "BLURRY_FACE", "LOW_FACE_DETECTION", "BAD_ALIGNMENT", "AMBIGUOUS_FACE",
    "ASSOCIATION_UNCERTAIN", "BAD_EMBEDDING", "LOW_FACE_SCORE", "INSUFFICIENT_MARGIN", "WEAK_MATCH",
    "EMPTY_GALLERY", "GALLERY_CHANGED", "FACE_MODEL_MISMATCH", "FACE_MODEL_UNAVAILABLE", "GALLERY_UNAVAILABLE",
})
FACE_STATISTIC_COUNTERS = ("frames", "unavailable_frames", "deferred", "attempts")
MAX_FACE_WINDOW_SECONDS = 86400
_URL = re.compile(r"\b(?:rtsp|rtsps|https?)://[^\s<>\"']+", re.IGNORECASE)
_HEADERS = re.compile(r"\b(?:authorization|proxy-authorization|cookie|set-cookie)[\"']?\s*[:=][^\r\n]*", re.IGNORECASE)
_CREDENTIAL = re.compile(r"\b(?:token|password|passwd|secret|telegram_bot_token)[\"']?\s*[:=][^\r\n]*", re.IGNORECASE)
_BOT_TOKEN = re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{10,}\b")
_BEARER = re.compile(r"\bBearer\s+[^\s,\"']+", re.IGNORECASE)


def redact_text(value):
    """Server-log detail only; the support ring never retains this free text."""
    if not isinstance(value, str):
        return "UNEXPECTED_ERROR"
    value = _URL.sub("[URL REDACTED]", value)
    value = _HEADERS.sub("[HEADER REDACTED]", value)
    value = _CREDENTIAL.sub("[CREDENTIAL REDACTED]", value)
    value = _BEARER.sub("Bearer [REDACTED]", value)
    return _BOT_TOKEN.sub("[TOKEN REDACTED]", value)[:2000]


def safe_code(value, fallback="UNEXPECTED_ERROR"):
    return value if type(value) is str and value in SAFE_CODES else fallback


def number(value, *, integer=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return None
    if integer and type(value) is not int:
        return None
    return value


def timestamp(value):
    try:
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if not isinstance(value, datetime):
            return None
        return value.replace(tzinfo=value.tzinfo or timezone.utc).isoformat()
    except (ValueError, OverflowError):
        return None


def identifier(value):
    try:
        return str(UUID(value)) if type(value) is str else None
    except ValueError:
        return None


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def provider_summary(value):
    if type(value) is not dict:
        value = {}
    return {key: [item for item in value.get(key, ()) if type(item) is str and item in PROVIDERS]
            if isinstance(value.get(key, ()), (list, tuple)) else [] for key in PROVIDER_KEYS}



def model_identifier(value):
    return value if type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) else None


def face_statistics(raw, *, eligible, camera_id, incarnation, source_revision, worker_available=True):
    """Project one camera's attempt window.

    ``NO_AI``, ``NO_MEASUREMENT`` and a measured zero are different answers and
    never share a representation: only MEASURED carries attempt counts. A
    window of another camera instance or source generation is discarded rather
    than shown under the current camera. Counters are kept when every frame of
    the window was unavailable, so that case differs from an empty window.
    """
    def silent(state, cause):
        return {"state": state, "cause": cause, "window_start": None, "window_seconds": None,
                "frames": None, "unavailable_frames": None, "deferred": None, "attempts": None,
                "outcomes": None, "reasons": {}, "threshold": None}
    if not eligible:
        return silent("NO_AI", None)
    if not worker_available:
        return silent("NO_MEASUREMENT", "WORKER_UNAVAILABLE")
    if type(raw) is not dict:
        return silent("NO_MEASUREMENT", "NOT_REPORTED")
    if type(raw.get("camera_id")) is not int or raw["camera_id"] != camera_id:
        return silent("NO_MEASUREMENT", "INVALID_SNAPSHOT")
    if (type(incarnation) is not str or raw.get("camera_incarnation") != incarnation
            or type(source_revision) is not int or raw.get("source_revision") != source_revision):
        return silent("NO_MEASUREMENT", "SOURCE_CHANGED")
    counters = {key: number(raw.get(key), integer=True) for key in FACE_STATISTIC_COUNTERS}
    source_outcomes = raw.get("outcomes")
    outcomes = {key: number(source_outcomes.get(key), integer=True) if type(source_outcomes) is dict else None
                for key in FACE_OUTCOMES}
    start, seconds = timestamp(raw.get("window_start")), number(raw.get("window_seconds"))
    if (raw.get("state") not in ("MEASURED", "NO_MEASUREMENT") or start is None or seconds is None
            or seconds > MAX_FACE_WINDOW_SECONDS
            or any(value is None for value in (*counters.values(), *outcomes.values()))
            or sum(outcomes.values()) != counters["attempts"]
            or counters["unavailable_frames"] > counters["frames"]
            or (raw["state"] == "MEASURED") != (counters["frames"] > counters["unavailable_frames"])):
        return silent("NO_MEASUREMENT", "INVALID_SNAPSHOT")
    source_reasons = raw.get("reasons")
    reasons = {}
    if type(source_reasons) is dict:
        for key, value in source_reasons.items():
            value = number(value, integer=True)
            if type(key) is str and key in FACE_REASONS and value is not None:
                reasons[key] = value
    threshold = number(raw.get("threshold"))
    result = {"state": raw["state"], "cause": None, "window_start": start, "window_seconds": seconds,
              **counters, "outcomes": outcomes, "reasons": dict(sorted(reasons.items())),
              "threshold": threshold if threshold is not None and threshold <= 1 else None}
    if raw["state"] == "MEASURED":
        return result
    if counters["frames"]:
        return {**result, "attempts": None, "outcomes": None, "cause": "ALL_FRAMES_UNAVAILABLE"}
    return {**silent("NO_MEASUREMENT", "EMPTY_WINDOW"), "window_start": start, "window_seconds": seconds,
            "threshold": result["threshold"]}


# Keep logging's standard metadata, not arbitrary request/header/body extras.
# In particular, color_message and cached message are independent rendering paths.
_LOG_RECORD_FIELDS = frozenset({
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename", "module",
    "exc_info", "exc_text", "stack_info", "lineno", "funcName", "created", "msecs",
    "relativeCreated", "thread", "threadName", "processName", "process", "taskName",
})
_HTTP_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT"})
_HTTP_VERSIONS = frozenset({"1.0", "1.1", "2", "2.0", "3", "3.0"})


class SafeLogFilter(logging.Filter):
    """Sanitize before formatting while retaining Uvicorn's structured contract."""

    @staticmethod
    def _access_args(args):
        # AccessFormatter consumes these five values even when msg is already
        # formatted. Retain only validated/sanitized scalars, never the raw tuple.
        if not isinstance(args, tuple) or len(args) != 5:
            return ("-", "UNKNOWN", "[REQUEST REDACTED]", "?", 0)
        client, method, target, version, status = args
        client = client if type(client) is str and re.fullmatch(r"[0-9a-fA-F.:\[\]]{1,80}", client) else "-"
        method = method if type(method) is str and method in _HTTP_METHODS else "UNKNOWN"
        version = version if type(version) is str and version in _HTTP_VERSIONS else "?"
        status = status if type(status) is int and 100 <= status <= 599 else 0
        try:
            # Query/fragment data is never useful enough to retain in access logs.
            # Decode the path before redaction so encoded tokens cannot bypass it.
            path = redact_text(unquote(urlsplit(target).path)) if type(target) is str else "[REQUEST REDACTED]"
        except ValueError:
            path = "[REQUEST REDACTED]"
        return client, method, path, version, status

    def filter(self, record):
        args = record.args.values() if isinstance(record.args, dict) else (
            record.args if isinstance(record.args, tuple) else ())
        exceptional = bool(record.exc_info) or any(isinstance(value, BaseException) for value in args)
        if record.name == "uvicorn.access":
            record.args = self._access_args(()) if exceptional else self._access_args(record.args)
            record.msg = '%s - "%s %s HTTP/%s" %d'
        else:
            if exceptional:
                text = safe_code(record.msg, "UNEXPECTED_ERROR")
            else:
                try:
                    text = redact_text(record.getMessage())
                except Exception:
                    text = "UNEXPECTED_ERROR"
            record.msg, record.args = text, ()
        record.exc_info, record.exc_text, record.stack_info = None, None, None
        for key in tuple(record.__dict__):
            if key not in _LOG_RECORD_FIELDS:
                del record.__dict__[key]
        return True


class DiagnosticRing(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self._records = deque(maxlen=200)
        self._sequence = 0
        self._guard = threading.Lock()

    def emit(self, record):
        # No getMessage(): even __str__ on arbitrary args is outside this boundary.
        source = ("camera" if record.name.startswith("app.rtsp") else
                  "media" if record.name.startswith(("app.media", "app.recordings", "app.playback", "app.dahua"))
                  else "operator")
        fallback = "UNEXPECTED_ERROR" if record.levelno >= logging.ERROR else (
            "RUNTIME_WARNING" if record.levelno >= logging.WARNING else "OPERATOR_EVENT")
        code = safe_code(record.msg, fallback)
        self.add(source, code, camera_id=getattr(record, "camera_id", None),
                 level="ERROR" if record.levelno >= logging.ERROR else "WARNING" if record.levelno >= logging.WARNING else "INFO")

    def add(self, source, code, *, camera_id=None, level="INFO"):
        entry = {"at": now_iso(), "source": source if source in {"camera", "media", "operator"} else "operator",
                 "code": safe_code(code), "level": level if level in {"INFO", "WARNING", "ERROR"} else "INFO"}
        if type(camera_id) is int and camera_id > 0:
            entry["camera_id"] = camera_id
        with self._guard:
            self._sequence += 1
            entry["sequence"] = self._sequence
            self._records.append(entry)

    def events(self, *, after=0, limit=100):
        with self._guard:
            return {"events": [dict(item) for item in self._records if item["sequence"] > after][:min(100, max(0, limit))],
                    "latest_sequence": self._sequence,
                    "oldest_sequence": self._records[0]["sequence"] if self._records else None}

    def export(self):
        with self._guard:
            return {"events": [dict(item) for item in self._records],
                    "latest_sequence": self._sequence,
                    "oldest_sequence": self._records[0]["sequence"] if self._records else None}


class DiagnosticsService:
    _EMPTY_AI_LOAD = {
        "worker_available": None, "eligible_cameras": None, "target_fps": None, "measured_cameras": None,
        "processing_cameras": None, "processed_fps_10s": None, "pending_cameras": None, "oldest_pending_seconds": None,
        "face_inference_unavailable": None,
    }

    def __init__(self, state, engine, active):
        self.state, self.engine, self.active = state, engine, active
        self.ring = DiagnosticRing()

    @staticmethod
    def _isolated(fn, fallback):
        try:
            return fn()
        except Exception:
            return {**fallback, "error_code": "DIAGNOSTICS_UNAVAILABLE"}

    def _time_tracking(self):
        from sqlalchemy.orm import Session
        from app.database.models import Camera, CameraProfile
        with Session(self.engine) as db:
            rows = db.query(Camera.id, CameraProfile.time_tracking).outerjoin(
                CameraProfile, CameraProfile.camera_id == Camera.id).all()
        manager = getattr(self.state, "manager", None)
        tracked = [camera_id for camera_id, flag in rows if flag]
        online = sum(1 for camera_id in tracked
                     if manager is not None and manager.status(camera_id).get("status") == "ONLINE")
        store = getattr(self.state, "embedding_store", None)
        presence = getattr(self.state, "presence", None)
        raw = presence.snapshot() if presence is not None else {}
        error = raw.get("last_error")
        return {"cameras": len(rows), "time_tracking_cameras": len(tracked), "time_tracking_online": online,
                "face_available": store is not None,
                "recorder": {"open_segments": number(raw.get("open_segments"), integer=True),
                             "last_flush_at": timestamp(raw.get("last_flush_at")),
                             "last_error": safe_code(error) if error else None},
                "error_code": None}

    def _models(self):
        """Project startup state only: no paths, provenance URLs or biometrics."""
        bundle = getattr(self.state, "model_bundle", None)
        from sqlalchemy.orm import Session
        from app.database.models import AttendanceRuntime
        with Session(self.engine) as db:
            runtime = db.get(AttendanceRuntime, 1)
            revision = runtime.gallery_revision if runtime is not None else None
        store = getattr(self.state, "embedding_store", None)
        loaded_revision = getattr(store, "revision", None)
        statuses = getattr(bundle, "component_status", {}) if bundle is not None else {}
        statuses = statuses if type(statuses) is dict else {}
        components = {}
        for component in MODEL_COMPONENTS:
            status = statuses.get(component)
            components[component] = (status if type(status) is str and status in MODEL_STATUSES
                                     else "MODEL_MISSING" if bundle is None else "MODEL_CONTRACT_INVALID")
        raw_migration = getattr(self.state, "gallery_migration", None)
        migration = None
        if type(raw_migration) is dict:
            migration = {
                key: number(raw_migration.get(key), integer=True) for key in (
                    "stored_faces_count", "usable_faces_count", "faces_reencoded", "faces_need_reenrollment",
                )
            }
            remediation = raw_migration.get("employees_needing_photos")
            migration.update(
                face_model_id=model_identifier(raw_migration.get("face_model_id")),
                alignment_id=("arcface-5pt-112-v1"
                              if raw_migration.get("alignment_id") == "arcface-5pt-112-v1" else None),
                employees_needing_photos_count=len(remediation) if type(remediation) in (list, tuple) else None,
                error_code=(safe_code(raw_migration["error_code"], "GALLERY_UNAVAILABLE")
                            if raw_migration.get("error_code") else None),
            )
        return {
            "bundle_id": model_identifier(getattr(bundle, "bundle_id", None)),
            "face_model_id": model_identifier(getattr(bundle, "face_model_id", None)),
            "alignment_id": ("arcface-5pt-112-v1"
                             if getattr(bundle, "alignment_id", None) == "arcface-5pt-112-v1" else None),
            "component_status": components,
            "gallery_revision": number(revision, integer=True),
            "loaded_gallery_revision": number(loaded_revision, integer=True),
            "gallery_current": (revision is not None and revision == loaded_revision
                                and model_identifier(getattr(store, "model_id", None)) is not None
                                and getattr(store, "model_id", None) == getattr(bundle, "face_model_id", None)),
            "error_code": next((components[key] for key in MODEL_COMPONENTS if components[key] != "READY"), None),
            "gallery_migration": migration,
        }

    def _journal(self):
        journal = getattr(self.state, "human_journal", None)
        if journal is None:
            return {"state": "UNAVAILABLE", "error_code": "JOURNAL_DEGRADED"}
        raw = journal.health_snapshot()
        result = {key: number(raw.get(key), integer=True) for key in (
            "pending_commands", "pending_updates", "pending_barriers", "blocked_generations",
            "reserved_generations", "active_visits", "pending_acknowledgements")}
        result.update(state=raw.get("state") if raw.get("state") in ("OK", "JOURNAL_DEGRADED") else "UNAVAILABLE",
                      error_code=safe_code(raw["error_code"], "JOURNAL_DEGRADED") if raw.get("error_code") else None,
                      accepting=raw.get("accepting") is True, writer_alive=raw.get("writer_alive") is True)
        return result

    def _cameras(self):
        from sqlalchemy.orm import Session
        from app.database.models import Camera, CameraProfile
        with Session(self.engine) as db:
            cameras = db.query(Camera.id, Camera.enabled, CameraProfile.ai_enabled, CameraProfile.ai_fps,
                               CameraProfile.source_revision).outerjoin(
                CameraProfile, CameraProfile.camera_id == Camera.id).order_by(Camera.id).all()
        manager = getattr(self.state, "manager", None)
        worker = getattr(self.state, "ai_worker", None)
        available = worker is not None and worker.is_alive()
        inference = self._isolated(worker.inference_snapshot, {}) if available else {}
        face_unavailable = worker.face_inference_unavailable() if available else None
        face_windows, incarnations = self._face_windows(worker if available else None), self._incarnations()
        result = []
        eligible = measured = processing = pending = 0
        target = actual = 0.
        oldest_pending = None
        for camera_id, enabled, ai_enabled, ai_fps, source_revision in cameras:
            eligible_for_ai = bool(enabled and ai_enabled)
            if eligible_for_ai:
                eligible += 1
                target += ai_fps or self.active.ai_fps
                measurement = inference.get(camera_id, {})
                fps = number(measurement.get("processed_fps_10s"))
                if fps is not None:
                    measured += 1
                    processing += fps > 0
                    actual += fps
                age = number(measurement.get("pending_age_seconds"))
                if age is not None:
                    pending += 1
                    oldest_pending = age if oldest_pending is None else max(age, oldest_pending)
            try:
                raw = manager.status(camera_id)
                row = {"id": camera_id, "enabled": bool(enabled),
                       "status": raw.get("status") if raw.get("status") in CAMERA_STATES else "ERROR",
                       "error": safe_code(raw["error"], "STREAM_UNAVAILABLE") if raw.get("error") else None}
                for key in ("current_fps", "seconds_since_last_frame", "stream_fps", "reconnect_count"):
                    row[key] = number(raw.get(key))
                row["last_frame_at"] = timestamp(raw.get("last_frame_at"))
                resolution = raw.get("resolution")
                row["resolution"] = resolution if type(resolution) is str and re.fullmatch(r"[0-9]{1,5}x[0-9]{1,5}", resolution) else None
                row["codec"] = raw.get("codec") if raw.get("codec") in {"h264", "hevc", "mjpeg", "mpeg4", "vp8", "vp9", "av1"} else None
                row["decoder_mode"] = raw.get("decoder_mode") if raw.get("decoder_mode") in {"cuda", "software"} else None
                row["decoder_requested"] = raw.get("decoder_requested") if raw.get("decoder_requested") in {"auto", "cuda", "none"} else None
                row["decoder_warning"] = safe_code(raw["decoder_warning"]) if raw.get("decoder_warning") else None
                measurement = inference.get(camera_id)
                if measurement is not None:
                    row["inference"] = {
                        key: number(measurement.get(key)) for key in (
                            "processed_fps_10s", "target_fps", "completion_age_p95_seconds", "pending_age_seconds",
                            "queue_age_seconds", "processing_seconds", "completion_age_seconds",
                            "skipped_slots", "skipped_frames", "face_deferred")}
                    row["inference"].update(
                        reason_codes=[safe_code(code) for code in measurement.get("reason_codes", [])],
                        stage_times_ms={key: number(measurement.get("stage_times_ms", {}).get(key))
                                        for key in ("person", "face_detection", "face_recognition", "tracking", "journal")},
                        model_ids={key: model_identifier(measurement.get("model_ids", {}).get(key))
                                   for key in ("bundle", "person", "face")},
                        providers=provider_summary(measurement.get("providers")))
            except Exception:
                row = {"id": camera_id, "enabled": bool(enabled), "status": "ERROR", "error": "DIAGNOSTICS_UNAVAILABLE"}
            row["ai_eligible"] = eligible_for_ai
            row["face_statistics"] = face_statistics(
                face_windows.get(camera_id) if face_windows else None,
                eligible=eligible_for_ai and bool(self.active.ai_enabled), camera_id=camera_id,
                incarnation=incarnations.get(camera_id), source_revision=source_revision,
                worker_available=face_windows is not None)
            result.append(row)
        return result, {
            "worker_available": available, "eligible_cameras": eligible, "target_fps": round(target, 3),
            "measured_cameras": measured if available and "error_code" not in inference else None,
            "processing_cameras": processing if measured else None,
            "processed_fps_10s": round(actual, 3) if measured else None,
            "pending_cameras": pending if measured else None, "oldest_pending_seconds": oldest_pending,
            "face_inference_unavailable": face_unavailable if type(face_unavailable) is bool else None,
        }

    @staticmethod
    def _face_windows(worker):
        """One thread-safe read of the worker's attempt windows; None when it cannot report."""
        read = getattr(worker, "face_statistics_snapshot", None)
        if read is None:
            return None
        try:
            snapshot = read()
        except Exception:
            return None
        return snapshot if type(snapshot) is dict else None

    def _incarnations(self):
        from sqlalchemy import column, select, table
        from sqlalchemy.orm import Session
        identity = table("operator_camera_incarnations", column("camera_id"), column("incarnation"))
        try:
            with Session(self.engine) as db:
                return {camera_id: value for camera_id, value in db.execute(
                    select(identity.c.camera_id, identity.c.incarnation))}
        except Exception:
            return {}

    def _telegram(self):
        from app.operator_settings import valid_telegram_chat
        if not self.active.telegram_enabled:
            return {"state": "DISABLED"}
        if not self.active.telegram_bot_token.strip():
            return {"state": "TOKEN_REQUIRED"}
        notifier = getattr(self.state, "telegram", None)
        if notifier is None:
            return {"state": "UNAVAILABLE"}
        chat, _version = notifier.delivery_route()
        # Only configuration is known. Do not expose the route or probe Telegram here.
        return {"state": "CONFIGURED" if chat and valid_telegram_chat(chat) else "CHAT_REQUIRED"}

    def _recordings(self):
        manager = getattr(self.state, "recordings", None)
        if manager is None:
            return {"sessions": [], "storage": None,
                    "error_code": safe_code(getattr(self.state, "recording_error", None), "MEDIA_STORAGE_UNAVAILABLE")}
        raw = manager.snapshot()
        policy = raw["storage"]
        storage = {key: number(policy.get(key)) for key in (
            "bytes_used", "max_bytes", "free_bytes", "min_free_bytes", "reserve_bytes", "retention_days")}
        reason = policy.get("reason_code")
        storage["reason_code"] = safe_code(reason, "MEDIA_STORAGE_UNAVAILABLE") if reason else None
        storage["oldest_available"] = timestamp(policy.get("oldest_available"))
        storage["quota_shortened_retention"] = policy.get("quota_shortened_retention") is True
        storage["full"] = (storage["free_bytes"] is not None and storage["min_free_bytes"] is not None
                           and storage["free_bytes"] < storage["min_free_bytes"]) or (
            all(storage[key] is not None for key in ("bytes_used", "reserve_bytes", "max_bytes"))
            and storage["bytes_used"] + storage["reserve_bytes"] > storage["max_bytes"])
        sessions = []
        for item in raw.get("sessions", []):
            row = {"id": identifier(item.get("id")), "camera_id": number(item.get("camera_id"), integer=True),
                   "status": item.get("status") if item.get("status") in SESSION_STATES else "FAILED",
                   "reason_code": safe_code(item["reason_code"]) if item.get("reason_code") else None,
                   "bytes_recorded": number(item.get("bytes_recorded"))}
            for key in ("requested_at", "started_at", "deadline_at", "ended_at", "available_from", "available_to"):
                row[key] = timestamp(item.get(key))
            sessions.append(row)
        return {"sessions": sessions, "storage": storage,
                "error_code": storage["reason_code"] or ("STORAGE_FULL" if storage["full"] else None)}

    def _processes(self):
        from app.media.process_guard import MediaProcessGuard
        result = {"containment_available": MediaProcessGuard._handle is not None,
                  "recorders": [], "playbacks": []}
        recordings = getattr(self.state, "recordings", None)
        if recordings is not None:
            with recordings.lock:
                for job in recordings.jobs.values():
                    process = job.recorder.process if job.recorder else None
                    if process is not None:
                        result["recorders"].append({"pid": number(process.pid, integer=True),
                                                    "running": process.poll() is None})
        playbacks = getattr(self.state, "playbacks", None)
        if playbacks is not None:
            with playbacks.lock:
                for job in playbacks.jobs.values():
                    if job.state == "EXPIRED":
                        continue
                    result["playbacks"].append({"id": identifier(job.id), "camera_id": number(job.camera_id, integer=True),
                        "state": job.state if job.state in PLAYBACK_STATES else "FAILED",
                        "pid": number(job.process.pid, integer=True) if job.process else None,
                        "running": job.process is not None and job.process.poll() is None,
                        "error_code": safe_code(job.error) if job.error else None})
        return result

    def status(self):
        time_tracking = self._isolated(self._time_tracking, {
            "cameras": 0, "time_tracking_cameras": 0, "time_tracking_online": 0, "face_available": False,
            "recorder": {"open_segments": None, "last_flush_at": None, "last_error": None}})
        startup_error = getattr(self.state, "ai_startup_error", None)
        def tools():
            manager = self.state.manager
            return {"ffmpeg_available": bool(manager.ffmpeg), "ffprobe_available": bool(manager.ffprobe),
                    "frame_stall_seconds": number(self.active.frame_stall_timeout)}
        try:
            cameras, ai_load = self._cameras()
            camera_error = None
        except Exception:
            cameras, ai_load, camera_error = [], self._EMPTY_AI_LOAD, "DIAGNOSTICS_UNAVAILABLE"
        return {"updated_at": now_iso(),
                "tools": self._isolated(tools, {"ffmpeg_available": False, "ffprobe_available": False}),
                "ai": {"enabled": self.active.ai_enabled, **ai_load,
                       "providers": provider_summary(getattr(self.state, "ai_providers", None)),
                       "error_code": safe_code(startup_error) if startup_error else None},
                "models": self._isolated(self._models, {"bundle_id": None, "face_model_id": None,
                    "alignment_id": None, "component_status": {}, "gallery_migration": None}),
                "time_tracking": time_tracking, "cameras": cameras, "camera_error": camera_error,
                "journal": self._isolated(self._journal, {"state": "UNAVAILABLE", "error_code": "DIAGNOSTICS_UNAVAILABLE"}),
                "recordings": self._isolated(self._recordings, {"sessions": [], "storage": None}),
                "processes": self._isolated(self._processes, {"recorders": [], "playbacks": []}),
                "telegram": self._isolated(self._telegram, {"state": "UNAVAILABLE"})}

    def export(self):
        return {"status": self.status(), "events": self.ring.export(),
                "settings": self._isolated(self.state.settings_service.snapshot, {})}
