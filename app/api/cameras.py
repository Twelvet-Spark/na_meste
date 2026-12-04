"""REST API камер + MJPEG-стрим.

Эндпоинты:

    GET    /api/cameras                  список + live-статусы
    POST   /api/cameras                  создать
    GET    /api/cameras/{id}             карточка + live-статус
    PUT    /api/cameras/{id}             изменить (пустой пароль = не менять)
    DELETE /api/cameras/{id}             удалить
    POST   /api/cameras/test             проверить параметры БЕЗ сохранения
    POST   /api/cameras/{id}/test        проверить сохранённую камеру
    GET    /api/cameras/{id}/status      runtime-статус потока
    GET    /api/cameras/{id}/stream      MJPEG (multipart/x-mixed-replace)
    GET    /api/cameras/{id}/snapshot    один JPEG-кадр
    GET    /api/cameras/{id}/frame       исходный кадр с метаданными для фото сотрудника
"""
import base64
import logging
import time
import threading
from typing import Annotated, Literal, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator
from sqlalchemy.orm import Session
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from app.config import settings
from app.database.database import get_db, publication_guard
from app.database.models import AttendanceRuntime, Camera, CameraProfile
from app.database.operator_schema import MAX_GROUP_ID
from app.rtsp.manager import ReaderManager
from app.rtsp.jpeg_cache import JPEG_QUALITY
from app.rtsp.reader import CameraStatus, FramePacket, RTSPReader
from app.services import camera_service as service
from app.services.camera_group_service import GroupId
from app.services.camera_service import ConnectionTestRequest
from app.api.operator_security import require_operator_request
from app.services.dahua_service import DahuaSetup
from app.time_utils import attendance_iso, utcnow

logger = logging.getLogger("app.api.cameras")

def _ai_metrics(request: Request):
    return getattr(getattr(request.app.state, "ai_worker", None), "metrics", None)


def _ai_status(enabled, profile, worker_available, measurement):
    target = (profile["ai_fps"] or settings.ai_fps) if enabled and profile.get("ai_enabled") else None
    fps = None
    reasons = []
    if not enabled:
        status = "DISABLED"
    elif target is None:
        status = "OFF"
    elif not worker_available:
        status = "UNAVAILABLE"
    else:
        fps = measurement["processed_fps_10s"] if measurement is not None else None
        reasons = measurement["reason_codes"] if measurement is not None else []
        if any(reason != "CAPACITY_DEGRADED" for reason in reasons):
            status = "ERROR"
        elif reasons:
            status = "DEGRADED"
        else:
            status = "PROCESSING" if fps else "WAITING"
    return {"status": status, "target_fps": target, "processed_fps_10s": fps, "reason_codes": reasons}


class _CameraRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def guarded(request):
            try:
                return await handler(request)
            except RequestValidationError as exc:
                # Model-level validation can include the whole credential-bearing
                # payload. Never echo request inputs or exception contexts.
                errors = [{key: item[key] for key in ("loc", "msg", "type") if key in item}
                          for item in exc.errors()]
                raise HTTPException(422, errors) from None

        return guarded


router = APIRouter(prefix="/api/cameras", tags=["cameras"], route_class=_CameraRoute)
_setup_lock = threading.Lock()


def _setup(request: Request) -> DahuaSetup:
    with _setup_lock:
        setup = getattr(request.app.state, "dahua_setup", None)
        if setup is None:
            setup = DahuaSetup()
            request.app.state.dahua_setup = setup
        return setup



def get_manager(request: Request) -> ReaderManager:
    return request.app.state.manager


def _detection_state(request: Request):
    """DetectionState AI-воркера (может отсутствовать, если AI выключен)."""
    return getattr(request.app.state, "detection_state", None)


def _matches_detection_stream(manager, camera_id, observation, source_revision):
    if observation.get("source_revision") != source_revision:
        return False
    reader = manager.get(camera_id) if manager is not None else None
    if reader is None or not reader.is_alive() or reader.status() is not CameraStatus.ONLINE:
        return False
    packet = reader.buffer.latest()
    return (packet is not None and packet.source_revision == source_revision
            and packet.stream_id == observation.get("stream_id"))


def _camera_or_404(db: Session, camera_id: int):
    camera = service.get_camera(db, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    return camera


def _camera_response(camera, manager: ReaderManager, request: Request, db: Session,
                     profiles: dict | None = None, latest: dict | None = None,
                     ai_runtime: tuple[bool, dict | None] | None = None) -> dict:
    """Камера без пароля + live-статус + счётчики людей (AI)."""
    data = service.camera_out(db, camera, profiles)
    data.update(manager.status(camera.id))
    if ai_runtime is None:
        metrics = _ai_metrics(request)
        ai_runtime = (metrics is not None, metrics.snapshot(camera.id, time.monotonic()) if metrics else None)
    profile = data["profile"] or {}
    data["ai"] = _ai_status(camera.enabled, profile, *ai_runtime)
    state = _detection_state(request)
    observed = state.camera(camera.id) if state is not None else None
    data["people_count"], data["known_count"], data["unknown_count"] = (
        (observed["people_count"], observed["known_count"], observed["unknown_count"])
        if observed is not None else (0, 0, 0)
    )
    target = data["ai"]["target_fps"]
    data["ai"]["people_count"] = (
        observed["people_count"] if observed is not None and ai_runtime[0] and target is not None
        and data.get("status") == "ONLINE" and observed["age_ms"] < max(2000., 3000. / target)
        and _matches_detection_stream(manager, camera.id, observed, data["attendance"]["source_revision"]) else None
    )
    recordings = getattr(request.app.state, "recordings", None)
    if latest is None:
        latest = recordings.latest_sessions([camera.id]) if recordings is not None else {}
    session = latest.get(camera.id)
    data["recording"] = session.model_dump(mode="json") if session else None
    data["recording_available"] = recordings is not None
    intervals = profile.get("recording_intervals", ())
    continuous = profile.get("continuous_recording", False)
    weekday, minute = service.recording_clock(recordings.now() if recordings is not None else utcnow())
    scheduled = camera.enabled and (continuous or any(
        entry["weekday"] == weekday and entry["start_minute"] <= minute < entry["end_minute"]
        for entry in intervals))
    session = data["recording"]
    automatic = session if session and session["automatic"] else None
    blocked = (recordings.storage_error or recordings.automatic_error if recordings is not None
               else getattr(request.app.state, "recording_error", None))
    data["automatic_recording"] = {
        "mode": "continuous" if continuous else "weekly" if intervals else "manual",
        "scheduled_now": scheduled,
        "active": automatic is not None and automatic["status"] == "RECORDING",
        "status": automatic["status"] if automatic else None,
        "reason_code": (blocked if scheduled else None) or (automatic["reason_code"] if automatic else None),
    }
    return data


def _publish_recording_source(request: Request, source) -> None:
    recordings = getattr(request.app.state, "recordings", None)
    if recordings is not None:
        recordings.source_changed(source)


def _invalidate_analysis(request: Request, camera_id: int) -> None:
    state = _detection_state(request)
    if state is not None:
        state.drop_camera(camera_id)



# -------------------------------------------------------------- проверка

@router.post("/test", dependencies=[Depends(require_operator_request)])
def api_test_unsaved(
    payload: ConnectionTestRequest,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    """Проверка параметров подключения без сохранения (форма добавления/правки).

    Сохранённый пароль применим только к прежнему адресу, RTSP-порту и логину.
    """
    password = payload.password or ""
    if not password and payload.camera_id:
        camera = service.get_camera(db, payload.camera_id)
        if camera:
            if not service.rtsp_authority_matches(camera, nvr_host=payload.nvr_host,
                                                  rtsp_port=payload.rtsp_port, username=payload.username):
                return {"success": False, "error": "При смене адреса, RTSP-порта или логина введите пароль для проверки"}
            password = camera.password
    if not password:
        return {"success": False, "error": "Укажите пароль для проверки подключения"}

    result = service.test_rtsp_connection(
        nvr_host=payload.nvr_host,
        rtsp_port=payload.rtsp_port,
        username=payload.username,
        password=password,
        channel=payload.channel,
        stream_type=payload.stream_type,
        ffprobe_path=manager.ffprobe,
        timeout=settings.rtsp_connect_timeout,
    )
    if result.error == "MEDIA_PROCESS_CONTAINMENT_UNAVAILABLE":
        raise HTTPException(503, result.error)
    return result


@router.post("/discover", dependencies=[Depends(require_operator_request)])
def api_discover(
    payload: service.DiscoveryRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    source = None
    if payload.camera_id is not None:
        source = service.camera_snapshot(db, payload.camera_id)
        if source is None:
            raise HTTPException(404, "Camera not found")
    db.rollback()
    return _setup(request).discover(payload, source=source)


@router.post("/batch", status_code=201, dependencies=[Depends(require_operator_request)])
def api_create_batch(
    payload: service.CameraBatch,
    request: Request,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    result, sources, _replay = service.create_camera_batch(db, payload)
    # The entire batch was committed. Activate every new recording source
    # before a failing live reader can interrupt publication. A replay has no sources.
    for source in sources:
        _publish_recording_source(request, source)
    for source in sources:
        _setup(request).source_changed(source)
        if source.enabled:
            manager.start(source)
    return result


# ------------------------------------------------------------------- CRUD

@router.get("")
def api_list_cameras(
    request: Request,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
    *,
    group_id: Annotated[int, Field(ge=1, le=MAX_GROUP_ID)] | Literal["none"] | None = None,
    hidden: bool | None = None,
    include_hidden: bool = False,
    ai: bool | None = None,
    q: Annotated[str | None, Query(max_length=255)] = None,
):
    visible = hidden if hidden is not None else (None if include_hidden else False)
    cameras, profiles = service.camera_catalog(db, group_id=group_id, hidden=visible, ai=ai, q=q)
    if not cameras:
        return []
    recordings = getattr(request.app.state, "recordings", None)
    latest = recordings.latest_sessions(profiles) if recordings is not None else {}
    metrics = _ai_metrics(request)
    measurements = metrics.snapshots(time.monotonic()) if metrics is not None else {}
    return [_camera_response(c, manager, request, db, profiles, latest,
                             (metrics is not None, measurements.get(c.id))) for c in cameras]


@router.get("/ai-summary")
def api_ai_summary(request: Request, db: Session = Depends(get_db)):
    """Real 10-second throughput, including hidden cameras. Unknown is not zero."""
    metrics = _ai_metrics(request)
    measurements = metrics.snapshots(time.monotonic()) if metrics is not None else {}
    configured = eligible = measured = processing = 0
    target = actual = 0.
    for camera_id, enabled, ai_fps in db.query(Camera.id, Camera.enabled, CameraProfile.ai_fps).join(
        CameraProfile, CameraProfile.camera_id == Camera.id
    ).filter(CameraProfile.ai_enabled.is_(True)):
        configured += 1
        if not enabled:
            continue
        eligible += 1
        target += ai_fps or settings.ai_fps
        if camera_id in measurements:
            fps = measurements[camera_id]["processed_fps_10s"]
            measured += 1
            processing += fps > 0
            actual += fps
    return {"worker_available": metrics is not None, "ai_enabled_cameras": configured,
            "eligible_cameras": eligible, "measured_cameras": measured, "processing_cameras": processing,
            "target_fps": round(target, 3), "processed_fps_10s": round(actual, 3) if measured else None}


@router.post("", status_code=201, dependencies=[Depends(require_operator_request)])
def api_create_camera(
    payload: service.CameraCreate,
    request: Request,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    camera = service.create_camera(db, payload)
    _setup(request).source_changed(camera)
    _publish_recording_source(request, camera)
    if camera.enabled:
        manager.start(camera)
    return _camera_response(camera, manager, request, db)


@router.get("/{camera_id}")
def api_get_camera(
    camera_id: int,
    request: Request,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    camera = _camera_or_404(db, camera_id)
    return _camera_response(camera, manager, request, db)


def _apply_camera_update(request: Request, db: Session, manager: ReaderManager, camera_id: int,
                         payload: service.CameraUpdate, *, expected_incarnation: str | None = None):
    camera = _camera_or_404(db, camera_id)
    if expected_incarnation is None:
        camera, changed = service.update_camera(db, camera, payload)
    else:
        camera, changed = service.update_camera(db, camera, payload, expected_incarnation=expected_incarnation)
    _setup(request).source_changed(camera)
    _publish_recording_source(request, camera)
    manager.sync(camera, changed)
    if changed & service.CONNECTION_FIELDS or ("enabled" in changed and not camera.enabled):
        _invalidate_analysis(request, camera_id)
    return camera


@router.put("/{camera_id}", dependencies=[Depends(require_operator_request)])
def api_update_camera(
    camera_id: int,
    payload: service.CameraUpdate,
    request: Request,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    camera = _apply_camera_update(request, db, manager, camera_id, payload)
    return _camera_response(camera, manager, request, db)


@router.put("/{camera_id}/profile", dependencies=[Depends(require_operator_request)])
def api_update_profile(
    camera_id: int,
    payload: service.CameraProfileInput,
    request: Request,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    _camera_or_404(db, camera_id)
    service.update_profile(db, camera_id, payload, expected_revision=payload.expected_revision)
    return _camera_response(_camera_or_404(db, camera_id), manager, request, db)


@router.post("/{camera_id}/reconnect", dependencies=[Depends(require_operator_request)])
def api_reconnect_camera(
    camera_id: int,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    _camera_or_404(db, camera_id)
    if not manager.restart(camera_id):
        raise HTTPException(409, "Камера отключена или ещё не запущена")
    return manager.status(camera_id)


class BulkCameraAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camera_ids: list[StrictInt] = Field(min_length=1, max_length=200)
    camera_incarnations: list[Annotated[str, Field(strict=True, min_length=32, max_length=32, pattern="^[0-9a-f]+$")]] = Field(
        min_length=1, max_length=200)
    action: Literal["ENABLE", "DISABLE", "ASSIGN_WORKPLACE", "AI_ON", "AI_OFF", "TIME_ON", "TIME_OFF",
                    "RECORD_ON", "RECORD_OFF", "SET_GROUP", "HIDE", "SHOW"]
    workplace_id: StrictInt | None = Field(default=None, gt=0, le=2**63 - 1)
    group_id: GroupId | None = None

    @model_validator(mode="after")
    def validate_action(self):
        if len(set(self.camera_ids)) != len(self.camera_ids) or any(item <= 0 for item in self.camera_ids):
            raise ValueError("camera_ids must be unique positive identifiers")
        if len(self.camera_incarnations) != len(self.camera_ids):
            raise ValueError("Each camera ID must have exactly one incarnation")
        if (self.action == "ASSIGN_WORKPLACE") != ("workplace_id" in self.model_fields_set):
            raise ValueError("workplace_id is required for, and only for, ASSIGN_WORKPLACE")
        if (self.action == "SET_GROUP") != ("group_id" in self.model_fields_set):
            raise ValueError("group_id is required for, and only for, SET_GROUP")
        return self


_BULK_PROFILE_CHANGES = {
    "AI_ON": {"ai_enabled": True}, "AI_OFF": {"ai_enabled": False},
    "TIME_ON": {"time_tracking": True}, "TIME_OFF": {"time_tracking": False},
    "RECORD_ON": {"continuous_recording": True}, "RECORD_OFF": {"continuous_recording": False},
    "HIDE": {"hidden": True}, "SHOW": {"hidden": False},
}


@router.post("/bulk", dependencies=[Depends(require_operator_request)])
def api_bulk_cameras(
    payload: BulkCameraAction,
    request: Request,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    """Each camera commits on its own; one failure is reported without stopping the rest."""
    if payload.action == "SET_GROUP":
        update = service.CameraProfileUpdate(group_id=payload.group_id)
    elif payload.action == "ASSIGN_WORKPLACE":
        update = service.CameraProfileUpdate(workplace_id=payload.workplace_id)
    elif payload.action in _BULK_PROFILE_CHANGES:
        update = service.CameraProfileUpdate(**_BULK_PROFILE_CHANGES[payload.action])
    else:
        update = service.CameraUpdate(enabled=payload.action == "ENABLE")
    results = []
    for camera_id, incarnation in zip(payload.camera_ids, payload.camera_incarnations, strict=True):
        if camera_id >= 2**63:
            results.append({"camera_id": str(camera_id), "ok": False, "detail": "Некорректный номер камеры"})
            continue
        try:
            if payload.action in ("ENABLE", "DISABLE"):
                _apply_camera_update(request, db, manager, camera_id, update, expected_incarnation=incarnation)
            else:
                service.update_profile(db, camera_id, update, expected_revision=None, expected_incarnation=incarnation)
            results.append({"camera_id": camera_id, "ok": True, "detail": None})
        except HTTPException as exc:
            failure = {"camera_id": camera_id, "ok": False, "detail": str(exc.detail)}
            code = {404: "CAMERA_NOT_FOUND", 409: "CAMERA_REPLACED"}.get(exc.status_code)
            if code:
                failure["code"] = code
            results.append(failure)
    return {"results": results}


@router.delete("/{camera_id}", status_code=204, dependencies=[Depends(require_operator_request)])
def api_delete_camera(
    camera_id: int,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
    request: Request = None,
):
    camera = _camera_or_404(db, camera_id)
    journal = getattr(request.app.state, "human_journal", None) if request is not None else None
    presence = getattr(request.app.state, "presence", None) if request is not None else None

    def has_pending(key):
        return ((journal is not None and journal.has_camera_work(key))
                or (presence is not None and presence.has_camera_work(key)))

    # An import into the newly empty DB can reuse this exact id/timestamp.
    # Publish the tombstone before any import/CRUD transaction can proceed.
    with publication_guard(db.get_bind().engine):
        deletion = service.delete_camera(db, camera, has_pending=has_pending)
        recordings = getattr(request.app.state, "recordings", None) if request is not None else None
        if recordings is not None:
            recordings.source_deleted(deletion)
    if request is not None:
        _invalidate_analysis(request, camera_id)
        _setup(request).deleted(camera_id)
    manager.stop(deletion)
    return None


# ---------------------------------------------------------------- статусы

@router.post("/{camera_id}/test", dependencies=[Depends(require_operator_request)])
def api_test_camera(
    camera_id: int,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    camera = _camera_or_404(db, camera_id)
    result = service.test_rtsp_connection(
        nvr_host=camera.nvr_host,
        rtsp_port=camera.rtsp_port,
        username=camera.username,
        password=camera.password,
        channel=camera.channel,
        stream_type=camera.stream_type,
        ffprobe_path=manager.ffprobe,
        timeout=settings.rtsp_connect_timeout,
    )
    if result.error == "MEDIA_PROCESS_CONTAINMENT_UNAVAILABLE":
        raise HTTPException(503, result.error)
    return result


@router.get("/{camera_id}/status")
def api_camera_status(
    camera_id: int,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    camera = _camera_or_404(db, camera_id)
    data = manager.status(camera.id)
    data["enabled"] = camera.enabled
    return data


@router.get("/{camera_id}/detections")
def api_camera_detections(
    camera_id: int,
    request: Request,
    db: Session = Depends(get_db),
):
    """Текущие люди на камере (для overlay bounding boxes на странице камеры)."""
    with publication_guard(db.get_bind().engine):
        source = service.camera_snapshot(db, camera_id)
        if source is None:
            raise HTTPException(404, "Camera not found")
        state = _detection_state(request)
        data = state.camera(camera_id) if state else None
        manager = getattr(request.app.state, "manager", None)
        runtime = db.get(AttendanceRuntime, 1)
        if data is not None and (not source.enabled or not _matches_detection_stream(
                manager, camera_id, data, source.source_revision)):
            data = None
        if data is not None and (runtime is None or data.get("gallery_revision") != runtime.gallery_revision):
            data = None
        if data is not None:
            profile = db.get(CameraProfile, camera_id)
            fps = profile.ai_fps if profile is not None and profile.ai_fps is not None else settings.ai_fps
            max_age_ms = max(2000., 3000. / fps)
            if data["age_ms"] >= max_age_ms:
                data = None
            else:
                data["max_age_ms"] = max_age_ms
    if data is None:
        return {
            "camera_id": camera_id,
            "updated_at": None,
            "tracks": [],
            "objects": [],
            "people_count": 0,
            "known_count": 0,
            "unknown_count": 0,
        }
    return data



# ------------------------------------------------------------ MJPEG-поток

def _encode_jpeg(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError("Не удалось закодировать кадр в JPEG")
    return buf.tobytes()


def _placeholder_jpeg(text: str) -> bytes:
    img = np.full((360, 640, 3), 26, dtype=np.uint8)
    cv2.putText(
        img, text, (320 - 8 * len(text), 185),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 120, 120), 2, cv2.LINE_AA,
    )
    return _encode_jpeg(img)


def _multipart_part(jpeg: bytes) -> bytes:
    return (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n"
        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
    )


def _packet_current(
    manager: ReaderManager, camera_id: int, reader: RTSPReader, packet: FramePacket,
) -> bool:
    """Check the current reader and connection again after waiting/encoding."""
    current = reader.buffer.latest()
    return (manager.get(camera_id) is reader and reader.status() is CameraStatus.ONLINE
            and packet.source_revision == reader.source_revision and current is not None
            and current.stream_id == packet.stream_id
            and current.source_revision == packet.source_revision
            and time.monotonic() - packet.received_mono <= settings.frame_stall_timeout)


FrameSize = Literal["native", "thumbnail", "preview"]


def _packet_jpeg(manager: ReaderManager, camera_id: int, packet: FramePacket, size: FrameSize) -> bytes:
    if size == "native":
        return _encode_jpeg(packet.frame)
    return manager.jpeg_cache.get(camera_id, packet, size)


def _mjpeg_generator(manager: ReaderManager, camera_id: int, name: str, size: FrameSize = "preview"):
    """Reacquire the live reader every iteration, including after sequence reset."""
    previous_reader = None
    previous_stream = None
    seq = 0
    min_interval = 1.0 / max(1, settings.preview_fps)
    last_sent = float("-inf")

    while True:
        reader = manager.get(camera_id)
        if reader is None:
            yield _multipart_part(_placeholder_jpeg(f"OFFLINE: {name}"))
            time.sleep(1.0)
            continue
        if reader is not previous_reader:
            previous_reader, previous_stream, seq = reader, None, 0
        latest = reader.buffer.latest()
        if latest is not None and latest.stream_id != previous_stream:
            previous_stream, seq = latest.stream_id, 0
        if reader.status() is not CameraStatus.ONLINE:
            yield _multipart_part(_placeholder_jpeg(f"{reader.status().value}: {name}"))
            time.sleep(1.0)
            continue
        packet = reader.buffer.wait_for_new(seq, timeout=1.0)
        if manager.get(camera_id) is not reader:
            continue
        if packet is None:
            yield _multipart_part(_placeholder_jpeg("NO SIGNAL"))
            time.sleep(.1)
            continue
        previous_stream, seq = packet.stream_id, packet.seq
        now = time.monotonic()
        if not _packet_current(manager, camera_id, reader, packet):
            continue
        if now - last_sent < min_interval:
            time.sleep(min_interval - (now - last_sent))
            continue
        jpeg = _packet_jpeg(manager, camera_id, packet, size)
        if not _packet_current(manager, camera_id, reader, packet):
            manager.jpeg_cache.invalidate(camera_id)
            continue
        last_sent = time.monotonic()
        yield _multipart_part(jpeg)


@router.get("/{camera_id}/stream")
def api_camera_stream(
    camera_id: int,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
    size: FrameSize = "preview",
):
    camera = _camera_or_404(db, camera_id)
    return StreamingResponse(
        _mjpeg_generator(manager, camera.id, camera.name, size),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store",
            "Pragma": "no-cache",
        },
    )


def _snapshot_packet(camera_id: int, db: Session, manager: ReaderManager, size: FrameSize):
    """Keep encoded pixels and receipt metadata tied to one fresh connection."""
    camera = _camera_or_404(db, camera_id)
    reader = manager.get(camera.id)
    packet = reader.buffer.latest() if reader is not None else None
    if (reader is None or packet is None or not camera.enabled
            or not _packet_current(manager, camera.id, reader, packet)):
        raise HTTPException(503, "Кадр недоступен: камера не подключена")
    jpeg = _packet_jpeg(manager, camera.id, packet, size)
    if not _packet_current(manager, camera.id, reader, packet):
        manager.jpeg_cache.invalidate(camera.id)
        raise HTTPException(503, "Кадр недоступен: камера не подключена")
    return packet, jpeg


@router.get("/{camera_id}/snapshot")
def api_camera_snapshot(
    camera_id: int,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
    size: FrameSize = "native",
):
    """Native by default; only two bounded preview derivatives."""
    _packet, jpeg = _snapshot_packet(camera_id, db, manager, size)
    return Response(content=jpeg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-cache, no-store"})


@router.get("/{camera_id}/frame")
def api_camera_frame(
    camera_id: int,
    db: Session = Depends(get_db),
    manager: ReaderManager = Depends(get_manager),
):
    packet, jpeg = _snapshot_packet(camera_id, db, manager, "native")
    revision = db.query(CameraProfile.source_revision).filter_by(camera_id=camera_id).scalar()
    if revision != packet.source_revision:
        raise HTTPException(503, "Кадр недоступен: источник камеры изменился")
    height, width = packet.frame.shape[:2]
    return JSONResponse({
        "jpeg_base64": base64.b64encode(jpeg).decode("ascii"),
        "width": width, "height": height, "seq": packet.seq,
        "received_at": attendance_iso(packet.received_at),
        "source_revision": packet.source_revision, "stream_id": packet.stream_id,
    }, headers={"Cache-Control": "no-cache, no-store"})
