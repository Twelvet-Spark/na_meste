"""Мониторинг камер Dahua (RTSP) и присутствия сотрудников (AI).

Запуск:
    python main.py

Открыть:
    http://localhost:8000
"""
import logging
import mimetypes
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID
from dataclasses import asdict

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.ai.face_recognition import EmbeddingStore
from app.ai.model_bundle import ModelBundle
from app.ai.providers import provider_label
from app.ai.worker import build_ai_worker, build_enroll_engine, loaded_providers
from app.api.attendance import router as attendance_router
from app.api.camera_groups import router as camera_groups_router
from app.api.cameras import router as cameras_router
from app.api.employees import router as employees_router
from app.api.face_collection import router as face_collection_router
from app.api.face_evaluation import router as face_evaluation_router
from app.api.face_labels import router as face_labels_router
from app.api.face_references import router as face_references_router
from app.api.workplaces import router as workplaces_router
from app.api.human_visits import router as human_visits_router
from app.api.recordings import router as recordings_router
from app.api.settings import router as settings_router
from app.api.debug import router as debug_router
from app.api.setup_transfer import router as setup_transfer_router
from app.config import BASE_DIR, settings
from app.database.database import SessionLocal, engine, init_db
from app.database.face_collection_schema import ROOT_BINDING_ID
from app.database.models import FaceCollectionRequest
from app.rtsp.manager import ReaderManager
from sqlalchemy.exc import SQLAlchemyError
from app.services.face_material import MaterialUnavailable
from app.rtsp.reader import CameraStatus
from app.services.camera_service import enabled_camera_sources
from app.services.presence_recorder import PresenceFlusher, PresenceRecorder
from app.services.telegram_service import TelegramNotifier
from app.media.process_guard import MediaProcessGuard
from app.services.recording_service import RecordingManager
from app.media.playback import PlaybackManager
from app.services.settings_service import SettingsService
from app.services.settings_runtime import SettingsRuntime
from app.services.diagnostics_service import DiagnosticsService, SafeLogFilter
from app.services.setup_transfer_service import SetupTransferService
from app.services.gallery_migration import rebuild_gallery
from app.services.face_collection import FaceCollection
from app.services.human_journal import HumanJournal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger("app")

# Sanitize before server handlers format messages/tracebacks. The support ring
# separately projects codes and never retains a LogRecord or its exception context.
_safe_log_filter = SafeLogFilter()
for _log in (logging.getLogger(), logging.getLogger("uvicorn"),
             logging.getLogger("uvicorn.error"), logging.getLogger("uvicorn.access")):
    for _handler in _log.handlers:
        _handler.addFilter(_safe_log_filter)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Self-containing job must precede even incumbent live-reader/probe children.
    # Its sole handle intentionally survives lifespan teardown until process death.
    MediaProcessGuard.initialize()
    # Initialize persisted revisions before publishing any camera frames.
    init_db()
    app.state.model_bundle = None
    app.state.model_error = None
    manifest_path = Path(settings.ai_model_manifest)
    if not manifest_path.is_absolute():
        manifest_path = BASE_DIR / manifest_path
    try:
        app.state.model_bundle = ModelBundle.load(manifest_path)
    except Exception as exc:
        app.state.model_error = getattr(exc, "code", "MODEL_CONTRACT_INVALID")
        logger.error("Model bundle unavailable: %s", app.state.model_error)
    bundle = app.state.model_bundle
    app.state.face_model_id = bundle.face_model_id if bundle is not None else None
    app.state.gallery_migration = None
    app.state.setup_transfer = None
    app.state.diagnostics = DiagnosticsService(app.state, engine, settings)
    app.state.manager = ReaderManager()
    app.state.recordings = None
    app.state.recording_error = None
    try:
        app.state.recordings = RecordingManager(
            engine, settings.recording_root, app.state.manager.ffmpeg, app.state.manager.ffprobe)
    except HTTPException as exc:
        app.state.recording_error = exc.detail
        logger.warning("Local recording unavailable: %s", exc.detail)
    except Exception:
        app.state.recording_error = "MEDIA_STORAGE_UNAVAILABLE"
        logger.warning("Local recording unavailable: MEDIA_STORAGE_UNAVAILABLE")
    app.state.playbacks = None
    app.state.playback_error = None
    if app.state.recordings is not None:
        try:
            app.state.playbacks = PlaybackManager(
                engine, app.state.recordings.storage, app.state.manager.ffmpeg, app.state.manager.ffprobe)
        except Exception:
            app.state.playback_error = "PLAYBACK_STORAGE_UNAVAILABLE"
            logger.warning("Local playback unavailable: PLAYBACK_STORAGE_UNAVAILABLE")

    # --- Telegram-уведомления ---
    app.state.telegram = None
    notifier = None
    if settings.telegram_enabled and settings.telegram_bot_token.strip():
        notifier = TelegramNotifier(settings.telegram_bot_token, settings.telegram_chat_id)
        notifier.start()
        app.state.telegram = notifier
    else:
        logger.info("Telegram: уведомления отключены (TELEGRAM_BOT_TOKEN не задан)")

    # One separate enrollment owner and one live owner; no per-request engine.
    app.state.face_engine = build_enroll_engine(bundle)
    app.state.enrollment_lock = threading.BoundedSemaphore(1)
    app.state.embedding_store = None
    app.state.ai_worker = None
    app.state.detection_state = None
    app.state.presence = PresenceRecorder(engine, notifier=notifier,
                                          notify_presence=settings.telegram_notify_presence)
    app.state.human_journal = HumanJournal(
        engine, lost_timeout=settings.track_lost_timeout,
        image_keep_days=settings.journal_image_keep_days)
    if app.state.face_engine is not None:
        try:
            app.state.gallery_migration = rebuild_gallery(engine, app.state.face_engine)
            store = EmbeddingStore(bundle.face_model_id)
            with SessionLocal() as session:
                store.refresh(session)
            app.state.embedding_store = store
        except Exception as exc:
            code = getattr(exc, "code", "GALLERY_UNAVAILABLE")
            app.state.gallery_migration = {"error_code": code}
            logger.error("Gallery unavailable; anonymous tracking remains available: %s", code)
        logger.info("Enrollment provider: %s",
                    provider_label(app.state.face_engine.providers()["recognition"]))
    else:
        app.state.gallery_migration = {"error_code": "FACE_MODEL_UNAVAILABLE"}
    if bundle is not None:
        app.state.setup_transfer = SetupTransferService(
            engine, face_model_id=bundle.face_model_id,
            face_engine=app.state.face_engine, enrollment_semaphore=app.state.enrollment_lock,
            camera_reference_limit=settings.face_collection_camera_reference_limit)

    app.state.face_collection = None
    collection = None
    collection_retry = None
    stop_collection_retry = threading.Event()
    # Disabling operator access does not suspend retention for existing material.
    def needs_collection():
        if settings.face_collection_enabled:
            return True
        with SessionLocal() as db:
            return db.get(FaceCollectionRequest, ROOT_BINDING_ID) is not None

    try:
        maintain_collection = needs_collection()
    except SQLAlchemyError:
        maintain_collection = True  # Retry the receipt check, not initial binding.
    if maintain_collection:
        def connected(camera_id, revision):
            reader = app.state.manager.get(camera_id)
            return (reader is not None and reader.source_revision == revision
                    and reader.is_alive() and reader.status() is CameraStatus.ONLINE)

        def open_collection():
            nonlocal collection
            try:
                if not needs_collection():
                    return True
                candidate = FaceCollection(engine, settings, is_connected=connected)
                candidate.startup()
            except (MaterialUnavailable, SQLAlchemyError):
                return False
            collection = candidate
            if settings.face_collection_enabled:
                app.state.face_collection = candidate
            return True

        if not open_collection():
            logger.error("Face collection and retention unavailable: FACE_COLLECTION_STORAGE_UNAVAILABLE")

            def recover_collection():
                while not stop_collection_retry.wait(5):
                    if open_collection():
                        logger.info("Face collection storage recovered")
                        return

            collection_retry = threading.Thread(target=recover_collection, name="face-storage-recovery", daemon=True)
            collection_retry.start()

    app.state.ai_startup_error = None
    if settings.ai_enabled:
        try:
            worker = build_ai_worker(
                app.state.manager, app.state.presence, app.state.embedding_store,
                bundle=bundle, session_factory=SessionLocal, journal=app.state.human_journal)
            if worker is not None:
                if settings.face_collection_enabled:
                    worker.collection_provider = lambda: app.state.face_collection
                worker.start()
                app.state.ai_worker = worker
                app.state.detection_state = worker.state
            else:
                app.state.ai_startup_error = "AI_UNAVAILABLE"
        except Exception:
            logger.exception("Live inference unavailable; work time is not recorded")
            app.state.ai_startup_error = "AI_UNAVAILABLE"
    else:
        logger.info("AI отключён (AI_ENABLED=false)")
    worker = app.state.ai_worker
    app.state.ai_providers = loaded_providers(
        detector=worker.service.detector if worker is not None else None,
        live=worker.service.faces if worker is not None else None,
        enroll=app.state.face_engine)

    with SessionLocal() as session:
        saved_sources = enabled_camera_sources(session)
    for camera in saved_sources:
        app.state.manager.start(camera)
    app.state.presence_flusher = PresenceFlusher(app.state.presence)
    app.state.presence_flusher.start()
    app.state.settings_service = SettingsService(settings, runtime=SettingsRuntime(app.state, SessionLocal))

    logger.info(
        "Приложение запущено: http://localhost:%d (API docs: /docs)", settings.app_port
    )
    diagnostic_logger = logging.getLogger("app")
    diagnostic_logger.addHandler(app.state.diagnostics.ring)
    try:
        yield
    finally:
        # Independent media stops first; preserve the existing evidence-drain order below.
        if app.state.playbacks is not None:
            try:
                app.state.playbacks.shutdown()
            except Exception:
                logger.warning("Local playback shutdown incomplete: MEDIA_STOP_PENDING")
        if app.state.recordings is not None:
            try:
                app.state.recordings.shutdown()
            except Exception:
                logger.warning("Local recording shutdown incomplete: MEDIA_STOP_PENDING")
        # Join the sole producer first, then drain/persist its evidence and durable
        # stop timestamp before stopping readers or notification delivery.
        if app.state.ai_worker is not None:
            app.state.ai_worker.stop()
        if collection_retry is not None:
            stop_collection_retry.set()
            collection_retry.join()
        if collection is not None:
            try:
                collection.close()
            except (MaterialUnavailable, SQLAlchemyError):
                logger.error("Face collection shutdown incomplete: FACE_COLLECTION_STORAGE_UNAVAILABLE")
        app.state.journal_close_result = asdict(app.state.human_journal.close())
        if not app.state.journal_close_result["drained"]:
            logger.error("Journal shutdown incomplete: %s", app.state.journal_close_result)
        app.state.presence_flusher.stop()
        if app.state.telegram is not None:
            app.state.telegram.stop()
        app.state.manager.stop_all()
        logger.info("Приложение остановлено")
        diagnostic_logger.removeHandler(app.state.diagnostics.ring)
        app.state.diagnostics.ring.close()


app = FastAPI(title="Мониторинг", lifespan=lifespan)

# Windows may classify .mjs as text/plain; browsers refuse to execute it.
mimetypes.add_type("text/javascript", ".mjs")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "app" / "templates")

app.include_router(cameras_router)
app.include_router(camera_groups_router)
app.include_router(employees_router)
app.include_router(face_collection_router)
app.include_router(face_evaluation_router)
app.include_router(face_labels_router)
app.include_router(face_references_router)
app.include_router(workplaces_router)
app.include_router(human_visits_router, prefix="/api/global-persons")
app.include_router(attendance_router)
app.include_router(recordings_router)
app.include_router(settings_router)
app.include_router(debug_router)
app.include_router(setup_transfer_router)


@app.get("/", include_in_schema=False)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {"face_collection_enabled": settings.face_collection_enabled})


@app.get("/face-labels", include_in_schema=False)
async def face_labels_page(request: Request):
    return templates.TemplateResponse(request, "face_labels.html", {
        "face_collection_enabled": settings.face_collection_enabled,
    }, headers={"Cache-Control": "no-store"})


@app.get("/cameras/{camera_id}", include_in_schema=False)
async def camera_page(request: Request, camera_id: int):
    return templates.TemplateResponse(
        request, "camera.html", {"camera_id": camera_id,
                                  "recording_utc_offset_minutes": settings.attendance_utc_offset_minutes}
    )


@app.get("/employees", include_in_schema=False)
async def employees_page(request: Request):
    return templates.TemplateResponse(request, "employees.html", {})


@app.get("/employees/new", include_in_schema=False)
async def employee_new_page(request: Request):
    return templates.TemplateResponse(request, "employee_new.html", {})


@app.get("/employees/{employee_id}", include_in_schema=False)
async def employee_page(request: Request, employee_id: int):
    return templates.TemplateResponse(
        request, "employee_detail.html", {"employee_id": employee_id}
    )


@app.get("/recordings", include_in_schema=False)
async def recordings_page(request: Request):
    return templates.TemplateResponse(request, "recordings.html", {
        "recording_utc_offset_minutes": settings.attendance_utc_offset_minutes,
    })


@app.get("/settings", include_in_schema=False)
async def settings_page(request: Request):
    return templates.TemplateResponse(request, "settings.html", {},
                                      headers={"Cache-Control": "no-store"})


@app.get("/debug", include_in_schema=False)
async def debug_page(request: Request):
    return templates.TemplateResponse(request, "debug.html", {},
                                      headers={"Cache-Control": "no-store"})


@app.get("/presence", include_in_schema=False)
async def presence_page(request: Request):
    return templates.TemplateResponse(request, "presence.html", {})


@app.get("/global", include_in_schema=False)
async def global_persons_page(request: Request):
    return templates.TemplateResponse(request, "global_persons.html", {})


@app.get("/global/visits/{visit_id}", include_in_schema=False)
async def human_visit_page(request: Request, visit_id: UUID):
    return templates.TemplateResponse(request, "human_visit_detail.html", {
        "visit_id": str(visit_id),
        "workplace_utc_offset_minutes": settings.attendance_utc_offset_minutes,
    }, headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    # This module already owns and sanitizes the handlers. Uvicorn's default
    # dictConfig would replace them after import and bypass the filtered root.
    # CLI startup configures Uvicorn before importing this module instead.
    uvicorn.run(app, host=settings.app_host, port=settings.app_port, log_config=None)
