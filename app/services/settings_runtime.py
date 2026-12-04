"""Prepare fallible work before persistence, then hand off live owners."""
from contextlib import ExitStack, contextmanager

import numpy as np
from fastapi import HTTPException

from app.ai.face_recognition import EmbeddingStore
from app.ai.worker import build_ai_worker, build_enroll_engine, loaded_providers
from app.services.telegram_service import TelegramNotifier

_TELEGRAM_CONNECTION = {"telegram_enabled", "telegram_bot_token", "telegram_chat_id"}
_TELEGRAM_POLICY = _TELEGRAM_CONNECTION | {"telegram_notify_presence"}
_FACE_POLICY = {"min_recognition_confidence", "live_face_min_size"}
_STORAGE_POLICY = {"recording_retention_days", "recording_max_bytes"}


def _warm_models(candidate, worker, enrollment):
    detector = worker.service.detector if worker is not None else None
    live = worker.service.faces if worker is not None else None
    faces = tuple(engine for engine in (enrollment, live) if engine is not None)
    if candidate.ai_device == "cuda":
        sessions = [session for engine in faces
                    for session in (engine.detection_session, engine.recognition_session)]
        if detector is not None:
            sessions.append(detector.session)
        if not sessions or any(session.get_providers()[:1] != ["CUDAExecutionProvider"] for session in sessions):
            raise HTTPException(503, "OPERATOR_SETTINGS_CUDA_UNAVAILABLE")
        # In particular, ORT must not silently retry its first failed Run on CPU.
        for session in sessions:
            session.disable_fallback()
    if detector is None and not faces:
        return
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    if detector is not None:
        detector.detect_batch([frame] * candidate.ai_batch_size)
    if faces:
        aligned = np.zeros((112, 112, 3), dtype=np.uint8)
        for engine in faces:
            engine.detect_faces(frame)
            engine.embed_aligned([aligned])


class SettingsRuntime:
    def __init__(self, state, session_factory):
        self.state, self.session_factory = state, session_factory

    @contextmanager
    def prepare(self, candidate, updates):
        state = self.state
        replace_models = "ai_device" in updates
        worker = state.ai_worker
        previous = worker if replace_models else None
        successor = enroll = providers = gallery = None
        replace_telegram = not _TELEGRAM_POLICY.isdisjoint(updates)
        notifier = None
        with ExitStack() as staged, ExitStack() as held:
            if replace_models:
                successor, enroll, providers, gallery = self._prepare_models(candidate, staged)
                if not state.enrollment_lock.acquire(timeout=2):
                    raise HTTPException(503, "OPERATOR_SETTINGS_AI_BUSY")
                held.callback(state.enrollment_lock.release)
            if replace_telegram and candidate.telegram_enabled and candidate.telegram_bot_token.strip():
                try:
                    notifier = TelegramNotifier(candidate.telegram_bot_token, candidate.telegram_chat_id)
                    staged.callback(notifier.stop)
                    notifier.start(paused=True)
                except Exception:
                    raise HTTPException(503, "OPERATOR_SETTINGS_TELEGRAM_UNAVAILABLE") from None

            refresh_faces = not _FACE_POLICY.isdisjoint(updates)
            at_boundary = worker is not None and (
                replace_models or refresh_faces or "ai_fps" in updates or "journal_image_keep_days" in updates)
            if at_boundary and not worker.batch_boundary.acquire(timeout=2):
                raise HTTPException(503, "OPERATOR_SETTINGS_AI_BUSY")
            collection = getattr(state, "face_collection", None)
            try:
                # The caller enters this only for the in-memory publication,
                # after persisting the file; the batch boundary stays closed.
                yield collection.capture_policy_guard() if refresh_faces and collection is not None else None
                if "journal_image_keep_days" in updates:
                    state.human_journal.configure_image_retention(candidate.journal_image_keep_days)
                if at_boundary:
                    if replace_models:
                        worker.retire_at_boundary()
                    else:
                        if refresh_faces:
                            worker.service.configure_live_faces(
                                candidate.min_recognition_confidence, candidate.live_face_min_size)
                        if "ai_fps" in updates:
                            worker.rebase_default_fps()
            finally:
                if at_boundary:
                    worker.batch_boundary.release()

            if replace_models:
                if previous is not None:
                    previous.join()
                state.face_engine = enroll
                if gallery is not state.embedding_store:
                    state.embedding_store = gallery
                    state.gallery_migration = None
                if state.setup_transfer is not None:
                    state.setup_transfer.face_engine = enroll
                state.ai_worker = successor
                state.detection_state = successor.state if successor is not None else None
                state.ai_providers = providers
                state.ai_startup_error = None
                if successor is not None:
                    successor.activate(previous)
            if state.recordings is not None and not _STORAGE_POLICY.isdisjoint(updates):
                state.recordings.storage.configure_limits(candidate.recording_retention_days, candidate.recording_max_bytes)
            if replace_telegram:
                old_chat = state.telegram.stop() if state.telegram is not None else ""
                state.presence.configure_notifications(notifier, candidate.telegram_notify_presence)
                state.telegram = notifier
                if notifier is not None:
                    inherited_chat = old_chat if _TELEGRAM_CONNECTION.isdisjoint(updates) else ""
                    notifier.activate(inherited_chat=inherited_chat)
            staged.pop_all()

    def _prepare_models(self, candidate, staged):
        state = self.state
        bundle = state.model_bundle
        gallery = state.embedding_store
        face_bytes = {}

        def verified_source(component):
            if component == "person":
                return bundle.verified_bytes(component)
            # The two face owners must open exactly the same authenticated bytes.
            if component not in face_bytes:
                face_bytes[component] = bundle.verified_bytes(component)
            return face_bytes[component]

        try:
            enroll = build_enroll_engine(bundle, config=candidate, model_source=verified_source)
            if bundle is not None and (enroll is None or enroll.model_id != bundle.face_model_id):
                raise RuntimeError("Enrollment model unavailable")
            if enroll is not None and (gallery is None or gallery.model_id != enroll.model_id):
                gallery = EmbeddingStore(enroll.model_id)
                try:
                    with self.session_factory() as db:
                        gallery.refresh(db, require_compatible=True)
                except Exception:
                    raise HTTPException(503, "OPERATOR_SETTINGS_GALLERY_UNAVAILABLE") from None
            worker = None
            if candidate.ai_enabled:
                worker = build_ai_worker(
                    state.manager, state.presence, gallery, bundle=bundle,
                    session_factory=self.session_factory, journal=state.human_journal,
                    config=candidate, require_faces=True, model_source=verified_source)
                if worker is None or worker.service.faces.model_id != enroll.model_id:
                    raise RuntimeError("Live models unavailable")
                if candidate.face_collection_enabled:
                    worker.collection_provider = lambda: state.face_collection
            face_bytes.clear()
            _warm_models(candidate, worker, enroll)
            providers = loaded_providers(detector=worker.service.detector if worker is not None else None,
                                         live=worker.service.faces if worker is not None else None,
                                         enroll=enroll)
            if worker is not None:
                staged.callback(worker.stop)
                worker.start_paused()
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(503, "OPERATOR_SETTINGS_AI_UNAVAILABLE") from None
        return worker, enroll, providers, gallery
