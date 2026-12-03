"""Prepare fallible work before persistence, then hand off live owners."""
from contextlib import ExitStack, contextmanager

from fastapi import HTTPException

from app.ai.worker import build_ai_worker, build_enroll_engine, loaded_providers
from app.services.telegram_service import TelegramNotifier

_TELEGRAM_CONNECTION = {"telegram_enabled", "telegram_bot_token", "telegram_chat_id"}
_FACE_POLICY = {"min_recognition_confidence", "live_face_min_size"}
_STORAGE_POLICY = {"recording_retention_days", "recording_max_bytes"}


class SettingsRuntime:
    def __init__(self, state, session_factory):
        self.state, self.session_factory = state, session_factory

    @contextmanager
    def prepare(self, candidate, updates):
        state = self.state
        replace_models = "ai_device" in updates
        worker = state.ai_worker
        previous = worker if replace_models else None
        successor = enroll = providers = None
        replace_telegram = not _TELEGRAM_CONNECTION.isdisjoint(updates)
        notifier = None
        with ExitStack() as staged, ExitStack() as held:
            if replace_models:
                successor, enroll, providers = self._prepare_models(candidate, staged)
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
            try:
                yield  # atomic file replacement and publication of the validated settings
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
                if state.telegram is not None:
                    state.telegram.stop()
                state.telegram = state.presence.notifier = notifier
                if notifier is not None:
                    notifier.activate()
            staged.pop_all()

    def _prepare_models(self, candidate, staged):
        state = self.state
        bundle = state.model_bundle
        try:
            enroll = build_enroll_engine(bundle, config=candidate)
            if bundle is not None and enroll is None:
                raise RuntimeError("Enrollment model unavailable")
            worker = None
            if candidate.ai_enabled:
                worker = build_ai_worker(
                    state.manager, state.presence, state.embedding_store, bundle=bundle,
                    session_factory=self.session_factory, journal=state.human_journal,
                    config=candidate, require_faces=True)
                if worker is None:
                    raise RuntimeError("Live models unavailable")
            providers = loaded_providers(detector=worker.service.detector if worker is not None else None,
                                         live=worker.service.faces if worker is not None else None,
                                         enroll=enroll)
            if candidate.ai_device == "cuda" and any(
                group and group[0] != "CUDAExecutionProvider" for group in providers.values()
            ):
                raise HTTPException(503, "OPERATOR_SETTINGS_CUDA_UNAVAILABLE")
            if worker is not None:
                staged.callback(worker.stop)
                worker.start_paused()
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(503, "OPERATOR_SETTINGS_AI_UNAVAILABLE") from None
        return worker, enroll, providers
