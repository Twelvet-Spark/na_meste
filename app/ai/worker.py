"""Single inference owner: recognition → doorway → presence → optional Re-ID.

Only this thread mutates local trajectories and track identities. Presence and door
crossings go to the in-memory PresenceRecorder; the flusher thread owns the database.
Reader publication remains the transaction-captured CameraSource interface.
"""
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy.exc import SQLAlchemyError

from app.ai.doorway import DoorwayCalibration, DoorwayDetector
from app.ai.employee_appearance import LEARN_FACE_SECONDS, REID_VOTES, EmployeeAppearanceGallery
from app.ai.face_detector import FaceEngine
from app.ai.face_probe import DIRECTORY as FACE_PROBE_DIRECTORY, FaceProbe
from app.ai.face_recognition import EmbeddingStore
from app.ai.recognition_learning import LearningSnapshot, match_body
from app.ai.model_bundle import ModelBundle
from app.ai.providers import provider_label, resolve_providers, setup_cuda_dlls
from app.ai.recognition_service import RecognitionInput, RecognitionService
from app.ai.global_tracker import EmbeddingItem
from app.ai.scheduler import DeadlineScheduler
from app.ai.inference_metrics import InferenceMetrics
from app.attendance_types import milliseconds
from app.config import BASE_DIR, settings
from app.database.database import publication_guard, read_snapshot
from app.database.models import (
    AttendanceCamera, AttendanceRuntime, Camera, CameraProfile, RecognitionLearningRuntime,
)
from app.rtsp.manager import ReaderManager
from app.rtsp.reader import CameraStatus
from app.time_utils import local_date, utcnow

logger = logging.getLogger("app.ai.worker")


class DetectionState:
    """Потокобезопасные последние результаты детекции по камерам (для API/UI)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._data: dict[int, dict] = {}
        self._published_at: dict[int, float] = {}

    def update(self, camera_id: int, detections, *, packet=None, generation=None, configuration=None,
               identities: dict[int, tuple[int, str, str | None]] | None = None,
               person_detections=(), learning_revision=None) -> None:
        identities = identities or {}
        tracks = []
        for d in detections:
            employee_id, source, name = identities.get(d.track_id, (d.employee_id, None, d.employee_name))
            tracks.append({
                "track_id": d.track_id,
                "employee_id": employee_id,
                "employee_name": name,
                "identity_source": source or None,
                "confidence": d.confidence,
                "person_score": float(d.person_score) if np.isfinite(d.person_score) and 0 <= d.person_score <= 1 else None,
                "face_similarity": (float(d.confidence) if d.employee_id is not None and d.employee_id == employee_id
                                    and np.isfinite(d.confidence) and 0 <= d.confidence <= 1 else None),
                "bbox": list(d.bbox),
                "state": d.state,
                "global_id": d.global_id,
                "identity_reason_codes": list(d.identity_reason_codes),
                "visit_id": d.visit_id,
            })
        if packet is not None:
            represented = {tuple(track["bbox"]) for track in tracks}
            for bbox, score in person_detections:
                # Display current strong detections even when association is
                # tentative/ambiguous. These never enter presence or the gallery.
                if not np.isfinite(score) or score < settings.tracker_new_track_threshold:
                    continue
                normalized = tuple(bbox)
                if normalized in represented:
                    continue
                tracks.append(dict(
                    track_id=None, bbox=normalized, state="detecting",
                    employee_id=None, employee_name=None, identity_source=None,
                    confidence=0., person_score=float(score), face_similarity=None,
                    global_id=None, visit_id=None, identity_reason_codes=["ASSOCIATION_UNCONFIRMED"],
                ))
        with self._lock:
            self._published_at[camera_id] = time.monotonic()
            self._data[camera_id] = {
                "camera_id": camera_id,
                "updated_at": time.time(),
                "source_revision": packet.source_revision if packet is not None else None,
                "stream_id": packet.stream_id if packet is not None else None,
                "frame_seq": packet.seq if packet is not None else None,
                "tracking_generation": generation,
                "frame_width": int(packet.frame.shape[1]) if packet is not None else None,
                "frame_height": int(packet.frame.shape[0]) if packet is not None else None,
                "gallery_revision": configuration.gallery_revision if configuration is not None else None,
                "calibration_revision": configuration.calibration_revision if configuration is not None else None,
                "learning_revision": learning_revision,
                "observed_at": ((packet.received_at.replace(tzinfo=timezone.utc)
                                 if packet.received_at.tzinfo is None else packet.received_at)
                                .astimezone(timezone.utc).isoformat()) if packet is not None else None,
                "tracks": tracks,
                "people_count": len(tracks),
                "known_count": sum(1 for t in tracks if t["employee_id"]),
                "unknown_count": sum(1 for t in tracks if not t["employee_id"]),
            }

    def camera(self, camera_id: int) -> Optional[dict]:
        with self._lock:
            data = self._data.get(camera_id)
            if data is None:
                return None
            return {**data, "age_ms": max(0., (time.monotonic() - self._published_at[camera_id]) * 1000.)}

    def counts(self, camera_id: int) -> tuple[int, int, int]:
        with self._lock:
            item = self._data.get(camera_id)
            if not item:
                return 0, 0, 0
            return item["people_count"], item["known_count"], item["unknown_count"]

    def acknowledge(self, ack, *, global_id=None) -> None:
        with self._lock:
            current = self._data.get(ack.camera_id)
            if (current is None or current["tracking_generation"] != ack.tracking_generation
                    or current["source_revision"] != ack.source_revision
                    or current["stream_id"] != ack.stream_id):
                return
            tracks = [dict(track) for track in current["tracks"]]
            for track in tracks:
                if track["track_id"] == ack.track_id:
                    track["visit_id"] = ack.visit_id
                    if global_id is not None:
                        track["global_id"] = global_id
            self._data[ack.camera_id] = {**current, "tracks": tracks}

    def drop_camera(self, camera_id: int) -> None:
        with self._lock:
            self._data.pop(camera_id, None)
            self._published_at.pop(camera_id, None)


@dataclass(frozen=True, slots=True)
class _CameraConfiguration:
    source_revision: int
    calibration_revision: int
    enabled: bool
    attendance: bool
    role: str | None
    calibration: DoorwayCalibration | None
    gallery_revision: int
    ai_enabled: bool
    # Changing the AI rate must neither reset a camera nor discard in-flight frames.
    ai_fps: float | None = field(default=None, compare=False)
    # Toggling time tracking must not reset a camera either.
    time_tracking: bool = field(default=False, compare=False)
    # Revision coherence token of the durable BODY-learning runtime (-1: runtime row missing). It
    # must neither reset a camera nor change source equality: BODY feedback never resets tracks.
    learning_revision: int = field(default=0, compare=False)


@dataclass(slots=True)
class _VisitBinding:
    visit_id: str
    last_mono: float
    committed: bool = False
    last_appearance: float = float("-inf")


@dataclass(frozen=True, slots=True)
class _AppearanceWork:
    visit_id: str
    camera_id: int
    tracking_generation: str
    track_id: int
    source_revision: int
    stream_id: str
    seq: int
    received_at: datetime
    received_mono: float
    bbox: tuple
    aspect: float
    crop_quality: float
    employee_id: int | None
    learn_employee_id: int | None
    config: _CameraConfiguration
    epoch: int
    gallery_revision: int | None
    reader_token: int
    crop: np.ndarray
    # Durable learning revision the BODY snapshot had when queued; None while body naming was unavailable.
    learning_revision: int | None = None


@dataclass(slots=True)
class _TrackIdentity:
    """Employee a local track is known as: sticky face identity, else a same-day appearance match."""
    employee_id: int | None = None
    source: str | None = None  # "FACE" | "REID"
    last_face_mono: float | None = None
    last_face_day: date | None = None
    reid_candidate: int | None = None
    reid_votes: int = 0
    reid_day: date | None = None
    learning_revision: int | None = None  # durable revision a REID identity was admitted under

    def clear(self) -> None:
        self.employee_id = self.source = self.last_face_mono = self.reid_candidate = None
        self.reid_votes = 0
        self.last_face_day = self.reid_day = None
        self.learning_revision = None

    def roll_day(self, day: date) -> None:
        if self.last_face_day != day:
            self.last_face_mono = None
        if self.reid_day != day:
            if self.source == "REID":
                self.clear()
            self.reid_candidate, self.reid_votes, self.reid_day = None, 0, day


_GALLERY_LOST = frozenset({"GALLERY_CHANGED", "GALLERY_UNAVAILABLE"})


def loaded_providers(*, detector=None, live=None, enroll=None, reid=None, scene=None, scene_detector=None):
    """Actual resident sessions only; optional CPU scene work is separate."""
    result = {key: list(model.session.get_providers()) if model is not None else []
              for key, model in (("person_detection", detector), ("reid", reid))}
    for prefix, face in (("live_face", live), ("enroll_face", enroll)):
        providers = face.providers() if face is not None else {}
        for kind in ("detection", "recognition"):
            result[f"{prefix}_{kind}"] = list(providers.get(kind, ()))
    providers = scene.providers() if scene is not None else {}
    for kind in ("encoder", "decoder"):
        result[f"scene_{kind}"] = list(providers.get(kind, ()))
    result["scene_detector"] = list(scene_detector.session.get_providers()) if scene_detector is not None else []
    return result


class AIWorker(threading.Thread):
    def __init__(self, manager, service, presence, detection_state, global_manager=None,
                 *, doorway=None, journal=None, reid=None, appearance_gallery=None, learning_store=None):
        super().__init__(name="ai-worker", daemon=True)
        self.manager, self.service, self.presence = manager, service, presence
        self.state, self.global_manager = detection_state, global_manager
        self.journal, self.reid = journal, reid
        self.appearance_gallery = appearance_gallery
        self._journal_generations = {}
        self._visit_bindings = OrderedDict()
        self._identities = OrderedDict()
        self._appearance_pending = OrderedDict()
        self.doorway = doorway if doorway is not None else DoorwayDetector()
        self._stop_event = threading.Event()
        self._last_seq, self._last_received = {}, {}
        self._streams, self._configurations = {}, {}
        self._reset_epochs, self._retry_after = {}, {}
        self._gallery_revision = service.store.revision if service.store is not None else None
        self.scheduler = DeadlineScheduler(settings.ai_batch_size)
        self.metrics = InferenceMetrics()
        self._face_probe: FaceProbe | None = None
        self._appearance_retry_at = 0.
        self._appearance_cursor = -1
        self._appearance_seconds_per_crop = None
        self.model_ids = {}
        self._runnable_ids = set()
        # Durable supervised BODY evidence. Omitted (legacy/fixtures): face-derived-only matching.
        # The attribute may be assigned before the thread starts. `_learning` is the one snapshot
        # this worker has adopted; it is compared with the durable revision at every consumer.
        self.learning_store = learning_store
        self._learning: LearningSnapshot | None = None
        self._learning_retry_at = float("-inf")

    def stop(self, timeout=None):
        self._stop_event.set()
        if self.ident is not None:
            # The producer must stop before its durable consumers drain.
            self.join()
        else:
            self.flush("SHUTDOWN")

    def run(self):
        logger.info("AI worker started")
        try:
            if self.reid is not None:
                # CUDA initializes kernels per calling thread. Warm this owner,
                # not the constructing thread, before measuring live budgets.
                from app.ai.reid import INPUT_H, INPUT_W
                try:
                    self.reid.embed([np.full((INPUT_H, INPUT_W, 3), 127, dtype=np.uint8)])
                except Exception:
                    logger.exception("Optional appearance warmup unavailable")
            while not self._stop_event.is_set():
                if not self.step():
                    self._stop_event.wait(self._idle_delay(time.monotonic()))
        finally:
            self.flush("SHUTDOWN")
            logger.info("AI worker stopped")

    def _idle_delay(self, now):
        # Period waiting is not a historical frame queue. Offline/duplicate slots
        # cannot force a tight loop, and a pending retry has its own wake deadline.
        maximum = (settings.ai_batch_wait_ms / 1000. or .01) if self._runnable_ids else .01
        delay = self.scheduler.delay(now, maximum, camera_ids=self._runnable_ids)
        retries = [deadline - now for deadline in self._retry_after.values() if deadline > now]
        if retries:
            delay = min(delay, min(retries))
        return delay if delay > 0 else .001


    def _record_crossings(self, crossings, configurations=None):
        """Fence admission against TIME_OFF commits, including delayed doorway expirations."""
        if not crossings:
            return
        with publication_guard(self.presence.engine):
            current = self._read_configurations() if configurations is None else configurations
            self._fence_learning_identities(current)
            for crossing in crossings:
                if crossing.direction not in ("ENTRY", "EXIT"):
                    continue
                camera_id, stream, generation, track = crossing.track_key
                config = current.get(camera_id)
                if config is None or not config.time_tracking:
                    continue
                employee_id = crossing.confirmed_employee_id
                if employee_id is None:
                    identity = self._identities.get((camera_id, generation, track))
                    if identity is not None and identity.source == "REID" and self.learning_store is not None:
                        # Supervised BODY evidence admits a crossing only in its own current epoch and day.
                        current_body = (self._journal_generations.get(camera_id) == generation
                                        and self._reid_current(identity)
                                        and identity.reid_day == local_date(milliseconds(crossing.occurred_at)))
                        employee_id = identity.employee_id if current_body else None
                    else:
                        employee_id = identity.employee_id if identity is not None else None
                if employee_id is None:
                    continue
                self.presence.record_crossing(
                    source_key=f"camera:{camera_id}:{stream}:{generation}:{track}:{crossing.crossing_index}",
                    camera_id=camera_id, employee_id=employee_id, direction=crossing.direction,
                    occurred_at=crossing.occurred_at)

    def _invalidate_appearance(self):
        if self.appearance_gallery is not None:
            self.appearance_gallery.clear()
        self._appearance_pending.clear()

    @staticmethod
    def _durable_token(configurations):
        for config in configurations.values():
            return config.learning_revision, config.gallery_revision
        return None

    def _clear_reid(self):
        """Drop BODY evidence only: queued crops, votes and REID names. FACE identities, camera
        generations, journal visits and trackers are untouched. Caller holds the publication guard."""
        self._appearance_pending.clear()
        for identity in self._identities.values():
            if identity.source == "REID":
                identity.clear()
            identity.reid_candidate, identity.reid_votes = None, 0

    def _fence_learning_identities(self, configurations):
        """Disable BODY naming the instant the durable revision differs from the adopted snapshot.

        Must run under the publication guard with configurations read in that same guard, before
        any consumer of cached REID names. Never refreshes (no database read under the guard)."""
        snapshot = self._learning
        if self.learning_store is None or snapshot is None:
            return  # body naming is already disabled: no REID identity or vote can exist
        token = self._durable_token(configurations)
        model_id = getattr(self.reid, "model_id", None)
        if (token is not None and model_id is not None and snapshot.body_model_id == model_id
                and token == (snapshot.revision, snapshot.gallery_revision) and token[0] >= 0):
            return
        self._learning = None
        self._clear_reid()

    def _refresh_learning(self, configurations):
        """Adopt the store's snapshot once it equals the durable revisions; retry on a slow cadence."""
        store = self.learning_store
        token = self._durable_token(configurations)
        if store is None or token is None or token[0] < 0:
            return
        snapshot = self._learning
        if snapshot is not None and token == (snapshot.revision, snapshot.gallery_revision):
            return
        model_id = getattr(self.reid, "model_id", None)
        if self.reid is None or model_id is None or store.body_model_id != model_id:
            return

        def acceptable(candidate):
            return (candidate.loaded and candidate.body_model_id == model_id
                    and (candidate.revision, candidate.gallery_revision) == token)

        candidate = store.snapshot()
        if not acceptable(candidate):
            now = time.monotonic()
            if now < self._learning_retry_at:
                return
            try:
                candidate = store.refresh()
            except Exception:
                self._learning_retry_at = now + 1.
                logger.exception("Learned appearance unavailable")
                return
            if not acceptable(candidate):
                # A commit raced this read; the next cycle re-reads the durable revision.
                self._learning_retry_at = now + .25
                return
        with publication_guard(self.presence.engine):
            self._learning = candidate
            self._clear_reid()

    def _reid_current(self, identity):
        snapshot = self._learning
        return (snapshot is not None and identity.learning_revision == snapshot.revision
                and identity.employee_id in snapshot.names)

    def _learning_work_current(self, work, configurations):
        if self.learning_store is None:
            return True
        snapshot = self._learning
        if work.learning_revision is None:
            return snapshot is None  # face teaching only, while body naming is unavailable
        token = self._durable_token(configurations)
        return (snapshot is not None and work.learning_revision == snapshot.revision
                and token == (snapshot.revision, snapshot.gallery_revision))

    def _queued_learning_revision(self):
        return self._learning.revision if self.learning_store is not None and self._learning is not None else None

    def _published_learning_revision(self, config):
        return config.learning_revision if self.learning_store is not None and config.learning_revision >= 0 else None

    def flush(self, reason):
        for camera_id in list(self._configurations):
            self._reset_camera(camera_id, reason)
        self._record_crossings(self.doorway.expire(time.monotonic()))

    def inference_snapshot(self):
        result = self.metrics.snapshots(time.monotonic())
        for camera_id, metric in result.items():
            reader = self.manager.get(camera_id)
            metric["decoder_mode"] = getattr(reader, "decoder_mode", None)
            metric["model_ids"] = dict(self.model_ids)
            metric["providers"] = loaded_providers(
                detector=self.service.detector, live=self.service.faces,
                reid=self.reid)
        return result

    def _is_current(self, camera_id, packet, config, reader, epoch, gallery_revision, configurations):
        current_reader = self.manager.get(camera_id)
        latest = current_reader.buffer.latest() if current_reader is not None else None
        return (
            not self._stop_event.is_set()
            and configurations.get(camera_id) == config and config.enabled
            and self._reset_epochs.get(camera_id, 0) == epoch
            and (self.service.store.revision if self.service.store is not None else None) == gallery_revision
            and current_reader is reader and reader.is_alive()
            and reader.status() is CameraStatus.ONLINE
            and reader.source_revision == config.source_revision
            and latest is not None and latest.stream_id == packet.stream_id
            and latest.source_revision == packet.source_revision == config.source_revision
        )

    def step(self):
        now = time.monotonic()
        if self._face_probe is not None:
            self._face_probe.tick(now)
        for key, binding in tuple(self._visit_bindings.items()):
            if now - binding.last_mono > settings.track_lost_timeout + 5.:
                self._visit_bindings.pop(key)
                self._appearance_pending.pop(binding.visit_id, None)
        revision = self.service.store.revision if self.service.store is not None else None
        if revision != self._gallery_revision:
            self._invalidate_appearance()
            for camera_id in list(self._configurations):
                self._reset_camera(camera_id, "GALLERY_CHANGED")
            self._gallery_revision = revision
        try:
            packets = self._collect_frames()
            selected = self.scheduler.select(
                (item[0] for item in packets), time.monotonic(),
                attendance_ids=(camera_id for camera_id, _packet, config in packets if config.attendance))
            # Configuration is re-read at admission, not inferred from cached readers.
            configurations = self._read_configurations() if selected or self.journal is not None else {}
            if self.journal is not None:
                with publication_guard(self.presence.engine):
                    configurations = self._read_configurations()
                    self._drain_journal(configurations)
        except SQLAlchemyError:
            logger.exception("Attendance camera configuration unavailable")
            for camera_id in list(self._configurations):
                self._reset_camera(camera_id, "CONFIGURATION_UNAVAILABLE")
            self._record_crossings(self.doorway.expire(now))
            return False
        self._refresh_learning(configurations)
        candidates = {camera_id: config for camera_id, _packet, config in packets}
        if selected and configurations:
            self.service.set_expected_gallery_revision(next(iter(configurations.values())).gallery_revision)
            self.service.refresh_gallery(self.presence.engine, now=now)
            revision = self.service.store.revision if self.service.store is not None else None
            if revision != self._gallery_revision:
                self._invalidate_appearance()
                for camera_id in list(self._configurations):
                    self._reset_camera(camera_id, "GALLERY_CHANGED")
                self._gallery_revision = revision
        submissions = []
        for camera_id in selected:
            config = candidates[camera_id]
            reader = self.manager.get(camera_id)
            # Refresh the latest slot immediately before the native batch call.
            packet = reader.buffer.latest() if reader is not None else None
            if packet is None or packet.seq <= self._last_seq.get(camera_id, 0):
                continue
            if self._streams.get(camera_id) != (packet.stream_id, packet.source_revision):
                self._reset_camera(camera_id, "STREAM_RESET")
                self._streams[camera_id] = (packet.stream_id, packet.source_revision)
                self.metrics.configure(camera_id, self._fps(config), time.monotonic())
            epoch = self._reset_epochs.get(camera_id, 0)
            if not self._is_current(camera_id, packet, config, reader, epoch, revision, configurations):
                self._reset_camera(camera_id, "SOURCE_CHANGED")
                continue
            if config.attendance and time.monotonic() - packet.received_mono > settings.attendance_frame_max_age:
                self._reset_camera(camera_id, "FRAME_GAP")
                continue
            submissions.append((camera_id, packet, config, reader, epoch))
            self.metrics.pending(camera_id, packet.received_mono)
            self.metrics.admit_packet(camera_id, packet, reader_token=id(reader))
        if not submissions:
            self._process_appearance()
            self._record_crossings(self.doorway.expire(time.monotonic()))
            self.metrics.snapshots(time.monotonic())
            return False
        started = time.monotonic()
        try:
            outcomes = self.service.process_batch([
                RecognitionInput(camera_id, packet, config.attendance)
                for camera_id, packet, config, _reader, _epoch in submissions])
            if len(outcomes) != len(submissions):
                raise ValueError("Recognition batch omitted a camera")
            completed = time.monotonic()
            self._publish_outcomes(submissions, outcomes, revision, started, completed)
        except Exception:
            logger.exception("Inference batch unavailable")
            completed = time.monotonic()
            for camera_id, packet, config, _reader, _epoch in submissions:
                window = self._face_probe.window_for(camera_id) if self._face_probe is not None else None
                if window is not None:
                    window.frames += 1
                    window.unavailable_frames += 1
                self._reset_camera(camera_id, "AI_UNAVAILABLE")
                self._retry_after[camera_id] = completed + 1.
                fps = self._fps(config)
                skipped = self.scheduler.advance(camera_id, fps, completed)
                self.metrics.configure(camera_id, fps, completed)
                self.metrics.complete(camera_id, packet.received_mono, completed,
                                      skipped=skipped, error_code="AI_UNAVAILABLE", started_mono=started)
                self.state.update(camera_id, [], packet=packet)
            self._record_crossings(self.doorway.expire(completed))
            self.metrics.snapshots(completed)
            return True
        # Service coalesced ordinary-camera crops even in attendance-only batches.
        # One due native chunk, only after all completed crossings are enqueued.
        self._process_appearance()
        self._record_crossings(self.doorway.expire(time.monotonic()))
        self.metrics.snapshots(time.monotonic())
        return True

    def _publish_outcomes(self, submissions, outcomes, revision, started, completed):
        with publication_guard(self.presence.engine):
            configurations = self._read_configurations()
            self._fence_learning_identities(configurations)
            self._drain_journal(configurations)
            for submission, outcome in zip(submissions, outcomes):
                camera_id, packet, config, reader, epoch = submission
                fps = self._fps(config)
                skipped = self.scheduler.advance(camera_id, fps, completed)
                if not self._is_current(camera_id, packet, config, reader, epoch, revision, configurations):
                    self._reset_camera(camera_id, "SOURCE_CHANGED")
                    continue
                # The flag is deliberately excluded from trajectory-reset equality,
                # but publication must use the switch that is committed now.
                config = configurations[camera_id]
                self._configurations[camera_id] = config
                self._last_seq[camera_id] = packet.seq
                self._last_received[camera_id] = packet.received_mono
                self._observe_journal(camera_id, packet, outcome)
                identities = self._observe_presence(camera_id, packet, outcome, config)
                if config.calibration is not None:
                    self._record_crossings(
                        self.doorway.process(packet, camera_id, outcome, config.calibration), configurations)
                self.state.update(camera_id, outcome.detections, packet=packet,
                                  generation=outcome.tracking_generation, configuration=config,
                                  identities=identities,
                                  person_detections=zip(outcome.person_regions, outcome.person_scores),
                                  learning_revision=self._published_learning_revision(config))
                self._queue_appearance(submission, outcome, revision)
                finished = time.monotonic()
                self.metrics.complete(camera_id, packet.received_mono, finished, skipped=skipped,
                                      face_deferred=outcome.face_deferred, started_mono=started,
                                      stage_times_ms=outcome.stage_times_ms)
                if self._face_probe is not None:
                    window = self._face_probe.window_for(camera_id)
                    if window is not None:
                        threshold = (settings.attendance_face_threshold if config.attendance
                                     else self.service.min_confidence)
                        window.observe(outcome, threshold)

    def _observe_journal(self, camera_id, packet, outcome):
        if self.journal is None:
            return
        started = time.monotonic()
        generation = outcome.tracking_generation
        self._journal_generations[camera_id] = generation
        admissions = self.journal.observe(camera_id, packet, outcome)
        for admission in admissions:
            key = (camera_id, generation, admission.track_id)
            if admission.status == "REJECTED":
                previous = self._visit_bindings.pop(key, None)
                if previous is not None:
                    self._appearance_pending.pop(previous.visit_id, None)
                continue
            binding = self._visit_bindings.get(key)
            if binding is None:
                if len(self._visit_bindings) >= 4096:
                    _old_key, old = self._visit_bindings.popitem(last=False)
                    self._appearance_pending.pop(old.visit_id, None)
                binding = _VisitBinding(admission.visit_id, packet.received_mono)
                self._visit_bindings[key] = binding
            binding.last_mono = packet.received_mono
            self._visit_bindings.move_to_end(key)
        for transition in outcome.track_lifecycle:
            if transition.state == "EXPIRED":
                previous = self._visit_bindings.pop((camera_id, generation, transition.track_id), None)
                if previous is not None:
                    self._appearance_pending.pop(previous.visit_id, None)
        for person in outcome.observed_tracks:
            binding = self._visit_bindings.get((camera_id, generation, person.track_id))
            if binding is not None and binding.committed:
                person.visit_id = binding.visit_id
                if self.global_manager is not None:
                    person.global_id = self.global_manager.global_id_for(binding.visit_id)
        self.metrics.record_stage(camera_id, "journal", (time.monotonic() - started) * 1000.)

    def _observe_presence(self, camera_id, packet, outcome, config):
        """Update sticky track identities and report presence; returns the overlay identity map."""
        generation = outcome.tracking_generation
        day = local_date(milliseconds(packet.received_at))
        for transition in outcome.track_lifecycle:
            key = (camera_id, generation, transition.track_id)
            if transition.state == "EXPIRED":
                self._identities.pop(key, None)
            elif transition.state == "AMBIGUOUS":
                identity = self._identities.get(key)
                if identity is not None:
                    identity.clear()
        known = {}
        body = self.learning_store is not None
        observed = {person.track_id for person in outcome.observed_tracks}
        if body:
            # An authoritative FACE employee supersedes a same-camera REID holder of that employee
            # on any other track, before any overlay or attendance, whatever the iteration order.
            authoritative: dict[int, set] = {}
            for person in outcome.detections:
                if (person.employee_id is not None and not person.association_uncertain
                        and _GALLERY_LOST.isdisjoint(person.identity_reason_codes)):
                    authoritative.setdefault(person.employee_id, set()).add(person.track_id)
            for other_key, other in self._identities.items():
                faces = authoritative.get(other.employee_id)
                if (faces is not None and other_key[0] == camera_id and other.source == "REID"
                        and not (other_key[1] == generation and other_key[2] in faces)):
                    other.clear()
        for person in outcome.detections:
            key = (camera_id, generation, person.track_id)
            identity = self._identities.get(key)
            if identity is None:
                if len(self._identities) >= 4096:
                    self._identities.popitem(last=False)
                identity = self._identities[key] = _TrackIdentity()
            else:
                self._identities.move_to_end(key)
            identity.roll_day(day)
            if identity.source == "REID" and body and not self._reid_current(identity):
                identity.clear()
            lost = not _GALLERY_LOST.isdisjoint(person.identity_reason_codes)
            if person.association_uncertain or (lost and not body):
                identity.clear()
            else:
                if person.employee_id is not None and not lost:
                    if identity.employee_id != person.employee_id or identity.source != "FACE":
                        if identity.employee_id != person.employee_id:
                            identity.last_face_mono = None
                        identity.employee_id, identity.source = person.employee_id, "FACE"
                        identity.reid_candidate, identity.reid_votes = None, 0
                    evidence = person.fresh_face_evidence
                    if (evidence is not None and not evidence.reason_codes and evidence.frame_seq == packet.seq
                            and evidence.confirmed_employee_id == person.employee_id):
                        identity.last_face_mono = packet.received_mono
                        identity.last_face_day = day
                elif lost and identity.source == "FACE":
                    # Face-store loss drops FACE only; unconfirmed BODY votes and REID names persist.
                    identity.employee_id = identity.source = identity.last_face_mono = None
                    identity.last_face_day = None
                if (identity.employee_id is not None and config.time_tracking
                        and (identity.source != "REID" or not body or person.track_id in observed)):
                    self.presence.observe(camera_id, identity.employee_id, identity.source, packet.received_at)
            if identity.employee_id is not None:
                if identity.source == "REID" and body:
                    name = self._learning.names.get(identity.employee_id)
                else:
                    name = (person.employee_name if person.employee_id == identity.employee_id
                            else self.service.store.employee_name(identity.employee_id)
                            if self.service.store is not None else None)
                known[person.track_id] = (identity.employee_id, identity.source, name)
        return known

    def _drain_journal(self, configurations):
        if self.journal is None:
            return
        for ack in self.journal.drain_acknowledgements():
            if ack.kind == "RESET_REQUIRED":
                if self._journal_generations.get(ack.camera_id) == ack.tracking_generation:
                    self._reset_camera(ack.camera_id, "JOURNAL_GAP")
                continue
            config = configurations.get(ack.camera_id)
            if (config is None or not config.enabled
                    or config != self._configurations.get(ack.camera_id)
                    or config.source_revision != ack.source_revision
                    or self._journal_generations.get(ack.camera_id) != ack.tracking_generation
                    or self._streams.get(ack.camera_id) != (ack.stream_id, ack.source_revision)):
                continue
            reader = self.manager.get(ack.camera_id)
            latest = reader.buffer.latest() if reader is not None else None
            if (latest is None or not reader.is_alive() or reader.status() is not CameraStatus.ONLINE
                    or latest.stream_id != ack.stream_id or latest.source_revision != ack.source_revision):
                continue
            binding = self._visit_bindings.get((ack.camera_id, ack.tracking_generation, ack.track_id))
            if binding is None or binding.visit_id != ack.visit_id:
                continue
            if ack.kind == "COMMITTED":
                binding.committed = True
                self.state.acknowledge(ack)
            elif ack.kind == "LINK_COMMITTED" and self.global_manager is not None:
                self.global_manager.acknowledge(ack)
                global_id = self.global_manager.global_id_for(ack.visit_id)
                if global_id is not None and binding.committed:
                    self.state.acknowledge(ack, global_id=global_id)

    def _queue_appearance(self, submission, outcome, revision):
        if self.reid is None or self.journal is None or (
                self.global_manager is None and self.appearance_gallery is None and self.learning_store is None):
            return
        camera_id, packet, config, reader, epoch = submission
        day = local_date(milliseconds(packet.received_at))
        height, width = packet.frame.shape[:2]
        counts = {}
        for pending in self._appearance_pending.values():
            counts[pending.camera_id] = counts.get(pending.camera_id, 0) + 1
        for person in outcome.observed_tracks:
            binding = self._visit_bindings.get((camera_id, outcome.tracking_generation, person.track_id))
            if (binding is None or person.association_uncertain
                    or packet.received_mono - binding.last_appearance < settings.reid_embedding_interval):
                continue
            x1, y1, x2, y2 = person.bbox
            left, top = max(0, int(x1 * width)), max(0, int(y1 * height))
            right, bottom = min(width, int(x2 * width)), min(height, int(y2 * height))
            if bottom - top < 48 or right <= left:
                continue
            if binding.visit_id not in self._appearance_pending and len(self._appearance_pending) >= 128:
                # Reserve representation for a new camera by displacing only
                # surplus work from a crowded one, never another quiet camera.
                crowded = max(counts, key=counts.get)
                if counts.get(camera_id, 0) or counts[crowded] <= 1:
                    self.metrics.defer_reid(camera_id)
                    continue
                victim = next(key for key in reversed(self._appearance_pending)
                              if self._appearance_pending[key].camera_id == crowded)
                self._appearance_pending.pop(victim)
                counts[crowded] -= 1
                self.metrics.defer_reid(crowded)
            crop = packet.frame[top:bottom, left:right]
            # Own only a 96 KiB crop, never a view retaining a native frame.
            resized = Image.fromarray(crop[:, :, ::-1]).resize((128, 256), Image.Resampling.BILINEAR)
            resized = np.array(np.asarray(resized)[:, :, ::-1], copy=True)
            evidence = person.fresh_face_evidence
            employee_id = (person.employee_id if evidence is not None and not evidence.reason_codes
                           and evidence.frame_seq == packet.seq
                           and evidence.confirmed_employee_id == person.employee_id
                           and evidence.store_revision == config.gallery_revision
                           else None)
            identity = self._identities.get((camera_id, outcome.tracking_generation, person.track_id))
            learn_employee_id = (
                identity.employee_id if identity is not None and identity.source == "FACE"
                and identity.last_face_mono is not None
                and identity.last_face_day == day
                and packet.received_mono - identity.last_face_mono <= LEARN_FACE_SECONDS else None)
            work = _AppearanceWork(
                binding.visit_id, camera_id, outcome.tracking_generation, person.track_id,
                packet.source_revision, packet.stream_id, packet.seq, packet.received_at,
                packet.received_mono, person.bbox, (bottom - top) / (right - left),
                min(1., max(0., float(person.person_score))), employee_id, learn_employee_id, config, epoch,
                revision, id(reader), resized, self._queued_learning_revision())
            if work.visit_id not in self._appearance_pending:
                counts[camera_id] = counts.get(camera_id, 0) + 1
            self._appearance_pending[work.visit_id] = work

    def _appearance_current(self, work, configurations):
        reader = self.manager.get(work.camera_id)
        return (reader is not None and id(reader) == work.reader_token
                and self._journal_generations.get(work.camera_id) == work.tracking_generation
                and self._last_seq.get(work.camera_id) == work.seq
                and time.monotonic() - work.received_mono <= settings.track_lost_timeout
                and self._learning_work_current(work, configurations)
                and self._is_current(work.camera_id, work, work.config, reader, work.epoch,
                                     work.gallery_revision, configurations))

    def _appearance_limit(self, now, active):
        # Bound the group by the next mandatory frame deadline. Native calls use
        # one crop each below to avoid CUDA's expensive batch-shape changes.
        estimate = (self._appearance_seconds_per_crop or .02) * 1.25
        reserve = max(.005, settings.ai_batch_wait_ms / 1000.)
        slack = self.scheduler.delay(now, 16 * estimate + reserve, camera_ids=active) - reserve
        limit = min(16, max(0, int(slack / estimate)))
        return min(limit, 1) if self._appearance_seconds_per_crop is None else limit

    def _process_appearance(self):
        now = time.monotonic()
        if not self._appearance_pending or now < self._appearance_retry_at or self.reid is None:
            return
        active = {camera_id for camera_id, receipt in self._last_received.items()
                  if now - receipt <= settings.attendance_max_frame_gap}
        limit = self._appearance_limit(now, active)
        if not limit:
            for camera_id in {work.camera_id for work in self._appearance_pending.values()}:
                self.metrics.defer_reid(camera_id)
            return
        started = time.monotonic()
        batch = []
        try:
            with publication_guard(self.presence.engine):
                configurations = self._read_configurations()
                self._fence_learning_identities(configurations)
                while self._appearance_pending and len(batch) < limit:
                    cameras = sorted({work.camera_id for work in self._appearance_pending.values()})
                    camera_id = next((key for key in cameras if key > self._appearance_cursor), cameras[0])
                    self._appearance_cursor = camera_id
                    visit_id = next(key for key, work in self._appearance_pending.items()
                                    if work.camera_id == camera_id)
                    work = self._appearance_pending.pop(visit_id)
                    if self._appearance_current(work, configurations):
                        batch.append(work)
            # Metadata reads can consume the previously available slack.
            limit = self._appearance_limit(time.monotonic(), active)
            for work in reversed(batch[limit:]):
                self._appearance_pending[work.visit_id] = work
                self._appearance_pending.move_to_end(work.visit_id, last=False)
                self.metrics.defer_reid(work.camera_id)
            del batch[limit:]
            if not batch:
                return
            chunk_started = time.monotonic()
            vectors = []
            for work in batch:
                result = self.reid.embed([work.crop])
                if len(result) != 1:
                    raise ValueError("Appearance inference omitted an observation")
                vectors.append(result[0])
            # Never hold the publication guard during a model call.
            with publication_guard(self.presence.engine):
                configurations = self._read_configurations()
                self._fence_learning_identities(configurations)
                self._drain_journal(configurations)
                items = []
                for work, vector in zip(batch, vectors):
                    if not self._appearance_current(work, configurations):
                        continue
                    binding = self._visit_bindings.get(
                        (work.camera_id, work.tracking_generation, work.track_id))
                    if binding is None:
                        continue
                    binding.last_appearance = work.received_mono
                    store = self.service.store
                    face_ready = (self.appearance_gallery is not None and store is not None
                                  and store.revision == work.config.gallery_revision)
                    identity = self._identities.get((work.camera_id, work.tracking_generation, work.track_id))
                    if (face_ready and work.learn_employee_id is not None
                            and store.is_active(work.learn_employee_id)):
                        self.appearance_gallery.learn(work.learn_employee_id, vector, work.received_at)
                    elif identity is not None and identity.source != "FACE":
                        if self.learning_store is not None:
                            if work.learning_revision is not None:
                                self._match_learning(work, identity, vector)
                        elif face_ready:
                            self._match_appearance(work, identity, vector)
                    if self.global_manager is not None:
                        items.append(EmbeddingItem(
                            work.visit_id, work.camera_id, work.tracking_generation, work.track_id,
                            work.source_revision, work.stream_id, work.seq, work.received_at,
                            work.received_mono, work.bbox, work.aspect, work.crop_quality,
                            vector, work.employee_id))
                if self.global_manager is not None:
                    for proposal in self.global_manager.process_embeddings(items):
                        self.journal.submit_link(proposal)
            sample = (time.monotonic() - chunk_started) / len(batch)
            previous = self._appearance_seconds_per_crop or .02
            # Include matching/publication; react up immediately, down gradually.
            self._appearance_seconds_per_crop = max(.002, sample, .8 * previous + .2 * sample)
        except Exception:
            self._appearance_retry_at = time.monotonic() + 1.
            logger.exception("Optional appearance unavailable")
        finally:
            elapsed_ms = (time.monotonic() - started) * 1000.
            for camera_id in {work.camera_id for work in batch}:
                self.metrics.record_stage(camera_id, "appearance", elapsed_ms)

    def _match_appearance(self, work, identity, vector):
        """Two consecutive same-employee appearance matches name a faceless track."""
        identity.roll_day(local_date(milliseconds(work.received_at)))
        store = self.service.store
        if store is None or store.revision != work.config.gallery_revision:
            identity.clear()
            return
        matched = self.appearance_gallery.match(vector, work.received_at)
        if matched is None or not store.is_active(matched):
            identity.reid_candidate, identity.reid_votes = None, 0
            return
        if matched != identity.reid_candidate:
            identity.reid_candidate, identity.reid_votes = matched, 1
        else:
            identity.reid_votes += 1
        if identity.reid_votes < REID_VOTES:
            return
        # One person is on a camera once: a live track already holding this employee blocks the assignment.
        if any(other is not identity and other.employee_id == matched
               for key, other in self._identities.items() if key[0] == work.camera_id):
            return
        identity.employee_id, identity.source = matched, "REID"

    def _match_learning(self, work, identity, vector):
        """Supervised BODY match: durable same-day examples plus transient FACE-derived samples.

        Same vote/occupancy safeguards as the face-derived path; the store is the only source of
        active owners and names, so no face-gallery membership is required."""
        day = local_date(milliseconds(work.received_at))
        identity.roll_day(day)
        snapshot = self._learning
        if snapshot is None or work.learning_revision != snapshot.revision:
            identity.reid_candidate, identity.reid_votes = None, 0
            return
        transient = self.appearance_gallery.samples_for_day(day) if self.appearance_gallery is not None else {}
        ranked = match_body(snapshot, vector, observed_at=work.received_at, transient_samples=transient)
        if ranked is None:
            identity.reid_candidate, identity.reid_votes = None, 0
            return
        matched = ranked.employee_id
        if matched != identity.reid_candidate:
            identity.reid_candidate, identity.reid_votes = matched, 1
        else:
            identity.reid_votes += 1
        if identity.reid_votes < REID_VOTES:
            return
        if any(other is not identity and other.employee_id == matched
               for key, other in self._identities.items() if key[0] == work.camera_id):
            return
        identity.employee_id, identity.source = matched, "REID"
        identity.learning_revision = snapshot.revision

    def _reset_camera(self, camera_id, reason="STREAM_RESET"):
        self._reset_epochs[camera_id] = self._reset_epochs.get(camera_id, 0) + 1
        generation = self._journal_generations.pop(camera_id, None)
        if self.journal is not None and generation is not None:
            self.journal.reset_camera(camera_id, generation, reason)
        for key in [key for key in self._visit_bindings if key[0] == camera_id]:
            binding = self._visit_bindings.pop(key)
            self._appearance_pending.pop(binding.visit_id, None)
        self._record_crossings(self.doorway.reset_camera(camera_id, reason))
        for key in [key for key in self._identities if key[0] == camera_id]:
            self._identities.pop(key)
        self.service.reset_camera(camera_id)
        self.state.drop_camera(camera_id)
        self.metrics.clear_pending(camera_id)
        if self.global_manager is not None:
            self.global_manager.drop_camera(camera_id)
        for mapping in (self._streams, self._last_seq, self._last_received, self._retry_after):
            mapping.pop(camera_id, None)

    def _read_configurations(self):
        def read(db):
            result = {}
            runtime = db.get(AttendanceRuntime, 1)
            if runtime is None:
                raise SQLAlchemyError("Attendance runtime unavailable")
            learning = 0
            if self.learning_store is not None:
                row = db.get(RecognitionLearningRuntime, 1)
                learning = int(row.revision) if row is not None else -1
            for config, camera_enabled, profile in db.query(AttendanceCamera, Camera.enabled, CameraProfile).join(
                    Camera, Camera.id == AttendanceCamera.camera_id).join(
                    CameraProfile, CameraProfile.camera_id == AttendanceCamera.camera_id):
                attendance = config.enabled and config.role is not None
                calibration = None
                if attendance:
                    calibration = DoorwayCalibration(
                        config.camera_id, config.role, config.revision, config.source_revision,
                        tuple(config.line_start), tuple(config.line_end), tuple(config.inside_point),
                        config.reference_width, config.reference_height)
                result[config.camera_id] = _CameraConfiguration(
                    config.source_revision, config.revision, camera_enabled,
                    attendance, config.role, calibration, runtime.gallery_revision,
                    profile.ai_enabled, profile.ai_fps, profile.time_tracking, learning)
            return result
        return read_snapshot(self.presence.engine, read)

    def _collect_frames(self):
        self._runnable_ids.clear()
        now = time.monotonic()
        reader_ids = self.manager.reader_ids()
        configurations = self._read_configurations()
        camera_ids = self._camera_ids(reader_ids, configurations)
        included = {key for key in camera_ids if configurations[key].enabled}
        self.scheduler.retain(included, now)
        for camera_id in set(self._configurations) - included:
            self._reset_camera(camera_id, "CAMERA_DISABLED")
            self.metrics.drop(camera_id)
            self._configurations.pop(camera_id, None)
        packets = []
        for camera_id in camera_ids:
            if camera_id not in included:
                continue
            config = configurations[camera_id]
            previous = self._configurations.get(camera_id)
            if previous is not None and previous != config:
                reason = ("SOURCE_CHANGED" if previous.source_revision != config.source_revision else
                          "GALLERY_CHANGED" if previous.gallery_revision != config.gallery_revision else
                          "CALIBRATION_CHANGED")
                self._reset_camera(camera_id, reason)
            self._configurations[camera_id] = config
            self.metrics.configure(camera_id, self._fps(config), now)
            if now < self._retry_after.get(camera_id, float("-inf")):
                continue
            reader = self.manager.get(camera_id)
            if (reader is None or not reader.is_alive() or reader.status() is not CameraStatus.ONLINE
                    or reader.source_revision != config.source_revision):
                if camera_id in self._streams:
                    self._reset_camera(camera_id, "STREAM_RESET")
                continue
            packet = reader.buffer.latest()
            if packet is None or packet.source_revision != config.source_revision:
                if camera_id in self._streams:
                    self._reset_camera(camera_id, "STREAM_RESET")
                continue
            stream = (packet.stream_id, packet.source_revision)
            if camera_id in self._streams and self._streams[camera_id] != stream:
                self._reset_camera(camera_id, "STREAM_RESET")
                self.metrics.configure(camera_id, self._fps(config), now)
            self._streams[camera_id] = stream
            age = now - packet.received_mono
            if config.attendance and age > settings.attendance_frame_max_age:
                if camera_id in self._last_received:
                    self._reset_camera(camera_id, "FRAME_GAP")
                continue
            if packet.seq <= self._last_seq.get(camera_id, 0):
                if config.attendance and camera_id in self._last_received and age > settings.attendance_max_frame_gap:
                    self._reset_camera(camera_id, "FRAME_GAP")
                    self._streams[camera_id] = stream
                    self._last_seq[camera_id] = packet.seq
                continue
            previous_receipt = self._last_received.get(camera_id)
            if (config.attendance and previous_receipt is not None
                    and packet.received_mono - previous_receipt > settings.attendance_max_frame_gap):
                self._reset_camera(camera_id, "FRAME_GAP")
                self._streams[camera_id] = stream
                self.metrics.configure(camera_id, self._fps(config), now)
            packets.append((camera_id, packet, config))
            self.metrics.pending(camera_id, packet.received_mono)
        self._runnable_ids = {camera_id for camera_id, _packet, _config in packets}
        return packets

    @staticmethod
    def _fps(config):
        return settings.attendance_ai_fps if config.attendance else (config.ai_fps or settings.ai_fps)

    @staticmethod
    def _camera_ids(reader_ids, configurations):
        return sorted(key for key in reader_ids if key in configurations and configurations[key].ai_enabled)


# ------------------------------------------------------------- инициализация

def build_enroll_engine(bundle: ModelBundle | None) -> Optional[FaceEngine]:
    """One shared enrollment owner; missing face components never load a fallback."""
    if bundle is None:
        return None
    setup_cuda_dlls()
    try:
        return FaceEngine(bundle, resolve_providers(settings.ai_device), det_size=640)
    except Exception as exc:
        logger.error("Enrollment face model unavailable: %s", getattr(exc, "code", type(exc).__name__))
        return None


def build_body_enroll_engine(bundle: ModelBundle | None, providers: list | None = None):
    """Separate enrollment-owned body extractor; never shares the live worker's session."""
    if bundle is None:
        return None
    setup_cuda_dlls()
    try:
        from app.ai.reid import PersonReID
        return PersonReID(bundle, providers or resolve_providers(settings.ai_device))
    except Exception as exc:
        logger.error("Enrollment body model unavailable: %s", getattr(exc, "code", type(exc).__name__))
        return None


def build_ai_worker(
    manager: ReaderManager, presence, store: EmbeddingStore | None,
    *, bundle: ModelBundle | None, session_factory, journal, notifier=None, learning_store=None,
) -> Optional[AIWorker]:
    """Require people and journal storage, not face/gallery/appearance availability."""
    if bundle is None or session_factory is None:
        logger.error("Person model or journal database unavailable")
        return None
    setup_cuda_dlls()
    providers = resolve_providers(settings.ai_device)
    try:
        from app.database.operator_schema import preflight, VERSION
        with session_factory() as db:
            if preflight(db.connection()) != VERSION:
                raise RuntimeError("Journal schema unavailable")
        from app.ai.detector import PersonDetector
        detector = PersonDetector(bundle, providers, settings.person_confidence)
    except Exception as exc:
        logger.error("Person inference unavailable: %s", getattr(exc, "code", type(exc).__name__))
        return None

    face_engine = None
    try:
        face_engine = FaceEngine(bundle, providers, det_size=640)
    except Exception as exc:
        logger.error("Live face model unavailable: %s", getattr(exc, "code", type(exc).__name__))
    global_manager = None
    reid = None
    try:
        # Local supervised BODY recognition does not depend on cross-camera linking.
        from app.ai.reid import PersonReID
        reid = PersonReID(bundle, providers)
    except Exception as exc:
        logger.error("Optional appearance unavailable: %s", getattr(exc, "code", type(exc).__name__))
    if reid is not None and settings.multi_camera_tracking_enabled:
        try:
            from app.ai.global_tracker import CameraTopology, GlobalIdentityManager
            topology_path = Path(settings.topology_config)
            if not topology_path.is_absolute():
                topology_path = BASE_DIR / topology_path
            global_manager = GlobalIdentityManager(CameraTopology.load(str(topology_path)), notifier=notifier)
        except Exception as exc:
            logger.error("Cross-camera linking unavailable: %s", getattr(exc, "code", type(exc).__name__))
    service = RecognitionService(
        detector, face_engine, store,
        min_confidence=settings.min_recognition_confidence,
        min_confirmations=settings.min_confirmations,
        retry_interval=settings.face_recognition_retry_interval,
        track_lost_timeout=settings.track_lost_timeout,
        tracker_high_threshold=settings.tracker_new_track_threshold)
    state = DetectionState()
    logger.info("AI Provider: %s", provider_label(detector.session.get_providers()))
    worker = AIWorker(manager, service, presence, state, global_manager=global_manager,
                      journal=journal, reid=reid, learning_store=learning_store,
                      appearance_gallery=EmployeeAppearanceGallery() if reid is not None else None)
    worker._face_probe = FaceProbe(FACE_PROBE_DIRECTORY)
    worker.model_ids = {
        "bundle": bundle.bundle_id, "face": bundle.face_model_id,
        "person": bundle.metadata["components"]["person"]["files"][0]["sha256"],
        "body": reid.model_id if reid is not None else None,
    }
    return worker
