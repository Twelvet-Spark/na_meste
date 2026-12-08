"""Single inference owner: recognition → presence.

Only this thread mutates local trajectories and track identities. Presence goes to the
in-memory PresenceRecorder; the flusher thread owns the database.
Reader publication remains the transaction-captured CameraSource interface.
"""
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timezone
from typing import Optional
from weakref import ref

import numpy as np
from sqlalchemy.exc import SQLAlchemyError

from app.ai.face_detector import FaceEngine
from app.ai.face_probe import DIRECTORY as FACE_PROBE_DIRECTORY, FaceProbe, FaceStatistics
from app.ai.face_recognition import EmbeddingStore
from app.ai.model_bundle import ModelBundle
from app.ai.providers import provider_label, resolve_providers, setup_cuda_dlls
from app.ai.recognition_service import RecognitionInput, RecognitionService
from app.ai.scheduler import DeadlineScheduler
from app.ai.inference_metrics import InferenceMetrics
from app.config import settings
from app.database.database import publication_guard, read_snapshot
from app.database.models import (
    AttendanceRuntime, Camera, CameraProfile,
)
from app.rtsp.manager import ReaderManager
from app.rtsp.reader import CameraStatus
from app.services.face_collection import CaptureSample, FaceCollection

logger = logging.getLogger("app.ai.worker")


class DetectionState:
    """Потокобезопасные последние результаты детекции по камерам (для API/UI)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._data: dict[int, dict] = {}
        self._published_at: dict[int, float] = {}

    def update(self, camera_id: int, detections, *, packet=None, generation=None, configuration=None,
               identities: dict[int, tuple[int, str, str | None]] | None = None,
               person_detections=()) -> None:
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
                    visit_id=None, identity_reason_codes=["ASSOCIATION_UNCONFIRMED"],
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

    def acknowledge(self, ack) -> None:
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
            self._data[ack.camera_id] = {**current, "tracks": tracks}

    def drop_camera(self, camera_id: int) -> None:
        with self._lock:
            self._data.pop(camera_id, None)
            self._published_at.pop(camera_id, None)


@dataclass(frozen=True, slots=True)
class _CameraConfiguration:
    source_revision: int
    enabled: bool
    gallery_revision: int
    ai_enabled: bool
    # Changing the AI rate must neither reset a camera nor discard in-flight frames.
    ai_fps: float | None = field(default=None, compare=False)
    # Toggling time tracking must not reset a camera either.
    time_tracking: bool = field(default=False, compare=False)


@dataclass(slots=True)
class _VisitBinding:
    visit_id: str
    last_mono: float
    committed: bool = False


@dataclass(slots=True)
class _TrackIdentity:
    """Employee a local track is known as: the sticky face identity."""
    employee_id: int | None = None
    source: str | None = None  # "FACE"

    def clear(self) -> None:
        self.employee_id = self.source = None


_GALLERY_LOST = frozenset({"GALLERY_CHANGED", "GALLERY_UNAVAILABLE"})


def loaded_providers(*, detector=None, live=None, enroll=None):
    """Actual resident sessions only."""
    result = {"person_detection": list(detector.session.get_providers()) if detector is not None else []}
    for prefix, face in (("live_face", live), ("enroll_face", enroll)):
        providers = face.providers() if face is not None else {}
        for kind in ("detection", "recognition"):
            result[f"{prefix}_{kind}"] = list(providers.get(kind, ()))
    return result


class AIWorker(threading.Thread):
    def __init__(self, manager, service, presence, detection_state, *, journal=None):
        super().__init__(name="ai-worker", daemon=True)
        self.manager, self.service, self.presence = manager, service, presence
        self.state, self.journal = detection_state, journal
        self.collection_provider: Callable[[], FaceCollection | None] | None = None
        self._journal_generations = {}
        self._visit_bindings = OrderedDict()
        self._identities = OrderedDict()
        self._stop_event = threading.Event()
        self._start_gate = threading.Event()
        self._start_gate.set()
        self.batch_boundary = threading.Lock()
        self._collection_commit = threading.Lock()
        self._camera_commit_locks = {}
        self._pending_resets = {}
        self._retiring = False
        self._processed_before_reload = None
        self._last_seq = {}
        self._streams, self._configurations = {}, {}
        self._reset_epochs, self._retry_after = {}, {}
        self._gallery_revision = service.store.revision if service.store is not None else None
        self.scheduler = DeadlineScheduler(settings.ai_batch_size)
        self.metrics = InferenceMetrics()
        self._face_observation: tuple[float, bool] | None = None
        self._face_probe: FaceProbe | None = None
        self._face_statistics = FaceStatistics()
        self.model_ids = {}
        self._runnable_ids = set()

    def stop(self, timeout=None):
        with self._collection_commit:
            self._stop_event.set()
        self._start_gate.set()
        if self.ident is not None:
            # The producer must stop before its durable consumers drain.
            self.join()
        else:
            self.flush("SHUTDOWN")

    def start_paused(self):
        self._start_gate.clear()
        self.start()

    def activate(self, previous=None):
        if previous is not None and previous._processed_before_reload is not None:
            self._last_seq, self._streams = previous._processed_before_reload
        self._start_gate.set()

    def retire_at_boundary(self):
        """Caller holds batch_boundary; no admitted inference is interrupted."""
        with self._collection_commit:
            self._retiring = True
            self._stop_event.set()

    def rebase_default_fps(self):
        now = time.monotonic()
        for camera_id, config in self._configurations.items():
            if config.ai_fps is None and camera_id in self.scheduler.deadlines:
                self.scheduler.deadlines[camera_id] = now

    def run(self):
        self._start_gate.wait()
        if self._stop_event.is_set() and not self._retiring:
            return
        logger.info("AI worker started")
        try:
            while not self._stop_event.is_set():
                with self.batch_boundary:
                    if self._stop_event.is_set():
                        break
                    worked = self.step()
                if not worked:
                    self._stop_event.wait(self._idle_delay(time.monotonic()))
        finally:
            if self._retiring:
                self._processed_before_reload = self._last_seq.copy(), self._streams.copy()
            self.flush("AI_DEVICE_CHANGED" if self._retiring else "SHUTDOWN")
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

    def flush(self, reason):
        for camera_id in self._configurations.keys() | self._pending_resets.keys():
            self._reset_camera(camera_id, reason, wait=True)

    def inference_snapshot(self):
        result = self.metrics.snapshots(time.monotonic())
        for camera_id, metric in result.items():
            reader = self.manager.get(camera_id)
            metric["decoder_mode"] = getattr(reader, "decoder_mode", None)
            metric["model_ids"] = dict(self.model_ids)
            metric["providers"] = loaded_providers(
                detector=self.service.detector, live=self.service.faces)
        return result

    def face_statistics_snapshot(self) -> dict[int, dict]:
        """Thread-safe plain-dict attempt totals for the last 15 minutes of every AI camera."""
        return self._face_statistics.snapshot(time.monotonic())

    @staticmethod
    def _face_identity(reader, config):
        # A camera instance and its source generation: a replacement never inherits old counters.
        return getattr(reader, "source_incarnation", None), config.source_revision

    def face_inference_unavailable(self) -> bool | None:
        """Recent result for the shared live face models; no fresh batch means unknown."""
        observation = self._face_observation
        if observation is None or time.monotonic() - observation[0] >= 10.:
            return None
        return observation[1]

    def _is_current(self, camera_id, packet, config, reader, epoch, gallery_revision, configurations):
        return (
            not self._stop_event.is_set()
            and configurations.get(camera_id) == config and config.enabled
            and self._reset_epochs.get(camera_id, 0) == epoch
            and camera_id not in self._pending_resets
            and (self.service.store.revision if self.service.store is not None else None) == gallery_revision
            and packet.source_revision == config.source_revision
            and self._stream_is_current(camera_id, reader, packet.stream_id, packet.source_revision)
        )

    def _stream_is_current(self, camera_id, reader, stream_id, source_revision):
        if (self.manager.get(camera_id) is not reader or not reader.is_alive()
                or reader.status() is not CameraStatus.ONLINE or reader.source_revision != source_revision):
            return False
        latest = reader.buffer.latest()
        return latest is not None and latest.stream_id == stream_id and latest.source_revision == source_revision

    def step(self):
        now = time.monotonic()
        if self._pending_resets:
            for camera_id, reason in tuple(self._pending_resets.items()):
                self._reset_camera(camera_id, reason)
        if self._face_probe is not None:
            self._face_probe.tick(now)
        for key, binding in tuple(self._visit_bindings.items()):
            if now - binding.last_mono > settings.track_lost_timeout + 5.:
                self._visit_bindings.pop(key)
        revision = self.service.store.revision if self.service.store is not None else None
        if revision != self._gallery_revision:
            for camera_id in list(self._configurations):
                self._reset_camera(camera_id, "GALLERY_CHANGED")
            self._gallery_revision = revision
        try:
            packets = self._collect_frames()
            selected = self.scheduler.select((item[0] for item in packets), time.monotonic())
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
            return False
        candidates = {camera_id: config for camera_id, _packet, config in packets}
        if selected and configurations:
            self.service.set_expected_gallery_revision(next(iter(configurations.values())).gallery_revision)
            self.service.refresh_gallery(self.presence.engine, now=now)
            revision = self.service.store.revision if self.service.store is not None else None
            if revision != self._gallery_revision:
                for camera_id in list(self._configurations):
                    self._reset_camera(camera_id, "GALLERY_CHANGED")
                self._gallery_revision = revision
        provider = self.collection_provider
        collection = provider() if provider is not None else None
        submissions = []
        for camera_id in selected:
            if camera_id in self._pending_resets:
                continue
            config = candidates[camera_id]
            reader = self.manager.get(camera_id)
            # Refresh the latest slot immediately before the native batch call.
            packet = reader.buffer.latest() if reader is not None else None
            if packet is None or packet.seq <= self._last_seq.get(camera_id, 0):
                continue
            if self._streams.get(camera_id) != (packet.stream_id, packet.source_revision):
                if not self._reset_camera(camera_id, "STREAM_RESET"):
                    continue
                self._streams[camera_id] = (packet.stream_id, packet.source_revision)
                self.metrics.configure(camera_id, self._fps(config), time.monotonic())
            epoch = self._reset_epochs.get(camera_id, 0)
            if not self._is_current(camera_id, packet, config, reader, epoch, revision, configurations):
                self._reset_camera(camera_id, "SOURCE_CHANGED")
                continue
            token = (self._capture_token(collection, camera_id, reader, packet, revision)
                     if collection is not None else None)
            submissions.append((camera_id, packet, config, reader, epoch, token))
            self.metrics.pending(camera_id, packet.received_mono)
            self.metrics.admit_packet(camera_id, packet, reader_token=id(reader))
        if not submissions:
            self.metrics.snapshots(time.monotonic())
            return False
        started = time.monotonic()
        try:
            outcomes = self.service.process_batch([
                RecognitionInput(camera_id, packet, collect_faces=token is not None)
                for camera_id, packet, _config, _reader, _epoch, token in submissions])
            if len(outcomes) != len(submissions):
                raise ValueError("Recognition batch omitted a camera")
            completed = time.monotonic()
            # A face failure does not invalidate the person batch or its throughput.
            self._face_observation = (completed, any(outcome.face_unavailable for outcome in outcomes))
            self._publish_outcomes(submissions, outcomes, revision, started, completed, collection)
        except Exception:
            logger.exception("Inference batch unavailable")
            completed = time.monotonic()
            for camera_id, packet, config, reader, _epoch, _token in submissions:
                window = self._face_probe.window_for(camera_id) if self._face_probe is not None else None
                if window is not None:
                    window.skipped()
                self._face_statistics.skipped(camera_id, self._face_identity(reader, config), completed)
                self._reset_camera(camera_id, "AI_UNAVAILABLE")
                self._retry_after[camera_id] = completed + 1.
                fps = self._fps(config)
                skipped = self.scheduler.advance(camera_id, fps, completed)
                self.metrics.configure(camera_id, fps, completed)
                self.metrics.complete(camera_id, packet.received_mono, completed,
                                      skipped=skipped, error_code="AI_UNAVAILABLE", started_mono=started)
            self.metrics.snapshots(completed)
            return True
        self.metrics.snapshots(time.monotonic())
        return True

    def _capture_token(self, collection, camera_id, reader, packet, revision):
        if packet.camera_name is None:
            return None
        token = collection.capture_token(camera_id, packet.source_revision)
        if (token is not None and token.incarnation == reader.source_incarnation
                and token.start_utc <= packet.received_at < token.end_utc
                # SettingsRuntime holds batch_boundary while changing the live policy.
                and token.inference_policy == self.service.collection_policy
                and token.gallery_revision == revision and self.service.collection_ready()):
            faces = self.service.faces
            if (faces.model_id, faces.alignment_id) == (token.model_id, token.alignment_id):
                return token
        return None

    def _publish_outcomes(self, submissions, outcomes, revision, started, completed, collection):
        with publication_guard(self.presence.engine):
            configurations = self._read_configurations()
            self._drain_journal(configurations)
            for submission, outcome in zip(submissions, outcomes):
                camera_id, packet, config, reader, epoch, token = submission
                fps = self._fps(config)
                skipped = self.scheduler.advance(camera_id, fps, completed)
                if camera_id in self._pending_resets:
                    continue
                if not self._is_current(camera_id, packet, config, reader, epoch, revision, configurations):
                    self._reset_camera(camera_id, "SOURCE_CHANGED")
                    continue
                # The flag is deliberately excluded from trajectory-reset equality,
                # but publication must use the switch that is committed now.
                config = configurations[camera_id]
                self._configurations[camera_id] = config
                self._last_seq[camera_id] = packet.seq
                self._observe_journal(camera_id, packet, outcome)
                identities = self._observe_presence(camera_id, packet, outcome, config)
                self.state.update(camera_id, outcome.detections, packet=packet,
                                  generation=outcome.tracking_generation, configuration=config,
                                  identities=identities,
                                  person_detections=zip(outcome.person_regions, outcome.person_scores))
                finished = time.monotonic()
                self.metrics.complete(camera_id, packet.received_mono, finished, skipped=skipped,
                                      face_deferred=outcome.face_deferred, started_mono=started,
                                      stage_times_ms=outcome.stage_times_ms)
                if self._face_probe is not None:
                    window = self._face_probe.window_for(camera_id)
                    if window is not None:
                        window.observe(outcome, self.service.min_confidence)
                self._face_statistics.observe(
                    camera_id, self._face_identity(reader, config), outcome, finished)
                if token is not None and outcome.collection_candidates:
                    self._offer_collection(collection, token, camera_id, reader, packet, epoch, outcome)

    def _offer_collection(self, collection, token, camera_id, reader, packet, epoch, outcome):
        provider = self.collection_provider
        if provider is None or provider() is not collection or not self.service.collection_ready():
            return
        faces = self.service.faces
        if (faces.model_id, faces.alignment_id) != (token.model_id, token.alignment_id):
            return
        # The writer may outlive this stream or worker. Retain only value
        # metadata and weak references, never a packet, reader buffer or model.
        worker_ref, reader_ref, collection_ref = ref(self), ref(reader), ref(collection)
        stream_id = packet.stream_id
        gallery_revision = token.gallery_revision
        camera_commit = self._camera_commit_locks.get(camera_id)
        if camera_commit is None:
            camera_commit = self._camera_commit_locks[camera_id] = threading.Lock()

        @contextmanager
        def capture_guard():
            worker, source = worker_ref(), reader_ref()
            if worker is None or source is None:
                yield False
                return
            # No manager lock: reader replacement may be waiting for its reader
            # to stop. Neither of these locks is needed by same-generation frames.
            with (worker._collection_commit, camera_commit,
                  source.collection_stream_guard(stream_id) as stream_current):
                provider, store = worker.collection_provider, worker.service.store
                yield (stream_current and provider is not None and provider() is collection_ref()
                       and store is not None and store.revision == gallery_revision
                       and camera_id not in worker._pending_resets
                       and worker._reset_epochs.get(camera_id, 0) == epoch and not worker._stop_event.is_set())

        for candidate in outcome.collection_candidates:
            collection.submit(token, CaptureSample(
                captured_at=packet.received_at, camera_name=packet.camera_name, stream_id=stream_id,
                tracking_generation=outcome.tracking_generation, track_id=candidate.track_id, seq=packet.seq,
                native_width=candidate.native_width, native_height=candidate.native_height,
                sharpness=candidate.sharpness, det_score=candidate.det_score, selection_reason=candidate.selection_reason,
                model_id=token.model_id, alignment_id=token.alignment_id, gallery_revision=token.gallery_revision,
                jpeg=candidate.jpeg, vector=candidate.vector, best_candidate_id=candidate.best_candidate_id,
                best_score=candidate.best_score, second_candidate_id=candidate.second_candidate_id,
                second_score=candidate.second_score, margin=candidate.margin,
            ), capture_guard=capture_guard)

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
                self._visit_bindings.pop(key, None)
                continue
            binding = self._visit_bindings.get(key)
            if binding is None:
                if len(self._visit_bindings) >= 4096:
                    self._visit_bindings.popitem(last=False)
                binding = _VisitBinding(admission.visit_id, packet.received_mono)
                self._visit_bindings[key] = binding
            binding.last_mono = packet.received_mono
            self._visit_bindings.move_to_end(key)
        for transition in outcome.track_lifecycle:
            if transition.state == "EXPIRED":
                self._visit_bindings.pop((camera_id, generation, transition.track_id), None)
        for person in outcome.observed_tracks:
            binding = self._visit_bindings.get((camera_id, generation, person.track_id))
            if binding is not None and binding.committed:
                person.visit_id = binding.visit_id
        self.metrics.record_stage(camera_id, "journal", (time.monotonic() - started) * 1000.)

    def _observe_presence(self, camera_id, packet, outcome, config):
        """Update sticky track identities and report presence; returns the overlay identity map."""
        generation = outcome.tracking_generation
        for transition in outcome.track_lifecycle:
            key = (camera_id, generation, transition.track_id)
            if transition.state == "EXPIRED":
                self._identities.pop(key, None)
            elif transition.state == "AMBIGUOUS":
                identity = self._identities.get(key)
                if identity is not None:
                    identity.clear()
        known = {}
        for person in outcome.detections:
            key = (camera_id, generation, person.track_id)
            identity = self._identities.get(key)
            if identity is None:
                if len(self._identities) >= 4096:
                    self._identities.popitem(last=False)
                identity = self._identities[key] = _TrackIdentity()
            else:
                self._identities.move_to_end(key)
            if person.association_uncertain or not _GALLERY_LOST.isdisjoint(person.identity_reason_codes):
                identity.clear()
            else:
                if person.employee_id is not None:
                    identity.employee_id, identity.source = person.employee_id, "FACE"
                if identity.employee_id is not None and config.time_tracking:
                    self.presence.observe(camera_id, identity.employee_id, identity.source, packet.received_at)
            if identity.employee_id is not None:
                name = (person.employee_name if person.employee_id == identity.employee_id
                        else self.service.store.employee_name(identity.employee_id)
                        if self.service.store is not None else None)
                known[person.track_id] = (identity.employee_id, identity.source, name)
        return known

    def _drain_journal(self, configurations):
        if self.journal is None:
            return
        for ack in self.journal.drain_acknowledgements():
            if ack.camera_id in self._pending_resets:
                continue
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

    def _reset_camera(self, camera_id, reason="STREAM_RESET", *, wait=False):
        camera_commit = self._camera_commit_locks.get(camera_id)
        if camera_id not in self._pending_resets:
            self._retry_after.pop(camera_id, None)
        if camera_commit is not None and not camera_commit.acquire(blocking=wait):
            # An old capture has entered COMMIT. Withdraw this camera's live
            # output now and finish revocation after commit, without waiting here.
            if camera_id not in self._pending_resets:
                self._pending_resets[camera_id] = reason
                self.state.drop_camera(camera_id)
                self.metrics.clear_pending(camera_id)
            return False
        try:
            reason = self._pending_resets.pop(camera_id, reason)
            self._camera_commit_locks.pop(camera_id, None)
            self._reset_epochs[camera_id] = self._reset_epochs.get(camera_id, 0) + 1
        finally:
            if camera_commit is not None:
                camera_commit.release()
        generation = self._journal_generations.pop(camera_id, None)
        if self.journal is not None and generation is not None:
            self.journal.reset_camera(camera_id, generation, reason)
        for key in [key for key in self._visit_bindings if key[0] == camera_id]:
            self._visit_bindings.pop(key)
        for key in [key for key in self._identities if key[0] == camera_id]:
            self._identities.pop(key)
        self.service.reset_camera(camera_id)
        self.state.drop_camera(camera_id)
        self.metrics.clear_pending(camera_id)
        for mapping in (self._streams, self._last_seq):
            mapping.pop(camera_id, None)
        return True

    def _read_configurations(self):
        def read(db):
            result = {}
            runtime = db.get(AttendanceRuntime, 1)
            if runtime is None:
                raise SQLAlchemyError("Attendance runtime unavailable")
            for profile, camera_enabled in db.query(CameraProfile, Camera.enabled).join(
                    Camera, Camera.id == CameraProfile.camera_id):
                result[profile.camera_id] = _CameraConfiguration(
                    profile.source_revision, camera_enabled, runtime.gallery_revision,
                    profile.ai_enabled, profile.ai_fps, profile.time_tracking)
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
        faces = self.service.faces
        self._face_statistics.update(
            {key: self._face_identity(self.manager.get(key), configurations[key]) for key in included},
            (getattr(faces, "model_id", None), getattr(faces, "alignment_id", None),
             self.service.collection_policy),
            self.service.min_confidence, now)
        for camera_id in set(self._configurations) - included:
            self._reset_camera(camera_id, "CAMERA_DISABLED")
            self.metrics.drop(camera_id)
            self._configurations.pop(camera_id, None)
        packets = []
        for camera_id in camera_ids:
            if camera_id not in included or camera_id in self._pending_resets:
                continue
            config = configurations[camera_id]
            previous = self._configurations.get(camera_id)
            if previous is not None and previous != config:
                reason = ("SOURCE_CHANGED" if previous.source_revision != config.source_revision else
                          "GALLERY_CHANGED" if previous.gallery_revision != config.gallery_revision else
                          "CONFIGURATION_CHANGED")
                if not self._reset_camera(camera_id, reason):
                    continue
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
                if not self._reset_camera(camera_id, "STREAM_RESET"):
                    continue
                self.metrics.configure(camera_id, self._fps(config), now)
            self._streams[camera_id] = stream
            if packet.seq <= self._last_seq.get(camera_id, 0):
                continue
            packets.append((camera_id, packet, config))
            self.metrics.pending(camera_id, packet.received_mono)
        self._runnable_ids = {camera_id for camera_id, _packet, _config in packets}
        return packets

    @staticmethod
    def _fps(config):
        return config.ai_fps or settings.ai_fps

    @staticmethod
    def _camera_ids(reader_ids, configurations):
        return sorted(key for key in reader_ids if key in configurations and configurations[key].ai_enabled)


# ------------------------------------------------------------- инициализация

def build_enroll_engine(bundle: ModelBundle | None, *, config=settings, model_source=None) -> Optional[FaceEngine]:
    """One shared enrollment owner; missing face components never load a fallback."""
    if bundle is None:
        return None
    setup_cuda_dlls()
    try:
        return FaceEngine(bundle, resolve_providers(config.ai_device), det_size=640, model_source=model_source)
    except Exception as exc:
        logger.error("Enrollment face model unavailable: %s", getattr(exc, "code", type(exc).__name__))
        return None


def build_ai_worker(
    manager: ReaderManager, presence, store: EmbeddingStore | None,
    *, bundle: ModelBundle | None, session_factory, journal, config=settings, require_faces=False, model_source=None,
) -> Optional[AIWorker]:
    """Require people and journal storage, not face/gallery availability."""
    if bundle is None or session_factory is None:
        logger.error("Person model or journal database unavailable")
        return None
    setup_cuda_dlls()
    providers = resolve_providers(config.ai_device)
    try:
        from app.database.operator_schema import preflight, VERSION
        with session_factory() as db:
            if preflight(db.connection()) != VERSION:
                raise RuntimeError("Journal schema unavailable")
        from app.ai.detector import PersonDetector
        detector = PersonDetector(bundle, providers, config.person_confidence, model_source=model_source)
    except Exception as exc:
        logger.error("Person inference unavailable: %s", getattr(exc, "code", type(exc).__name__))
        return None

    face_engine = None
    try:
        face_engine = FaceEngine(bundle, providers, det_size=640, model_source=model_source)
    except Exception as exc:
        logger.error("Live face model unavailable: %s", getattr(exc, "code", type(exc).__name__))
        if require_faces:
            return None
    service = RecognitionService(
        detector, face_engine, store,
        min_confidence=config.min_recognition_confidence,
        min_confirmations=config.min_confirmations,
        retry_interval=config.face_recognition_retry_interval,
        track_lost_timeout=config.track_lost_timeout,
        tracker_high_threshold=config.tracker_new_track_threshold,
        live_face_min_size=config.live_face_min_size)
    state = DetectionState()
    logger.info("AI Provider: %s", provider_label(detector.session.get_providers()))
    worker = AIWorker(manager, service, presence, state, journal=journal)
    worker._face_probe = FaceProbe(FACE_PROBE_DIRECTORY)
    worker.model_ids = {
        "bundle": bundle.bundle_id, "face": bundle.face_model_id,
        "person": bundle.metadata["components"]["person"]["files"][0]["sha256"],
    }
    return worker
