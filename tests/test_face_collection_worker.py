"""Synthetic model inputs through the real AI worker, SQLite and collection writer."""
import sys
import unittest
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sqlalchemy import event, select
from app.ai.recognition_service import RecognitionService
from app.ai.worker import AIWorker, DetectionState
from app.database.database import immediate_session, publication_guard, read_snapshot
from app.database.models import (
    Camera, CameraProfile, Employee, EmployeeFace, FaceCollectionTrack, FaceModelMetadata, PresenceSegment,
)
from app.services.presence_recorder import PresenceRecorder
from attendance_test_support import BufferedReader, Readers
from test_attendance_recognition import CHECKER, FRAME, face, load_store, vector
from test_batch_recognition import Detector, Faces
from test_face_collection_writer import collection, observed, samples, start


class CollectionReader(BufferedReader):
    def __init__(self, incarnation):
        super().__init__()
        self.source_revision = 1
        self.source_incarnation = incarnation
        self.stream = None
        self._stream_guard = Lock()

    @contextmanager
    def collection_stream_guard(self, stream_id):
        with self._stream_guard:
            yield self.stream == stream_id

    def set_stream(self, stream_id):
        if self.stream != stream_id:
            with self._stream_guard:
                self.stream = stream_id


class Rig:
    def __init__(self, sink, engine, config, clock, incarnation):
        self.sink, self.engine, self.clock, self.incarnation = sink, engine, clock, incarnation
        self.config = config
        self.faces = Faces()
        self.detector = Detector()
        self.manager = Readers()
        self.manager.readers = {1: self.reader()}
        self.worker = self.new_worker()
        self.mono = 1000.

    def reader(self):
        return CollectionReader(self.incarnation)

    def new_worker(self):
        config = self.config
        self.recognition = RecognitionService(
            self.detector, self.faces, load_store(self.engine), min_hits=1,
            min_confidence=config.min_recognition_confidence, min_confirmations=config.min_confirmations,
            retry_interval=config.face_recognition_retry_interval, live_face_margin=config.live_face_margin,
            live_face_min_size=config.live_face_min_size, live_face_window=config.live_face_window,
            live_face_recheck_interval=config.live_face_recheck_interval)
        presence = PresenceRecorder(self.engine, now=self.clock)
        worker = AIWorker(self.manager, self.recognition, presence, DetectionState())
        worker.collection_provider = lambda: self.sink
        return worker

    def frame(self, stream="before", *, camera_id=1, name="Camera at receipt", received_at=None):
        reader = self.manager.get(camera_id)
        reader.set_stream(stream)
        return reader.buffer.put(
            FRAME, stream_id=stream, source_revision=1, camera_name=name,
            received_at=self.clock() if received_at is None else received_at, received_mono=self.mono)

    def step(self):
        with patch("app.ai.worker.time.monotonic", return_value=self.mono):
            assert self.worker.step()
        self.mono += .55
        self.clock.now += timedelta(seconds=.55)

    def losses(self):
        return self.sink.list_sessions()[0]["losses"]

    def produce(self, count):
        started = perf_counter()
        for _ in range(count):
            self.frame()
            self.step()
        return perf_counter() - started


@contextmanager
def rig(*, owner_score=None):
    with collection() as (sink, engine, _root, config, clock, incarnation):
        with immediate_session(engine) as db:
            profile = db.get(CameraProfile, 1)
            profile.ai_fps = 2
            profile.time_tracking = owner_score is not None
            if owner_score is not None:
                employee = Employee(id=1, name="Synthetic employee")
                db.add(employee)
                db.flush()
                template = EmployeeFace(
                    employee_id=1, embedding=vector(owner_score, np.sqrt(1. - owner_score**2)).tobytes())
                db.add(template)
                db.flush()
                db.add(FaceModelMetadata(face_id=template.id, model_id=Faces.model_id,
                                         alignment_id=Faces.alignment_id))
        yield Rig(sink, engine, config, clock, incarnation)


@contextmanager
def blocked_material(sink):
    entered, release = Event(), Event()
    put = sink.material.put

    def block_after_put(*args):
        material = put(*args)
        entered.set()
        if not release.wait(5):
            raise RuntimeError("test did not release the writer")
        return material

    with patch.object(sink.material, "put", side_effect=block_after_put):
        try:
            yield entered
        finally:
            release.set()


class FaceCollectionWorker(unittest.TestCase):
    def test_collection_preserves_capture_name_time_and_origin_after_catalog_rename(self):
        with rig() as r:
            start(r.sink, r.incarnation)
            captured = r.clock()
            r.frame(name="Old name")
            with immediate_session(r.engine) as db:
                db.get(Camera, 1).name = "New catalog name"
            r.faces.after_embed = lambda: setattr(r.clock, "now", captured + timedelta(milliseconds=125))
            r.step()
            (row,) = observed(lambda: samples(r.engine))
            self.assertEqual((row.camera_name, row.captured_at, row.seq, row.best_candidate_id),
                             ("Old name", captured, 1, None))
            origin = read_snapshot(r.engine, lambda db: db.scalars(select(FaceCollectionTrack)).one())
            self.assertEqual((origin.camera_incarnation, origin.source_revision, origin.stream_id, origin.track_id),
                             (r.incarnation, 1, "before", 1))
            self.assertEqual(r.worker.state.camera(1)["tracking_generation"], origin.tracking_generation)
            with patch("app.ai.worker.time.monotonic", return_value=r.mono):
                self.assertFalse(r.worker.step(), "Replaying the latest packet cannot collect it again")
            self.assertEqual([row.seq for row in samples(r.engine)], [1])

    def test_capture_does_not_admit_frame_before_window_or_from_another_incarnation(self):
        with rig() as r:
            old = r.clock() - timedelta(seconds=1)
            start(r.sink, r.incarnation)
            r.frame(received_at=old)
            r.step()
            r.manager.get(1).source_incarnation = "f" * 32
            r.frame()
            r.step()
            r.manager.get(1).source_incarnation = r.incarnation
            r.frame(name=None)
            r.step()
            r.frame()
            r.step()
            (row,) = observed(lambda: samples(r.engine))
            self.assertEqual(row.seq, 4)
            self.assertEqual(r.losses(), {})

    def test_worker_collection_keeps_three_best_attempts_and_rejects_identical_pixels(self):
        with rig() as r:
            start(r.sink, r.incarnation)
            for number, width in enumerate((55, 60, 60, 60, 80, 99)):
                bbox = np.array([30., 30., 30. + width, 135.], dtype=np.float32)
                aligned = CHECKER // 2 + 10 * min(number, 4)
                r.faces.observations = [face(bbox=bbox, aligned=aligned)]
                r.frame()
                r.step()
            observed(lambda: r.losses().get("DUPLICATE"))
            self.assertEqual([row.seq for row in samples(r.engine)], [2, 3, 5])

    def test_batch_ending_after_reconnect_cannot_publish_to_either_sink(self):
        with rig() as r:
            start(r.sink, r.incarnation)
            r.frame()
            r.faces.after_embed = lambda: r.frame("after")
            r.step()
            self.assertIsNone(r.worker.state.camera(1))
            r.faces.after_embed = None
            r.frame("after")
            r.step()
            (row,) = observed(lambda: samples(r.engine))
            self.assertEqual(row.seq, 3)
            self.assertEqual(r.worker.state.camera(1)["stream_id"], "after")

    def test_batch_cannot_borrow_session_started_while_inference_is_running(self):
        with rig() as r:
            first = start(r.sink, r.incarnation)
            second = []

            def change_session():
                r.sink.stop_session(first["session_id"])
                second.append(start(r.sink, r.incarnation)["session_id"])

            r.faces.after_embed = change_session
            r.frame()
            r.step()
            self.assertEqual(r.worker.state.camera(1)["frame_seq"], 1)
            r.faces.after_embed = None
            r.frame()
            r.step()
            (row,) = observed(lambda: samples(r.engine))
            self.assertEqual(row.seq, 2)
            self.assertNotEqual(first["session_id"], second[0])

    def test_writer_discards_inflight_material_after_capture_source_changes(self):
        for change in ("reconnect", "reader", "device", "generation", "sink"):
            with self.subTest(change=change), rig() as r:
                start(r.sink, r.incarnation)
                r.frame()
                r.step()
                (first,) = observed(lambda: samples(r.engine))
                first_generation = r.worker.state.camera(1)["tracking_generation"]
                r.faces.observations = [face(aligned=(CHECKER // 2 + 20).astype(np.uint8))]
                with blocked_material(r.sink) as entered:
                    r.frame()
                    r.step()
                    self.assertTrue(entered.wait(2))
                    if change == "reconnect":
                        r.frame("after")
                    elif change == "reader":
                        r.manager.get(1).set_stream(None)
                        r.manager.readers[1] = r.reader()
                        r.frame("after")
                    elif change == "device":
                        previous = r.worker
                        with previous.batch_boundary:
                            previous.retire_at_boundary()
                        # A replacement may reuse the same engine, camera, model ID and gallery revision.
                        r.worker = r.new_worker()
                    elif change == "sink":
                        r.worker.collection_provider = lambda: None
                    else:
                        # Disable and re-enable in the DB while the old outcome is waiting on disk.
                        # At writer commit the durable settings match again; the generation does not.
                        with immediate_session(r.engine) as db:
                            db.get(CameraProfile, 1).ai_enabled = False
                        with patch("app.ai.worker.time.monotonic", return_value=r.mono):
                            self.assertFalse(r.worker.step())
                        with immediate_session(r.engine) as db:
                            db.get(CameraProfile, 1).ai_enabled = True
                observed(lambda: r.losses().get("CAPTURE_STALE"))
                self.assertEqual([row.id for row in samples(r.engine)], [first.id])
                if change == "sink":
                    r.worker.collection_provider = lambda: r.sink
                r.frame("after" if change in ("reconnect", "reader") else "before")
                r.step()
                observed(lambda: (rows if len(rows := samples(r.engine)) == 2 else None))
                tracks = read_snapshot(r.engine, lambda db: db.scalars(select(FaceCollectionTrack)).all())
                if change == "sink":
                    self.assertEqual([track.tracking_generation for track in tracks], [first_generation])
                else:
                    self.assertEqual([track.track_id for track in tracks], [1, 1])
                    self.assertNotEqual(tracks[0].tracking_generation, tracks[1].tracking_generation)

    def test_source_revocation_cannot_overtake_durable_capture_commit(self):
        for change in ("device", "reconnect", "generation", "policy"):
            with self.subTest(change=change), rig() as r:
                start(r.sink, r.incarnation)
                entered, release, changing, changed = Event(), Event(), Event(), Event()
                visible_at_revocation = []

                def hold_commit(_connection):
                    if current_thread().name == "face-collection-writer":
                        entered.set()
                        if not release.wait(5):
                            raise RuntimeError("test did not release the capture commit")

                def revoke():
                    changing.set()
                    if change == "device":
                        with r.worker.batch_boundary:
                            r.worker.retire_at_boundary()
                    elif change == "reconnect":
                        r.frame("new-stream")
                    elif change == "generation":
                        with r.worker.batch_boundary:
                            r.worker.flush("TEST_GENERATION_RESET")
                    else:
                        with r.sink.capture_policy_guard():
                            r.config.min_recognition_confidence = .85
                    visible_at_revocation.extend(row.seq for row in samples(r.engine))
                    changed.set()

                replacement = Thread(target=revoke)
                event.listen(r.engine, "commit", hold_commit)
                try:
                    r.frame()
                    r.step()
                    self.assertTrue(entered.wait(2))
                    # Ordinary publication remains independent of the disk commit.
                    r.faces.observations = []
                    with publication_guard(r.engine):
                        r.frame()
                        r.step()
                    self.assertEqual(r.worker.state.camera(1)["frame_seq"], 2)
                    replacement.start()
                    self.assertTrue(changing.wait(2))
                    self.assertFalse(changed.wait(.15), "Revocation completed before old capture committed")
                    self.assertEqual(samples(r.engine), [])
                finally:
                    release.set()
                    if replacement.ident is not None:
                        replacement.join(3)
                    event.remove(r.engine, "commit", hold_commit)
                self.assertTrue(changed.is_set())
                self.assertEqual(visible_at_revocation, [1])

    def test_blocked_commit_does_not_stall_other_cameras_during_resets(self):
        for disconnect_capture_camera in (False, True):
            with self.subTest(disconnect_capture_camera=disconnect_capture_camera), rig() as r:
                with immediate_session(r.engine) as db:
                    for camera_id in (2, 3):
                        db.add(Camera(id=camera_id, name=f"Test camera {camera_id}", nvr_host="unused",
                                      username="test", password="test", channel=camera_id))
                    db.flush()
                    for camera_id in (2, 3):
                        db.add(CameraProfile(camera_id=camera_id, ai_enabled=True, ai_fps=2, time_tracking=False))
                        r.manager.readers[camera_id] = CollectionReader(None)
                start(r.sink, r.incarnation)
                entered, release, processed = Event(), Event(), Event()

                def hold_commit(_connection):
                    if current_thread().name == "face-collection-writer":
                        entered.set()
                        if not release.wait(5):
                            raise RuntimeError("test did not release the capture commit")

                def disconnect_and_publish():
                    r.manager.get(2).online = False
                    if disconnect_capture_camera:
                        r.manager.get(1).online = False
                    r.frame(camera_id=3)
                    r.step()
                    processed.set()

                replacement = Thread(target=disconnect_and_publish)
                event.listen(r.engine, "commit", hold_commit)
                try:
                    for camera_id in (1, 2, 3):
                        r.frame(camera_id=camera_id)
                    r.step()
                    self.assertTrue(entered.wait(2))
                    initial = r.worker.state.camera(1)["tracking_generation"]
                    self.assertEqual(r.worker.state.camera(2)["frame_seq"], 1)
                    replacement.start()
                    self.assertTrue(processed.wait(2), "An unrelated camera waited for the capture commit")
                    self.assertIsNone(r.worker.state.camera(2))
                    self.assertEqual(r.worker.state.camera(3)["frame_seq"], 2)
                    if disconnect_capture_camera:
                        self.assertIsNone(r.worker.state.camera(1))
                finally:
                    release.set()
                    if replacement.ident is not None:
                        replacement.join(3)
                observed(lambda: samples(r.engine))
                if disconnect_capture_camera:
                    r.manager.get(1).online = True
                    r.frame()
                    def fresh_camera_state():
                        with patch("app.ai.worker.time.monotonic", return_value=r.mono):
                            r.worker.step()
                        return r.worker.state.camera(1)

                    self.assertNotEqual(observed(fresh_camera_state)["tracking_generation"], initial)

    def test_blocked_writer_does_not_delay_live_frames_and_stop_reports_queue_losses(self):
        with rig() as baseline:
            baseline.worker.collection_provider = None
            baseline_duration = baseline.produce(70)
            self.assertEqual(baseline.worker.state.camera(1)["frame_seq"], 70)
        with rig() as r:
            session = start(r.sink, r.incarnation)
            measured = []

            def produce():
                measured.append(r.produce(70))

            stopped = []
            producer = Thread(target=produce)
            stopper = Thread(target=lambda: stopped.append(r.sink.stop_session(session["session_id"])))
            try:
                with blocked_material(r.sink) as entered:
                    producer.start()
                    self.assertTrue(entered.wait(2))
                    producer.join(3)
                    self.assertFalse(producer.is_alive(), "Live inference waited on disk")
                    self.assertEqual(r.worker.state.camera(1)["frame_seq"], 70)
                    self.assertEqual(r.losses().get("QUEUE_FULL"), 6)
                    stopper.start()
                    observed(lambda: r.sink.capture_token(1, 1) is None)
            finally:
                producer.join(3)
                if stopper.ident is not None:
                    stopper.join(3)
            self.assertEqual(stopped[0]["state"], "STOPPED")
            self.assertEqual(stopped[0]["losses"], {"QUEUE_FULL": 6, "STOPPED": 63, "SESSION_INACTIVE": 1})
            self.assertEqual(samples(r.engine), [])
            self.assertEqual(r.sink.material.used_bytes, 0)
            print(f"70/70 identical live inputs per mode: off={1000 * baseline_duration:.1f} ms, "
                  f"on with blocked writer={1000 * measured[0]:.1f} ms; "
                  "queue saturation 6/70 (all deliberate pressure); stop discarded 64/70 queued/in-flight")

    def test_temporary_live_policy_drift_does_not_collect_under_original_baseline(self):
        with rig(owner_score=.75) as r:
            start(r.sink, r.incarnation)
            with r.sink.storage_guard():
                # SettingsRuntime publishes both values at the worker's batch boundary.
                r.config.min_recognition_confidence = .85
                r.recognition.configure_live_faces(.85, 48)
                r.frame()
                r.step()
                first = r.worker.state.camera(1)["tracks"][0]
                self.assertIn("LOW_FACE_SCORE", first["identity_reason_codes"])
                # Restore the pilot policy before the writer's first policy check.
                r.config.min_recognition_confidence = .60
                r.recognition.configure_live_faces(.60, 48)
                r.faces.output_vectors = [vector(-.1, 1.)]
                r.faces.observations = [face(aligned=CHECKER // 2 + 20)]
                r.frame()
                r.step()
            observed(lambda: any(row.seq == 2 for row in samples(r.engine)))
            self.assertEqual([row.seq for row in samples(r.engine)], [2])

    def test_same_input_preserves_live_votes_segments_and_model_work_with_collection(self):
        results = []
        for enabled in (False, True):
            with rig(owner_score=.62) as r:
                r.worker.collection_provider = (lambda: r.sink) if enabled else None
                if enabled:
                    start(r.sink, r.incarnation)
                overlay = []
                votes = []
                process_batch = r.recognition.process_batch

                def observe_votes(inputs):
                    outcomes = process_batch(inputs)
                    evidence = outcomes[0].detections[0].fresh_face_evidence
                    votes.append(evidence.supporting_frame_sequences)
                    return outcomes

                r.recognition.process_batch = observe_votes
                for frame_number in range(3):
                    r.faces.observations = [replace(face(), aligned=(CHECKER // 2 + 20 * frame_number))]
                    r.frame()
                    r.step()
                    overlay.append(r.worker.state.camera(1)["tracks"])
                r.worker.presence.flush()
                segments = read_snapshot(r.engine, lambda db: db.execute(select(
                    PresenceSegment.employee_id, PresenceSegment.camera_id, PresenceSegment.started_at,
                    PresenceSegment.last_seen_at, PresenceSegment.face_seen)).all())
                model_calls = (len(r.detector.calls), len(r.faces.crops), len(r.faces.chunks))
                results.append((overlay, segments, votes, model_calls))
                if enabled:
                    captured = observed(lambda: (rows if len(rows := samples(r.engine)) == 3 else None))
                    self.assertEqual([row.best_candidate_id for row in captured], [1, 1, 1])
                else:
                    self.assertEqual(samples(r.engine), [])
        self.assertEqual(results[0], results[1])
        overlay, segments, votes, calls = results[1]
        self.assertEqual([tracks[0]["employee_id"] for tracks in overlay], [None, None, 1])
        self.assertEqual([(row[0], row[1], row[4]) for row in segments], [(1, 1, True)])
        self.assertEqual(votes, [(1,), (1, 2), (1, 2, 3)])
        self.assertEqual(calls, (3, 3, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
