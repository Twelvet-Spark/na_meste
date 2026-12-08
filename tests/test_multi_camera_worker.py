"""Deterministic worker admission, deadline and bounded telemetry contracts."""
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ai.face_probe import FaceProbe, FaceStatistics
from app.ai.face_quality import FaceQuality
from app.ai.recognition_service import FaceEvidence
from app.ai.scheduler import DeadlineScheduler
from app.ai.inference_metrics import InferenceMetrics
from app.config import settings
from app.database.database import immediate_session
from app.database.models import Camera, CameraProfile
from sqlalchemy.orm import Session
from attendance_test_support import Clock, FRAME, BufferedReader, database, step, worker_for


def test_deadlines_skip_missed_slots_without_catchup_and_respect_limits():
    scheduler = DeadlineScheduler(4)
    scheduler.retain(range(1, 11), 0.)
    first = scheduler.select(range(1, 11), 0.)
    assert first == [1, 2, 3, 4]
    assert scheduler.advance(1, 10., .351) == 3
    assert abs(scheduler.deadlines[1] - .4) < 1e-9
    for camera_id in first[1:]:
        scheduler.advance(camera_id, 5., .01)
    second = scheduler.select(range(1, 11), .01)
    assert second == [5, 6, 7, 8]
    for camera_id in second:
        scheduler.advance(camera_id, 5., .02)
    assert scheduler.select(range(1, 11), .02) == [9, 10]
    assert 1 not in scheduler.select(range(1, 11), .399)
    assert scheduler.delay(.399, .01) == 0.  # cameras9/10 are still due
    scheduler.retain([1], .399)
    assert 0 < scheduler.delay(.399, .01) <= .001000001


def test_rotating_ties_do_not_starve_and_never_duplicate_cameras():
    scheduler = DeadlineScheduler(2)
    scheduler.retain([1, 2, 3, 4, 5], 10.)
    seen = []
    for _ in range(3):
        selected = scheduler.select([1, 2, 2, 3, 4, 5], 10.)
        assert len(selected) <= 2 and len(set(selected)) == len(selected)
        seen.extend(selected)
        for camera_id in selected:
            scheduler.advance(camera_id, 5., 10.)
    assert seen == [1, 2, 3, 4, 5]


def test_early_analysis_fps_is_a_real_ten_second_window_not_extrapolation():
    metrics = InferenceMetrics()
    metrics.configure(1, 5., 0.)
    metrics.complete(1, .05, .1, started_mono=.08)
    view = metrics.snapshot(1, .2)
    assert view["processed_fps_10s"] == .1
    assert abs(view["queue_age_seconds"] - .03) < 1e-9
    assert abs(view["processing_seconds"] - .02) < 1e-9
    assert abs(view["completion_age_seconds"] - .05) < 1e-9


def test_capacity_hysteresis_latency_and_retention_use_real_completions():
    metrics = InferenceMetrics()
    metrics.configure(1, 5., 0.)
    metrics.snapshot(1, 0.)
    assert metrics.snapshot(1, 10.)["reason_codes"] == ["CAPACITY_DEGRADED"]
    for index in range(51, 151):
        now = index / 5.
        metrics.complete(1, now - .05, now, face_deferred=1, stage_times_ms={"person": 5.})
        view = metrics.snapshot(1, now)
    assert view["reason_codes"] == [] and view["processed_fps_10s"] >= 4.5
    assert abs(view["completion_age_p95_seconds"] - .05) < 1e-9
    assert view["face_deferred"] == 100 and view["stage_times_ms"] == {"person": 5.}
    metrics.pending(1, 30.)
    assert metrics.snapshot(1, 30.25)["pending_age_seconds"] == .25
    assert metrics.snapshot(1, 100.)["completion_age_p95_seconds"] is None
    metrics.drop(1)
    assert metrics.snapshots(100.) == {}


def contexts(clock):
    return patch("app.ai.worker.time.monotonic", side_effect=clock.monotonic)


def publish(manager, clock, camera_id=1, stream="stream-a"):
    reader = manager.get(camera_id)
    reader.buffer.put(FRAME, stream_id=stream, source_revision=reader.source_revision,
                      received_at=clock.utc, received_mono=clock.mono)


def test_local_probe_observes_only_the_requested_camera():
    with TemporaryDirectory() as directory, database() as (engine, service):
        path = Path(directory)
        clock = Clock()
        worker, manager, observations = worker_for(engine, service, clock)
        worker._face_probe = FaceProbe(path)
        (path / "request.json").write_text(json.dumps({
            "id": "a" * 32, "camera": 2, "expires": time.time() + 5,
        }), encoding="utf-8")
        observations.y = .45
        publish(manager, clock, camera_id=1)
        publish(manager, clock, camera_id=2)
        a = contexts(clock)
        with a:
            assert worker.step()
            assert worker.state.camera(1)["people_count"] == 1
            assert worker.state.camera(2)["people_count"] == 1
            clock.advance(60.)
            worker.step()
        result = json.loads((path / "reply.json").read_text(encoding="utf-8"))
        assert result["state"] == "done" and result["camera"] == 2
        assert result["frames"] == 1 and result["outcomes"]["no_face"] == 1
        assert result["metrics"] == {}


def test_replacement_during_native_inference_publishes_no_old_boxes_or_probe_samples():
    with TemporaryDirectory() as directory, database() as (engine, service):
        clock = Clock()
        worker, manager, observations = worker_for(engine, service, clock)
        path = Path(directory)
        worker._face_probe = FaceProbe(path)
        (path / "request.json").write_text(json.dumps({
            "id": "b" * 32, "camera": 1, "expires": time.time() + 5,
        }), encoding="utf-8")
        observations.y = .3
        publish(manager, clock)
        original = worker.service.process_batch
        def replace_reader(inputs):
            outcomes = original(inputs)
            replacement = BufferedReader()
            manager.readers[1] = replacement
            publish(manager, clock, stream="replacement")
            return outcomes
        a = contexts(clock)
        with a, patch.object(worker.service, "process_batch", side_effect=replace_reader):
            assert worker.step()
            clock.advance(60.)
            # Close the probe without processing the replacement reader.
            worker._face_probe.tick(clock.mono)
        result = json.loads((path / "reply.json").read_text(encoding="utf-8"))
        assert result["frames"] == 0 and result["attempts"] == 0
        assert worker.state.camera(1) is None
        assert 1 not in worker.service._trackers


def test_newer_slot_is_refreshed_at_admission_and_batch_failures_are_rate_limited():
    with database() as (engine, service):
        clock = Clock()
        worker, manager, observations = worker_for(engine, service, clock)
        observations.y = .3
        publish(manager, clock)
        captured = []
        original_read = worker._read_configurations
        calls = 0
        def read():
            nonlocal calls
            calls += 1
            result = original_read()
            if calls == 2:
                publish(manager, clock)
            return result
        def fail(inputs):
            captured.extend(inputs)
            raise RuntimeError("controlled batch failure")
        a = contexts(clock)
        with a, patch.object(worker, "_read_configurations", side_effect=read), \
                patch.object(worker.service, "process_batch", side_effect=fail) as inference:
            import logging
            from unittest import TestCase
            with TestCase().assertLogs("app.ai.worker", level=logging.ERROR):
                assert worker.step()
            assert captured[0].packet.seq == 2
            publish(manager, clock)
            assert worker.step() is False and inference.call_count == 1
        with patch("app.ai.worker.time.monotonic", side_effect=clock.monotonic):
            assert worker.inference_snapshot()[1]["reason_codes"] == ["AI_UNAVAILABLE"]


def test_ten_cameras_are_batched_once():
    with database() as (engine, service):
        clock = Clock()
        with patch.object(settings, "ai_batch_size", 4):
            worker, manager, observations = worker_for(engine, service, clock)
        with immediate_session(engine) as db:
            for camera_id in range(3, 11):
                db.add(Camera(id=camera_id, name=f"Fixture {camera_id}", nvr_host="unused",
                              username="test", password="test", channel=camera_id))
                db.flush()
                db.add(CameraProfile(camera_id=camera_id, ai_enabled=True, time_tracking=False, revision=0))
                reader = BufferedReader()
                reader.source_revision = 1
                manager.readers[camera_id] = reader
        observations.y = .3
        batches = []
        original = worker.service.process_batch
        def capture(inputs):
            batches.append([item.camera_id for item in inputs])
            return original(inputs)
        a = contexts(clock)
        with a, patch.object(settings, "ai_fps", 5.), \
                patch.object(worker.service, "process_batch", side_effect=capture):
            for camera_id in manager.reader_ids():
                publish(manager, clock, camera_id)
            for _ in range(3):
                assert worker.step()
            admitted = [camera_id for batch in batches for camera_id in batch]
            assert len(admitted) == len(set(admitted)) == 10 and set(admitted) == set(range(1, 11))
            assert all(len(batch) <= 4 for batch in batches)
            assert all(worker.state.camera(camera_id)["people_count"] == 1
                       for camera_id in range(1, 11))

def interior_camera(engine, manager, camera_id, **profile):
    with immediate_session(engine) as db:
        db.add(Camera(id=camera_id, name=f"Fixture {camera_id}", nvr_host="unused",
                      username="test", password="test", channel=camera_id))
        db.flush()
        db.add(CameraProfile(camera_id=camera_id, revision=0, time_tracking=False,
                             **dict(dict(ai_enabled=True), **profile)))
    reader = BufferedReader()
    reader.source_revision = 1
    manager.readers[camera_id] = reader


def run_rounds(worker, manager, clock, batches, advances):
    original = worker.service.process_batch

    def capture(inputs):
        batches.append([item.camera_id for item in inputs])
        return original(inputs)

    a = contexts(clock)
    with a, patch.object(settings, "ai_fps", 5.), \
            patch.object(worker.service, "process_batch", side_effect=capture):
        for seconds in advances:
            clock.advance(seconds)
            for camera_id in manager.reader_ids():
                publish(manager, clock, camera_id)
            while worker.step():
                pass


def test_camera_with_ai_switched_off_is_never_submitted_but_stays_online():
    with database() as (engine, service):
        clock = Clock()
        worker, manager, observations = worker_for(engine, service, clock)
        interior_camera(engine, manager, 3, ai_enabled=False)
        interior_camera(engine, manager, 4)
        observations.y = .3
        batches = []
        run_rounds(worker, manager, clock, batches, [.1, .1])
        admitted = {camera_id for batch in batches for camera_id in batch}
        assert admitted == {1, 2, 4}, admitted
        assert worker.state.camera(3) is None


def test_interior_camera_runs_at_its_own_ai_rate():
    with database() as (engine, service):
        clock = Clock()
        worker, manager, observations = worker_for(engine, service, clock)
        interior_camera(engine, manager, 3)
        interior_camera(engine, manager, 4, ai_fps=2.)
        observations.y = .3
        batches = []
        run_rounds(worker, manager, clock, batches, [.1])
        assert {3, 4} <= {camera_id for batch in batches for camera_id in batch}
        batches.clear()
        # 0.3 s later the 5 FPS camera is due again (0.2 s); the 2 FPS camera (0.5 s) is not.
        run_rounds(worker, manager, clock, batches, [.3])
        second = {camera_id for batch in batches for camera_id in batch}
        assert 3 in second and 4 not in second, second
        batches.clear()
        run_rounds(worker, manager, clock, batches, [.25])
        assert 4 in {camera_id for batch in batches for camera_id in batch}




class RecordingPresence:
    """Presence sink double: records what the worker reports; storage has its own recorder tests."""
    def __init__(self, engine):
        self.engine = engine
        self.observed = []

    def observe(self, camera_id, employee_id, source, observed_at):
        self.observed.append((camera_id, employee_id, source))

    def has_employee_work(self, employee_id):
        return False

    def has_camera_work(self, camera_id):
        return False


def confirmed_face(packet, employee_id):
    name = f"Employee {employee_id}"
    return FaceEvidence(
        frame_seq=packet.seq, received_at=packet.received_at, received_mono=packet.received_mono,
        candidate_employee_id=employee_id, candidate_employee_name=name, score=.91,
        runner_up_employee_id=None, runner_up_employee_name=None, runner_up_score=0., margin=.91,
        quality=FaceQuality(100., .99, 90., True), store_revision=7,
        confirmed_employee_id=employee_id, confirmed_employee_name=name,
        supporting_frame_sequences=(packet.seq,), supporting_received_monos=(packet.received_mono,),
        supporting_received_ats=(packet.received_at,), confirmed_at_mono=packet.received_mono,
        face_bbox=None, aligned_jpeg=None, reason_codes=())


class ScriptedFaces:
    """The verdicts a face model would have produced, injected over the real tracker outcome."""
    def __init__(self, worker):
        self.verdicts = {}
        original = worker.service.process_batch

        def process(inputs):
            outcomes = original(inputs)
            for item, outcome in zip(inputs, outcomes):
                people = {id(person): person for person in outcome.detections + outcome.observed_tracks}
                for person in people.values():
                    verdict = self.verdicts.get((item.camera_id, person.track_id),
                                                self.verdicts.get((item.camera_id, None)))
                    if verdict is None:
                        continue
                    employee_id = verdict.get("employee")
                    if employee_id is not None:
                        person.employee_id, person.employee_name = employee_id, f"Employee {employee_id}"
                        if verdict.get("evidence", True):
                            person.fresh_face_evidence = confirmed_face(item.packet, employee_id)
                    person.association_uncertain = verdict.get("uncertain", False)
                    person.identity_reason_codes = tuple(verdict.get("reasons", ()))
            return outcomes

        worker.service.process_batch = process

    def set(self, camera_id, track_id=None, **verdict):
        """`track_id=None` applies to every track of the camera that has no verdict of its own."""
        self.verdicts[(camera_id, track_id)] = verdict

    def clear(self, camera_id, track_id=None):
        self.verdicts.pop((camera_id, track_id), None)


def tracking_worker(engine, clock):
    worker, manager, observations = worker_for(engine, RecordingPresence(engine), clock)
    return worker, manager, observations, ScriptedFaces(worker)


def tick(worker, manager, clock, *camera_ids, advance=.25):
    for camera_id in camera_ids:
        publish(manager, clock, camera_id)
    a = contexts(clock)
    with a:
        while worker.step():
            pass
    clock.advance(advance)


def test_face_identity_is_sticky_cleared_by_uncertainty_or_gallery_loss_and_replaced_only_by_another_face():
    with database() as (engine, _presence):
        clock = Clock()
        worker, manager, _observations, faces = tracking_worker(engine, clock)

        def frame(**verdict):
            faces.clear(1)
            if verdict:
                faces.set(1, **verdict)
            before = len(worker.presence.observed)
            tick(worker, manager, clock, 1)
            return worker.presence.observed[before:]

        assert frame() == []
        assert frame(employee=1) == [(1, 1, "FACE")]
        assert frame() == [(1, 1, "FACE")], "A track keeps its face identity after the face disappears"
        assert frame(uncertain=True) == []
        assert frame() == [], "An uncertain association drops the identity for good"
        assert frame(employee=1) == [(1, 1, "FACE")]
        assert frame(reasons=("GALLERY_CHANGED",)) == []
        assert frame() == []
        assert frame(employee=1) == [(1, 1, "FACE")]
        assert frame(reasons=("GALLERY_UNAVAILABLE",)) == []
        assert frame(employee=1) == [(1, 1, "FACE")]
        assert frame(employee=2) == [(1, 2, "FACE")]
        assert frame() == [(1, 2, "FACE")], "Only a different confirmed face replaces the identity"


def test_presence_is_observed_only_on_time_tracking_cameras_and_toggling_never_resets_tracking():
    with database() as (engine, _presence):
        with immediate_session(engine) as db:
            db.get(CameraProfile, 2).time_tracking = False
        clock = Clock()
        worker, manager, _observations, faces = tracking_worker(engine, clock)
        faces.set(1, employee=1)
        faces.set(2, employee=1)
        tick(worker, manager, clock, 1, 2)
        assert worker.presence.observed == [(1, 1, "FACE")]
        assert worker.state.camera(2)["tracks"][0]["employee_id"] == 1, "Still shown, just not counted"
        generation = worker.service._generations[2]
        with immediate_session(engine) as db:
            db.get(CameraProfile, 2).time_tracking = True
            db.get(CameraProfile, 1).time_tracking = False
        worker.presence.observed.clear()
        tick(worker, manager, clock, 1, 2)
        assert worker.presence.observed == [(2, 1, "FACE")]
        assert worker.service._generations[2] == generation, "Toggling time tracking must not reset a camera"


def test_track_identity_ends_with_an_expired_track_and_with_a_camera_reset():
    with database() as (engine, _presence):
        clock = Clock()
        worker, manager, observations, faces = tracking_worker(engine, clock)
        faces.set(1, employee=1)
        step(worker, manager, observations, clock, .25)
        faces.clear(1)
        assert [key for key in worker._identities if key[0] == 1]
        for _ in range(16):
            step(worker, manager, observations, clock, None)
        assert not [key for key in worker._identities if key[0] == 1], "An expired track drops its identity"
        faces.set(1, employee=1)
        step(worker, manager, observations, clock, .25)
        faces.clear(1)
        assert any(item.employee_id == 1 for item in worker._identities.values())
        reported = len(worker.presence.observed)
        step(worker, manager, observations, clock, .25, stream="source-b")
        assert not any(item.employee_id for item in worker._identities.values())
        assert len(worker.presence.observed) == reported, "A new stream starts unidentified"


def statistics_worker(engine, clock):
    worker, manager, observations, faces = tracking_worker(engine, clock)
    worker._face_statistics = FaceStatistics(clock.utcnow)
    return worker, manager, observations, faces


def snapshot(worker, clock, camera_id=1):
    with contexts(clock):
        return worker.face_statistics_snapshot().get(camera_id)


def test_worker_snapshot_equals_the_cli_probe_for_the_same_window_and_sums_to_attempts():
    with TemporaryDirectory() as directory, database() as (engine, _presence):
        clock = Clock()
        worker, manager, _observations, faces = statistics_worker(engine, clock)
        path = Path(directory)
        worker._face_probe = FaceProbe(path)
        (path / "request.json").write_text(json.dumps({
            "id": "c" * 32, "camera": 1, "expires": time.time() + 5}), encoding="utf-8")
        script = [dict(employee=1), dict(employee=1), {}, dict(reasons=("GALLERY_UNAVAILABLE",))]
        for verdict in script:
            faces.clear(1)
            if verdict:
                faces.set(1, **verdict)
            tick(worker, manager, clock, 1)
        stats = snapshot(worker, clock)
        clock.advance(60.)
        with contexts(clock):
            worker.step()
        cli = json.loads((path / "reply.json").read_text(encoding="utf-8"))
        assert cli["state"] == "done"
        for key in ("frames", "unavailable_frames", "deferred", "attempts", "outcomes", "reasons"):
            assert cli[key] == stats[key], key
        assert (stats["frames"], stats["unavailable_frames"], stats["attempts"]) == (4, 1, 3)
        assert stats["outcomes"]["confirmed"] == 2 and stats["outcomes"]["no_face"] == 1
        assert sum(stats["outcomes"].values()) == stats["attempts"]
        assert stats["state"] == "MEASURED" and stats["reasons"] == {"NO_FACE": 1, "GALLERY_UNAVAILABLE": 1}
        assert stats["window_seconds"] > 0 and stats["window_start"].endswith("+00:00")
        assert stats["camera_id"] == 1 and stats["threshold"] == worker.service.min_confidence


def test_statistics_exist_only_for_ai_cameras_among_120_and_never_report_no_ai_zeros():
    with database() as (engine, _presence):
        clock = Clock()
        with patch.object(settings, "ai_batch_size", 16):
            worker, manager, observations, _faces = statistics_worker(engine, clock)
        enabled = {1, 2}
        for camera_id in range(3, 121):
            on = camera_id % 3 == 0
            interior_camera(engine, manager, camera_id, ai_enabled=on)
            if on:
                enabled.add(camera_id)
        assert len(manager.reader_ids()) == 120 and len(enabled) == 42
        observations.y = .3
        run_rounds(worker, manager, clock, [], [.3, .3, .3])
        with contexts(clock):
            result = worker.face_statistics_snapshot()
        assert set(result) == enabled, "Cameras without AI have no entry, not a measured zero"
        assert all(item["state"] == "MEASURED" and item["frames"] >= 1 for item in result.values())
        assert all(item["attempts"] == sum(item["outcomes"].values()) for item in result.values())


def test_statistics_do_not_depend_on_face_collection_being_enabled():
    results = []
    for enabled in (False, True):
        with database() as (engine, _presence), patch.object(settings, "face_collection_enabled", enabled):
            clock = Clock()
            worker, manager, _observations, faces = statistics_worker(engine, clock)
            if enabled:
                worker.collection_provider = lambda: SimpleNamespace(capture_token=lambda *args: None)
            faces.set(1, employee=1)
            tick(worker, manager, clock, 1, 2)
            tick(worker, manager, clock, 1, 2)
            item = snapshot(worker, clock)
            results.append({key: item[key] for key in ("frames", "attempts", "outcomes", "reasons", "state")})
    assert results[0] == results[1] and results[0]["outcomes"]["confirmed"] == 2


def test_replaced_disabled_or_deleted_camera_does_not_leak_old_numbers():
    with database() as (engine, _presence):
        clock = Clock()
        worker, manager, _observations, faces = statistics_worker(engine, clock)
        manager.readers[1].source_incarnation = "instance-1"
        faces.set(1, employee=1)
        for _ in range(3):
            tick(worker, manager, clock, 1, 2)
        old = snapshot(worker, clock)
        assert old["camera_incarnation"] == "instance-1" and old["attempts"] == 3
        replacement = BufferedReader()
        replacement.source_incarnation = "instance-2"
        manager.readers[1] = replacement
        faces.clear(1)
        clock.advance(2.)
        publish(manager, clock, 1, stream="instance-2")
        publish(manager, clock, 2)
        with contexts(clock):
            while worker.step():
                pass
        new = snapshot(worker, clock)
        assert new["camera_incarnation"] == "instance-2"
        assert (new["frames"], new["attempts"], new["outcomes"]["confirmed"]) == (1, 1, 0)
        assert new["window_start"] > old["window_start"]
        with immediate_session(engine) as db:
            profile = db.get(CameraProfile, 2)
            profile.time_tracking, profile.ai_enabled = False, False
        tick(worker, manager, clock, 1, 2)
        assert snapshot(worker, clock, 2) is None
        with immediate_session(engine) as db:
            db.get(CameraProfile, 2).ai_enabled = True
        tick(worker, manager, clock, 1, 2)
        assert snapshot(worker, clock, 2)["frames"] == 1, "Re-enabling starts a fresh window"
        del manager.readers[2]
        tick(worker, manager, clock, 1)
        assert snapshot(worker, clock, 2) is None and snapshot(worker, clock, 1) is not None


def test_changing_the_threshold_opens_a_new_window_and_a_restart_starts_empty():
    with database() as (engine, _presence):
        clock = Clock()
        worker, manager, _observations, faces = statistics_worker(engine, clock)
        faces.set(1, employee=1)
        for _ in range(3):
            tick(worker, manager, clock, 1)
        before = snapshot(worker, clock)
        assert before["attempts"] == 3 and before["threshold"] == worker.service.min_confidence
        clock.advance(2.)
        with worker.batch_boundary:
            worker.service.configure_live_faces(.75, worker.service.live_face_min_size)
        tick(worker, manager, clock, 1)
        after = snapshot(worker, clock)
        assert after["threshold"] == .75 and (after["frames"], after["attempts"]) == (1, 1)
        assert after["window_start"] > before["window_start"]
        restarted, manager2, _observations2, _faces2 = statistics_worker(engine, clock)
        assert snapshot(restarted, clock) is None, "A new worker never inherits counters"


def test_batch_failure_and_missing_face_model_are_unavailable_not_measured_zero():
    import logging
    from unittest import TestCase
    with database() as (engine, _presence):
        clock = Clock()
        worker, manager, _observations, _faces = statistics_worker(engine, clock)
        publish(manager, clock)
        with contexts(clock), patch.object(worker.service, "process_batch", side_effect=RuntimeError("no batch")), \
                TestCase().assertLogs("app.ai.worker", level=logging.ERROR):
            assert worker.step()
        failed = snapshot(worker, clock)
        assert (failed["state"], failed["frames"], failed["unavailable_frames"], failed["attempts"]) == (
            "NO_MEASUREMENT", 1, 1, 0)
    with database() as (engine, _presence):
        clock = Clock()
        worker, manager, _observations, _faces = statistics_worker(engine, clock)
        assert snapshot(worker, clock) is None
        worker.service.faces = None
        tick(worker, manager, clock, 1)
        missing = snapshot(worker, clock)
        assert missing["state"] == "NO_MEASUREMENT"
        assert missing["unavailable_frames"] == missing["frames"] == 1 and missing["attempts"] == 0
        assert missing["reasons"] == {"FACE_MODEL_UNAVAILABLE": 1}


def test_a_frame_without_people_is_a_measured_zero():
    with database() as (engine, _presence):
        clock = Clock()
        worker, manager, observations, _faces = statistics_worker(engine, clock)
        observations.y = None
        tick(worker, manager, clock, 1)
        zero = snapshot(worker, clock)
        assert (zero["state"], zero["frames"], zero["unavailable_frames"], zero["attempts"]) == ("MEASURED", 1, 0, 0)

if __name__ == "__main__":
    import traceback
    cases = [value for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]
    failed = 0
    for case in cases:
        try:
            case()
            print("PASS", case.__name__)
        except Exception:
            failed += 1
            traceback.print_exc()
    print(f"{len(cases)-failed}/{len(cases)} passed")
    raise SystemExit(bool(failed))
