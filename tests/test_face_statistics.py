"""Recent face-attempt statistics: one counting core for the CLI window and the 15-minute buckets.

Synthetic outcomes only: no cameras, models, database or images.
Run: .venv/Scripts/python.exe tests/test_face_statistics.py
"""
import sys
import threading
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ai.face_probe import BUCKET_COUNT, OUTCOMES, FaceStatistics, ProbeWindow
from app.ai.face_quality import FaceQuality
from app.ai.recognition_service import DetectionResult, FaceEvidence, FrameOutcome

START = datetime(2026, 12, 8, 6, 0, 0, tzinfo=timezone.utc)
IDENTITY = ("camera-a", 3)
SIGNATURE = ("model", "alignment", (48, .6))
BBOX = (0., 0., .1, .1)


def evidence(*, reasons=(), candidate=None, score=0., confirmed=None):
    return FaceEvidence(
        frame_seq=1, received_at=START, received_mono=0., candidate_employee_id=candidate,
        candidate_employee_name="Never exported", score=score, runner_up_employee_id=None,
        runner_up_employee_name=None, runner_up_score=0., margin=score,
        quality=FaceQuality(100., .99, 90., True), store_revision=1,
        confirmed_employee_id=confirmed, confirmed_employee_name=None,
        supporting_frame_sequences=(), supporting_received_monos=(), supporting_received_ats=(),
        confirmed_at_mono=None, face_bbox=None, aligned_jpeg=None, reason_codes=reasons)


def track(track_id, face=None, reasons=()):
    return DetectionResult(track_id=track_id, employee_id=None, employee_name=None, confidence=None,
                           bbox=BBOX, state="unknown", fresh_face_evidence=face,
                           identity_reason_codes=reasons)


def frame(*tracks, deferred=0, unavailable=False):
    return FrameOutcome(observed_tracks=list(tracks), face_deferred=deferred, face_unavailable=unavailable)


FACES = {
    "no_face": lambda: evidence(reasons=("NO_FACE",)),
    "face_rejected": lambda: evidence(reasons=("FACE_TOO_SMALL", "BLURRY_FACE", "BAD_ALIGNMENT")),
    "no_match_available": lambda: evidence(reasons=("LOW_FACE_SCORE",)),
    "below_threshold": lambda: evidence(reasons=("LOW_FACE_SCORE",), candidate=1, score=.4),
    "pending": lambda: evidence(candidate=1, score=.8),
    "confirmed": lambda: evidence(candidate=1, score=.9, confirmed=1),
}


def sequence():
    """Every outcome once, one unavailable frame carrying a face that must not count, one measured zero."""
    return [
        frame(track(1, FACES["no_face"]()), track(2, FACES["face_rejected"]())),
        frame(track(1, FACES["no_match_available"]()), track(2, FACES["below_threshold"]())),
        frame(track(1, FACES["pending"]()), track(2, FACES["confirmed"]()), deferred=2),
        frame(track(1, FACES["confirmed"](), reasons=("FACE_MODEL_UNAVAILABLE",)), unavailable=True),
        frame(track(1)),
    ]


class Utc:
    def __call__(self):
        return START


def statistics(identity=IDENTITY, signature=SIGNATURE, now=0., threshold=.6):
    stats = FaceStatistics(Utc())
    stats.update({7: identity}, signature, threshold, now)
    return stats


def test_one_sequence_gives_identical_counters_in_cli_core_and_snapshot():
    window, stats = ProbeWindow(), statistics()
    for outcome in sequence():
        window.observe(outcome, .6)
        stats.observe(7, IDENTITY, outcome, 5.)
    cli, snap = window.report(), stats.snapshot(10.)[7]
    for key in ("frames", "unavailable_frames", "deferred", "attempts", "outcomes", "reasons", "threshold"):
        assert cli[key] == snap[key], key
    assert (snap["frames"], snap["unavailable_frames"], snap["deferred"], snap["attempts"]) == (5, 1, 2, 6)
    assert snap["outcomes"] == dict.fromkeys(OUTCOMES, 1)
    assert snap["state"] == "MEASURED" and snap["threshold"] == .6


def test_outcomes_partition_attempts_and_reasons_are_overlapping_detail():
    stats = statistics()
    for outcome in sequence():
        stats.observe(7, IDENTITY, outcome, 1.)
    snap = stats.snapshot(2.)[7]
    assert sum(snap["outcomes"].values()) == snap["attempts"] == 6
    assert snap["reasons"] == {
        "NO_FACE": 1, "FACE_TOO_SMALL": 1, "BLURRY_FACE": 1, "BAD_ALIGNMENT": 1, "LOW_FACE_SCORE": 2,
        "FACE_MODEL_UNAVAILABLE": 1}
    assert sum(snap["reasons"].values()) == 7 != snap["attempts"], "details are never a face count"
    # Twelve confirmed attempts on one track are 12 attempts, not twelve people.
    for _ in range(12):
        stats.observe(7, IDENTITY, frame(track(1, FACES["confirmed"]())), 3.)
    assert stats.snapshot(4.)[7]["outcomes"]["confirmed"] == 13


def test_snapshot_exposes_no_names_images_or_vectors():
    stats = statistics()
    for outcome in sequence():
        stats.observe(7, IDENTITY, outcome, 1.)
    snap = stats.snapshot(2.)[7]
    assert set(snap) == {
        "camera_id", "camera_incarnation", "source_revision", "window_start", "window_seconds",
        "threshold", "frames", "unavailable_frames", "deferred", "attempts", "outcomes", "reasons", "state"}
    assert "Never exported" not in repr(snap)


def test_buckets_expire_after_fifteen_minutes_without_new_frames_and_restart_opens_a_new_window():
    stats = statistics(now=0.)
    stats.observe(7, IDENTITY, frame(track(1, FACES["confirmed"]())), 10.)           # minute 0
    stats.observe(7, IDENTITY, frame(track(1, FACES["no_face"]())), 14 * 60 + 10.)   # minute 14
    inside = stats.snapshot(14 * 60 + 59.)[7]
    assert inside["frames"] == 2 and inside["window_seconds"] == 14 * 60 + 59
    assert inside["window_start"] == "2026-12-08T06:00:00+00:00"
    edge = stats.snapshot(15 * 60 + 1.)[7]  # minute 0 has just left the window; nothing was observed since
    assert edge["frames"] == 1 and edge["outcomes"]["confirmed"] == 0 and edge["outcomes"]["no_face"] == 1
    assert edge["window_start"] == "2026-12-08T06:01:00+00:00" and edge["window_seconds"] == 14 * 60 + 1
    empty = stats.snapshot(30 * 60.)[7]
    assert empty["frames"] == 0 and empty["state"] == "NO_MEASUREMENT" and empty["attempts"] == 0
    assert empty["window_seconds"] <= BUCKET_COUNT * 60
    restarted = FaceStatistics(lambda: datetime(2026, 12, 8, 6, 31, tzinfo=timezone.utc))
    assert restarted.snapshot(0.) == {}, "A restart starts without any inherited numbers"
    restarted.update({7: IDENTITY}, SIGNATURE, .6, 0.)
    fresh = restarted.snapshot(1.)[7]
    assert fresh["frames"] == 0 and fresh["window_start"] == "2026-12-08T06:31:00+00:00"


def test_long_run_keeps_at_most_fifteen_buckets():
    stats = statistics()
    for minute in range(200):
        stats.observe(7, IDENTITY, frame(track(1, FACES["pending"]())), minute * 60. + 1.)
        assert len(stats._windows[7].buckets) <= BUCKET_COUNT
    snap = stats.snapshot(199 * 60. + 2.)[7]
    assert snap["frames"] == BUCKET_COUNT and snap["window_seconds"] <= BUCKET_COUNT * 60


def test_skipped_batch_no_model_and_unavailable_gallery_differ_from_measured_zero():
    def state(*outcomes, skipped=0):
        stats = statistics()
        for outcome in outcomes:
            stats.observe(7, IDENTITY, outcome, 1.)
        for _ in range(skipped):
            stats.skipped(7, IDENTITY, 1.)
        return stats.snapshot(2.)[7]

    never = state()
    assert (never["state"], never["frames"], never["unavailable_frames"]) == ("NO_MEASUREMENT", 0, 0)
    zero = state(frame(track(1)))
    assert (zero["state"], zero["frames"], zero["unavailable_frames"], zero["attempts"]) == ("MEASURED", 1, 0, 0)
    batch = state(skipped=3)
    assert (batch["state"], batch["frames"], batch["unavailable_frames"], batch["attempts"]) == (
        "NO_MEASUREMENT", 3, 3, 0)
    for code in ("FACE_MODEL_UNAVAILABLE", "GALLERY_UNAVAILABLE", "FACE_MODEL_MISMATCH"):
        blocked = state(frame(track(1, FACES["confirmed"](), reasons=(code,))), frame(track(1), unavailable=True))
        assert (blocked["state"], blocked["frames"], blocked["unavailable_frames"], blocked["attempts"]) == (
            "NO_MEASUREMENT", 2, 2, 0), code
        assert blocked["reasons"][code] == 1 and blocked["outcomes"]["confirmed"] == 0
    mixed = state(frame(track(1), unavailable=True), frame(track(1)))
    assert (mixed["state"], mixed["frames"], mixed["unavailable_frames"]) == ("MEASURED", 2, 1)


def test_threshold_or_model_change_opens_a_new_window_with_a_new_start_mark():
    stats = statistics(now=0.)
    stats.observe(7, IDENTITY, frame(track(1, FACES["confirmed"]())), 30.)
    before = stats.snapshot(60.)[7]
    assert before["attempts"] == 1 and before["threshold"] == .6
    for changed in (("model", "alignment", (48, .7)), ("other-model", "alignment", (48, .6))):
        stats.update({7: IDENTITY}, SIGNATURE, .6, 61.)
        assert stats.snapshot(62.)[7]["attempts"] == 1, "unchanged policy keeps the window"
        stats.update({7: IDENTITY}, changed, .7, 120.)
        after = stats.snapshot(121.)[7]
        assert after["frames"] == 0 and after["attempts"] == 0 and after["threshold"] == .7
        assert after["window_seconds"] == 1.0, "The window starts at the change, not 15 minutes back"
        stats.observe(7, IDENTITY, frame(track(1, FACES["confirmed"]())), 121.)
        assert stats.snapshot(122.)[7]["attempts"] == 1
        stats.update({7: IDENTITY}, SIGNATURE, .6, 130.)  # back to the old policy is still a new window
        assert stats.snapshot(131.)[7]["attempts"] == 0
        stats.observe(7, IDENTITY, frame(track(1, FACES["confirmed"]())), 131.)


def test_replaced_or_removed_camera_never_leaks_numbers_under_a_new_identity():
    stats = statistics()
    stats.observe(7, IDENTITY, frame(track(1, FACES["confirmed"]())), 5.)
    replaced = ("camera-b", 3)
    stats.update({7: replaced}, SIGNATURE, .6, 10.)
    stats.observe(7, IDENTITY, frame(track(1, FACES["confirmed"]())), 11.)  # late result of the old instance
    stats.skipped(7, IDENTITY, 11.)
    snap = stats.snapshot(12.)[7]
    assert snap["camera_incarnation"] == "camera-b" and snap["frames"] == 0 and snap["attempts"] == 0
    stats.observe(7, replaced, frame(track(1, FACES["no_face"]())), 13.)
    assert stats.snapshot(14.)[7]["outcomes"]["no_face"] == 1
    stats.update({7: ("camera-b", 4)}, SIGNATURE, .6, 15.)  # new source revision of the same instance
    assert stats.snapshot(16.)[7]["frames"] == 0
    stats.observe(7, ("camera-b", 4), frame(track(1, FACES["pending"]())), 17.)
    stats.update({}, SIGNATURE, .6, 18.)  # camera left AI
    assert stats.snapshot(19.) == {}
    stats.observe(7, ("camera-b", 4), frame(track(1, FACES["pending"]())), 20.)
    assert stats.snapshot(21.) == {}, "A removed camera is not resurrected by a late frame"
    stats.update({7: ("camera-b", 4)}, SIGNATURE, .6, 22.)
    assert stats.snapshot(23.)[7]["frames"] == 0, "The same id coming back starts empty"


class CountingTrack:
    """A track that counts how often the hot path reads it."""
    reads = 0

    def __init__(self, face):
        self._face = face

    @property
    def identity_reason_codes(self):
        type(self).reads += 1
        return ()

    @property
    def fresh_face_evidence(self):
        type(self).reads += 1
        return self._face


def test_hot_path_cost_is_proportional_to_observed_tracks_and_does_not_grow_with_history():
    face = FACES["confirmed"]()
    stats = statistics()
    quiet = frame(*(CountingTrack(face) for _ in range(5)))
    for second in range(2000):
        stats.observe(7, IDENTITY, quiet, second * .25)
    CountingTrack.reads = 0
    stats.observe(7, IDENTITY, frame(*(CountingTrack(face) for _ in range(3))), 600.)
    three = CountingTrack.reads
    CountingTrack.reads = 0
    stats.observe(7, IDENTITY, frame(*(CountingTrack(face) for _ in range(30))), 600.)
    thirty = CountingTrack.reads
    assert thirty == 10 * three, "Work is linear in observed tracks and independent of recorded history"
    stats.observe(7, IDENTITY, frame(), 600.)
    CountingTrack.reads = 0
    stats.observe(7, IDENTITY, frame(), 601.)
    assert CountingTrack.reads == 0, "A frame without tracks touches nothing"


def test_steady_state_observation_allocates_nothing_that_grows():
    outcomes = [frame(track(1, FACES["confirmed"]()), track(2, FACES["below_threshold"]())),
                frame(track(1)), frame(track(1, FACES["no_face"]()), deferred=1)]
    stats = statistics()
    for index in range(300):
        stats.observe(7, IDENTITY, outcomes[index % 3], 1.)
    tracemalloc.start()
    try:
        before = tracemalloc.take_snapshot()
        for index in range(30000):
            stats.observe(7, IDENTITY, outcomes[index % 3], 1.)
        after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()
    growth = sum(stat.size_diff for stat in after.compare_to(before, "filename")
                 if "face_probe.py" in str(stat.traceback))
    assert growth < 4096, growth
    assert stats.snapshot(2.)[7]["frames"] == 30300


def test_concurrent_reads_always_see_consistent_partitions():
    stats = statistics()
    stop, failures = threading.Event(), []

    def read():
        while not stop.is_set():
            snap = stats.snapshot(5.).get(7)
            if snap is not None and (sum(snap["outcomes"].values()) != snap["attempts"]
                                     or snap["unavailable_frames"] > snap["frames"]):
                failures.append(snap)

    reader = threading.Thread(target=read)
    reader.start()
    try:
        for index in range(5000):
            stats.observe(7, IDENTITY, sequence()[index % 5], 5.)
    finally:
        stop.set()
        reader.join()
    assert not failures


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
            print("FAIL", case.__name__)
            traceback.print_exc()
    print(f"{len(cases) - failed}/{len(cases)} passed")
    raise SystemExit(bool(failed))
