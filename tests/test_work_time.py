"""Pure per-day work-time computation: segment union, bridging, day clipping.

Run: .venv/Scripts/python.exe tests/test_work_time.py
"""
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.work_time import Mark, Span, compute_day

TESTS = []
LOWER = datetime(2026, 3, 10)
UPPER = LOWER + timedelta(days=1)
H = timedelta(hours=1)
M = timedelta(minutes=1)


def test(fn):
    TESTS.append(fn)
    return fn


def at(hours, minutes=0):
    return LOWER + timedelta(hours=hours, minutes=minutes)


def seg(start, end, *, face=True, camera=1):
    return Mark(start, end, face, camera)


def ms(delta):
    return int(delta.total_seconds() * 1000)


def day(*, segments=(), as_of=None):
    return compute_day(segments=list(segments), lower=LOWER, upper=UPPER, as_of=as_of or UPPER)


MORNING_AND_AFTERNOON = [seg(at(9), at(12)), seg(at(15), at(18))]


@test
def finished_day_counts_two_blocks_across_a_long_absence():
    result = day(segments=MORNING_AND_AFTERNOON)
    assert result.method == "FINAL" and ms(result.worked) == 21600000
    assert (result.first, result.last) == (at(9), at(18)) and len(result.sessions) == 2


@test
def running_day_gives_the_same_six_hours_with_live_method():
    result = day(segments=MORNING_AND_AFTERNOON, as_of=at(19))
    assert result.method == "LIVE" and ms(result.worked) == 21600000


@test
def ninety_minute_gap_is_counted_in_the_final_day_but_not_while_running():
    segments = [seg(at(9), at(12)), seg(at(13, 30), at(17))]
    final = day(segments=segments)
    live = day(segments=segments, as_of=at(18))
    assert final.method == "FINAL" and ms(final.worked) == ms(8 * H) and len(final.sessions) == 1
    assert live.method == "LIVE" and ms(live.worked) == ms(6.5 * H) and len(live.sessions) == 2


@test
def gap_exactly_at_the_bridge_is_bridged():
    segments = [seg(at(9), at(10)), seg(at(10, 35), at(11))]
    assert len(day(segments=segments, as_of=at(12)).sessions) == 1
    segments = [seg(at(9), at(10)), seg(at(10, 36), at(11))]
    assert len(day(segments=segments, as_of=at(12)).sessions) == 2


@test
def overlapping_segments_from_several_cameras_are_one_union():
    segments = [seg(at(9), at(11), camera=1), seg(at(10), at(12), camera=2), seg(at(9, 30), at(10, 30), camera=3)]
    result = day(segments=segments, as_of=at(13))
    assert result.sessions == (Span(at(9), at(12)),) and ms(result.worked) == ms(3 * H)


@test
def local_midnight_splits_a_segment_between_days():
    crossing_midnight = [seg(at(22), at(26))]
    today = day(segments=crossing_midnight)
    assert ms(today.worked) == ms(2 * H) and today.last == UPPER
    next_day = compute_day(segments=crossing_midnight, lower=UPPER, upper=UPPER + timedelta(days=1),
                           as_of=UPPER + timedelta(days=2))
    assert ms(next_day.worked) == ms(2 * H) and next_day.first == UPPER


@test
def last_sighting_exactly_at_midnight_belongs_to_the_new_day():
    segments = [seg(LOWER - 10 * M, LOWER), seg(LOWER + 30 * M, LOWER + 30 * M)]
    result = day(segments=segments, as_of=LOWER + H)
    assert result.first == LOWER and result.last == LOWER + 30 * M
    assert result.worked == 30 * M, result


@test
def empty_input_is_an_empty_result():
    result = day()
    assert result.worked == timedelta(0) and result.first is None and result.sessions == ()
    assert result.last_mark is None


@test
def single_sighting_is_presence_without_duration():
    result = day(segments=[seg(at(9), at(9))], as_of=at(9, 5))
    assert result.worked == timedelta(0) and result.sessions == (Span(at(9), at(9)),)
    assert result.last_mark.camera_id == 1


@test
def last_mark_is_the_segment_that_ended_last():
    result = day(segments=[seg(at(9), at(10), face=True, camera=1), seg(at(9, 30), at(10, 20), face=False, camera=2)],
                 as_of=at(10, 30))
    assert result.last_mark.camera_id == 2 and result.last_mark.face_seen is False


if __name__ == "__main__":
    failures = 0
    for case in TESTS:
        try:
            case()
            print(f"PASS {case.__name__}")
        except Exception:
            failures += 1
            print(f"FAIL {case.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - failures}/{len(TESTS)} passed")
    raise SystemExit(bool(failures))
