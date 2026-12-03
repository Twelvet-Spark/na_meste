"""Review regressions for publication-time admission.

Real worker/configuration/SQLite; model observations are deterministic doubles.
"""
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ai.recognition_service import DetectionResult, FrameOutcome
from app.database.database import immediate_session
from app.database.models import CameraProfile
from attendance_test_support import Clock, FRAME, database, worker_for

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


class Presence:
    def __init__(self, engine):
        self.engine, self.observations, self.crossings = engine, [], []
    def observe(self, *args):
        self.observations.append(args)
    def record_crossing(self, **kwargs):
        self.crossings.append(kwargs)


def outcome(packet, employee=1):
    person = DetectionResult(track_id=7, employee_id=employee,
                             employee_name=f'Employee {employee}' if employee else None,
                             confidence=.99, bbox=(.25, .1, .65, .9), state='identified' if employee else 'unknown')
    person.person_score = .99
    if employee is not None:
        person.fresh_face_evidence = N(reason_codes=(), frame_seq=packet.seq,
                                       confirmed_employee_id=employee, store_revision=7)
    return FrameOutcome(detections=[person], observed_tracks=[person], tracking_generation='g')


def publish(worker, readers, clock, employee=1, during=None):
    reader = readers.get(1)
    reader.buffer.put(FRAME, stream_id='source-a', source_revision=2,
                      received_at=clock.utc, received_mono=clock.mono)
    def infer(inputs):
        if during is not None:
            during()
        return [outcome(item.packet, employee) for item in inputs]
    with patch('app.ai.worker.time.monotonic', side_effect=clock.monotonic), \
            patch.object(worker.service, 'process_batch', side_effect=infer):
        worker.step()
    clock.advance(.25)


@test
def time_off_committed_during_inference_blocks_both_sightings_and_crossings():
    with database() as (engine, recorder):
        clock = Clock()
        worker, readers, _ = worker_for(engine, recorder, clock)
        presence = worker.presence = Presence(engine)
        crossing = N(direction='ENTRY', confirmed_employee_id=1,
                     track_key=(1, 'source-a', 'g', 7), crossing_index=0, occurred_at=clock.utc)
        def turn_off():
            with immediate_session(engine, publish=True) as db:
                db.get(CameraProfile, 1).time_tracking = False
        with patch.object(worker.doorway, 'process', return_value=[crossing]):
            publish(worker, readers, clock, during=turn_off)
        assert presence.observations == [] and presence.crossings == []
        assert worker.state.camera(1)['tracks'], 'TIME_OFF must not discard regular detection output'


@test
def face_identity_is_published_and_sticks_to_the_track_without_a_new_face_sighting():
    with database() as (engine, recorder):
        clock = Clock()
        worker, readers, _ = worker_for(engine, recorder, clock)
        presence = worker.presence = Presence(engine)
        publish(worker, readers, clock, employee=1)
        assert presence.observations and presence.observations[-1][1:3] == (1, 'FACE')
        track, = worker.state.camera(1)['tracks']
        assert (track['employee_id'], track['identity_source']) == (1, 'FACE')
        # A frame without a face match keeps the sticky face identity but never invents another source.
        publish(worker, readers, clock, employee=None)
        track, = worker.state.camera(1)['tracks']
        assert (track['employee_id'], track['identity_source']) == (1, 'FACE')


if __name__ == '__main__':
    failures = 0
    for case in TESTS:
        try:
            case()
            print(f'PASS {case.__name__}')
        except Exception:
            failures += 1
            print(f'FAIL {case.__name__}')
            traceback.print_exc()
    print(f'{len(TESTS)-failures}/{len(TESTS)} passed')
    raise SystemExit(bool(failures))
