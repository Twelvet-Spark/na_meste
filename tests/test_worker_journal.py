"""Real worker/journal/SQLite seams; synthetic model outputs, never identity accuracy."""
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI, HTTPException
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.api import cameras
from app.database.database import immediate_session
from app.database.models import (
    AttendanceRuntime, Camera, CameraProfile, EmployeeFace,
    FaceModelMetadata, HumanVisit, HumanVisitEvent, HumanJournalGap,
)
from app.services.human_journal import HumanJournal
from attendance_test_support import Clock, FRAME, database, worker_for
from test_human_journal import idle
from test_multi_camera_worker import contexts, publish
from test_runtime_recovery import add_camera
from test_batch_recognition import Faces
from test_attendance_recognition import MODEL_ID, vector


@contextmanager
def fixture(*, journal_options=None):
    with database() as (engine, attendance):
        clock = Clock()
        worker, manager, detector = worker_for(engine, attendance, clock)
        add_camera(engine, manager, 3)
        journal = HumanJournal(engine, now=clock.utcnow, monotonic=clock.monotonic,
                               **(journal_options or {}))
        worker.journal = journal
        idle(journal)
        with contexts(clock):
            try:
                yield engine, attendance, clock, worker, manager, detector, journal
            finally:
                worker.flush('SHUTDOWN')
                result = journal.close()
                assert result.drained, result


def request_for(worker, manager, journal):
    app = FastAPI()
    app.state.manager = manager
    app.state.ai_worker = worker
    app.state.detection_state = worker.state
    app.state.human_journal = journal
    return SimpleNamespace(app=app)


def test_first_hit_provisional_without_face_and_ack_only_live_link():
    with fixture() as (engine, _attendance, clock, worker, manager, _detector, journal):
        worker.service.faces = None
        worker.service.min_hits = 2
        with journal._condition:
            publish(manager, clock, 3)
            assert worker.step()
            anonymous = worker.state.camera(3)['tracks']
            assert len(anonymous) == 1
            assert anonymous[0]['track_id'] is None
            assert anonymous[0]['visit_id'] is None
            assert anonymous[0]['employee_id'] is None
        idle(journal)
        with Session(engine) as db:
            row = db.query(HumanVisit).one()
            visit_id = row.id
            assert row.status == 'PROVISIONAL' and row.employee_id is None
            assert row.snapshot is not None and row.face_thumbnail is None
        clock.advance(.2)
        with journal._condition:
            publish(manager, clock, 3)
            assert worker.step()
        idle(journal)
        worker.step()
        view = worker.state.camera(3)
        assert view['tracks'][0]['visit_id'] == visit_id
        assert view['tracks'][0]['employee_id'] is None
        assert (view['source_revision'], view['stream_id'], view['frame_seq']) == (1, 'stream-a', 2)
        assert (view['frame_width'], view['frame_height']) == (640, 480)
        observed = datetime.fromisoformat(view['observed_at'])
        assert observed.utcoffset() == timedelta(0) and observed.replace(tzinfo=None) == clock.utc


def test_pending_visit_protects_camera_before_async_writer_can_commit():
    with fixture() as (engine, _attendance, clock, worker, manager, _detector, journal):
        request = request_for(worker, manager, journal)
        with journal._condition:
            publish(manager, clock, 3)
            worker.step()
            with Session(engine) as db:
                assert db.query(HumanVisit).count() == 0
                try:
                    cameras.api_delete_camera(3, db=db, manager=SimpleNamespace(stop=lambda _: None), request=request)
                except HTTPException as exc:
                    assert exc.status_code == 409
                else:
                    raise AssertionError('Admitted but uncommitted visit lost its camera FK')
                assert db.get(Camera, 3) is not None
        idle(journal)
        with Session(engine) as db:
            assert db.query(HumanVisit).one().camera_id == 3


def test_old_stream_ack_never_becomes_a_live_visit_link():
    with fixture() as (engine, _attendance, clock, worker, manager, _detector, journal):
        with journal._condition:
            publish(manager, clock, 3, stream='old')
            worker.step()
            first = worker.state.camera(3)
            assert first['tracks'][0]['visit_id'] is None
            clock.advance(.2)
            publish(manager, clock, 3, stream='new')
        idle(journal)
        request = request_for(worker, manager, journal)
        with Session(engine) as db:
            assert cameras.api_camera_detections(3, request, db)['tracks'] == []
        with journal._condition:
            worker.step()
            second = worker.state.camera(3)
            assert second['tracking_generation'] != first['tracking_generation']
            assert second['tracks'][0]['visit_id'] is None
        idle(journal)
        worker.step()
        with Session(engine) as db:
            rows = db.query(HumanVisit).all()
            assert len(rows) == 2 and rows[0].id != rows[1].id
            assert worker.state.camera(3)['tracks'][0]['visit_id'] in {row.id for row in rows}


def test_committed_source_or_gallery_change_during_native_discards_entire_outcome():
    for mutation in ('source', 'gallery'):
        with fixture() as (engine, _attendance, clock, worker, manager, _detector, journal):
            process = worker.service.process_batch
            def native(inputs):
                outcomes = process(inputs)
                with immediate_session(engine, publish=True) as db:
                    if mutation == 'source':
                        db.get(CameraProfile, 3).source_revision += 1
                    else:
                        db.get(AttendanceRuntime, 1).gallery_revision += 1
                return outcomes
            with patch.object(worker.service, 'process_batch', side_effect=native):
                publish(manager, clock, 3)
                assert worker.step()
            idle(journal)
            assert worker.state.camera(3) is None
            with Session(engine) as db:
                assert db.query(HumanVisit).count() == 0


def test_saturated_generation_gap_recovers_once_before_new_tracking_admission():
    with fixture(journal_options={'lifecycle_capacity': 1}) as (
            engine, attendance, clock, worker, manager, detector, journal):
        def two_people(frames):
            return [[(np.array([10., 10., 100., 200.]), .99),
                     (np.array([300., 100., 400., 300.]), .99)] for _ in frames]
        with patch.object(detector, 'detect_batch', side_effect=two_people), journal._condition:
            publish(manager, clock, 3)
            worker.step()
            generation = worker._journal_generations[3]
            assert journal.health_snapshot()['state'] == 'JOURNAL_DEGRADED'
        idle(journal)
        worker.step()
        assert 3 not in worker._journal_generations
        with Session(engine) as db:
            assert db.query(HumanJournalGap).one().tracking_generation == generation
            assert db.query(HumanVisit).one().end_reason == 'JOURNAL_GAP'
        clock.advance(.2)
        publish(manager, clock, 3)
        worker.step()
        assert worker._journal_generations[3] != generation


def test_journal_tick_purges_expired_visit_images_after_the_worker_flushed():
    with fixture() as (engine, attendance, clock, worker, manager, _detector, journal):
        publish(manager, clock, 3)
        worker.step()
        idle(journal)
        worker.flush('AI_UNAVAILABLE')
        idle(journal)
        clock.advance(31 * 86400)
        journal.tick(clock.utcnow())
        idle(journal)
        with Session(engine) as db:
            row = db.query(HumanVisit).one()
            assert row.snapshot is None and row.images_purged_at is not None
            assert row.status == 'CLOSED' and row.camera_id == 3


def test_completion_age_includes_journal_capture_and_publication_work():
    with fixture() as (_engine, _attendance, clock, worker, manager, _detector, journal):
        observe = journal.observe
        def slow_capture(*args):
            result = observe(*args)
            clock.advance(.35)
            return result
        with patch.object(journal, 'observe', side_effect=slow_capture):
            publish(manager, clock, 3)
            worker.step()
        metric = worker.inference_snapshot()[3]
        assert abs(metric['completion_age_seconds'] - .35) < 1e-8
        assert metric['stage_times_ms']['journal'] >= 350. - 1e-6


def test_gallery_commit_hides_cached_identities_before_next_worker_step():
    with fixture() as (engine, _attendance, clock, worker, manager, _detector, journal):
        publish(manager, clock, 3)
        worker.step()
        request = request_for(worker, manager, journal)
        with Session(engine) as db:
            assert cameras.api_camera_detections(3, request, db)['tracks']
        with immediate_session(engine, publish=True) as db:
            db.get(AttendanceRuntime, 1).gallery_revision += 1
        with Session(engine) as db:
            assert cameras.api_camera_detections(3, request, db)['tracks'] == []


class FailingLiveFaces(Faces):
    """Only native face sessions fail; gallery, tracking and publication stay real."""
    def __init__(self):
        super().__init__()
        self.failure = None
        self.failed_detection_calls = 0
        self.failed_embedding_calls = 0

    def providers(self):
        return {"detection": ["CUDAExecutionProvider"], "recognition": ["CUDAExecutionProvider"]}

    def detect_faces(self, image, *, retry_below=None):
        if self.failure == "detect":
            self.failed_detection_calls += 1
            # Leave one camera's selected face pending before another camera
            # throws. No partial result may retain stale shared-session identity.
            if self.failed_detection_calls >= 2:
                raise RuntimeError("injected YuNet session failure")
        return super().detect_faces(image, retry_below=retry_below)

    def embed_aligned(self, crops):
        if self.failure in ("embed", "shape"):
            self.failed_embedding_calls += 1
            if self.failure == "shape":
                return np.empty((0, 512), np.float32)
            raise RuntimeError("injected AuraFace session failure")
        return super().embed_aligned(crops)


def face_failure_preserves_worker_journal(stage, *, warmup):
    with fixture() as (engine, _attendance, clock, worker, manager, detector, journal):
        faces = FailingLiveFaces()
        with immediate_session(engine) as db:
            sample = EmployeeFace(employee_id=1, embedding=vector().tobytes())
            db.add(sample)
            db.flush()
            db.add(FaceModelMetadata(face_id=sample.id, model_id=MODEL_ID,
                                     alignment_id="arcface-5pt-112-v1"))
        with Session(engine) as db:
            worker.service.store.refresh(db)
        worker.service.faces = faces
        detector.y = .45  # A 200px-high crop with a real 100px synthetic face.

        def submit(camera_ids, *, advance=0., y=.45):
            clock.advance(advance)
            detector.y = y
            for camera_id in camera_ids:
                publish(manager, clock, camera_id)
            assert worker.step()
            idle(journal)
            # Consume commit acknowledgements without manufacturing another frame.
            worker.step()

        assert worker.face_inference_unavailable() is None
        initial_cameras = (1, 2, 3)
        for index in range(warmup):
            submit(initial_cameras, advance=.5 if index else 0.)
        previous = {}
        if warmup:
            for camera_id in initial_cameras:
                view = worker.state.camera(camera_id)
                assert view["people_count"] == 1
                assert view["tracks"][0]["employee_id"] == (1 if warmup == 3 else None)
                previous[camera_id] = (view["tracking_generation"], view["tracks"][0]["visit_id"])
                assert previous[camera_id][1] is not None
        # A new camera shares the failing batch with old confirmations or candidates.
        # A detection fault needs at least two due crops; an embedding fault can also
        # test the case where only the new camera is due to sample a face.
        add_camera(engine, manager, 4)
        all_cameras = (1, 2, 3, 4)
        faces.failure = stage
        delay = (2. if warmup == 3 else .5) if stage == "detect" and warmup else .3 if warmup else 0.
        submit(all_cameras, advance=delay)
        assert worker.face_inference_unavailable() is True
        failed_at = clock.utc
        baseline = {}
        for camera_id in all_cameras:
            view = worker.state.camera(camera_id)
            assert view["people_count"] == 1, (
                stage, camera_id, "optional face failure discarded a real person", view)
            track = view["tracks"][0]
            # A face that was confirmed before the failure keeps naming its track; nobody else is named.
            known = warmup == 3 and camera_id in previous
            assert track["employee_id"] == (1 if known else None)
            assert track["employee_name"] == ("Employee 1" if known else None)
            assert track["state"] == "unknown"
            assert "FACE_MODEL_UNAVAILABLE" in track["identity_reason_codes"]
            assert track["visit_id"] is not None
            baseline[camera_id] = (view["tracking_generation"], track["visit_id"])
            if camera_id in previous:
                assert baseline[camera_id] == previous[camera_id], "Face failure reset person continuity"
        assert all("FACE_MODEL_UNAVAILABLE" in worker.state.camera(camera_id)["tracks"][0]["identity_reason_codes"]
                   for camera_id in all_cameras)
        measurements = worker.inference_snapshot()
        assert all("AI_UNAVAILABLE" not in measurements[camera_id]["reason_codes"]
                   and measurements[camera_id]["processed_fps_10s"] > 0
                   for camera_id in all_cameras)
        with Session(engine) as db:
            visits = db.query(HumanVisit).all()
            assert len(visits) == 4
            assert all(row.employee_id is None and row.ended_at is None for row in visits)
            first = db.query(HumanVisit).filter_by(camera_id=4).one()
            assert first.status == "PROVISIONAL" and first.last_seen_at == failed_at
            assert db.query(HumanVisitEvent).filter_by(type="CLOSED").count() == 0

        # A fast subsequent analyzed frame must not hammer either failed native stage.
        attempts = (faces.failed_detection_calls, faces.failed_embedding_calls)
        submit(all_cameras, advance=.25)
        assert worker.face_inference_unavailable() is True
        assert (faces.failed_detection_calls, faces.failed_embedding_calls) == attempts
        for camera_id in (1, 2):
            assert worker.state.camera(camera_id)["tracks"][0]["employee_id"] == (1 if warmup == 3 else None)

        if warmup == 3:
            # The failure happens while the previous confirmation is still fresh; the
            # still-tracked person keeps their identity and the visits stay open.
            submit(all_cameras, advance=.2, y=.55)
            for _ in range(8):
                submit(all_cameras, advance=.3, y=.65)
            worker.presence.flush()
            with Session(engine) as db:
                visits = db.query(HumanVisit).all()
                assert len(visits) == 4
                assert all(row.employee_id is None and row.ended_at is None
                           and row.last_seen_at > failed_at for row in visits)

        faces.failure = None
        recovery_y = .65 if warmup == 3 else .45
        # Three NEW votes are needed even when two votes or a confirmation existed
        # before failure. State + durable identity are the assertions, not counters.
        for observation in range(1, 4):
            submit(all_cameras, advance=.5, y=recovery_y)
            for camera_id in all_cameras:
                view = worker.state.camera(camera_id)
                track = view["tracks"][0]
                assert (view["tracking_generation"], track["visit_id"]) == baseline[camera_id]
                known = warmup == 3 and camera_id in previous
                assert track["employee_id"] == (1 if known or observation == 3 else None)
                assert "FACE_MODEL_UNAVAILABLE" not in track["identity_reason_codes"]
            with Session(engine) as db:
                visits = db.query(HumanVisit).all()
                assert len(visits) == 4
                assert all(row.ended_at is None for row in visits)
                # A previously conflicted durable visit stays conservative even
                # when live recognition recovers; do not erase its history here.
                newly_unknown = [row for row in visits if warmup != 3 or row.camera_id == 4]
                assert all(row.employee_id == (1 if observation == 3 else None)
                           for row in newly_unknown)
                if observation < 3:
                    assert all(row.employee_id is None for row in visits)
        assert all("FACE_MODEL_UNAVAILABLE" not in worker.state.camera(camera_id)["tracks"][0]["identity_reason_codes"]
                   for camera_id in all_cameras)
        assert journal.health_snapshot()["state"] == "OK"
        assert worker.face_inference_unavailable() is False
        clock.advance(11.)
        assert worker.face_inference_unavailable() is None


def test_face_detection_failure_preserves_confirmed_batch_visits_and_continuity():
    face_failure_preserves_worker_journal("detect", warmup=3)


def test_face_embedding_failure_preserves_confirmed_batch_visits_and_continuity():
    face_failure_preserves_worker_journal("embed", warmup=3)


def test_face_embedding_contract_failure_preserves_confirmed_batch_visits_and_continuity():
    face_failure_preserves_worker_journal("shape", warmup=3)


def test_face_detection_failure_clears_candidate_votes_before_recovery():
    face_failure_preserves_worker_journal("detect", warmup=2)


def test_face_embedding_failure_clears_candidate_votes_before_recovery():
    face_failure_preserves_worker_journal("embed", warmup=2)


def test_face_detection_failure_journals_first_observations_without_prior_identity():
    face_failure_preserves_worker_journal("detect", warmup=0)


def test_face_embedding_failure_journals_first_observations_without_prior_identity():
    face_failure_preserves_worker_journal("embed", warmup=0)


def test_person_detector_failure_still_closes_continuity_and_backs_off_without_new_visits():
    with fixture() as (engine, _attendance, clock, worker, manager, detector, journal):
        worker.service.faces = None
        publish(manager, clock, 3)
        assert worker.step()
        idle(journal)
        worker.step()
        before = worker.state.camera(3)
        visit_id = before["tracks"][0]["visit_id"]
        assert visit_id is not None
        last_seen = clock.utc
        runtime = SimpleNamespace(get=manager.get, status=lambda camera_id: {"status": manager.get(camera_id).status().value})
        request = request_for(worker, manager, journal)

        def camera_summary():
            with Session(engine) as db:
                return next(row["ai"] for row in cameras.api_list_cameras(request, db, runtime) if row["id"] == 3)

        assert camera_summary()["people_count"] == 1
        clock.advance(.2)
        with patch.object(detector, "detect_batch", side_effect=RuntimeError("person model failed")):
            publish(manager, clock, 3)
            assert worker.step()
        idle(journal)
        failed = camera_summary()
        assert failed["status"] == "ERROR" and failed["people_count"] is None
        assert "AI_UNAVAILABLE" in worker.inference_snapshot()[3]["reason_codes"]
        with Session(engine) as db:
            row = db.get(HumanVisit, visit_id)
            assert row.status == "CLOSED" and row.end_reason == "AI_UNAVAILABLE"
            assert row.last_seen_at == row.ended_at == last_seen
        clock.advance(.2)
        publish(manager, clock, 3)
        assert not worker.step(), "Whole person-detector failures must retain bounded backoff"
        with Session(engine) as db:
            assert db.query(HumanVisit).count() == 1
        clock.advance(.81)
        publish(manager, clock, 3)
        assert worker.step()
        idle(journal)
        worker.step()
        recovered = worker.state.camera(3)
        assert recovered["people_count"] == 1
        assert recovered["tracking_generation"] != before["tracking_generation"]
        assert recovered["tracks"][0]["visit_id"] != visit_id
        with Session(engine) as db:
            assert db.query(HumanVisit).count() == 2
        clock.advance(.2)
        # A successful detector on a new empty stream is an observation, not missing data.
        detector.y = None
        publish(manager, clock, 3, stream="empty")
        assert worker.step()
        assert camera_summary()["people_count"] == 0


if __name__ == '__main__':
    import traceback
    cases = [value for name, value in list(globals().items()) if name.startswith('test_') and callable(value)]
    failed = 0
    for case in cases:
        try:
            case(); print('PASS', case.__name__)
        except Exception:
            failed += 1; traceback.print_exc()
    print(f'{len(cases)-failed}/{len(cases)} worker journal cases passed')
    raise SystemExit(bool(failed))
