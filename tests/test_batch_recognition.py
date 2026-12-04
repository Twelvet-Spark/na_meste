"""Deterministic live batching, native face selection and identity isolation.

Run: .venv/Scripts/python.exe tests/test_batch_recognition.py
Only the external detector/face model observations are doubled. Tracking, gallery
matching, quality checks, receipt metadata and recognition voting are production code.
"""
import sys
import traceback
import tempfile
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from app.ai.recognition_service import RecognitionInput, RecognitionService
from app.ai.face_probe import ProbeWindow
from app.rtsp.reader import FramePacket
from test_attendance_recognition import (
    CHECKER, MODEL_ID, STAMP, database, face, load_store, vector,
)
from test_model_bundle import BundleFixture, color_detector_fixture

TESTS = []
PERSON = np.array([100., 0., 300., 500.], dtype=np.float32)


def test(fn):
    TESTS.append(fn)
    return fn


def packet(seq=1, mono=10., *, color=0, stream="one", revision=1, frame=None):
    if frame is None:
        frame = np.full((600, 640, 3), color, dtype=np.uint8)
    frame.flags.writeable = False
    return FramePacket(stream, revision, seq, STAMP + timedelta(seconds=mono - 10.), mono, frame)


class Detector:
    def __init__(self, persons=None):
        self.persons = persons if persons is not None else [(PERSON, .99)]
        self.calls = []

    def detect_batch(self, frames):
        self.calls.append(tuple(frames))
        return [self.persons for _frame in frames]


class Faces:
    model_id = MODEL_ID
    alignment_id = "arcface-5pt-112-v1"

    def __init__(self, observations=None):
        self.observations = [face()] if observations is None else observations
        self.crops = []
        self.chunks = []
        self.after_embed = None
        self.output_vectors = None

    def detect_faces(self, image, *, retry_below=None):
        self.crops.append(image)
        return [replace(item, embedding=None) for item in self.observations]

    def embed_aligned(self, crops):
        self.chunks.append(tuple(crops))
        if self.after_embed is not None:
            self.after_embed()
        if self.output_vectors is not None:
            return np.stack(self.output_vectors[:len(crops)])
        return np.stack([vector() for _crop in crops])


def process(service, seq, mono, *, camera=1, collect_faces=False, **kwargs):
    return service.process_batch([
        RecognitionInput(camera, packet(seq, mono, **kwargs), collect_faces=collect_faces)
    ])[0]


def confirmed(service):
    process(service, 1, 10.)
    process(service, 2, 10.5)
    result = process(service, 3, 11.)
    assert result.detections[0].employee_id == 1
    return result


@test
def test_probe_reports_native_face_metrics_and_confirmation_without_identity():
    with database() as engine:
        faces = Faces()
        service = RecognitionService(Detector(), faces, load_store(engine), min_hits=1)
        report = ProbeWindow()
        for seq, now in enumerate((10., 10.5, 11.), 1):
            outcome = process(service, seq, now)
            report.observe(outcome, service.min_confidence)
        result = report.report()
        assert result["attempts"] == 3
        assert result["outcomes"]["pending"] == 2
        assert result["outcomes"]["confirmed"] == 1
        assert result["metrics"]["width"] == (100., 100.)
        assert result["metrics"]["det_score"][0] >= .8
        assert result["metrics"]["similarity"][0] > .6
        assert outcome.detections[0].employee_name not in str(result)
        assert len(faces.chunks) == 3


@test
def test_distinct_cameras_share_detector_and_embedding_batch_without_cross_assigning():
    with database() as engine:
        detector, faces = Detector(), Faces()
        faces.output_vectors = [vector(), vector(0., 1.)]
        service = RecognitionService(detector, faces, load_store(engine), min_hits=1)
        inputs = [RecognitionInput(9, packet(31, 12.3, color=9, stream="nine")),
                  RecognitionInput(2, packet(7, 10.1, color=2, stream="two"))]
        outcomes = service.process_batch(inputs)
        assert len(detector.calls) == 1 and len(detector.calls[0]) == 2
        assert detector.calls[0][0] is inputs[0].packet.frame
        assert detector.calls[0][1] is inputs[1].packet.frame
        assert [len(chunk) for chunk in faces.chunks] == [2]
        # Fair selection is camera-key ordered, not the caller's return ordering.
        assert [item.observed_tracks[0].fresh_face_evidence.candidate_employee_id
                for item in outcomes] == [2, 1]
        assert [item.observed_tracks[0].fresh_face_evidence.frame_seq
                for item in outcomes] == [31, 7]
        assert [item.observed_tracks[0].fresh_face_evidence.received_mono
                for item in outcomes] == [12.3, 10.1]
        assert outcomes[0].tracking_generation != outcomes[1].tracking_generation
        assert all(item.face_deferred == 0 and item.stage_times_ms["person"] >= 0.
                   for item in outcomes)
        assert all(set(item.stage_times_ms) == {
            "person", "tracking", "face_detection", "face_recognition",
        } for item in outcomes)
        try:
            inputs[0].camera_id = 3
        except (FrozenInstanceError, AttributeError):
            pass
        else:
            raise AssertionError("Admission metadata must be immutable")


@test
def test_duplicate_camera_is_rejected_before_models_and_empty_batch_is_empty():
    detector, faces = Detector(), Faces()
    service = RecognitionService(detector, faces, None)
    assert service.process_batch([]) == []
    try:
        service.process_batch([RecognitionInput(1, packet()), RecognitionInput(1, packet(2))])
    except ValueError:
        pass
    else:
        raise AssertionError("A detector batch must contain distinct cameras")
    assert detector.calls == [] and faces.crops == []


@test
def test_duplicate_packet_has_no_observation_vote_or_detector_work_and_first_hit_survives():
    with database() as engine:
        detector, faces = Detector(), Faces()
        service = RecognitionService(detector, faces, load_store(engine))
        first = process(service, 1, 10.)
        assert first.detections == [] and len(first.observed_tracks) == 1
        replay = process(service, 1, 10.5)
        assert replay.observed_tracks == [] and replay.detections == []
        assert len(detector.calls) == 1
        second = process(service, 2, 11.)
        assert len(second.observed_tracks) == len(second.detections) == 1
        assert service._trackers[1].tracks[0].hits == 2
        assert second.detections[0].fresh_face_evidence.supporting_frame_sequences == (2,)


@test
def test_mixed_replay_batch_detects_only_new_camera_packet():
    detector = Detector()
    service = RecognitionService(detector, None, None, min_hits=1)
    first = RecognitionInput(1, packet())
    service.process_batch([first])
    outcomes = service.process_batch([first, RecognitionInput(2, packet(stream="two"))])
    assert [len(call) for call in detector.calls] == [1, 1]
    assert not outcomes[0].observed_tracks and len(outcomes[1].observed_tracks) == 1
    assert outcomes[1].observed_tracks[0].identity_reason_codes == ("FACE_MODEL_UNAVAILABLE",)


@test
def test_head_crops_use_native_pixels_ten_percent_sides_and_seated_full_height():
    with database() as engine:
        detector, faces = Detector(), Faces()
        service = RecognitionService(detector, faces, load_store(engine), min_hits=1)
        native = np.arange(600 * 640 * 3, dtype=np.uint32).astype(np.uint8).reshape(600, 640, 3)
        process(service, 1, 10., frame=native)
        assert faces.crops[0].shape == (275, 240, 3)
        assert np.array_equal(faces.crops[0], native[0:275, 80:320])
        detector.persons = [(np.array([100., 100., 300., 400.]), .99)]
        process(service, 1, 10., camera=2, frame=native, stream="two")
        assert faces.crops[1].shape == (300, 240, 3)
        assert np.array_equal(faces.crops[1], native[100:400, 80:320])
        assert not native.flags.writeable


@test
def test_rejected_quality_alignment_ownership_and_models_never_reach_embedding():
    bad_faces = [
        (face(det_score=.79), "LOW_FACE_DETECTION"),
        (face(bbox=np.array([30., 30., 77., 130.])), "FACE_TOO_SMALL"),
        (face(native_bbox=np.array([30., 30., 77., 130.])), "FACE_TOO_SMALL"),
        (face(aligned=np.zeros((112, 112, 3), dtype=np.uint8)), "BLURRY_FACE"),
        (face(aligned=None), "BAD_ALIGNMENT"),
        (face(landmarks=np.full((5, 2), np.nan)), "BAD_ALIGNMENT"),
        (face(model_id="b" * 64), "FACE_MODEL_MISMATCH"),
    ]
    with database() as engine:
        for observation, reason in bad_faces:
            detector, faces = Detector(), Faces([observation])
            service = RecognitionService(detector, faces, load_store(engine), min_hits=1)
            result = process(service, 1, 10.).detections[0]
            assert result.employee_id is None and reason in result.identity_reason_codes
            assert faces.chunks == []
        faces = Faces([face(), face(bbox=np.array([120., 30., 220., 130.]))])
        service = RecognitionService(Detector(), faces, load_store(engine), min_hits=1)
        result = process(service, 1, 10.).detections[0]
        assert "AMBIGUOUS_FACE" in result.identity_reason_codes and faces.chunks == []
        # The second, undisplayed raw person head shares the face centre.
        detector = Detector([(PERSON, .99), (np.array([200., 0., 400., 500.]), .2)])
        faces = Faces([face(bbox=np.array([80., 30., 180., 130.]))])
        service = RecognitionService(detector, faces, load_store(engine), min_hits=1)
        result = process(service, 1, 10.).detections[0]
        assert "AMBIGUOUS_FACE" in result.identity_reason_codes and faces.chunks == []
        # First scale sees the centre in both heads (x=181). The better
        # detection shifts it two pixels left, outside the neighbour's head.
        recovered = face(bbox=np.array([49., 30., 149., 130.]))
        faces = Faces([replace(recovered, initial_center=(101., 80.))])
        service = RecognitionService(detector, faces, load_store(engine), min_hits=1)
        result = process(service, 1, 10.).detections[0]
        assert "AMBIGUOUS_FACE" in result.identity_reason_codes and faces.chunks == []
        faces.observations = [replace(recovered, initial_center=(98., 80.))]
        result = process(service, 1, 10., camera=2, stream="two").detections[0]
        assert not result.identity_reason_codes and len(faces.chunks) == 1


@test
def test_engine_gallery_model_mismatch_never_detects_faces_or_confirms():
    with database() as engine:
        faces = Faces()
        faces.model_id = "b" * 64
        service = RecognitionService(Detector(), faces, load_store(engine), min_hits=1)
        probe = ProbeWindow()
        for seq in range(1, 5):
            outcome = process(service, seq, 10. + seq * .5)
            probe.observe(outcome, service.min_confidence)
            result = outcome.detections[0]
            assert result.employee_id is None
            assert result.identity_reason_codes == ("FACE_MODEL_MISMATCH",)
        assert faces.crops == [] and faces.chunks == []
        report = probe.report()
        assert report["unavailable_frames"] == 4 and report["attempts"] == 0
        assert report["reasons"] == {"FACE_MODEL_MISMATCH": 4}


@test
def test_live_margin_window_and_retry_control_confirmation():
    with database([(1, vector()), (2, vector(.95, .31225))]) as engine:
        service = RecognitionService(Detector(), Faces(), load_store(engine), min_hits=1)
        for seq in range(1, 5):
            result = process(service, seq, 10. + seq * .5).detections[0]
            assert result.employee_id is None and "AMBIGUOUS_FACE" in result.identity_reason_codes
    with database() as engine:
        faces = Faces()
        service = RecognitionService(Detector(), faces, load_store(engine), min_hits=1)
        process(service, 1, 10.)
        fast = process(service, 2, 10.25).detections[0]
        assert fast.fresh_face_evidence is None and len(faces.chunks) == 1
        process(service, 3, 11.1)
        late = process(service, 4, 12.2).detections[0]
        assert late.employee_id is None
        assert late.fresh_face_evidence.supporting_frame_sequences == (3, 4)
        final = process(service, 5, 12.7).detections[0]
        assert final.employee_id == 1
        assert final.fresh_face_evidence.supporting_frame_sequences == (3, 4, 5)


@test
def test_confirmed_ordinary_identity_rechecks_and_conflicting_observation_clears_it():
    with database() as engine:
        faces = Faces()
        service = RecognitionService(Detector(), faces, load_store(engine), min_hits=1)
        confirmed(service)
        faces.output_vectors = [vector(0., 1.)]
        cached = process(service, 4, 12.9).detections[0]
        assert cached.employee_id == 1 and cached.fresh_face_evidence is None
        conflicting = process(service, 5, 13.).detections[0]
        assert conflicting.employee_id is None
        assert conflicting.fresh_face_evidence.candidate_employee_id == 2
        assert conflicting.fresh_face_evidence.supporting_frame_sequences == (5,)


@test
def test_gallery_refresh_during_embedding_invalidates_every_camera_before_publication():
    with database() as engine:
        from sqlalchemy.orm import Session
        from app.database.models import AttendanceRuntime

        faces, store = Faces(), load_store(engine)
        service = RecognitionService(Detector(), faces, store, min_hits=1)
        for seq, mono in ((1, 10.), (2, 10.5)):
            service.process_batch([RecognitionInput(camera, packet(seq, mono, stream=str(camera)))
                                   for camera in (1, 2)])

        def refresh():
            with Session(engine) as db:
                db.get(AttendanceRuntime, 1).gallery_revision = 8
                db.commit()
                store.refresh(db)

        faces.after_embed = refresh
        outcomes = service.process_batch([
            RecognitionInput(camera, packet(3, 11., stream=str(camera))) for camera in (1, 2)
        ])
        assert all(item.detections[0].employee_id is None for item in outcomes)
        assert all("GALLERY_CHANGED" in item.detections[0].identity_reason_codes for item in outcomes)
        assert all(item.detections[0].fresh_face_evidence.store_revision == 7 for item in outcomes)
        assert all(not item.detections[0].fresh_face_evidence.supporting_frame_sequences
                   for item in outcomes)


@test
def test_embedding_budget_rotates_tracks_and_deferral_is_not_negative_evidence():
    with database() as engine:
        # Wide native image keeps 17 nonoverlapping head regions, each valid.
        people = [(np.array([i * 300. + 20., 0., i * 300. + 220., 500.]), .99)
                  for i in range(17)]
        detector, faces = Detector(people), Faces()
        service = RecognitionService(detector, faces, load_store(engine), min_hits=1)
        image = np.zeros((600, 5200, 3), dtype=np.uint8)
        first = process(service, 1, 10., frame=image)
        assert len(first.observed_tracks) == 17 and first.face_deferred == 1
        deferred = [item for item in first.observed_tracks if "FACE_DEFERRED" in item.identity_reason_codes]
        assert len(deferred) == 1 and deferred[0].fresh_face_evidence is None
        second = process(service, 2, 10.5, frame=image)
        deferred_track = next(item for item in second.observed_tracks
                              if item.track_id == deferred[0].track_id)
        assert deferred_track.fresh_face_evidence.supporting_frame_sequences == (2,)
        assert max(map(len, faces.chunks)) <= 16
        # At the next attempt a previously sampled track is deferred, retaining
        # its first real vote instead of recording an artificial negative match.
        newly_deferred = next(item for item in second.observed_tracks
                              if "FACE_DEFERRED" in item.identity_reason_codes)
        run = service._face_runs[(1, newly_deferred.track_id)]
        assert [vote[0] for vote in run.votes] == [1]


@test
def test_ordinary_low_similarity_does_not_confirm_with_an_unambiguous_owner():
    with database([(1, vector(.59, np.sqrt(1. - .59 ** 2)))]) as engine:
        service = RecognitionService(Detector(), Faces(), load_store(engine), min_hits=1)
        for seq in range(1, 5):
            result = process(service, seq, 10. + seq * .5).detections[0]
            assert result.employee_id is None and "LOW_FACE_SCORE" in result.identity_reason_codes


@test
def test_positive_ordinary_recheck_retains_confirmation_without_fabricating_votes():
    with database() as engine:
        service = RecognitionService(Detector(), Faces(), load_store(engine), min_hits=1)
        confirmed(service)
        result = process(service, 4, 13.1).detections[0]
        assert result.employee_id == 1
        assert result.fresh_face_evidence.supporting_frame_sequences == (4,)
        assert result.fresh_face_evidence.confirmed_at_mono == 11.


@test
def test_gallery_publication_inside_matching_does_not_mislabel_new_revision_scores():
    with database() as engine:
        from unittest.mock import patch
        from sqlalchemy.orm import Session
        from app.database.models import AttendanceRuntime

        store = load_store(engine)
        original_match = store.match

        def publish_before_match(embedding):
            with Session(engine) as db:
                db.get(AttendanceRuntime, 1).gallery_revision = 8
                db.commit()
                store.refresh(db)
            return original_match(embedding)

        service = RecognitionService(Detector(), Faces(), store, min_hits=1)
        with patch.object(store, "match", side_effect=publish_before_match):
            result = process(service, 1, 10.).detections[0]
        evidence = result.fresh_face_evidence
        assert result.employee_id is None and evidence.store_revision == 7
        assert evidence.candidate_employee_id is None and evidence.candidate_employee_name is None
        assert evidence.supporting_frame_sequences == ()
        assert "GALLERY_CHANGED" in evidence.reason_codes


@test
def test_busy_camera_cannot_take_every_ordinary_embedding_slot():
    with database() as engine:
        people = [(np.array([i * 300. + 20., 0., i * 300. + 220., 500.]), .99)
                  for i in range(17)]

        class PerCameraDetector(Detector):
            def detect_batch(self, frames):
                self.calls.append(tuple(frames))
                return [people if frame.shape[1] > 1000 else [(PERSON, .99)] for frame in frames]

        faces = Faces()
        service = RecognitionService(PerCameraDetector(), faces, load_store(engine), min_hits=1)
        outcomes = service.process_batch([
            RecognitionInput(1, packet(frame=np.zeros((600, 5200, 3), dtype=np.uint8))),
            RecognitionInput(2, packet(stream="two")),
        ])
        assert outcomes[0].face_deferred == 2 and outcomes[1].face_deferred == 0
        assert outcomes[1].observed_tracks[0].fresh_face_evidence.supporting_frame_sequences == (1,)
        assert [len(chunk) for chunk in faces.chunks] == [16]


@test
def test_unsampled_unknown_keeps_last_quality_reason_without_fresh_evidence():
    with database() as engine:
        faces = Faces([face(det_score=.79)])
        service = RecognitionService(Detector(), faces, load_store(engine), min_hits=1)
        first = process(service, 1, 10.).detections[0]
        assert "LOW_FACE_DETECTION" in first.identity_reason_codes
        unsampled = process(service, 2, 10.1).detections[0]
        assert unsampled.fresh_face_evidence is None
        assert unsampled.identity_reason_codes == first.identity_reason_codes
        faces.observations = [face()]
        eligible = process(service, 3, 10.5).detections[0]
        assert eligible.identity_reason_codes == ()
        assert eligible.fresh_face_evidence.supporting_frame_sequences == (3,)


@test
def test_real_detector_duplicates_do_not_fragment_track_or_block_confirmation():
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    frame[:, :, 2] = 255
    with tempfile.TemporaryDirectory() as directory, database() as engine:
        detector = color_detector_fixture(BundleFixture(Path(directory)), people=[
            ([110., 0., 290., 500.], .3), (PERSON, .99),
        ])
        service = RecognitionService(detector, Faces(), load_store(engine), min_hits=1)
        outcomes = [process(service, seq, 10. + (seq - 1) * .5, frame=frame)
                    for seq in (1, 2, 3)]
        assert all(len(outcome.person_regions) == 1 for outcome in outcomes)
        tracks = [outcome.observed_tracks[0] for outcome in outcomes]
        assert [track.track_id for track in tracks] == [1, 1, 1]
        assert [track.employee_id for track in tracks] == [None, None, 1]
        assert tracks[-1].fresh_face_evidence.supporting_frame_sequences == (1, 2, 3)
        assert not tracks[-1].identity_reason_codes


@test
def test_real_detector_preserves_neighbours_that_make_face_ownership_ambiguous():
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    frame[:, :, 2] = 255
    # Strong, heavily overlapping people must both survive; so must a weak
    # spatially distinct neighbour whose head shares the observed face centre.
    for neighbour in (([130., 0., 330., 500.], .9), ([200., 0., 400., 500.], .2)):
        with tempfile.TemporaryDirectory() as directory, database() as engine:
            detector = color_detector_fixture(BundleFixture(Path(directory)),
                                              people=[(PERSON, .99), neighbour])
            faces = Faces([face(bbox=np.array([80., 30., 180., 130.]))])
            service = RecognitionService(detector, faces, load_store(engine), min_hits=1)
            first = process(service, 1, 10., frame=frame)
            assert len(first.person_regions) == 2
            assert "AMBIGUOUS_FACE" in first.observed_tracks[0].identity_reason_codes
            for seq in (2, 3, 4):
                outcome = process(service, seq, 10. + (seq - 1) * .5, frame=frame)
                assert len(outcome.person_regions) == 2
                assert all(track.employee_id is None for track in outcome.detections)


@test
def test_collection_requires_native_floor_and_larger_live_minimum():
    with database([], revision=0) as engine:
        store = load_store(engine)
        for minimum, native_width, expected in ((40, 47, False), (40, 48, True),
                                                (56, 55, False), (56, 56, True)):
            native = np.array([30., 30., 30. + native_width, 110.])
            observation = replace(face(bbox=native), bbox=np.array([30., 30., 130., 130.]))
            faces = Faces([observation])
            service = RecognitionService(Detector(), faces, store, min_hits=1,
                                         live_face_min_size=minimum)
            outcome = process(service, 1, 10., collect_faces=True)
            assert bool(outcome.collection_candidates) is expected
            if expected:
                sample, = outcome.collection_candidates
                assert (sample.native_width, sample.native_height) == (native_width, 80)
            elif minimum == 40:
                # The independent collection floor may not suppress a live embedding.
                assert len(faces.chunks) == 1


@test
def test_collection_policy_fingerprint_updates_with_live_filters():
    with database([], revision=0) as engine:
        native = np.array([30., 30., 78., 110.])
        faces = Faces([face(bbox=native)])
        service = RecognitionService(
            Detector(), faces, load_store(engine), min_hits=1, min_confidence=.60,
            min_confirmations=4, retry_interval=.25, live_face_min_size=40,
            live_face_margin=.07, live_face_window=2., live_face_recheck_interval=1.5,
        )
        admitted = getattr(service, "collection_policy", None)
        assert admitted == (48, .60, .07, 4, .25, 2., 1.5)
        assert process(service, 1, 10., collect_faces=True).collection_candidates
        service.configure_live_faces(.70, 56)
        assert admitted == (48, .60, .07, 4, .25, 2., 1.5)
        assert service.collection_policy == (56, .70, .07, 4, .25, 2., 1.5)
        outcome = process(service, 2, 10.5, collect_faces=True)
        assert "FACE_TOO_SMALL" in outcome.detections[0].identity_reason_codes
        assert not outcome.collection_candidates


@test
def test_collection_opt_in_reuses_the_same_jpeg_and_vector_without_changing_identity():
    embedding = vector(.6, .8)
    with database([(1, vector(-.23, .973))]) as engine:
        store = load_store(engine)
        disabled_faces, mixed_faces = Faces(), Faces()
        disabled_faces.output_vectors = mixed_faces.output_vectors = [embedding, embedding]
        disabled_detector, mixed_detector = Detector(), Detector()
        disabled = RecognitionService(disabled_detector, disabled_faces, store, min_hits=1,
                                      min_confirmations=2, live_face_recheck_interval=.5)
        mixed = RecognitionService(mixed_detector, mixed_faces, store, min_hits=1,
                                   min_confirmations=2, live_face_recheck_interval=.5)
        for seq, mono in ((1, 10.), (2, 10.5)):
            first, second = (packet(seq, mono, stream=stream) for stream in ("one", "two"))
            ordinary, untouched = disabled.process_batch([
                RecognitionInput(1, first), RecognitionInput(2, second),
            ])
            collected, plain = mixed.process_batch([
                RecognitionInput(1, first, collect_faces=True), RecognitionInput(2, second),
            ])
            assert ordinary.observed_tracks == collected.observed_tracks
            assert untouched.observed_tracks == plain.observed_tracks
            track, = collected.observed_tracks
            evidence = track.fresh_face_evidence
            assert evidence.supporting_frame_sequences == tuple(range(1, seq + 1))
            assert track.employee_id == (None if seq == 1 else 1)
            assert not ordinary.collection_candidates and not plain.collection_candidates
            sample, = collected.collection_candidates
            assert sample.track_id == track.track_id
            assert sample.jpeg is evidence.aligned_jpeg and sample.jpeg.startswith(b"\xff\xd8")
            assert sample.vector == embedding.tobytes()
            assert sample.selection_reason == "WEAK_MATCH" and sample.best_candidate_id == 1
            assert .65 > sample.best_score > .60
            assert (sample.second_candidate_id, sample.second_score, sample.margin) == (None, None, None)
        replay = mixed.process_batch([RecognitionInput(1, first, collect_faces=True)])[0]
        assert not replay.collection_candidates and not replay.observed_tracks
        for detector, faces in ((disabled_detector, disabled_faces), (mixed_detector, mixed_faces)):
            assert [len(batch) for batch in detector.calls] == [2, 2]
            assert len(faces.crops) == 4 and [len(batch) for batch in faces.chunks] == [2, 2]


@test
def test_collection_distinguishes_match_margin_from_geometric_ambiguity():
    with database([(1, vector(.8, .6)), (2, vector(.75, -.6614378))]) as engine:
        store = load_store(engine)
        faces = Faces()
        service = RecognitionService(Detector(), faces, store, min_hits=1, live_face_margin=.08)
        outcome = process(service, 1, 10., collect_faces=True)
        assert outcome.detections[0].identity_reason_codes == ("AMBIGUOUS_FACE",)
        sample, = outcome.collection_candidates
        assert sample.selection_reason == "INSUFFICIENT_MARGIN"
        assert (sample.best_candidate_id, sample.second_candidate_id) == (1, 2)
        assert abs(sample.best_score - .8) < 1e-6
        assert abs(sample.second_score - .75) < 1e-6 and abs(sample.margin - .05) < 1e-6
        faces.observations = [face(), face(bbox=np.array([120., 30., 220., 130.]))]
        outcome = process(service, 2, 10.5, collect_faces=True)
        assert outcome.detections[0].identity_reason_codes == ("AMBIGUOUS_FACE",)
        assert not outcome.collection_candidates and len(faces.chunks) == 1


@test
def test_collection_accepts_single_owner_rejected_by_the_live_margin():
    with database([(1, vector(.7, np.sqrt(1. - .7 ** 2)))]) as engine:
        store = load_store(engine)
        disabled = RecognitionService(Detector(), Faces(), store, min_hits=1, live_face_margin=.8)
        enabled = RecognitionService(Detector(), Faces(), store, min_hits=1, live_face_margin=.8)
        before = process(disabled, 1, 10.)
        after = process(enabled, 1, 10., collect_faces=True)
        assert before.observed_tracks == after.observed_tracks
        track, = after.detections
        assert track.employee_id is None
        assert track.identity_reason_codes == ("AMBIGUOUS_FACE",)
        assert track.fresh_face_evidence.supporting_frame_sequences == ()
        sample, = after.collection_candidates
        assert sample.selection_reason == "INSUFFICIENT_MARGIN" and sample.best_candidate_id == 1
        assert abs(sample.best_score - .7) < 1e-6
        assert (sample.second_candidate_id, sample.second_score, sample.margin) == (None, None, None)


@test
def test_collection_accepts_real_score_rejection_but_not_a_confident_unconfirmed_vote():
    with database([(1, vector(.651, np.sqrt(1. - .651 ** 2)))]) as engine:
        store = load_store(engine)
        accepted = RecognitionService(Detector(), Faces(), store, min_hits=1)
        outcome = process(accepted, 1, 10., collect_faces=True)
        track, = outcome.detections
        assert track.employee_id is None
        assert track.fresh_face_evidence.supporting_frame_sequences == (1,)
        assert not outcome.collection_candidates

        rejected = RecognitionService(Detector(), Faces(), store, min_hits=1, min_confidence=.85)
        outcome = process(rejected, 1, 10., collect_faces=True)
        assert outcome.detections[0].identity_reason_codes == ("LOW_FACE_SCORE",)
        sample, = outcome.collection_candidates
        assert sample.selection_reason == "LOW_FACE_SCORE" and abs(sample.best_score - .651) < 1e-6


@test
def test_collection_distinguishes_an_unpublished_gallery_from_healthy_empty_revision_zero():
    from app.ai.face_recognition import EmbeddingStore

    with database([], revision=0) as engine:
        faces = Faces()
        store = load_store(engine)
        for unavailable_store, available_faces, expected in (
            (None, faces, None),
            (EmbeddingStore(MODEL_ID), faces, 0),
            (store, None, 0),
            (store, faces, 1),
        ):
            service = RecognitionService(Detector(), available_faces, unavailable_store, min_hits=1)
            if expected is not None:
                service.set_expected_gallery_revision(expected)
            assert not process(service, 1, 10., collect_faces=True).collection_candidates
            assert not service.collection_ready()
        service = RecognitionService(Detector(), faces, store, min_hits=1)
        service.set_expected_gallery_revision(0)
        assert service.collection_ready()
        outcome = process(service, 1, 10., collect_faces=True)
        sample, = outcome.collection_candidates
        assert sample.selection_reason == "EMPTY_GALLERY"
        assert (sample.best_candidate_id, sample.best_score,
                sample.second_candidate_id, sample.second_score, sample.margin) == (None,) * 5


@test
def test_collection_rejects_bad_quality_vector_and_model():
    with database([]) as engine:
        store = load_store(engine)
        for observation, why in (
            (face(det_score=.79), "LOW_FACE_DETECTION"),
            (face(aligned=np.zeros((112, 112, 3), dtype=np.uint8)), "BLURRY_FACE"),
            (face(aligned=None), "BAD_ALIGNMENT"),
            (face(model_id="b" * 64), "FACE_MODEL_MISMATCH"),
        ):
            service = RecognitionService(Detector(), Faces([observation]), store, min_hits=1)
            outcome = process(service, 1, 10., collect_faces=True)
            assert why in outcome.detections[0].identity_reason_codes
            assert not outcome.collection_candidates
        faces = Faces()
        faces.output_vectors = [np.zeros(512, dtype=np.float32)]
        service = RecognitionService(Detector(), faces, store, min_hits=1)
        outcome = process(service, 1, 10., collect_faces=True)
        assert outcome.detections[0].identity_reason_codes == ("BAD_EMBEDDING",)
        assert not outcome.collection_candidates
        faces.output_vectors = None
        faces.after_embed = lambda: setattr(faces, "alignment_id", "different")
        outcome = process(service, 2, 10.5, collect_faces=True)
        assert outcome.detections[0].identity_reason_codes == ("FACE_MODEL_MISMATCH",)
        assert not outcome.collection_candidates and not service.collection_ready()


@test
def test_collection_drops_a_failed_embedding_batch_and_collects_after_recovery():
    with database([]) as engine:
        faces = Faces()
        # This synthetic external model returns the wrong batch size.
        faces.output_vectors = [vector()]
        service = RecognitionService(Detector(), faces, load_store(engine), min_hits=1)
        failed = service.process_batch([
            RecognitionInput(camera, packet(stream=str(camera)), collect_faces=True)
            for camera in (1, 2)
        ])
        assert all(item.face_unavailable and not item.collection_candidates for item in failed)
        faces.output_vectors = None
        recovered = service.process_batch([
            RecognitionInput(camera, packet(2, 10.5, stream=str(camera)), collect_faces=True)
            for camera in (1, 2)
        ])
        assert all(not item.face_unavailable for item in recovered)
        assert [[sample.selection_reason for sample in item.collection_candidates]
                for item in recovered] == [["EMPTY_GALLERY"], ["EMPTY_GALLERY"]]


@test
def test_collection_discards_earlier_camera_material_when_gallery_changes_within_batch():
    from unittest.mock import patch
    from sqlalchemy.orm import Session
    from app.database.models import AttendanceRuntime

    with database([]) as engine:
        store = load_store(engine)
        original_match = store.match
        matched = 0

        def publish_during_second_match(embedding):
            nonlocal matched
            matched += 1
            if matched == 2:
                with Session(engine) as db:
                    db.get(AttendanceRuntime, 1).gallery_revision = 8
                    db.commit()
                    store.refresh(db)
            return original_match(embedding)

        service = RecognitionService(Detector(), Faces(), store, min_hits=1)
        with patch.object(store, "match", side_effect=publish_during_second_match):
            outcomes = service.process_batch([
                RecognitionInput(camera, packet(stream=str(camera)), collect_faces=True)
                for camera in (1, 2)
            ])
        assert matched == 2
        assert all(not outcome.collection_candidates for outcome in outcomes)
        assert all("GALLERY_CHANGED" in outcome.detections[0].identity_reason_codes
                   for outcome in outcomes)


if __name__ == "__main__":
    failed = 0
    for case in TESTS:
        try:
            case()
            print(f"PASS {case.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {case.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(bool(failed))
