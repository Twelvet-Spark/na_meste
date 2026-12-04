"""Face collection ownership contracts on an isolated, freshly installed SQLite DB."""
import sys
import unittest
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database.attendance_schema import initialize_attendance_schema
from app.database.models import Employee, FaceCollectionSample
from app.services.employee_service import delete_employee

START = '2026-12-04 10:00:00'
CAPTURE = '2026-12-04 10:01:00'
END = '2026-12-04 10:05:00'
EXPIRY = '2026-12-11 10:01:00'
DIGEST = 'a' * 64


def uid():
    return str(uuid4())


class CollectionConstraints(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite://')
        self.addCleanup(self.engine.dispose)
        self.db = self.engine.connect()
        self.addCleanup(self.db.close)
        self.sql('PRAGMA foreign_keys=ON')
        self.db.commit()
        initialize_attendance_schema(self.engine)
        self.pilot = uid()
        self.insert('pilots', id=self.pilot, created_at=START, g0_revision=3, g0_faces='[]', active_owners='[]',
                    model_id=DIGEST, alignment_id='align', min_margin=0.08, capture_policy='{}')
        self.camera('Original camera')
        self.employee(1, 'First employee')
        self.employee(2, 'Second employee')

    def sql(self, sql, *params):
        return self.db.exec_driver_sql(sql, params)

    def insert(self, table, *, replace=False, **values):
        columns = ', '.join(values)
        marks = ', '.join('?' for _ in values)
        verb = 'INSERT OR REPLACE' if replace else 'INSERT'
        self.sql(f'{verb} INTO face_collection_{table} ({columns}) VALUES ({marks})', *values.values())

    def camera(self, name, camera_id=1):
        self.sql("INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,stream_type,enabled,"
                 "created_at,updated_at) VALUES (?,?,'unused',554,'u','p',?,'main',1,?,?)",
                 camera_id, name, camera_id, START, START)
        self.sql('INSERT INTO camera_profiles (camera_id,ai_enabled,time_tracking,revision,updated_at,source_revision) '
                 'VALUES (?,1,0,0,?,1)', camera_id, START)
        incarnation = self.sql('SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=?',
                               camera_id).scalar_one()
        if camera_id == 1:
            self.incarnation = incarnation
        return incarnation

    def employee(self, employee_id, name):
        self.sql('INSERT INTO employees (id,name,active,created_at,updated_at) VALUES (?,?,1,?,?)',
                 employee_id, name, START, START)

    def session(self, role='REFERENCE', *, camera=True):
        session_id = uid()
        self.insert('sessions', id=session_id, pilot_id=self.pilot, role=role, start_utc=START, end_utc=END)
        if camera:
            self.slot(session_id)
        return session_id

    def slot(self, session_id, *, incarnation=None, revision=1, camera_id=1, name='Original camera'):
        self.insert('session_cameras', session_id=session_id, camera_id=camera_id,
                    incarnation=incarnation or self.incarnation, source_revision=revision, camera_name=name)

    def stop(self, session_id):
        self.sql("UPDATE face_collection_sessions SET state='STOPPED',stopped_at=? WHERE id=?", END, session_id)

    def track(self, *, stream='stream-1', generation='generation-1', revision=1, incarnation=None):
        track_id = uid()
        self.insert('tracks', id=track_id, pilot_id=self.pilot, camera_incarnation=incarnation or self.incarnation,
                    source_revision=revision, stream_id=stream, tracking_generation=generation, track_id=5)
        return track_id

    def group(self, session_id, track_id, camera_id=1):
        group_id = uid()
        self.insert('groups', id=group_id, session_id=session_id, camera_id=camera_id, track_key_id=track_id,
                    created_at=START)
        return group_id

    def sample(self, group_id, *, replace=False, **changes):
        values = dict(id=uid(), group_id=group_id, seq=1, captured_at=CAPTURE, camera_name='Original camera',
                      native_width=50, native_height=56, sharpness=12.0, det_score=0.8, selection_reason='UNKNOWN',
                      model_id=DIGEST, alignment_id='align', gallery_revision=3, crop_sha256=DIGEST,
                      material_key=uid(), material_bytes=10, expires_at=EXPIRY)
        values.update(changes)
        self.insert('samples', replace=replace, **values)
        return values['id']

    def label(self, sample_id, employee_id=1, revision=1):
        self.sql("UPDATE face_collection_samples SET decision='EMPLOYEE',labeled_employee_id=?,label_revision=?,"
                 'labeled_at=? WHERE id=?', employee_id, revision, END, sample_id)

    def face(self, face_id=1, employee_id=1):
        self.sql("INSERT INTO employee_faces (id,employee_id,embedding,created_at) VALUES (?,?,x'00',?)",
                 face_id, employee_id, END)

    def origin(self, sample_id, track_id, *, face_id=1, employee_id=1, camera_name='Original camera'):
        key = uid()
        self.insert('origins', face_id=face_id, employee_id=employee_id, origin_key=key, pilot_id=self.pilot,
                    source_sample_id=sample_id, source_track_id=track_id, crop_sha256=DIGEST,
                    camera_name=camera_name, created_at=END)
        return key

    def test_pilot_snapshot_cannot_be_rewritten_between_sessions(self):
        self.session()
        with self.assertRaises(IntegrityError):
            self.sql('UPDATE face_collection_pilots SET g0_revision=4 WHERE id=?', self.pilot)
        with self.assertRaises(IntegrityError):
            self.sql('UPDATE face_collection_pilots SET min_margin=0.0 WHERE id=?', self.pilot)

    def test_camera_id_reuse_does_not_rebind_history_or_accept_stale_slots(self):
        session = self.session()
        group = self.group(session, self.track())
        self.sample(group)
        old = self.incarnation
        self.sql('DELETE FROM cameras WHERE id=1')
        self.assertEqual(self.sql('SELECT release_reason FROM face_collection_session_cameras '
                                  'WHERE session_id=? AND released_at IS NOT NULL', session).scalar_one(),
                         'CAMERA_DELETED')
        self.camera('Replacement camera')
        self.assertNotEqual(self.incarnation, old)
        with self.assertRaises(IntegrityError):
            self.sample(group, seq=2, crop_sha256='b' * 64)
        new_session = self.session(camera=False)
        with self.assertRaises(IntegrityError):
            self.slot(new_session, incarnation=old)
        self.slot(new_session, name='Replacement camera')
        self.assertEqual(self.sql('SELECT incarnation,camera_name FROM face_collection_session_cameras '
                                  'WHERE session_id=?', session).one(), (old, 'Original camera'))

    def test_camera_revision_change_releases_only_the_stale_slot(self):
        session = self.session()
        group = self.group(session, self.track())
        other_incarnation = self.camera('Unchanged camera', 2)
        self.slot(session, camera_id=2, incarnation=other_incarnation, name='Unchanged camera')
        other_group = self.group(session, self.track(incarnation=other_incarnation), camera_id=2)
        new_session = self.session(camera=False)
        with self.assertRaises(IntegrityError):
            self.slot(new_session)
        with self.assertRaises(IntegrityError):
            self.sql('INSERT OR REPLACE INTO face_collection_session_cameras '
                     '(session_id,camera_id,incarnation,source_revision,camera_name) VALUES (?,1,?,1,?)',
                     new_session, self.incarnation, 'Original camera')
        self.assertEqual(self.sql('SELECT session_id FROM face_collection_session_cameras '
                                  'WHERE camera_id=1 AND released_at IS NULL').scalar_one(), session)
        self.sql('UPDATE camera_profiles SET source_revision=2 WHERE camera_id=1')
        with self.assertRaises(IntegrityError):
            self.sample(group)
        self.assertEqual(self.sql('SELECT camera_id,release_reason FROM face_collection_session_cameras '
                                  'WHERE session_id=? ORDER BY camera_id', session).all(),
                         [(1, 'SOURCE_CHANGED'), (2, None)])
        self.slot(new_session, revision=2)
        self.sample(other_group, camera_name='Unchanged camera')
        with self.assertRaises(IntegrityError):
            self.group(new_session, self.track(stream='other-stream', revision=1))
        with self.assertRaises(IntegrityError):
            self.sql('UPDATE face_collection_session_cameras SET released_at=NULL WHERE session_id=?', session)
        self.stop(session)
        self.assertEqual(self.sql('SELECT camera_id FROM face_collection_session_cameras '
                                  'WHERE session_id=? AND released_at IS NULL', session).all(), [])
        self.assertEqual(self.sql('SELECT session_id FROM face_collection_session_cameras '
                                  'WHERE released_at IS NULL').scalar_one(), new_session)

    def test_track_key_spans_sessions_but_not_streams_or_generations(self):
        reference = self.session()
        track = self.track()
        self.group(reference, track)
        self.stop(reference)
        evaluation = self.session('EVALUATION')
        self.group(evaluation, track)
        with self.assertRaises(IntegrityError):
            self.group(evaluation, track)
        with self.assertRaises(IntegrityError):
            self.track()
        reconnected = self.track(stream='stream-2')
        restarted = self.track(generation='generation-2')
        self.group(evaluation, reconnected)
        self.group(evaluation, restarted)
        self.sql('DELETE FROM face_collection_sessions WHERE id=?', reference)
        self.assertEqual(self.sql('SELECT reference_seen FROM face_collection_tracks WHERE id=?', track).scalar_one(), 1)
        self.assertEqual(self.sql('SELECT reference_seen FROM face_collection_tracks WHERE id=?', reconnected).scalar_one(), 0)

    def test_evaluation_sample_cannot_be_promoted_or_reclassified(self):
        evaluation = self.session('EVALUATION')
        track = self.track()
        sample = self.sample(self.group(evaluation, track))
        self.label(sample)
        self.face()
        with self.assertRaises(IntegrityError):
            self.origin(sample, track)
        with self.assertRaises(IntegrityError):
            self.sql("UPDATE face_collection_sessions SET role='REFERENCE' WHERE id=?", evaluation)
        with self.assertRaises(IntegrityError):
            self.sql("INSERT OR REPLACE INTO face_collection_sessions (id,pilot_id,role,start_utc,end_utc) "
                     "VALUES (?,?,'REFERENCE',?,?)", evaluation, self.pilot, START, END)
        self.assertEqual(self.sql('SELECT promoted FROM face_collection_samples WHERE id=?', sample).scalar_one(), 0)

    def test_sample_window_duplicates_and_label_close_are_enforced(self):
        group = self.group(self.session(), self.track())
        with self.assertRaises(IntegrityError):
            self.sample(group, captured_at=END)
        with self.assertRaises(IntegrityError):
            self.sample(group, gallery_revision=4)
        sample = self.sample(group, captured_at=START)
        with self.assertRaises(IntegrityError):
            self.sample(group, crop_sha256='b' * 64)
        with self.assertRaises(IntegrityError):
            self.sample(group, seq=2)
        with self.assertRaises(IntegrityError):
            self.label(sample, revision=2)
        self.label(sample)
        with self.assertRaises(IntegrityError):
            self.sample(group, seq=2, crop_sha256='b' * 64)

    def test_replacing_sample_at_duplicate_seq_or_crop_preserves_original(self):
        group = self.group(self.session(), self.track())
        sample = self.sample(group)
        with self.assertRaises(IntegrityError):
            self.sample(group, replace=True, crop_sha256='b' * 64)
        with self.assertRaises(IntegrityError):
            self.sample(group, replace=True, seq=2)
        self.assertEqual(self.sql('SELECT id,seq,crop_sha256 FROM face_collection_samples WHERE group_id=?',
                                  group).one(), (sample, 1, DIGEST))

    def test_candidate_scores_allow_persisted_normalization_tolerance(self):
        sample = self.sample(self.group(self.session(), self.track()),
                             best_candidate_id=1, best_candidate_name='First employee', best_employee_id=1,
                             best_score=1.00100005,
                             second_candidate_id=2, second_candidate_name='Second employee', second_employee_id=2,
                             second_score=-1.00100005, margin=2.0020001)
        self.assertEqual(self.sql('SELECT best_score,second_score,margin FROM face_collection_samples WHERE id=?',
                                  sample).one(), (1.00100005, -1.00100005, 2.0020001))

    def test_candidate_deletion_keeps_snapshot_without_rebinding_on_id_reuse(self):
        sample = self.sample(self.group(self.session(), self.track()), best_candidate_id=2,
                             best_candidate_name='Second employee', best_employee_id=2, best_score=0.0)
        self.sql('DELETE FROM employees WHERE id=2')
        self.employee(2, 'Replacement employee')
        with self.assertRaises(IntegrityError):
            self.sql('UPDATE face_collection_samples SET best_employee_id=2 WHERE id=?', sample)
        self.assertEqual(self.sql('SELECT best_candidate_id,best_candidate_name,best_employee_id,best_score,'
                                  'second_candidate_id,second_score,margin FROM face_collection_samples WHERE id=?',
                                  sample).one(), (2, 'Second employee', None, 0.0, None, None, None))

    def test_confirmed_label_blocks_employee_delete_until_explicit_sample_cleanup(self):
        sample = self.sample(self.group(self.session(), self.track()))
        self.label(sample)
        with self.assertRaises(IntegrityError):
            self.sql('DELETE FROM employees WHERE id=1')
        self.sql('DELETE FROM face_collection_samples WHERE id=?', sample)
        self.sql('DELETE FROM employees WHERE id=1')
        self.employee(1, 'Replacement employee')
        self.assertEqual(self.sql('SELECT labeled_employee_id FROM face_collection_samples').all(), [])

    def test_employee_service_preserves_labels_and_imported_origins_but_allows_hint_cleanup(self):
        sample = self.sample(self.group(self.session(), self.track()), best_candidate_id=2,
                             best_candidate_name='Second employee', best_employee_id=2, best_score=0.4)
        self.label(sample)
        self.db.commit()
        with Session(self.engine) as session:
            with self.assertRaises(HTTPException) as refusal:
                delete_employee(session, session.get(Employee, 1))
            self.assertEqual(refusal.exception.status_code, 409)
            stored = session.get(FaceCollectionSample, sample)
            self.assertEqual(stored.labeled_employee_id, 1)
            session.rollback()
            delete_employee(session, session.get(Employee, 2))
            stored = session.get(FaceCollectionSample, sample)
            self.assertEqual((stored.best_candidate_id, stored.best_employee_id), (2, None))
        self.sql('DELETE FROM face_collection_samples WHERE id=?', sample)
        self.face()
        origin_key = uid()
        self.insert('origins', face_id=1, employee_id=1, origin_key=origin_key, created_at=END)
        self.db.commit()
        with Session(self.engine) as session:
            with self.assertRaises(HTTPException) as refusal:
                delete_employee(session, session.get(Employee, 1))
            self.assertEqual(refusal.exception.status_code, 409)
        self.assertEqual(self.sql('SELECT origin_key FROM face_collection_origins WHERE face_id=1').scalar_one(), origin_key)
        self.assertEqual(self.sql('SELECT employee_id FROM employee_faces WHERE id=1').scalar_one(), 1)

    def test_origin_survives_session_cleanup_and_revocation_does_not_erase_exclusion(self):
        reference = self.session()
        track = self.track()
        group = self.group(reference, track)
        self.sql("UPDATE cameras SET name='Name at capture' WHERE id=1")
        # The camera is renamed while the captured sample is waiting for the writer.
        self.sql("UPDATE cameras SET name='New name' WHERE id=1")
        sample = self.sample(group, camera_name='Name at capture')
        self.assertEqual(self.sql('SELECT camera_name FROM face_collection_samples WHERE id=?', sample).scalar_one(),
                         'Name at capture')
        self.label(sample)
        self.face(employee_id=2)
        with self.assertRaises(IntegrityError):
            self.origin(sample, track, camera_name='Name at capture')
        self.face(face_id=2, employee_id=1)
        with self.assertRaises(IntegrityError):
            self.origin(sample, track, face_id=2, camera_name='New name')
        key = self.origin(sample, track, face_id=2, camera_name='Name at capture')
        self.assertEqual(self.sql('SELECT promoted FROM face_collection_samples WHERE id=?', sample).scalar_one(), 1)
        with self.assertRaises(IntegrityError):
            self.label(sample, employee_id=2, revision=2)
        self.sql('DELETE FROM face_collection_sessions WHERE id=?', reference)
        self.assertEqual(self.sql('SELECT origin_key,source_sample_id,camera_name FROM face_collection_origins '
                                  'WHERE face_id=2').one(), (key, sample, 'Name at capture'))
        self.assertEqual(self.sql('SELECT employee_id FROM employee_faces WHERE id=2').scalar_one(), 1)
        with self.assertRaises(IntegrityError):
            self.sql('DELETE FROM employees WHERE id=1')
        self.sql('DELETE FROM face_collection_origins WHERE face_id=2')
        self.sql('DELETE FROM employee_faces WHERE id=2')
        self.assertEqual(self.sql('SELECT reference_seen FROM face_collection_tracks WHERE id=?', track).scalar_one(), 1)
        self.assertEqual(self.sql('SELECT crop_sha256 FROM face_collection_reference_crops WHERE pilot_id=?',
                                  self.pilot).scalar_one(), DIGEST)
        with self.assertRaises(IntegrityError):
            self.sql('DELETE FROM face_collection_reference_crops WHERE pilot_id=?', self.pilot)
        self.sql('DELETE FROM face_collection_pilots WHERE id=?', self.pilot)
        self.assertEqual(self.sql('SELECT pilot_id FROM face_collection_reference_crops').all(), [])

    def test_request_receipt_survives_session_cleanup_without_id_reuse(self):
        session = self.session()
        request = uid()
        self.insert('requests', id=request, operation='START', payload_sha256=DIGEST,
                    result=f'{{"session_id":"{session}"}}', created_at=START)
        self.sql('DELETE FROM face_collection_sessions WHERE id=?', session)
        with self.assertRaises(IntegrityError):
            self.insert('requests', id=request, operation='LABEL', payload_sha256='b' * 64, result='{}', created_at=END)
        self.assertEqual(self.sql("SELECT operation,json_extract(result,'$.session_id') FROM face_collection_requests "
                                  'WHERE id=?', request).one(), ('START', session))

    def test_report_keeps_aggregates_and_provenance_after_relabel_or_cleanup(self):
        evaluation = self.session('EVALUATION')
        group = self.group(evaluation, self.track())
        first = self.sample(group)
        second = self.sample(group, seq=2, crop_sha256='b' * 64)
        for sample in (first, second):
            self.label(sample)
        reports = [uid(), uid()]
        for report, sample in zip(reports, (first, second)):
            self.insert('reports', id=report, pilot_id=self.pilot, created_at=END, input_sha256=DIGEST,
                        input_manifest='{"g0_revision":3}', aggregates='{"correct":1}')
            self.insert('report_inputs', report_id=report, sample_id=sample, label_revision=1)
        with self.assertRaises(IntegrityError):
            self.sql("INSERT OR REPLACE INTO face_collection_reports "
                     "(id,pilot_id,created_at,input_sha256,input_manifest,aggregates) VALUES (?,?,?,?,'{}','{}')",
                     reports[0], self.pilot, END, DIGEST)
        with self.assertRaises(IntegrityError):
            self.sql('DELETE FROM face_collection_report_inputs WHERE report_id=?', reports[0])
        self.label(first, employee_id=2, revision=2)
        self.assertEqual([self.sql('SELECT is_current,reproducible FROM face_collection_reports WHERE id=?', report).one()
                          for report in reports], [(0, 0), (1, 1)])
        self.sql('DELETE FROM face_collection_sessions WHERE id=?', evaluation)
        self.assertCountEqual(self.sql('SELECT id,aggregates,is_current,reproducible FROM face_collection_reports').all(),
                              [(report, '{"correct":1}', 0, 0) for report in reports])
        self.assertCountEqual(self.sql('SELECT sample_id,label_revision FROM face_collection_report_inputs').all(),
                              [(first, 1), (second, 1)])

    def test_reports_track_exact_gallery_dependencies_without_mutating_totals(self):
        reports = [uid() for _ in range(4)]
        for face_id, report in enumerate(reports, start=1):
            self.face(face_id)
            self.sql('INSERT INTO face_model_metadata (face_id,model_id,alignment_id,created_at) VALUES (?,?,?,?)',
                     face_id, DIGEST, 'align', START)
            self.insert('reports', id=report, pilot_id=self.pilot, created_at=END, input_sha256=DIGEST,
                        input_manifest='{}', aggregates='{"correct":1}')
            self.insert('report_faces', report_id=report, face_id=face_id, gallery='G0', embedding_sha256=DIGEST)
            self.insert('report_faces', report_id=report, face_id=face_id, gallery='G1', embedding_sha256=DIGEST)

        def flags():
            return [self.sql('SELECT is_current,reproducible FROM face_collection_reports WHERE id=?', report).one()
                    for report in reports]

        self.sql("UPDATE employee_faces SET thumbnail=x'01' WHERE id=4")
        self.sql('UPDATE face_model_metadata SET created_at=? WHERE face_id=4', END)
        self.sql("INSERT INTO face_model_metadata(face_id,model_id,alignment_id,created_at) VALUES (4,?,'unused',?) "
                 'ON CONFLICT(face_id) DO NOTHING', DIGEST, END)
        self.assertEqual(flags(), [(1, 1)] * 4)
        self.sql("UPDATE employee_faces SET embedding=x'01' WHERE id=1")
        self.assertEqual(flags(), [(0, 0), (1, 1), (1, 1), (1, 1)])
        self.sql("INSERT OR REPLACE INTO face_model_metadata(face_id,model_id,alignment_id,created_at) "
                 "VALUES (2,?,'changed',?)", DIGEST, START)
        self.assertEqual(flags(), [(0, 0), (0, 0), (1, 1), (1, 1)])
        self.sql('DELETE FROM employee_faces WHERE id=3')
        self.face(3)
        self.assertEqual(flags(), [(0, 0), (0, 0), (0, 0), (1, 1)])
        self.assertEqual(self.sql('SELECT aggregates FROM face_collection_reports').all(), [('{"correct":1}',)] * 4)
        self.assertEqual(self.sql('SELECT face_id,gallery,embedding_sha256 FROM face_collection_report_faces '
                                  'WHERE report_id=? ORDER BY gallery', reports[2]).all(),
                         [(3, 'G0', DIGEST), (3, 'G1', DIGEST)])


if __name__ == '__main__':
    unittest.main(verbosity=2)
