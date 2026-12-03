"""Focused recording review regressions: SQLite, fake wall/monotonic time, no devices."""
from contextlib import contextmanager
from datetime import timedelta
from hashlib import sha256
import unittest
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy.orm import Session

from test_recordings import (ACTIVE, BASE, SECRET, PlaybackProcesses, automatic_session, await_playback,
                             current, eventually, play, playback_rig, rejects, rig, rows, set_recording_profile,
                             start, utc)
from app.database.database import immediate_session
from app.media.playback import PlaybackManager
from app.services import camera_service, recording_service, setup_transfer_service
from test_dahua_discovery import batch
from test_setup_transfer import PASSWORD, service as transfer_service


class RecordingRecovery(unittest.TestCase):
    def test_last_segment_publish_retries_before_releasing_recorder_and_is_playable(self):
        with rig() as r:
            manual = start(r, seconds=60)
            job = r.manager.jobs[manual['id']]
            proc = r.factory.processes[0]
            path = proc.appear(duration=60)
            eventually(lambda: rows(r.engine, 'recording_gaps')[0]['ended_at'] is not None)
            proc.final_seconds = 60  # FFmpeg writes the final CSV line during its stop.
            set_recording_profile(r, continuous_recording=True)
            with r.engine.begin() as db:
                db.exec_driver_sql("""CREATE TRIGGER reject_last_segment BEFORE UPDATE OF state ON recording_segments
                    WHEN NEW.state = 'READY' BEGIN SELECT RAISE(ABORT, 'fixture index write unavailable'); END""")
            try:
                r.clock.advance(60)
                job.thread.join(3)
                self.assertFalse(job.thread.is_alive())
                self.assertIsNotNone(proc.poll())
                r.clock.advance(20)
                r.manager._reconcile_automatic()
                self.assertEqual(current(r, manual['id'])['status'], 'STOPPING')
                self.assertEqual(len(rows(r.engine, 'recording_sessions')), 1)
                self.assertIsNone(rows(r.engine, 'recording_connections')[0]['closed_at'])
                self.assertEqual(rows(r.engine, 'recording_segments')[0]['state'], 'UNINDEXED')
                self.assertTrue(path.is_file())
            finally:
                with r.engine.begin() as db:
                    db.exec_driver_sql('DROP TRIGGER reject_last_segment')
            automatic_session(r, after=manual['id'])
            eventually(lambda: len(r.factory.processes) == 2)
            self.assertEqual(len(rows(r.engine, 'recording_sessions')), 2)
            self.assertEqual(utc(current(r, manual['id'])['ended_at']), BASE + timedelta(seconds=60))
            segment, = rows(r.engine, 'recording_segments')
            self.assertEqual((segment['state'], utc(segment['started_at']), utc(segment['ended_at'])),
                             ('READY', BASE, BASE + timedelta(seconds=60)))
            playback = PlaybackManager(r.engine, r.manager.storage, 'ffmpeg-fixture', 'ffprobe-fixture',
                                       now=r.clock.now, monotonic=r.clock.monotonic)
            r.app.state.playbacks = playback
            encoder = PlaybackProcesses(r)
            with patch('subprocess.Popen', side_effect=encoder.popen), patch('subprocess.run', side_effect=encoder.run):
                try:
                    clip = play(r)
                    eventually(lambda: encoder.processes and encoder.processes[0]).publish(2)
                    await_playback(r, clip['id'], {'READY'})
                    self.assertEqual(utc(clip['to']), BASE + timedelta(seconds=60))
                    self.assertTrue(path.is_file())
                finally:
                    playback.shutdown()

    def test_removed_final_file_is_not_published_from_a_stale_probe_after_database_retry(self):
        with rig() as r:
            manual = start(r, seconds=60)
            job = r.manager.jobs[manual['id']]
            proc = r.factory.processes[0]
            path = proc.appear(duration=60)
            eventually(lambda: rows(r.engine, 'recording_gaps')[0]['ended_at'] is not None)
            proc.final_seconds = 60
            with r.engine.begin() as db:
                db.exec_driver_sql("""CREATE TRIGGER block_last_index BEFORE UPDATE OF state ON recording_segments
                    WHEN NEW.state='READY' BEGIN SELECT RAISE(ABORT, 'fixture write unavailable'); END""")
            try:
                r.clock.advance(60)
                job.thread.join(3)
                self.assertFalse(job.thread.is_alive())
                self.assertIsNotNone(proc.poll())
                self.assertTrue(path.resolve().is_relative_to(r.root.resolve()))
                path.unlink()
            finally:
                with r.engine.begin() as db:
                    db.exec_driver_sql('DROP TRIGGER block_last_index')
            r.manager._reconcile_automatic()
            self.assertEqual(current(r, manual['id'])['status'], 'COMPLETED')
            self.assertEqual(rows(r.engine, 'recording_segments')[0]['state'], 'MISSING')
            for endpoint in ('days', 'cameras'):
                value = r.client.json('GET', '/api/recordings/' + endpoint
                                      + '?from=2026-11-12T10:00:00Z&to=2026-11-12T10:01:00Z')
                self.assertEqual(value['cameras'], [])

    def test_batch_after_reader_start_failure_can_record_later_camera_without_republishing(self):
        with rig() as r:
            payload = batch(nvr_host='batch.invalid')
            with patch.object(r.app.state.manager, 'start', side_effect=RuntimeError('fixture reader unavailable')):
                with self.assertRaisesRegex(RuntimeError, 'fixture reader unavailable'):
                    r.client.request('POST', '/api/cameras/batch', payload)
                committed = r.client.json('GET', '/api/cameras')
                later, = [camera for camera in committed if camera['nvr_host'] == 'batch.invalid' and camera['channel'] == 2]
                manual = r.manager.start(later['id'], uuid4(), 60)
                with patch.object(r.manager, 'source_changed', side_effect=AssertionError('batch replay reactivated a camera')):
                    replay = r.client.json('POST', '/api/cameras/batch', payload, status=201)
            self.assertEqual([camera['channel'] for camera in replay['cameras']], [1, 2])
            self.assertEqual(current(r, manual.id)['camera_id'], later['id'])
            self.assertEqual(len(rows(r.engine, 'cameras')), 3)
            self.assertEqual(len(r.factory.processes), 1)

    def test_unreadable_old_connection_does_not_block_startup_of_other_camera(self):
        with rig() as r:
            saved = start(r, seconds=60)
            old_directory = r.factory.processes[0].pattern.parent
            r.factory.processes[0].final_seconds = 60
            r.manager.stop(saved['id'])
            other = r.client.json('POST', '/api/cameras', {'name': 'Second', 'nvr_host': 'second.invalid',
                'username': 'op', 'password': SECRET}, status=201)
            r.manager.shutdown()
            r.client.json('PUT', f"/api/cameras/{other['id']}/profile", {'expected_revision': 0, 'continuous_recording': True})
            path_type = type(old_directory)
            iterdir = path_type.iterdir

            def unreadable(directory):
                if directory == old_directory:
                    raise PermissionError('fixture connection temporarily unreadable')
                return iterdir(directory)

            with patch.object(path_type, 'iterdir', unreadable):
                r.manager = r.make_manager()
                eventually(lambda: any(s['camera_id'] == other['id'] and s['status'] in ACTIVE
                                       for s in rows(r.engine, 'recording_sessions')))
            self.assertEqual({s['state'] for s in rows(r.engine, 'recording_segments')}, {'MISSING'})

    def test_newer_update_delivered_before_creation_is_not_lost(self):
        with rig() as r:
            with Session(r.engine) as db:
                source = camera_service.create_camera(db, camera_service.CameraCreate(
                    name="New", nvr_host="initial.invalid", username="op", password=SECRET))
                newer, _ = camera_service.update_camera(db, source, camera_service.CameraUpdate(channel=3))
            r.manager.source_changed(newer)
            rejects(409, lambda: r.manager.start(source.id, uuid4(), 60), 'CAMERA_RESTART_REQUIRED')
            r.manager.source_changed(source)
            self.assertEqual(r.manager.start(source.id, uuid4(), 60).source_revision, newer.source_revision)

    def test_transfer_is_inert_at_commit_even_with_reused_camera_id_until_restart(self):
        with rig(start_manager=False) as r:
            set_recording_profile(r, continuous_recording=True)
            transfer = transfer_service(r.engine)
            blob = transfer.export(PASSWORD)
            set_recording_profile(r, continuous_recording=False)
            r.manager = r.make_manager()
            self.assertEqual(r.client.request('DELETE', f'/api/cameras/{r.source.id}')[0], 204)

            @contextmanager
            def after_commit(*args, **kwargs):
                with immediate_session(*args, **kwargs) as db:
                    yield db
                # On the far side of the actual commit, BEFORE restart_required flips.
                self.assertFalse(transfer.restart_required)
                r.manager._reconcile_automatic()
                self.assertEqual(rows(r.engine, 'recording_sessions'), [])
                rejects(409, lambda: start(r), 'CAMERA_RESTART_REQUIRED')

            with patch.object(setup_transfer_service, 'immediate_session', after_commit):
                transfer.import_setup(blob, PASSWORD, request_id=uuid4(), expected_sha256=sha256(blob).hexdigest())
            self.assertEqual(r.factory.processes, [])
            # New CRUD-published cameras still work during this run.
            created = r.client.json('POST', '/api/cameras', {'name': 'New', 'nvr_host': 'new.invalid',
                'username': 'operator', 'password': SECRET}, status=201)
            manual = r.manager.start(created['id'], uuid4(), 60)
            self.assertNotEqual(manual.camera_id, r.source.id)
            self.assertEqual(len(r.factory.processes), 1)
            r.manager.shutdown()
            r.manager = r.make_manager()
            automatic_session(r)
            eventually(lambda: len(r.factory.processes) == 2)

    def test_manual_owner_that_dies_after_stop_allows_scheduled_successor(self):
        with rig() as r:
            manual = start(r, seconds=60)
            proc = r.factory.processes[0]
            set_recording_profile(r, continuous_recording=True)
            with patch('app.media.recorder.stop_process', side_effect=OSError('still running')):
                r.clock.advance(60)
                eventually(lambda: current(r, manual['id'])['reason_code'] == 'MEDIA_STOP_PENDING')
                self.assertIsNone(proc.poll())
                self.assertEqual(len(r.factory.processes), 1)
            proc.finish()
            automatic_session(r, after=manual['id'])
            self.assertEqual(current(r, manual['id'])['status'], 'COMPLETED')

    def test_unavailable_directory_in_late_finalizer_cannot_stop_other_cameras(self):
        with rig() as r:
            set_recording_profile(r, continuous_recording=True)
            auto = automatic_session(r)
            proc = eventually(lambda: r.factory.processes and r.factory.processes[0])
            with patch('app.media.recorder.stop_process', side_effect=OSError('still running')):
                set_recording_profile(r, continuous_recording=False)
                eventually(lambda: current(r, auto['id'])['reason_code'] == 'MEDIA_STOP_PENDING')
            with r.manager.lock:
                proc.pattern.parent.rename(proc.pattern.parent.with_name('moved-fixture'))
                proc.finish()
            other = r.client.json('POST', '/api/cameras', {'name': 'Second', 'nvr_host': 'second.invalid',
                'username': 'op', 'password': SECRET}, status=201)
            r.client.json('PUT', f"/api/cameras/{other['id']}/profile", {'expected_revision': 0, 'continuous_recording': True})
            eventually(lambda: any(s['camera_id'] == other['id'] and s['status'] in ACTIVE
                                   for s in rows(r.engine, 'recording_sessions')))
            self.assertEqual(current(r, auto['id'])['reason_code'], 'MEDIA_FINALIZATION_FAILED')

    def test_failed_terminal_commit_preserves_original_intent_and_admission_slot(self):
        with rig() as r:
            manual = start(r, seconds=60)
            proc = r.factory.processes[0]
            set_recording_profile(r, continuous_recording=True)
            with r.engine.begin() as db:
                db.exec_driver_sql("""CREATE TRIGGER reject_terminal BEFORE UPDATE OF status ON recording_sessions
                    WHEN NEW.status IN ('FAILED','COMPLETED','INTERRUPTED','STOPPED')
                    BEGIN SELECT RAISE(ABORT, 'fixture write unavailable'); END""")
            r.clock.advance(60)
            eventually(lambda: proc.poll() is not None)
            r.manager._reconcile_automatic()
            self.assertEqual(len(rows(r.engine, 'recording_sessions')), 1)
            # Persisting the intent is delayed, not the end of the footage.
            r.manager.jobs[manual['id']].thread.join(2)
            r.clock.advance(20)
            with r.engine.begin() as db:
                db.exec_driver_sql('DROP TRIGGER reject_terminal')
            automatic_session(r, after=manual['id'])
            old = current(r, manual['id'])
            self.assertEqual((old['status'], old['reason_code']), ('COMPLETED', None))
            self.assertEqual(utc(old['ended_at']), BASE + timedelta(seconds=60))
            self.assertEqual(len(rows(r.engine, 'recording_sessions')), 2)

    def test_catalog_subtracts_overlapping_adjacent_and_open_gaps_at_midnight(self):
        with playback_rig(duration=60, policy={'attendance_utc_offset_minutes': 839}) as r:
            # BASE 10:00 UTC + 13:59 = 23:59 local; extend across midnight.
            with r.engine.begin() as db:
                session = db.exec_driver_sql('SELECT id FROM recording_sessions').scalar_one()
                db.exec_driver_sql('UPDATE recording_segments SET ended_at=?',
                    ((BASE + timedelta(seconds=120)).isoformat(' '),))
                # Older SQLite rows can omit trailing fractional zeros. A gap
                # ending exactly at a six-digit API bound must not leak an instant.
                for a, b in [(30, 50), (40, 60), (60, 75), (90, None)]:
                    db.exec_driver_sql('INSERT INTO recording_gaps(id,session_id,started_at,ended_at,reason_code) VALUES(?,?,?,?,?)',
                        (str(uuid4()), session, (BASE + timedelta(seconds=a)).isoformat(' '),
                         (BASE + timedelta(seconds=b)).isoformat(' ') if b else None, 'CONNECTION_LOST'))

            def check(a, b, dates):
                lower, upper = (BASE + timedelta(seconds=s) for s in (a, b))
                query = f'?from={lower.isoformat()}Z&to={upper.isoformat()}Z'
                days = r.client.json('GET', '/api/recordings/days' + query)['cameras']
                cameras = r.client.json('GET', '/api/recordings/cameras' + query)['cameras']
                self.assertEqual([d for row in days for d in row['days']], dates)
                self.assertEqual([row['camera_id'] for row in cameras], [r.source.id] if dates else [])

            check(30, 75, [])
            check(59, 60, [])
            check(0, 30, ['2026-11-12'])
            check(25, 70, ['2026-11-12'])
            check(75, 90, ['2026-11-13'])
            check(89, 120, ['2026-11-13'])
            check(90, 120, [])
            check(0, 120, ['2026-11-12', '2026-11-13'])

    def test_offline_slice_rotation_keeps_retry_deadline_and_exponent(self):
        with rig(start_manager=False) as r, patch.object(recording_service, 'AUTOMATIC_SLICE_SECONDS', 60):
            set_recording_profile(r, continuous_recording=True)
            r.factory.failure = True
            r.manager = r.make_manager()
            first = automatic_session(r)
            def closed_connections():
                return sum(row['closed_at'] is not None for row in rows(r.engine, 'recording_connections'))

            eventually(lambda: current(r, first['id'])['reason_code'] == 'MEDIA_LAUNCH_FAILED')
            r.clock.advance(1)
            eventually(lambda: closed_connections() == 2)
            r.clock.advance(58)
            eventually(lambda: closed_connections() == 3)
            r.clock.advance(1)
            eventually(lambda: current(r, first['id'])['status'] == 'COMPLETED')
            r.manager._reconcile_automatic()
            self.assertEqual(len(rows(r.engine, 'recording_sessions')), 1)
            r.clock.advance(4)
            following = automatic_session(r, after=first['id'])
            eventually(lambda: current(r, following['id'])['reason_code'] == 'MEDIA_LAUNCH_FAILED')
            r.clock.advance(3)
            r.factory.failure = False

            def tick():
                if r.factory.processes:
                    return True
                r.clock.advance(.25)

            eventually(tick)
            created = sorted(utc(c['created_at']) for c in rows(r.engine, 'recording_connections'))
            self.assertGreaterEqual(created[3] - created[2], timedelta(seconds=4))
            self.assertGreaterEqual(created[4] - created[3], timedelta(seconds=8))


if __name__ == '__main__':
    unittest.main()
