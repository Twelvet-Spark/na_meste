import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import venv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from app.ai.face_probe import FaceProbe, ProbeWindow
from app.ai.recognition_service import RecognitionService


ROOT = Path(__file__).resolve().parents[1]


def pipeline(box=(100, 40, 300, 440), *, face=True, match=(7, 0.8)):
    calls = []
    detection = SimpleNamespace(bbox=np.array([10, 15, 54, 67]), det_score=0.75,
                                embedding=np.array([1.0]))

    def detect_face(_crop, *, max_num):
        calls.append('face')
        return [detection] if face else []

    def best_match(_embedding):
        calls.append('match')
        return match

    service = RecognitionService(
        SimpleNamespace(detect=lambda _frame: [(np.array(box), 0.9)]),
        SimpleNamespace(detect=detect_face),
        SimpleNamespace(best_match=best_match, employee_name=lambda ident: 'TEST_NAME' if ident else None),
    )
    return service, calls


class FaceProbeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix='probe ')))
        self.directory = self.root / 'data' / 'face-probe'
        self.request = self.directory / 'request.json'
        self.reply = self.directory / 'reply.json'
        self.probe = FaceProbe(self.directory)
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def write_request(self, *, expires=None, ident=None, camera=1):
        self.directory.mkdir(parents=True, exist_ok=True)
        ident = ident or uuid4().hex
        self.request.write_text(json.dumps({
            'id': ident, 'camera': camera, 'expires': time.time() + 5 if expires is None else expires,
        }), encoding='utf-8')
        return ident

    def read_reply(self):
        return json.loads(self.reply.read_text(encoding='utf-8'))

    def test_no_measurement_creates_no_files_and_expired_or_invalid_requests_are_ignored(self):
        self.probe.tick(10)
        self.assertFalse(self.directory.exists())
        self.write_request(expires=time.time() - 1)
        self.probe.tick(11)
        self.write_request(camera=True)
        self.probe.tick(12)
        self.request.write_text('{', encoding='ascii')
        self.probe.tick(13)
        # Some Python versions reject nested JSON with RecursionError instead of ValueError.
        self.write_request()
        with patch('app.ai.face_probe.json.loads', side_effect=RecursionError):
            self.probe.tick(14)
        self.write_request()
        with self.request.open('a', encoding='ascii') as stream:
            stream.write(' ' * 8192)
        self.probe.tick(15)
        self.assertFalse(self.reply.exists())
        self.assertIsNone(self.probe.window_for(1))

    def test_window_finishes_without_frames_and_does_not_run_request_twice(self):
        ident = self.write_request()
        self.probe.tick(10)
        self.assertEqual(self.read_reply(), {'id': ident, 'state': 'running'})
        self.assertIsNone(self.probe.window_for(2))
        self.probe.tick(69)
        self.assertEqual(self.read_reply()['state'], 'running')
        self.probe.tick(70)
        self.assertIsNone(self.probe.window_for(1))
        done = self.read_reply()
        self.assertEqual((done['id'], done['state'], done['frames'], done['attempts']),
                         (ident, 'done', 0, 0))
        self.probe.tick(71)
        self.assertEqual(self.read_reply(), done)
        other = self.write_request(camera=2)
        self.probe.tick(72)
        self.assertEqual(self.read_reply(), {'id': other, 'state': 'running'})
        self.assertIsNone(self.probe.window_for(1))
        self.assertIsNotNone(self.probe.window_for(2))

    def test_failed_reply_does_not_leave_a_measurement_active(self):
        self.write_request()
        with patch('app.ai.face_probe._write_json', side_effect=PermissionError):
            self.probe.tick(10)
        self.assertIsNone(self.probe.window_for(1))
        other = self.write_request()
        self.probe.tick(11)
        self.assertEqual(self.read_reply(), {'id': other, 'state': 'running'})

    @unittest.skipUnless(os.name == 'nt', 'Windows reply file sharing')
    def test_windows_sharing_violation_does_not_discard_completed_measurement(self):
        ident = self.write_request()
        self.probe.tick(10)
        with self.reply.open('rb'):
            self.probe.tick(70)
        self.assertEqual(self.read_reply(), {'id': ident, 'state': 'running'})
        self.assertIsNone(self.probe.window_for(1))
        self.probe.tick(71)
        self.assertEqual((self.read_reply()['id'], self.read_reply()['state']), (ident, 'done'))

    def test_failed_inference_is_not_reported_as_no_attempts(self):
        service, _ = pipeline()
        window = ProbeWindow()
        service.process_frame(self.frame, 1, 10, probe=window)
        with patch.object(service.faces, 'detect', side_effect=RuntimeError('inference failed')):
            with self.assertRaisesRegex(RuntimeError, 'inference failed'):
                service.process_frame(self.frame, 1, 11, probe=window)
        report = window.report()
        self.assertEqual((report['frames'], report['attempts'], report['failed_attempts']), (2, 1, 1))

    def test_pipeline_records_each_reason_without_extra_model_calls_or_marks(self):
        for kwargs, expected in (
            ({'box': (100, 40, 128, 100)}, {'small_crop': 2}),
            ({'face': False}, {'no_face': 2}),
            ({'match': (None, 0.0)}, {'no_match_available': 2}),
            ({'match': (7, 0.0)}, {'below_threshold': 2}),
            ({}, {'pending': 1, 'confirmed': 1}),
        ):
            with self.subTest(kwargs=kwargs):
                baseline, baseline_calls = pipeline(**kwargs)
                measured, measured_calls = pipeline(**kwargs)
                window = ProbeWindow()
                for now in (10, 11, 13):
                    plain = baseline.process_frame(self.frame, 1, now)
                    result = measured.process_frame(self.frame, 1, now, probe=window)
                    self.assertEqual(result, plain)
                self.assertEqual(measured_calls, baseline_calls)
                report = window.report()
                self.assertEqual((report['frames'], report['attempts'], report['threshold']), (3, 2, 0.45))
                self.assertEqual({key: count for key, count in report['outcomes'].items() if count}, expected)
                metrics = report['metrics']
                if 'face' in measured_calls and kwargs.get('face', True):
                    self.assertEqual((metrics['width'], metrics['height'], metrics['det_score']),
                                     ((44.0, 44.0), (52.0, 52.0), (0.75, 0.75)))
                else:
                    self.assertNotIn('width', metrics)
                if 'below_threshold' in expected:
                    self.assertEqual(metrics['similarity'], (0.0, 0.0))
                if 'no_match_available' in expected:
                    self.assertNotIn('similarity', metrics)

    def test_frame_without_attempt_is_counted_separately(self):
        service, _ = pipeline()
        window = ProbeWindow()
        service.process_frame(self.frame, 1, 10, probe=window)
        self.assertEqual((window.report()['frames'], window.report()['attempts']), (1, 0))

    @unittest.skipUnless(os.name == 'nt', 'Windows command and lock')
    def test_windows_client_repeats_measure_without_restarting_worker(self):
        self.setup_windows_client()
        for start, face, lines in ((10, True, ('pending: 1', 'confirmed: 1')),
                                   (71, False, ('no_face: 2',))):
            with self.subTest(start=start):
                client = self.launch_client('1')
                first_line = queue.Queue()
                thread = threading.Thread(target=lambda: first_line.put(client.stdout.readline()), daemon=True)
                thread.start()
                try:
                    deadline = time.monotonic() + 3
                    while not self.request.exists() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(self.request.exists())
                    self.probe.tick(start)
                    self.assertIn('Замер начат', first_line.get(timeout=3))
                    thread.join(timeout=1)
                    competitor = self.launch_client('1')
                    _, error = competitor.communicate(timeout=3)
                    self.assertNotEqual(competitor.returncode, 0)
                    self.assertIn('уже запущен', error)
                    service, _ = pipeline(face=face)
                    for now in (start + 1, start + 2, start + 4):
                        for camera in (1, 2):
                            service.process_frame(self.frame, camera, now, probe=self.probe.window_for(camera))
                    self.probe.tick(start + 60)
                    output, error = client.communicate(timeout=3)
                    self.assertEqual(client.returncode, 0, error)
                    for line in lines:
                        self.assertIn(line, output)
                    self.assertIn('Кадры: 3', output)
                    self.assertNotIn('TEST_NAME', output + self.reply.read_text(encoding='utf-8'))
                    self.assertFalse(self.request.exists())
                finally:
                    self.stop_client(client)
                    thread.join(timeout=1)

    @unittest.skipUnless(os.name == 'nt', 'Windows command and lock')
    def test_windows_client_reports_missing_worker_and_releases_request(self):
        self.setup_windows_client()
        invalid = self.launch_client('-1')
        invalid.communicate(timeout=3)
        self.assertEqual(invalid.returncode, 2)
        self.assertFalse(self.directory.exists())
        client = self.launch_client('1')
        _, error = client.communicate(timeout=7)
        self.assertNotEqual(client.returncode, 0)
        self.assertIn('AI-воркер не ответил', error)
        self.assertFalse(self.request.exists())

    def setup_windows_client(self):
        for name in ('start_server.bat', 'project_python.cmd', 'app/__init__.py',
                     'app/ai/__init__.py', 'app/ai/face_probe.py'):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        venv.EnvBuilder(with_pip=False).create(self.root / '.venv')

    def launch_client(self, camera):
        env = {k: v for k, v in os.environ.items()
               if k.upper() not in {'PYTHONPATH', 'PYTHONHOME', 'PYTHONSAFEPATH'}}
        env['PYTHONIOENCODING'] = 'utf-8'
        process = subprocess.Popen(
            ['cmd.exe', '/d', '/c', 'start_server.bat', 'probe', camera], cwd=self.root,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            env=env, encoding='utf-8',
        )
        self.addCleanup(self.stop_client, process)
        return process

    @staticmethod
    def stop_client(process):
        if process.poll() is None:
            subprocess.run(['taskkill.exe', '/pid', str(process.pid), '/t', '/f'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        process.wait(timeout=3)
        process.stdout.close()
        process.stderr.close()
