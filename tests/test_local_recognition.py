"""Локальное распознавание и данные после удаления межкамерных маршрутов."""
import os
import queue
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import sessionmaker

# App imports initialize settings and the default engine; keep them off the real .env.
with patch.dict(os.environ, {
    'DATABASE_URL': 'sqlite:///:memory:',
    'TELEGRAM_ENABLED': 'false',
    'AI_ENABLED': 'false',
}):
    from app.ai.face_recognition import EmbeddingStore
    from app.ai.recognition_service import RecognitionService
    from app.ai.worker import DetectionState
    from app.database import database
    from app.database.models import Camera, Employee, EmployeeFace, PresenceSession
    from app.services.presence_service import PresenceManager
    from app.services.telegram_service import TelegramNotifier
    from main import app


class LocalRecognitionTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / 'test.sqlite3'
        engine = create_engine(f'sqlite:///{self.path.as_posix()}')
        self.addCleanup(engine.dispose)
        self.engine = self.enterContext(patch.object(database, 'engine', engine))
        self.sessions = sessionmaker(bind=engine)

    def prepare_cameras(self, *, enroll=True):
        database.init_db()
        enrolled = np.zeros(512, dtype=np.float32)
        enrolled[0] = 1
        with self.sessions.begin() as db:
            db.add_all([
                Camera(id=n, name=f'Камера {n}', nvr_host='invalid.test',
                       username='test', password='', channel=n)
                for n in (1, 2)
            ])
            db.add(Employee(id=7, name='Анна'))
            db.flush()
            if enroll:
                db.add(EmployeeFace(employee_id=7, embedding=enrolled.tobytes()))
        store = EmbeddingStore()
        with self.sessions() as db:
            store.refresh(db)
        return store, enrolled

    def open_client(self, state):
        def get_test_db():
            with self.sessions() as db:
                yield db

        self.enterContext(patch.dict(app.dependency_overrides, {database.get_db: get_test_db}))
        self.enterContext(patch.object(app.state, 'detection_state', state, create=True))
        # Do not enter TestClient's context manager: it runs application startup.
        client = TestClient(app)
        self.addCleanup(client.close)
        return client

    @staticmethod
    def recognize(store, embedding):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detector = SimpleNamespace(detect=lambda _frame: [(np.array([100, 50, 300, 450]), 0.9)])
        face = [] if embedding is None else [SimpleNamespace(embedding=embedding)]
        faces = SimpleNamespace(detect=lambda _crop, max_num: face)
        service = RecognitionService(detector, faces, store)
        return service, frame

    def test_employee_is_recognized_independently_on_two_cameras(self):
        store, enrolled = self.prepare_cameras()
        service, frame = self.recognize(store, enrolled)
        state = DetectionState()
        client = self.open_client(state)
        presence = PresenceManager(self.sessions)
        for camera_id in (1, 2):
            with self.subTest(camera_id=camera_id):
                service.process_frame(frame, camera_id, now=10)
                pending = service.process_frame(frame, camera_id, now=11)
                state.update(camera_id, pending.detections)
                track = client.get(f'/api/cameras/{camera_id}/detections').json()['tracks'][0]
                self.assertIsNone(track['employee_name'])
                self.assertFalse(pending.new_recognitions)

                confirmed = service.process_frame(frame, camera_id, now=14)
                for _, employee_id, score in confirmed.new_recognitions:
                    presence.on_recognized(camera_id, employee_id, score)
                self.assertEqual(len(confirmed.new_recognitions), 1)
                state.update(camera_id, confirmed.detections)
                response = client.get(f'/api/cameras/{camera_id}/detections')
                self.assertEqual(response.status_code, 200)
                track = response.json()['tracks'][0]
                self.assertEqual(track, {
                    'track_id': 1, 'employee_id': 7, 'employee_name': 'Анна',
                    'confidence': 1.0, 'bbox': [0.15625, 50 / 480, 0.46875, 0.9375],
                    'state': 'recognized',
                })
        with self.sessions() as db:
            self.assertEqual(set(db.execute(select(PresenceSession.employee_id,
                                                  PresenceSession.camera_id))),
                             {(7, 1), (7, 2)})

    def assert_unknown(self, store, embedding):
        service, frame = self.recognize(store, embedding)
        state = DetectionState()
        client = self.open_client(state)
        for now in (10, 11, 14):
            outcome = service.process_frame(frame, 1, now=now)
            self.assertFalse(outcome.new_recognitions)
        state.update(1, outcome.detections)
        track = client.get('/api/cameras/1/detections').json()['tracks'][0]
        self.assertEqual(track['state'], 'unknown')
        self.assertIsNone(track['employee_id'])
        self.assertIsNone(track['employee_name'])
        self.assertIsNone(track['confidence'])

    def test_rejected_face_does_not_publish_similarity_or_employee(self):
        store, _ = self.prepare_cameras()
        different = np.zeros(512, dtype=np.float32)
        different[1] = 1
        self.assert_unknown(store, different)

    def test_empty_gallery_cannot_identify_a_face(self):
        store, embedding = self.prepare_cameras(enroll=False)
        self.assert_unknown(store, embedding)

    def test_absent_face_cannot_identify_a_person(self):
        store, _ = self.prepare_cameras()
        self.assert_unknown(store, None)

    def test_current_pages_are_available_and_route_history_is_removed(self):
        self.prepare_cameras()
        client = self.open_client(DetectionState())
        for route in ('/global', '/global/1', '/api/global-persons', '/api/cameras/1/tracks'):
            with self.subTest(route=route):
                self.assertEqual(client.get(route).status_code, 404)
        for route in ('/', '/cameras/1', '/api/cameras/1/detections', '/employees', '/presence'):
            with self.subTest(route=route):
                self.assertEqual(client.get(route).status_code, 200)

    def test_fresh_install_does_not_create_route_history_tables(self):
        database.init_db()
        self.assertEqual(set(inspect(self.engine).get_table_names()),
                         {'cameras', 'employees', 'employee_faces', 'presence_sessions'})

    def test_existing_route_history_is_not_erased_at_startup(self):
        tables = ('global_persons', 'global_events', 'global_observations')
        with closing(sqlite3.connect(self.path)) as db, db:
            for table in tables:
                db.execute(f'CREATE TABLE {table} (id INTEGER PRIMARY KEY, payload BLOB)')
                db.execute(f'INSERT INTO {table} VALUES (?, ?)', (42, b'\xff\xd8old\xff\xd9'))
        database.init_db()
        with closing(sqlite3.connect(self.path)) as db:
            for table in tables:
                with self.subTest(table=table):
                    rows = db.execute(f'SELECT * FROM {table}').fetchall()
                    self.assertEqual(rows, [(42, b'\xff\xd8old\xff\xd9')])

    def test_text_notification_reaches_telegram_transport(self):
        delivered = queue.Queue()
        notifier = TelegramNotifier('offline-test-token', chat_id='42')

        def deliver(method, payload):
            delivered.put((method, payload))

        with patch.object(notifier, '_api', side_effect=deliver):
            notifier.start()
            try:
                notifier.send_text('Анна отметилась')
                self.assertEqual(delivered.get(timeout=2),
                                 ('sendMessage', {'chat_id': '42', 'text': 'Анна отметилась'}))
            finally:
                notifier.stop()
