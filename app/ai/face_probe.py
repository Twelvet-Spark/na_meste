"""Один локальный замер существующих попыток распознавания, без кадров и имён."""

import argparse
import json
import os
import sys
import threading
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep, time
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from app.ai.recognition_service import FrameOutcome

DIRECTORY = Path(__file__).resolve().parents[2] / 'data' / 'face-probe'
WINDOW_SECONDS = 60
BUCKET_SECONDS = 60
BUCKET_COUNT = 15
REQUEST_SECONDS = 5
MAX_MESSAGE_BYTES = 8192
OUTCOMES = (
    'no_face', 'face_rejected', 'no_match_available', 'below_threshold', 'pending', 'confirmed',
)
UNAVAILABLE = frozenset({'FACE_MODEL_UNAVAILABLE', 'GALLERY_UNAVAILABLE', 'FACE_MODEL_MISMATCH'})


def is_scored(evidence) -> bool:
    return (evidence.candidate_employee_id is not None
            or evidence.runner_up_employee_id is not None or evidence.score != 0.)


def classify(evidence) -> str:
    """The one rule that turns a fresh face attempt into exactly one outcome."""
    reasons = evidence.reason_codes
    if 'NO_FACE' in reasons:
        return 'no_face'
    if 'LOW_FACE_SCORE' in reasons:
        if evidence.candidate_employee_id is not None:
            return 'below_threshold'
        return 'face_rejected' if is_scored(evidence) else 'no_match_available'
    if reasons:
        return 'face_rejected'
    return 'pending' if evidence.confirmed_employee_id is None else 'confirmed'


class AttemptCounters:
    """Counters of one set of frames; the CLI window and every statistics bucket share this core."""
    __slots__ = ('frames', 'unavailable_frames', 'deferred', 'reasons', 'outcomes')

    def __init__(self):
        self.frames = 0
        self.unavailable_frames = 0
        self.deferred = 0
        self.reasons: dict[str, int] = {}
        self.outcomes = dict.fromkeys(OUTCOMES, 0)

    @property
    def attempts(self) -> int:
        return sum(self.outcomes.values())

    def skipped(self) -> None:
        """A frame whose batch produced no outcome: counted, never as a measured zero."""
        self.frames += 1
        self.unavailable_frames += 1

    def observe(self, outcome: 'FrameOutcome', sample=None) -> None:
        """O(observed tracks), no allocation: only existing keys are incremented."""
        self.frames += 1
        self.deferred += outcome.face_deferred
        unavailable = outcome.face_unavailable
        reasons = self.reasons
        for detection in outcome.observed_tracks:
            for reason in detection.identity_reason_codes:
                if reason in UNAVAILABLE:
                    reasons[reason] = reasons.get(reason, 0) + 1
                    unavailable = True
        if unavailable:
            self.unavailable_frames += 1
            return
        outcomes = self.outcomes
        for detection in outcome.observed_tracks:
            evidence = detection.fresh_face_evidence
            if evidence is None:
                continue
            for reason in evidence.reason_codes:
                reasons[reason] = reasons.get(reason, 0) + 1
            if sample is not None:
                sample(evidence)
            outcomes[classify(evidence)] += 1


class ProbeWindow(AttemptCounters):
    """One CLI minute: the shared counters plus the size/score ranges the report prints."""

    def __init__(self):
        super().__init__()
        self.threshold: float | None = None
        self.metrics: dict[str, tuple[float, float]] = {}

    def _sample(self, key: str, value: float) -> None:
        bounds = self.metrics.get(key)
        self.metrics[key] = (value, value) if bounds is None else (
            min(bounds[0], value), max(bounds[1], value),
        )

    def _measure(self, evidence) -> None:
        if evidence.face_bbox is not None:
            x1, y1, x2, y2 = evidence.face_bbox
            self._sample('width', x2 - x1)
            self._sample('height', y2 - y1)
            self._sample('det_score', evidence.quality.det_score)
        if is_scored(evidence):
            self._sample('similarity', evidence.score)

    def observe(self, outcome: 'FrameOutcome', threshold: float) -> None:
        self.threshold = threshold
        super().observe(outcome, self._measure)

    def report(self) -> dict:
        return {
            'frames': self.frames, 'attempts': self.attempts,
            'unavailable_frames': self.unavailable_frames, 'deferred': self.deferred,
            'reasons': self.reasons,
            'threshold': self.threshold, 'outcomes': self.outcomes, 'metrics': self.metrics,
        }


class _Bucket(AttemptCounters):
    __slots__ = ('index',)

    def __init__(self, index: int):
        super().__init__()
        self.index = index


class _Window:
    __slots__ = ('identity', 'signature', 'threshold', 'opened_mono', 'opened_utc', 'buckets')

    def __init__(self, identity, signature, threshold, opened_mono, opened_utc):
        self.identity, self.signature, self.threshold = identity, signature, threshold
        self.opened_mono, self.opened_utc = opened_mono, opened_utc
        self.buckets: deque[_Bucket] = deque()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class FaceStatistics:
    """Always-on recent attempt counters per AI camera: the last 15 one-minute buckets, in memory only.

    Written by the AIWorker thread, read from any thread. It holds counts only: no images, names,
    vectors or database writes. A window belongs to one camera instance and one model/policy; if
    either changes, a new window with a new start mark replaces it and no old number survives.
    """

    def __init__(self, utcnow=_utc_now):
        self._utcnow = utcnow
        self._lock = threading.Lock()
        self._windows: dict[int, _Window] = {}

    def update(self, cameras: dict, signature, threshold: float | None, now: float) -> None:
        """`cameras` maps every AI-running camera id to its identity; others lose their window."""
        with self._lock:
            windows = self._windows
            for camera_id, identity in cameras.items():
                window = windows.get(camera_id)
                if window is None or window.identity != identity or window.signature != signature:
                    windows[camera_id] = _Window(identity, signature, threshold, now, self._utcnow())
            if len(windows) != len(cameras):
                for camera_id in [key for key in windows if key not in cameras]:
                    del windows[camera_id]

    def _bucket(self, camera_id: int, identity, now: float) -> _Bucket | None:
        window = self._windows.get(camera_id)
        if window is None or window.identity != identity:
            return None
        index = int(now // BUCKET_SECONDS)
        buckets = window.buckets
        if buckets and buckets[-1].index == index:
            return buckets[-1]
        bucket = _Bucket(index)
        buckets.append(bucket)
        while buckets[0].index <= index - BUCKET_COUNT:
            buckets.popleft()
        return bucket

    def observe(self, camera_id: int, identity, outcome: 'FrameOutcome', now: float) -> None:
        with self._lock:
            bucket = self._bucket(camera_id, identity, now)
            if bucket is not None:
                bucket.observe(outcome)

    def skipped(self, camera_id: int, identity, now: float) -> None:
        with self._lock:
            bucket = self._bucket(camera_id, identity, now)
            if bucket is not None:
                bucket.skipped()

    def snapshot(self, now: float) -> dict[int, dict]:
        """Plain-dict totals of the buckets still inside 15 minutes; expiry needs no new frames."""
        newest = int(now // BUCKET_SECONDS)
        oldest_start = (newest - BUCKET_COUNT + 1) * BUCKET_SECONDS
        result = {}
        with self._lock:
            for camera_id, window in self._windows.items():
                total = AttemptCounters()
                for bucket in window.buckets:
                    if bucket.index <= newest - BUCKET_COUNT:
                        continue
                    total.frames += bucket.frames
                    total.unavailable_frames += bucket.unavailable_frames
                    total.deferred += bucket.deferred
                    for key, value in bucket.outcomes.items():
                        total.outcomes[key] += value
                    for key, value in bucket.reasons.items():
                        total.reasons[key] = total.reasons.get(key, 0) + value
                start = max(window.opened_mono, oldest_start)
                started = window.opened_utc + timedelta(seconds=start - window.opened_mono)
                if started.tzinfo is None:
                    started = started.replace(tzinfo=timezone.utc)
                incarnation, source_revision = window.identity
                result[camera_id] = {
                    'camera_id': camera_id, 'camera_incarnation': incarnation,
                    'source_revision': source_revision,
                    'window_start': started.astimezone(timezone.utc).isoformat(timespec='seconds'),
                    'window_seconds': round(max(0., now - start), 1), 'threshold': window.threshold,
                    'frames': total.frames, 'unavailable_frames': total.unavailable_frames,
                    'deferred': total.deferred, 'attempts': total.attempts,
                    'outcomes': total.outcomes, 'reasons': total.reasons,
                    'state': 'MEASURED' if total.frames > total.unavailable_frames else 'NO_MEASUREMENT',
                }
        return result


def _read_json(path: Path) -> dict:
    try:
        with path.open('rb') as stream:
            payload = stream.read(MAX_MESSAGE_BYTES + 1)
        if len(payload) > MAX_MESSAGE_BYTES:
            return {}
        data = json.loads(payload)
    except (FileNotFoundError, RecursionError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, payload: dict) -> None:
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                            prefix=f'.{path.stem}-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


class FaceProbe:
    """Читается и изменяется только потоком AIWorker."""

    def __init__(self, directory: Path):
        self._request = directory / 'request.json'
        self._reply = directory / 'reply.json'
        self._next_poll = 0.0
        self._deadline = 0.0
        self._camera = 0
        self._ident = ''
        self._last_request = ''
        self._window: ProbeWindow | None = None
        self._completed: dict | None = None
        self._publish_until = 0.0

    def _publish(self, payload: dict) -> bool:
        try:
            _write_json(self._reply, payload)
        except PermissionError as exc:
            # On Windows a concurrent reader can briefly prevent replacement.
            if getattr(exc, 'winerror', None) not in (5, 32, 33):
                raise
            return False
        return True

    def tick(self, now: float) -> None:
        if self._window is None and now < self._next_poll:
            return
        try:
            if self._window is not None and now >= self._deadline:
                window, self._window = self._window, None
                self._completed = {
                    'id': self._ident, 'state': 'done', 'camera': self._camera,
                    'seconds': round(now - self._deadline + WINDOW_SECONDS, 1), **window.report(),
                }
                self._publish_until = now + 2
                self._next_poll = now
            if now < self._next_poll:
                return
            self._next_poll = now + 1
            if self._completed is not None:
                if now > self._publish_until or self._publish(self._completed):
                    self._completed = None
                return
            request = _read_json(self._request)
            ident, camera, expires = request.get('id'), request.get('camera'), request.get('expires')
            wall_time = time()
            if (not isinstance(ident, str) or ident in (self._last_request, self._ident)
                    or len(ident) != 32 or any(c not in '0123456789abcdef' for c in ident)
                    or type(camera) is not int or camera < 1
                    or type(expires) not in (int, float)
                    or not wall_time < expires <= wall_time + REQUEST_SECONDS):
                return
            state = 'running' if self._window is None else 'busy'
            if not self._publish({'id': ident, 'state': state}):
                return
            self._last_request = ident
            if state == 'busy':
                return
            self._ident, self._camera = ident, camera
            self._deadline = now + WINDOW_SECONDS
            self._window = ProbeWindow()
        except OSError:
            # Недоступный локальный отчёт не должен прерывать работу с камерой.
            self._window = None
            self._completed = None

    def window_for(self, camera_id: int) -> ProbeWindow | None:
        return self._window if camera_id == self._camera else None


class ProbeError(Exception):
    pass


@contextmanager
def _client_lock(directory: Path):
    if os.name != 'nt':
        raise ProbeError('Команда замера предназначена для Windows.')
    import msvcrt

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'client.lock').open('a+b') as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise ProbeError('Локальный замер уже запущен или блокировка недоступна.') from exc
        # Закрытие дескриптора освобождает блокировку, в том числе при Ctrl+C.
        yield


def _measure(directory: Path, camera: int) -> dict:
    request, reply = directory / 'request.json', directory / 'reply.json'
    with _client_lock(directory):
        ident = uuid4().hex
        _write_json(request, {'id': ident, 'camera': camera, 'expires': time() + REQUEST_SECONDS})
        try:
            deadline = monotonic() + REQUEST_SECONDS
            running = False
            while monotonic() < deadline:
                event = _read_json(reply)
                if event.get('id') == ident:
                    state = event.get('state')
                    if state == 'done':
                        return event
                    if state == 'busy':
                        raise ProbeError('Предыдущий замер ещё идёт; дождитесь его завершения.')
                    if state == 'running' and not running:
                        running = True
                        deadline = monotonic() + WINDOW_SECONDS + REQUEST_SECONDS
                        print(f'Замер начат: камера {camera}, {WINDOW_SECONDS} секунд.', flush=True)
                sleep(0.5)
            if running:
                raise ProbeError('AI-воркер не прислал итог замера.')
            raise ProbeError('AI-воркер не ответил. Проверьте, запущен ли проект из этой папки и включён ли AI.')
        finally:
            if _read_json(request).get('id') == ident:
                request.unlink(missing_ok=True)


def _print_report(report: dict) -> None:
    print(f"Камера {report['camera']}; длительность: {report['seconds']} с")
    print(f"Кадры: {report['frames']}; попытки: {report['attempts']}")
    if report['unavailable_frames']:
        print(f"Неполный замер: кадры без доступного распознавания: {report['unavailable_frames']}.")
    if report['deferred']:
        print(f"Отложенные сравнения в батче: {report['deferred']}.")
    if not report['frames']:
        print('Кадры этой камеры не поступили в AI.')
    elif not report['attempts'] and not report['unavailable_frames'] and not report['deferred']:
        print('Новых попыток распознавания не было.')
    labels = (
        'лицо не найдено в вырезке', 'лицо или совпадение не прошло проверку', 'нет доступного сравнения',
        'сходство ниже порога', 'имя ожидает подтверждения', 'имя подтверждено',
    )
    for key, label in zip(OUTCOMES, labels):
        print(f"  {key}: {report['outcomes'][key]} — {label}")
    for reason, count in sorted(report['reasons'].items()):
        print(f'  {reason}: {count}')
    for key, label in (
        ('width', 'Ширина лица, px'), ('height', 'Высота лица, px'),
        ('det_score', 'Оценка детекции лица'), ('similarity', 'Косинусное сходство'),
    ):
        bounds = report['metrics'].get(key)
        value = 'нет данных' if bounds is None else f'{bounds[0]:.3f}–{bounds[1]:.3f}'
        print(f'{label}: {value}')
    threshold = report['threshold']
    print('Порог сходства: ' + ('нет данных' if threshold is None else f'{threshold:g}'))
    print('Сходство — не процент вероятности и не доказательство правильного имени.')


def main() -> int:
    parser = argparse.ArgumentParser(description='Минутный замер распознавания на работающей камере.')
    parser.add_argument('camera_id', type=int)
    camera = parser.parse_args().camera_id
    if camera <= 0:
        parser.error('ID камеры должен быть положительным целым числом.')
    try:
        report = _measure(DIRECTORY, camera)
        _print_report(report)
    except (OSError, ProbeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('Ожидание отменено. Приложение продолжает работу.', file=sys.stderr)
        return 130
    return int(report['unavailable_frames'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())
