"""Один локальный замер существующих попыток распознавания, без кадров и имён."""

import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep, time
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from app.ai.face_detector import FaceInfo

DIRECTORY = Path(__file__).resolve().parents[2] / 'data' / 'face-probe'
WINDOW_SECONDS = 60
REQUEST_SECONDS = 5
MAX_MESSAGE_BYTES = 8192
OUTCOMES = (
    'small_crop', 'no_face', 'no_match_available', 'below_threshold', 'pending', 'confirmed',
)


class ProbeWindow:
    def __init__(self):
        self.frames = 0
        self.failed_attempts = 0
        self.threshold: float | None = None
        self.outcomes = dict.fromkeys(OUTCOMES, 0)
        self.metrics: dict[str, tuple[float, float]] = {}

    def _sample(self, key: str, value: float) -> None:
        bounds = self.metrics.get(key)
        self.metrics[key] = (value, value) if bounds is None else (
            min(bounds[0], value), max(bounds[1], value),
        )

    def record(self, outcome: str, face: 'FaceInfo | None' = None, similarity: float | None = None) -> None:
        self.outcomes[outcome] += 1
        if face is not None:
            x1, y1, x2, y2 = face.bbox
            self._sample('width', float(x2 - x1))
            self._sample('height', float(y2 - y1))
            self._sample('det_score', face.det_score)
        if similarity is not None:
            self._sample('similarity', similarity)

    def report(self) -> dict:
        return {
            'frames': self.frames, 'attempts': sum(self.outcomes.values()) + self.failed_attempts,
            'failed_attempts': self.failed_attempts,
            'threshold': self.threshold, 'outcomes': self.outcomes, 'metrics': self.metrics,
        }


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
    if report['failed_attempts']:
        print(f"Неполный замер: ошибок распознавания: {report['failed_attempts']}.")
    if not report['frames']:
        print('Кадры этой камеры не поступили в AI.')
    elif not report['attempts']:
        print('Новых попыток распознавания не было.')
    labels = (
        'вырезка слишком мала', 'лицо не найдено', 'нет доступного сравнения',
        'сходство ниже порога', 'имя ожидает подтверждения', 'имя подтверждено',
    )
    for key, label in zip(OUTCOMES, labels):
        print(f"  {key}: {report['outcomes'][key]} — {label}")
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
    return int(report['failed_attempts'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())
