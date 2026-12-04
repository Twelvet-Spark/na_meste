"""Менеджер RTSP-ридеров: по одному RTSPReader на камеру, управление жизненным циклом."""
import logging
import threading
from typing import Optional

from app.config import resolve_ffmpeg, settings
from app.rtsp.dahua import build_rtsp_url
from app.rtsp.jpeg_cache import JPEGCache
from app.rtsp.reader import RTSPReader
from app.rtsp.source import CONNECTION_FIELDS, CameraDeletion, CameraSource

logger = logging.getLogger("app.rtsp.manager")


class ReaderManager:
    """Создаёт/останавливает ридеры и отдаёт их runtime-статусы.

    Потокобезопасен: доступен из FastAPI-хендлеров и фоновых потоков.
    """

    def __init__(self):
        self._readers: dict[int, RTSPReader] = {}
        self._published_sources: dict[int, CameraSource | CameraDeletion] = {}
        self._lock = threading.RLock()
        # Decoder teardown may wait for FFmpeg or an in-flight collection
        # commit. Neither belongs under the lookup lock used on every AI frame.
        self._reader_index_lock = threading.Lock()
        self.jpeg_cache = JPEGCache()
        self._ffmpeg, self._ffprobe = resolve_ffmpeg()
        if not self._ffmpeg or not self._ffprobe:
            logger.error(
                "FFmpeg не найден (FFMPEG_PATH в .env, bin/ проекта или PATH). "
                "Камеры будут в статусе ERROR."
            )

    @property
    def ffmpeg(self) -> Optional[str]:
        return self._ffmpeg

    @property
    def ffprobe(self) -> Optional[str]:
        return self._ffprobe

    def start(self, camera: CameraSource) -> RTSPReader | None:
        """Publish one captured source; reject an already superseded revision."""
        with self._lock:
            if not self._admit_source_locked(camera):
                return None
            return self._start_locked(camera)

    def _admit_source_locked(self, camera: CameraSource) -> bool:
        previous = self._published_sources.get(camera.id)
        if isinstance(previous, CameraDeletion):
            if camera.publication_sequence <= previous.publication_sequence:
                return False
        elif previous is not None:
            if ((camera.publication_sequence, camera.source_revision)
                    < (previous.publication_sequence, previous.source_revision)):
                logger.info("Пропущена устаревшая публикация камеры #%d", camera.id)
                return False
            if (not (camera.is_creation
                     and camera.publication_sequence > previous.publication_sequence)
                    and camera.created_at == previous.created_at
                    and camera.source_revision == previous.source_revision
                    and any(getattr(camera, name) != getattr(previous, name) for name in CONNECTION_FIELDS)):
                raise ValueError("One camera source revision cannot describe different connections")
        self._published_sources[camera.id] = camera
        return True

    def _start_locked(self, camera: CameraSource) -> RTSPReader | None:
        self._stop_locked(camera.id)
        if not camera.enabled:
            return None
        reader = RTSPReader(
            camera_id=camera.id,
            name=camera.name,
            rtsp_url=build_rtsp_url(
                camera.nvr_host, camera.rtsp_port, camera.username,
                camera.password, camera.channel, camera.stream_type,
            ),
            source_revision=camera.source_revision,
            source_incarnation=camera.incarnation,
            ffmpeg_path=self._ffmpeg,
            ffprobe_path=self._ffprobe,
            target_fps=settings.stream_output_fps,
            hwaccel=settings.stream_hwaccel,
            connect_timeout=settings.rtsp_connect_timeout,
            max_reconnect_delay=settings.rtsp_reconnect_max_delay,
            frame_stall_timeout=settings.frame_stall_timeout,
        )
        # Starting is inside the publication lock too: an older delayed start
        # must not run after a newer reader has already replaced it.
        reader.start()
        with self._reader_index_lock:
            self._readers[camera.id] = reader
        logger.info("Ридер камеры #%d «%s» запущен", camera.id, camera.name)
        return reader

    def stop(self, deletion: CameraDeletion) -> None:
        """Publish a committed deletion without forgetting its ordering barrier."""
        with self._lock:
            previous = self._published_sources.get(deletion.id)
            if previous is not None and deletion.publication_sequence <= previous.publication_sequence:
                return
            self._published_sources[deletion.id] = deletion
            self._stop_locked(deletion.id)

    def get(self, camera_id: int) -> Optional[RTSPReader]:
        with self._reader_index_lock:
            return self._readers.get(camera_id)

    def reader_ids(self) -> list[int]:
        """Идентификаторы камер с активными ридерами (для AI-воркера)."""
        with self._reader_index_lock:
            return list(self._readers.keys())

    def restart(self, camera_id: int) -> bool:
        """Replace the reader of a published enabled camera; False when there is nothing to reconnect."""
        with self._lock:
            source = self._published_sources.get(camera_id)
            if not isinstance(source, CameraSource) or not source.enabled:
                return False
            self._start_locked(source)
            return True

    def sync(self, camera: CameraSource, changed_fields: Optional[set[str]] = None) -> None:
        """Apply a complete immutable source under the same publication lock."""
        with self._lock:
            if not self._admit_source_locked(camera):
                return
            reader = self._readers.get(camera.id)
            if not camera.enabled:
                # Keep the revision watermark even when no reader remains.
                self._stop_locked(camera.id)
            elif (reader is None or changed_fields is None or changed_fields & CONNECTION_FIELDS
                  or reader.source_revision != camera.source_revision
                  or getattr(reader, "source_incarnation", None) != camera.incarnation):
                self._start_locked(camera)
            else:
                reader.name = camera.name

    def status(self, camera_id: int) -> dict:
        """Runtime-статус потока камеры (без обращения к БД)."""
        reader = self.get(camera_id)
        if reader:
            return reader.snapshot()
        return {
            "status": "OFFLINE",
            "last_frame_at": None,
            "seconds_since_last_frame": None,
            "current_fps": None,
            "resolution": None,
            "codec": None,
            "stream_fps": None,
            "reconnect_count": 0,
            "decoder_requested": settings.stream_hwaccel,
            "decoder_mode": None,
            "decoder_warning": None,
            "error": None,
        }

    def stop_all(self) -> None:
        with self._lock:
            ids = self.reader_ids()
            for camera_id in ids:
                self._stop_locked(camera_id)
            self.jpeg_cache.clear()
        logger.info("Все ридеры остановлены (%d)", len(ids))

    def _stop_locked(self, camera_id: int) -> None:
        reader = self._readers.get(camera_id)
        if reader:
            reader.stop()
            with self._reader_index_lock:
                del self._readers[camera_id]
        self.jpeg_cache.invalidate(camera_id)
