"""Deployment settings plus validated operator overrides."""
import os
import shutil
from pathlib import Path

from typing import Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from app.operator_settings import read_document, settings_path, OverrideError

# Корень проекта — папка, в которой лежит main.py
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings,
                                   dotenv_settings, file_secret_settings):
        return env_settings, init_settings, dotenv_settings, file_secret_settings

    app_host: str = "0.0.0.0"
    app_port: int = 8000

    database_url: str = "sqlite:///./data/app.db"

    rtsp_connect_timeout: int = Field(default=10, ge=1, le=60)
    rtsp_reconnect_max_delay: int = Field(default=30, ge=1, le=300)
    default_rtsp_port: int = 554

    ffmpeg_path: str = ""                   # пусто — автоопределение
    preview_fps: int = Field(default=10, ge=1, le=30)
    stream_output_fps: int = Field(default=15, ge=5, le=30)
    stream_hwaccel: Literal["auto", "cuda", "none"] = "auto"
    frame_stall_timeout: int = Field(default=10, ge=1, le=120)

    # Manual video only. Deployment paths/reserve are not operator-editable.
    recording_root: Path = BASE_DIR / "data" / "recordings"
    recording_retention_days: int = Field(default=14, ge=1, le=365)
    recording_max_bytes: int = Field(default=150000000000, ge=10000000000, le=100000000000000)
    recording_min_free_bytes: int = Field(default=2000000000, ge=0)

    # Deployment opt-in, independent of live recognition and video recording.
    face_collection_enabled: bool = False
    face_collection_root: Path = BASE_DIR / "data" / "face-collection"
    face_collection_max_bytes: int = Field(default=512 * 1024**2, ge=1, le=16 * 1024**3)
    face_collection_min_free_bytes: int = Field(default=2_000_000_000, ge=0)
    face_collection_top_n: int = Field(default=3, ge=1, le=10)
    face_collection_camera_reference_limit: int = Field(default=5, ge=1, le=5)
    face_collection_unlabeled_days: int = Field(default=7, ge=1, le=30)
    face_collection_labeled_days: int = Field(default=30, ge=1, le=90)

    @field_validator("recording_root", "face_collection_root", mode="after")
    @classmethod
    def resolve_storage_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else BASE_DIR / value

    @field_validator("face_collection_root", mode="after")
    @classmethod
    def private_material_root(cls, value: Path) -> Path:
        if value.resolve().is_relative_to((BASE_DIR / "static").resolve()):
            raise ValueError("face_collection_root cannot be served as static content")
        return value

    # --- AI (детекция людей, трекинг, распознавание лиц) ---
    ai_enabled: bool = True
    ai_fps: float = Field(default=5.0, gt=0, le=30, allow_inf_nan=False)
    ai_device: Literal["auto", "cpu", "cuda"] = "auto"
    ai_batch_size: int = Field(default=4, ge=1, le=8)
    ai_batch_wait_ms: int = Field(default=10, ge=0, le=50)
    person_confidence: float = Field(default=0.1, ge=0.1, le=1, allow_inf_nan=False)
    tracker_new_track_threshold: float = 0.5  # score детекции, создающей НОВЫЙ трек
                                              # (ниже — детекция только продлевает существующий)
    track_lost_timeout: float = 3.0         # сек grace period трека (re-identification)
    journal_image_keep_days: int = Field(default=30, ge=1, le=365)
    min_recognition_confidence: float = Field(
        default=0.60, ge=0, le=1, allow_inf_nan=False,
        validation_alias=AliasChoices("MIN_RECOGNITION_CONFIDENCE", "FACE_RECOGNITION_THRESHOLD"),
    )
    min_confirmations: int = Field(default=3, ge=1)
    face_recognition_retry_interval: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    live_face_min_size: int = Field(default=48, ge=1, le=4096)
    live_face_margin: float = Field(default=0.10, ge=0, le=1, allow_inf_nan=False)
    live_face_window: float = Field(default=2.0, gt=0, le=60, allow_inf_nan=False)
    live_face_recheck_interval: float = Field(default=2.0, gt=0, le=60, allow_inf_nan=False)
    face_min_size: int = 80                 # мин. размер лица на фото, px
    ai_model_manifest: str = "models/store-v1/manifest.json"
    cuda_dll_path: str = ""                 # путь к CUDA/cuDNN DLL (пусто — авто-поиск)

    # --- Учёт рабочего времени ---
    attendance_utc_offset_minutes: int = Field(default=300, ge=-720, le=840)
    attendance_live_gap_minutes: int = Field(default=35, ge=1, le=240)
    attendance_day_gap_minutes: int = Field(default=120, ge=1, le=720)

    # --- Telegram ---
    telegram_enabled: bool = True
    telegram_bot_token: str = Field(default="", repr=False)
    telegram_chat_id: str = ""              # пусто — авто-определение по /start в группе
    telegram_notify_presence: bool = True   # сотрудник пришёл / ушёл

    @model_validator(mode="after")
    def attendance_gaps(self):
        if self.attendance_day_gap_minutes < self.attendance_live_gap_minutes:
            raise ValueError("attendance_day_gap_minutes must not be shorter than attendance_live_gap_minutes")
        return self


def load_settings(*, path=None, env_file=BASE_DIR / ".env"):
    evaluation_root = os.environ.get("NA_MESTE_EVALUATION_ROOT")
    if evaluation_root is not None:
        # Explicit CLI bootstrap: never read deployment JSON, dotenv, secrets or
        # ambient application settings when replaying private local evidence.
        root = Path(evaluation_root)
        if not root.is_absolute() or not root.is_dir():
            raise OverrideError("EVALUATION_ROOT_INVALID")
        root = root.resolve()

        class EvaluationSettings(Settings):
            @classmethod
            def settings_customise_sources(cls, settings_cls, init_settings, env_settings,
                                           dotenv_settings, file_secret_settings):
                return (init_settings,)

        try:
            return EvaluationSettings(
                _env_file=None,
                database_url=f"sqlite:///{(root / 'evaluation.db').as_posix()}",
                recording_root=root / "media",
                face_collection_root=root / "face-collection",
                ai_device=os.environ.get("NA_MESTE_EVALUATION_DEVICE", "cpu"),
                telegram_enabled=False,
            )
        except Exception:
            raise OverrideError("EVALUATION_SETTINGS_INVALID") from None
    values, _version = read_document(settings_path() if path is None else path, Settings)
    try:
        return Settings(_env_file=env_file, **values)
    except Exception:
        # Pydantic errors can contain complete secret-bearing inputs. Startup must
        # fail before service initialization, with no chained validation traceback.
        raise OverrideError(
            "OPERATOR_SETTINGS_INVALID_EFFECTIVE_CONFIG: проверьте окружение, JSON и .env"
        ) from None


settings = load_settings()


def attendance_gaps() -> tuple[int, int]:
    # Operator saves publish a new field dictionary in one assignment.
    current = vars(settings)
    return current["attendance_live_gap_minutes"], current["attendance_day_gap_minutes"]


def _exe(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def resolve_ffmpeg() -> tuple[str | None, str | None]:
    """Ищет ffmpeg/ffprobe: FFMPEG_PATH из .env → bin/ проекта → системный PATH.

    Возвращает (путь_к_ffmpeg, путь_к_ffprobe) или (None, None).
    """
    candidates: list[tuple[Path, Path]] = []

    if settings.ffmpeg_path:
        ffmpeg = Path(settings.ffmpeg_path)
        candidates.append((ffmpeg, ffmpeg.parent / _exe("ffprobe")))

    local_bin = BASE_DIR / "bin"
    candidates.append((local_bin / _exe("ffmpeg"), local_bin / _exe("ffprobe")))

    for ffmpeg, ffprobe in candidates:
        if ffmpeg.is_file() and ffprobe.is_file():
            return str(ffmpeg), str(ffprobe)

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        return ffmpeg, ffprobe
    return None, None
