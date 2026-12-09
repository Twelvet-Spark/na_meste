"""Установка в один шаг (Windows): .venv, зависимости, FFmpeg, модели, .env.

Запускается через install.bat. Повторный запуск безопасен: готовое пропускается.
"""
import hashlib
import os
import shutil
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
BUILD_ENV = ROOT / ".model-build"
MANIFEST = ROOT / "models" / "store-v1" / "manifest.json"
# Сборка FFmpeg 9.1 (essentials) с GitHub-зеркала gyan.dev: быстрее самого gyan.dev.
# SHA256 совпадает с опубликованным на https://www.gyan.dev/ffmpeg/builds/
FFMPEG_URL = "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip"
FFMPEG_SHA256 = "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd"


class InstallError(Exception):
    pass


def step(text):
    print(f"\n=== {text} ===", flush=True)


def run(*command):
    try:
        subprocess.run([str(part) for part in command], cwd=ROOT, check=True)
    except subprocess.CalledProcessError as error:
        raise InstallError(f"Команда завершилась с кодом {error.returncode}.") from None


def python_in(environment):
    return environment / "Scripts" / "python.exe"


def pip_install(python, *arguments):
    run(python, "-m", "pip", "install", "--disable-pip-version-check", *arguments)


def download(url, destination):
    request = urllib.request.Request(url, headers={"User-Agent": "na-meste-installer"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    except urllib.error.URLError as error:
        if not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise
        # Системный curl (Schannel) докачивает промежуточные сертификаты, которых нет у Python.
        curl = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
        run(curl, "--fail", "--silent", "--show-error", "--location", "--output", destination, url)


def install_dependencies(profile):
    step(f"Окружение .venv и библиотеки ({profile})")
    if not python_in(VENV).is_file():
        run(sys.executable, "-m", "venv", VENV)
    else:
        check = subprocess.run([str(python_in(VENV)), "-c", "import sys; print(sys.version_info[:2] == (3, 12))"],
                               capture_output=True, text=True)
        if check.stdout.strip() != "True":
            raise InstallError("В .venv другая версия Python (нужна 3.12). Переименуйте или удалите .venv и запустите install.bat снова.")
    pip_install(python_in(VENV), "--only-binary=:all:", "--require-hashes",
                "-r", ROOT / "requirements" / f"windows-{profile}.lock")


def fetch_ffmpeg(directory):
    """Обрыв соединения или обрезанный файл повторяются, не роняя установку."""
    archive = directory / "ffmpeg.zip"
    for attempt in range(3):
        try:
            download(FFMPEG_URL, archive)
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == FFMPEG_SHA256:
                    return archive
        except (OSError, InstallError):
            pass
        if attempt < 2:
            print("Загрузка не удалась, повторяю...", flush=True)
            time.sleep(3)
    raise InstallError("Не удалось скачать FFmpeg. Проверьте интернет и запустите install.bat снова.")


def configured_ffmpeg():
    """FFMPEG_PATH из существующего .env (как у приложения): сам .env не меняется."""
    try:
        lines = (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return False
    value = None
    for line in lines:
        key, separator, text = line.partition("=")
        if separator and key.strip() == "FFMPEG_PATH":
            value = text.strip().strip("\"'")
    if not value:
        return False
    ffmpeg = Path(value)
    return ffmpeg.is_file() and (ffmpeg.parent / "ffprobe.exe").is_file()


def install_ffmpeg():
    step("FFmpeg")
    have = configured_ffmpeg() or all((ROOT / "bin" / f"{name}.exe").is_file() or shutil.which(name)
                                      for name in ("ffmpeg", "ffprobe"))
    if have:
        print("Уже установлен.")
        return
    (ROOT / "bin").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="na-meste-ffmpeg-") as directory:
        print("Скачиваю FFmpeg (около 120 МБ)...", flush=True)
        with zipfile.ZipFile(fetch_ffmpeg(Path(directory))) as bundle:
            for name in ("ffmpeg.exe", "ffprobe.exe"):
                member = next((item for item in bundle.namelist() if item.endswith("/bin/" + name)), None)
                if member is None:
                    raise InstallError(f"В архиве FFmpeg нет {name}.")
                with bundle.open(member) as source, (ROOT / "bin" / name).open("wb") as target:
                    shutil.copyfileobj(source, target)


def install_models():
    step("Модели")
    if MANIFEST.is_file():
        print("Уже подготовлены (models/store-v1).")
        return
    print("Скачиваю и конвертирую модели: это занимает много времени и места на диске.", flush=True)
    if not python_in(BUILD_ENV).is_file():
        run(sys.executable, "-m", "venv", BUILD_ENV)
    pip_install(python_in(BUILD_ENV), "-r", ROOT / "tools" / "model_build_requirements.txt")
    run(python_in(BUILD_ENV), ROOT / "tools" / "prepare_models.py")
    shutil.rmtree(BUILD_ENV, ignore_errors=True)


def create_env():
    step("Настройки .env")
    target = ROOT / ".env"
    if target.exists():
        print(".env уже есть, не изменяю.")
        return
    # У приложения нет авторизации: по умолчанию слушаем только этот компьютер.
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    target.write_text(text.replace("APP_HOST=0.0.0.0", "APP_HOST=127.0.0.1", 1),
                      encoding="utf-8", newline="\n")
    print("Создан .env (доступ только с этого компьютера; для сети укажите APP_HOST=0.0.0.0).")


def steps(profile):
    return (("Окружение .venv и библиотеки", lambda: install_dependencies(profile)),
            ("FFmpeg", lambda: install_ffmpeg()), ("Модели", lambda: install_models()),
            ("Настройки .env", lambda: create_env()))


def main(argv):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if argv and (len(argv) > 1 or argv[0] not in ("cpu", "nvidia")):
        print("Использование: install.bat [cpu|nvidia]")
        return 2
    if os.name != "nt" or sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        print("Нужен 64-разрядный Python 3.12 для Windows.")
        return 1
    profile = argv[0] if argv else ("nvidia" if shutil.which("nvidia-smi") else "cpu")
    # Шаги независимы: ошибка одного (например, нет интернета для FFmpeg) не отменяет остальные,
    # поэтому повторный запуск на старой установке достраивает всё, что возможно.
    failed = []
    for title, action in steps(profile):
        try:
            action()
        except (InstallError, OSError, zipfile.BadZipFile) as error:
            print(f"\nОШИБКА ({title}): {error}", flush=True)
            failed.append(title)
    if failed:
        print("\nНЕ ЗАВЕРШЕНО: " + ", ".join(failed)
              + ".\nИсправьте причину и запустите install.bat снова: готовое будет пропущено.")
        return 1
    print("\nГотово. Запустите start_server.bat и откройте http://localhost:8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
