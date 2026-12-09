"""Повторный запуск install.bat на уже установленной копии: достраивает недостающее.

Run: .worktrees/simple-checkin/.venv/Scripts/python.exe tests/test_install.py
Сеть, pip и сборка моделей не запускаются: тяжёлые шаги заменены; проверяется
порядок шагов, независимость их ошибок и сохранность .env и data.
"""
import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("na_meste_install", ROOT / "tools" / "install.py")
install = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = install
SPEC.loader.exec_module(install)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def project(*, env=None):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / ".env.example").write_text("APP_HOST=0.0.0.0\n", encoding="utf-8")
        if env is not None:
            (root / ".env").write_text(env, encoding="utf-8")
        with patch.object(install, "ROOT", root), patch.object(install, "VENV", root / ".venv"), \
                patch.object(install, "BUILD_ENV", root / ".model-build"), \
                patch.object(install, "MANIFEST", root / "models" / "store-v1" / "manifest.json"):
            yield root


def run_main(**steps):
    """Заменяет тяжёлые шаги; возвращает (код, вывод, вызванные шаги)."""
    called = []

    def fake(name):
        def step(*_):
            called.append(name)
            effect = steps.get(name)
            if isinstance(effect, Exception):
                raise effect
            if callable(effect):
                effect()
        return step

    output = io.StringIO()
    with patch.object(install.os, "name", "nt"), patch.object(install.sys, "version_info", (3, 12, 4)), \
            patch.object(install.struct, "calcsize", return_value=8), \
            patch.object(install.shutil, "which", return_value=None), \
            patch.object(install, "install_dependencies", fake("dependencies")), \
            patch.object(install, "install_ffmpeg", fake("ffmpeg")), \
            patch.object(install, "install_models", fake("models")), \
            contextlib.redirect_stdout(output):
        code = install.main([])
    return code, output.getvalue(), called


class InstallerResumes(unittest.TestCase):
    def test_a_failed_ffmpeg_download_does_not_stop_models_or_env(self):
        with project() as root:
            code, output, called = run_main(ffmpeg=install.InstallError("Не удалось скачать FFmpeg."))
            self.assertEqual(called, ["dependencies", "ffmpeg", "models"])
            self.assertTrue((root / ".env").is_file(), "the settings file was not created after a failed step")
            self.assertEqual(code, 1)
            self.assertIn("FFmpeg", output.rsplit("НЕ ЗАВЕРШЕНО", 1)[-1])
            self.assertNotIn("Готово", output)

    def test_a_failed_model_build_still_reports_ffmpeg_as_done(self):
        with project():
            code, output, called = run_main(models=install.InstallError("нет места на диске"))
            self.assertEqual(code, 1)
            summary = output.rsplit("НЕ ЗАВЕРШЕНО", 1)[-1]
            self.assertIn("Модели", summary)
            self.assertNotIn("FFmpeg", summary)

    def test_every_step_runs_and_reports_success(self):
        with project():
            code, output, called = run_main()
            self.assertEqual((code, called), (0, ["dependencies", "ffmpeg", "models"]))
            self.assertIn("Готово", output)

    def test_existing_env_and_data_are_not_touched(self):
        with project(env="APP_HOST=10.1.2.3\nSECRET=keep\n") as root:
            (root / "data").mkdir()
            database = root / "data" / "app.db"
            database.write_bytes(b"production rows")
            before = (digest(root / ".env"), digest(database))
            run_main(ffmpeg=install.InstallError("offline"))
            self.assertEqual((digest(root / ".env"), digest(database)), before)


class FfmpegAlreadyConfigured(unittest.TestCase):
    def setUp(self):
        # The machine running the tests may have ffmpeg on PATH; the installer must not rely on it here.
        patcher = patch.object(install.shutil, "which", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tools(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            (directory / name).write_bytes(b"binary")
        return directory / "ffmpeg.exe"

    def test_ffmpeg_path_from_env_counts_as_installed_without_download(self):
        with project() as root:
            ffmpeg = self.tools(root / "tools-elsewhere")
            (root / ".env").write_text(f'# FFMPEG_PATH=C:/old/ffmpeg.exe\nFFMPEG_PATH="{ffmpeg}"\n', encoding="utf-8")
            with patch.object(install, "fetch_ffmpeg", side_effect=AssertionError("downloaded")):
                with contextlib.redirect_stdout(io.StringIO()):
                    install.install_ffmpeg()
            self.assertFalse((root / "bin").exists(), "bin was created although ffmpeg is configured")

    def test_a_broken_env_path_falls_back_to_the_download(self):
        with project() as root:
            (root / ".env").write_text("FFMPEG_PATH=C:/does/not/exist/ffmpeg.exe\n", encoding="utf-8")
            with patch.object(install, "fetch_ffmpeg", side_effect=install.InstallError("offline")):
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(install.InstallError):
                    install.install_ffmpeg()

    def test_project_bin_still_counts_as_installed(self):
        with project() as root:
            self.tools(root / "bin")
            with patch.object(install, "fetch_ffmpeg", side_effect=AssertionError("downloaded")):
                with contextlib.redirect_stdout(io.StringIO()):
                    install.install_ffmpeg()


if __name__ == "__main__":
    unittest.main(verbosity=2)
