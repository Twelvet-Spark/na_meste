"""Prepare an immutable runtime without selecting it or loading application state."""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import uuid
from pathlib import Path


class RuntimePreparationError(RuntimeError):
    """A static, safe-to-log provisioning failure code."""


_LOCK_LINE = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[([A-Za-z0-9_,.-]+)\])?"
    r"==([0-9][A-Za-z0-9.!+_-]*)"
    r"(?:[ \t]+--hash=sha256:[0-9a-f]{64})+"
)
_EXPORT_ONLY = frozenset({"torch", "torchvision", "timm", "tensorboard", "transformers",
                          "onnxconverter-common", "safetensors", "tokenizers"})
_AUDIT = """import importlib.metadata as metadata, json, re
packages = {}
for distribution in metadata.distributions():
    name = re.sub(r'[-_.]+', '-', distribution.metadata['Name']).lower()
    if name in packages:
        raise SystemExit(1)
    packages[name] = distribution.version
print(json.dumps(packages))
"""


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _host() -> tuple:
    return (sys.platform, platform.python_implementation(), sys.version_info[:2],
            struct.calcsize("P") * 8, platform.machine())


def _read_profile(source: Path, profile: str) -> tuple[str, dict[str, str]]:
    if profile not in {"cpu", "nvidia"}:
        raise RuntimePreparationError("runtime_invalid_profile")
    try:
        source = source.resolve(strict=True)
        lock = (source / "requirements" / f"windows-{profile}.lock").resolve(strict=True)
        lock.relative_to(source)
        content = lock.read_text(encoding="utf-8")
    except (OSError, RuntimeError, ValueError, UnicodeError):
        raise RuntimePreparationError("runtime_invalid_lock") from None
    packages = {}
    extras = {}
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _LOCK_LINE.fullmatch(line)
        if match is None:
            raise RuntimePreparationError("runtime_invalid_lock")
        name = _canonical(match[1])
        if name in packages or name in _EXPORT_ONLY:
            raise RuntimePreparationError("runtime_invalid_lock")
        packages[name] = match[3]
        extras[name] = {_canonical(extra) for extra in (match[2] or "").split(",") if extra}
    wanted = "onnxruntime" if profile == "cpu" else "onnxruntime-gpu"
    if wanted not in packages:
        raise RuntimePreparationError("runtime_invalid_lock")
    if any(name.startswith("onnxruntime") and name != wanted for name in packages):
        raise RuntimePreparationError("runtime_invalid_lock")
    if profile == "cpu" and any(name.startswith("nvidia-") for name in packages):
        raise RuntimePreparationError("runtime_invalid_lock")
    if profile == "nvidia" and not {"cuda", "cudnn"} <= extras[wanted]:
        raise RuntimePreparationError("runtime_invalid_lock")
    return content, packages


def _environment() -> dict[str, str]:
    # -I and pip --isolated also defend against Python/user-site contamination.
    # PIP_CONFIG_FILE=null disables ALL pip config files, including machine-wide ones.
    environment = {key: value for key, value in os.environ.items()
                   if not key.upper().startswith(("PIP_", "PYTHON"))
                   and key.upper() not in {"VIRTUAL_ENV", "UV_INDEX", "UV_DEFAULT_INDEX"}}
    environment["PIP_CONFIG_FILE"] = os.devnull
    return environment


def _run(command: list[str], directory: Path, environment: dict[str, str],
         code: str, *, timeout: int, output: bool = False) -> str:
    try:
        result = subprocess.run(command, cwd=directory, env=environment,
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE if output else subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        raise RuntimePreparationError(code) from None
    if result.returncode:
        raise RuntimePreparationError(code)
    return result.stdout if output else ""


def prepare_runtime(root: Path, source: Path, profile: str) -> Path:
    """Install/check a fresh final-path venv; leave active runtimes and selector alone.

    The caller alone owns activation under its maintenance lock; preparing a unique,
    unselected candidate needs no maintenance lock. Network/pip output is not logged:
    credentials must not escape through errors. No application modules are imported.
    """
    host = _host()
    if (host[:4] != ("win32", "CPython", (3, 12), 64)
            or host[4].lower() not in {"amd64", "x86_64"}):
        raise RuntimePreparationError("runtime_unsupported_python")
    lock, expected = _read_profile(Path(source), profile)
    candidate = None
    created = False
    successful = False
    try:
        root = Path(root).resolve(strict=True)
        runtimes = root / ".runtimes"
        # Refuse a symlink/junction that would provision outside the installation.
        if runtimes.resolve() != runtimes:
            raise RuntimePreparationError("runtime_unsafe_directory")
        runtimes.mkdir(exist_ok=True)
        candidate = runtimes / uuid.uuid4().hex
        candidate.mkdir()
        created = True
        environment = _environment()
        # Install exactly the bytes validated above, even if a release is edited.
        requirements = candidate / "requirements.lock"
        requirements.write_text(lock, encoding="utf-8", newline="\n")
        _run([sys.executable, "-I", "-m", "venv", str(candidate)], candidate,
             environment, "runtime_bootstrap_failed", timeout=120)
        python = candidate / "Scripts" / "python.exe"
        if not python.is_file():
            raise RuntimePreparationError("runtime_bootstrap_failed")
        pip = [str(python), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
        _run([*pip, "install", "--no-input", "--no-cache-dir", "--no-compile",
              "--index-url", "https://pypi.org/simple", "--only-binary=:all:",
              "--require-hashes", "-r", str(requirements)], candidate, environment,
             "runtime_install_failed", timeout=1800)
        _run([*pip, "check"], candidate, environment, "runtime_dependency_check_failed", timeout=60)
        output = _run([str(python), "-I", "-c", _AUDIT], candidate, environment,
                      "runtime_distribution_check_failed", timeout=60, output=True)
        try:
            actual = json.loads(output)
        except (ValueError, TypeError):
            raise RuntimePreparationError("runtime_distribution_check_failed") from None
        if (not isinstance(actual, dict)
                or any(actual.get(name) != version for name, version in expected.items())
                or any(name not in expected and name != "pip" for name in actual)):
            raise RuntimePreparationError("runtime_distribution_mismatch")
        successful = True
        return python
    except RuntimePreparationError:
        raise
    except (OSError, RuntimeError, ValueError):
        raise RuntimePreparationError("runtime_filesystem_failed") from None
    finally:
        # A selected environment is never in scope for cleanup. Leave a failed
        # candidate unselected if Windows refuses deletion, rather than mask the error.
        if created and candidate is not None and not successful:
            shutil.rmtree(candidate, ignore_errors=True)


class _Arguments(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, "runtime_invalid_arguments\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Arguments(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--profile", choices=("cpu", "nvidia"), required=True)
    arguments = parser.parse_args(argv)
    try:
        python = prepare_runtime(arguments.root, arguments.source, arguments.profile)
    except RuntimePreparationError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(python)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
