"""Stdlib-only launcher bootstrap, with safe startup failures and bounded logs.

The watchdog owns watcher.lock. The server child fences imports and lifespan
with one process-owned server.lock; direct Uvicorn entry locks in lifespan.
Children retain normal OS containment, without detach or job-breakaway flags.
"""
import errno
import os
import re
import runpy
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.installation_guard import (
    InstallationBusy, InstallationConfigurationError, InstallationRecoveryRequired,
    installation_lock, require_recovered, selected_python, server_process_lock,
)

BUSY_EXIT = 73
RECOVERY_EXIT = 74
RUNTIME_CHANGED_EXIT = 75
CONFIGURATION_EXIT = 78
PORT_EXIT = 98
STARTUP_EXIT = 3
RESTART_DELAY = 5
SHUTDOWN_GRACE_SECONDS = 15
LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUPS = 3
LINE_BYTES = 8192

# These match the server log's secret categories without importing its AI/service
# dependencies into the bootstrap path. Complete bounded lines, not arbitrary
# pipe chunks, are redacted so a credential split across reads cannot escape.
_REDACTIONS = (
    (re.compile(r"\b(?:rtsp|rtsps|https?)://[^\s<>\"']+", re.I), "[URL REDACTED]"),
    (re.compile(r"\b(?:authorization|proxy-authorization|cookie|set-cookie)[\"']?\s*[:=][^\r\n]*", re.I), "[HEADER REDACTED]"),
    (re.compile(r"\b(?:token|password|passwd|secret|telegram_bot_token)[\"']?\s*[:=][^\r\n]*", re.I), "[CREDENTIAL REDACTED]"),
    (re.compile(r"\bBearer\s+[^\s,\"']+", re.I), "Bearer [REDACTED]"),
    (re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{10,}\b"), "[TOKEN REDACTED]"),
)


class LauncherError(RuntimeError):
    def __init__(self, code, status):
        super().__init__(code)
        self.status = status


def _configuration():
    try:
        from app.config import settings
        host, port = settings.app_host, settings.app_port
        if not isinstance(host, str) or not host or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError
        return host, port
    except Exception:
        # JSON/Pydantic/Unicode errors may carry complete credentials as inputs.
        raise LauncherError("SERVER_CONFIGURATION_INVALID", CONFIGURATION_EXIT) from None


def _check_port(host, port):
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
        for family, kind, protocol, _canonical, address in addresses:
            with socket.socket(family, kind, protocol) as probe:
                if os.name == "nt":
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                probe.bind(address)
    except (OSError, ValueError, UnicodeError) as error:
        if getattr(error, "errno", None) in (errno.EADDRINUSE, errno.EACCES) or getattr(error, "winerror", None) in (10013, 10048):
            raise LauncherError("SERVER_PORT_IN_USE", PORT_EXIT) from None
        raise LauncherError("SERVER_CONFIGURATION_INVALID", CONFIGURATION_EXIT) from None


class BoundedLog:
    def __init__(self, path):
        self.path = path
        # Legacy BAT logs may already exceed the new bound. Retain only their
        # recent tail, and never carry an oversized file into the backup chain.
        for index in range(LOG_BACKUPS + 1):
            existing = path if index == 0 else path.with_name(f"{path.name}.{index}")
            if existing.exists() and existing.stat().st_size > LOG_BYTES:
                with existing.open("r+b") as stream:
                    stream.seek(-LOG_BYTES, os.SEEK_END)
                    tail = stream.read(LOG_BYTES)
                    stream.seek(0)
                    stream.write(tail)
                    stream.truncate()
        self.stream = path.open("ab")
        self.size = self.stream.tell()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stream.close()

    def _rotate(self):
        self.stream.close()
        for index in range(LOG_BACKUPS - 1, 0, -1):
            source = self.path.with_name(f"{self.path.name}.{index}")
            if source.exists():
                source.replace(self.path.with_name(f"{self.path.name}.{index + 1}"))
        if self.path.exists():
            self.path.replace(self.path.with_name(f"{self.path.name}.1"))
        self.stream = self.path.open("ab")
        self.size = 0

    def write(self, text):
        data = text.encode("utf-8", errors="replace")
        if self.size + len(data) > LOG_BYTES:
            self._rotate()
        self.stream.write(data)
        self.size += len(data)

    def flush(self):
        self.stream.flush()


def _log_line(log, raw):
    text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    log.write(text[:2000] + "\n")


def _stream_output(pipe, log):
    pending = bytearray()
    dropping = False
    while True:
        chunk = pipe.read(LINE_BYTES)
        if not chunk:
            break
        offset = 0
        while offset < len(chunk):
            newline = chunk.find(b"\n", offset)
            end = len(chunk) if newline < 0 else newline + 1
            if not dropping:
                available = LINE_BYTES - len(pending)
                pending.extend(chunk[offset:min(end, offset + available)])
                if end - offset > available or (len(pending) == LINE_BYTES and newline < 0):
                    _log_line(log, pending)
                    log.write("SERVER_OUTPUT_LINE_TRUNCATED\n")
                    pending.clear()
                    dropping = True
                elif newline >= 0:
                    _log_line(log, pending)
                    pending.clear()
            if newline >= 0:
                dropping = False
            offset = end
        log.flush()
    if pending:
        _log_line(log, pending)
    log.flush()


@contextmanager
def _ignore_interrupts():
    signals = [signal.SIGINT]
    if os.name == "nt":
        signals.append(signal.SIGBREAK)
    previous = [(number, signal.signal(number, signal.SIG_IGN)) for number in signals]
    try:
        yield
    finally:
        for number, handler in previous:
            signal.signal(number, handler)


def _stop_child(child):
    # The same console event also reaches the child. Let its lifespan drain;
    # TerminateProcess/kill is a last resort, never the first response to Ctrl-C.
    with _ignore_interrupts():
        if child.poll() is None:
            try:
                child.wait(timeout=SHUTDOWN_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)


def _wait_child(child, output_failed=None):
    try:
        while True:
            # Timed waits dispatch pending Windows console signals even when a
            # child stalls; an infinite process-handle wait would defer Ctrl-C.
            if output_failed is not None and output_failed.is_set():
                raise LauncherError("SERVER_LOG_UNAVAILABLE", 1)
            try:
                return child.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
    except KeyboardInterrupt:
        _stop_child(child)
        return 130


def _child_environment():
    return dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")


def _call(command, root):
    child = subprocess.Popen(command, cwd=root, close_fds=True, env=_child_environment())
    try:
        return _wait_child(child)
    finally:
        _stop_child(child)


def _require_current_runtime(root):
    # Selection can change while bootstrap has no lock. Never import app code
    # with that stale interpreter after maintenance has activated a new runtime.
    if selected_python(root) != Path(sys.executable).resolve():
        raise LauncherError("INSTALLATION_RUNTIME_CHANGED", RUNTIME_CHANGED_EXIT)


def _child_command(python, mode="child", *arguments):
    return [str(python), "-u", str(Path(__file__).resolve()), mode, *arguments]


def _watch(root, python):
    with installation_lock(root, "watcher"):
        _require_current_runtime(root)
        host, port = _configuration()
        _check_port(host, port)
        log_path = root / "data/app_run.log"
        with BoundedLog(log_path) as log:
            while True:
                require_recovered(root)
                _check_port(host, port)
                log.write("=== SERVER_RESTART ===\n")
                log.flush()
                child = subprocess.Popen(_child_command(python), cwd=root,
                                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, bufsize=0, close_fds=True,
                                         env=_child_environment())
                output_failed = threading.Event()

                def pump():
                    try:
                        _stream_output(child.stdout, log)
                    except (OSError, ValueError):
                        output_failed.set()
                    finally:
                        child.stdout.close()

                reader = threading.Thread(target=pump, name="server-log", daemon=True)
                reader.start()
                try:
                    status = _wait_child(child, output_failed)
                finally:
                    with _ignore_interrupts():
                        _stop_child(child)
                        reader.join(timeout=5)
                if reader.is_alive() or output_failed.is_set():
                    raise LauncherError("SERVER_LOG_UNAVAILABLE", 1)
                log.write(f"=== SERVER_EXIT {status} ===\n")
                log.flush()
                if status == 130:
                    return status
                # Uvicorn reports lifespan startup failure with 3. It includes
                # server-lock conflicts, which must not become a restart storm.
                if status in (BUSY_EXIT, RECOVERY_EXIT, RUNTIME_CHANGED_EXIT, CONFIGURATION_EXIT, PORT_EXIT, STARTUP_EXIT):
                    print("SERVER_STARTUP_REFUSED", file=sys.stderr)
                    return status
                time.sleep(RESTART_DELAY)


def _run_child(root):
    with server_process_lock(root):
        _require_current_runtime(root)
        host, port = _configuration()
        _check_port(host, port)
        try:
            runpy.run_path(str(root / "main.py"), run_name="__main__")
        except (InstallationBusy, InstallationRecoveryRequired):
            raise
        except Exception:
            raise LauncherError("SERVER_STARTUP_FAILED", STARTUP_EXIT) from None
    return 0


def main(argv=None):
    if os.name == "nt":
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("start", "watch", "probe", "child"):
        print("SERVER_LAUNCH_USAGE", file=sys.stderr)
        return 2
    mode, *arguments = argv
    if (mode == "probe" and (len(arguments) != 1 or not arguments[0].isascii() or not arguments[0].isdigit())) or (mode != "probe" and arguments):
        print("SERVER_LAUNCH_USAGE", file=sys.stderr)
        return 2
    try:
        os.chdir(ROOT)
        require_recovered(ROOT)
        if mode == "child":
            return _run_child(ROOT)
        python = selected_python(ROOT)
        # Bootstrap can be a legacy interpreter or py -3.12. Dependencies are
        # imported only by the selected runtime, never by this initial process.
        if Path(sys.executable).resolve() != python:
            return _call(_child_command(python, mode, *arguments), ROOT)
        if mode == "probe":
            return _call([str(python), "-m", "app.ai.face_probe", arguments[0]], ROOT)
        if mode == "watch":
            return _watch(ROOT, python)
        return _call(_child_command(python), ROOT)
    except InstallationBusy:
        print("INSTALLATION_BUSY", file=sys.stderr)
        return BUSY_EXIT
    except InstallationRecoveryRequired:
        print("INSTALLATION_RECOVERY_REQUIRED", file=sys.stderr)
        return RECOVERY_EXIT
    except InstallationConfigurationError as error:
        print(str(error), file=sys.stderr)
        return 1
    except LauncherError as error:
        print(str(error), file=sys.stderr)
        return error.status
    except KeyboardInterrupt:
        return 130
    except OSError:
        print("SERVER_LAUNCH_UNAVAILABLE", file=sys.stderr)
        return 1
    except RuntimeError:
        print("INSTALLATION_LOCK_UNAVAILABLE", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
