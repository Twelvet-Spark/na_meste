"""OS-backed deployment exclusion; all state and child processes are disposable."""
import os
import socket
import subprocess
import sys
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.installation_guard import (
    InstallationBusy, InstallationConfigurationError, InstallationRecoveryRequired,
    installation_lock, selected_python, server_process_lock,
)

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def environment():
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    env.pop("NA_MESTE_EVALUATION_ROOT", None)
    return env


@contextmanager
def holder(root, role):
    with socket.socket() as ready:
        ready.bind(("127.0.0.1", 0))
        ready.listen()
        ready.settimeout(8)
        code = """
import os, socket, sys, time
from pathlib import Path
from app.installation_guard import installation_lock
with installation_lock(Path(sys.argv[1]), sys.argv[2]):
    with socket.create_connection(('127.0.0.1', int(sys.argv[3]))) as connection:
        connection.sendall(f'ready:{os.getpid()}\\n'.encode())
    time.sleep(60)
"""
        process = subprocess.Popen([sys.executable, "-c", code, str(root), role,
                                    str(ready.getsockname()[1])], env=environment(),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        owner_handle = None
        kernel = None
        def kill_owner():
            if owner_handle is not None:
                if kernel.WaitForSingleObject(owner_handle, 0) != 0:
                    if not kernel.TerminateProcess(owner_handle, 1):
                        raise OSError(ctypes.get_last_error(), "Fixture termination failed")
                if kernel.WaitForSingleObject(owner_handle, 8000) != 0:
                    raise TimeoutError("Fixture lock owner did not exit")
            elif process.poll() is None:
                process.kill()
            process.wait(timeout=8)
        try:
            connection, _ = ready.accept()
            connection.settimeout(8)
            with connection, connection.makefile("rb") as stream:
                message = stream.readline(32)
            assert message.startswith(b"ready:") and message.endswith(b"\n")
            owner_pid = int(message[6:-1])
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                kernel.OpenProcess.restype = wintypes.HANDLE
                kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
                kernel.WaitForSingleObject.restype = wintypes.DWORD
                kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
                kernel.TerminateProcess.restype = wintypes.BOOL
                kernel.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel.CloseHandle.restype = wintypes.BOOL
                # A venv redirector PID is not necessarily the lock-owning Python PID.
                opened = kernel.OpenProcess(0x00100001, False, owner_pid)
                if not opened:
                    raise OSError(ctypes.get_last_error(), "Cannot open fixture lock owner")
                owner_handle = opened
            yield process, kill_owner
        finally:
            try:
                kill_owner()
                process.communicate(timeout=8)
            finally:
                if owner_handle is not None:
                    kernel.CloseHandle(owner_handle)


def expect_error(kind, action):
    try:
        action()
    except kind as error:
        return str(error)
    raise AssertionError(f"Expected {kind.__name__}")


def acquire(root, role):
    with installation_lock(root, role):
        pass


@test
def concurrent_roles_exclude_maintenance_and_duplicates():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for held, blocked in (("server", "server"), ("server", "maintenance"),
                              ("watcher", "watcher"), ("watcher", "maintenance"),
                              ("maintenance", "watcher"), ("maintenance", "server")):
            with holder(root, held):
                assert expect_error(InstallationBusy, lambda: acquire(root, blocked)) == "INSTALLATION_BUSY"
        with holder(root, "server"):
            acquire(root, "watcher")
            expect_error(InstallationBusy, lambda: acquire(root, "maintenance"))
            acquire(root, "watcher")  # Failed maintenance must release its first lock.


@test
def killed_holder_releases_without_replacing_lock_file():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with holder(root, "server") as (process, kill_owner):
            lock = root / "data/deployment/server.lock"
            inode = lock.stat().st_ino
            kill_owner()
            acquire(root, "maintenance")
            assert lock.stat().st_ino == inode
        acquire(root, "server")
        assert lock.stat().st_ino == inode


@test
def lock_handle_is_not_inherited_by_surviving_child():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        code = """
import subprocess, sys
from pathlib import Path
from app.installation_guard import installation_lock
with installation_lock(Path(sys.argv[1]), 'server'):
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                             close_fds=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (Path(sys.argv[1]) / 'child.pid').write_text(str(child.pid))
"""
        pid_file = root / "child.pid"
        # close_fds=False must remain meaningful, but inherited capture-pipe
        # writers would make Windows run(timeout=...) drain until the child dies.
        process = subprocess.Popen([sys.executable, "-c", code, str(root)], env=environment(),
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        try:
            assert process.wait(timeout=8) == 0
            acquire(root, "maintenance")
        finally:
            try:
                if pid_file.exists():
                    pid = int(pid_file.read_text())
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
                    else:
                        import signal
                        os.kill(pid, signal.SIGKILL)
            finally:
                if process.poll() is None:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
                    else:
                        process.kill()
                process.wait(timeout=8)


@test
def interrupted_transaction_blocks_startup_but_allows_recovery():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        pending = root / "data/deployment/pending.json"
        pending.parent.mkdir(parents=True)
        pending.write_text("not even valid JSON; its presence is sufficient")
        for role in ("server", "watcher"):
            assert expect_error(InstallationRecoveryRequired, lambda: acquire(root, role)) == "INSTALLATION_RECOVERY_REQUIRED"
        acquire(root, "maintenance")
        pending.unlink()
        acquire(root, "server")


@test
def guarded_body_errors_keep_their_original_meaning_and_release_lock():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        try:
            with installation_lock(root):
                raise OSError("isolated caller failure")
        except OSError as error:
            assert str(error) == "isolated caller failure"
        else:
            raise AssertionError("caller error was swallowed")
        acquire(root, "maintenance")


@test
def server_startup_ownership_is_scoped_to_live_process_and_root():
    from contextvars import copy_context
    def enter(root):
        with server_process_lock(root):
            pass
    with tempfile.TemporaryDirectory() as directory:
        root, other = Path(directory) / "first", Path(directory) / "second"
        with server_process_lock(root):
            with server_process_lock(root):
                expect_error(InstallationBusy, lambda: acquire(root, "maintenance"))
                expect_error(InstallationBusy, lambda: acquire(root, "server"))
            saved = copy_context()
            with holder(other, "server"):
                expect_error(InstallationBusy, lambda: enter(other))
        # A task/context copied during startup is not proof after its owner exits.
        with holder(root, "server"):
            expect_error(InstallationBusy, lambda: saved.run(enter, root))


@test
def managed_runtime_cannot_escape_through_a_junction():
    import json
    with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as external:
        root, outside = Path(directory), Path(external)
        (outside / "Scripts").mkdir()
        (outside / "Scripts/python.exe").touch()
        link = root / ".runtimes/escaped"
        link.parent.mkdir()
        if os.name == "nt":
            result = subprocess.run([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c",
                                     "mklink", "/J", str(link), str(outside)],
                                    capture_output=True, timeout=8)
            assert result.returncode == 0, result.stdout + result.stderr
        else:
            link.symlink_to(outside, target_is_directory=True)
        try:
            selector = root / "data/deployment/runtime.json"
            selector.parent.mkdir(parents=True)
            selector.write_text(json.dumps({"version": 1, "profile": "cpu",
                                            "python": ".runtimes/escaped/Scripts/python.exe"}))
            assert expect_error(InstallationConfigurationError, lambda: selected_python(root)) == "INSTALLATION_SELECTOR_INVALID"
        finally:
            if os.name == "nt":
                os.rmdir(link)
            else:
                link.unlink()


@test
def runtime_selector_fails_closed_for_corrupt_or_escaping_paths():
    import json
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        legacy = root / ".venv/Scripts/python.exe"
        legacy.parent.mkdir(parents=True)
        legacy.touch()
        selector = root / "data/deployment/runtime.json"
        selector.parent.mkdir(parents=True)
        selector.write_bytes(b"\xffsecret-invalid-encoding")
        assert expect_error(InstallationConfigurationError, lambda: selected_python(root)) == "INSTALLATION_SELECTOR_INVALID"
        invalid = ["{password=do-not-log-this", {"version": True, "profile": "cpu", "python": ".runtimes/a/Scripts/python.exe"}]
        for path in ("../python.exe", ".venv/Scripts/python.exe", ".runtimes/../.venv/Scripts/python.exe",
                     "C:/secret/python.exe", ".runtimes/a/Scripts/missing.exe", ".runtimes\\a\\Scripts\\python.exe"):
            invalid.append({"version": 1, "profile": "cpu", "python": path})
        for value in invalid:
            selector.write_text(value if isinstance(value, str) else json.dumps(value))
            message = expect_error(InstallationConfigurationError, lambda: selected_python(root))
            assert message == "INSTALLATION_SELECTOR_INVALID"
        selector.unlink()
        assert selected_python(root) == legacy.resolve()


@test
def runtime_selector_prefers_managed_and_then_legacy_order():
    import json
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        paths = [root / name / "Scripts/python.exe" for name in (".venv", "venv", ".runtimes/selected")]
        for path in paths:
            path.parent.mkdir(parents=True)
            path.touch()
        selector = root / "data/deployment/runtime.json"
        selector.parent.mkdir(parents=True)
        selector.write_text(json.dumps({"version": 1, "profile": "nvidia", "python": ".runtimes/selected/Scripts/python.exe"}))
        assert selected_python(root) == paths[2].resolve()
        selector.unlink()
        assert selected_python(root) == paths[0].resolve()
        paths[0].unlink()
        assert selected_python(root) == paths[1].resolve()


@test
def lifespan_guard_precedes_database_and_releases_on_startup_failure():
    with tempfile.TemporaryDirectory() as directory:
        code = """
import asyncio, os
from pathlib import Path
import main
from app.installation_guard import InstallationBusy, InstallationRecoveryRequired, installation_lock, server_process_lock
root = Path(os.environ['NA_MESTE_EVALUATION_ROOT'])
main.BASE_DIR = root
main.settings.ai_model_manifest = str(root / 'missing-model-manifest.json')
main.settings.ai_enabled = False
seen = []
def startup():
    try:
        with installation_lock(root, 'maintenance'):
            raise AssertionError('database startup did not own the server lock')
    except InstallationBusy:
        seen.append('locked')
    raise ValueError('isolated startup sentinel')
main.init_db = startup
async def check():
    async def failed_startup():
        try:
            async with main.lifespan(main.app):
                raise AssertionError('unexpected startup')
        except ValueError as error:
            assert str(error) == 'isolated startup sentinel'
    await failed_startup()  # Direct Uvicorn/TestClient-style entry still locks.
    with server_process_lock(root):
        await failed_startup()  # Bootstrap and lifespan share one real OS owner.
    assert seen == ['locked', 'locked']
    with installation_lock(root, 'maintenance'):
        (root / 'data/deployment/pending.json').write_text('{}')
    try:
        async with main.lifespan(main.app):
            raise AssertionError('pending startup was allowed')
    except InstallationRecoveryRequired:
        pass
    assert seen == ['locked', 'locked']
    with installation_lock(root, 'maintenance'):
        pass
asyncio.run(check())
"""
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                env=dict(environment(), NA_MESTE_EVALUATION_ROOT=directory),
                                capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (Path(directory) / "data/deployment/server.lock").is_file()


if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception:
            failed += 1
            traceback.print_exc()
    print(f"{len(TESTS)-failed}/{len(TESTS)} passed")
    raise SystemExit(bool(failed))
