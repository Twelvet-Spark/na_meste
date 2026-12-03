"""Execute real Windows launchers in disposable projects, never this app/DB."""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = []
PROCESSES = {}


def test(fn):
    TESTS.append(fn)
    return fn


@contextmanager
def project(*, venv=True):
    with tempfile.TemporaryDirectory(prefix="na meste & launcher ") as directory:
        root = Path(directory)
        for name in ("start_server.bat", "run_server_task.bat"):
            shutil.copyfile(ROOT / name, root / name)
        for name in ("app", "tools"):
            (root / name).mkdir()
            (root / name / "__init__.py").touch()
        shutil.copyfile(ROOT / "app/installation_guard.py", root / "app/installation_guard.py")
        shutil.copyfile(ROOT / "tools/server_launcher.py", root / "tools/server_launcher.py")
        if venv:
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root / ".venv")],
                           check=True, capture_output=True, timeout=30)
        (root / "app/config.py").write_text(
            "import json,os\nfrom pathlib import Path\n"
            "document=Path('data/settings.json')\n"
            "if document.exists(): json.loads(document.read_text())\n"
            "class Settings:\n"
            "    app_host=os.environ.get('APP_HOST','127.0.0.1')\n"
            "    app_port=int(os.environ.get('APP_PORT','8000'))\nsettings=Settings()\n")
        PROCESSES[root] = []
        try:
            yield root
        finally:
            for process in PROCESSES.pop(root):
                if process.poll() is None:
                    finish(process)


def launch(root, name, env=None, arguments=""):
    cmd = os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe")
    environment = launch_environment(env)
    process = subprocess.Popen(f'"{cmd}" /d /s /c ""{root / name}" {arguments}"', cwd=root,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               env=environment, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    PROCESSES[root].append(process)
    return process


def launch_environment(env=None):
    environment = {**os.environ, **(env or {})}
    for name in ("NA_MESTE_EVALUATION_ROOT", "PYTHONIOENCODING", "PYTHONUTF8"):
        environment.pop(name, None)
    return environment


def launch_python(root, arguments, env=None):
    process = subprocess.Popen([str(root / ".venv/Scripts/python.exe"), *arguments], cwd=root,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               env=launch_environment(env),
                               creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    PROCESSES[root].append(process)
    return process


def finish(process):
    if process.poll() is None:
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True, timeout=10)
    return process.communicate(timeout=10)


@contextmanager
def signal_socket():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        server.settimeout(8)
        yield server


def receive_signal(server, timeout=8):
    server.settimeout(timeout)
    connection, _ = server.accept()
    with connection:
        return connection.recv(20)


def free_port():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        return server.getsockname()[1]


def fake_app(root):
    (root / "main.py").write_text(
        "import os,socket,time\nfrom pathlib import Path\n"
        "from app.installation_guard import server_process_lock\n"
        "with server_process_lock(Path.cwd()):\n"
        "    Path('started.txt').write_text('started')\n"
        "    print('ISOLATED_APP_STARTED',flush=True)\n"
        "    with socket.create_connection(('127.0.0.1',int(os.environ['TEST_SIGNAL_PORT']))) as s: s.sendall(b'started')\n"
        "    time.sleep(60)\n")


@test
def foreground_uses_preferred_then_fallback_venv_and_preserves_exit():
    with project() as root:
        shutil.copytree(root / ".venv", root / "venv")
        (root / "main.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "Path('selected.txt').write_text(Path(sys.prefix).name)\nraise SystemExit(23)\n")
        for expected in (".venv", "venv"):
            process = launch(root, "start_server.bat")
            output = process.communicate(timeout=10)
            assert (root / "selected.txt").read_text() == expected, output
            assert process.returncode == 23, (process.returncode, output)
            if expected == ".venv":
                shutil.rmtree(root / ".venv")


@test
def managed_selector_overrides_legacy_and_corruption_never_falls_back():
    with project() as root:
        managed = root / ".runtimes/chosen"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(managed)],
                       check=True, capture_output=True, timeout=30)
        selector = root / "data/deployment/runtime.json"
        selector.parent.mkdir(parents=True)
        selector.write_text(json.dumps({"version": 1, "profile": "cpu",
                                        "python": ".runtimes/chosen/Scripts/python.exe"}))
        (root / "main.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "Path('selected.txt').write_text(Path(sys.prefix).name)\nraise SystemExit(23)\n")
        process = launch(root, "start_server.bat")
        output = process.communicate(timeout=10)
        assert process.returncode == 23, output
        assert (root / "selected.txt").read_text() == "chosen"
        (root / "selected.txt").unlink()
        selector.write_text('{"password":"selector-secret",')
        for name in ("start_server.bat", "run_server_task.bat"):
            process = launch(root, name)
            output = b"".join(process.communicate(timeout=10))
            assert process.returncode != 0, output
            assert b"INSTALLATION_SELECTOR_INVALID" in output, output
            assert b"selector-secret" not in output and b"Traceback" not in output, output
            assert not (root / "selected.txt").exists()


@test
def probe_reuses_installation_without_starting_main_or_reading_config():
    with project() as root:
        (root / "main.py").write_text("from pathlib import Path\nPath('started.txt').touch()\n")
        (root / "app/config.py").write_text("raise RuntimeError('secret-invalid-config')\n")
        ai = root / "app/ai"
        ai.mkdir()
        (ai / "__init__.py").touch()
        (ai / "face_probe.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "Path('measured.txt').write_text(Path(sys.prefix).name + ':' + sys.argv[1])\n"
            "raise SystemExit(23)\n")
        process = launch(root, "start_server.bat", arguments="probe 3")
        output = process.communicate(timeout=10)
        assert process.returncode == 23, output
        assert (root / "measured.txt").read_text() == ".venv:3"
        assert not (root / "started.txt").exists()


@test
def missing_runtime_fails_without_running_main():
    with project(venv=False) as root:
        (root / "main.py").write_text("from pathlib import Path\nPath('started.txt').touch()\n")
        for name in ("start_server.bat", "run_server_task.bat"):
            process = launch(root, name)
            output = process.communicate(timeout=10)
            assert process.returncode == 1, (process.returncode, output)
            assert not (root / "started.txt").exists()
            assert not (root / "data").exists()


@test
def watcher_creates_log_directory_and_rejects_a_duplicate():
    with project() as root, signal_socket() as signal:
        fake_app(root)
        env = {"APP_PORT": str(free_port()), "TEST_SIGNAL_PORT": str(signal.getsockname()[1])}
        process = launch(root, "run_server_task.bat", env)
        try:
            assert receive_signal(signal) == b"started"
            duplicate = launch(root, "run_server_task.bat", env)
            output = b"".join(duplicate.communicate(timeout=8))
            assert duplicate.returncode != 0 and b"INSTALLATION_BUSY" in output, output
            # The child flushes before signaling, but the pipe pump may still be scheduling.
            deadline = time.monotonic() + 3
            log = root / "data/app_run.log"
            while time.monotonic() < deadline and "ISOLATED_APP_STARTED" not in log.read_text(errors="replace"):
                time.sleep(0.02)
            assert "ISOLATED_APP_STARTED" in log.read_text(errors="replace")
        finally:
            finish(process)


@test
def occupied_configured_port_fails_explicitly_and_leaves_listener_alive():
    with project() as root, socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        (root / "main.py").write_text("from pathlib import Path\nPath('started.txt').touch()\n")
        for name in ("start_server.bat", "run_server_task.bat"):
            process = launch(root, name, {"APP_PORT": str(listener.getsockname()[1])})
            output = b"".join(process.communicate(timeout=8))
            assert process.returncode != 0 and b"SERVER_PORT_IN_USE" in output, output
            assert not (root / "started.txt").exists()
        with socket.create_connection(listener.getsockname(), timeout=2):
            connection, _ = listener.accept()
            connection.close()


@test
def invalid_config_is_safe_and_never_enters_restart_loop():
    with project() as root:
        (root / "main.py").write_text("from pathlib import Path\nPath('started.txt').touch()\n")
        for port in ("0", "-1", "65536", "port-secret-value"):
            process = launch(root, "run_server_task.bat", {"APP_PORT": port, "PYTHONOPTIMIZE": "1"})
            output = b"".join(process.communicate(timeout=8))
            assert process.returncode != 0 and b"SERVER_CONFIGURATION_INVALID" in output, output
            assert b"port-secret-value" not in output and b"Traceback" not in output, output
            assert not (root / "started.txt").exists()
        (root / "data").mkdir(exist_ok=True)
        (root / "data/settings.json").write_text('{"password":"operator-secret",')
        process = launch(root, "run_server_task.bat", {"APP_PORT": str(free_port())})
        output = b"".join(process.communicate(timeout=8))
        assert process.returncode != 0 and b"SERVER_CONFIGURATION_INVALID" in output, output
        assert b"operator-secret" not in output and b"Traceback" not in output, output
        assert not (root / "started.txt").exists()


@test
def pending_transaction_refuses_both_entrypoints_without_restart():
    with project() as root:
        pending = root / "data/deployment/pending.json"
        pending.parent.mkdir(parents=True)
        pending.write_text("{}")
        (root / "main.py").write_text("from pathlib import Path\nPath('started.txt').touch()\n")
        for name in ("start_server.bat", "run_server_task.bat"):
            process = launch(root, name)
            output = b"".join(process.communicate(timeout=8))
            assert process.returncode != 0 and b"INSTALLATION_RECOVERY_REQUIRED" in output, output
            assert not (root / "started.txt").exists()


@test
def maintenance_refuses_both_entrypoints_and_busy_server_stops_watchdog():
    from test_installation_guard import holder
    with project() as root:
        (root / "main.py").write_text(
            "from pathlib import Path\n"
            "from app.installation_guard import server_process_lock\n"
            "Path('imported.txt').touch()\n"
            "with server_process_lock(Path.cwd()): Path('started.txt').touch()\n")
        with holder(root, "maintenance"):
            for name in ("start_server.bat", "run_server_task.bat"):
                process = launch(root, name, {"APP_PORT": str(free_port())})
                output = b"".join(process.communicate(timeout=8))
                assert process.returncode != 0 and b"INSTALLATION_BUSY" in output, output
                assert not (root / "started.txt").exists()
                assert not (root / "imported.txt").exists()
        with holder(root, "server"):
            process = launch(root, "run_server_task.bat", {"APP_PORT": str(free_port())})
            output = b"".join(process.communicate(timeout=8))
            assert process.returncode != 0 and b"SERVER_STARTUP_REFUSED" in output, output
            assert not (root / "started.txt").exists()
            assert not (root / "imported.txt").exists()


@test
def watcher_delays_restart_with_redirected_stdin():
    with project() as root, signal_socket() as signal:
        (root / "main.py").write_text(
            "import os,socket\nfrom pathlib import Path\n"
            "with Path('attempts.txt').open('a') as f: f.write('start\\n')\n"
            "with socket.create_connection(('127.0.0.1',int(os.environ['TEST_SIGNAL_PORT']))) as s: s.sendall(b'run')\n"
            "raise SystemExit(23)\n")
        process = launch(root, "run_server_task.bat",
                         {"APP_PORT": str(free_port()), "TEST_SIGNAL_PORT": str(signal.getsockname()[1])})
        try:
            assert receive_signal(signal) == b"run"
            try:
                repeated = receive_signal(signal, 2)
            except TimeoutError:
                assert process.poll() is None
                assert (root / "attempts.txt").read_text().splitlines() == ["start"]
            else:
                raise AssertionError(("watcher restarted without delay", repeated))
            assert receive_signal(signal, 8) == b"run"
        finally:
            finish(process)


@test
def watchdog_bounds_logs_for_large_and_unterminated_output():
    with project() as root, signal_socket() as signal:
        (root / "data").mkdir()
        for name in ("app_run.log", "app_run.log.1"):
            with (root / "data" / name).open("wb") as stream:
                stream.truncate(6 * 1024 * 1024)
        (root / "main.py").write_text(
            "import os,socket,sys,time\n"
            "for i in range(24000): sys.stdout.write('SAFE_EVENT ' + 'x'*990 + '\\n')\n"
            "sys.stdout.write('password=unterminated-secret' + 'x'*(6*1024*1024))\n"
            "sys.stdout.flush()\n"
            "with socket.create_connection(('127.0.0.1',int(os.environ['TEST_SIGNAL_PORT']))) as s: s.sendall(b'logged')\n"
            "time.sleep(60)\n")
        process = launch(root, "run_server_task.bat",
                         {"APP_PORT": str(free_port()), "TEST_SIGNAL_PORT": str(signal.getsockname()[1])})
        try:
            assert receive_signal(signal, 20) == b"logged"
        finally:
            finish(process)
        logs = list((root / "data").glob("app_run.log*"))
        assert 2 <= len(logs) <= 4, [path.name for path in logs]
        for path in logs:
            assert path.stat().st_size <= 5 * 1024 * 1024, (path.name, path.stat().st_size)
            assert b"unterminated-secret" not in path.read_bytes()


@test
def runtime_activation_between_selection_and_lock_refuses_stale_startup():
    from test_installation_guard import installation_lock
    code = """
import socket, sys
from tools import server_launcher as launcher
original = launcher.selected_python
first = True
def paused_selection(root):
    global first
    chosen = original(root)
    if first:
        first = False
        with socket.create_connection(('127.0.0.1', int(sys.argv[2]))) as connection:
            connection.sendall(b'selected')
            assert connection.recv(1) == b'!'
    return chosen
launcher.selected_python = paused_selection
raise SystemExit(launcher.main([sys.argv[1]]))
"""
    with project() as root:
        managed = root / ".runtimes/activated"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(managed)],
                       check=True, capture_output=True, timeout=30)
        (root / "main.py").write_text("from pathlib import Path\nPath('started.txt').touch()\n")
        selector = root / "data/deployment/runtime.json"
        for mode in ("start", "watch"):
            with installation_lock(root, "maintenance"):
                selector.unlink(missing_ok=True)
            with signal_socket() as ready:
                process = launch_python(root, ["-c", code, mode, str(ready.getsockname()[1])],
                                        {"APP_PORT": str(free_port())})
                connection, _ = ready.accept()
                with connection:
                    assert connection.recv(20) == b"selected"
                    with installation_lock(root, "maintenance"):
                        selector.write_text(json.dumps({"version": 1, "profile": "cpu",
                                                        "python": ".runtimes/activated/Scripts/python.exe"}))
                    connection.sendall(b"!")
                output = b"".join(process.communicate(timeout=8))
                assert process.returncode != 0 and b"INSTALLATION_RUNTIME_CHANGED" in output, output
                assert not (root / "started.txt").exists()


@test
def redirected_cyrillic_output_is_utf8_without_operator_encoding_overrides():
    message = "Проверка журнала: завершено"
    with project() as root, signal_socket() as signal:
        (root / "main.py").write_text(
            "import os,socket,time\n"
            f"print({message!r}, flush=True)\n"
            "with socket.create_connection(('127.0.0.1',int(os.environ['TEST_SIGNAL_PORT']))) as s: s.sendall(b'logged')\n"
            "time.sleep(60)\n", encoding="utf-8")
        process = launch(root, "run_server_task.bat",
                         {"APP_PORT": str(free_port()), "TEST_SIGNAL_PORT": str(signal.getsockname()[1])})
        assert receive_signal(signal) == b"logged"
        log = root / "data/app_run.log"
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and message.encode("utf-8") not in log.read_bytes():
            time.sleep(0.02)
        assert message.encode("utf-8") in log.read_bytes()


@test
def console_interrupt_allows_foreground_and_watchdog_children_to_drain():
    # A disposable controller owns a hidden console; never send console events
    # into the test runner's or operator's console.
    controller = """
import os, signal, subprocess, sys, time
from pathlib import Path
root = Path.cwd()
environment = dict(os.environ)
for name in ('PYTHONIOENCODING', 'PYTHONUTF8'):
    environment.pop(name, None)
child = subprocess.Popen([str(root / '.venv/Scripts/python.exe'), '-u',
                          str(root / 'tools/server_launcher.py'), sys.argv[1]],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         env=environment, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
try:
    deadline = time.monotonic() + 8
    while not (root / 'ready.txt').exists() and time.monotonic() < deadline:
        assert child.poll() is None, child.communicate()
        time.sleep(0.02)
    assert (root / 'ready.txt').exists(), 'child never became ready'
    child.send_signal(signal.CTRL_BREAK_EVENT)
    output = child.communicate(timeout=8)
    assert child.returncode == 130, (child.returncode, output)
    assert (root / 'drained.txt').read_text() == 'finished', output
finally:
    if child.poll() is None:
        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                       capture_output=True, timeout=8)
        child.communicate(timeout=8)
"""
    for mode in ("start", "watch"):
        with project() as root:
            (root / "main.py").write_text(
                "import signal,time\nfrom pathlib import Path\n"
                "from app.installation_guard import server_process_lock\n"
                "def shutdown(signum, frame):\n"
                "    time.sleep(0.4)\n"
                "    print('SHUTDOWN_DRAINED', flush=True)\n"
                "    Path('drained.txt').write_text('finished')\n"
                "    raise SystemExit(0)\n"
                "with server_process_lock(Path.cwd()):\n"
                "    signal.signal(signal.SIGBREAK, shutdown)\n"
                "    Path('ready.txt').touch()\n"
                "    while True: time.sleep(1)\n")
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = subprocess.SW_HIDE
            result = subprocess.run([sys.executable, "-c", controller, mode], cwd=root,
                                    env=launch_environment({"APP_PORT": str(free_port())}),
                                    creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup,
                                    capture_output=True, timeout=30)
            assert result.returncode == 0, result.stdout + result.stderr
            if mode == "watch":
                assert b"SHUTDOWN_DRAINED" in (root / "data/app_run.log").read_bytes()


@test
def foreground_interrupt_bounds_shutdown_of_a_stalled_child():
    controller = """
import os, signal, subprocess, sys, time
from pathlib import Path
from app.installation_guard import installation_lock
root = Path.cwd()
entry = "from tools import server_launcher as launcher; launcher.SHUTDOWN_GRACE_SECONDS = 0.3; raise SystemExit(launcher.main(['start']))"
child = subprocess.Popen([str(root / '.venv/Scripts/python.exe'), '-u', '-c', entry],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
try:
    deadline = time.monotonic() + 8
    while not (root / 'ready.txt').exists() and time.monotonic() < deadline:
        assert child.poll() is None, child.communicate()
        time.sleep(0.02)
    assert (root / 'ready.txt').exists(), 'stalled child never became ready'
    child.send_signal(signal.CTRL_BREAK_EVENT)
    output = child.communicate(timeout=3)
    assert child.returncode == 130, (child.returncode, output)
    # The stalled child holds this lock until death, not merely until its
    # foreground wrapper exits. A surviving/orphaned child cannot satisfy this.
    with installation_lock(root, 'maintenance'):
        pass
finally:
    if child.poll() is None:
        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                       capture_output=True, timeout=8)
        child.communicate(timeout=8)
"""
    with project() as root:
        (root / "main.py").write_text(
            "import signal,time\nfrom pathlib import Path\n"
            "from app.installation_guard import server_process_lock\n"
            "with server_process_lock(Path.cwd()):\n"
            "    signal.signal(signal.SIGBREAK, signal.SIG_IGN)\n"
            "    Path('ready.txt').touch()\n"
            "    time.sleep(60)\n")
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        result = subprocess.run([sys.executable, "-c", controller], cwd=root,
                                env=launch_environment({"APP_PORT": str(free_port())}),
                                creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup,
                                capture_output=True, timeout=25)
        assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    if os.name != "nt":
        print("Windows-only launcher checks skipped")
        raise SystemExit(0)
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
