"""Runtime preparation fixtures never install into or import the working app."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools import install_runtime, lock_windows_runtime


class RuntimePreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="runtime with spaces & ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "release"
        (self.source / "requirements").mkdir(parents=True)
        (self.root / "data" / "deployment").mkdir(parents=True)
        self.selector = self.root / "data" / "deployment" / "runtime.json"
        self.selector.write_text('{"version":1,"python":".runtimes/old/Scripts/python.exe","profile":"cpu"}')
        self.old = self.root / ".runtimes" / "old" / "Scripts" / "python.exe"
        self.old.parent.mkdir(parents=True)
        self.old.write_bytes(b"existing managed runtime")
        self.legacy = self.root / ".venv" / "Scripts" / "python.exe"
        self.legacy.parent.mkdir(parents=True)
        self.legacy.write_bytes(b"existing legacy runtime")
        (self.root / ".env").write_text("SECRET=do-not-disclose\n")
        self.before = self.snapshot_active()
        self.lock = self.source / "requirements" / "windows-cpu.lock"
        self.lock.write_text("onnxruntime==1.32.0 --hash=sha256:" + "a" * 64 + "\n")

    def snapshot_active(self):
        return {path.relative_to(self.root).as_posix(): path.read_bytes()
                for path in (self.selector, self.old, self.legacy, self.root / ".env")}

    def fake_venv(self, command, **kwargs):
        candidate = Path(command[-1])
        (candidate / "Scripts").mkdir()
        (candidate / "Scripts" / "python.exe").write_bytes(b"new isolated runtime")
        return subprocess.CompletedProcess(command, 0, "", "")

    def failure_leaves_active_state(self):
        self.assertEqual(self.snapshot_active(), self.before)
        self.assertEqual([path.name for path in (self.root / ".runtimes").iterdir()], ["old"])

    def test_invalid_host_is_rejected_before_creating_runtime(self):
        for host in (("linux", "CPython", (3, 12), 64, "AMD64"),
                     ("win32", "PyPy", (3, 12), 64, "AMD64"),
                     ("win32", "CPython", (3, 13), 64, "AMD64"),
                     ("win32", "CPython", (3, 12), 32, "AMD64"),
                     ("win32", "CPython", (3, 12), 64, "ARM64")):
            with self.subTest(host=host), patch.object(install_runtime, "_host", return_value=host):
                with self.assertRaises(install_runtime.RuntimePreparationError) as caught:
                    install_runtime.prepare_runtime(self.root, self.source, "cpu")
                self.assertEqual(str(caught.exception), "runtime_unsupported_python")
                self.failure_leaves_active_state()

    def test_corrupt_or_unpinned_profile_never_reaches_installer(self):
        corrupt = ("onnxruntime>=1.32 --hash=sha256:" + "a" * 64,
                   "onnxruntime==1.32.0", "--extra-index-url https://secret@example.invalid/simple",
                   "onnxruntime==1.32.0 --hash=sha256:" + "a" * 64 + "\n-r private.txt",
                   "onnxruntime==1.32.0 --hash=sha256:" + "a" * 64 + "\nonnxruntime-gpu==1.32.0 --hash=sha256:" + "b" * 64)
        with patch.object(install_runtime, "_host", return_value=("win32", "CPython", (3, 12), 64, "AMD64")):
            for text in corrupt:
                self.lock.write_text(text)
                with self.subTest(text=text), patch.object(install_runtime.subprocess, "run") as run:
                    with self.assertRaises(install_runtime.RuntimePreparationError):
                        install_runtime.prepare_runtime(self.root, self.source, "cpu")
                    run.assert_not_called()
                    self.failure_leaves_active_state()

    def test_failed_install_and_pip_check_preserve_selector_and_old_environments(self):
        for failure in ("venv", "install", "check", "audit", "exception"):
            def run(command, **kwargs):
                if failure == "exception":
                    raise OSError("https://user:secret@example.invalid")
                if "venv" in command:
                    result = self.fake_venv(command, **kwargs)
                    if failure != "venv":
                        return result
                elif "install" in command and failure != "install":
                    return subprocess.CompletedProcess(command, 0, "", "")
                elif "check" in command and failure != "check":
                    return subprocess.CompletedProcess(command, 0, "", "")
                elif "-c" in command and failure != "audit":
                    return subprocess.CompletedProcess(command, 0, '{"onnxruntime":"1.32.0"}', "")
                return subprocess.CompletedProcess(command, 1, "password=secret", "https://user:secret@example.invalid")
            with self.subTest(failure=failure), patch.object(install_runtime, "_host", return_value=("win32", "CPython", (3, 12), 64, "AMD64")), patch.object(install_runtime.subprocess, "run", side_effect=run):
                with self.assertRaises(install_runtime.RuntimePreparationError) as caught:
                    install_runtime.prepare_runtime(self.root, self.source, "cpu")
                self.assertNotIn("secret", str(caught.exception))
                self.assertIsNone(caught.exception.__cause__)
                self.failure_leaves_active_state()

    def test_installed_wrong_distribution_or_version_is_rejected(self):
        for packages in ({"onnxruntime": "1.31.0"},
                         {"onnxruntime-gpu": "1.32.0"},
                         {"onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"},
                         {"onnxruntime": "1.32.0", "onnxruntime-directml": "1.32.0"},
                         {"onnxruntime": "1.32.0", "torch": "2.15.0"}):
            def run(command, **kwargs):
                if "venv" in command:
                    return self.fake_venv(command, **kwargs)
                output = json.dumps(packages) if "-c" in command else ""
                return subprocess.CompletedProcess(command, 0, output, "")
            with self.subTest(packages=packages), patch.object(install_runtime, "_host", return_value=("win32", "CPython", (3, 12), 64, "AMD64")), patch.object(install_runtime.subprocess, "run", side_effect=run):
                with self.assertRaisesRegex(install_runtime.RuntimePreparationError, "runtime_distribution_mismatch"):
                    install_runtime.prepare_runtime(self.root, self.source, "cpu")
                self.failure_leaves_active_state()

    def test_success_returns_final_unique_interpreter_without_selecting_it(self):
        commands = []
        def run(command, **kwargs):
            commands.append(command)
            self.assertEqual(kwargs["env"]["PIP_CONFIG_FILE"], os.devnull)
            self.assertNotIn("PIP_EXTRA_INDEX_URL", kwargs["env"])
            self.assertNotIn("PIP_INDEX_URL", kwargs["env"])
            self.assertNotIn("PYTHONPATH", kwargs["env"])
            if "venv" in command:
                return self.fake_venv(command, **kwargs)
            if "install" in command:
                self.assertIn("--require-hashes", command)
                self.assertIn("--only-binary=:all:", command)
                self.assertEqual(command[command.index("--index-url") + 1], "https://pypi.org/simple")
                self.assertIn("--isolated", command)
            return subprocess.CompletedProcess(command, 0, '{"onnxruntime":"1.32.0"}' if "-c" in command else "", "")
        with patch.object(install_runtime, "_host", return_value=("win32", "CPython", (3, 12), 64, "AMD64")), patch.object(install_runtime.subprocess, "run", side_effect=run), patch.dict(os.environ, {"PIP_INDEX_URL": "https://user:secret@example.invalid", "PIP_EXTRA_INDEX_URL": "https://private.invalid", "PYTHONPATH": "private"}):
            first = install_runtime.prepare_runtime(self.root, self.source, "cpu")
            second = install_runtime.prepare_runtime(self.root, self.source, "cpu")
        self.assertNotEqual(first, second)
        self.assertTrue(first.is_absolute())
        self.assertEqual(first.parent.name, "Scripts")
        self.assertEqual(first.parent.parent.parent, self.root / ".runtimes")
        self.assertEqual(Path(commands[0][-1]), first.parent.parent)
        self.assertEqual(self.snapshot_active(), self.before)
        self.assertEqual(sum("check" in command for command in commands), 2)

    def test_success_inside_handled_exception_keeps_returned_runtime(self):
        def run(command, **kwargs):
            if "venv" in command:
                return self.fake_venv(command, **kwargs)
            return subprocess.CompletedProcess(command, 0, '{"onnxruntime":"1.32.0"}' if "-c" in command else "", "")
        with patch.object(install_runtime, "_host", return_value=("win32", "CPython", (3, 12), 64, "AMD64")), patch.object(install_runtime.subprocess, "run", side_effect=run):
            try:
                raise ValueError("caller is handling an unrelated exception")
            except ValueError:
                python = install_runtime.prepare_runtime(self.root, self.source, "cpu")
                self.assertTrue(python.is_file())
        self.assertEqual(self.snapshot_active(), self.before)

    def test_cli_argument_failure_does_not_echo_sensitive_inputs(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            install_runtime.main(["--root", str(self.root), "--source", str(self.source),
                                  "--profile", "password=secret"])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(stderr.getvalue(), "runtime_invalid_arguments\n")
        self.assertEqual(self.snapshot_active(), self.before)

    def test_nvidia_profile_rejects_missing_cuda_extras_or_cpu_distribution(self):
        lock = self.source / "requirements" / "windows-nvidia.lock"
        for line in ("onnxruntime-gpu==1.32.0", "onnxruntime==1.32.0",
                     "onnxruntime-gpu[cuda]==1.32.0"):
            lock.write_text(line + " --hash=sha256:" + "a" * 64 + "\n")
            with self.subTest(line=line), patch.object(install_runtime, "_host", return_value=("win32", "CPython", (3, 12), 64, "AMD64")), patch.object(install_runtime.subprocess, "run") as run:
                with self.assertRaises(install_runtime.RuntimePreparationError):
                    install_runtime.prepare_runtime(self.root, self.source, "nvidia")
                run.assert_not_called()
                self.failure_leaves_active_state()

    def test_release_lock_change_during_bootstrap_cannot_change_installation(self):
        original = self.lock.read_text()
        def run(command, **kwargs):
            if "venv" in command:
                result = self.fake_venv(command, **kwargs)
                self.lock.write_text("--extra-index-url https://secret@example.invalid\n")
                return result
            if "install" in command:
                installed_lock = Path(command[command.index("-r") + 1])
                self.assertEqual(installed_lock.read_text(), original)
                self.assertNotEqual(installed_lock, self.lock)
            return subprocess.CompletedProcess(command, 0, '{"onnxruntime":"1.32.0"}' if "-c" in command else "", "")
        with patch.object(install_runtime, "_host", return_value=("win32", "CPython", (3, 12), 64, "AMD64")), patch.object(install_runtime.subprocess, "run", side_effect=run):
            python = install_runtime.prepare_runtime(self.root, self.source, "cpu")
        self.assertTrue(python.is_file())
        self.assertEqual(self.snapshot_active(), self.before)


class LockGenerationTests(unittest.TestCase):
    def test_unprovided_direct_or_transitive_extras_leave_existing_locks_unchanged(self):
        for transitive in (False, True):
            with self.subTest(transitive=transitive), tempfile.TemporaryDirectory(prefix="runtime metadata ") as directory:
                root = Path(directory)
                destination = root / "requirements"
                destination.mkdir()
                locks = {destination / f"windows-{profile}.lock": b"existing reviewed lock\n"
                         for profile in ("cpu", "nvidia")}
                for path, content in locks.items():
                    path.write_bytes(content)
                pins = ({"consumer": "1.0", "onnxruntime-gpu": "1.32.0"} if transitive
                        else {"onnxruntime-gpu[cuda,cudnn]": "1.32.0"})
                inputs = root / "inputs.json"
                inputs.write_text(json.dumps({"version": 1, "common": {},
                                              "profiles": {"cpu": {}, "nvidia": pins}}))
                wheels = {}
                for name, version, headers in (
                        ("consumer", "1.0", ["Requires-Dist: onnxruntime-gpu[cuda,cudnn]==1.32.0"]),
                        ("onnxruntime-gpu", "1.32.0", ["Provides-Extra: cuda"] if transitive else [])):
                    metadata = ("\n".join(["Metadata-Version: 2.1", f"Name: {name}",
                                           f"Version: {version}", *headers]) + "\n\n").encode()
                    filename = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
                    url = f"https://files.pythonhosted.org/packages/{filename}"
                    release = {"urls": [{"filename": filename, "packagetype": "bdist_wheel",
                                         "yanked": False, "requires_python": ">=3.12", "url": url,
                                         "digests": {"sha256": "a" * 64},
                                         "core-metadata": {"sha256": hashlib.sha256(metadata).hexdigest()}}]}
                    wheels[f"https://pypi.org/pypi/{name}/{version}/json"] = json.dumps(release).encode()
                    wheels[url + ".metadata"] = metadata
                with patch.object(lock_windows_runtime, "fetch", side_effect=wheels.__getitem__):
                    with self.assertRaisesRegex(ValueError, "unsupported_extra:onnxruntime-gpu:"):
                        lock_windows_runtime.generate(inputs, destination)
                for path, content in locks.items():
                    self.assertEqual(path.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
