"""Real CLI/BAT and settings-probe boundaries; no working installation is read."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import hashlib
import io
import sqlite3
import uuid
from contextlib import closing, redirect_stdout, redirect_stderr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def environment():
    return {name: value for name, value in os.environ.items()
            if name.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "LOCALAPPDATA", "APPDATA", "USERPROFILE"}}


class DeploymentCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="na meste & CLI ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "app").mkdir()
        (self.root / "app/__init__.py").touch()
        for name in ("config.py", "operator_settings.py", "installation_guard.py"):
            shutil.copyfile(ROOT / "app" / name, self.root / "app" / name)
        (self.root / "tools").mkdir()
        for name in ("deploy.py", "deploy_bootstrap.py", "deployment_state.py", "deployment_probe.py",
                     "deployment_models.py", "deploy_recover.py", "install_runtime.py"):
            shutil.copyfile(ROOT / "tools" / name, self.root / "tools" / name)
        (self.root / "main.py").write_text("raise RuntimeError('APP_MUST_NOT_START')\n")

    def probe(self, *arguments, extra_env=None):
        return subprocess.run([sys.executable, str(self.root / "tools/deployment_probe.py"), "settings",
                               "--root", str(self.root), *arguments], cwd=self.root,
                              env={**environment(), **(extra_env or {})}, capture_output=True, timeout=10)

    def test_settings_probe_returns_external_locations_without_opening_database(self):
        external = self.root / "not-created/external.db"
        (self.root / ".env").write_text(f'DATABASE_URL=sqlite:///{external.as_posix()}\nTELEGRAM_BOT_TOKEN=SECRET-DO-NOT-PRINT\n')
        result = self.probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(Path(report["paths"]["database"]), external)
        self.assertFalse(external.parent.exists())
        self.assertFalse((self.root / "data").exists())
        self.assertNotIn(b"SECRET-DO-NOT-PRINT", result.stdout + result.stderr)

    def test_corrupt_operator_document_is_safe_and_opens_no_database(self):
        (self.root / "data").mkdir()
        (self.root / "data/operator-settings.json").write_text('{SECRET-DO-NOT-PRINT')
        result = self.probe()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout), {"ok": False, "code": "DEPLOYMENT_CHECK_FAILED"})
        self.assertNotIn(b"SECRET-DO-NOT-PRINT", result.stdout + result.stderr)
        self.assertFalse((self.root / "data/app.db").exists())

    def test_candidate_env_and_relative_operator_path_are_resolved_against_installation(self):
        candidate = self.root / "candidate"
        (candidate / "app").mkdir(parents=True)
        for name in ("__init__.py", "config.py", "operator_settings.py"):
            shutil.copyfile(self.root / "app" / name, candidate / "app" / name)
        (self.root / "settings.json").write_text('{"version":1,"values":{}}')
        dotenv = candidate / ".env"
        dotenv.write_text("APP_HOST=127.0.0.1\nAPP_PORT=8137\n")
        result = self.probe("--code", str(candidate), "--env-file", str(dotenv),
                            extra_env={"OPERATOR_SETTINGS_PATH": "settings.json"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["port"], 8137)
        self.assertEqual(report["host"], "127.0.0.1")
        self.assertEqual(Path(report["paths"]["operator"]), self.root / "settings.json")
        self.assertEqual(Path(report["paths"]["database"]), self.root / "data/app.db")
        self.assertFalse((self.root / "data").exists())

    def test_candidate_probe_ignores_ambient_python_home_and_path(self):
        from unittest.mock import patch
        from tools.deploy import probe
        poison = self.root / "poison"
        poison.mkdir()
        (poison / "sqlalchemy.py").write_text("raise RuntimeError('ambient package imported')")
        with patch.dict(os.environ, {**environment(), "PYTHONHOME": str(poison), "PYTHONPATH": str(poison)}, clear=True):
            result = probe(self.root, Path(sys.executable))
        self.assertTrue(result["ok"])
        self.assertEqual(Path(result["paths"]["database"]), self.root / "data/app.db")
        self.assertFalse((self.root / "data").exists())

    @unittest.skipUnless(os.name == "nt", "Windows BAT entry")
    def test_bat_package_and_argument_failure_preserve_exit_codes(self):
        for name in ("install.bat", "update.bat"):
            shutil.copyfile(ROOT / name, self.root / name)
        subprocess.run([sys.executable, "-I", "-m", "venv", "--without-pip", str(self.root / ".venv")],
                       env=environment(), check=True, capture_output=True, timeout=20)
        command = os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe")
        output = self.root.parent / (self.root.name + "-release")
        self.addCleanup(lambda: shutil.rmtree(output, ignore_errors=True))
        result = subprocess.run(f'"{command}" /d /s /c ""{self.root / "update.bat"}" package --source "{self.root}" --output "{output}""',
                                cwd=self.root, env=environment(), capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((output / "release.json").is_file())
        result = subprocess.run(f'"{command}" /d /s /c ""{self.root / "install.bat"}" --profile cpu"',
                                cwd=self.root, env=environment(), capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertFalse((self.root / "data/app.db").exists())

    def test_package_requires_deliberate_source(self):
        result = subprocess.run([sys.executable, "-I", str(self.root / "tools/deploy.py"),
                                 "package", "--output", str(self.root / "release")],
                                cwd=self.root, env=environment(), capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertFalse((self.root / "release").exists())

    def test_dangling_dotenv_is_rejected_before_configuration_import(self):
        try:
            (self.root / ".env").symlink_to(self.root / "missing-private-env")
        except OSError:
            self.skipTest("symlink privilege unavailable")
        result = self.probe()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["code"], "REPARSE_PATH")
        self.assertFalse((self.root / "data").exists())

    def test_candidate_resource_base_preserves_local_and_explicit_media_paths(self):
        # This subprocess imports only fixture code; it never loads a CUDA DLL.
        (self.root / "app/ai").mkdir()
        (self.root / "app/ai/__init__.py").touch()
        shutil.copyfile(ROOT / "app/ai/providers.py", self.root / "app/ai/providers.py")
        candidate = self.root / "candidate"
        shutil.copytree(self.root / "app", candidate / "app")
        local = self.root / "bin"
        local.mkdir()
        ffmpeg = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        ffprobe = "ffprobe.exe" if os.name == "nt" else "ffprobe"
        for name in (ffmpeg, ffprobe):
            (local / name).touch()
        (candidate / "app/media").mkdir()
        (candidate / "app/media/__init__.py").touch()
        shutil.copyfile(ROOT / "app/media/process_guard.py", candidate / "app/media/process_guard.py")
        helper = self.root / "resources.py"
        helper.write_text(
            "import json,sys,os\nfrom pathlib import Path\nfrom types import SimpleNamespace\n"
            "from unittest.mock import patch\n"
            "sys.path.insert(0,str(Path(__file__).parent))\n"
            "from tools.deployment_probe import configuration,check_media\n"
            "root=Path(sys.argv[1]); code=Path(sys.argv[2])\n"
            "settings,report=configuration(root,code)\n"
            "from app.config import resolve_ffmpeg\n"
            "from app.ai.providers import _candidate_dirs\n"
            "def media_run(arguments,**kwargs):\n"
            "    return SimpleNamespace(returncode=0,stdout=os.environ.get('FIXTURE_ENCODERS','libx264').encode())\n"
            "try:\n"
            "    with patch('app.media.process_guard.MediaProcessGuard.require'), "
            "patch('tools.deployment_probe.subprocess.run',side_effect=media_run):\n"
            "        health=check_media(settings)\n"
            "except RuntimeError as exc:\n"
            "    health=str(exc)\n"
            "print(json.dumps({'media':resolve_ffmpeg(),'cuda':_candidate_dirs(),"
            "'recording':report['paths']['recording_root'],'health':health}))\n", encoding="utf-8")
        def inspect(encoders="libx264"):
            result = subprocess.run([sys.executable, "-I", str(helper), str(self.root), str(candidate)],
                                    cwd=self.root, env={**environment(), "FIXTURE_ENCODERS": encoders},
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        result = inspect()
        self.assertEqual(result["media"], [str(local / ffmpeg), str(local / ffprobe)])
        self.assertEqual(result["health"], {"ffmpeg": "READY", "ffprobe": "READY",
                                           "libx264": "READY", "containment": "READY"})
        self.assertEqual(inspect("other-codecs")["health"], "LIBX264_MISSING")
        self.assertIn(str(self.root / "bin/cuda"), result["cuda"])
        self.assertNotIn(str(candidate / "bin/cuda"), result["cuda"])
        self.assertEqual(Path(result["recording"]), self.root / "data/recordings")
        explicit = self.root / "external-media"
        explicit.mkdir()
        for name in (ffmpeg, ffprobe):
            (explicit / name).touch()
        for value, expected in ((str(explicit / ffmpeg), str(explicit / ffmpeg)),
                                ("external-media/" + ffmpeg, str(Path("external-media") / ffmpeg))):
            (self.root / ".env").write_text("FFMPEG_PATH=" + value + "\n", encoding="utf-8")
            self.assertEqual(inspect()["media"][0], expected)

    def test_rescue_pointer_rejects_non_uuid_and_never_runs_outside_directory(self):
        recovery = self.root / "data/deployment/recovery"
        recovery.mkdir(parents=True)
        trap = self.root / "outside.py"
        trap.write_text("raise RuntimeError('OUTSIDE_RUNNER_EXECUTED')\n")
        for pointer in ({"version": 1, "path": "../outside"},
                        {"version": True, "path": "a" * 32},
                        {"version": 1, "path": "not-a-uuid"},
                        {"version": 1, "path": "a" * 32, "extra": 1}):
            with self.subTest(pointer=pointer):
                (recovery / "current.json").write_text(json.dumps(pointer))
                result = subprocess.run([sys.executable, "-I", str(self.root / "tools/deploy_bootstrap.py"),
                                         "--root", str(self.root), "recover"], cwd=self.root,
                                        env=environment(), capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 1)
                self.assertIn(b"RECOVERY_POINTER_INVALID", result.stderr)
                self.assertNotIn(b"OUTSIDE_RUNNER_EXECUTED", result.stdout + result.stderr)


class InstallationOrchestrationTests(unittest.TestCase):
    def setUp(self):
        isolated = patch.dict(os.environ, environment(), clear=True)
        isolated.start()
        self.addCleanup(isolated.stop)
        from tools import deploy, deployment_state as state
        self.deploy, self.state = deploy, state
        self.temp = tempfile.TemporaryDirectory(prefix="activation boundary ")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "installed"
        self.root.mkdir()
        names = (
            "app/__init__.py", "app/config.py", "app/operator_settings.py", "app/installation_guard.py",
            "app/ai/__init__.py", "app/ai/model_bundle.py", "app/ai/providers.py", "app/ai/scene_vocabulary.py",
            "app/media/__init__.py", "app/media/process_guard.py", "tools/deploy.py", "tools/deploy_bootstrap.py",
            "tools/deployment_state.py", "tools/deployment_probe.py", "tools/deployment_models.py",
            "tools/deploy_recover.py", "tools/install_runtime.py", "tools/server_launcher.py",
            "install.bat", "update.bat", "start_server.bat", "run_server_task.bat",
            "requirements/windows-cpu.lock", "requirements/windows-nvidia.lock")
        for name in names:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        (self.root / "tools/__init__.py").touch()
        (self.root / "main.py").write_text("raise RuntimeError('APP_MUST_NOT_START')\n")
        self.external = self.base / "private"
        self.external.mkdir()
        self.media = self.external / "recordings"
        self.media.mkdir()
        (self.media / "retained.mp4").write_bytes(b"never touch recording")
        self.database = self.external / "observations.db"
        self.bundle = self.base / "prepared"
        self.manifest = self.external / "models/live-models.json"
        self._published_bundle()
        (self.root / ".env.example").write_text(
            f"DATABASE_URL=sqlite:///{self.database.as_posix()}\n"
            f"AI_MODEL_MANIFEST={self.manifest.as_posix()}\n"
            f"RECORDING_ROOT={self.media.as_posix()}\nRECORDING_MIN_FREE_BYTES=0\n"
            "APP_HOST=0.0.0.0\nAPP_PORT=18837\n", encoding="utf-8")
        self.runtimes = []
        self.network = patch("tools.install_runtime.prepare_runtime", side_effect=self._runtime)
        real_probe = deploy.probe
        def fixture_probe(root, python, **kwargs):
            # Only the external media qualification is substituted here. The
            # settings subprocess, tiny native ONNX checks and all transactions
            # remain real; installed-bin resolution has its separate fixture.
            doctor = kwargs.pop("doctor", False)
            inference = kwargs.pop("inference", False)
            report = real_probe(root, python, **kwargs)
            if doctor:
                from tools.deployment_probe import check_models
                report["models"] = check_models(kwargs.get("manifest") or report["paths"]["manifest"],
                                                 "cpu", inference=inference)
                report["media"] = {"fixture": "EXTERNAL_MEDIA_NOT_QUALIFIED"}
            return report
        media_boundary = patch.object(deploy, "probe", side_effect=fixture_probe)
        media_boundary.start()
        self.addCleanup(media_boundary.stop)
        self.network.start()
        self.addCleanup(self.network.stop)
        self.quiet = redirect_stdout(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(lambda: self.quiet.__exit__(None, None, None))

    def _published_bundle(self):
        import importlib.util
        import onnx
        from onnx import helper, TensorProto
        specification = importlib.util.spec_from_file_location("activation_bundle_fixture", ROOT / "tests/test_model_bundle.py")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        fixture = module.BundleFixture(self.base / "build")
        # Keep real model contracts while making each live output depend on input,
        # so CPU execution survives ORT constant folding and creates Node events.
        for component in ("person", "face_detection", "face_recognition", "body"):
            inputs, outputs = fixture.specifications[component]
            types = {"float32": TensorProto.FLOAT, "int64": TensorProto.INT64}
            info = lambda item: helper.make_tensor_value_info(item["name"], types[item["dtype"]], item["shape"])
            nodes = [helper.make_node("ReduceMean", [inputs[0]["name"]], ["mean"], keepdims=0)]
            for index, output in enumerate(outputs):
                scalar = "mean"
                if output["dtype"] == "int64":
                    scalar = f"cast_{index}"
                    nodes.append(helper.make_node("Cast", ["mean"], [scalar], to=TensorProto.INT64))
                shape = [value if isinstance(value, int) else 1 for value in output["shape"]]
                shape_name = f"shape_{index}"
                nodes.append(helper.make_node("Constant", [], [shape_name],
                    value=helper.make_tensor(shape_name, TensorProto.INT64, [len(shape)], shape)))
                nodes.append(helper.make_node("Expand", [scalar, shape_name], [output["name"]]))
            graph = helper.make_graph(nodes, "activation-fixture", [info(v) for v in inputs], [info(v) for v in outputs])
            data = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=10).SerializeToString()
            fixture.asset(component).write_bytes(data)
            item = fixture.file(component)
            item["sha256"] = hashlib.sha256(data).hexdigest()
            if item["exporter_revision"].startswith("native:"):
                item["source_sha256"] = item["sha256"]
        fixture.save()
        (fixture.root / "notices").mkdir()
        notice = b"synthetic fixture notice"
        (fixture.root / "notices/LICENSE.txt").write_bytes(notice)
        (fixture.root / "build-report.json").write_text(json.dumps({
            "notices": {"LICENSE.txt": hashlib.sha256(notice).hexdigest()}}))
        from tools.prepare_models import publish_bundle
        publish_bundle(fixture.root, self.bundle, fixture.document, "fixture")

    def _runtime(self, root, source, profile):
        candidate = root / ".runtimes" / uuid.uuid4().hex
        subprocess.run([sys.executable, "-I", "-m", "venv", "--system-site-packages", "--without-pip", str(candidate)],
                       env=environment(), capture_output=True, check=True, timeout=20)
        python = candidate / "Scripts/python.exe"
        if os.name != "nt":
            python.parent.mkdir()
            shutil.copyfile(candidate / "bin/python", python)
        # Provisioning is the sole network replacement: reuse the host's already
        # installed test wheels, not its application/configuration tree. -I still
        # exercises real venv/site-package discovery in every settings child.
        import sysconfig
        site = candidate / ("Lib/site-packages" if os.name == "nt" else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")
        site.mkdir(parents=True, exist_ok=True)
        (site / "fixture-dependencies.pth").write_text(
            "\n".join(dict.fromkeys((sysconfig.get_path("purelib"), sysconfig.get_path("platlib")))) + "\n")
        self.runtimes.append(candidate)
        return python

    def _assert_no_stages(self):
        staging = self.root / "data/deployment/staging"
        self.assertEqual(list(staging.iterdir()) if staging.exists() else [], [])

    def test_generated_env_race_during_provisioning_preserves_operator_file_and_cleans_candidate(self):
        original = self._runtime
        def provision(*args):
            python = original(*args)
            (self.root / ".env").write_text("TELEGRAM_BOT_TOKEN=OPERATOR-SECRET\nAPP_PORT=18838\n")
            return python
        with patch("tools.install_runtime.prepare_runtime", side_effect=provision):
            with self.assertRaisesRegex(self.state.DeploymentError, "CONFIGURATION_CHANGED_RETRY"):
                self.deploy.apply_update(self.root, bundle=self.bundle, initial=True, from_source=True)
        self.assertEqual((self.root / ".env").read_text(), "TELEGRAM_BOT_TOKEN=OPERATOR-SECRET\nAPP_PORT=18838\n")
        self.assertFalse(self.database.exists())
        self.assertFalse((self.root / "data/deployment/runtime.json").exists())
        self.assertTrue(all(not path.exists() for path in self.runtimes))
        self.assertEqual((self.media / "retained.mp4").read_bytes(), b"never touch recording")
        self._assert_no_stages()

    def test_packaged_fresh_install_rejects_tampering_instead_of_repackaging(self):
        release = self.base / "release"
        self.state.package_release(self.root, release)
        shutil.rmtree(self.root)
        shutil.move(release, self.root)
        (self.root / "app/config.py").write_text("raise RuntimeError('tampered')\n")
        with self.assertRaisesRegex(self.state.DeploymentError, "RELEASE_HASH_MISMATCH"):
            self.deploy.apply_update(self.root, bundle=self.bundle, initial=True)
        self.assertEqual(self.runtimes, [])
        self.assertFalse(self.database.exists())

    def test_model_update_rejects_runtime_selection_race_without_changing_manifest_or_db(self):
        # No dependency/network provisioning is needed for this transaction.
        (self.root / ".env").write_text((self.root / ".env.example").read_text() + "\nAI_DEVICE=cpu\n")
        shutil.copytree(self.bundle, self.external / "models")
        shutil.copyfile(self.external / "models/manifest.json", self.manifest)
        with closing(sqlite3.connect(self.database)) as database, database:
            database.execute("create table observations (value text)")
            database.execute("insert into observations values ('retained')")
        first = self._runtime(self.root, self.root, "cpu")
        second = self._runtime(self.root, self.root, "cpu")
        selector = self.root / "data/deployment/runtime.json"
        self.state.atomic_json(selector, {"version": 1, "profile": "cpu",
            "python": first.relative_to(self.root).as_posix()})
        original = self.deploy.stage_bundle
        def race(*args):
            staged = original(*args)
            self.state.atomic_json(selector, {"version": 1, "profile": "cpu",
                "python": second.relative_to(self.root).as_posix()})
            return staged
        manifest = self.manifest
        before = manifest.read_bytes()
        with patch.object(self.deploy, "stage_bundle", side_effect=race):
            with self.assertRaisesRegex(self.state.DeploymentError, "CONFIGURATION_CHANGED_RETRY"):
                self.deploy.update_models(self.root, self.bundle, "cpu")
        self.assertEqual(manifest.read_bytes(), before)
        with closing(sqlite3.connect(self.database)) as database:
            self.assertEqual(database.execute("select value from observations").fetchall(), [("retained",)])
        self.assertTrue(first.is_file())
        self.assertTrue(second.is_file())
        self._assert_no_stages()



    def test_successful_isolated_install_can_run_its_next_updater_and_settings_probe(self):
        from app.installation_guard import installation_lock
        activate = self.state.activate
        def start_server_after_activation(*args, **kwargs):
            backup = activate(*args, **kwargs)
            ownership = installation_lock(self.root, "server")
            ownership.__enter__()
            self.addCleanup(lambda: ownership.__exit__(None, None, None))
            return backup
        # A next server may start as soon as activate releases maintenance.
        # That must not prevent removal of this completed transaction's .env.
        with patch.object(self.state, "activate", side_effect=start_server_after_activation):
            backup = self.deploy.apply_update(self.root, bundle=self.bundle, initial=True, from_source=True)
        python = self.runtimes[0] / "Scripts/python.exe"
        self.assertEqual(self.state.read_json(self.root / "data/deployment/runtime.json")["python"],
                         python.relative_to(self.root).as_posix())
        self.assertTrue(self.manifest.is_file())
        self.assertTrue(self.state.backup_directory(self.root, backup).is_dir())
        self.assertIn("APP_HOST=127.0.0.1", (self.root / ".env").read_text())
        self.assertFalse(self.database.exists())
        self.assertEqual((self.media / "retained.mp4").read_bytes(), b"never touch recording")
        self._assert_no_stages()
        for arguments in (
                ["tools/deploy.py", "--help"],
                ["tools/deploy_bootstrap.py", "--root", str(self.root), "--help"],
                ["tools/deployment_probe.py", "settings", "--root", str(self.root)]):
            result = subprocess.run([str(python), "-I", *[str(self.root / arguments[0]), *arguments[1:]]],
                                    cwd=self.root, env=environment(), capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn(b"APP_MUST_NOT_START", result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(Path(report["paths"]["manifest"]), self.manifest)
        self.assertEqual(Path(report["paths"]["database"]), self.database)
        self.assertEqual(Path(report["paths"]["recording_root"]), self.media)
        pointer = self.state.read_json(self.root / "data/deployment/recovery/current.json")
        runner = self.root / "data/deployment/recovery" / pointer["path"]
        self.assertTrue((runner / "tools/deployment_probe.py").is_file())
        self.assertTrue((runner / "tools/deploy_recover.py").is_file())
        self.assertFalse(self.database.exists())

    def test_incomplete_published_release_does_not_provision_or_change_installation(self):
        for helper in ("tools/deployment_models.py", "tools/deploy_bootstrap.py", "app/__init__.py"):
            with self.subTest(helper=helper):
                release = self.base / ("release-" + Path(helper).stem)
                self.state.package_release(self.root, release)
                (release / helper).unlink()
                document = self.state.read_json(release / "release.json")
                del document["files"][helper]
                self.state.atomic_json(release / "release.json", document)
                with self.assertRaisesRegex(self.state.DeploymentError, "RELEASE_INCOMPLETE"):
                    self.deploy.apply_update(self.root, source=release)
        self.assertEqual(self.runtimes, [])
        self.assertFalse(self.database.exists())
        self._assert_no_stages()

    def test_code_only_update_refuses_tampered_installed_notice_and_keeps_selected_runtime(self):
        self.deploy.apply_update(self.root, bundle=self.bundle, initial=True, from_source=True)
        selected = self.state.read_json(self.root / "data/deployment/runtime.json")
        release = self.base / "next-release"
        self.state.package_release(self.root, release)
        notice = self.manifest.parent / "generations/fixture/notices/LICENSE.txt"
        notice.write_bytes(b"changed after installation")
        with self.assertRaisesRegex(RuntimeError, "BUNDLE_HASH_MISMATCH"):
            self.deploy.apply_update(self.root, source=release)
        self.assertEqual(self.state.read_json(self.root / "data/deployment/runtime.json"), selected)
        self.assertTrue(self.runtimes[0].is_dir())
        self.assertFalse(self.runtimes[1].exists())
        self.assertEqual(notice.read_bytes(), b"changed after installation")
        self.assertFalse(self.database.exists())
        self._assert_no_stages()

    def test_failure_after_marker_retains_runtime_stage_and_full_backup_for_recovery(self):
        with patch.object(self.deploy, "publish_assets", side_effect=OSError("fixture copy failure")):
            with self.assertRaises(OSError):
                self.deploy.apply_update(self.root, bundle=self.bundle, initial=True, from_source=True)
        pending = self.state.read_json(self.root / "data/deployment/pending.json")
        self.assertTrue(self.state.backup_directory(self.root, pending["backup"]).is_dir())
        self.assertTrue(self.runtimes[0].is_dir())
        self.assertTrue(any((self.root / "data/deployment/staging").iterdir()))
        self.assertFalse(self.database.exists())
        self.assertEqual((self.media / "retained.mp4").read_bytes(), b"never touch recording")

    def test_runtime_failure_code_is_forwarded_without_secret_exception_details(self):
        from tools.install_runtime import RuntimePreparationError
        for failure, expected in ((RuntimePreparationError("runtime_install_failed"), "runtime_install_failed"),
                                  (RuntimePreparationError("SECRET-RAW-DETAIL"), "RUNTIME_PREPARATION_FAILED")):
            with self.subTest(expected=expected):
                output = io.StringIO()
                with patch.object(self.deploy, "apply_update", side_effect=failure), redirect_stderr(output):
                    status = self.deploy.main(["--root", str(self.root), "install", "--bundle", str(self.bundle)])
                self.assertEqual(status, 1)
                self.assertIn(expected, output.getvalue())
                self.assertNotIn("SECRET", output.getvalue())


    def test_source_install_rejects_recording_overlap_before_packaging(self):
        recording = self.root / "static/recordings"
        recording.mkdir(parents=True)
        (recording / "retained.mp4").write_bytes(b"private recording")
        (self.root / ".env").write_text((self.root / ".env.example").read_text()
            + "\nRECORDING_ROOT=" + recording.as_posix() + "\n")
        with self.assertRaisesRegex(self.state.DeploymentError, "RECORDING_PATH_OVERLAP"):
            self.deploy.apply_update(self.root, bundle=self.bundle, initial=True, from_source=True)
        self.assertEqual((recording / "retained.mp4").read_bytes(), b"private recording")
        self.assertFalse(self.database.exists())
        self.assertTrue(all(not path.exists() for path in self.runtimes))
        self._assert_no_stages()

    def test_copied_rescue_settings_restore_does_not_require_valid_current_configuration(self):
        self.deploy.apply_update(self.root, bundle=self.bundle, initial=True, from_source=True)
        report = self.deploy.probe(self.root, self.runtimes[0] / "Scripts/python.exe")
        with closing(sqlite3.connect(self.database)) as database, database:
            database.execute("create table observations (value text)")
            database.execute("insert into observations values ('retained')")
        backup = self.state.create_backup(self.root, self.deploy.paths_from(report))
        expected = (self.root / ".env").read_bytes()
        (self.root / ".env").write_text("APP_PORT=SECRET-INVALID\n")
        (self.root / "tools/deploy.py").unlink()
        bootstrap = self.root / "tools/deploy_bootstrap.py"
        rollback = subprocess.run([sys.executable, "-I", str(bootstrap), "--root", str(self.root),
                                   "rollback", backup, "--restore-data"], cwd=self.root,
                                  env=environment(), capture_output=True, timeout=20)
        self.assertEqual(rollback.returncode, 1)
        self.assertIn(b"CURRENT_CONFIGURATION_UNAVAILABLE", rollback.stderr)
        self.assertNotIn(b"SECRET", rollback.stdout + rollback.stderr)
        self.assertEqual((self.root / ".env").read_text(), "APP_PORT=SECRET-INVALID\n")
        restored = subprocess.run([sys.executable, "-I", str(bootstrap), "--root", str(self.root),
                                  "restore-settings", backup], cwd=self.root,
                                 env=environment(), capture_output=True, timeout=20)
        self.assertEqual(restored.returncode, 0, restored.stdout + restored.stderr)
        self.assertEqual((self.root / ".env").read_bytes(), expected)
        with closing(sqlite3.connect(self.database)) as database:
            self.assertEqual(database.execute("select value from observations").fetchall(), [("retained",)])
        self.assertFalse((self.root / "tools/deploy.py").exists())


    def test_missing_inventory_requires_explicit_source_install_before_provisioning(self):
        with self.assertRaisesRegex(self.state.DeploymentError, "RELEASE_INVENTORY_REQUIRED"):
            self.deploy.apply_update(self.root, bundle=self.bundle, initial=True)
        result = subprocess.run([sys.executable, "-I", str(self.root / "tools/deploy_bootstrap.py"),
                                 "--root", str(self.root), "install", "--bundle", str(self.bundle)],
                                cwd=self.root, env=environment(), capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(b"RELEASE_INVENTORY_REQUIRED", result.stderr)
        self.assertEqual(self.runtimes, [])
        self.assertFalse((self.root / ".env").exists())
        self.assertFalse((self.root / "data").exists())
        self.assertFalse(self.database.exists())
        self.assertEqual((self.media / "retained.mp4").read_bytes(), b"never touch recording")

    def test_busy_server_refusal_cleans_only_new_runtime_and_staged_secrets(self):
        from app.installation_guard import installation_lock, InstallationBusy
        old = self.root / ".venv/Scripts/python.exe"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"retained legacy runtime")
        with installation_lock(self.root, "server"):
            with self.assertRaises(InstallationBusy):
                self.deploy.apply_update(self.root, bundle=self.bundle, initial=True, from_source=True)
            self.assertTrue(self.runtimes)
            self.assertTrue(all(not path.exists() for path in self.runtimes))
            self._assert_no_stages()
            self.assertEqual(old.read_bytes(), b"retained legacy runtime")
            self.assertFalse((self.root / ".env").exists())
            self.assertFalse((self.root / "data/deployment/pending.json").exists())
        self.assertFalse(self.database.exists())
        self.assertEqual((self.media / "retained.mp4").read_bytes(), b"never touch recording")


if __name__ == "__main__":
    unittest.main()
