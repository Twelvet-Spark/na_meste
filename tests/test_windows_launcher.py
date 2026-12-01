import json
import os
import shutil
import subprocess
import tempfile
import unittest
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == 'nt', 'Windows command scripts')
class WindowsLauncherTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix='na meste ')))
        for name in ('start_server.bat', 'run_server_task.bat', 'project_python.cmd'):
            if (ROOT / name).exists():
                shutil.copyfile(ROOT / name, self.root / name)
        (self.root / 'main.py').write_text(
            'import json, sys\nprint(json.dumps([sys.executable, sys.argv[1:]]))\n', encoding='ascii',
        )

    def environment(self, name):
        path = self.root / name
        venv.EnvBuilder(with_pip=False).create(path)
        return path

    def run_batch(self, script, *args):
        return subprocess.run(
            ['cmd.exe', '/d', '/c', script, *args], cwd=self.root,
            stdin=subprocess.DEVNULL, capture_output=True, timeout=3, check=False,
        )

    def assert_starts_with(self, directory):
        result = self.run_batch('start_server.bat')
        self.assertEqual(result.returncode, 0, result.stderr)
        executable, args = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(Path(executable), directory / 'Scripts' / 'python.exe')
        self.assertEqual(args, [])

    def test_two_starts_reuse_dot_venv_without_recreating_it(self):
        env = self.environment('.venv')
        cfg = env / 'pyvenv.cfg'
        cfg.write_bytes(cfg.read_bytes() + b'\n# operator marker\n')
        saved = cfg.read_bytes()
        self.assert_starts_with(env)
        self.assert_starts_with(env)
        self.assertEqual(cfg.read_bytes(), saved)
        self.assertFalse((self.root / 'venv').exists())

    def test_legacy_venv_keeps_priority_when_both_exist(self):
        env = self.environment('venv')
        self.environment('.venv')
        self.assert_starts_with(env)

    def test_without_environment_both_launchers_exit_without_writing_files(self):
        before = set(self.root.iterdir())
        for script in ('start_server.bat', 'run_server_task.bat'):
            with self.subTest(script=script):
                result = self.run_batch(script)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'README', result.stderr)
        self.assertEqual(set(self.root.iterdir()), before)

    def test_probe_is_a_separate_command_and_propagates_its_exit_code(self):
        env = self.environment('venv')
        module = self.root / 'app' / 'ai' / 'face_probe.py'
        module.parent.mkdir(parents=True)
        module.write_text(
            'import json, sys\nprint(json.dumps([sys.executable, sys.argv[1:]]))\nsys.exit(2)\n',
            encoding='ascii',
        )
        result = self.run_batch('start_server.bat', 'probe', 'bad ID')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads(result.stdout), [str(env / 'Scripts' / 'python.exe'), ['bad ID']])
        for args in (('unknown',), ('probe', '1', '2'), ('probe',)):
            with self.subTest(args=args):
                invalid = self.run_batch('start_server.bat', *args)
                self.assertEqual(invalid.returncode, 2)
                self.assertFalse(invalid.stdout)

    def test_explicit_empty_command_never_starts_the_server(self):
        self.environment('venv')
        result = subprocess.run(
            'cmd.exe /d /c start_server.bat "" probe 3', cwd=self.root,
            stdin=subprocess.DEVNULL, capture_output=True, timeout=3, check=False,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertFalse(result.stdout)
