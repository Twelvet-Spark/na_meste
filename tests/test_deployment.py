"""Offline deployment transactions on temporary files and real SQLite only."""
from contextlib import ExitStack, closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools import deployment_state as state


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="na meste & update ")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "installed"
        self.root.mkdir()
        self.put("main.py", "print('old')\n")
        self.put("app/obsolete.py", "OLD = True\n")
        self.put(".env", "SECRET=do-not-print\n")
        self.put("data/operator-settings.json", '{"version":1,"values":{}}')
        self.db = self.root / "data/app.db"
        with self.connection(self.db) as db:
            db.execute("create table observations (name text)")
            db.execute("insert into observations values ('before')")
        self.paths = {"database": self.db, "dotenv": self.root / ".env",
                      "operator": self.root / "data/operator-settings.json",
                      "manifest": self.root / "models/store-v1/manifest.json",
                      "topology": None, "recording_root": self.root / "data/recordings"}

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    @contextmanager
    def connection(self, path):
        with closing(sqlite3.connect(path)) as db, db:
            yield db

    @contextmanager
    def metadata_alias(self, alias, target, *, identity_available=True, device=None, drive_type=None):
        original_stat, original_lstat, original_resolve = Path.stat, os.lstat, Path.resolve
        def aliased_stat(path, *args, **kwargs):
            path = Path(path)
            if not path.is_relative_to(alias):
                return original_stat(path, *args, **kwargs)
            metadata = original_stat(target / path.relative_to(alias), *args, **kwargs)
            if not identity_available or device is not None:
                fields = list(metadata)
                if not identity_available:
                    fields[1] = 0
                if device is not None:
                    fields[2] = device
                return os.stat_result(fields)
            return metadata
        def aliased_lstat(path, *args, **kwargs):
            path = Path(path)
            if path.is_relative_to(alias):
                path = target / path.relative_to(alias)
            return original_lstat(path, *args, **kwargs)
        def aliased_resolve(path, *args, **kwargs):
            path = Path(path)
            return path if path.is_relative_to(alias) else original_resolve(path, *args, **kwargs)
        with ExitStack() as stack:
            stack.enter_context(patch.object(Path, "stat", new=aliased_stat))
            stack.enter_context(patch.object(os, "lstat", new=aliased_lstat))
            stack.enter_context(patch.object(Path, "resolve", new=aliased_resolve))
            if drive_type is not None:
                native = state.ctypes.windll.kernel32.GetDriveTypeW
                native.argtypes, native.restype = [state.ctypes.c_wchar_p], state.ctypes.c_uint
                def aliased_drive_type(root):
                    return drive_type if Path(root) == Path(alias.anchor) else native(root)
                stack.enter_context(patch.object(state.ctypes.windll.kernel32, "GetDriveTypeW",
                                                side_effect=aliased_drive_type))
            yield

    def rows(self):
        with self.connection(self.db) as db:
            return db.execute("select name from observations order by rowid").fetchall()

    def release(self):
        source = self.base / "source"
        source.mkdir()
        (source / "main.py").write_text("print('new')\n")
        (source / "data").mkdir()
        (source / "data/private.db").write_bytes(b"private")
        (source / ".env").write_text("SECRET=never-package")
        output = self.base / "release"
        state.package_release(source, output)
        return output

    def test_package_excludes_private_state_and_detects_corruption(self):
        release = self.release()
        self.assertEqual(set(state.validate_release(release)), {"main.py"})
        self.assertFalse((release / "data").exists())
        self.assertFalse((release / ".env").exists())
        (release / "main.py").write_text("tampered")
        with self.assertRaisesRegex(state.DeploymentError, "RELEASE_HASH"):
            state.validate_release(release)

    def test_release_rejects_undeclared_media_without_reading_its_content(self):
        release = self.release()
        media = release / "static/recordings/clip.mp4"
        media.parent.mkdir(parents=True)
        media.write_bytes(b"private-media")
        original = state.digest
        def forbid_media_read(path):
            if Path(path) == media:
                self.fail("undeclared recording content was read")
            return original(path)
        with patch.object(state, "digest", side_effect=forbid_media_read):
            with self.assertRaisesRegex(state.DeploymentError, "RELEASE_UNDECLARED_FILES"):
                state.validate_release(release)
        self.assertEqual(media.read_bytes(), b"private-media")
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
        self.assertEqual(self.rows(), [("before",)])

    def test_release_rejects_windows_escapes_and_case_collisions(self):
        release = self.release()
        main_hash = hashlib.sha256((release / "main.py").read_bytes()).hexdigest()
        for name in ("../escape", "app/../data/app.db", "app/x:stream", "C:/x", "app/CON.py", "app/x. ", "app\\x.py", ".env"):
            with self.subTest(name=name):
                (release / "release.json").write_text(json.dumps({
                    "version": 1, "files": {"main.py": main_hash, name: "a" * 64}}))
                with self.assertRaisesRegex(state.DeploymentError, "UNSAFE_PATH|RELEASE_PATH_NOT_ALLOWED"):
                    state.validate_release(release)
        (release / "app").mkdir()
        (release / "app/worker.py").write_text("worker")
        worker_hash = hashlib.sha256(b"worker").hexdigest()
        (release / "release.json").write_text(json.dumps({
            "version": 1, "files": {"main.py": main_hash, "app/worker.py": worker_hash,
                                   "app/Worker.py": worker_hash}}))
        with self.assertRaisesRegex(state.DeploymentError, "RELEASE_INVALID"):
            state.validate_release(release)
        self.assertEqual(self.rows(), [("before",)])

    def test_wal_backup_contains_committed_rows_without_touching_schema(self):
        writer = sqlite3.connect(self.db)
        self.addCleanup(writer.close)
        writer.execute("pragma journal_mode=WAL")
        writer.execute("insert into observations values ('in-wal')")
        writer.commit()
        backup = state.create_backup(self.root, self.paths)
        document = state.read_backup(self.root, backup)
        entry = next(e for e in document["entries"] if e["kind"] == "sqlite")
        with self.connection(state.backup_directory(self.root, backup) / entry["file"]) as saved:
            self.assertEqual(saved.execute("select name from observations order by rowid").fetchall(), [("before",), ("in-wal",)])
            self.assertEqual(saved.execute("pragma integrity_check").fetchone(), ("ok",))

    def test_activate_and_rollback_preserve_post_update_history_first(self):
        release = self.release()
        runtime = self.put(".runtimes/new/Scripts/python.exe", "runtime")
        backup = state.activate(self.root, release, runtime, "cpu", self.paths)
        self.assertEqual((self.root / "main.py").read_text(), "print('new')\n")
        self.assertFalse((self.root / "app/obsolete.py").exists())
        self.assertEqual((self.root / ".env").read_text(), "SECRET=do-not-print\n")
        self.assertFalse((self.root / "data/deployment/pending.json").exists())
        with self.connection(self.db) as db:
            db.execute("insert into observations values ('after')")
        preserved = state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertEqual(self.rows(), [("before",)])
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
        self.assertTrue((self.root / "app/obsolete.py").exists())
        self.assertFalse((self.root / "data/deployment/runtime.json").exists())
        document = state.read_backup(self.root, preserved)
        entry = next(e for e in document["entries"] if e["kind"] == "sqlite")
        with self.connection(state.backup_directory(self.root, preserved) / entry["file"]) as saved:
            self.assertEqual(saved.execute("select name from observations order by rowid").fetchall(), [("before",), ("after",)])

    def test_interrupted_activation_blocks_start_and_is_recoverable(self):
        from app.installation_guard import installation_lock, InstallationRecoveryRequired
        release = self.release()
        runtime = self.put(".runtimes/new/Scripts/python.exe", "runtime")
        original = state.atomic_copy
        def fail_on_main(source, target):
            if target == self.root / "main.py":
                raise OSError("simulated disk failure")
            return original(source, target)
        with patch.object(state, "atomic_copy", side_effect=fail_on_main):
            with self.assertRaises(OSError):
                state.activate(self.root, release, runtime, "cpu", self.paths)
        with self.assertRaises(InstallationRecoveryRequired):
            with installation_lock(self.root):
                self.fail("server admitted incomplete update")
        state.recover(self.root)
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_model_only_update_backs_up_database_and_previous_manifest(self):
        old = self.put("models/store-v1/manifest.json", '{"generation":"old"}')
        new = self.base / "prepared.json"
        new.write_text('{"generation":"new"}')
        backup = state.activate(self.root, None, None, None, self.paths, manifest_source=new)
        self.assertEqual(json.loads(old.read_text())["generation"], "new")
        with self.connection(self.db) as db:
            db.execute("update observations set name='reencoded-gallery'")
        state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertEqual(json.loads(old.read_text())["generation"], "old")
        self.assertEqual(self.rows(), [("before",)])

    def test_external_paths_and_corrupt_settings_restore_without_loading_config(self):
        external = self.base / "outside"
        external.mkdir()
        external_db = external / "attendance.db"
        self.db.replace(external_db)
        self.db = external_db
        self.paths["database"] = external_db
        operator = external / "settings.json"
        operator.write_text('{"valid":true}')
        self.paths["operator"] = operator
        backup = state.create_backup(self.root, self.paths)
        operator.write_text('{BROKEN SECRET=do-not-print')
        preserved = state.restore_settings(self.root, backup)
        self.assertEqual(operator.read_text(), '{"valid":true}')
        self.assertEqual(self.rows(), [("before",)])
        self.assertIsInstance(preserved, str)

    def test_corrupt_backup_is_rejected_before_any_replacement(self):
        backup = state.create_backup(self.root, self.paths)
        document = state.read_backup(self.root, backup)
        entry = next(e for e in document["entries"] if e["role"] == "dotenv")
        (state.backup_directory(self.root, backup) / entry["file"]).write_text("tampered")
        before = (self.root / "main.py").read_bytes()
        with self.assertRaisesRegex(state.DeploymentError, "BACKUP_HASH"):
            state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertEqual((self.root / "main.py").read_bytes(), before)
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_live_server_and_watcher_each_block_update(self):
        from app.installation_guard import installation_lock, InstallationBusy
        release = self.release()
        for role in ("server", "watcher"):
            with self.subTest(role=role), installation_lock(self.root, role):
                with self.assertRaises(InstallationBusy):
                    state.activate(self.root, release, None, None, self.paths)
                self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")

    def test_existing_pending_update_cannot_be_overwritten(self):
        pending = self.put("data/deployment/pending.json", '{"version":1,"backup":"' + 'a' * 32 + '"}')
        before = pending.read_bytes()
        with self.assertRaisesRegex(state.DeploymentError, "RECOVERY_REQUIRED"):
            state.activate(self.root, self.release(), None, None, self.paths)
        self.assertEqual(pending.read_bytes(), before)

    def test_rescue_runner_recovers_even_when_product_entrypoints_are_missing(self):
        import subprocess
        release = self.release()
        def interrupted():
            raise OSError("power loss before replacement")
        with self.assertRaises(OSError):
            state.activate(self.root, release, None, None, self.paths, prepare_assets=interrupted)
        pointer = json.loads((self.root / "data/deployment/recovery/current.json").read_text())
        runner = self.root / "data/deployment/recovery" / pointer["path"] / "tools/deploy_recover.py"
        self.assertTrue(runner.is_file())
        (self.root / "main.py").unlink()
        self.assertFalse((self.root / "main.py").exists())
        result = subprocess.run([sys.executable, str(runner), "--root", str(self.root), "recover"],
                                capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_settings_restore_does_not_read_or_replace_damaged_live_database(self):
        backup = state.create_backup(self.root, self.paths)
        self.db.write_bytes(b"damaged-database-retained-for-repair")
        self.put("data/operator-settings.json", "{broken")
        saved = state.restore_settings(self.root, backup)
        self.assertEqual(self.db.read_bytes(), b"damaged-database-retained-for-repair")
        self.assertEqual(json.loads((self.root / "data/operator-settings.json").read_text()), {"version": 1, "values": {}})
        with self.assertRaisesRegex(state.DeploymentError, "SETTINGS_BACKUP_CANNOT"):
            state.restore_backup(self.root, saved, current_paths=self.paths)

    def test_rollback_of_first_install_archives_new_database_before_removing_it(self):
        self.db.unlink()
        backup = state.create_backup(self.root, self.paths)
        with self.connection(self.db) as db:
            db.execute("pragma journal_mode=WAL")
            db.execute("create table new_observations (value text)")
            db.execute("insert into new_observations values ('retain-me')")
        preserved = state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertFalse(self.db.exists())
        document = state.read_backup(self.root, preserved)
        entry = next(e for e in document["entries"] if e["role"] == "database")
        with self.connection(state.backup_directory(self.root, preserved) / entry["file"]) as saved:
            self.assertEqual(saved.execute("select value from new_observations").fetchall(), [("retain-me",)])

    def test_preflight_failure_never_creates_pending_or_changes_active_files(self):
        def refused():
            raise state.DeploymentError("REQUESTED_PROVIDER_NOT_EXECUTED")
        with self.assertRaisesRegex(state.DeploymentError, "REQUESTED_PROVIDER_NOT_EXECUTED"):
            state.activate(self.root, self.release(), None, None, self.paths, precommit=refused)
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_recording_overlap_is_rejected_before_inventory_and_media_is_retained(self):
        media = self.put("static/recordings/clip.mp4", "irreplaceable-media")
        paths = dict(self.paths, recording_root=media.parent)
        with self.assertRaisesRegex(state.DeploymentError, "RECORDING_PATH_OVERLAP"):
            state.create_backup(self.root, paths)
        with self.assertRaisesRegex(state.DeploymentError, "RECORDING_PATH_OVERLAP"):
            state.activate(self.root, self.release(), None, None, paths)
        self.assertEqual(media.read_text(), "irreplaceable-media")
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_recording_subtree_is_metadata_not_a_copied_file(self):
        clip = self.put("data/recordings/day/clip.mp4", "private-video")
        backup = state.create_backup(self.root, self.paths)
        document = state.read_backup(self.root, backup)
        self.assertEqual(document["recording_roots"], [str(clip.parent.parent)])
        self.assertNotIn(str(clip.parent.parent), [e["target"] for e in document["entries"]])
        clip.write_text("new-video")
        state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertEqual(clip.read_text(), "new-video")

    def test_current_recording_overlap_blocks_rollback_before_pruning(self):
        backup = state.create_backup(self.root, self.paths)
        clip = self.put("static/recordings/clip.mp4", "retain")
        with self.assertRaisesRegex(state.DeploymentError, "RECORDING_PATH_OVERLAP"):
            state.restore_backup(self.root, backup,
                                 current_paths=dict(self.paths, recording_root=clip.parent))
        self.assertEqual(clip.read_text(), "retain")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_case_only_code_rename_survives_activation_and_rollback(self):
        self.put("app/worker.py", "OLD_WORKER = True\n")
        release = self.release()
        (release / "app").mkdir()
        (release / "app/Worker.py").write_bytes(b"NEW_WORKER = True\n")
        files = json.loads((release / "release.json").read_text())["files"]
        files["app/Worker.py"] = hashlib.sha256(b"NEW_WORKER = True\n").hexdigest()
        (release / "release.json").write_text(json.dumps({"version": 1, "files": files}))
        backup = state.activate(self.root, release, None, None, self.paths)
        self.assertEqual((self.root / "app/Worker.py").read_text(), "NEW_WORKER = True\n")
        self.assertEqual([p.name for p in (self.root / "app").iterdir()], ["Worker.py"])
        state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertEqual((self.root / "app/worker.py").read_text(), "OLD_WORKER = True\n")
        self.assertIn("worker.py", [p.name for p in (self.root / "app").iterdir()])

    def test_rollback_preserves_current_and_historical_database_and_settings_targets(self):
        historical = state.create_backup(self.root, self.paths)
        current_db = self.root / "data/current.db"
        with self.connection(current_db) as db:
            db.execute("create table observations (name text)")
            db.execute("insert into observations values ('current-B')")
        current_settings = self.put("data/current-settings.json", '{"state":"B"}')
        with self.connection(self.db) as db:
            db.execute("insert into observations values ('historical-A-new')")
        self.put("data/operator-settings.json", '{"state":"A-new"}')
        current_paths = dict(self.paths, database=current_db, operator=current_settings)
        preserved = state.restore_backup(self.root, historical, current_paths=current_paths)
        self.assertEqual(self.rows(), [("before",)])
        with self.connection(current_db) as db:
            self.assertEqual(db.execute("select name from observations").fetchall(), [("current-B",)])
        document = state.read_backup(self.root, preserved)
        databases = {e["target"]: e for e in document["entries"] if e["role"] == "database"}
        self.assertEqual(set(databases), {str(self.db), str(current_db)})
        expected = {str(self.db): [("before",), ("historical-A-new",)],
                    str(current_db): [("current-B",)]}
        for target, entry in databases.items():
            with self.connection(state.backup_directory(self.root, preserved) / entry["file"]) as db:
                self.assertEqual(db.execute("select name from observations order by rowid").fetchall(),
                                 expected[target])
        settings = {e["target"]: e for e in document["entries"] if e["role"] == "operator"}
        self.assertEqual(set(settings), {str(self.root / "data/operator-settings.json"), str(current_settings)})
        for target, value in ((str(current_settings), '{"state":"B"}'),
                              (str(self.root / "data/operator-settings.json"), '{"state":"A-new"}')):
            self.assertEqual((state.backup_directory(self.root, preserved) / settings[target]["file"]).read_text(), value)

    def test_current_paths_callable_runs_under_maintenance_and_invalid_paths_do_not_mutate(self):
        from app.installation_guard import installation_lock, InstallationBusy
        backup = state.create_backup(self.root, self.paths)
        self.put("main.py", "current")
        def current():
            with self.assertRaises(InstallationBusy):
                with installation_lock(self.root, "server"):
                    self.fail("current settings resolved without maintenance exclusion")
            return self.paths
        preserved = state.restore_backup(self.root, backup, current_paths=current)
        document = state.read_backup(self.root, preserved)
        self.assertEqual(len([e for e in document["entries"] if e["role"] == "database"]), 1)
        self.put("main.py", "do-not-replace")
        for invalid in (None, {}, {"database": None}):
            with self.subTest(invalid=invalid), self.assertRaises(state.DeploymentError):
                state.restore_backup(self.root, backup, current_paths=lambda: invalid)
            self.assertEqual((self.root / "main.py").read_text(), "do-not-replace")
            self.assertEqual(self.rows(), [("before",)])
            self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_interrupted_rollback_reuses_original_preservation_after_database_restore(self):
        backup = state.create_backup(self.root, self.paths)
        with self.connection(self.db) as db:
            db.execute("insert into observations values ('post-update')")
        self.put("data/operator-settings.json", '{"post":true}')
        original = state.atomic_copy
        def interrupted(source, target):
            if target == self.root / "data/operator-settings.json":
                raise OSError("power loss after DB restore")
            return original(source, target)
        with patch.object(state, "atomic_copy", side_effect=interrupted):
            with self.assertRaises(OSError):
                state.restore_backup(self.root, backup, current_paths=self.paths)
        pending = json.loads((self.root / "data/deployment/pending.json").read_text())
        preserved = pending["preserved"]
        self.assertEqual(self.rows(), [("before",)])
        before = set((self.root / "data/deployment/backups").iterdir())
        self.assertEqual(state.recover(self.root), preserved)
        self.assertEqual(set((self.root / "data/deployment/backups").iterdir()), before)
        entry = next(e for e in state.read_backup(self.root, preserved)["entries"] if e["role"] == "database")
        with self.connection(state.backup_directory(self.root, preserved) / entry["file"]) as db:
            self.assertEqual(db.execute("select name from observations order by rowid").fetchall(),
                             [("before",), ("post-update",)])

    def test_activation_recovery_restores_preupdate_without_snapshotting_partial_state(self):
        def interrupted():
            self.put("main.py", "partially-updated")
            self.db.write_bytes(b"partial-database")
            raise OSError("power loss")
        with self.assertRaises(OSError):
            state.activate(self.root, self.release(), None, None, self.paths,
                           prepare_assets=interrupted)
        pending = json.loads((self.root / "data/deployment/pending.json").read_text())
        # A partially written DB need not be readable: only pre-update state is used.
        self.db.unlink()
        before = set((self.root / "data/deployment/backups").iterdir())
        self.assertEqual(state.recover(self.root), pending["backup"])
        self.assertEqual(set((self.root / "data/deployment/backups").iterdir()), before)
        self.assertEqual(self.rows(), [("before",)])
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")

    def test_rescue_publication_is_complete_versioned_and_preserves_previous_runner(self):
        backup = state.create_backup(self.root, self.paths)
        state.restore_backup(self.root, backup, current_paths=self.paths)
        recovery = self.root / "data/deployment/recovery"
        first = json.loads((recovery / "current.json").read_text())
        first_runner = recovery / first["path"] / "tools/deploy_recover.py"
        first_contents = first_runner.read_bytes()
        for name in ("tools/deploy_recover.py", "tools/deployment_state.py", "tools/deployment_probe.py",
                     "tools/deployment_models.py", "app/installation_guard.py", "app/__init__.py", "tools/__init__.py"):
            self.assertTrue((recovery / first["path"] / name).is_file(), name)
        original = state.atomic_copy
        def interrupted(source, target):
            if target.name == "deployment_probe.py":
                raise OSError("incomplete publication")
            return original(source, target)
        with patch.object(state, "atomic_copy", side_effect=interrupted):
            with self.assertRaises(OSError):
                state.restore_settings(self.root, backup)
        self.assertEqual(json.loads((recovery / "current.json").read_text()), first)
        self.assertEqual(first_runner.read_bytes(), first_contents)
        self.assertFalse((self.root / "data/deployment/pending.json").exists())
        state.restore_settings(self.root, backup)
        second = json.loads((recovery / "current.json").read_text())
        self.assertNotEqual(second["path"], first["path"])
        self.assertEqual(first_runner.read_bytes(), first_contents)

    def test_healthy_sqlite_backup_has_no_total_duration_deadline(self):
        with self.connection(self.db) as db:
            db.execute("create table payload (data blob)")
            db.executemany("insert into payload values (?)", [(b"x" * 4096,)] * 600)
        clock = iter(range(0, 10000, 20))
        saved = self.base / "healthy-large.db"
        with patch.object(state.time, "monotonic", side_effect=lambda: next(clock)):
            state.sqlite_copy(self.db, saved)
        with self.connection(saved) as db:
            self.assertEqual(db.execute("select count(*) from payload").fetchone(), (600,))
            self.assertEqual(db.execute("select name from observations").fetchall(), [("before",)])
        saved.unlink()
        self.assertFalse(saved.exists())

    def test_invalid_snapshot_scope_and_missing_roles_never_prune_product(self):
        backup = state.create_backup(self.root, self.paths)
        path = state.backup_directory(self.root, backup) / "backup.json"
        original = json.loads(path.read_text())
        self.put("app/keep.py", "retain-current-code")
        for scope in (None, "ful", "settings"):
            invalid = dict(original)
            if scope is None:
                invalid.pop("scope")
            else:
                invalid["scope"] = scope
            path.write_text(json.dumps(invalid))
            with self.subTest(scope=scope), self.assertRaises(state.DeploymentError):
                state.restore_backup(self.root, backup, current_paths=self.paths)
            self.assertEqual((self.root / "app/keep.py").read_text(), "retain-current-code")
            self.assertEqual(self.rows(), [("before",)])
        for role in ("database", "dotenv", "runtime", "code"):
            invalid = dict(original, entries=[e for e in original["entries"] if e["role"] != role])
            path.write_text(json.dumps(invalid))
            with self.subTest(role=role), self.assertRaisesRegex(state.DeploymentError, "BACKUP_INVALID"):
                state.restore_backup(self.root, backup, current_paths=self.paths)
            self.assertEqual((self.root / "app/keep.py").read_text(), "retain-current-code")
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_symlink_and_dangling_dotenv_are_rejected_before_resolving(self):
        external = self.base / "external"
        external.mkdir()
        link = self.base / "linked"
        try:
            link.symlink_to(external, target_is_directory=True)
        except OSError as exc:
            self.skipTest("symlink permission unavailable: " + str(exc))
        with self.assertRaisesRegex(state.DeploymentError, "REPARSE_PATH"):
            state.checked_path(link / "missing/settings.json")
        paths = dict(self.paths, operator=link / "missing/settings.json")
        with self.assertRaisesRegex(state.DeploymentError, "REPARSE_PATH"):
            state.create_backup(self.root, paths)
        (self.root / ".env").unlink()
        (self.root / ".env").symlink_to(self.base / "never-created")
        with self.assertRaisesRegex(state.DeploymentError, "REPARSE_PATH"):
            state.create_backup(self.root, self.paths)
        self.assertTrue((self.root / ".env").is_symlink())
        self.assertEqual(self.rows(), [("before",)])

    def test_inventory_walk_errors_fail_instead_of_making_incomplete_snapshot(self):
        def unreadable(directory, *, followlinks, onerror=None):
            if onerror is not None:
                onerror(PermissionError("unreadable managed subtree"))
            return iter(())
        with patch.object(state.os, "walk", side_effect=unreadable):
            with self.assertRaises(PermissionError):
                state.create_backup(self.root, self.paths)
        self.assertEqual((self.root / "app/obsolete.py").read_text(), "OLD = True\n")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_managed_file_directory_transitions_restore_both_directions(self):
        self.put("app/node", "old-file")
        self.put("app/tree/leaf.py", "old-leaf")
        release = self.release()
        (release / "app/node").mkdir(parents=True)
        (release / "app/node/new.py").write_text("new-leaf")
        (release / "app/tree").write_text("new-file")
        files = json.loads((release / "release.json").read_text())["files"]
        files.update({"app/node/new.py": hashlib.sha256(b"new-leaf").hexdigest(),
                      "app/tree": hashlib.sha256(b"new-file").hexdigest()})
        (release / "release.json").write_text(json.dumps({"version": 1, "files": files}))
        backup = state.activate(self.root, release, None, None, self.paths)
        self.assertEqual((self.root / "app/node/new.py").read_text(), "new-leaf")
        self.assertEqual((self.root / "app/tree").read_text(), "new-file")
        state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertEqual((self.root / "app/node").read_text(), "old-file")
        self.assertEqual((self.root / "app/tree/leaf.py").read_text(), "old-leaf")

    def test_directory_transition_never_recursively_deletes_unmanaged_files(self):
        hidden = self.put("app/tree/__pycache__/.operator-data", "retain-unmanaged")
        self.put("app/tree/leaf.py", "old-leaf")
        release = self.release()
        (release / "app").mkdir()
        (release / "app/tree").write_text("replacement-file")
        files = json.loads((release / "release.json").read_text())["files"]
        files["app/tree"] = hashlib.sha256(b"replacement-file").hexdigest()
        (release / "release.json").write_text(json.dumps({"version": 1, "files": files}))
        with self.assertRaises(OSError):
            state.activate(self.root, release, None, None, self.paths)
        self.assertEqual(hidden.read_text(), "retain-unmanaged")
        state.recover(self.root)
        self.assertEqual(hidden.read_text(), "retain-unmanaged")
        self.assertEqual((self.root / "app/tree/leaf.py").read_text(), "old-leaf")
        self.assertEqual(self.rows(), [("before",)])

    def test_backup_rejects_recording_overlap_with_reserved_and_external_state(self):
        external = self.base / "external"
        external.mkdir()
        settings = external / "settings.json"
        settings.write_text('{"retain":true}')
        paths = dict(self.paths, operator=settings)
        for media in (self.root, self.root / ".runtimes/recordings",
                      self.root / "data/deployment/media", self.db.parent, external,
                      settings / "child", self.root / ".env"):
            with self.subTest(media=media), self.assertRaisesRegex(
                    state.DeploymentError, "RECORDING_PATH_OVERLAP"):
                state.create_backup(self.root, dict(paths, recording_root=media))
            self.assertEqual(settings.read_text(), '{"retain":true}')
            self.assertEqual(self.rows(), [("before",)])

    def test_invalid_recovery_journal_retains_original_files_and_marker(self):
        backup = state.create_backup(self.root, self.paths)
        path = self.root / "data/deployment/pending.json"
        for pending in (
                {"version": 1, "operation": "restore", "backup": backup, "settings_only": False},
                {"version": 1, "operation": "restore", "backup": backup,
                 "preserved": backup, "settings_only": False},
                {"version": 1, "operation": "activate", "backup": backup},
                {"version": 1, "operation": "activate", "backup": backup, "settings_only": True},
                {"version": 1, "operation": [], "backup": backup}):
            state.atomic_json(path, pending)
            before = path.read_bytes()
            with self.subTest(pending=pending), self.assertRaisesRegex(
                    state.DeploymentError, "RECOVERY_RECORD_INVALID"):
                state.recover(self.root)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
            self.assertEqual(self.rows(), [("before",)])

    def test_settings_snapshot_cannot_hide_database_or_code_entries(self):
        full = state.create_backup(self.root, self.paths)
        settings = state.restore_settings(self.root, full)
        directory = state.backup_directory(self.root, settings)
        original = json.loads((directory / "backup.json").read_text())
        full_document = state.read_backup(self.root, full)
        database = next(e for e in full_document["entries"] if e["role"] == "database")
        invalid = dict(original, entries=original["entries"] + [
            dict(database, kind="absent", file=None, sha256=None)])
        (directory / "backup.json").write_text(json.dumps(invalid))
        self.put("data/operator-settings.json", '{"retain":"current"}')
        with self.assertRaisesRegex(state.DeploymentError, "BACKUP_INVALID"):
            state.restore_settings(self.root, settings)
        self.assertEqual((self.root / "data/operator-settings.json").read_text(), '{"retain":"current"}')
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_owned_failed_staging_is_cleaned_without_deleting_existing_stages(self):
        release = self.release()
        retained = self.put("data/deployment/staging/retained/keep.txt", "retain")
        original = state.atomic_copy
        def interrupted(source, target):
            if target.name == "main.py":
                raise OSError("copy interrupted")
            return original(source, target)
        with patch.object(state, "atomic_copy", side_effect=interrupted):
            with self.assertRaises(OSError):
                state.stage_release(self.root, release)
            output = self.base / "failed-package"
            with self.assertRaises(OSError):
                state.package_release(self.root, output, paths=self.paths)
        self.assertFalse(output.exists())
        self.assertEqual(retained.read_text(), "retain")
        self.assertEqual([p.name for p in retained.parent.parent.iterdir()], ["retained"])
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")

    def test_packaging_rejects_supplied_recording_overlap_before_copying(self):
        media = self.put("static/recordings/clip.mp4", "private-media")
        output = self.base / "unsafe-package"
        with self.assertRaisesRegex(state.DeploymentError, "RECORDING_PATH_OVERLAP"):
            state.package_release(self.root, output, paths={"recording_root": media.parent})
        self.assertEqual(media.read_text(), "private-media")
        self.assertFalse(output.exists())

    @unittest.skipUnless(os.name == "nt", "Windows junction semantics")
    def test_junction_ancestor_is_rejected_before_resolving_database_path(self):
        import subprocess
        external = self.base / "junction-target"
        external.mkdir()
        junction = self.base / "junction"
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(external)],
                                capture_output=True, timeout=5)
        if result.returncode:
            self.skipTest("junction creation unavailable")
        self.addCleanup(junction.rmdir)
        outside_db = external / "outside.db"
        with self.connection(outside_db) as db:
            db.execute("create table retained (value text)")
            db.execute("insert into retained values ('untouched')")
        with self.assertRaisesRegex(state.DeploymentError, "REPARSE_PATH"):
            state.create_backup(self.root, dict(self.paths, database=junction / "outside.db"))
        with self.connection(outside_db) as db:
            self.assertEqual(db.execute("select value from retained").fetchall(), [("untouched",)])
        self.assertEqual(self.rows(), [("before",)])

    def test_preservation_deduplicates_file_paths_reused_under_different_settings_roles(self):
        topology = self.put("data/topology.json", '{"generation":"historical-topology"}')
        old_paths = dict(self.paths, topology=topology)
        backup = state.create_backup(self.root, old_paths)
        topology.write_text('{"generation":"current-settings"}')
        current = dict(self.paths, operator=topology, topology=None)
        preserved = state.restore_backup(self.root, backup, current_paths=current)
        document = state.read_backup(self.root, preserved)
        entries = [entry for entry in document["entries"] if entry["target"] == str(topology)]
        self.assertEqual(len(entries), 1)
        saved = state.backup_directory(self.root, preserved) / entries[0]["file"]
        self.assertEqual(saved.read_text(), '{"generation":"current-settings"}')
        self.assertEqual(topology.read_text(), '{"generation":"historical-topology"}')
        self.assertEqual(self.rows(), [("before",)])


    def test_unicode_casefold_distinct_databases_are_both_preserved(self):
        historical_db = self.root / "data/Straße.db"
        self.db.replace(historical_db)
        self.db = historical_db
        self.paths["database"] = historical_db
        backup = state.create_backup(self.root, self.paths)
        current_db = self.root / "data/Strasse.db"
        try:
            with current_db.open("xb"):
                pass
        except FileExistsError:
            self.skipTest("filesystem aliases these Unicode spellings")
        with self.connection(current_db) as db:
            db.execute("create table observations (name text)")
            db.execute("insert into observations values ('current-B')")
        with self.connection(historical_db) as db:
            db.execute("insert into observations values ('historical-A-new')")
        preserved = state.restore_backup(self.root, backup,
                                         current_paths=dict(self.paths, database=current_db))
        entries = [entry for entry in state.read_backup(self.root, preserved)["entries"]
                   if entry["role"] == "database"]
        self.assertEqual({Path(entry["target"]).name for entry in entries}, {"Straße.db", "Strasse.db"})
        expected = {"Straße.db": [("before",), ("historical-A-new",)],
                    "Strasse.db": [("current-B",)]}
        for entry in entries:
            with self.connection(state.backup_directory(self.root, preserved) / entry["file"]) as db:
                self.assertEqual(db.execute("select name from observations order by rowid").fetchall(),
                                 expected[Path(entry["target"]).name])
        self.assertEqual(self.rows(), [("before",)])
        with self.connection(current_db) as db:
            self.assertEqual(db.execute("select name from observations").fetchall(), [("current-B",)])

    def test_full_transactions_require_effective_recording_root_before_mutation(self):
        backup = state.create_backup(self.root, self.paths)
        release = self.release()
        omitted = {role: path for role, path in self.paths.items() if role != "recording_root"}
        for paths in (omitted, dict(self.paths, recording_root=None)):
            with self.subTest(paths=paths):
                for operation in (
                        lambda: state.create_backup(self.root, paths),
                        lambda: state.activate(self.root, release, None, None, paths),
                        lambda: state.restore_backup(self.root, backup, current_paths=paths)):
                    with self.assertRaisesRegex(state.DeploymentError, "BACKUP_RECORDING_ROOT_REQUIRED"):
                        operation()
                self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
                self.assertEqual(self.rows(), [("before",)])
                self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_explicit_rollback_preserves_missing_entrypoint_without_accepting_damaged_restore_target(self):
        backup = state.create_backup(self.root, self.paths)
        (self.root / "main.py").unlink()
        with self.connection(self.db) as db:
            db.execute("insert into observations values ('new-history')")
        preserved = state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
        self.assertEqual(self.rows(), [("before",)])
        document = state.read_backup(self.root, preserved)
        entry = next(entry for entry in document["entries"] if entry["name"] == "main.py")
        self.assertEqual(entry["kind"], "absent")
        database = next(entry for entry in document["entries"] if entry["role"] == "database")
        with self.connection(state.backup_directory(self.root, preserved) / database["file"]) as db:
            self.assertEqual(db.execute("select name from observations order by rowid").fetchall(),
                             [("before",), ("new-history",)])
        before = set((self.root / "data/deployment/backups").iterdir())
        with self.assertRaisesRegex(state.DeploymentError, "BACKUP_ENTRYPOINT_MISSING"):
            state.restore_backup(self.root, preserved, current_paths=self.paths)
        self.assertEqual(set((self.root / "data/deployment/backups").iterdir()), before)
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_directory_transition_removes_only_verified_empty_bytecode_cache(self):
        import py_compile
        leaf = self.put("app/tree/leaf.py", "VALUE = 'old'\n")
        compiled = Path(py_compile.compile(str(leaf), doraise=True))
        self.assertTrue(compiled.is_file())
        release = self.release()
        (release / "app").mkdir()
        (release / "app/tree").write_bytes(b"replacement-file")
        files = json.loads((release / "release.json").read_text())["files"]
        files["app/tree"] = hashlib.sha256(b"replacement-file").hexdigest()
        (release / "release.json").write_text(json.dumps({"version": 1, "files": files}))
        backup = state.activate(self.root, release, None, None, self.paths)
        self.assertEqual((self.root / "app/tree").read_bytes(), b"replacement-file")
        state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertEqual(leaf.read_text(), "VALUE = 'old'\n")
        self.assertFalse(compiled.exists())
        self.assertEqual(self.rows(), [("before",)])

    @unittest.skipUnless(os.name == "nt", "Windows filesystem case aliases")
    def test_recording_directory_case_rename_does_not_invalidate_snapshot(self):
        media = self.put("data/Recordings/clip.mp4", "retained-media")
        paths = dict(self.paths, recording_root=media.parent)
        backup = state.create_backup(self.root, paths)
        temporary = media.parent.with_name("renaming-recordings")
        media.parent.rename(temporary)
        current_media = self.root / "data/recordings"
        temporary.rename(current_media)
        self.put("main.py", "current-product")
        preserved = state.restore_backup(
            self.root, backup, current_paths=dict(self.paths, recording_root=current_media))
        state.read_backup(self.root, preserved)
        self.assertEqual((current_media / "clip.mp4").read_text(), "retained-media")
        self.assertEqual((self.root / "main.py").read_text(), "print('old')\n")
        self.assertEqual(self.rows(), [("before",)])


    @unittest.skipUnless(os.name == "nt", "Windows filesystem case aliases")
    def test_confirmed_database_case_alias_is_preserved_once_with_all_history(self):
        backup = state.create_backup(self.root, self.paths)
        with self.connection(self.db) as db:
            db.execute("insert into observations values ('new-history')")
        alias = self.db.with_name("APP.DB")
        self.assertTrue(os.path.samefile(alias, self.db))
        preserved = state.restore_backup(self.root, backup,
                                         current_paths=dict(self.paths, database=alias))
        entries = [entry for entry in state.read_backup(self.root, preserved)["entries"]
                   if entry["role"] == "database"]
        self.assertEqual(len(entries), 1)
        with self.connection(state.backup_directory(self.root, preserved) / entries[0]["file"]) as db:
            self.assertEqual(db.execute("select name from observations order by rowid").fetchall(),
                             [("before",), ("new-history",)])
        self.assertEqual(self.rows(), [("before",)])


    def test_recovery_finishes_interrupted_empty_descendant_prune_without_deleting_unmanaged_data(self):
        tree = self.put("app/tree", "historical-file")
        backup = state.create_backup(self.root, self.paths)
        tree.unlink()
        leaf = self.put("app/tree/sub/leaf.py", "VALUE = 'current'\n")
        cache = tree / "__pycache__"
        cache.mkdir()
        with self.connection(self.db) as db:
            db.execute("insert into observations values ('new-history')")
        original = state._remove_empty_directory
        def interrupted(path):
            if path == tree / "sub":
                raise OSError("power loss after unlink and before rmdir")
            return original(path)
        with patch.object(state, "_remove_empty_directory", side_effect=interrupted):
            with self.assertRaises(OSError):
                state.restore_backup(self.root, backup, current_paths=self.paths)
        self.assertFalse(leaf.exists())
        self.assertTrue(leaf.parent.is_dir())
        self.assertTrue(cache.is_dir())
        pending = self.root / "data/deployment/pending.json"
        preserved = json.loads(pending.read_text())["preserved"]
        snapshots = set((self.root / "data/deployment/backups").iterdir())
        unmanaged = self.put("app/tree/sub/.operator-data", "retain-unmanaged")
        with self.assertRaises(OSError):
            state.recover(self.root)
        self.assertEqual(unmanaged.read_text(), "retain-unmanaged")
        self.assertEqual(json.loads(pending.read_text())["preserved"], preserved)
        self.assertEqual(set((self.root / "data/deployment/backups").iterdir()), snapshots)
        unmanaged.unlink()
        self.assertEqual(state.recover(self.root), preserved)
        self.assertEqual(tree.read_text(), "historical-file")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse(pending.exists())
        self.assertEqual(set((self.root / "data/deployment/backups").iterdir()), snapshots)
        entry = next(entry for entry in state.read_backup(self.root, preserved)["entries"]
                     if entry["role"] == "database")
        with self.connection(state.backup_directory(self.root, preserved) / entry["file"]) as db:
            self.assertEqual(db.execute("select name from observations order by rowid").fetchall(),
                             [("before",), ("new-history",)])


    @unittest.skipUnless(os.name == "nt", "Windows namespace roots")
    def test_metadata_alias_recording_containment_rejects_existing_and_missing_descendants(self):
        clip = self.put("static/clips/clip.mp4", "protected-media")
        alias = Path(r"\\deployment-fixture.invalid\installation")
        with self.metadata_alias(alias, self.root):
            for suffix in ("static/clips", "static/future/clips", "requirements/future/clips"):
                with self.subTest(suffix=suffix), self.assertRaisesRegex(
                        state.DeploymentError, "RECORDING_PATH_OVERLAP"):
                    state.create_backup(self.root, dict(self.paths, recording_root=alias / suffix))
                self.assertEqual(clip.read_text(), "protected-media")
                self.assertEqual(self.rows(), [("before",)])
                self.assertFalse((self.root / "data/deployment/backups").exists())
                self.assertFalse((self.root / "data/deployment/pending.json").exists())

    @unittest.skipUnless(os.name == "nt", "Windows namespace roots")
    def test_metadata_alias_shared_ancestor_does_not_block_separate_media_subtree(self):
        clip = self.put("data/recordings/clip.mp4", "protected-media")
        alias = Path(r"\\deployment-fixture.invalid\installation")
        with self.metadata_alias(alias, self.root):
            backup = state.create_backup(
                self.root, dict(self.paths, recording_root=alias / "data/recordings"))
            document = state.read_backup(self.root, backup)
        self.assertNotIn(str(clip), [entry["target"] for entry in document["entries"]])
        self.assertEqual(clip.read_text(), "protected-media")
        self.assertEqual(self.rows(), [("before",)])

    def test_metadata_alias_unknown_ancestor_identity_fails_before_product_inventory(self):
        clip = self.put("static/clips/clip.mp4", "protected-media")
        alias = self.base / "namespace-alias"
        with self.metadata_alias(alias, self.root, identity_available=False):
            with self.assertRaisesRegex(state.DeploymentError, "BACKUP_PATH_IDENTITY_UNAVAILABLE"):
                state.create_backup(
                    self.root, dict(self.paths, recording_root=alias / "static/future/clips"))
        self.assertEqual(clip.read_text(), "protected-media")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/backups").exists())
        self.assertFalse((self.root / "data/deployment/pending.json").exists())


    @unittest.skipUnless(os.name == "nt", "Windows direct-share namespaces")
    def test_direct_share_hiding_product_ancestry_fails_closed_for_existing_and_missing_media(self):
        clip = self.put("static/clips/clip.mp4", "protected-media")
        alias = Path(r"\\deployment-fixture.invalid\clips")
        for device in (None, self.root.stat().st_dev + 1):
            with self.metadata_alias(alias, clip.parent, device=device):
                for suffix in ("", "future/day"):
                    with self.subTest(device=device, suffix=suffix), self.assertRaisesRegex(
                            state.DeploymentError, "BACKUP_PATH_CONTAINMENT_UNRESOLVED"):
                        state.create_backup(self.root, dict(self.paths, recording_root=alias / suffix))
        self.assertEqual(clip.read_text(), "protected-media")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/backups").exists())
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    def test_inconsistent_local_alias_ancestry_is_not_proof_of_separation(self):
        clip = self.put("data/recordings/clip.mp4", "protected-media")
        alias = self.base / "inconsistent-alias"
        with self.metadata_alias(alias, self.root):
            with self.assertRaisesRegex(state.DeploymentError, "BACKUP_PATH_CONTAINMENT_UNRESOLVED"):
                state.create_backup(self.root, dict(self.paths, recording_root=alias / "data/recordings"))
        self.assertEqual(clip.read_text(), "protected-media")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/backups").exists())
        self.assertFalse((self.root / "data/deployment/pending.json").exists())

    @unittest.skipUnless(os.name == "nt", "Windows local-volume metadata")
    def test_confirmed_distinct_local_volume_allows_separate_media(self):
        clip = self.put("data/recordings/clip.mp4", "protected-media")
        alias = Path("Z:/")
        with self.metadata_alias(alias, self.root, device=self.root.stat().st_dev + 1, drive_type=3):
            backup = state.create_backup(
                self.root, dict(self.paths, recording_root=alias / "data/recordings"))
            document = state.read_backup(self.root, backup)
        self.assertNotIn(str(clip), [entry["target"] for entry in document["entries"]])
        self.assertEqual(clip.read_text(), "protected-media")
        self.assertEqual(self.rows(), [("before",)])

    @unittest.skipUnless(os.name == "nt", "Windows mapped-volume metadata")
    def test_remote_mapped_volume_device_difference_does_not_prove_separation(self):
        clip = self.put("static/clips/clip.mp4", "protected-media")
        alias = Path("Z:/")
        with self.metadata_alias(alias, clip.parent, device=self.root.stat().st_dev + 1, drive_type=4):
            with self.assertRaisesRegex(state.DeploymentError, "BACKUP_PATH_CONTAINMENT_UNRESOLVED"):
                state.create_backup(self.root, dict(self.paths, recording_root=alias / "future/day"))
        self.assertEqual(clip.read_text(), "protected-media")
        self.assertEqual(self.rows(), [("before",)])
        self.assertFalse((self.root / "data/deployment/backups").exists())
        self.assertFalse((self.root / "data/deployment/pending.json").exists())


if __name__ == "__main__":
    unittest.main()
