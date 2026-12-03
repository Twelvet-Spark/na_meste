"""Published asset transport fixtures; no real models, inference or downloads."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.deployment_models import bundle_files, stage_bundle, publish_assets
from tools.deployment_state import DeploymentError


class BundleTransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="bundle transport ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "prepared"
        generation = self.source / "generations/one"
        (generation / "notices").mkdir(parents=True)
        (generation / "model.onnx").write_bytes(b"fixture-model-content")
        (generation / "notices/LICENSE.txt").write_bytes(b"fixture-license")
        self.manifest = {"components": {"person": {"files": [{"path": "generations/one/model.onnx", "sha256": hashlib.sha256(b"fixture-model-content").hexdigest()}]}}}
        (self.source / "manifest.json").write_text(json.dumps(self.manifest))
        (generation / "build-report.json").write_text(json.dumps({"notices": {"LICENSE.txt": hashlib.sha256(b"fixture-license").hexdigest()}}))

    def test_transport_preserves_notices_report_and_never_switches_manifest(self):
        staged = stage_bundle(self.root, self.source)
        destination = self.root / "active"
        destination.mkdir()
        (destination / "manifest.json").write_bytes(b"old")
        publish_assets(staged, destination)
        self.assertEqual((destination / "manifest.json").read_bytes(), b"old")
        self.assertEqual((destination / "generations/one/model.onnx").read_bytes(), b"fixture-model-content")
        self.assertEqual((destination / "generations/one/notices/LICENSE.txt").read_bytes(), b"fixture-license")
        self.assertTrue((destination / "generations/one/build-report.json").is_file())

    def test_hash_error_refuses_copy_and_missing_notice_is_not_ignored(self):
        (self.source / "generations/one/notices/LICENSE.txt").write_bytes(b"changed")
        with self.assertRaisesRegex(DeploymentError, "BUNDLE_HASH"):
            stage_bundle(self.root, self.source)
        self.assertFalse((self.root / "data").exists())

    def test_collision_never_overwrites_retained_generation(self):
        staged = stage_bundle(self.root, self.source)
        destination = self.root / "active"
        (destination / "generations/one").mkdir(parents=True)
        target = destination / "generations/one/model.onnx"
        target.write_bytes(b"old-and-in-use")
        with self.assertRaisesRegex(DeploymentError, "IMMUTABLE_GENERATION_CONFLICT"):
            publish_assets(staged, destination)
        self.assertEqual(target.read_bytes(), b"old-and-in-use")

    def test_windows_escape_cannot_enter_asset_transport(self):
        self.manifest["components"]["person"]["files"][0]["path"] = "generations/one/../../outside"
        (self.source / "manifest.json").write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(DeploymentError, "UNSAFE_PATH"):
            bundle_files(self.source)

    def test_preparer_default_publishes_inactive_bundle_and_preserves_active_pointer(self):
        from unittest.mock import patch
        from contextlib import redirect_stdout
        import io
        from tools import prepare_models
        active = self.root / "models/store-v1/manifest.json"
        active.parent.mkdir(parents=True)
        active.write_bytes(b"active-manifest")
        def build(stage, cache, device, reference):
            (stage / "model.onnx").write_bytes(b"fixture-model-content")
            (stage / "build-report.json").write_text("{}")
            return {"components": {"person": {"files": [{
                "path": "model.onnx", "sha256": hashlib.sha256(b"fixture-model-content").hexdigest()}]}}}
        with patch.object(prepare_models, "ROOT", self.root), patch.object(prepare_models, "_build_components", build), redirect_stdout(io.StringIO()):
            result = prepare_models.main([])
        self.assertEqual(result, 0)
        self.assertEqual(active.read_bytes(), b"active-manifest")
        prepared = json.loads((self.root / "models/prepared/manifest.json").read_text())
        asset = prepared["components"]["person"]["files"][0]["path"]
        self.assertEqual((self.root / "models/prepared" / asset).read_bytes(), b"fixture-model-content")

    def test_failed_owned_stage_is_removed_without_deleting_old_stages(self):
        from unittest.mock import patch
        old = self.root / ("data/deployment/staging/" + "a" * 32)
        old.mkdir(parents=True)
        (old / "retained").write_bytes(b"old")
        with patch("tools.deployment_models.atomic_copy", side_effect=OSError("copy failure")):
            with self.assertRaises(OSError):
                stage_bundle(self.root, self.source)
        self.assertEqual(list(old.parent.iterdir()), [old])
        self.assertEqual((old / "retained").read_bytes(), b"old")

    def test_bundle_source_symlink_ancestor_is_not_canonicalized_away(self):
        linked = self.root / "linked"
        try:
            linked.symlink_to(self.source, target_is_directory=True)
        except OSError:
            self.skipTest("symlink privilege unavailable")
        with self.assertRaisesRegex(DeploymentError, "REPARSE_PATH"):
            bundle_files(linked)
        self.assertEqual((self.source / "generations/one/model.onnx").read_bytes(), b"fixture-model-content")



if __name__ == "__main__":
    unittest.main()
