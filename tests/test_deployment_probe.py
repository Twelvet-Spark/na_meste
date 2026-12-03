"""Probe inference uses tiny generated graphs, never deployment assets or cameras."""
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.deployment_probe import check_models


class ProviderProbeTests(unittest.TestCase):
    def setUp(self):
        import onnx
        from onnx import TensorProto, helper
        self.temp = tempfile.TemporaryDirectory(prefix="provider-probe-")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.model = root / "generations/one/dynamic.onnx"
        self.model.parent.mkdir(parents=True)
        # A 3x3 pool cannot run on the bogus 1x1 input obtained by setting every
        # symbolic dimension to one. It is cheap even at the live detector size.
        graph = helper.make_graph([helper.make_node("AveragePool", ["images"], ["pooled"], kernel_shape=[3, 3]),
                                   helper.make_node("GlobalAveragePool", ["pooled"], ["output"])],
                                  "dynamic-spatial", [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["N", 3, "H", "W"])],
                                  [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N", 3, 1, 1])])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=10), self.model)
        self.bundle = SimpleNamespace(require=lambda component: self.model, bundle_id="fixture",
                                      metadata={"components": {}}, component_status={"person": "READY"})
        (self.model.parent / "notices").mkdir()
        (self.model.parent / "notices/LICENSE.txt").write_bytes(b"synthetic")
        (self.model.parent / "build-report.json").write_text(json.dumps({
            "notices": {"LICENSE.txt": hashlib.sha256(b"synthetic").hexdigest()}}))
        self.manifest = root / "chosen-models.json"
        self.manifest.write_text(json.dumps({"components": {"person": {"files": [{
            "path": "generations/one/dynamic.onnx", "sha256": hashlib.sha256(self.model.read_bytes()).hexdigest()}]}}}))

    def test_dynamic_detector_spatial_shape_and_real_cpu_execution(self):
        # Static contract validation has its own production test file. Replace
        # only the bundle lookup so inference uses this tiny local graph.
        with patch("app.ai.model_bundle.ModelBundle.load", return_value=self.bundle):
            result = check_models(self.manifest, "cpu", inference=True)
        self.assertEqual(result["inference"], "PASSED")
        self.assertEqual(result["providers"], {
            "person": ["CPUExecutionProvider"], "face_detection": ["CPUExecutionProvider"],
            "face_recognition": ["CPUExecutionProvider"], "body": ["CPUExecutionProvider"]})

    def test_requested_cuda_cannot_report_cpu_fallback_as_success(self):
        with patch("app.ai.model_bundle.ModelBundle.load", return_value=self.bundle), \
                patch("app.ai.providers.setup_cuda_dlls"), \
                patch("app.ai.providers.resolve_providers", return_value=["CPUExecutionProvider"]):
            with self.assertRaisesRegex(RuntimeError, "REQUESTED_PROVIDER_UNAVAILABLE"):
                check_models(self.manifest, "cuda", inference=True)

    def test_static_check_does_not_claim_inference(self):
        with patch("app.ai.model_bundle.ModelBundle.load", return_value=self.bundle):
            result = check_models(self.manifest, "cpu", inference=False)
        self.assertEqual(result["inference"], "NOT_RUN")
        self.assertEqual(result["providers"], {})

    def test_cuda_trace_with_cpu_heavy_operator_is_rejected(self):
        import onnxruntime as ort
        real_session = ort.InferenceSession
        def mixed_trace(path, sess_options, providers):
            session = real_session(path, sess_options=sess_options, providers=["CPUExecutionProvider"])
            def end():
                trace = Path(session.end_profiling())
                trace.write_text(json.dumps([
                    {"cat": "Node", "args": {"provider": "CUDAExecutionProvider", "op_name": "Relu"}},
                    {"cat": "Node", "args": {"provider": "CPUExecutionProvider", "op_name": "Conv"}}]))
                return str(trace)
            return SimpleNamespace(get_inputs=session.get_inputs, run=session.run,
                                   disable_fallback=session.disable_fallback, end_profiling=end)
        with patch("app.ai.model_bundle.ModelBundle.load", return_value=self.bundle), \
                patch("app.ai.providers.setup_cuda_dlls"), \
                patch("app.ai.providers.resolve_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]), \
                patch("onnxruntime.InferenceSession", side_effect=mixed_trace):
            with self.assertRaisesRegex(RuntimeError, "CUDA_HEAVY_OPERATOR_ON_CPU"):
                check_models(self.manifest, "cuda", inference=True)

    def test_installed_custom_manifest_verifies_its_notices_not_sibling_manifest(self):
        (self.manifest.parent / "manifest.json").write_text('{"components":{}}')
        with patch("app.ai.model_bundle.ModelBundle.load", return_value=self.bundle):
            self.assertEqual(check_models(self.manifest, "cpu", inference=False)["inference"], "NOT_RUN")
            (self.model.parent / "notices/LICENSE.txt").write_bytes(b"tampered")
            with self.assertRaisesRegex(RuntimeError, "BUNDLE_HASH_MISMATCH"):
                check_models(self.manifest, "cpu", inference=False)

    def test_static_doctor_rejects_missing_published_build_report(self):
        (self.model.parent / "build-report.json").unlink()
        with patch("app.ai.model_bundle.ModelBundle.load", return_value=self.bundle):
            with self.assertRaises(RuntimeError):
                check_models(self.manifest, "cpu", inference=False)

    def test_model_error_reports_only_allowlisted_code_not_detail(self):
        from app.ai.model_bundle import ModelBundleError
        from tools import deployment_probe
        failure = ModelBundleError("MODEL_HASH_MISMATCH", "person", "SECRET-INPUT")
        report = {"paths": {"manifest": str(self.manifest)}}
        output = io.StringIO()
        with patch.object(deployment_probe, "configuration", return_value=(SimpleNamespace(ai_device="cpu"), report)), \
                patch.object(deployment_probe, "check_runtime"), patch.object(deployment_probe, "check_media"), \
                patch.object(deployment_probe, "check_models", side_effect=failure), redirect_stdout(output):
            status = deployment_probe.main(["doctor", "--root", self.temp.name])
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(output.getvalue()), {"ok": False, "code": "MODEL_HASH_MISMATCH"})
        self.assertNotIn("SECRET", output.getvalue())



if __name__ == "__main__":
    unittest.main()
