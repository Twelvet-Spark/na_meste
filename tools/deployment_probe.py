"""Read deployment settings / verify local models without opening the app DB.

Invoked using the candidate environment in a subprocess. Never imports main or
app.database, never starts readers, enrollment/gallery migration or Telegram.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.deployment_state import checked_path

MODEL_CODES = frozenset({"MODEL_CONTRACT_INVALID", "MODEL_HASH_MISMATCH", "MODEL_MISSING", "MODEL_COMPONENT_MISSING"})
SAFE_CODES = MODEL_CODES | frozenset({
    "DEPLOYMENT_SQLITE_FILE_REQUIRED", "ORT_DISTRIBUTION_CONFLICT", "REQUESTED_PROVIDER_UNAVAILABLE",
    "REQUESTED_PROVIDER_NOT_EXECUTED", "CUDA_HEAVY_OPERATOR_ON_CPU", "PROBE_TENSOR_UNSUPPORTED",
    "PROBE_OUTPUT_INVALID", "FFMPEG_OR_FFPROBE_MISSING", "MEDIA_TOOL_FAILED", "LIBX264_MISSING",
    "PROFILE_DEVICE_MISMATCH", "REPARSE_PATH", "UNSAFE_PATH", "DOCUMENT_INVALID",
    "BUNDLE_DOCUMENT_INVALID", "BUNDLE_NOT_PUBLISHED", "BUNDLE_LICENSE_NOTICES_MISSING",
    "BUNDLE_LICENSE_NOTICES_INVALID", "BUNDLE_HASH_MISMATCH"})


def error_code(exc):
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code in MODEL_CODES:
        return code
    return str(exc) if isinstance(exc, RuntimeError) and str(exc) in SAFE_CODES else "DEPLOYMENT_CHECK_FAILED"


def configuration(root, code, env_file=None):
    root, code = checked_path(root), checked_path(code)
    checked_path(root / ".env")
    env_file = checked_path(env_file if env_file is not None else root / ".env")
    sys.path.insert(0, str(code))
    # deployment_state imports only the stdlib installation guard. Its package
    # cache must not redirect later candidate imports back to the running tools.
    import app
    app.__path__ = [str(code / "app")]
    # These must be set before config's eager load; caller stages a copy of .env.
    os.environ.pop("NA_MESTE_EVALUATION_ROOT", None)
    operator = Path(os.environ.get("OPERATOR_SETTINGS_PATH") or "data/operator-settings.json")
    os.environ["OPERATOR_SETTINGS_PATH"] = str(checked_path(operator if operator.is_absolute() else root / operator))
    from app import config
    from app.operator_settings import settings_path
    # Import Python from the candidate, but native resources belong to the
    # installation, never the temporary code directory.
    config.BASE_DIR = root
    settings = config.load_settings(path=checked_path(settings_path()), env_file=env_file)
    if settings.recording_root == code / "data/recordings":
        settings.recording_root = root / "data/recordings"
    for value in (settings.ffmpeg_path, settings.cuda_dll_path):
        if value:
            path = Path(value)
            checked_path(path if path.is_absolute() else root / path)
    config.settings = settings
    from sqlalchemy.engine import make_url
    url = make_url(settings.database_url)
    if url.drivername != "sqlite" or not url.database or url.database == ":memory:" or url.query:
        raise RuntimeError("DEPLOYMENT_SQLITE_FILE_REQUIRED")
    def absolute(value):
        path = Path(value)
        return str(checked_path(path if path.is_absolute() else root / path))
    paths = {"database": absolute(url.database), "dotenv": str(checked_path(root / ".env")),
             "operator": str(checked_path(settings_path())),
             "manifest": absolute(settings.ai_model_manifest),
             "topology": absolute(settings.topology_config) if settings.topology_config else None,
             "recording_root": absolute(settings.recording_root)}
    return settings, {"paths": paths, "host": settings.app_host, "port": settings.app_port,
                      "device": settings.ai_device, "recording_root": paths["recording_root"],
                      "reserve_bytes": settings.recording_min_free_bytes}


def check_runtime(profile):
    installed = {distribution.metadata["Name"].lower().replace("_", "-")
                 for distribution in importlib.metadata.distributions()}
    expected = "onnxruntime" if profile == "cpu" else "onnxruntime-gpu"
    other = "onnxruntime-gpu" if profile == "cpu" else "onnxruntime"
    if expected not in installed or other in installed:
        raise RuntimeError("ORT_DISTRIBUTION_CONFLICT")


def check_models(manifest, device, *, inference):
    from tools.deployment_models import bundle_files
    manifest = checked_path(manifest)
    bundle_files(manifest.parent, manifest=manifest)
    from app.ai.model_bundle import ModelBundle
    bundle = ModelBundle.load(Path(manifest))
    for name in ("person", "face_detection", "face_recognition", "body", "scene"):
        bundle.require(name)
    for component in bundle.metadata["components"]:
        bundle.require(component)
    report = {"bundle_id": bundle.bundle_id, "components": bundle.component_status,
              "inference": "NOT_RUN", "providers": {}}
    if not inference:
        return report
    import numpy as np
    import onnxruntime as ort
    from app.ai.providers import resolve_providers, model_providers, setup_cuda_dlls
    if device == "cuda":
        setup_cuda_dlls()
    providers = resolve_providers(device)
    expected = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    if expected not in providers:
        raise RuntimeError("REQUESTED_PROVIDER_UNAVAILABLE")
    # Test mandatory live models sequentially, never a second live worker.
    # This proves provider execution, not camera capacity or identity accuracy.
    spatial = {"person": (640, 640), "face_detection": (640, 640),
               "face_recognition": (112, 112), "body": (256, 128)}
    for component in ("person", "face_detection", "face_recognition", "body"):
        with tempfile.TemporaryDirectory(prefix="na-meste-provider-") as directory:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.enable_profiling = True
            options.profile_file_prefix = str(Path(directory) / "trace")
            session = ort.InferenceSession(str(bundle.require(component)), sess_options=options,
                                           providers=model_providers(providers))
            session.disable_fallback()
            inputs = {}
            dtypes = {"tensor(float)": np.float32, "tensor(int64)": np.int64,
                      "tensor(int32)": np.int32, "tensor(bool)": np.bool_}
            for value in session.get_inputs():
                defaults = (1, 3, *spatial[component]) if len(value.shape) == 4 else (1,) * len(value.shape)
                shape = [dimension if isinstance(dimension, int) else defaults[index]
                         for index, dimension in enumerate(value.shape)]
                if value.type not in dtypes:
                    raise RuntimeError("PROBE_TENSOR_UNSUPPORTED")
                tensor = np.zeros(shape, dtype=dtypes[value.type])
                if value.name == "orig_target_sizes":
                    tensor.fill(640)
                inputs[value.name] = tensor
            try:
                outputs = session.run(None, inputs)
                if not outputs or any(not np.isfinite(output).all() for output in outputs):
                    raise RuntimeError("PROBE_OUTPUT_INVALID")
            finally:
                trace = session.end_profiling()
            events = json.loads(Path(trace).read_text(encoding="utf-8"))
            nodes = [event.get("args", {}) for event in events if event.get("cat") == "Node"]
            observed = {node.get("provider") for node in nodes}
            if expected not in observed:
                raise RuntimeError("REQUESTED_PROVIDER_NOT_EXECUTED")
            if device == "cuda":
                heavy = [node for node in nodes if node.get("provider") and any(
                    op in node.get("op_name", "").lower() for op in ("conv", "gemm", "matmul", "attention"))]
                if not heavy or any(node["provider"] != expected for node in heavy):
                    raise RuntimeError("CUDA_HEAVY_OPERATOR_ON_CPU")
            report["providers"][component] = sorted(provider for provider in observed if provider)
            del session
    report["inference"] = "PASSED"
    return report


def check_media(settings):
    from app.config import resolve_ffmpeg
    from app.media.process_guard import MediaProcessGuard
    ffmpeg, ffprobe = resolve_ffmpeg()
    if not ffmpeg or not ffprobe:
        raise RuntimeError("FFMPEG_OR_FFPROBE_MISSING")
    MediaProcessGuard.require()
    for executable in (ffmpeg, ffprobe):
        result = subprocess.run([executable, "-version"], capture_output=True, timeout=10)
        if result.returncode:
            raise RuntimeError("MEDIA_TOOL_FAILED")
    result = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, timeout=10)
    if result.returncode or b"libx264" not in result.stdout:
        raise RuntimeError("LIBX264_MISSING")
    return {"ffmpeg": "READY", "ffprobe": "READY", "libx264": "READY", "containment": "READY"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("settings", "doctor"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--code", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--profile", choices=("cpu", "nvidia"), default="cpu")
    parser.add_argument("--inference", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = checked_path(args.root)
        code = checked_path(args.code if args.code is not None else root)
        settings, report = configuration(root, code, args.env_file)
        if args.command == "doctor":
            check_runtime(args.profile)
            if settings.ai_device not in {"auto", "cpu" if args.profile == "cpu" else "cuda"}:
                raise RuntimeError("PROFILE_DEVICE_MISMATCH")
            report["media"] = check_media(settings)
            report["models"] = check_models(args.manifest or report["paths"]["manifest"],
                                             "cuda" if args.profile == "nvidia" else "cpu",
                                             inference=args.inference)
        print(json.dumps({"ok": True, **report}, ensure_ascii=True))
        return 0
    except Exception as exc:
        # Library exceptions can carry credentials, dotenv values and local paths.
        print(json.dumps({"ok": False, "code": error_code(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
