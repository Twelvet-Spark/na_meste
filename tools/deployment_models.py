"""Copy published bundles, preserving generations, notices and build reports."""
import shutil
import uuid

from tools.deployment_state import DeploymentError, atomic_copy, checked_path, digest, read_json, safe_path


def bundle_files(source, *, manifest=None):
    source = checked_path(source)
    manifest = checked_path(manifest if manifest is not None else source / "manifest.json")
    if manifest.parent != source:
        raise DeploymentError("BUNDLE_DOCUMENT_INVALID")
    document = read_json(manifest)
    artifacts = {}
    try:
        for component in document["components"].values():
            for item in component["files"]:
                name, expected = item["path"], item["sha256"]
                if name in artifacts and artifacts[name] != expected:
                    raise DeploymentError("BUNDLE_DOCUMENT_INVALID")
                artifacts[name] = expected
    except (KeyError, TypeError, AttributeError):
        raise DeploymentError("BUNDLE_DOCUMENT_INVALID") from None
    generations = set()
    for name in artifacts:
        parts = name.split("/")
        if len(parts) < 3 or parts[0] != "generations":
            raise DeploymentError("BUNDLE_NOT_PUBLISHED")
        safe_path(source, name)
        generations.add("/".join(parts[:2]))
    if not generations:
        raise DeploymentError("BUNDLE_DOCUMENT_INVALID")
    for generation in generations:
        report_name = generation + "/build-report.json"
        report_path = safe_path(source, report_name)
        report = read_json(report_path)
        if not isinstance(report, dict) or not isinstance(report.get("notices"), dict) or not report["notices"]:
            raise DeploymentError("BUNDLE_LICENSE_NOTICES_MISSING")
        artifacts[report_name] = digest(report_path)
        for name, expected in report["notices"].items():
            if not isinstance(name, str) or "/" in name or "\\" in name:
                raise DeploymentError("BUNDLE_LICENSE_NOTICES_INVALID")
            artifacts[generation + "/notices/" + name] = expected
    for name, expected in artifacts.items():
        path = safe_path(source, name)
        if not path.is_file() or digest(path) != expected:
            raise DeploymentError("BUNDLE_HASH_MISMATCH")
    artifacts[manifest.name] = digest(manifest)
    return artifacts


def stage_bundle(root, source):
    root, source = checked_path(root), checked_path(source)
    files = bundle_files(source)
    destination = safe_path(root, "data/deployment/staging/" + uuid.uuid4().hex + "/bundle")
    required = sum(safe_path(source, name).stat().st_size for name in files)
    if shutil.disk_usage(root).free < required + 64 * 1024 * 1024:
        raise DeploymentError("BUNDLE_SPACE_INSUFFICIENT")
    try:
        destination.mkdir(parents=True)
        for name, expected in files.items():
            target = safe_path(destination, name)
            atomic_copy(safe_path(source, name), target)
            if digest(target) != expected:
                raise DeploymentError("BUNDLE_SOURCE_CHANGED")
        return destination
    except BaseException:
        # Only this newly allocated UUID is ours; a pending transaction retains
        # every diagnostic asset until recovery has completed.
        if not safe_path(root, "data/deployment/pending.json").exists():
            shutil.rmtree(checked_path(destination.parent), ignore_errors=True)
        raise


def publish_assets(staged, destination):
    """Caller holds maintenance lock. Manifest is switched by the transaction."""
    destination = checked_path(destination)
    files = bundle_files(staged)
    files.pop("manifest.json")
    copies = []
    for name, expected in files.items():
        target = safe_path(destination, name)
        if target.exists():
            if not target.is_file() or digest(target) != expected:
                raise DeploymentError("IMMUTABLE_GENERATION_CONFLICT")
        else:
            copies.append((safe_path(staged, name), target, expected))
    destination.mkdir(parents=True, exist_ok=True)
    required = sum(source.stat().st_size for source, _, _ in copies)
    if shutil.disk_usage(destination).free < required + 64 * 1024 * 1024:
        raise DeploymentError("BUNDLE_SPACE_INSUFFICIENT")
    for source, target, expected in copies:
        atomic_copy(source, target)
        if digest(target) != expected:
            raise DeploymentError("BUNDLE_SOURCE_CHANGED")
