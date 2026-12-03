"""Windows installation / offline update. No implicit restart, download of models or DB migration."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.installation_guard import installation_lock, selected_python, InstallationBusy, InstallationRecoveryRequired
from app.installation_guard import InstallationConfigurationError
from tools import deployment_state as state
from tools.deployment_models import stage_bundle, publish_assets
from tools.deployment_probe import SAFE_CODES
from tools.install_runtime import RuntimePreparationError

RUNTIME_CODES = frozenset({
    "runtime_invalid_profile", "runtime_invalid_lock", "runtime_unsupported_python", "runtime_unsafe_directory",
    "runtime_bootstrap_failed", "runtime_install_failed", "runtime_dependency_check_failed",
    "runtime_distribution_check_failed", "runtime_distribution_mismatch", "runtime_filesystem_failed"})


def probe(root, python, *, code=None, manifest=None, profile="cpu", doctor=False, inference=False, dotenv=None):
    code = Path(code or root)
    arguments = [str(python), "-I", str(ROOT / "tools/deployment_probe.py"), "doctor" if doctor else "settings",
                 "--root", str(root), "--code", str(code), "--profile", profile]
    if manifest is not None:
        arguments += ["--manifest", str(manifest)]
    if dotenv is not None:
        arguments += ["--env-file", str(dotenv)]
    if inference:
        arguments.append("--inference")
    result = subprocess.run(arguments, cwd=root, capture_output=True, timeout=180, env=dict(os.environ))
    try:
        report = json.loads(result.stdout)
    except (ValueError, UnicodeError):
        raise state.DeploymentError("DEPLOYMENT_CHECK_FAILED") from None
    if result.returncode or report.get("ok") is not True:
        raise state.DeploymentError(report.get("code") if report.get("code") in SAFE_CODES else "DEPLOYMENT_CHECK_FAILED")
    return report


def paths_from(report):
    return {role: state.checked_path(value) if value is not None else None for role, value in report["paths"].items()}


def configuration_hashes(paths):
    return {str(path): state.digest(state.checked_path(path)) if Path(path).is_file() else None
            for role, path in paths.items() if path is not None and role not in {"database", "recording_root"}}


def available_port(host, port):
    if type(port) is not int or not 1 <= port <= 65535:
        raise state.DeploymentError("APP_PORT_INVALID")
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
        for family, kind, protocol, _, address in addresses:
            with socket.socket(family, kind, protocol) as listener:
                if os.name == "nt":
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                listener.bind(address)
    except OSError:
        raise state.DeploymentError("PORT_BUSY_STOP_SERVER_AND_WATCHER") from None


def _required_release(stage):
    files = state.validate_release(stage)
    required = {"main.py", "app/__init__.py", "app/config.py", "app/operator_settings.py", "app/installation_guard.py",
                "tools/deploy.py", "tools/deployment_state.py", "tools/deployment_probe.py",
                "tools/deployment_models.py", "tools/deploy_bootstrap.py", "tools/deploy_recover.py",
                "tools/server_launcher.py", "tools/install_runtime.py", ".env.example",
                "start_server.bat", "run_server_task.bat", "install.bat", "update.bat",
                "requirements/windows-cpu.lock", "requirements/windows-nvidia.lock"}
    if not required <= files.keys():
        raise state.DeploymentError("RELEASE_INCOMPLETE")


def _staged_configuration(root, stage, initial, profile, listen):
    source = state.checked_path(root / ".env")
    if source.exists():
        # Keep eager candidate import and the explicit effective load consistent.
        state.atomic_copy(source, stage / ".env")
        return None
    if not initial:
        return None
    template = (stage / ".env.example").read_text(encoding="utf-8")
    host = "127.0.0.1" if listen == "local" else "0.0.0.0"
    text = template.replace("APP_HOST=0.0.0.0", "APP_HOST=" + host)
    text += "\nAI_DEVICE=" + ("cpu" if profile == "cpu" else "cuda") + "\nTELEGRAM_ENABLED=false\n"
    state.atomic_bytes(stage / ".env", text.encode("utf-8"))
    return stage / ".env"


def _cleanup_owned(root, stages, python=None, *, completed=False, lock_refused=False):
    """Best effort, exact-UUID cleanup; retained recovery state always wins."""
    try:
        # A completed activation has retired its journal and cannot need these
        # UUIDs for recovery. Don't let a newly started server retain staged
        # secret-bearing .env copies merely by winning the next process lock.
        # A refused lock also means this attempt never entered a transaction.
        # Reacquiring that busy lock would leak its unselected runtime and .env.
        with nullcontext() if completed or lock_refused else installation_lock(root, "maintenance"):
            if not completed and state.safe_path(root, "data/deployment/pending.json").exists():
                return
            staging = state.safe_path(root, "data/deployment/staging")
            owned = set()
            for stage in stages:
                relative = state.checked_path(stage).relative_to(staging)
                identifier = relative.parts[0]
                if uuid.UUID(identifier).hex != identifier:
                    continue
                owned.add(state.safe_path(staging, identifier))
            for directory in owned:
                if directory.exists():
                    shutil.rmtree(directory)
            if python is not None:
                python = state.checked_path(python)
                directory = python.parent.parent
                if (directory.parent != state.safe_path(root, ".runtimes")
                        or python.relative_to(directory).as_posix() != "Scripts/python.exe"
                        or uuid.UUID(directory.name).hex != directory.name):
                    return
                selector = state.safe_path(root, "data/deployment/runtime.json")
                if selector.exists() and selected_python(root) == python:
                    return
                if directory.exists():
                    shutil.rmtree(directory)
    except (OSError, RuntimeError, ValueError):
        # Failed cleanup retains diagnostics; it must never mask the transaction
        # error or guess what is active after an unreadable selector/lock.
        return


def apply_update(root, *, source=None, bundle=None, profile="cpu", initial=False, listen="local", from_source=False):
    from tools.install_runtime import prepare_runtime
    root = state.checked_path(root)
    if state.safe_path(root, "data/deployment/pending.json").exists():
        raise state.DeploymentError("RECOVERY_REQUIRED")
    if initial and state.safe_path(root, "data/deployment/runtime.json").exists():
        raise state.DeploymentError("EXISTING_INSTALLATION_USE_UPDATE")
    has_release = initial and state.safe_path(root, "release.json").exists()
    if initial and not has_release and not from_source:
        raise state.DeploymentError("RELEASE_INVENTORY_REQUIRED")
    # Capture absence before provisioning can take time. A later operator-created
    # .env must not become the baseline for replacing it with generated settings.
    dotenv_before = configuration_hashes({"dotenv": state.checked_path(root / ".env")})
    stages, python, successful, lock_refused = [], None, False, False
    try:
        if initial and from_source and not has_release:
            # Explicit local-tree installation is distinct from verifying an
            # unpacked release. Resolve fixed deployment paths before inventory,
            # using only a tiny staged settings reader and the candidate runtime.
            transaction = state.safe_path(root, "data/deployment/staging/" + uuid.uuid4().hex)
            stages.append(transaction)
            settings_code = transaction / "settings"
            for name in ("app/__init__.py", "app/config.py", "app/operator_settings.py", ".env.example"):
                state.atomic_copy(state.safe_path(root, name), state.safe_path(settings_code, name))
            generated = _staged_configuration(root, settings_code, True, profile, listen)
            print("Preparing isolated runtime; the active environment is unchanged.", flush=True)
            python = prepare_runtime(root, root, profile)
            preview = probe(root, python, code=settings_code, profile=profile, dotenv=generated)
            preview_paths = paths_from(preview)
            if preview_paths["database"].exists():
                raise state.DeploymentError("EXISTING_INSTALLATION_USE_UPDATE")
            stage = transaction / "code"
            state.package_release(root, stage, paths=preview_paths)
            _required_release(stage)
            if (settings_code / ".env").is_file():
                state.atomic_copy(settings_code / ".env", stage / ".env")
            dotenv = stage / ".env" if generated is not None else None
        else:
            # A fresh unpacked release already has an authoritative inventory.
            # Repackaging would bless tampered bytes with new hashes.
            stage = state.stage_release(root, root if initial else state.checked_path(source))
            stages.append(stage)
            _required_release(stage)
            dotenv = _staged_configuration(root, stage, initial, profile, listen)
            print("Preparing isolated runtime; the active environment is unchanged.", flush=True)
            python = prepare_runtime(root, stage, profile)
        configuration = probe(root, python, code=stage, profile=profile, dotenv=dotenv)
        paths = paths_from(configuration)
        if initial and paths["database"].exists():
            raise state.DeploymentError("EXISTING_INSTALLATION_USE_UPDATE")
        expected = configuration_hashes(paths)
        expected.update(dotenv_before)
        prepared_bundle = stage_bundle(root, bundle) if bundle else None
        if prepared_bundle is not None:
            stages.append(prepared_bundle)
        manifest = prepared_bundle / "manifest.json" if prepared_bundle else paths["manifest"]
        def precommit():
            available_port(configuration["host"], configuration["port"])
            if configuration_hashes(paths) != expected:
                raise state.DeploymentError("CONFIGURATION_CHANGED_RETRY")
            print("Checking media, model integrity and provider execution with the app stopped.", flush=True)
            probe(root, python, code=stage, manifest=manifest, profile=profile, doctor=True,
                  inference=True, dotenv=dotenv)
            required = int(configuration["reserve_bytes"]) + sum(state.safe_path(stage, name).stat().st_size
                                                                 for name in state.validate_release(stage))
            if shutil.disk_usage(root).free < required:
                raise state.DeploymentError("UPDATE_SPACE_INSUFFICIENT")
        def assets():
            if prepared_bundle:
                publish_assets(prepared_bundle, paths["manifest"].parent)
        backup = state.activate(root, stage, python, profile, paths,
                                manifest_source=manifest if prepared_bundle else None,
                                dotenv_source=dotenv, precommit=precommit, prepare_assets=assets)
        successful = True
        print("UPDATE_READY backup=" + backup)
        print("Start start_server.bat explicitly. Keep this backup and previous .runtimes/model generations.")
        if configuration["host"] not in {"127.0.0.1", "localhost", "::1"}:
            print("LAN_ACCESS: no authentication; restrict access with the Windows firewall.")
        return backup
    except InstallationBusy:
        lock_refused = True
        raise
    finally:
        _cleanup_owned(root, stages, None if successful else python,
                       completed=successful, lock_refused=lock_refused)


def update_models(root, bundle, profile):
    root = state.checked_path(root)
    selector = state.safe_path(root, "data/deployment/runtime.json")
    selected_before = configuration_hashes({"runtime": selector})
    python = selected_python(root)
    report = probe(root, python, profile=profile)
    paths = paths_from(report)
    expected = configuration_hashes(paths)
    staged = stage_bundle(root, bundle)
    successful, lock_refused = False, False
    try:
        def precommit():
            # This callback runs under activate's maintenance lock. Never approve
            # under one interpreter and then switch the manifest under another.
            if configuration_hashes({"runtime": selector}) != selected_before or selected_python(root) != python:
                raise state.DeploymentError("CONFIGURATION_CHANGED_RETRY")
            current = probe(root, python, profile=profile)
            if current != report or configuration_hashes(paths) != expected:
                raise state.DeploymentError("CONFIGURATION_CHANGED_RETRY")
            available_port(current["host"], current["port"])
            probe(root, python, manifest=staged / "manifest.json", profile=profile, doctor=True, inference=True)
        backup = state.activate(root, None, None, None, paths, manifest_source=staged / "manifest.json",
                                precommit=precommit, prepare_assets=lambda: publish_assets(staged, paths["manifest"].parent))
        successful = True
        print("MODELS_READY backup=" + backup)
        print("Restart explicitly. The database and previous manifest were saved before activation.")
        return backup
    except InstallationBusy:
        lock_refused = True
        raise
    finally:
        _cleanup_owned(root, [staged], completed=successful, lock_refused=lock_refused)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", type=Path, default=ROOT)
    commands = result.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install", help="Prepare runtime/models; never starts the app")
    install.add_argument("--profile", choices=("cpu", "nvidia"), default="cpu")
    install.add_argument("--bundle", type=Path, required=True)
    install.add_argument("--listen", choices=("local", "lan"), default="local")
    install.add_argument("--from-source", action="store_true",
                         help="Explicitly install an unpackaged local source checkout")
    update = commands.add_parser("apply", help="Apply a trusted unpacked release")
    update.add_argument("--release", type=Path, required=True)
    update.add_argument("--profile", choices=("cpu", "nvidia"), required=True)
    update.add_argument("--bundle", type=Path)
    models = commands.add_parser("models", help="Model-only update with DB snapshot")
    models.add_argument("--bundle", type=Path, required=True)
    models.add_argument("--profile", choices=("cpu", "nvidia"), required=True)
    doctor = commands.add_parser("doctor", help="No DB/migrations/cameras; inference is opt-in")
    doctor.add_argument("--profile", choices=("cpu", "nvidia"), required=True)
    doctor.add_argument("--inference", action="store_true")
    commands.add_parser("backup")
    rollback = commands.add_parser("rollback")
    rollback.add_argument("backup")
    rollback.add_argument("--restore-data", action="store_true", required=True,
                          help="Explicitly restore old observations; current state is backed up first")
    recover = commands.add_parser("recover")
    settings = commands.add_parser("restore-settings")
    settings.add_argument("backup")
    package = commands.add_parser("package", help="Maintainer: build a code-only release directory")
    package.add_argument("--source", type=Path, required=True)
    package.add_argument("--output", type=Path, required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if sys.version_info[:2] != (3, 12):
        print("PYTHON_312_REQUIRED: use CPython 3.12 x64.", file=sys.stderr)
        return 1
    try:
        root = state.checked_path(args.root)
        if args.command == "package":
            files = state.package_release(args.source, args.output)
            print("RELEASE_READY files=" + str(len(files)))
        elif args.command == "install":
            apply_update(root, bundle=args.bundle, profile=args.profile, initial=True,
                         listen=args.listen, from_source=args.from_source)
        elif args.command == "apply":
            apply_update(root, source=args.release, bundle=args.bundle, profile=args.profile)
        elif args.command == "models":
            update_models(root, args.bundle, args.profile)
        elif args.command == "doctor":
            # Avoid competing GPU allocations/media children with a running app.
            with installation_lock(root, "maintenance"):
                report = probe(root, selected_python(root), profile=args.profile, doctor=True, inference=args.inference)
            print(json.dumps({"ok": True, "media": report["media"], "models": report["models"]}, ensure_ascii=True))
        elif args.command == "backup":
            report = probe(root, selected_python(root))
            available_port(report["host"], report["port"])
            print("BACKUP_READY " + state.create_backup(root, paths_from(report)))
        elif args.command == "rollback":
            current_paths = lambda: paths_from(probe(root, selected_python(root)))
            print("ROLLED_BACK current_state_saved=" + state.restore_backup(root, args.backup, current_paths=current_paths))
        elif args.command == "restore-settings":
            print("SETTINGS_RESTORED current_state_saved=" + state.restore_settings(root, args.backup))
        elif args.command == "recover":
            print("RECOVERED current_state_saved=" + state.recover(root))
        return 0
    except (InstallationBusy, InstallationRecoveryRequired):
        print("INSTALLATION_BUSY_OR_RECOVERY_REQUIRED: stop the server and watcher; use update.bat recover for interrupted updates.", file=sys.stderr)
    except RuntimePreparationError as exc:
        print(str(exc) if str(exc) in RUNTIME_CODES else "RUNTIME_PREPARATION_FAILED", file=sys.stderr)
    except InstallationConfigurationError:
        print("INSTALLATION_SELECTOR_INVALID_OR_RUNTIME_MISSING", file=sys.stderr)
    except state.DeploymentError as exc:
        print(str(exc), file=sys.stderr)
    except Exception:
        # No dependency/config/subprocess traceback may disclose secret inputs.
        print("DEPLOYMENT_FAILED: active data were not discarded; if pending.json exists, use update.bat recover.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
