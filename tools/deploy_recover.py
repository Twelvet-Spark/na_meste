"""Rescue entry retained under data/deployment/recovery, outside updated code."""
import argparse
from pathlib import Path
import sys
import json
import os
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import deployment_state as state
from app.installation_guard import InstallationBusy, InstallationConfigurationError, selected_python


def current_paths(root):
    """Called by restore_backup while maintenance is held, never for recovery."""
    root = state.checked_path(root)
    python = selected_python(root)
    result = subprocess.run([str(python), "-I", str(Path(__file__).resolve().with_name("deployment_probe.py")),
                             "settings", "--root", str(root), "--code", str(root)],
                            cwd=root, env=dict(os.environ), capture_output=True, timeout=180)
    try:
        report = json.loads(result.stdout)
        if result.returncode or report.get("ok") is not True:
            raise ValueError
        return {role: state.checked_path(value) if value is not None else None
                for role, value in report["paths"].items()}
    except (ValueError, KeyError, TypeError, UnicodeError):
        raise state.DeploymentError("CURRENT_CONFIGURATION_UNAVAILABLE") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("recover")
    rollback = commands.add_parser("rollback")
    rollback.add_argument("backup")
    rollback.add_argument("--restore-data", action="store_true", required=True)
    settings = commands.add_parser("restore-settings")
    settings.add_argument("backup")
    args = parser.parse_args(argv)
    try:
        if args.command == "recover":
            preserved = state.recover(args.root)
        elif args.command == "rollback":
            preserved = state.restore_backup(args.root, args.backup, current_paths=lambda: current_paths(args.root))
        else:
            preserved = state.restore_settings(args.root, args.backup)
        print("RESTORED current_state_saved=" + preserved)
        return 0
    except InstallationBusy:
        print("INSTALLATION_BUSY: stop the server and watcher first.", file=sys.stderr)
    except InstallationConfigurationError:
        print("CURRENT_CONFIGURATION_UNAVAILABLE: full rollback requires valid current settings/runtime.", file=sys.stderr)
    except state.DeploymentError as exc:
        print(str(exc), file=sys.stderr)
    except Exception:
        print("RECOVERY_FAILED: backups retained; do not remove pending.json manually.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
