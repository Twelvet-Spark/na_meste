"""Select the versioned rescue entry before importing any application modules."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys


_UUID = re.compile(r"[0-9a-f]{32}\Z")
_RESCUE_FILES = ("tools/deploy_recover.py", "tools/deployment_state.py", "tools/deployment_probe.py",
                 "tools/deployment_models.py", "tools/__init__.py", "app/installation_guard.py", "app/__init__.py")


def _checked(path):
    path = Path(path)
    if not path.is_absolute():
        path = Path.cwd() / path
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink() or ancestor.is_junction():
            raise ValueError
    return path.resolve()

def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


def entrypoint(root, command):
    root = _checked(root)
    if command not in {"recover", "rollback", "restore-settings"}:
        return _checked(root / "tools/deploy.py")
    recovery = _checked(root / "data/deployment/recovery")
    pointer = _checked(recovery / "current.json")
    if not pointer.exists():
        return _checked(root / "tools/deploy.py")
    with pointer.open("r", encoding="utf-8") as stream:
        text = stream.read(1025)
    if len(text) > 1024:
        raise ValueError
    document = json.loads(text, object_pairs_hook=_unique)
    if (type(document) is not dict or set(document) != {"version", "path"}
            or type(document["version"]) is not int or document["version"] != 1
            or not isinstance(document["path"], str) or not _UUID.fullmatch(document["path"])):
        raise ValueError
    runner = _checked(recovery / document["path"])
    for name in _RESCUE_FILES:
        if not _checked(runner / name).is_file():
            raise ValueError
    return runner / "tools/deploy_recover.py"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--root", type=Path, required=True)
    args, arguments = parser.parse_known_args(argv)
    try:
        root = _checked(args.root)
        entry = entrypoint(root, arguments[0] if arguments else None)
    except (OSError, ValueError, TypeError, RecursionError):
        print("RECOVERY_POINTER_INVALID: use the concrete retained UUID recovery runner.", file=sys.stderr)
        return 1
    try:
        return subprocess.run([sys.executable, "-I", str(entry), "--root", str(root), *arguments], cwd=root).returncode
    except (OSError, subprocess.SubprocessError):
        print("DEPLOYMENT_ENTRY_UNAVAILABLE: use the concrete retained UUID recovery runner.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
