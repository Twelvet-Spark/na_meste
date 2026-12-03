"""Stopped-installation snapshots and recoverable file transactions; stdlib only.

This is update rollback, not a media/disaster backup. Runtime environments and
immutable model generations are retained in place. Callers validate new models
and dependencies before activating. No application configuration import here.
"""
from collections.abc import Mapping
from contextlib import closing
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import time
import uuid

from app.installation_guard import installation_lock

ROOT_FILES = frozenset({"main.py", "requirements.txt", "start_server.bat", "run_server_task.bat",
                       "install.bat", "update.bat", "README.md", "RUNBOOK.md", ".env.example",
                       "topology.json.example"})
CODE_DIRS = frozenset({"app", "static", "tools", "requirements"})
_RESERVED = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", re.I)
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"[0-9a-f]{32}\Z")
_FILE_ROLES = frozenset({"database", "dotenv", "runtime", "operator", "topology", "manifest"})
_SETTINGS_ROLES = frozenset({"dotenv", "operator", "topology"})


class DeploymentError(RuntimeError):
    """Only static codes are suitable for console/log output."""


def checked_path(path) -> Path:
    """Reject reparse evidence on the original spelling before canonicalizing."""
    try:
        original = Path(path)
    except (TypeError, ValueError):
        raise DeploymentError("UNSAFE_PATH") from None
    if not original.is_absolute():
        original = Path.cwd() / original
    for ancestor in (original, *original.parents):
        if ancestor.is_symlink() or ancestor.is_junction():
            raise DeploymentError("REPARSE_PATH")
    return original.resolve()


def _identity(path):
    # resolve() preserves distinct NTFS Unicode names that Python casefold merges.
    return str(checked_path(path))


def _same_path(first, second):
    first, second = checked_path(first), checked_path(second)
    if first.exists() and second.exists():
        return os.path.samefile(first, second)
    return str(first) == str(second)


def _local_volume(root):
    if os.name != "nt":
        return True
    if str(root).startswith("\\\\"):
        return False
    get_type = ctypes.windll.kernel32.GetDriveTypeW
    get_type.argtypes, get_type.restype = [ctypes.c_wchar_p], ctypes.c_uint
    return get_type(str(root)) in {2, 3, 5, 6}  # Removable, fixed, optical, RAM.


def _layout_path(path, identities, namespaces):
    """Cache physical ancestor identities once per layout, across namespaces."""
    parts = path.parts
    ancestors = {}
    endpoint = None
    for index, ancestor in enumerate((path, *path.parents)):
        key = str(ancestor)
        if key not in identities:
            try:
                metadata = ancestor.stat()
            except FileNotFoundError:
                identities[key] = None
            else:
                if not metadata.st_ino or metadata.st_dev is None:
                    raise DeploymentError("BACKUP_PATH_IDENTITY_UNAVAILABLE")
                identities[key] = (metadata.st_dev, metadata.st_ino)
        identity = identities[key]
        if index == 0:
            endpoint = identity
        if identity is not None:
            relative = parts[len(ancestor.parts):]
            ancestors[identity] = (relative, tuple(part.casefold() for part in relative))
    root = Path(path.anchor)
    root_key = str(root)
    root_identity = identities.get(root_key)
    if not ancestors or root_identity is None:
        raise DeploymentError("BACKUP_PATH_IDENTITY_UNAVAILABLE")
    if root_key not in namespaces:
        namespaces[root_key] = _local_volume(root)
    local = namespaces[root_key] and all(identity[0] == root_identity[0] for identity in ancestors)
    return endpoint, ancestors, (root_identity, local)


def _coherent_root(anchor, ancestors, other_ancestors):
    relative, _ = ancestors[anchor]
    other_relative, _ = other_ancestors[anchor]
    for identity, (tail, _) in ancestors.items():
        if identity not in other_ancestors:
            continue
        other_tail, _ = other_ancestors[identity]
        below = len(tail) <= len(relative)
        other_below = len(other_tail) <= len(other_relative)
        if below != other_below:
            return False
        if below and relative[:len(relative) - len(tail)] != other_relative[:len(other_relative) - len(other_tail)]:
            return False
    return True


def _overlap(first, second):
    endpoint, ancestors, (root, local) = first
    other_endpoint, other_ancestors, (other_root, other_local) = second
    if endpoint is not None and endpoint in other_ancestors:
        return True
    if other_endpoint is not None and other_endpoint in ancestors:
        return True
    if endpoint is None or other_endpoint is None:
        for identity, (_, folded) in ancestors.items():
            if identity in other_ancestors:
                _, other_folded = other_ancestors[identity]
                common = min(len(folded), len(other_folded))
                if folded[:common] == other_folded[:common]:
                    return True
    # Separation needs a visible physical namespace root and coherent paths
    # below it. A share root may hide ancestors of an existing product path.
    for anchor in {root, other_root}:
        if anchor in ancestors and anchor in other_ancestors:
            if _coherent_root(anchor, ancestors, other_ancestors):
                return False
    if local and other_local and root[0] != other_root[0]:
        return False
    raise DeploymentError("BACKUP_PATH_CONTAINMENT_UNRESOLVED")


def _raise_walk_error(error):
    raise error


def digest(path):
    with checked_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_name(name):
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or any(ord(c) < 32 for c in name)):
        raise DeploymentError("UNSAFE_PATH")
    parts = name.split("/")
    if any(not part or part in {".", ".."} or part.endswith((".", " "))
           or _RESERVED.match(part) or any(c in part for c in '<>"|?*') for part in parts):
        raise DeploymentError("UNSAFE_PATH")
    return PurePosixPath(name)


def safe_path(root, name):
    relative = relative_name(name)
    root = checked_path(root)
    path = root.joinpath(*relative.parts)
    if not checked_path(path).is_relative_to(root):
        raise DeploymentError("UNSAFE_PATH")
    # Retain the requested spelling for case-only product renames on Windows.
    return path


def _code_name(name):
    relative = relative_name(name)
    if name not in ROOT_FILES and (len(relative.parts) < 2 or relative.parts[0] not in CODE_DIRS):
        raise DeploymentError("RELEASE_PATH_NOT_ALLOWED")
    if any(part.startswith(".") or part == "__pycache__" for part in relative.parts[1:]):
        raise DeploymentError("RELEASE_PATH_NOT_ALLOWED")
    if relative.suffix in {".pyc", ".pyo"}:
        raise DeploymentError("RELEASE_PATH_NOT_ALLOWED")


def product_files(root, *, hashes=True):
    root = checked_path(root)
    paths = []
    for name in ROOT_FILES:
        path = safe_path(root, name)
        if path.exists():
            paths.append(path)
    for name in CODE_DIRS:
        directory = safe_path(root, name)
        if directory.exists():
            if not directory.is_dir():
                raise DeploymentError("PRODUCT_FILE_INVALID")
            for parent, dirs, files in os.walk(directory, followlinks=False, onerror=_raise_walk_error):
                dirs[:] = [d for d in dirs if d != "__pycache__" and not d.startswith(".")]
                for child in dirs:
                    safe_path(root, (Path(parent) / child).relative_to(root).as_posix())
                paths.extend(Path(parent) / file for file in files
                             if not file.startswith(".") and not file.endswith((".pyc", ".pyo")))
    result = {}
    seen = set()
    for path in sorted(paths):
        name = path.relative_to(root).as_posix()
        _code_name(name)
        path = safe_path(root, name)
        if name.casefold() in seen or not path.is_file():
            raise DeploymentError("PRODUCT_FILE_INVALID")
        seen.add(name.casefold())
        result[name] = digest(path) if hashes else None
    return result


def atomic_bytes(path, contents):
    path = Path(path)
    checked_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode())


def atomic_copy(source, target):
    target = Path(target)
    checked_path(source)
    checked_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with Path(source).open("rb") as reader, temporary.open("xb") as writer:
            shutil.copyfileobj(reader, writer, 1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise DeploymentError("DUPLICATE_JSON_KEY")
        value[key] = item
    return value


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream, object_pairs_hook=_unique)
    except (OSError, ValueError):
        raise DeploymentError("DOCUMENT_INVALID") from None


def package_release(source, destination, *, paths=None):
    source, destination = checked_path(source), checked_path(destination)
    if destination.exists() or (destination.is_relative_to(source)
                                and not destination.is_relative_to(source / "data/deployment/staging")):
        raise DeploymentError("RELEASE_DESTINATION_NOT_EMPTY_OR_SEPARATE")
    if paths is not None:
        targets = _targets(source, paths, require_database=False, require_recording=True)
        _validate_layout(source, list(targets.items()), _recordings(paths))
    files = product_files(source)
    if "main.py" not in files:
        raise DeploymentError("RELEASE_ENTRYPOINT_MISSING")
    destination.mkdir(parents=True)
    try:
        for name, expected in files.items():
            target = safe_path(destination, name)
            atomic_copy(safe_path(source, name), target)
            if digest(target) != expected:
                raise DeploymentError("RELEASE_SOURCE_CHANGED")
        atomic_json(destination / "release.json", {"version": 1, "files": files})
    except BaseException:
        shutil.rmtree(destination)
        raise
    return files


def validate_release(source):
    source = checked_path(source)
    document = read_json(safe_path(source, "release.json"))
    if (not isinstance(document, dict) or set(document) != {"version", "files"}
            or type(document["version"]) is not int or document["version"] != 1
            or not isinstance(document["files"], dict)
            or "main.py" not in document["files"]):
        raise DeploymentError("RELEASE_INVALID")
    seen = set()
    for name, expected in document["files"].items():
        _code_name(name)
        if name.casefold() in seen or not isinstance(expected, str) or not _HASH.fullmatch(expected):
            raise DeploymentError("RELEASE_INVALID")
        seen.add(name.casefold())
    if set(product_files(source, hashes=False)) != set(document["files"]):
        raise DeploymentError("RELEASE_UNDECLARED_FILES")
    for name, expected in document["files"].items():
        path = safe_path(source, name)
        if not path.is_file() or digest(path) != expected:
            raise DeploymentError("RELEASE_HASH_MISMATCH")
    return document["files"]


def stage_release(root, source):
    files = validate_release(source)
    stage = safe_path(root, "data/deployment/staging/" + uuid.uuid4().hex)
    stage.mkdir(parents=True)
    try:
        for name, expected in files.items():
            target = safe_path(stage, name)
            atomic_copy(safe_path(source, name), target)
            if digest(target) != expected:
                raise DeploymentError("RELEASE_SOURCE_CHANGED")
        atomic_json(stage / "release.json", {"version": 1, "files": files})
    except BaseException:
        shutil.rmtree(stage)
        raise
    return stage


def _integrity(connection):
    if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise DeploymentError("DATABASE_INTEGRITY_FAILED")


def sqlite_copy(source, destination):
    """Bound stalled backup progress, not healthy copy or integrity-scan time."""
    source, destination = checked_path(source), checked_path(destination)
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=1)) as reader:
        _integrity(reader)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(destination, timeout=1)) as writer:
            last_progress = time.monotonic()
            previous = None
            def progress(status, remaining, total):
                nonlocal last_progress, previous
                now = time.monotonic()
                if status in {sqlite3.SQLITE_OK, sqlite3.SQLITE_DONE} and (
                        previous is None or remaining < previous[0] or total != previous[1] or remaining == 0):
                    last_progress = now
                elif now - last_progress > 15:
                    raise DeploymentError("DATABASE_BUSY")
                previous = (remaining, total)
            reader.backup(writer, pages=256, progress=progress, sleep=.05)
            _integrity(writer)


def backup_directory(root, identifier):
    if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
        raise DeploymentError("BACKUP_ID_INVALID")
    return safe_path(root, "data/deployment/backups/" + identifier)


def _targets(root, paths, *, require_database=True, require_recording=None):
    if not isinstance(paths, Mapping) or set(paths) - (_FILE_ROLES | {"recording_root"}):
        raise DeploymentError("BACKUP_PATHS_INVALID")
    if require_recording is None:
        require_recording = require_database
    if require_recording and not paths.get("recording_root"):
        raise DeploymentError("BACKUP_RECORDING_ROOT_REQUIRED")
    if require_database and not paths.get("database"):
        raise DeploymentError("BACKUP_DATABASE_REQUIRED")
    targets = {"dotenv": root / ".env", "runtime": root / "data/deployment/runtime.json"}
    for role, path in paths.items():
        if role == "recording_root" or path is None:
            continue
        target = checked_path(path)
        if role in targets and not _same_path(target, targets[role]):
            raise DeploymentError("BACKUP_TARGET_INVALID")
        targets[role] = target
    return {role: checked_path(path) for role, path in targets.items()}


def _recordings(paths):
    path = paths.get("recording_root")
    return [] if path is None else [checked_path(path)]


def _validate_layout(root, targets, recordings):
    # Callers have checked root, targets and media at their trust boundary.
    # Reserved spellings are checked here once, not once per path comparison.
    managed = CODE_DIRS | ROOT_FILES | {".git", ".venv", "venv", ".runtimes", "data/deployment"}
    descriptions = {}
    identities = {}
    namespaces = {}
    def describe(path):
        key = str(path)
        if key not in descriptions:
            descriptions[key] = _layout_path(path, identities, namespaces)
        return descriptions[key]
    reserved = {name: describe(checked_path(root / name)) for name in managed | {".env"}}
    targets = [(role, describe(path)) for role, path in targets]
    for media in recordings:
        media = describe(media)
        if any(_overlap(media, path) for path in reserved.values()) or any(
                _overlap(media, path) for _, path in targets):
            raise DeploymentError("RECORDING_PATH_OVERLAP")
    for index, (role, target) in enumerate(targets):
        if role != "runtime" and any(_overlap(target, reserved[name]) for name in managed):
            raise DeploymentError("BACKUP_PATH_COLLISION")
        if any(_overlap(target, other) for _, other in targets[:index]):
            raise DeploymentError("BACKUP_PATH_COLLISION")


def _dedupe_targets(targets):
    result = {}
    for role, path in targets:
        identity = _identity(path)
        if identity in result:
            previous_role, previous_path = result[identity]
            if not _same_path(path, previous_path) or (previous_role == "database") != (role == "database"):
                raise DeploymentError("BACKUP_PATH_COLLISION")
        else:
            result[identity] = (role, path)
    return list(result.values())


def _create_backup(root, paths, *, purpose="manual", settings_only=False,
                   extra_targets=(), recording_roots=()):
    root = checked_path(root)
    targets = list(_targets(root, paths, require_database=not settings_only).items())
    if settings_only:
        targets = [(role, path) for role, path in targets if role in _SETTINGS_ROLES]
    _validate_layout(root, targets, _recordings(paths))
    targets = _dedupe_targets(targets + list(extra_targets))
    recordings = {}
    for path in (*_recordings(paths), *recording_roots):
        path = checked_path(path)
        recordings.setdefault(str(path), path)
    _validate_layout(root, targets, list(recordings.values()))
    # Protection and target validation must precede enumeration of product files.
    files = {} if settings_only else product_files(root)
    if not settings_only and "main.py" not in files and purpose != "before-restore":
        raise DeploymentError("BACKUP_ENTRYPOINT_MISSING")
    for _, path in targets:
        if path.exists() and not path.is_file():
            raise DeploymentError("BACKUP_TARGET_NOT_FILE")
    needed = sum(safe_path(root, name).stat().st_size for name in files)
    needed += sum(path.stat().st_size for _, path in targets if path.is_file())
    if shutil.disk_usage(root).free < needed + 64 * 1024 * 1024:
        raise DeploymentError("BACKUP_SPACE_INSUFFICIENT")
    identifier = uuid.uuid4().hex
    directory = backup_directory(root, identifier)
    directory.mkdir(parents=True)
    entries = []
    items = [("code", safe_path(root, name), name) for name in files]
    if not settings_only and "main.py" not in files:
        items.append(("code", safe_path(root, "main.py"), "main.py"))
    items += [(role, path, None) for role, path in targets]
    for index, (role, target, relative) in enumerate(items):
        entry = {"role": role, "target": str(target), "name": relative,
                 "kind": "absent", "file": None, "sha256": None}
        if target.exists():
            saved = directory / f"files/{index}"
            if role == "database":
                sqlite_copy(target, saved)
                entry["kind"] = "sqlite"
            else:
                atomic_copy(target, saved)
                entry["kind"] = "file"
            entry.update(file=saved.relative_to(directory).as_posix(), sha256=digest(saved))
        entries.append(entry)
    atomic_json(directory / "backup.json", {
        "version": 1, "root": str(root), "purpose": purpose,
        "scope": "settings" if settings_only else "full", "entries": entries,
        "recording_roots": [str(path) for path in recordings.values()]})
    return identifier


def create_backup(root, paths):
    root = checked_path(root)
    with installation_lock(root, "maintenance"):
        _no_pending(root)
        return _create_backup(root, paths)


def read_backup(root, identifier):
    root = checked_path(root)
    directory = backup_directory(root, identifier)
    document = read_json(safe_path(directory, "backup.json"))
    if (not isinstance(document, dict)
            or set(document) != {"version", "root", "purpose", "scope", "entries", "recording_roots"}
            or type(document["version"]) is not int or document["version"] != 1
            or not isinstance(document["root"], str) or not Path(document["root"]).is_absolute()
            or not _same_path(document["root"], root)
            or not isinstance(document["scope"], str) or document["scope"] not in {"full", "settings"}
            or not isinstance(document["purpose"], str)
            or document["purpose"] not in {"manual", "pre-update", "before-restore"}
            or not isinstance(document["entries"], list)
            or not isinstance(document["recording_roots"], list)):
        raise DeploymentError("BACKUP_INVALID")
    recordings = []
    for name in document["recording_roots"]:
        if not isinstance(name, str) or not Path(name).is_absolute():
            raise DeploymentError("BACKUP_INVALID")
        recordings.append(checked_path(name))
    if len({str(path) for path in recordings}) != len(recordings):
        raise DeploymentError("BACKUP_INVALID")
    targets, saved_names, names, roles = set(), set(), set(), []
    file_targets = []
    for entry in document["entries"]:
        if (not isinstance(entry, dict) or set(entry) != {"role", "target", "name", "kind", "file", "sha256"}
                or not isinstance(entry["role"], str) or entry["role"] not in _FILE_ROLES | {"code"}
                or not isinstance(entry["kind"], str) or entry["kind"] not in {"file", "sqlite", "absent"}
                or not isinstance(entry["target"], str) or not Path(entry["target"]).is_absolute()):
            raise DeploymentError("BACKUP_INVALID")
        role, kind = entry["role"], entry["kind"]
        target = checked_path(entry["target"])
        identity = str(target)
        if identity in targets:
            raise DeploymentError("BACKUP_TARGET_INVALID")
        targets.add(identity)
        roles.append(role)
        if role == "code":
            _code_name(entry["name"])
            name = entry["name"].casefold()
            missing_entrypoint = (document["purpose"] == "before-restore" and entry["name"] == "main.py"
                                  and kind == "absent")
            if ((kind != "file" and not missing_entrypoint) or name in names
                    or not _same_path(target, safe_path(root, entry["name"]))):
                raise DeploymentError("BACKUP_INVALID")
            names.add(name)
        else:
            if entry["name"] is not None or (role == "database" and kind not in {"sqlite", "absent"}):
                raise DeploymentError("BACKUP_INVALID")
            if role != "database" and kind == "sqlite":
                raise DeploymentError("BACKUP_INVALID")
            if role == "dotenv" and not _same_path(target, root / ".env"):
                raise DeploymentError("BACKUP_TARGET_INVALID")
            if role == "runtime" and not _same_path(target, root / "data/deployment/runtime.json"):
                raise DeploymentError("BACKUP_TARGET_INVALID")
            file_targets.append((role, target))
        if kind == "absent":
            if entry["file"] is not None or entry["sha256"] is not None:
                raise DeploymentError("BACKUP_INVALID")
        else:
            if (not isinstance(entry["file"], str) or not re.fullmatch(r"files/(?:0|[1-9][0-9]*)", entry["file"])
                    or entry["file"].casefold() in saved_names
                    or not isinstance(entry["sha256"], str) or not _HASH.fullmatch(entry["sha256"])):
                raise DeploymentError("BACKUP_INVALID")
            saved_names.add(entry["file"].casefold())
            saved = safe_path(directory, entry["file"])
            if not saved.is_file() or digest(saved) != entry["sha256"]:
                raise DeploymentError("BACKUP_HASH_MISMATCH")
            if kind == "sqlite":
                with closing(sqlite3.connect(saved.as_uri() + "?mode=ro", uri=True)) as db:
                    _integrity(db)
    if document["scope"] == "full":
        if (not {"database", "dotenv", "runtime"}.issubset(roles) or "main.py" not in names or not recordings
                or roles.count("dotenv") != 1 or roles.count("runtime") != 1):
            raise DeploymentError("BACKUP_INVALID")
        for name in names:
            if any(parent.as_posix() in names for parent in PurePosixPath(name).parents):
                raise DeploymentError("BACKUP_INVALID")
    elif (set(roles) - _SETTINGS_ROLES or roles.count("dotenv") != 1):
        raise DeploymentError("BACKUP_INVALID")
    _validate_layout(root, file_targets, recordings)
    return document


def _pending(root):
    return safe_path(root, "data/deployment/pending.json")


def _no_pending(root):
    if _pending(root).exists():
        raise DeploymentError("RECOVERY_REQUIRED")


def _invalidate_bytecode(root, name):
    path = safe_path(root, name)
    if path.suffix == ".py":
        cache = path.parent / "__pycache__"
        if cache.is_symlink() or cache.is_junction():
            raise DeploymentError("REPARSE_PATH")
        if cache.is_dir():
            for compiled in cache.glob(path.stem + ".*.pyc"):
                compiled.unlink()
            _remove_empty_directory(cache)


def _remove_empty_directory(path):
    try:
        path.rmdir()
    except OSError as error:
        if error.errno not in {errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST}:
            raise


def _install_recovery(root):
    """Publish a complete immutable rescue version without replacing its predecessor."""
    source = checked_path(__file__).parent.parent
    rescue = safe_path(root, "data/deployment/recovery")
    identifier = uuid.uuid4().hex
    version = safe_path(rescue, identifier)
    version.mkdir(parents=True)
    for name in ("app/installation_guard.py", "tools/deployment_state.py", "tools/deploy_recover.py",
                 "tools/deployment_probe.py", "tools/deployment_models.py", "app/__init__.py"):
        atomic_copy(safe_path(source, name), safe_path(version, name))
    atomic_bytes(safe_path(version, "tools/__init__.py"), b"")
    atomic_json(safe_path(rescue, "current.json"), {"version": 1, "path": identifier})


def _clear_empty_product_directory(path):
    """Finish interrupted pruning, retaining every unmanaged file/directory."""
    directories = []
    for parent, dirs, _ in os.walk(path, followlinks=False, onerror=_raise_walk_error):
        parent = Path(parent)
        for name in dirs:
            checked_path(parent / name)  # Reject junctions before walk can descend.
        kept = []
        for name in dirs:
            if name == "__pycache__":
                _remove_empty_directory(parent / name)
            elif not name.startswith("."):
                kept.append(name)
        dirs[:] = kept
        directories.append(parent)
    for directory in reversed(directories[1:]):
        _remove_empty_directory(directory)
    path.rmdir()  # Nonempty caches, hidden directories and all files block cutover.


def _prune_product(root, before, incoming):
    """Remove only inventoried obsolete files and empty conflicting directories."""
    directories = set()
    for name in before:
        if name in incoming:
            continue
        path = safe_path(root, name)
        _invalidate_bytecode(root, name)
        path.unlink()
        for parent in path.parents:
            if parent == root or parent.parent == root:
                break
            directories.add(parent)
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        _remove_empty_directory(directory)
    for name in incoming:
        path = safe_path(root, name)
        if path.is_dir():
            _clear_empty_product_directory(path)


def activate(root, release, runtime, profile, paths, *, manifest_source=None,
             dotenv_source=None, precommit=None, prepare_assets=None):
    root = checked_path(root)
    with installation_lock(root, "maintenance"):
        _no_pending(root)
        if precommit is not None:
            precommit()
        files = validate_release(release) if release is not None else None
        if runtime is not None:
            runtime = checked_path(runtime)
            if (profile not in {"cpu", "nvidia"} or not runtime.is_relative_to(root / ".runtimes")
                    or not runtime.is_file()):
                raise DeploymentError("RUNTIME_INVALID")
        targets = _targets(root, paths)
        _validate_layout(root, list(targets.items()), _recordings(paths))
        if manifest_source is not None and not paths.get("manifest"):
            raise DeploymentError("MANIFEST_DESTINATION_MISSING")
        before = product_files(root) if files is not None else {}
        backup = _create_backup(root, paths, purpose="pre-update")
        _install_recovery(root)
        # Marker is durable before ANY product/config/DB replacement.
        atomic_json(_pending(root), {"version": 1, "operation": "activate", "backup": backup})
        if prepare_assets is not None:
            prepare_assets()
        if files is not None:
            _prune_product(root, before, files)
            for name in files:
                if before.get(name) != files[name]:
                    atomic_copy(safe_path(release, name), safe_path(root, name))
                _invalidate_bytecode(root, name)
        if manifest_source is not None:
            atomic_copy(manifest_source, targets["manifest"])
        if dotenv_source is not None:
            atomic_copy(dotenv_source, root / ".env")
        if runtime is not None:
            atomic_json(root / "data/deployment/runtime.json", {
                "version": 1, "profile": profile, "python": runtime.relative_to(root).as_posix()})
        _pending(root).unlink()
        return backup


def _remove_database(path):
    # Let SQLite retire its own sidecars; another open client makes this fail.
    with closing(sqlite3.connect(path, timeout=1)) as db:
        if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
            raise DeploymentError("DATABASE_BUSY")
        db.execute("PRAGMA journal_mode=DELETE").fetchone()
    if Path(str(path) + "-wal").exists() or Path(str(path) + "-shm").exists():
        raise DeploymentError("DATABASE_BUSY")
    path.unlink()


def _restore(root, identifier, document, *, settings_only=False, recording_roots=()):
    directory = backup_directory(root, identifier)
    selected = [entry for entry in document["entries"]
                if not settings_only or entry["role"] in _SETTINGS_ROLES]
    recordings = [checked_path(path) for path in (*document["recording_roots"], *recording_roots)]
    targets = [(entry["role"], checked_path(entry["target"]))
               for entry in selected if entry["role"] != "code"]
    _validate_layout(root, targets, recordings)
    if not settings_only:
        names = {entry["name"] for entry in selected if entry["role"] == "code"}
        before = product_files(root)
        _prune_product(root, before, names)
    for entry in selected:
        target = checked_path(entry["target"])
        if entry["role"] == "code":
            target = safe_path(root, entry["name"])
        if entry["kind"] == "absent":
            if target.exists():
                if entry["role"] == "database":
                    _remove_database(target)
                else:
                    target.unlink()
        elif entry["kind"] == "sqlite":
            sqlite_copy(safe_path(directory, entry["file"]), target)
        else:
            if entry["role"] != "code" or before.get(entry["name"]) != entry["sha256"]:
                atomic_copy(safe_path(directory, entry["file"]), target)
        if entry["role"] == "code":
            _invalidate_bytecode(root, entry["name"])


def _restore_transaction(root, identifier, *, current_paths=None, settings_only=False, recovering=False):
    root = checked_path(root)
    with installation_lock(root, "maintenance"):
        recordings = []
        if recovering:
            pending = read_json(_pending(root))
            if (not isinstance(pending, dict) or type(pending.get("version")) is not int
                    or pending["version"] != 1 or not isinstance(pending.get("operation"), str)
                    or pending["operation"] not in {"activate", "restore"}):
                raise DeploymentError("RECOVERY_RECORD_INVALID")
            if pending["operation"] == "activate":
                if set(pending) != {"version", "operation", "backup"}:
                    raise DeploymentError("RECOVERY_RECORD_INVALID")
                settings_only = False
                preserved = identifier = pending["backup"]
            else:
                if (set(pending) != {"version", "operation", "backup", "preserved", "settings_only"}
                        or type(pending["settings_only"]) is not bool):
                    raise DeploymentError("RECOVERY_RECORD_INVALID")
                identifier, preserved = pending["backup"], pending["preserved"]
                settings_only = pending["settings_only"]
                preservation = read_backup(root, preserved)
                if (preservation["scope"] != ("settings" if settings_only else "full")
                        or preservation["purpose"] != "before-restore" or preserved == identifier):
                    raise DeploymentError("RECOVERY_RECORD_INVALID")
                recordings = [Path(path) for path in preservation["recording_roots"]]
        else:
            _no_pending(root)
        document = read_backup(root, identifier)
        if document["scope"] == "settings" and not settings_only:
            raise DeploymentError("SETTINGS_BACKUP_CANNOT_RESTORE_APPLICATION")
        if not settings_only and not any(
                entry["role"] == "code" and entry["name"] == "main.py" and entry["kind"] == "file"
                for entry in document["entries"]):
            raise DeploymentError("BACKUP_ENTRYPOINT_MISSING")
        if recovering and pending["operation"] == "activate" and document["purpose"] != "pre-update":
            raise DeploymentError("RECOVERY_RECORD_INVALID")
        if recovering and pending["operation"] == "restore":
            preserved_targets = {(_identity(entry["target"]), entry["role"] == "database")
                                 for entry in preservation["entries"] if entry["role"] != "code"}
            overwritten = {(_identity(entry["target"]), entry["role"] == "database")
                           for entry in document["entries"] if entry["role"] != "code"
                           and (not settings_only or entry["role"] in _SETTINGS_ROLES)}
            if not overwritten.issubset(preserved_targets):
                raise DeploymentError("RECOVERY_RECORD_INVALID")
        if not recovering:
            selected = [entry for entry in document["entries"]
                        if entry["role"] != "code" and (not settings_only or entry["role"] in _SETTINGS_ROLES)]
            historical = [(entry["role"], checked_path(entry["target"])) for entry in selected]
            if settings_only:
                paths = {}
            else:
                paths = current_paths() if callable(current_paths) else current_paths
                _targets(root, paths)  # A failed/unavailable current configuration is never guessed.
            preserved = _create_backup(
                root, paths, purpose="before-restore", settings_only=settings_only,
                extra_targets=historical,
                recording_roots=[Path(path) for path in document["recording_roots"]])
            preservation = read_backup(root, preserved)
            recordings = [Path(path) for path in preservation["recording_roots"]]
            _install_recovery(root)
            atomic_json(_pending(root), {"version": 1, "operation": "restore", "backup": identifier,
                                        "preserved": preserved, "settings_only": settings_only})
        _restore(root, identifier, document, settings_only=settings_only, recording_roots=recordings)
        _pending(root).unlink()
        return preserved


def restore_backup(root, identifier, *, current_paths):
    return _restore_transaction(root, identifier, current_paths=current_paths)


def restore_settings(root, identifier):
    return _restore_transaction(root, identifier, settings_only=True)


def recover(root):
    return _restore_transaction(root, None, recovering=True)
