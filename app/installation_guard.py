"""Dependency-free process exclusion and managed-runtime selection.

Lock files are permanent anchors. The OS releases the non-inherited locks on
process death; deleting or replacing an anchor would permit two owners.
"""
import ctypes
import errno
import json
import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path, PurePosixPath


class InstallationBusy(RuntimeError):
    def __init__(self):
        super().__init__("INSTALLATION_BUSY")


class InstallationRecoveryRequired(RuntimeError):
    def __init__(self):
        super().__init__("INSTALLATION_RECOVERY_REQUIRED")


class InstallationConfigurationError(RuntimeError):
    """A safe public code, never the operator's selector contents or path."""


def require_recovered(root: Path) -> None:
    if (Path(root) / "data/deployment/pending.json").exists():
        raise InstallationRecoveryRequired()


@contextmanager
def _file_lock(path):
    try:
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        raise RuntimeError("INSTALLATION_LOCK_UNAVAILABLE") from None
    try:
        try:
            os.set_inheritable(descriptor, False)
            if os.name == "nt":
                import msvcrt
                from ctypes import wintypes

                class Overlapped(ctypes.Structure):
                    _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                                ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                                ("hEvent", wintypes.HANDLE)]

                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel.LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                              wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(Overlapped)]
                kernel.LockFileEx.restype = wintypes.BOOL
                handle = msvcrt.get_osfhandle(descriptor)
                overlapped = Overlapped()
                if not kernel.LockFileEx(handle, 0x00000003, 0, 1, 0, ctypes.byref(overlapped)):
                    if ctypes.get_last_error() in (32, 33):
                        raise InstallationBusy()
                    raise RuntimeError("INSTALLATION_LOCK_UNAVAILABLE")
            else:
                import fcntl
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as error:
                    if error.errno in (errno.EACCES, errno.EAGAIN):
                        raise InstallationBusy() from None
                    raise
        except OSError:
            raise RuntimeError("INSTALLATION_LOCK_UNAVAILABLE") from None
        yield
    finally:
        os.close(descriptor)  # Closing releases the OS lock; never unlink its file.


@contextmanager
def installation_lock(root: Path, role: str = "server"):
    """Acquire immediately, or fail; maintenance takes watcher then server."""
    if role not in ("server", "watcher", "maintenance"):
        raise ValueError("INSTALLATION_ROLE_INVALID")
    root = Path(root)
    if role != "maintenance":
        require_recovered(root)
    directory = root / "data/deployment"
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise RuntimeError("INSTALLATION_LOCK_UNAVAILABLE") from None
    names = ("watcher", "server") if role == "maintenance" else (role,)
    with ExitStack() as stack:
        for name in names:
            stack.enter_context(_file_lock(directory / f"{name}.lock"))
        # Maintenance may have completed or crashed between the first check and
        # acquisition. Its durable pending marker is authoritative in either case.
        if role != "maintenance":
            require_recovered(root)
        yield


class _ServerOwnership:
    def __init__(self, root):
        self.root = root
        self.pid = os.getpid()
        self.active = True


_server_ownership = ContextVar("installation_server_ownership", default=None)


@contextmanager
def server_process_lock(root: Path):
    """Fence bootstrap imports and lifespan with one process-owned server lock.

    Only a live ownership object in this process/context and for this canonical
    root can reuse the lock. Ordinary installation_lock remains non-reentrant;
    neither environment variables nor another root grant startup ownership.
    """
    root = Path(root).resolve()
    owner = _server_ownership.get()
    if owner is not None and owner.active and owner.pid == os.getpid() and owner.root == root:
        require_recovered(root)
        yield
        return
    with installation_lock(root, "server"):
        owner = _ServerOwnership(root)
        token = _server_ownership.set(owner)
        try:
            yield
        finally:
            owner.active = False  # Invalidate even copies retained by async tasks.
            _server_ownership.reset(token)


def selected_python(root: Path) -> Path:
    """Return the selected root-contained runtime; corrupt selection fails shut."""
    root = Path(root).resolve()
    selector = root / "data/deployment/runtime.json"
    try:
        with selector.open("r", encoding="utf-8") as stream:
            text = stream.read(16385)
    except FileNotFoundError:
        if selector.is_symlink():
            raise InstallationConfigurationError("INSTALLATION_SELECTOR_INVALID") from None
        for name in (".venv", "venv"):
            candidate = root / name / "Scripts/python.exe"
            if candidate.is_file():
                return candidate.resolve()
        raise InstallationConfigurationError("INSTALLATION_RUNTIME_MISSING") from None
    except (OSError, UnicodeError):
        raise InstallationConfigurationError("INSTALLATION_SELECTOR_INVALID") from None
    try:
        if len(text) > 16384:
            raise ValueError
        document = json.loads(text)
        if (type(document) is not dict or type(document.get("version")) is not int
                or document["version"] != 1 or document.get("profile") not in ("cpu", "nvidia")):
            raise ValueError
        relative = document.get("python")
        if not isinstance(relative, str) or "\\" in relative or ":" in relative:
            raise ValueError
        parts = relative.split("/")
        if (len(parts) != 4 or parts[0] != ".runtimes" or parts[1] in ("", ".", "..")
                or parts[2:] != ["Scripts", "python.exe"] or PurePosixPath(relative).is_absolute()):
            raise ValueError
        candidate = (root / relative).resolve()
        # Resolve junctions/symlinks too, including .runtimes itself.
        if not candidate.is_relative_to(root / ".runtimes") or not candidate.is_file():
            raise ValueError
        return candidate
    except (ValueError, TypeError, OSError, RecursionError):
        raise InstallationConfigurationError("INSTALLATION_SELECTOR_INVALID") from None
