"""Private, bounded on-disk material owned by one collection writer.

Only the flat ``nmcrop-<key>.fcm`` and ``nmcrop-<key>.tmp`` namespaces are
reserved. The configured directory must not be shared with another writer.
The DB owner binds the root and reconciles it before serving rows, deletes
new objects after SQL rollback and replaced objects only after SQL commit.
"""

import errno
import hashlib
import io
import os
import re
import shutil
import stat
import struct
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
from PIL import Image

_KEY = re.compile(r"[0-9a-f]{32}\Z")
_OWNED = re.compile(r"nmcrop-([0-9a-f]{32})\.(fcm|tmp)\Z")
_MARKER_PREFIX = "nmcrop-owner-v1-"
_MAGIC = b"NMFACE1\0"
# The pixel digest is for deduplication; the two byte digests independently
# protect JPEG and vector reads without forcing either to fetch the other.
_HEADER = struct.Struct("<8sI32s32s32s")
_VECTOR_DTYPE = np.dtype("<f4")
_VECTOR_BYTES = 512 * _VECTOR_DTYPE.itemsize
_OVERHEAD = _HEADER.size + _VECTOR_BYTES
_MAX_JPEG_BYTES = 32 * 1024
_MIN_OBJECT_BYTES = _OVERHEAD + 4
_MAX_OBJECT_BYTES = _OVERHEAD + _MAX_JPEG_BYTES


class MaterialError(Exception):
    """Material cannot be stored or retrieved."""


class InvalidMaterial(MaterialError, ValueError):
    """Malformed key or material; do not retry the input."""


class MaterialFull(MaterialError):
    def __init__(self, size_bytes: int):
        self.size_bytes = size_bytes
        super().__init__("Face material quota or disk reserve reached")


class MaterialUnavailable(MaterialError):
    """Filesystem access failed; the underlying path must not be exposed."""


class _InvalidObject(MaterialUnavailable):
    """Missing, unsafe or corrupt file; not a transient read error."""


class _UnsafePath(OSError):
    pass


@dataclass(frozen=True, slots=True)
class MaterialInfo:
    key: str
    size_bytes: int
    crop_sha256: str


@dataclass(frozen=True, slots=True)
class FaceMaterial:
    jpeg: bytes
    vector: np.ndarray


@dataclass(frozen=True, slots=True)
class ReconcileResult:
    missing_keys: frozenset[str]
    failed_deletions: int


def _name(key: str) -> str:
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise InvalidMaterial("Invalid face material key")
    return f"nmcrop-{key}.fcm"


def _safe_file(st: os.stat_result) -> bool:
    return (stat.S_ISREG(st.st_mode) and st.st_nlink == 1
            and not (getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _create_file = _kernel.CreateFileW
    _create_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                             wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _create_file.restype = wintypes.HANDLE
    _close_handle = _kernel.CloseHandle
    _close_handle.argtypes = (wintypes.HANDLE,)
    _file_info = _kernel.GetFileInformationByHandleEx
    _file_info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _file_info.restype = wintypes.BOOL
    _move_file = _kernel.MoveFileExW
    _move_file.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
    _move_file.restype = wintypes.BOOL
    _final_path = _kernel.GetFinalPathNameByHandleW
    _final_path.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
    _final_path.restype = wintypes.DWORD
    _INVALID_HANDLE = wintypes.HANDLE(-1).value

    def _win_open(path: Path, *, directory: bool, inspect: bool = False, canonical: bool = False) -> int:
        # Do not follow the final component. A directory handle denies rename
        # or deletion for as long as that directory is used for path traversal.
        access = 0x0080 if directory or inspect else 0x80000000  # FILE_READ_ATTRIBUTES / GENERIC_READ
        share = 3 if directory or inspect else 1  # FILE_SHARE_READ | [FILE_SHARE_WRITE], never DELETE
        flags = 0x02200000  # FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT
        handle = _create_file(str(path), access, share, None, 3, flags, None)  # OPEN_EXISTING
        if handle == _INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            tag_info = (wintypes.DWORD * 2)()
            if not _file_info(handle, 9, ctypes.byref(tag_info), ctypes.sizeof(tag_info)):
                raise ctypes.WinError(ctypes.get_last_error())
            attrs = tag_info[0]  # FILE_ATTRIBUTE_TAG_INFO.FileAttributes
            if (attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    or bool(attrs & stat.FILE_ATTRIBUTE_DIRECTORY) != directory):
                raise _UnsafePath("Unsafe material path")
            if canonical or not directory:
                # DOS lookup is case-insensitive and can resolve short names.
                # Do not let a canonical key read or delete a foreign alias.
                resolved = ctypes.create_unicode_buffer(max(260, len(str(path)) + 5))
                required = _final_path(handle, resolved, len(resolved), 0)
                if required >= len(resolved):
                    resolved = ctypes.create_unicode_buffer(required)
                    required = _final_path(handle, resolved, len(resolved), 0)
                if not required or required >= len(resolved):
                    raise ctypes.WinError(ctypes.get_last_error())
                if resolved.value.rsplit("\\", 1)[-1] != path.name:
                    raise _UnsafePath("Noncanonical material filename")
            return handle
        except BaseException:
            _close_handle(handle)
            raise


class _Root:
    """A no-follow directory for one operation, pinned against path replacement."""

    def __init__(self, path: Path, fd: int | None):
        self.path = path
        self.fd = fd

    @classmethod
    @contextmanager
    def open(cls, path: Path, *, create: bool = False):
        with ExitStack() as stack:
            if os.name == "nt":
                current = Path(path.anchor)
                stack.callback(_close_handle, _win_open(current, directory=True))
                for part in path.parts[1:]:
                    current /= part
                    try:
                        handle = _win_open(current, directory=True)
                    except FileNotFoundError:
                        if not create:
                            raise
                        try:
                            current.mkdir(mode=0o700)
                        except FileExistsError:
                            pass
                        handle = _win_open(current, directory=True)
                    stack.callback(_close_handle, handle)
                yield cls(path, None)
            else:
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                fd = os.open(path.anchor, flags)
                stack.callback(os.close, fd)
                for part in path.parts[1:]:
                    try:
                        child = os.open(part, flags, dir_fd=fd)
                    except FileNotFoundError:
                        if not create:
                            raise
                        try:
                            os.mkdir(part, mode=0o700, dir_fd=fd)
                        except FileExistsError:
                            pass
                        child = os.open(part, flags, dir_fd=fd)
                    stack.callback(os.close, child)
                    fd = child
                yield cls(path, fd)

    def require_marker(self, name: str) -> None:
        if self.fd is None:
            _close_handle(_win_open(self.path / name, directory=True, canonical=True))
        else:
            os.close(os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self.fd))

    def make_marker(self, name: str) -> None:
        if self.fd is None:
            (self.path / name).mkdir(mode=0o700)
        else:
            os.mkdir(name, mode=0o700, dir_fd=self.fd)
        self.sync()

    def rename_marker(self, old: str, new: str) -> None:
        # One atomic rename: an interruption can never leave two ownership markers.
        if self.fd is None:
            os.rename(self.path / old, self.path / new)
        else:
            os.rename(old, new, src_dir_fd=self.fd, dst_dir_fd=self.fd)
        self.sync()

    def identity(self) -> tuple[int, int]:
        st = os.fstat(self.fd) if self.fd is not None else self.path.lstat()
        return st.st_dev, st.st_ino

    def names(self):
        with os.scandir(self.fd if self.fd is not None else self.path) as entries:
            for entry in entries:
                yield entry.name

    def lstat(self, name: str) -> os.stat_result:
        if self.fd is None:
            path = self.path / name
            handle = _win_open(path, directory=False, inspect=True)
            try:
                return path.lstat()
            finally:
                _close_handle(handle)
        return os.stat(name, dir_fd=self.fd, follow_symlinks=False)

    def open_read(self, name: str) -> int:
        if self.fd is not None:
            return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
        handle = _win_open(self.path / name, directory=False)
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
        except BaseException:
            _close_handle(handle)
            raise

    def create(self, name: str) -> int:
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        if self.fd is None:
            return os.open(self.path / name, flags | os.O_BINARY, 0o600)
        return os.open(name, flags | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)

    def publish(self, staging: str, final: str) -> None:
        if self.fd is None:
            # MOVEFILE_WRITE_THROUGH without REPLACE_EXISTING.
            if not _move_file(str(self.path / staging), str(self.path / final), 8):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            os.rename(staging, final, src_dir_fd=self.fd, dst_dir_fd=self.fd)

    def sync(self) -> None:
        if self.fd is not None:
            os.fsync(self.fd)

    def unlink(self, name: str) -> None:
        if self.fd is None:
            (self.path / name).unlink()
        else:
            os.unlink(name, dir_fd=self.fd)

    def free_bytes(self) -> int:
        if self.fd is None:
            return shutil.disk_usage(self.path).free
        st = os.fstatvfs(self.fd)
        return st.f_bavail * st.f_frsize


def _absolute_root(root: str | os.PathLike[str]) -> Path:
    path = Path(root).absolute()
    if (".." in path.parts or path == Path(path.anchor) or not path.is_absolute()
            or (os.name == "nt" and (not re.fullmatch(r"[a-zA-Z]:", path.drive)
                or any(":" in part or part.endswith((".", " ")) for part in path.parts[1:])))):
        raise MaterialUnavailable("Invalid face material directory")
    return path


def _one_jpeg(jpeg: bytes, *, portable: bool = False) -> bool:
    """Walk JPEG framing and, for transfers, allow only image data and a bare JFIF header."""
    offset = 2
    count = len(jpeg)
    entropy = False
    while offset < count:
        if entropy:
            offset = jpeg.find(b"\xff", offset)
            if offset < 0:
                return False
        elif jpeg[offset] != 0xff:
            return False
        while offset < count and jpeg[offset] == 0xff:
            offset += 1
        if offset == count:
            return False
        marker = jpeg[offset]
        offset += 1
        if entropy and (marker == 0 or 0xd0 <= marker <= 0xd7):
            continue
        if marker == 0xd9:
            return offset == count
        if marker in (0, 0xd8) or offset + 2 > count:
            return False
        length = jpeg[offset] * 256 + jpeg[offset + 1]
        if length < 2 or offset + length > count:
            return False
        if portable:
            if marker == 0xe0:
                # One first JFIF 1.x segment with no embedded thumbnail or extension.
                if (offset != 4 or length != 16 or jpeg[offset + 2:offset + 8] != b"JFIF\x00\x01"
                        or jpeg[offset + 8] > 2 or jpeg[offset + 9] > 2
                        or jpeg[offset + 14:offset + 16] != b"\x00\x00"):
                    return False
            elif marker not in (0xc0, 0xc1, 0xc2, 0xc4, 0xda, 0xdb, 0xdd):
                return False
        offset += length
        entropy = marker == 0xda
    return False


@contextmanager
def _crop_image(jpeg: bytes | None, *, portable: bool = False):
    if (not isinstance(jpeg, bytes) or not 4 <= len(jpeg) <= _MAX_JPEG_BYTES
            or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9")
            or not _one_jpeg(jpeg, portable=portable)):
        raise InvalidMaterial("Invalid face JPEG")
    try:
        with Image.open(io.BytesIO(jpeg), formats=("JPEG",)) as image:
            if image.size != (112, 112) or image.mode not in ("RGB", "L"):
                raise InvalidMaterial("Face JPEG must be 112x112 RGB or grayscale")
            yield image
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise InvalidMaterial("Invalid face JPEG") from None


def _crop_digest(jpeg: bytes) -> bytes:
    with _crop_image(jpeg) as image:
        pixels = image if image.mode == "RGB" else image.convert("RGB")
        return hashlib.sha256(pixels.tobytes()).digest()


def validate_portable_face_jpeg(jpeg: bytes | None) -> None:
    """Reject private metadata, extra bytes and non-decodable aligned crops."""
    with _crop_image(jpeg, portable=True) as image:
        image.load()


def _vector_bytes(vector: bytes | np.ndarray) -> bytes:
    if isinstance(vector, np.ndarray) and vector.shape == (512,) and vector.dtype.kind == "f" and vector.dtype.itemsize == 4:
        vector = vector.astype(_VECTOR_DTYPE, copy=False).tobytes()
    if not isinstance(vector, bytes) or len(vector) != _VECTOR_BYTES:
        raise InvalidMaterial("Face vector must have 512 float32 values")
    values = np.frombuffer(vector, dtype=_VECTOR_DTYPE)
    if (not np.isfinite(values).all() or values.min() < -1.001 or values.max() > 1.001
            or abs(float(np.linalg.norm(values)) - 1.0) > 1e-3):
        raise InvalidMaterial("Face vector must be finite and normalized")
    return vector


def _write(fd: int, data: bytes) -> None:
    chunk = memoryview(data)
    while chunk:
        size = os.write(fd, chunk)
        if not size:
            raise OSError("Short material write")
        chunk = chunk[size:]


class FaceMaterialStore:
    def __init__(self, root: str | os.PathLike[str], *, max_bytes: int, min_free_bytes: int):
        if max_bytes < 0 or min_free_bytes < 0:
            raise ValueError("Material byte limits cannot be negative")
        self._path = _absolute_root(root)
        self._max_bytes = max_bytes
        self._min_free_bytes = min_free_bytes
        self._lock = threading.Lock()
        self._pending: OrderedDict[str, None] = OrderedDict()
        self._binding: tuple[tuple[int, int], str] | None = None
        self._sizes: dict[str, int] = {}
        self._used = 0

    def bind(self, database_id: str, *, allow_create: bool = False) -> None:
        """Attest this root before exposing or reconciling any database reference.

        The caller persists the UUID before first binding. Directory creation
        is atomic, so an interrupted initial bind can reopen the same marker.
        An existing database never recreates a missing marker. If the folder was
        copied or restored (new device/inode), it is accepted only when its sole
        ownership marker is this database's: that marker is renamed atomically
        to the current identity. Reconcile still verifies every referenced object.
        """
        try:
            database_uuid = UUID(database_id)
        except (ValueError, TypeError, AttributeError):
            raise MaterialUnavailable("Invalid face material database identity") from None
        if database_id not in (database_uuid.hex, str(database_uuid)) or not database_uuid.int:
            raise MaterialUnavailable("Invalid face material database identity")
        try:
            with self._lock, _Root.open(self._path, create=allow_create) as folder:
                identity = folder.identity()
                if not identity[1]:
                    raise _UnsafePath("Filesystem does not provide material directory identity")
                marker = f"{_MARKER_PREFIX}{database_uuid.hex}-{identity[0]:x}-{identity[1]:x}"
                binding = identity, marker
                if self._binding is not None and self._binding != binding:
                    raise _UnsafePath("Face material binding changed")
                try:
                    folder.require_marker(marker)
                except FileNotFoundError:
                    if self._binding is not None:
                        raise
                    if allow_create:
                        with closing(folder.names()) as names:
                            if next(names, None) is not None:
                                raise _UnsafePath("Face material directory is not empty")
                        folder.make_marker(marker)
                    else:
                        self._adopt_restored(folder, database_uuid.hex, marker)
                sizes = self._scan(folder, marker=marker)
                self._sizes = sizes
                self._used = sum(sizes.values())
                self._binding = binding
        except OSError:
            raise MaterialUnavailable("Face material directory is unavailable or belongs to a different database") from None

    @staticmethod
    def _adopt_restored(folder: _Root, owner: str, marker: str) -> None:
        owned = re.compile(rf"{re.escape(_MARKER_PREFIX)}{owner}-[0-9a-f]+-[0-9a-f]+\Z")
        markers = [name for name in folder.names() if name.startswith(_MARKER_PREFIX)]
        if len(markers) != 1 or not owned.fullmatch(markers[0]):
            raise _UnsafePath("Face material ownership is missing, foreign or ambiguous")
        folder.require_marker(markers[0])  # A real, canonical, non-link directory.
        folder.rename_marker(markers[0], marker)

    @contextmanager
    def _folder(self):
        if self._binding is None:
            raise _UnsafePath("Face material directory is not bound")
        identity, marker = self._binding
        with _Root.open(self._path) as folder:
            if folder.identity() != identity:
                raise _UnsafePath("Face material directory replaced")
            folder.require_marker(marker)
            yield folder

    @staticmethod
    def _scan(folder: _Root, *, marker: str) -> dict[str, int]:
        sizes = {}
        marker_seen = False
        for name in folder.names():
            if name.startswith(_MARKER_PREFIX):
                if name != marker:
                    raise _UnsafePath("Conflicting face material directory ownership")
                marker_seen = True
                continue
            if _OWNED.fullmatch(name):
                try:
                    st = folder.lstat(name)
                except (FileNotFoundError, _UnsafePath):
                    continue
                if _safe_file(st):
                    # A failed write may leave an empty name. Charge a small
                    # minimum so these remnants cannot grow without bound.
                    sizes[name] = max(_MIN_OBJECT_BYTES, st.st_size)
        if not marker_seen:
            raise _UnsafePath("Face material ownership marker disappeared")
        return sizes

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used

    @staticmethod
    def estimate_bytes(jpeg_size: int) -> int:
        return _OVERHEAD + jpeg_size

    def _check_capacity(self, folder: _Root, size_bytes: int) -> None:
        if (size_bytes > self._max_bytes - self._used
                or size_bytes > folder.free_bytes() - self._min_free_bytes):
            raise MaterialFull(size_bytes)

    def check_capacity(self, size_bytes: int) -> None:
        """Check a complete object's reservation size, without creating a file."""
        if not _MIN_OBJECT_BYTES <= size_bytes <= _MAX_OBJECT_BYTES:
            raise InvalidMaterial("Invalid face material size")
        try:
            with self._lock, self._folder() as folder:
                self._check_capacity(folder, size_bytes)
        except OSError:
            raise MaterialUnavailable("Face material directory unavailable") from None

    def probe_write(self, size_bytes: int) -> None:
        """Exercise the real write, sync, rename and deletion paths for recovery."""
        if not _MIN_OBJECT_BYTES <= size_bytes <= _MAX_OBJECT_BYTES:
            raise InvalidMaterial("Invalid face material size")
        self._publish((bytes(size_bytes),), size_bytes, probe=True)

    def put(self, jpeg: bytes, vector: bytes | np.ndarray) -> MaterialInfo:
        """Publish an object. The writer removes it if publishing the DB row fails."""
        crop_hash = _crop_digest(jpeg)
        vector = _vector_bytes(vector)
        size = self.estimate_bytes(len(jpeg))
        header = _HEADER.pack(_MAGIC, len(jpeg), crop_hash, hashlib.sha256(jpeg).digest(),
                              hashlib.sha256(vector).digest())
        key = self._publish((header, vector, jpeg), size)
        return MaterialInfo(key, size, crop_hash.hex())

    def _publish(self, chunks: tuple[bytes, ...], size: int, *, probe: bool = False) -> str:
        key = uuid4().hex
        final = _name(key)
        staging = final.removesuffix(".fcm") + ".tmp"
        try:
            with self._lock, self._folder() as folder:
                self._check_capacity(folder, size)
                try:
                    folder.lstat(final)
                except FileNotFoundError:
                    pass
                else:
                    raise MaterialUnavailable("Face material key collision")
                fd = folder.create(staging)
                self._sizes[staging] = size
                self._used += size
                owned = staging
                published = False
                try:
                    try:
                        for data in chunks:
                            _write(fd, data)
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    folder.publish(staging, final)
                    owned = final
                    del self._sizes[staging]
                    self._sizes[final] = size
                    folder.sync()
                    if folder.free_bytes() < self._min_free_bytes:
                        raise MaterialFull(size)
                    published = True
                    if probe and not self._delete_file(folder, final):
                        raise MaterialUnavailable("Face material probe cleanup failed")
                finally:
                    if not published:
                        self._delete_file(folder, owned)
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
                raise MaterialFull(size) from None
            raise MaterialUnavailable("Face material write failed") from None
        return key

    def _delete_file(self, folder: _Root, name: str) -> bool:
        try:
            st = folder.lstat(name)
            if not _safe_file(st):
                self._pending[name] = None
                return False
            folder.unlink(name)
        except FileNotFoundError:
            pass
        except OSError:
            self._pending[name] = None
            return False
        self._used -= self._sizes.pop(name, 0)
        self._pending.pop(name, None)
        return True

    def delete(self, key: str) -> bool:
        """Idempotent after DB commit/rollback; an inaccessible file is retried."""
        name = _name(key)
        with self._lock:
            if self._binding is None:
                return False
            try:
                with self._folder() as folder:
                    return self._delete_file(folder, name)
            except OSError:
                self._pending[name] = None
                return False

    def retry_deletes(self, *, limit: int = 32) -> int:
        """Retry a bounded FIFO batch, placing each failed attempt at the tail."""
        if limit < 0:
            raise ValueError("Deletion retry limit cannot be negative")
        with self._lock:
            if limit and self._pending:
                try:
                    with self._folder() as folder:
                        for _ in range(min(limit, len(self._pending))):
                            name, _ = self._pending.popitem(last=False)
                            self._delete_file(folder, name)
                except OSError:
                    pass
            return len(self._pending)

    @staticmethod
    @contextmanager
    def _object(folder: _Root, key: str, expected_bytes: int | None):
        name = _name(key)
        try:
            before = folder.lstat(name)
            if (not _safe_file(before) or not _MIN_OBJECT_BYTES <= before.st_size <= _MAX_OBJECT_BYTES
                    or (expected_bytes is not None and before.st_size != expected_bytes)):
                raise _InvalidObject("Unsafe or incorrectly sized face material")
            fd = folder.open_read(name)
        except (FileNotFoundError, _UnsafePath):
            raise _InvalidObject("Missing or unsafe face material") from None
        try:
            stream = os.fdopen(fd, "rb", buffering=0)
        except BaseException:
            os.close(fd)
            raise
        with stream:
            after = os.fstat(fd)
            if not _safe_file(after) or not os.path.samestat(before, after) or before.st_size != after.st_size:
                raise _InvalidObject("Face material changed while opening")
            header = stream.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise _InvalidObject("Truncated face material")
            magic, jpeg_size, crop_hash, jpeg_hash, vector_hash = _HEADER.unpack(header)
            if magic != _MAGIC or jpeg_size + _OVERHEAD != after.st_size:
                raise _InvalidObject("Malformed face material header")
            yield stream, jpeg_size, crop_hash, jpeg_hash, vector_hash

    @staticmethod
    def _payload(stream, size: int, digest: bytes) -> bytes:
        payload = stream.read(size)
        if len(payload) != size or hashlib.sha256(payload).digest() != digest:
            raise _InvalidObject("Corrupt face material")
        return payload

    @contextmanager
    def _read_object(self, key: str, expected_bytes: int | None):
        try:
            with self._lock, self._folder() as folder, self._object(folder, key, expected_bytes) as obj:
                yield obj
        except OSError:
            raise MaterialUnavailable("Face material read failed") from None

    def require_available(self) -> None:
        """Verify the bound directory and ownership marker without touching any object."""
        try:
            with self._lock, self._folder():
                pass
        except OSError:
            raise MaterialUnavailable("Face material directory unavailable") from None

    def metadata(self, key: str, *, expected_bytes: int | None = None) -> MaterialInfo:
        """Read only the validated header; payload checksums are checked on read."""
        with self._read_object(key, expected_bytes) as (_, jpeg_size, crop_hash, _, _):
            return MaterialInfo(key, self.estimate_bytes(jpeg_size), crop_hash.hex())

    def read_jpeg(self, key: str, *, expected_bytes: int | None = None) -> bytes:
        with self._read_object(key, expected_bytes) as (stream, size, _, jpeg_hash, _):
            stream.seek(_OVERHEAD)
            return self._payload(stream, size, jpeg_hash)

    def read_vector(self, key: str, *, expected_bytes: int | None = None) -> np.ndarray:
        with self._read_object(key, expected_bytes) as (stream, _, _, _, vector_hash):
            return np.frombuffer(self._payload(stream, _VECTOR_BYTES, vector_hash), dtype=_VECTOR_DTYPE)

    def read(self, key: str, *, expected_bytes: int | None = None) -> FaceMaterial:
        with self._read_object(key, expected_bytes) as (stream, size, _, jpeg_hash, vector_hash):
            vector = np.frombuffer(self._payload(stream, _VECTOR_BYTES, vector_hash), dtype=_VECTOR_DTYPE)
            return FaceMaterial(self._payload(stream, size, jpeg_hash), vector)

    def reconcile(self, references: Mapping[str, tuple[int, str]]) -> ReconcileResult:
        """Find DB rows to drop, and clean only reserved staged/unreferenced files.

        Run before serving material, with a stable snapshot of all DB references.
        Referenced corrupt files are retained until the caller commits row removal.
        """
        missing = set()
        try:
            with self._lock, self._folder() as folder:
                self._sizes = self._scan(folder, marker=self._binding[1])
                self._used = sum(self._sizes.values())
                self._pending = OrderedDict.fromkeys(name for name in self._pending if name in self._sizes)
                for key, (size, expected_crop) in references.items():
                    try:
                        self._pending.pop(_name(key), None)
                        with self._object(folder, key, size) as (stream, jpeg_size, crop_hash, jpeg_hash, vector_hash):
                            self._payload(stream, _VECTOR_BYTES, vector_hash)
                            jpeg = self._payload(stream, jpeg_size, jpeg_hash)
                            if crop_hash.hex() != expected_crop or _crop_digest(jpeg) != crop_hash:
                                missing.add(key)
                    except (InvalidMaterial, _InvalidObject):
                        missing.add(key)
                for name in tuple(self._sizes):
                    match = _OWNED.fullmatch(name)
                    if match[2] == "tmp" or match[1] not in references:
                        self._delete_file(folder, name)
                return ReconcileResult(frozenset(missing), len(self._pending))
        except OSError:
            raise MaterialUnavailable("Face material reconciliation failed") from None
