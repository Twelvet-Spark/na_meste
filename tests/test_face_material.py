"""Local face material contracts using only isolated temporary files."""
import errno
import hashlib
import io
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services import face_material as material


_OWNER = "41b219a8-89aa-4ce6-83e2-94f7dc0f99a9"
_OTHER_OWNER = "f1051339-b6cc-42de-ba26-bbf30c6923e6"


def _jpeg(size=(112, 112), *, format="JPEG", colour=(140, 62, 8)):
    stream = io.BytesIO()
    Image.new("RGB", size, colour).save(stream, format=format)
    return stream.getvalue()


def _refs(*records):
    return {item.key: (item.size_bytes, item.crop_sha256) for item in records}


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.crop = _jpeg()
        self.vector = struct.pack("<512f", 0.6, 0.8, *([0.0] * 510))

    def unbound(self, root=None, *, max_bytes=1 << 20, min_free_bytes=0):
        return material.FaceMaterialStore(root or self.root, max_bytes=max_bytes, min_free_bytes=min_free_bytes)

    def store(self, root=None, **kwargs):
        store = self.unbound(root, **kwargs)
        store.bind(_OWNER, allow_create=True)
        return store

    def files(self, root=None):
        return [path for path in (root or self.root).iterdir() if not path.name.startswith("nmcrop-owner-")]

    def put(self, store):
        return store.put(self.crop, self.vector)

    def only_file(self, root=None):
        path, = self.files(root)
        return path

    def markers(self, root):
        return sorted(path.name for path in root.iterdir() if path.name.startswith("nmcrop-owner-"))

    def snapshot(self, root):
        return sorted((path.name, path.is_dir(), None if path.is_dir() else path.read_bytes())
                      for path in root.iterdir())

    def restored(self, source, name="restored"):
        destination = self.root / name
        shutil.copytree(source, destination)
        return destination

    @staticmethod
    def marker_for(root, owner=_OWNER):
        st = root.lstat()
        return f"nmcrop-owner-v1-{UUID(owner).hex}-{st.st_dev:x}-{st.st_ino:x}"

    def link(self, link, target, *, directory=False):
        try:
            link.symlink_to(target, target_is_directory=directory)
        except OSError as exc:
            if os.name == "nt" and exc.winerror == 1314:
                self.skipTest("Windows symlink privilege unavailable")
            raise

    def test_round_trip_is_single_local_object(self):
        root = self.root / "private" / "faces"
        store = self.store(root)
        info = self.put(store)
        assert re.fullmatch(r"[0-9a-f]{32}", info.key)
        assert self.only_file(root).stat().st_size == info.size_bytes == store.used_bytes
        assert info.size_bytes > len(self.crop) + len(self.vector)
        with Image.open(io.BytesIO(self.crop)) as decoded:
            assert info.crop_sha256 == hashlib.sha256(decoded.tobytes()).hexdigest()
        fresh = self.store(root)
        assert fresh.used_bytes == info.size_bytes
        assert fresh.metadata(info.key, expected_bytes=info.size_bytes) == info
        combined = fresh.read(info.key)
        assert combined.jpeg == fresh.read_jpeg(info.key) == self.crop
        np.testing.assert_array_equal(combined.vector, np.array([0.6, 0.8, *([0.0] * 510)], dtype="<f4"))
        np.testing.assert_array_equal(fresh.read_vector(info.key), combined.vector)
        assert not combined.vector.flags.writeable
        assert fresh.delete(info.key) and fresh.delete(info.key)
        assert not self.files(root) and fresh.used_bytes == 0


    def test_moved_setting_and_wrong_database_are_non_destructive(self):
        original_root = self.root / "original"
        replacement_root = self.root / "new-setting"
        legitimate = self.store(original_root)
        record = self.put(legitimate)
        with self.assertRaises(material.MaterialUnavailable):
            self.unbound(replacement_root).bind(_OWNER)
        assert not replacement_root.exists()
        wrong = self.unbound(original_root)
        for allow_create in (True, False):
            with self.assertRaises(material.MaterialUnavailable):
                wrong.bind(_OTHER_OWNER, allow_create=allow_create)
        with self.assertRaises(material.MaterialUnavailable):
            wrong.reconcile({})
        assert self.store(original_root).read_jpeg(record.key) == self.crop

    def test_restored_copy_with_same_database_marker_is_adopted_and_reconciled(self):
        original = self.root / "original"
        store = self.store(original)
        kept, orphan = self.put(store), self.put(store)
        restored = self.restored(original)
        (restored / ("nmcrop-" + "b" * 32 + ".tmp")).write_bytes(b"interrupted")
        moved = self.unbound(restored)
        moved.bind(_OWNER)
        assert self.markers(restored) == [self.marker_for(restored)]
        assert self.markers(restored) != self.markers(original)
        result = moved.reconcile(_refs(kept))
        assert not result.missing_keys and result.failed_deletions == 0
        assert [path.name for path in self.files(restored)] == [f"nmcrop-{kept.key}.fcm"]
        assert moved.read_jpeg(kept.key, expected_bytes=kept.size_bytes) == self.crop
        assert self.put(moved).size_bytes == kept.size_bytes
        assert moved.delete(kept.key) and moved.used_bytes == kept.size_bytes
        # The original directory and its separately bound manager remain independent.
        assert store.read_jpeg(orphan.key) == self.crop and len(self.markers(original)) == 1

    def test_restore_adoption_refuses_missing_foreign_or_ambiguous_ownership(self):
        original = self.root / "original"
        self.put(self.store(original))
        (self.root / "empty").mkdir()
        owner = UUID(_OWNER).hex
        other = UUID(_OTHER_OWNER).hex

        def second_marker(root):
            (root / f"nmcrop-owner-v1-{owner}-1-2").mkdir()

        def foreign_marker(root):
            (root / f"nmcrop-owner-v1-{other}-1-2").mkdir()

        def no_marker(root):
            (root / self.markers(root)[0]).rmdir()

        def marker_is_file(root):
            marker = root / self.markers(root)[0]
            marker.rmdir()
            marker.write_bytes(b"not an ownership directory")

        def malformed_tail(root):
            marker = root / self.markers(root)[0]
            marker.rename(root / f"{marker.name}-extra")

        cases = [("different database", None, _OTHER_OWNER), ("two markers", second_marker, _OWNER),
                 ("same and foreign marker", foreign_marker, _OWNER), ("no marker", no_marker, _OWNER),
                 ("marker file", marker_is_file, _OWNER), ("malformed marker", malformed_tail, _OWNER)]
        for number, (name, damage, owner_id) in enumerate(cases):
            with self.subTest(name=name):
                restored = self.restored(original, f"restored-{number}")
                if damage is not None:
                    damage(restored)
                before = self.snapshot(restored)
                store = self.unbound(restored)
                with self.assertRaises(material.MaterialUnavailable):
                    store.bind(owner_id)
                with self.assertRaises(material.MaterialUnavailable):
                    store.put(self.crop, self.vector)
                assert self.snapshot(restored) == before
        with self.subTest(name="allow_create is only a fresh claim"):
            restored = self.restored(original, "restored-create")
            before = self.snapshot(restored)
            with self.assertRaises(material.MaterialUnavailable):
                self.unbound(restored).bind(_OWNER, allow_create=True)
            assert self.snapshot(restored) == before
        with self.subTest(name="empty directory of an initialized database"):
            with self.assertRaises(material.MaterialUnavailable):
                self.unbound(self.root / "empty").bind(_OWNER)
            assert not list((self.root / "empty").iterdir())

    def test_runtime_swap_to_copied_same_database_folder_is_not_readopted(self):
        original = self.root / "original"
        store = self.store(original)
        record = self.put(store)
        copy = self.restored(original)
        holding = self.root / "holding"
        original.rename(holding)
        copy.rename(original)
        for call in (lambda: self.put(store), lambda: store.read_jpeg(record.key),
                     lambda: store.reconcile(_refs(record)), lambda: store.bind(_OWNER),
                     lambda: store.check_capacity(record.size_bytes)):
            with self.assertRaises(material.MaterialUnavailable):
                call()
        assert not store.delete(record.key)
        assert len(self.files(original)) == len(self.files(holding)) == 1
        assert self.markers(original) == [self.marker_for(holding)]  # Stale name was never rewritten.

    def test_interrupted_restore_adoption_never_leaves_two_markers(self):
        original = self.root / "original"
        record = self.put(self.store(original))
        restored = self.restored(original)
        stale = self.markers(restored)
        with patch.object(material._Root, "rename_marker", side_effect=OSError("busy")):
            with self.assertRaises(material.MaterialUnavailable):
                self.unbound(restored).bind(_OWNER)
        assert self.markers(restored) == stale
        with patch.object(material._Root, "sync", side_effect=OSError("interrupted")):
            with self.assertRaises(material.MaterialUnavailable):
                self.unbound(restored).bind(_OWNER)
        assert self.markers(restored) == [self.marker_for(restored)]
        recovered = self.unbound(restored)
        recovered.bind(_OWNER)
        assert recovered.read_jpeg(record.key) == self.crop

    def test_cannot_claim_nonempty_root_or_reconcile_without_marker(self):
        root = self.root / "foreign"
        root.mkdir()
        foreign = root / ("nmcrop-" + "a" * 32 + ".fcm")
        foreign.write_bytes(b"foreign")
        store = self.unbound(root)
        with self.assertRaises(material.MaterialUnavailable):
            store.bind(_OWNER, allow_create=True)
        assert foreign.read_bytes() == b"foreign"
        original = self.root / "original"
        bound = self.store(original)
        record = self.put(bound)
        marker, = (entry for entry in original.iterdir() if entry.is_dir())
        marker.rmdir()
        with self.assertRaises(material.MaterialUnavailable):
            bound.reconcile({})
        with self.assertRaises(material.MaterialUnavailable):
            self.unbound(original).bind(_OWNER)
        assert len(self.files(original)) == 1 and record.key in self.only_file(original).name

    def test_committed_database_uuid_can_retry_interrupted_marker_creation(self):
        store = self.unbound()
        with patch.object(material._Root, "sync", side_effect=OSError("interrupted")):
            with self.assertRaises(material.MaterialUnavailable):
                store.bind(_OWNER, allow_create=True)
        recovered = self.store()
        self.unbound().bind(_OWNER)  # The same marker binds a later restart.
        assert self.put(recovered).size_bytes == recovered.used_bytes

    def test_distinct_jpeg_encodings_of_identical_pixels_share_digest(self):
        # Different JFIF Xdensity changes file bytes but not decoded pixels.
        changed = bytearray(self.crop)
        changed[15] ^= 1
        store = self.store()
        original = self.put(store)
        other = store.put(bytes(changed), self.vector)
        assert original.crop_sha256 == other.crop_sha256
        assert store.read_jpeg(other.key) != self.crop

    def test_invalid_crop_never_reaches_disk(self):
        store = self.store()
        for name, bad in {
            "wrong-size": _jpeg((112, 111)), "non-jpeg": _jpeg(format="PNG"),
            "junk": b"\xff\xd8not a JPEG\xff\xd9", "truncated": self.crop[:100] + b"\xff\xd9",
            "trailing": self.crop + b"frame", "concatenated": self.crop * 2,
            "oversize": self.crop + b"x" * 32768 + b"\xff\xd9",
        }.items():
            with self.subTest(name=name), self.assertRaises(material.InvalidMaterial):
                store.put(bad, self.vector)
        assert store.used_bytes == 0 and not self.files()

    def test_invalid_vector_never_reaches_disk(self):
        store = self.store()
        for name, bad in {
            "short": self.vector[:-4], "long": self.vector + b"\0" * 4,
            "nan": struct.pack("<f", float("nan")) + self.vector[4:],
            "inf": struct.pack("<f", float("inf")) + self.vector[4:], "zero": bytes(2048),
            "non-unit": struct.pack("<f", 1.0) + self.vector[4:],
            "shape": np.frombuffer(self.vector, dtype="<f4").reshape(1, 512),
            "dtype": np.frombuffer(self.vector, dtype="<f4").astype(np.float64),
        }.items():
            with self.subTest(name=name), self.assertRaises(material.InvalidMaterial):
                store.put(self.crop, bad)
        assert store.used_bytes == 0 and not self.files()

    def test_float32_array_is_persisted_in_little_endian(self):
        store = self.store()
        info = store.put(self.crop, np.frombuffer(self.vector, dtype="<f4").astype(">f4"))
        assert store.read_vector(info.key).tobytes() == self.vector

    def test_quota_counts_orphan_and_staging_until_deleted(self):
        orphan = self.put(self.store())
        size = orphan.size_bytes
        stale_stage = self.only_file().with_suffix(".tmp")
        stale_stage.write_bytes(bytes(5000))
        store = self.store(max_bytes=size * 2 + 4999)
        assert store.used_bytes == size + 5000
        with self.assertRaises(material.MaterialFull):
            self.put(store)
        result = store.reconcile(_refs(orphan))
        assert not result.missing_keys and result.failed_deletions == 0
        assert not stale_stage.exists() and self.put(store).size_bytes == size

    def test_exact_quota_needs_room_before_replacement_and_rollback(self):
        keep = self.put(self.store())
        store = self.store(max_bytes=keep.size_bytes * 2)
        second = self.put(store)
        with self.assertRaises(material.MaterialFull):
            self.put(store)
        assert store.read_jpeg(keep.key) == self.crop
        # Simulate a failed SQL commit and release the replacement only.
        assert store.delete(second.key)
        assert store.read_jpeg(keep.key) == self.crop and store.used_bytes == keep.size_bytes
        self.put(store)

    def test_concurrent_puts_share_one_quota(self):
        initial = self.store()
        record = self.put(initial)
        assert initial.delete(record.key)
        store = self.store(max_bytes=record.size_bytes)

        def attempt(_):
            try:
                return self.put(store).key
            except material.MaterialFull:
                return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            only, = [key for key in pool.map(attempt, range(8)) if key is not None]
        assert store.read_jpeg(only) == self.crop and store.used_bytes == record.size_bytes

    def test_disk_reserve_is_independent_and_rechecked(self):
        initial = self.store()
        record = self.put(initial)
        assert initial.delete(record.key)
        store = self.store(min_free_bytes=500)
        with patch.object(material._Root, "free_bytes", return_value=record.size_bytes + 499):
            with self.assertRaises(material.MaterialFull):
                store.check_capacity(record.size_bytes)
            with self.assertRaises(material.MaterialFull) as error:
                self.put(store)
            assert error.exception.size_bytes == record.size_bytes == store.estimate_bytes(len(self.crop))
        with patch.object(material._Root, "free_bytes", side_effect=[record.size_bytes + 500, 499]):
            with self.assertRaises(material.MaterialFull):
                self.put(store)
        assert store.used_bytes == 0 and not self.files()
        with patch.object(material._Root, "free_bytes", side_effect=[record.size_bytes + 500, 500]):
            assert self.put(store).size_bytes == record.size_bytes

    def test_io_failure_does_not_leak_object_or_charge(self):
        store = self.store()
        old = self.put(store)
        existing = set(self.root.iterdir())
        real_write = os.write
        lengths = iter((4, 0))
        for owner, method in [(material._Root, "free_bytes"), (material._Root, "create"),
                              (os, "write"), (os, "fsync"), (material._Root, "publish"),
                              (material._Root, "sync")]:
            effect = ((lambda fd, data: real_write(fd, data[:next(lengths)])) if method == "write"
                      else OSError("injected I/O failure"))
            with self.subTest(operation=method):
                with patch.object(owner, method, side_effect=effect), self.assertRaises(material.MaterialUnavailable):
                    self.put(store)
                assert set(self.root.iterdir()) == existing
                assert store.used_bytes == old.size_bytes and store.read_jpeg(old.key) == self.crop
        assert self.put(store).size_bytes == old.size_bytes

    def test_os_disk_full_reports_the_failed_reservation(self):
        store = self.store()
        with patch("os.write", side_effect=OSError(errno.ENOSPC, "full")), self.assertRaises(material.MaterialFull) as error:
            self.put(store)
        assert error.exception.size_bytes == store.estimate_bytes(len(self.crop))
        assert store.used_bytes == 0 and not self.files()

    def test_failed_staging_unlink_is_bounded_and_retried(self):
        initial = self.store()
        wanted = self.put(initial)
        assert initial.delete(wanted.key)
        store = self.store(max_bytes=wanted.size_bytes)
        with (patch.object(material._Root, "publish", side_effect=PermissionError("busy")),
              patch.object(material._Root, "unlink", side_effect=PermissionError("busy"))):
            with self.assertRaises(material.MaterialUnavailable):
                self.put(store)
            assert store.used_bytes == wanted.size_bytes
            with self.assertRaises(material.MaterialFull):
                self.put(store)
            assert store.retry_deletes() == 1
        assert store.retry_deletes() == 0
        assert not self.files() and store.used_bytes == 0
        assert self.put(store).size_bytes == wanted.size_bytes

    def test_zero_byte_staging_is_charged_after_restart(self):
        record = self.put(self.store())
        file = self.only_file()
        file.unlink()
        file.with_suffix(".tmp").touch()
        restarted = self.store(max_bytes=record.size_bytes)
        assert restarted.used_bytes > 0
        with self.assertRaises(material.MaterialFull):
            self.put(restarted)
        assert restarted.reconcile({}).failed_deletions == 0
        assert not self.files() and restarted.used_bytes == 0

    def test_retry_only_retains_failed_deletions(self):
        store = self.store()
        a, b = self.put(store), self.put(store)
        unlink = material._Root.unlink

        def busy(root, name):
            if a.key in name:
                raise PermissionError("busy")
            return unlink(root, name)

        with patch.object(material._Root, "unlink", busy):
            assert not store.delete(a.key)
            assert store.delete(b.key)
            assert store.retry_deletes() == 1
            assert store.used_bytes == a.size_bytes
        assert store.retry_deletes() == 0
        assert not self.files() and store.used_bytes == 0

    def test_failed_deletes_rotate_fairly_within_retry_limit(self):
        store = self.store()
        first, second, third = (self.put(store) for _ in range(3))
        unlink = material._Root.unlink
        with patch.object(material._Root, "unlink", side_effect=PermissionError("busy")):
            for item in (first, second, third):
                assert not store.delete(item.key)

        def busy_first(folder, name):
            if first.key in name:
                raise PermissionError("busy")
            return unlink(folder, name)

        with patch.object(material._Root, "unlink", busy_first):
            assert store.retry_deletes(limit=1) == 3
            assert store.retry_deletes(limit=1) == 2
            assert store.retry_deletes(limit=1) == 1
        assert store.used_bytes == first.size_bytes
        assert store.retry_deletes(limit=1) == 0

    def test_write_probe_checks_real_io_and_releases_reservation(self):
        store = self.store()
        size = store.estimate_bytes(len(self.crop))
        for owner, method in ((material._Root, "create"), (os, "write"), (os, "fsync"),
                              (material._Root, "publish")):
            with self.subTest(operation=method):
                with patch.object(owner, method, side_effect=PermissionError("busy")):
                    store.check_capacity(size)
                    with self.assertRaises(material.MaterialUnavailable):
                        store.probe_write(size)
                assert not self.files() and store.used_bytes == 0
        with patch.object(material._Root, "unlink", side_effect=PermissionError("busy")):
            with self.assertRaises(material.MaterialUnavailable):
                store.probe_write(size)
            assert store.used_bytes == size
            assert store.retry_deletes(limit=1) == 1
        assert store.retry_deletes(limit=1) == 0
        store.probe_write(size)
        assert not self.files() and store.used_bytes == 0

    def test_startup_reconcile_preserves_live_and_foreign_and_flags_broken(self):
        store = self.store()
        broken = self.put(store)
        corrupt_path = self.only_file()
        payload = bytearray(corrupt_path.read_bytes())
        payload[-5] ^= 1
        corrupt_path.write_bytes(payload)  # same size, distinct content
        old, live, wrong_size = self.put(store), self.put(store), self.put(store)
        foreign = self.root / "gallery.jpg"
        foreign.write_bytes(b"foreign")
        nested = self.root / "notes"
        nested.mkdir()
        (nested / corrupt_path.name).write_bytes(b"do not recurse")
        missing = "f" * 32
        fresh = self.store()
        references = _refs(broken, live)
        references[wrong_size.key] = wrong_size.size_bytes + 1, wrong_size.crop_sha256
        references[missing] = references["../foreign"] = (5000, "0" * 64)
        result = fresh.reconcile(references)
        assert result.missing_keys == {broken.key, wrong_size.key, missing, "../foreign"}
        assert result.failed_deletions == 0
        assert fresh.read_jpeg(live.key, expected_bytes=live.size_bytes) == self.crop
        for key in (old.key, broken.key, missing):
            with self.assertRaises(material.MaterialError):
                fresh.read_jpeg(key)
        assert foreign.read_bytes() == b"foreign"
        assert (nested / corrupt_path.name).read_bytes() == b"do not recurse"
        assert corrupt_path.exists()  # The DB row still exists until caller commits cleanup.
        assert fresh.delete(broken.key) and fresh.delete(wrong_size.key)
        assert fresh.used_bytes == live.size_bytes

    def test_corrupt_vector_is_not_returned_or_left_referenced(self):
        store = self.store()
        record = self.put(store)
        file = self.only_file()
        payload = bytearray(file.read_bytes())
        payload[-len(self.crop) - 2] ^= 1
        file.write_bytes(payload)
        assert store.read_jpeg(record.key) == self.crop
        assert store.metadata(record.key) == record
        with self.assertRaises(material.MaterialUnavailable):
            store.read_vector(record.key)
        assert store.reconcile(_refs(record)).missing_keys == {record.key}

    def test_reconcile_rejects_intact_wrong_object_of_same_size(self):
        store = self.store()
        left = self.crop
        right = _jpeg(colour=(8, 180, 148))
        target_size = max(len(left), len(right)) + 4

        def padded(jpeg):
            # A JPEG COM segment is legal padding, without changing any pixels.
            padding = bytes(target_size - len(jpeg) - 4)
            return jpeg[:2] + b"\xff\xfe" + struct.pack(">H", 2 + len(padding)) + padding + jpeg[2:]

        original = store.put(padded(left), self.vector)
        original_file = self.only_file()
        other = store.put(padded(right), self.vector)
        assert other.size_bytes == original.size_bytes and other.crop_sha256 != original.crop_sha256
        other_file, = (path for path in self.files() if path != original_file)
        other_file.replace(original_file)
        assert store.reconcile(_refs(original)).missing_keys == {original.key}
        assert original_file.exists()  # DB deletion still has not committed.
        # A stale/self-described pixel hash must not make the wrong image valid.
        payload = original_file.read_bytes()
        original_file.write_bytes(payload.replace(bytes.fromhex(other.crop_sha256),
                                                  bytes.fromhex(original.crop_sha256), 1))
        assert store.reconcile(_refs(original)).missing_keys == {original.key}

    def test_reconcile_failed_orphan_cleanup_remains_charged(self):
        orphan = self.put(self.store())
        store = self.store(max_bytes=orphan.size_bytes)
        with patch.object(material._Root, "unlink", side_effect=PermissionError("busy")):
            result = store.reconcile({})
            assert not result.missing_keys and result.failed_deletions == 1
            with self.assertRaises(material.MaterialFull):
                self.put(store)
        assert store.retry_deletes() == 0 and store.used_bytes == 0

    def test_transient_read_failure_does_not_discard_reference(self):
        store = self.store()
        record = self.put(store)
        with patch.object(material._Root, "open_read", side_effect=PermissionError("busy")):
            with self.assertRaises(material.MaterialUnavailable):
                store.reconcile(_refs(record))
            with self.assertRaises(material.MaterialUnavailable):
                store.read_jpeg(record.key)
        assert store.read_jpeg(record.key) == self.crop

    def test_failed_scan_refuses_start_and_does_not_delete(self):
        store = self.store()
        record = self.put(store)
        with patch.object(material._Root, "names", side_effect=PermissionError("busy")):
            with self.assertRaises(material.MaterialUnavailable):
                self.store()
            with self.assertRaises(material.MaterialUnavailable):
                store.reconcile({})
        assert store.read_jpeg(record.key) == self.crop

    def test_keys_cannot_address_other_paths(self):
        store = self.store()
        for key in ("../private", "/root", "Z:\\other", "a" * 31, "A" * 32, "a" * 32 + ":stream"):
            with self.subTest(key=key):
                with self.assertRaises(material.InvalidMaterial):
                    store.read_jpeg(key)
                with self.assertRaises(material.InvalidMaterial):
                    store.delete(key)
        assert not self.files()

    def test_key_collision_cannot_replace_existing_objects_or_staging(self):
        store = self.store()
        record = self.put(store)
        file = self.only_file()
        with patch.object(material, "uuid4", return_value=SimpleNamespace(hex=record.key)):
            with self.assertRaises(material.MaterialUnavailable):
                self.put(store)
            assert store.read_jpeg(record.key) == self.crop
            assert store.delete(record.key)
            staging = file.with_suffix(".tmp")
            staging.write_bytes(b"preexisting")
            with self.assertRaises(material.MaterialUnavailable):
                self.put(store)
            assert staging.read_bytes() == b"preexisting"

    def test_symlink_object_is_not_followed_or_removed(self):
        root = self.root / "faces"
        outside = self.root / "outside"
        outside.mkdir()
        store = self.store(root)
        record = self.put(store)
        path = self.only_file(root)
        target = outside / path.name
        path.rename(target)
        self.link(path, target)
        with self.assertRaises(material.MaterialError):
            store.read_jpeg(record.key)
        assert not store.delete(record.key) and path.is_symlink()
        assert self.store(root).reconcile(_refs(record)).missing_keys == {record.key}
        assert path.is_symlink() and target.is_file()

    def test_swapped_root_is_refused_after_initialization(self):
        root = self.root / "faces"
        store = self.store(root)
        record = self.put(store)
        outside = self.root / "outside"
        root.rename(outside)
        self.link(root, outside, directory=True)
        with self.assertRaises(material.MaterialUnavailable):
            self.put(store)
        with self.assertRaises(material.MaterialUnavailable):
            store.read_jpeg(record.key)
        assert not store.delete(record.key)
        with self.assertRaises(material.MaterialUnavailable):
            self.store(root / "subdirectory")
        assert len(self.files(outside)) == 1

    def test_hard_link_is_refused_without_touching_foreign_file(self):
        root = self.root / "faces"
        store = self.store(root)
        record = self.put(store)
        object_path = self.only_file(root)
        foreign = self.root / "foreign"
        object_path.rename(foreign)
        os.link(foreign, object_path)
        with self.assertRaises(material.MaterialError):
            store.read_jpeg(record.key)
        assert self.store(root).reconcile(_refs(record)).missing_keys == {record.key}
        assert not store.delete(record.key)
        assert object_path.exists() and foreign.read_bytes() == object_path.read_bytes()

    @unittest.skipUnless(os.name == "nt", "directory junctions are Windows-only")
    def test_junction_in_root_ancestry_is_refused(self):
        outside = self.root / "outside"
        outside.mkdir()
        junction = self.root / "junction"
        result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(outside)],
                                capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.assertRaises(material.MaterialUnavailable):
            self.store(junction / "subdirectory")
        assert not list(outside.iterdir())

    @unittest.skipUnless(os.name == "nt", "Windows normally aliases names case-insensitively")
    def test_foreign_case_variant_is_not_read_or_deleted(self):
        store = self.store()
        record = self.put(store)
        path = self.only_file()
        foreign = path.with_name(path.name.upper())
        intermediate = self.root / "holding"
        path.rename(intermediate)
        intermediate.rename(foreign)
        fresh = self.store()
        assert fresh.reconcile(_refs(record)).missing_keys == {record.key}
        with self.assertRaises(material.MaterialError):
            fresh.read_jpeg(record.key)
        fresh.delete(record.key)
        assert [entry.name for entry in self.files()] == [foreign.name]


if __name__ == "__main__":
    unittest.main(verbosity=2)
