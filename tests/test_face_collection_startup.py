"""Application-lifespan checks on an empty evaluation DB; no live devices or models."""
import asyncio
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


async def isolated_lifespan(root):
    import main
    from app.database.models import FaceCollectionSession
    from app.services.setup_transfer_service import _destination_blocker
    from operator_test_support import Client

    assert main.settings.face_collection_root == root / 'face-collection'
    assert not main.settings.face_collection_enabled
    try:
        with patch.object(main.settings, 'ai_model_manifest', str(root / 'absent.json')), \
                patch.object(main.settings, 'ai_enabled', False):
            for enabled, existing_material in [(False, False), (True, False), (False, True)]:
                assert main.settings.face_collection_root.exists() == existing_material
                with patch.object(main.settings, 'face_collection_enabled', enabled):
                    async with main.lifespan(main.app):
                        code, _, _ = await Client(main.app).arequest('GET', '/api/face-collection/sessions')
                        assert code == (200 if enabled else 503), code
                        with main.SessionLocal() as db:
                            assert not db.query(FaceCollectionSession.id).first()
                            assert _destination_blocker(db.connection()) is None, "Private folder binding blocked import on empty installation"
            private = main.settings.face_collection_root
            saved = private.with_name('temporarily-offline')
            private.rename(saved)
            private.write_bytes(b'unavailable')
            with patch.object(main.settings, 'face_collection_enabled', True):
                async with main.lifespan(main.app):
                    assert main.app.state.face_collection is None
                    private.unlink()
                    saved.rename(private)
                    async def wait_for_access():
                        while main.app.state.face_collection is None:
                            await asyncio.sleep(.05)
                    await asyncio.wait_for(wait_for_access(), timeout=10)
                    # A failed final collection transaction must not skip the journal drain.
                    collection = main.app.state.face_collection
                    original_close = collection.close
                    def failed_close():
                        original_close()
                        raise main.SQLAlchemyError('synthetic storage outage')
                    collection.close = failed_close
                    main.app.state.journal_close_result = None
                assert main.app.state.journal_close_result['drained']
            # Disabled installation: a missing mount still needs retention on return.
            private.rename(saved)
            from threading import Event
            recovered = Event()
            startup = main.FaceCollection.startup
            def observe_recovery(service):
                startup(service)
                recovered.set()
            with patch.object(main.FaceCollection, 'startup', observe_recovery):
                async with main.lifespan(main.app):
                    saved.rename(private)
                    assert await asyncio.to_thread(recovered.wait, 10)
                    assert main.app.state.face_collection is None
    finally:
        main.engine.dispose()


class CollectionStartup(unittest.TestCase):
    def test_stand_never_uses_production_material_or_auto_starts_a_session(self):
        with TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, __file__, '--lifespan'], check=True, timeout=30,
                           env={**os.environ, 'NA_MESTE_EVALUATION_ROOT': tmp})

    def test_static_material_directory_is_refused(self):
        from app.config import BASE_DIR, Settings
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, face_collection_root=BASE_DIR / 'static' / 'private')


if __name__ == '__main__':
    if sys.argv[1:] == ['--lifespan']:
        asyncio.run(isolated_lifespan(Path(os.environ['NA_MESTE_EVALUATION_ROOT'])))
    else:
        unittest.main(verbosity=2)
