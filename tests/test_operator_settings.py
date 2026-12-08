"""Task 6 consumer contracts; Main owns RED/GREEN execution and browser proof.

Run: .venv/Scripts/python.exe tests/test_operator_settings.py
Real Settings, SQLite, ASGI routes, persistence and diagnostic services. No app
lifespan, production database, camera connection, Telegram or media subprocess.
Missing features fail explicit assertions, not import/collection errors.
"""
import gc
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import sys
import tempfile
import threading
import time
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI
from sqlalchemy.orm import Session

# Importing configuration must never select an operator's override document.
with tempfile.TemporaryDirectory() as bootstrap, patch.dict(os.environ, {
    "OPERATOR_SETTINGS_PATH": str(Path(bootstrap) / "absent.json"),
    "DATABASE_URL": "sqlite://", "AI_ENABLED": "false", "TELEGRAM_ENABLED": "false",
}):
    from app import config
    from app.database.database import get_db
    from app.database.models import Camera
    from operator_test_support import Client
    from test_operator_storage import database, schema

TESTS = []
TOKEN = "123456789:TEST_ONLY_telegram_token_sentinel"
OTHER_TOKEN = "987654321:TEST_ONLY_replacement_token_sentinel"
PASSWORD = "TEST_ONLY_camera_password_sentinel"
USERNAME = "TEST_ONLY_camera_username_sentinel"
AUTH = "TEST_ONLY_authorization_sentinel"
COOKIE = "TEST_ONLY_cookie_sentinel"
URL = f"rtsp://{USERNAME}:{PASSWORD}@127.0.0.1/private?token={TOKEN}"
SECRETS = (TOKEN, OTHER_TOKEN, PASSWORD, USERNAME, AUTH, COOKIE)
EDITABLE = {
    "ai_device", "ai_fps", "min_recognition_confidence", "live_face_min_size",
    "attendance_live_gap_minutes", "attendance_day_gap_minutes", "journal_image_keep_days",
    "recording_retention_days", "recording_max_bytes",
    "telegram_enabled", "telegram_bot_token", "telegram_chat_id", "telegram_notify_presence",
}


def test(fn):
    TESTS.append(fn)
    return fn


def feature(module):
    assert importlib.util.find_spec(module) is not None, f"Task6 feature missing: {module}"
    return importlib.import_module(module)


def no_secrets(value):
    text = json.dumps(value, ensure_ascii=False, default=str)
    for sentinel in SECRETS:
        assert sentinel not in text, "Credential leaked into consumer-visible output"


def document(path, values):
    path.write_text(json.dumps({"version": 1, "values": values}), encoding="utf-8")


def load(path, dotenv):
    assert hasattr(config, "load_settings"), "Task6 validated startup loader missing"
    return config.load_settings(path=path, env_file=dotenv)


@contextmanager
def api(*, overrides=None, dotenv="", env=None):
    settings_module = feature("app.services.settings_service")
    settings_api = feature("app.api.settings")
    with database() as (engine, root), patch.dict(os.environ, env or {}, clear=True):
        schema.initialize_attendance_schema(engine)
        path, env_file = root / "operator-settings.json", root / "fixture.env"
        env_file.write_text(dotenv, encoding="utf-8")
        if overrides is not None:
            document(path, overrides)
        active = load(path, env_file)
        service = settings_module.SettingsService(active, path=path, env_file=env_file)
        app = FastAPI()
        app.state.settings_service = service
        app.include_router(settings_api.router)

        def isolated_db():
            with Session(engine) as db:
                yield db

        app.dependency_overrides[get_db] = isolated_db
        yield SimpleNamespace(client=Client(app), app=app, engine=engine, root=root,
                              path=path, env_file=env_file, active=active, service=service)


def get(f):
    return f.client.json("GET", "/api/settings")


def save(f, values=None, reset_keys=(), *, version=None, status=200, **kwargs):
    if version is None:
        version = get(f)["version"]
    return f.client.json("PUT", "/api/settings", {
        "expected_version": version, "values": values or {}, "reset_keys": list(reset_keys),
    }, status=status, **kwargs)


def telegram_test(f, *, route=..., status=200, **kwargs):
    if route is ...:
        route = get(f)["telegram_route_version"]
    return f.client.json("POST", "/api/settings/telegram/test", {"expected_route_version": route},
                         status=status, **kwargs)


@test
def test_real_settings_environment_overrides_canonical_init_and_dotenv():
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
        dotenv = Path(directory) / "fixture.env"
        dotenv.write_text("PREVIEW_FPS=4\nFACE_RECOGNITION_THRESHOLD=0.37\n", encoding="utf-8")
        actual = config.Settings(_env_file=dotenv, preview_fps=8, min_recognition_confidence=.61)
        assert actual.preview_fps == 8 and actual.min_recognition_confidence == .61
        with patch.dict(os.environ, {"PREVIEW_FPS": "17", "FACE_RECOGNITION_THRESHOLD": "0.72"}):
            actual = config.Settings(_env_file=dotenv, preview_fps=8, min_recognition_confidence=.61)
            assert actual.preview_fps == 17 and actual.min_recognition_confidence == .72
        with patch.dict(os.environ, {"MIN_RECOGNITION_CONFIDENCE": ".81",
                                    "FACE_RECOGNITION_THRESHOLD": ".72"}):
            assert config.Settings(_env_file=dotenv).min_recognition_confidence == .81
        assert config.Settings(_env_file=None).preview_fps == 10


@test
def test_environment_lock_detection_handles_uppercase_and_aliaschoices():
    module = feature("app.operator_settings")
    with patch.dict(os.environ, {"PREVIEW_FPS": "19", "FACE_RECOGNITION_THRESHOLD": ".72"}, clear=True):
        locked = module.environment_fields(config.Settings)
        assert "preview_fps" in locked and "min_recognition_confidence" in locked
        assert "ai_fps" not in locked
    with api(overrides={"min_recognition_confidence": .8}, env={"FACE_RECOGNITION_THRESHOLD": ".72"}) as f:
        view = get(f)
        assert view["values"]["min_recognition_confidence"] == .72
        assert view["fields"]["min_recognition_confidence"]["locked"] is True
        assert view["fields"]["min_recognition_confidence"]["source"] == "environment"
        before = f.path.read_bytes()
        save(f, {"min_recognition_confidence": .85}, status=409)
        save(f, reset_keys=["min_recognition_confidence"], status=409)
        assert f.path.read_bytes() == before


@test
def test_missing_file_defaults_and_base_relative_startup_path():
    module = feature("app.operator_settings")
    with patch.dict(os.environ, {}, clear=True):
        assert module.settings_path() == config.BASE_DIR / "data" / "operator-settings.json"
        with patch.dict(os.environ, {"OPERATOR_SETTINGS_PATH": "isolated/operator-settings.json"}):
            assert module.settings_path() == config.BASE_DIR / "isolated" / "operator-settings.json"
    with api() as f:
        view = get(f)
        assert not f.path.exists()
        assert view["values"]["recording_retention_days"] == 14
        assert view["values"]["recording_max_bytes"] == 150000000000
        assert view["version"] == get(f)["version"]


@test
def test_saved_gap_applies_to_imported_settings_and_work_time():
    from datetime import datetime, timedelta
    from app.services import work_time
    day = datetime(2026, 1, 1)
    hour = timedelta(hours=1)
    marks = [work_time.Mark(day + hour, day + 2 * hour, 1),
             work_time.Mark(day + 3 * hour, day + 4 * hour, 1)]
    with api(dotenv="ATTENDANCE_LIVE_GAP_MINUTES=25\n") as f, patch.object(work_time, "settings", f.active):
        def hours_worked():
            return work_time.compute_day(segments=marks, lower=day, upper=day + 24 * hour,
                                         as_of=day + 6 * hour).worked / hour
        assert hours_worked() == 2
        view = save(f, {"attendance_live_gap_minutes": 60})
        assert view["values"]["attendance_live_gap_minutes"] == 60
        assert hours_worked() == 3 and f.active.attendance_live_gap_minutes == 60
        assert view["applied_keys"] == ["attendance_live_gap_minutes"]
        assert json.loads(f.path.read_text(encoding="utf-8")) == {
            "version": 1, "values": {"attendance_live_gap_minutes": 60}}
        assert view["version"] == get(f)["version"]
        assert f.env_file.read_text(encoding="utf-8") == "ATTENDANCE_LIVE_GAP_MINUTES=25\n"


@test
def test_startup_rejects_unknown_malformed_and_invalid_documents_without_echo():
    feature("app.operator_settings")
    bad = [
        b"{not json", b"[]", b"null", b'{"version":2,"values":{}}',
        b'{"version":true,"values":{}}', b'{"version":1}',
        b'{"version":1,"values":[],"extra":1}',
        json.dumps({"version": 1, "values": {"database_url": URL}}).encode(),
        json.dumps({"version": 1, "values": {"preview_fps": TOKEN}}).encode(),
        json.dumps({"version": 1, "values": {"telegram_bot_token": TOKEN}, "extra": AUTH}).encode(),
        b'{"version":1,"values":{"ai_fps":NaN}}',
        b'{"version":1,"values":{"attendance_live_gap_minutes":60,"attendance_day_gap_minutes":30}}',
    ]
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
        path = Path(directory) / "operator-settings.json"
        for raw in bad:
            path.write_bytes(raw)
            try:
                load(path, None)
            except Exception as exc:
                no_secrets(str(exc))
                assert "OPERATOR_SETTINGS" in str(exc), "Startup failure needs a safe actionable code"
            else:
                raise AssertionError("Invalid override document silently admitted at startup")
            assert path.read_bytes() == raw


@test
def test_environment_cannot_hide_invalid_override_document_at_startup():
    feature("app.operator_settings")
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"PREVIEW_FPS": "10"}, clear=True):
        path = Path(directory) / "operator-settings.json"
        document(path, {"preview_fps": TOKEN})
        try:
            load(path, None)
        except Exception as exc:
            no_secrets(str(exc))
        else:
            raise AssertionError("Environment masked an invalid stored override")


@test
def test_public_allowlist_constraints_and_deployment_fields_cannot_be_written():
    with api() as f:
        view = get(f)
        assert set(view["fields"]) == EDITABLE | {"attendance_utc_offset_minutes"}
        for key in EDITABLE:
            assert {"constraints", "source", "locked", "category"} <= view["fields"][key].keys()
        timezone = view["fields"]["attendance_utc_offset_minutes"]
        assert timezone["read_only"] is True and timezone["category"] == "attendance"
        assert view["values"]["attendance_utc_offset_minutes"] == 300
        for key in ("database_url", "app_host", "app_port", "recording_root", "recording_min_free_bytes",
                    "recording_max_duration_seconds", "attendance_utc_offset_minutes", "ai_model_manifest",
                    "cuda_dll_path", "topology_config", "reid_similarity_threshold", "mc_debug",
                    "telegram_notify_global_new", "preview_fps", "ai_batch_size",
                    "person_confidence", "unknown"):
            no_secrets(save(f, {key: TOKEN}, status=422))
            save(f, reset_keys=[key], status=422)
        assert not f.path.exists()


@test
def test_each_editable_field_accepts_and_applies_valid_value():
    values = {
        "ai_device": "cpu", "ai_fps": 30, "min_recognition_confidence": .72,
        "live_face_min_size": 64, "journal_image_keep_days": 45,
        "attendance_live_gap_minutes": 30, "attendance_day_gap_minutes": 90,
        "telegram_enabled": False, "telegram_bot_token": TOKEN, "telegram_chat_id": "-100123456",
        "telegram_notify_presence": False, "recording_retention_days": 365,
        "recording_max_bytes": 100000000000000,
    }
    with api() as f:
        view = save(f, values)
        for key, value in values.items():
            if key != "telegram_bot_token":
                assert view["values"][key] == getattr(f.active, key) == value, key
        assert view["values"]["has_telegram_bot_token"] is True
        assert set(view["applied_keys"]) == EDITABLE
        no_secrets(view)


@test
def test_all_numeric_bounds_nonfinite_values_and_crossfield_day_gap_are_enforced():
    invalid = {
        "ai_fps": [0, -1, 30.1, float("nan"), float("inf"), float("-inf")],
        "ai_device": ["gpu", "", TOKEN],
        "min_recognition_confidence": [-.01, 1.01, float("nan")],
        "live_face_min_size": [0, 1.5, 4097],
        "journal_image_keep_days": [0, 366, 1.5, True],
        "attendance_live_gap_minutes": [0, 241, 1.5, True], "attendance_day_gap_minutes": [0, 721, 1.5, True],
        "recording_retention_days": [0, 366], "recording_max_bytes": [9999999999, 100000000000001],
        "telegram_enabled": [None, "not-bool"],
    }
    with api(overrides={"preview_fps": 9}) as f:
        before, active = f.path.read_bytes(), f.active.model_dump()
        for key, values in invalid.items():
            for value in values:
                no_secrets(save(f, {key: value}, status=422))
                assert f.path.read_bytes() == before, key
        # A finished day may never forgive less than a running day does.
        save(f, {"attendance_live_gap_minutes": 60, "attendance_day_gap_minutes": 30}, status=422)
        save(f, {"attendance_day_gap_minutes": 20}, status=422)  # below the default live gap of 35
        assert f.path.read_bytes() == before and f.active.model_dump() == active
        save(f, {"attendance_live_gap_minutes": 20, "attendance_day_gap_minutes": 20})


@test
def test_retired_reid_and_global_tracking_keys_are_ignored_on_read_and_absent_after_save():
    retired = {"mc_debug": True, "telegram_notify_global_new": True, "telegram_notify_global_transition": False}
    with api(overrides={"preview_fps": 9, **retired}) as f:
        assert not retired.keys() & get(f)["values"].keys()
        save(f, {"ai_fps": 4})
        assert json.loads(f.path.read_text())["values"] == {"preview_fps": 9, "ai_fps": 4}
        for key in retired:
            save(f, {key: True}, status=422)


@test
def test_retired_ai_cameras_key_is_dropped_on_read_and_absent_after_save():
    with api(overrides={"preview_fps": 9, "ai_cameras": "1,3"}) as f:
        assert "ai_cameras" not in get(f)["values"]
        assert load(f.path, f.env_file).preview_fps == 9
        save(f, {"ai_fps": 4})
        assert json.loads(f.path.read_text(encoding="utf-8")) == {
            "version": 1, "values": {"preview_fps": 9, "ai_fps": 4}}
        # The key is no longer editable either.
        save(f, {"ai_cameras": "1"}, status=422)


@test
def test_retired_evidence_keep_days_key_is_dropped_on_read_and_absent_after_save():
    with api(overrides={"preview_fps": 9, "attendance_evidence_keep_days": 45}) as f:
        assert "attendance_evidence_keep_days" not in get(f)["values"]
        assert load(f.path, f.env_file).preview_fps == 9
        save(f, {"ai_fps": 4})
        assert json.loads(f.path.read_text(encoding="utf-8")) == {
            "version": 1, "values": {"preview_fps": 9, "ai_fps": 4}}
        save(f, {"attendance_evidence_keep_days": 30}, status=422)


@test
def test_retired_door_analysis_values_do_not_break_settings_startup_or_save():
    retired = dict(attendance_ai_fps=10, attendance_frame_max_age=1.0, attendance_max_frame_gap=.75,
                   attendance_face_threshold=.6, attendance_face_margin=.1, attendance_face_confirmations=3,
                   attendance_face_window=1.5, attendance_face_interval=.25, attendance_face_min_size=80,
                   attendance_face_det_score=.8, attendance_face_blur_min=20.)
    with api(overrides={"preview_fps": 9, **retired}) as f:
        active = load(f.path, f.env_file).model_dump()
        assert active["preview_fps"] == 9 and not retired.keys() & active.keys()
        assert not retired.keys() & get(f)["fields"].keys()
        save(f, {"ai_fps": 4})
        assert json.loads(f.path.read_text(encoding="utf-8"))["values"] == {"preview_fps": 9, "ai_fps": 4}
        save(f, {"attendance_ai_fps": 10}, status=422)


@test
def test_legacy_ai_camera_selection_precedence_is_environment_then_document_then_dotenv():
    from app.operator_settings import legacy_ai_camera_ids
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        dotenv, path = root / "fixture.env", root / "operator-settings.json"
        dotenv.write_text("AI_CAMERAS=5\n", encoding="utf-8")
        with patch.dict(os.environ, {"OPERATOR_SETTINGS_PATH": str(path)}, clear=True):
            assert legacy_ai_camera_ids(dotenv) == {5}
            document(path, {"ai_cameras": " 3 ; 1, 3 "})
            assert legacy_ai_camera_ids(dotenv) == {1, 3}
            with patch.dict(os.environ, {"AI_CAMERAS": "2"}):
                assert legacy_ai_camera_ids(dotenv) == {2}
            # An empty value selects every camera.
            with patch.dict(os.environ, {"AI_CAMERAS": ""}):
                assert legacy_ai_camera_ids(dotenv) is None
            with patch.dict(os.environ, {"AI_CAMERAS": "1,garbage"}):
                assert legacy_ai_camera_ids(dotenv) is None


@test
def test_partial_save_and_reset_preserve_unrelated_overrides_and_reveal_dotenv():
    with api(overrides={"preview_fps": 9, "ai_fps": 7, "journal_image_keep_days": 45},
             dotenv="PREVIEW_FPS=4\nAI_FPS=6\n") as f:
        save(f, {"recording_retention_days": 20})
        view = save(f, reset_keys=["ai_fps", "journal_image_keep_days"])
        assert view["values"]["ai_fps"] == f.active.ai_fps == 6
        assert view["values"]["journal_image_keep_days"] == f.active.journal_image_keep_days == 30
        assert "preview_fps" not in view["fields"] and f.active.preview_fps == 9
        assert json.loads(f.path.read_text())["values"] == {"preview_fps": 9, "recording_retention_days": 20}
        assert view["fields"]["ai_fps"]["source"] == "dotenv"
        assert view["fields"]["journal_image_keep_days"]["source"] == "default"


@test
def test_reset_validates_next_effective_settings_not_old_active_override():
    with api(overrides={"attendance_live_gap_minutes": 35, "attendance_day_gap_minutes": 120},
             dotenv="ATTENDANCE_LIVE_GAP_MINUTES=180\nATTENDANCE_DAY_GAP_MINUTES=240\n") as f:
        before = f.path.read_bytes()
        save(f, reset_keys=["attendance_live_gap_minutes"], status=422)
        assert f.path.read_bytes() == before
        view = save(f, reset_keys=["attendance_live_gap_minutes", "attendance_day_gap_minutes"])
        assert view["values"]["attendance_live_gap_minutes"] == 180
        assert view["values"]["attendance_day_gap_minutes"] == 240


@test
def test_stale_cas_and_external_byte_only_edit_cannot_overwrite_file():
    with api(overrides={"preview_fps": 9, "telegram_bot_token": TOKEN}) as f:
        old = get(f)["version"]
        save(f, {"ai_fps": 12})
        before = f.path.read_bytes()
        save(f, {"ai_fps": 6}, version=old, status=409)
        assert f.path.read_bytes() == before
        baseline = get(f)["version"]
        assert baseline != hashlib.sha256(before).hexdigest()
        f.path.write_bytes(before + b"\n")
        save(f, {"ai_fps": 6}, version=baseline, status=409)
        assert f.path.read_bytes() == before + b"\n"
        assert get(f)["version"] != baseline


@test
def test_concurrent_services_with_same_version_have_exactly_one_winner():
    with api(overrides={"preview_fps": 9}) as f:
        peer = type(f.service)(f.active, path=f.path, env_file=f.env_file)
        other = FastAPI()
        other.state.settings_service = peer
        other.include_router(feature("app.api.settings").router)
        version = get(f)["version"]
        barrier = threading.Barrier(2)

        def writer(client, fps):
            barrier.wait(timeout=10)
            return client.request("PUT", "/api/settings", {
                "expected_version": version, "values": {"ai_fps": fps}, "reset_keys": [],
            })[0]

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(writer, client, value) for client, value in
                       ((f.client, 11), (Client(other), 12))]
            assert sorted(future.result(timeout=20) for future in futures) == [200, 409]
        assert json.loads(f.path.read_text())["values"]["ai_fps"] == f.active.ai_fps


@test
def test_atomic_replace_failure_preserves_old_document_and_active_state():
    with api(overrides={"preview_fps": 9}) as f:
        before, active = f.path.read_bytes(), f.active.model_dump()
        with patch("os.replace", side_effect=OSError(TOKEN + URL)):
            no_secrets(save(f, {"ai_fps": 11}, status=503))
        assert f.path.read_bytes() == before and f.active.model_dump() == active
        assert get(f)["values"]["ai_fps"] == 5
        assert not list(f.root.glob("*.tmp")), "Failed write left an override temporary file"


@test
def test_atomic_fsync_failure_preserves_old_document():
    with api(overrides={"preview_fps": 9}) as f:
        before = f.path.read_bytes()
        with patch("os.fsync", side_effect=OSError(AUTH)):
            no_secrets(save(f, {"ai_fps": 11}, status=503))
        assert f.path.read_bytes() == before


@test
def test_secret_omission_replacement_clear_and_reset_never_expose_token():
    with api(overrides={"telegram_bot_token": TOKEN},
             dotenv=f"TELEGRAM_BOT_TOKEN={OTHER_TOKEN}\n") as f:
        initial = get(f)
        no_secrets(initial)
        assert "telegram_bot_token" not in initial["values"]
        assert initial["values"]["has_telegram_bot_token"] is True
        save(f, {"ai_fps": 13})
        assert json.loads(f.path.read_text())["values"]["telegram_bot_token"] == TOKEN
        replaced = save(f, {"telegram_bot_token": OTHER_TOKEN})
        assert replaced["values"]["has_telegram_bot_token"] is True
        assert replaced["applied_keys"] == ["telegram_bot_token"]
        no_secrets(replaced)
        cleared = save(f, {"telegram_bot_token": ""})
        assert cleared["values"]["has_telegram_bot_token"] is False
        assert f.active.telegram_bot_token == ""
        reset = save(f, reset_keys=["telegram_bot_token"])
        assert reset["values"]["has_telegram_bot_token"] is True
        assert "telegram_bot_token" not in json.loads(f.path.read_text())["values"]
        assert load(f.path, f.env_file).telegram_bot_token == OTHER_TOKEN
        no_secrets(reset)


@test
def test_nonempty_token_replacement_publishes_new_secret_even_with_same_presence():
    with api(overrides={"telegram_bot_token": TOKEN}) as f:
        changed = save(f, {"telegram_bot_token": OTHER_TOKEN})
        assert changed["applied_keys"] == ["telegram_bot_token"]
        assert f.active.telegram_bot_token == OTHER_TOKEN
        no_secrets(changed)

@test
def test_chat_id_cannot_reflect_a_token_even_after_clearing_it():
    with api(overrides={"telegram_bot_token": TOKEN, "telegram_chat_id": TOKEN}) as f:
        no_secrets(get(f))
        no_secrets(save(f, {"telegram_chat_id": OTHER_TOKEN}, status=422))
        no_secrets(save(f, {"telegram_bot_token": ""}))
        no_secrets(get(f))
        document(f.path, {"telegram_chat_id": OTHER_TOKEN})
        drift = get(f)
        assert drift["disk_values"] == {"telegram_chat_id": None}
        no_secrets(drift)


@test
def test_api_validation_never_echoes_credentials_from_nested_or_malformed_payloads():
    with api() as f:
        version = get(f)["version"]
        payloads = [
            {"expected_version": version, "values": {"telegram_bot_token": {"token": TOKEN}}},
            {"expected_version": version, "values": {"preview_fps": URL, "telegram_bot_token": TOKEN}},
            {"expected_version": version, "values": {"telegram_bot_token": TOKEN}, "extra": AUTH},
            {"expected_version": {"password": PASSWORD}, "values": {}},
            {"expected_version": version, "reset_keys": [{"cookie": COOKIE}], "values": {}},
        ]
        for payload in payloads:
            no_secrets(f.client.json("PUT", "/api/settings", payload, status=422))
        no_secrets(f.client.json("PUT", "/api/settings", body=b'{"values":"' + TOKEN.encode(),
                                headers={"content-type": "application/json"}, status=422))
        assert not f.path.exists()


@test
def test_operator_header_origin_and_no_http_restart_or_history_reset():
    with api() as f:
        save(f, {"ai_fps": 12}, operator=False, status=403)
        save(f, {"ai_fps": 12}, headers={"origin": "http://evil.test"}, status=403)
        save(f, {"ai_fps": 12}, headers={"origin": "http://test"})
        for url in ("/api/settings/restart", "/api/debug/reset", "/api/debug/exec"):
            status, _headers, _body = f.client.request("POST", url, {"command": "ignored"})
            assert status in (404, 405)
        assert f.active.ai_fps == 12

@contextmanager
def live_settings(*, overrides=None):
    from app.media.storage import RecordingStorage
    from app.services.human_journal import HumanJournal
    from app.services.presence_recorder import PresenceRecorder

    with api(overrides={"telegram_enabled": False, "ai_enabled": False, **(overrides or {})}) as f, ExitStack() as stack:
        from app.services.settings_runtime import SettingsRuntime
        state = f.app.state
        state.model_bundle = state.ai_worker = state.face_engine = state.setup_transfer = None
        state.embedding_store = None
        state.enrollment_lock = threading.BoundedSemaphore(1)
        state.telegram = None
        state.presence = PresenceRecorder(f.engine)
        state.human_journal = HumanJournal(f.engine)
        stack.callback(state.human_journal.close)
        storage = RecordingStorage(f.engine, f.root / "media")
        stack.callback(storage.close)
        state.recordings = SimpleNamespace(storage=storage)
        f.service.runtime = SettingsRuntime(state, lambda: Session(f.engine))
        stack.callback(lambda: state.telegram and state.telegram.stop())
        stack.callback(lambda: state.ai_worker and state.ai_worker.stop())
        yield f


@test
def test_live_image_and_recording_retention_updates_existing_owners():
    from datetime import timedelta
    from uuid import uuid4
    import numpy as np
    from sqlalchemy import select
    from app.ai.recognition_service import DetectionResult, FrameOutcome
    from app.database.models import HumanVisit
    from app.rtsp.reader import FramePacket
    from app.time_utils import utcnow

    with live_settings() as f:
        with Session(f.engine) as db:
            db.add(Camera(id=1, name="fixture", nvr_host="127.0.0.1", channel=1, username="u", password="p"))
            db.commit()
        state = f.app.state
        save(f, {"recording_max_bytes": 12_000_000_000, "recording_retention_days": 7,
                 "journal_image_keep_days": 5})
        storage = state.recordings.storage.snapshot()
        assert (storage["max_bytes"], storage["retention_days"]) == (12_000_000_000, 7)
        now = utcnow()
        packet = FramePacket("fixture", 1, 1, now, 1., np.zeros((32, 32, 3), np.uint8))
        observation = DetectionResult(1, None, None, None, (0., 0., 1., 1.), "tracked", person_score=.99)
        state.human_journal.observe(1, packet, FrameOutcome(
            tracking_generation=str(uuid4()), observed_tracks=[observation]))
        assert state.human_journal.close().drained
        with Session(f.engine) as db:
            visit = db.scalars(select(HumanVisit)).one()
            assert visit.image_expires_at - visit.started_at == timedelta(days=5)


@test
def test_default_fps_releases_only_inherited_camera_deadlines_and_updates_next_batch_policy():
    from app.ai import worker as inference
    from app.database.models import CameraProfile
    from attendance_test_support import Clock, FRAME, worker_for

    with live_settings(overrides={"ai_fps": .01}) as f, patch.object(inference, "settings", f.active):
        with Session(f.engine) as db:
            for camera in (1, 2):
                db.add(Camera(id=camera, name=f"fixture {camera}", nvr_host="127.0.0.1", channel=camera,
                              username="u", password="p", enabled=True))
            db.flush()
            db.add_all([CameraProfile(camera_id=1, ai_enabled=True, source_revision=2, time_tracking=False),
                        CameraProfile(camera_id=2, ai_enabled=True, source_revision=2, time_tracking=False,
                                      ai_fps=.01)])
            db.commit()
        clock = Clock()
        worker, manager, _ = worker_for(f.engine, f.app.state.presence, clock)
        f.app.state.ai_worker = worker
        def put_frames():
            for reader in manager.readers.values():
                reader.buffer.put(FRAME, stream_id="fixture", source_revision=2,
                                  received_at=clock.utc, received_mono=clock.mono)
        with patch.object(inference.time, "monotonic", side_effect=clock.monotonic):
            put_frames()
            assert worker.step()
            clock.advance(1)
            put_frames()
            assert not worker.step()  # both cameras would otherwise wait another 99 s
            save(f, {"ai_fps": 5, "live_face_min_size": 96, "min_recognition_confidence": .85})
            assert worker.step() and f.app.state.ai_worker is worker
            assert worker.state.camera(1)["frame_seq"] == 2 and worker.state.camera(2)["frame_seq"] == 1
            assert worker.service.live_face_min_size == 96 and worker.service.min_confidence == .85


@test
def test_device_switch_replaces_live_and_enrollment_models_and_rolls_back_on_failure():
    import time
    from datetime import timedelta
    import numpy as np
    from app.ai import worker as inference
    from app.ai.model_bundle import ModelBundle
    from app.database.models import CameraProfile, Employee, EmployeeFace, FaceModelMetadata, HumanVisit, PresenceSegment
    from app.time_utils import utcnow
    from attendance_test_support import Readers
    from test_attendance_recognition import face, vector, FRAME
    from test_model_bundle import BundleFixture

    class Engine:
        def __init__(self, bundle, providers, **_kwargs):
            self.model_id = bundle.face_model_id
            self.alignment_id = bundle.alignment_id
            self.detection_session = self.recognition_session = SimpleNamespace(
                get_providers=lambda: providers, disable_fallback=lambda: None)

        def providers(self):
            return {"detection": self.detection_session.get_providers(),
                    "recognition": self.recognition_session.get_providers()}

        def detect_faces(self, frame, **_kwargs):
            return [face(model_id=self.model_id)]

        def embed_aligned(self, frames):
            return np.repeat(vector()[None], len(frames), axis=0)

    class Detector:
        def __init__(self, _bundle, providers, _confidence, **_kwargs):
            self.session = SimpleNamespace(get_providers=lambda: providers, disable_fallback=lambda: None)

        def detect_batch(self, frames):
            return [[(np.array([100., 0., 300., 500.]), .99)] for _ in frames]

    def wait_for_frame(worker, seq):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            result = worker.state.camera(1)
            if result and result["frame_seq"] == seq:
                return result
            time.sleep(.005)
        raise AssertionError(f"Frame {seq} not published")

    with (
        live_settings(overrides={"ai_device": "cpu", "ai_enabled": True, "ai_fps": 30,
                                 "min_confirmations": 1, "face_recognition_retry_interval": .001}) as f,
        patch.object(inference, "settings", f.active),
        patch.object(inference, "setup_cuda_dlls"),
        patch.object(inference, "resolve_providers", side_effect=lambda device: [
            "CUDAExecutionProvider" if device == "auto" else "CPUExecutionProvider"]),
        patch.object(inference, "FaceEngine", Engine),
        patch("app.ai.detector.PersonDetector", Detector),
    ):
        state = f.app.state
        state.manager = Readers()
        state.model_bundle = ModelBundle.load(BundleFixture(f.root).path)
        state.embedding_store = None
        state.setup_transfer = SimpleNamespace(face_engine=None)
        with Session(f.engine) as db:
            db.add_all([Employee(id=1, name="fixture"),
                        Camera(id=1, name="fixture", nvr_host="127.0.0.1", username="u",
                               password="p", channel=1, enabled=True)])
            db.flush()
            db.add(CameraProfile(camera_id=1, source_revision=2, ai_enabled=True, time_tracking=True))
            sample = EmployeeFace(employee_id=1, embedding=vector().tobytes())
            db.add(sample)
            db.flush()
            db.add(FaceModelMetadata(face_id=sample.id, model_id="e" * 64,
                                     alignment_id=state.model_bundle.alignment_id))
            db.commit()
        before = f.path.read_bytes()
        blocked = save(f, {"ai_device": "auto"}, status=503)
        assert blocked["detail"] == "OPERATOR_SETTINGS_GALLERY_UNAVAILABLE"
        assert f.path.read_bytes() == before and state.ai_worker is None
        with Session(f.engine) as db:
            db.query(FaceModelMetadata).one().model_id = state.model_bundle.face_model_id
            db.commit()
        at = utcnow()
        reader = state.manager.get(1)
        journal, presence, recordings = state.human_journal, state.presence, state.recordings

        def publish(worker, seq):
            reader.buffer.put(FRAME, stream_id="fixture", source_revision=2,
                              received_at=at + timedelta(milliseconds=seq * 100),
                              received_mono=time.monotonic())
            return wait_for_frame(worker, seq)

        initial = save(f, {"ai_device": "auto"})
        worker = state.ai_worker
        assert initial["applied_keys"] == ["ai_device"] and worker.is_alive()
        assert state.face_engine is state.setup_transfer.face_engine
        assert worker.service.faces.providers()["detection"] == ["CUDAExecutionProvider"]
        assert state.embedding_store.match(vector()).employee_id == 1
        publish(worker, 1)
        old = publish(worker, 2)
        assert old["tracks"][0]["employee_id"] == 1
        before = f.path.read_bytes()
        with patch.object(Engine, "embed_aligned", side_effect=RuntimeError(TOKEN)):
            no_secrets(save(f, {"ai_device": "cpu", "live_face_min_size": 96}, status=503))
        assert state.ai_worker is worker and worker.is_alive()
        failure = save(f, {"ai_device": "cuda"}, status=503)
        assert failure["detail"] == "OPERATOR_SETTINGS_CUDA_UNAVAILABLE"
        assert f.path.read_bytes() == before and f.active.live_face_min_size == 48
        publish(worker, 3)
        with patch("os.replace", side_effect=OSError(TOKEN)):
            no_secrets(save(f, {"ai_device": "cpu"}, status=503))
        assert f.path.read_bytes() == before and state.ai_worker is worker
        successor_polled = threading.Event()
        reader_ids = state.manager.reader_ids

        def track_successor_poll():
            if threading.current_thread().name == "ai-worker" and threading.current_thread() is not worker:
                successor_polled.set()
            return reader_ids()

        with patch.object(state.manager, "reader_ids", side_effect=track_successor_poll):
            save(f, {"ai_device": "cpu", "live_face_min_size": 55, "min_recognition_confidence": .85})
            successor = state.ai_worker
            assert not worker.is_alive() and successor.is_alive()
            assert successor_polled.wait(2)
            with successor.batch_boundary:
                assert successor.state.camera(1) is None  # old buffer content was not replayed
        assert successor.service.live_face_min_size == 55 and successor.service.min_confidence == .85
        assert state.face_engine.providers()["recognition"] == ["CPUExecutionProvider"]
        assert (state.human_journal, state.presence, state.recordings) == (journal, presence, recordings)
        assert state.manager.get(1) is reader
        fresh = publish(successor, 4)
        newest = publish(successor, 5)
        assert fresh["tracking_generation"] != old["tracking_generation"]
        assert newest["tracks"][0]["employee_id"] == 1
        successor.stop()
        assert journal.close().drained
        presence.flush()
        with Session(f.engine) as db:
            visits = db.query(HumanVisit).order_by(HumanVisit.started_at).all()
            assert len(visits) == 2 and visits[0].end_reason == "AI_DEVICE_CHANGED"
            assert visits[0].last_seen_at < visits[1].started_at
            counted = db.query(PresenceSegment).one()
            assert counted.employee_id == 1 and counted.last_seen_at > counted.started_at


@test
def test_explicit_cuda_without_verified_session_does_not_save():
    with live_settings() as f:
        before = f.path.read_bytes()
        result = save(f, {"ai_device": "cuda"}, status=503)
        assert result["detail"] == "OPERATOR_SETTINGS_CUDA_UNAVAILABLE"
        assert f.path.read_bytes() == before and f.active.ai_device == "auto"


@test
def test_cpu_warmup_runs_real_onnx_and_rejects_changed_valid_artifact():
    import hashlib
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper
    from app.ai.model_bundle import ModelBundle
    from test_model_bundle import BundleFixture

    native_session = ort.InferenceSession

    def local_session(source, **kwargs):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        return native_session(source, sess_options=options, **kwargs)

    with live_settings() as f, patch.object(ort, "InferenceSession", side_effect=local_session):
        fixture = BundleFixture(f.root)
        state = f.app.state

        def save_artifact(component, model):
            model.ir_version = 10
            data = model.SerializeToString()
            fixture.asset(component).write_bytes(data)
            file = fixture.file(component)
            file["sha256"] = hashlib.sha256(data).hexdigest()
            if file["exporter_revision"].startswith("native:"):
                file["source_sha256"] = file["sha256"]

        detection = onnx.load(fixture.asset("face_detection"))
        for index, output in enumerate(detection.graph.output):
            stride = int(output.name.rsplit("_", 1)[-1])
            detection.graph.node[index * 2].attribute[0].t.int64_data[1] = (640 // stride) ** 2
        save_artifact("face_detection", detection)
        recognition = onnx.load(fixture.asset("face_recognition"))
        save_artifact("face_recognition", recognition)
        fixture.save()
        state.model_bundle = ModelBundle.load(fixture.path)
        before = f.path.read_bytes()
        # Valid graph and IO, but the recognition session emits all-zero embeddings.
        failure = save(f, {"ai_device": "cpu"}, status=503)
        assert failure["detail"] == "OPERATOR_SETTINGS_AI_UNAVAILABLE"
        assert f.path.read_bytes() == before and f.active.ai_device == "auto"
        recognition.graph.node[1].attribute[0].t.CopyFrom(
            helper.make_tensor("unit", TensorProto.FLOAT, [1], [1.]))
        save_artifact("face_recognition", recognition)
        fixture.save()
        state.model_bundle = ModelBundle.load(fixture.path)
        assert save(f, {"ai_device": "cpu"})["applied_keys"] == ["ai_device"]
        assert state.face_engine.model_id == state.model_bundle.face_model_id
        assert state.ai_providers["enroll_face_recognition"] == ["CPUExecutionProvider"]

        before, incumbent = f.path.read_bytes(), state.face_engine
        recognition.doc_string = "Different authenticated bytes, identical executable behavior"
        save_artifact("face_recognition", recognition)
        fixture.save()
        no_secrets(save(f, {"ai_device": "auto"}, status=503))
        assert state.face_engine is incumbent and f.path.read_bytes() == before


@test
def test_telegram_uses_saved_target_and_never_returns_remote_error_text():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from queue import Queue
    from app.database.models import Employee
    from app.time_utils import utcnow
    from app.services import telegram_service

    requests = Queue()
    first_http_entered, release_first_http = threading.Event(), threading.Event()

    class Telegram(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.put((self.path, payload))
            if payload["text"] == "first queued":
                first_http_entered.set()
                assert release_first_http.wait(5)
            if payload["chat_id"] == "-3":
                self.send_response(200)
                self.send_header("Content-Length", "300")
                self.end_headers()
                self.wfile.write(self.path.encode())
                return
            ok = payload["chat_id"] != "-2"
            self.send_response(200 if ok else 403)
            self.end_headers()
            self.wfile.write(json.dumps({"ok": ok, "description": self.path}).encode())

        def log_message(self, *_):
            pass

    with live_settings() as f, ThreadingHTTPServer(("127.0.0.1", 0), Telegram) as server:
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            with (
                patch.object(telegram_service, "_API", f"http://127.0.0.1:{server.server_port}/bot{{token}}/{{method}}"),
                patch.object(telegram_service, "_STATE_FILE", f.root / "telegram_chat_id.txt"),
            ):
                state = f.app.state
                assert telegram_test(f)["ok"] is False
                telegram_test(f, operator=False, status=403)
                telegram_test(f, headers={"origin": "http://evil.test"}, status=403)
                no_secrets(telegram_test(f, route=TOKEN, status=422))
                save(f, {"telegram_enabled": True, "telegram_bot_token": TOKEN, "telegram_chat_id": "-1",
                         "telegram_notify_presence": False})
                save_version = get(f)["version"]
                old_route = get(f)["telegram_route_version"]
                document(f.path, {"telegram_enabled": True, "telegram_bot_token": OTHER_TOKEN, "ai_enabled": False,
                                  "telegram_chat_id": "-2", "telegram_notify_presence": False})
                drift = get(f)
                assert drift["telegram_delivery_chat_id"] == "-1"
                assert drift["version"] != save_version and drift["disk_drift"]
                assert drift["values"]["telegram_chat_id"] == "-1"
                assert drift["disk_values"] == {"telegram_chat_id": "-2"}
                assert drift["telegram_route_version"] == old_route
                no_secrets(drift)
                save(f, {"ai_fps": 6}, version=save_version, status=409)
                assert save(f, {"ai_fps": 6})["values"]["telegram_chat_id"] == "-1"
                assert json.loads(f.path.read_text())["values"]["telegram_chat_id"] == "-2"
                assert telegram_test(f, route=old_route)["ok"] is True
                path, payload = requests.get(timeout=2)
                assert path == f"/bot{TOKEN}/sendMessage" and payload["chat_id"] == "-1"
                with Session(f.engine) as db:
                    db.add_all([Employee(id=1, name="fixture"),
                                Camera(id=1, name="fixture", nvr_host="127.0.0.1", username="u",
                                       password="p", channel=1)])
                    db.commit()
                old = state.telegram
                old.send_text("first queued")
                assert first_http_entered.wait(2)
                assert requests.get(timeout=2)[1]["text"] == "first queued"
                old.send_text("do not deliver")
                state.presence.observe(1, 1, "FACE", utcnow())
                stop = old.stop

                def flush_during_handoff():
                    assert old._queue.qsize() == 1
                    state.presence.flush()
                    assert old._queue.qsize() == 1  # new policy cannot route this presence to the old chat
                    stop()

                with patch.object(old, "stop", side_effect=flush_during_handoff):
                    save(f, {"telegram_bot_token": OTHER_TOKEN, "telegram_chat_id": "-2",
                             "telegram_notify_presence": True})
                release_first_http.set()
                old._sender.join(2)
                assert not old._sender.is_alive() and requests.empty() and old._queue.empty()
                stale = telegram_test(f, route=old_route, status=409)
                assert stale == {"detail": "TELEGRAM_CONFIGURATION_CHANGED"} and requests.empty()
                failure = telegram_test(f)
                assert failure == {"ok": False, "code": "TELEGRAM_HTTP_403"}
                no_secrets(failure)
                assert requests.get(timeout=2)[0] == f"/bot{OTHER_TOKEN}/sendMessage"
                current = get(f)
                replacement = save(f, {"telegram_bot_token": TOKEN})
                assert replacement["telegram_delivery_chat_id"] == current["telegram_delivery_chat_id"]
                telegram_test(f, route=current["telegram_route_version"], status=409)
                assert requests.empty()
                save(f, {"telegram_chat_id": "-3"})
                partial = telegram_test(f)
                assert partial == {"ok": False, "code": "TELEGRAM_REQUEST_FAILED"}
                no_secrets(partial)
                assert requests.get(timeout=2)[1]["chat_id"] == "-3"
                save(f, {"telegram_enabled": False})
                assert state.telegram is None
                assert telegram_test(f)["ok"] is False and requests.empty()
                cache = f.root / "telegram_chat_id.txt"
                cache.write_text("-777\n", encoding="utf-8")
                assert telegram_service.TelegramNotifier(OTHER_TOKEN).chat_id == ""
                assert cache.read_text(encoding="utf-8") == "-777\n"
        finally:
            release_first_http.set()
            server.shutdown()
            server_thread.join()

@test
def test_notification_flag_keeps_discovered_chat_when_cache_cannot_be_written():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from queue import Queue
    from threading import Event, Thread
    from app.services import telegram_service

    discovery_entered, allow_discovery_reply = Event(), Event()
    release_message = Event()
    messages = Queue()

    class Telegram(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/getUpdates"):
                updates = []
                if self.path.startswith(f"/bot{TOKEN}/"):
                    discovery_entered.set()
                    assert allow_discovery_reply.wait(4)
                    updates = [{"update_id": 1, "message": {"chat": {"id": -42, "type": "group"}}}]
                result = {"ok": True, "result": updates}
            else:
                messages.put((self.path, body["chat_id"]))
                if body["text"] == "already admitted":
                    assert release_message.wait(4)
                result = {"ok": True}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        def log_message(self, *_):
            pass

    with live_settings() as f, ThreadingHTTPServer(("127.0.0.1", 0), Telegram) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        invalid_cache = f.root / "not-a-chat-file"
        invalid_cache.mkdir()
        state = f.app.state
        try:
            with (
                patch.object(telegram_service, "_API", f"http://127.0.0.1:{server.server_port}/bot{{token}}/{{method}}"),
                patch.object(telegram_service, "_STATE_FILE", invalid_cache),
            ):
                try:
                    save(f, {"telegram_enabled": True, "telegram_bot_token": TOKEN})
                    assert discovery_entered.wait(2)
                    before_discovery = get(f)
                    assert before_discovery["telegram_delivery_chat_id"] == ""
                    allow_discovery_reply.set()
                    deadline = time.monotonic() + 3
                    while get(f)["telegram_delivery_chat_id"] != "-42" and time.monotonic() < deadline:
                        time.sleep(.01)
                    initial = get(f)
                    assert initial["telegram_delivery_chat_id"] == "-42"
                    telegram_test(f, route=before_discovery["telegram_route_version"], status=409)
                    assert messages.empty()
                    previous = state.telegram
                    previous.send_text("already admitted")
                    assert messages.get(timeout=2) == (f"/bot{TOKEN}/sendMessage", "-42")
                    previous.send_text("should be discarded")
                    after_toggle = save(f, {"telegram_notify_presence": False})
                    release_message.set()
                    previous._sender.join(2)
                    assert not previous._sender.is_alive() and messages.empty()
                    assert after_toggle["telegram_delivery_chat_id"] == "-42"
                    assert telegram_test(f)["ok"]
                    assert messages.get(timeout=2) == (f"/bot{TOKEN}/sendMessage", "-42")
                    switched = save(f, {"telegram_bot_token": OTHER_TOKEN})
                    assert switched["telegram_delivery_chat_id"] == ""
                    telegram_test(f, route=after_toggle["telegram_route_version"], status=409)
                    assert not telegram_test(f)["ok"] and messages.empty()
                finally:
                    allow_discovery_reply.set()
                    release_message.set()
                    if state.telegram is not None:
                        state.telegram.stop()
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def diagnostics():
    module = feature("app.services.diagnostics_service")
    debug_api = feature("app.api.debug")
    with api(env={"AI_ENABLED": "false", "TELEGRAM_ENABLED": "false"}) as f, ExitStack() as stack:
        from app.rtsp.manager import ReaderManager
        from app.services.presence_recorder import PresenceRecorder
        from app.services.recording_service import RecordingManager
        # Tool resolution is an OS boundary; no child process is ever started.
        with patch("app.rtsp.manager.resolve_ffmpeg", return_value=(None, None)):
            manager = ReaderManager()
        with Session(f.engine) as db:
            db.add(Camera(id=1, name="Отключённая камера", nvr_host="127.0.0.1", username=USERNAME,
                          password=PASSWORD, channel=1, enabled=False))
            db.commit()
        state = f.app.state
        state.manager, state.ai_worker, state.face_engine = manager, None, None
        state.presence = PresenceRecorder(f.engine)
        state.model_bundle, state.gallery_migration = None, None
        state.recordings = RecordingManager(f.engine, f.root / "recordings", None, None)
        stack.callback(state.recordings.shutdown)
        state.recording_error, state.playbacks, state.playback_error = None, None, None
        state.diagnostics = module.DiagnosticsService(state, f.engine, f.active)
        f.app.include_router(debug_api.router)
        yield f


@test
def test_journal_diagnostics_never_export_tokens_images_or_raw_failure_text():
    with diagnostics() as f:
        raw = dict(state="JOURNAL_DEGRADED", error_code=URL, pending_commands=4,
                   pending_updates=float("nan"), pending_barriers=True,
                   blocked_generations=2, reserved_generations=3, active_visits=5,
                   pending_acknowledgements=1, accepting=False, writer_alive=True,
                   thumbnail=TOKEN, snapshot=COOKIE, visit_id=AUTH)
        f.app.state.human_journal = SimpleNamespace(health_snapshot=lambda: raw)
        view = f.client.json("GET", "/api/debug/status")
        no_secrets(view)
        assert view["journal"]["state"] == "JOURNAL_DEGRADED"
        assert view["journal"]["error_code"] == "JOURNAL_DEGRADED"
        assert view["journal"]["pending_commands"] == 4
        assert view["journal"]["pending_updates"] is None and view["journal"]["pending_barriers"] is None
        assert "scene" not in view
        assert not {"snapshot", "job_id", "thumbnail", "visit_id"} & view["journal"].keys()


@test
def test_diagnostics_reports_actual_ai_off_camera_off_and_time_tracking_state():
    with diagnostics() as f:
        view = f.client.json("GET", "/api/debug/status")
        assert view["tools"]["ffmpeg_available"] is False
        assert view["tools"]["ffprobe_available"] is False
        assert view["ai"]["enabled"] is False
        assert not any(view["ai"]["providers"].values())
        assert view["time_tracking"]["cameras"] == 1
        assert view["time_tracking"]["time_tracking_cameras"] == 0
        assert view["time_tracking"]["time_tracking_online"] == 0
        assert view["time_tracking"]["recorder"]["last_error"] is None
        camera = next(row for row in view["cameras"] if row["id"] == 1)
        assert camera["status"] == "OFFLINE" and camera["reconnect_count"] == 0
        assert {"current_fps", "seconds_since_last_frame", "error"} <= camera.keys()
        assert view["recordings"]["sessions"] == []
        assert view["recordings"]["storage"]["oldest_available"] is None
        assert view["updated_at"]
        no_secrets(view)


@test
def test_diagnostics_distinguishes_unmeasured_ai_from_measured_zero_and_preserves_queue():
    from app.ai.inference_metrics import InferenceMetrics
    from app.database.models import CameraProfile
    with diagnostics() as f:
        state = f.app.state
        f.active.ai_enabled = True
        with Session(f.engine) as db:
            db.get(Camera, 1).enabled = True
            db.add(CameraProfile(camera_id=1, ai_enabled=True, ai_fps=4, time_tracking=False, hidden=True))
            db.commit()
        missing = f.client.json("GET", "/api/debug/status")["ai"]
        assert missing["worker_available"] is False
        assert missing["processed_fps_10s"] is None and missing["pending_cameras"] is None
        metrics = InferenceMetrics()
        metrics.configure(1, 4, 100.)
        state.ai_worker = SimpleNamespace(is_alive=lambda: True, inference_snapshot=lambda: metrics.snapshots(101.),
                                          face_inference_unavailable=lambda: None)
        zero = f.client.json("GET", "/api/debug/status")["ai"]
        assert (zero["processed_fps_10s"], zero["processing_cameras"], zero["pending_cameras"]) == (0, 0, 0)
        assert zero["face_inference_unavailable"] is None
        state.ai_worker.face_inference_unavailable = lambda: True
        metrics.complete(1, 100., 100.5)
        metrics.pending(1, 100.75)
        view = f.client.json("GET", "/api/debug/export")["status"]
        assert (view["ai"]["target_fps"], view["ai"]["processed_fps_10s"], view["ai"]["measured_cameras"]) == (4, .1, 1)
        assert (view["ai"]["processing_cameras"], view["ai"]["pending_cameras"]) == (1, 1)
        assert view["ai"]["oldest_pending_seconds"] == .25
        assert view["ai"]["face_inference_unavailable"] is True
        state.ai_worker.face_inference_unavailable = lambda: False
        assert f.client.json("GET", "/api/debug/status")["ai"]["face_inference_unavailable"] is False
        assert view["telegram"] == {"state": "DISABLED"}
        no_secrets(view)
        from app.services.telegram_service import TelegramNotifier
        f.active.telegram_enabled = True
        assert f.client.json("GET", "/api/debug/status")["telegram"] == {"state": "TOKEN_REQUIRED"}
        f.active.telegram_bot_token = TOKEN
        state.telegram = TelegramNotifier(TOKEN, "-123456789")  # no sender or outbound request
        telegram = f.client.json("GET", "/api/debug/export")["status"]["telegram"]
        assert telegram == {"state": "CONFIGURED"}


@test
def test_diagnostics_reports_missing_models_without_constructing_sessions():
    with diagnostics() as f:
        view = f.client.json("GET", "/api/debug/status")
        models = view["models"]
        assert models["bundle_id"] is None and models["face_model_id"] is None
        assert models["error_code"] == "MODEL_MISSING"
        assert models["component_status"] == {
            key: "MODEL_MISSING" for key in ("person", "face_detection", "face_recognition")
        }
        assert models["gallery_migration"] is None
        no_secrets(view)


@test
def test_model_diagnostics_projects_only_safe_ids_and_codes():
    from attendance_test_support import model_bundle_fixture
    with diagnostics() as f:
        bundle = model_bundle_fixture()
        bundle.metadata["private_path"] = URL
        bundle.component_paths["person"] = Path(USERNAME) / PASSWORD
        bundle.component_status.update(scene_detector=URL, scene=URL, **{AUTH: COOKIE})
        f.app.state.model_bundle = bundle
        f.app.state.gallery_migration = {
            "face_model_id": "b" * 64, "alignment_id": "arcface-5pt-112-v1",
            "stored_faces_count": 6, "usable_faces_count": 4, "faces_reencoded": 3,
            "faces_need_reenrollment": 2, "employees_needing_photos": [1, 2, TOKEN],
            "employee_names": [USERNAME], "source_url": URL, "embedding": PASSWORD,
            "error_code": "GALLERY_CHANGED",
        }
        view = f.client.json("GET", "/api/debug/status")
        models = view["models"]
        assert models["bundle_id"] == "a" * 64 and models["face_model_id"] == "b" * 64
        assert models["alignment_id"] == "arcface-5pt-112-v1"
        assert "scene" not in models["component_status"]
        assert models["error_code"] is None
        assert models["gallery_migration"] == {
            "face_model_id": "b" * 64, "alignment_id": "arcface-5pt-112-v1",
            "stored_faces_count": 6, "usable_faces_count": 4, "faces_reencoded": 3,
            "faces_need_reenrollment": 2, "employees_needing_photos_count": 3,
            "error_code": "GALLERY_CHANGED",
        }
        no_secrets(view)
        assert "employees_needing_photos" not in models["gallery_migration"]
        assert "metadata" not in models and "component_paths" not in models
        bundle.bundle_id, bundle.face_model_id, bundle.alignment_id = URL, TOKEN, PASSWORD
        f.app.state.gallery_migration = {
            "face_model_id": AUTH, "alignment_id": COOKIE, "usable_faces_count": float("inf"),
            "employees_needing_photos": URL, "error_code": URL,
        }
        invalid = f.client.json("GET", "/api/debug/export")
        no_secrets(invalid)
        assert invalid["status"]["models"]["bundle_id"] is None
        assert invalid["status"]["models"]["face_model_id"] is None
        assert invalid["status"]["models"]["alignment_id"] is None
        assert invalid["status"]["models"]["gallery_migration"]["usable_faces_count"] is None
        assert invalid["status"]["models"]["gallery_migration"]["employees_needing_photos_count"] is None


@test
def test_model_failure_codes_remain_static_in_support_events():
    module = feature("app.services.diagnostics_service")
    ring = module.DiagnosticRing()
    codes = ("MODEL_MISSING", "MODEL_HASH_MISMATCH", "MODEL_CONTRACT_INVALID",
             "FACE_MODEL_UNAVAILABLE", "GALLERY_UNAVAILABLE", "GALLERY_CHANGED",
             "JOURNAL_DEGRADED", "CAPACITY_DEGRADED", "DECODE_SOFTWARE_FALLBACK",
             "ENROLLMENT_BUSY")
    for code in codes:
        ring.emit(logging.LogRecord("app.ai", logging.WARNING, __file__, 1, code, (), None))
    assert [item["code"] for item in ring.export()["events"]] == list(codes)


@test
def test_diagnostics_isolates_individual_failures_and_full_disk_remains_visible():
    with diagnostics() as f:
        state = f.app.state
        with patch.object(state.presence, "snapshot", side_effect=RuntimeError(URL + AUTH)), \
                patch("app.media.storage.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
            view = f.client.json("GET", "/api/debug/status")
        assert view["time_tracking"]["error_code"] == "DIAGNOSTICS_UNAVAILABLE"
        assert view["time_tracking"]["time_tracking_cameras"] == 0
        assert view["recordings"]["storage"]["free_bytes"] == 0
        assert view["cameras"][0]["status"] == "OFFLINE"
        no_secrets(view)
        with patch.object(state.recordings, "snapshot", side_effect=OSError(PASSWORD)):
            view = f.client.json("GET", "/api/debug/status")
        assert view["recordings"]["error_code"] == "DIAGNOSTICS_UNAVAILABLE"
        assert view["time_tracking"]["time_tracking_cameras"] == 0
        no_secrets(view)


@test
def test_diagnostics_preserves_recording_storage_failure_with_space_available():
    with diagnostics() as f:
        manager = f.app.state.recordings
        manager._maintenance_stop.set()
        manager._maintenance.join(timeout=2)
        assert not manager._maintenance.is_alive()
        with patch("app.media.storage.shutil.disk_usage", return_value=SimpleNamespace(free=10**12)):
            for reason, public in [("MEDIA_STORAGE_UNAVAILABLE", "MEDIA_STORAGE_UNAVAILABLE"),
                                   (URL + TOKEN, "MEDIA_STORAGE_UNAVAILABLE"), (None, None)]:
                manager.storage_error = reason
                report = f.client.json("GET", "/api/debug/export")
                view = report["status"]["recordings"]
                assert view["storage"]["free_bytes"] == 10**12 and not view["storage"]["full"]
                assert view["storage"]["reason_code"] == public and view["error_code"] == public
                no_secrets(report)


@test
def test_diagnostic_ring_bounds_sequence_pagination_and_rejects_invalid_queries():
    with diagnostics() as f:
        ring = f.app.state.diagnostics.ring
        for index in range(205):
            ring.emit(logging.LogRecord("app.rtsp.reader", logging.WARNING, __file__, 1,
                                        "STREAM_UNAVAILABLE %s", (index,), None))
        first = f.client.json("GET", "/api/debug/events?after=0&limit=100")
        assert len(first["events"]) == 100
        seq = [item["sequence"] for item in first["events"]]
        assert seq == list(range(6, 106))
        second = f.client.json("GET", "/api/debug/events?after=105&limit=100")
        assert [item["sequence"] for item in second["events"]] == list(range(106, 206))
        assert f.client.json("GET", "/api/debug/events?after=205")["events"] == []
        for query in ("limit=101", "limit=0", "after=-1", "limit=not-a-number"):
            f.client.json("GET", "/api/debug/events?" + query, status=422)


@test
def test_log_ring_sanitizes_before_retention_and_never_keeps_raw_record_or_exception():
    module = feature("app.services.diagnostics_service")
    ring = module.DiagnosticRing()

    class Sensitive:
        def __str__(self):
            return URL + " Authorization: Bearer " + AUTH + " Cookie: session=" + COOKIE

    value = Sensitive()
    retained = weakref.ref(value)
    try:
        raise RuntimeError(PASSWORD)
    except RuntimeError:
        record = logging.LogRecord("app.media", logging.ERROR, __file__, 1,
                                   "unexpected %s", (value,), sys.exc_info())
        record.authorization = AUTH
        record.cookie = COOKIE
        record.body = {"telegram_bot_token": TOKEN}
        ring.emit(record)
    record_ref = weakref.ref(record)
    del value, record
    gc.collect()
    assert retained() is None and record_ref() is None, "Ring retained a raw logging payload"
    result = ring.events(after=0, limit=100)
    assert len(result["events"]) == 1
    assert result["events"][0]["code"] == "UNEXPECTED_ERROR"
    no_secrets(result)
    # Inspect the retained sanitized buffer too, not just its export projection.
    no_secrets(vars(ring))


@test
def test_export_allowlists_status_events_and_settings_without_secret_values():
    with diagnostics() as f:
        save(f, {"telegram_bot_token": TOKEN})
        ring = f.app.state.diagnostics.ring
        ring.emit(logging.LogRecord("app.media", logging.ERROR, __file__, 1,
                                    "Authorization: %s Cookie: %s %s", (AUTH, COOKIE, URL), None))
        bundle = f.client.json("GET", "/api/debug/export")
        assert {"status", "events", "settings"} <= bundle.keys()
        assert bundle["settings"]["values"]["has_telegram_bot_token"] is True
        assert bundle["status"]["time_tracking"]["recorder"]["open_segments"] == 0
        no_secrets(bundle)
        assert f.active.database_url not in json.dumps(bundle)


@test
def test_reader_unexpected_network_error_and_server_logs_hide_complete_credentials():
    from app.rtsp.reader import RTSPReader
    reader = RTSPReader(1, "Camera", URL, source_revision=1, ffmpeg_path="not-started",
                        ffprobe_path="not-started")
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(self.format(record))

    def external_failure():
        reader._stop_event.set()
        raise RuntimeError(URL + " Authorization: " + AUTH)

    logger = logging.getLogger("app.rtsp.reader")
    handler, old_level = Capture(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with patch.object(reader, "_connect_and_read", side_effect=external_failure):
            reader._run()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    assert reader.snapshot()["error"] == "STREAM_UNAVAILABLE"
    no_secrets(reader.snapshot())
    no_secrets(records)


@test
def test_diagnostics_projects_scalar_allowlists_not_runtime_objects_or_raw_errors():
    from app.rtsp.reader import CameraStatus, RTSPReader
    with diagnostics() as f:
        reader = RTSPReader(1, "Camera", URL, source_revision=1, ffmpeg_path=None, ffprobe_path=None)
        reader.last_error = URL + " Authorization: " + AUTH
        reader.resolution, reader.codec = URL, COOKIE
        reader.current_fps = float("nan")
        reader._set_status(CameraStatus.ERROR)
        reader.command_args = ["ffmpeg", "-i", URL]
        f.app.state.manager._readers[1] = reader
        f.app.state.ai_providers = {
            "person_detection": ["CPUExecutionProvider", TOKEN],
            "scene_encoder": ["CPUExecutionProvider"], "scene_decoder": ["CPUExecutionProvider"],
        }
        view = f.client.json("GET", "/api/debug/status")
        no_secrets(view)
        assert view["ai"]["providers"]["person_detection"] == ["CPUExecutionProvider"]
        assert not {"scene_encoder", "scene_decoder"} & view["ai"]["providers"].keys()
        camera = next(row for row in view["cameras"] if row["id"] == 1)
        assert camera["error"] == "STREAM_UNAVAILABLE"
        assert camera["current_fps"] is None
        assert "command_args" not in camera and "rtsp_url" not in camera


def formatted_server_record(formatter, record):
    """Exercise the installed formatter via real handler/filter error handling."""
    import io
    from contextlib import redirect_stderr
    from app.services.diagnostics_service import SafeLogFilter
    output, errors = io.StringIO(), io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(formatter)
    handler.addFilter(SafeLogFilter())
    try:
        with redirect_stderr(errors):
            handler.handle(record)
    finally:
        handler.close()
    assert not errors.getvalue(), "Sanitized server record caused a logging formatter error"
    return output.getvalue()


@test
def test_real_uvicorn_access_formatter_preserves_http_status_without_request_secrets():
    from uvicorn.logging import AccessFormatter
    from urllib.parse import urlencode
    query = urlencode({"token": TOKEN, "authorization": AUTH, "cookie": COOKIE, "url": URL})
    for colored in (False, True):
        record = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1,
            '%s - "%s %s HTTP/%s" %d',
            ("127.0.0.1:54321", "GET", "/api/debug/status?" + query, "1.1", 206), None)
        record.headers = {"Authorization": "Bearer " + AUTH, "Cookie": COOKIE}
        record.body = {"telegram_bot_token": TOKEN}
        result = formatted_server_record(AccessFormatter(
            '%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
            use_colors=colored), record)
        assert "GET" in result and "/api/debug/status" in result
        assert "206" in result and "HTTP/1.1" in result
        no_secrets(result)
        # Query encoding must not turn concealment into a literal-only test.
        assert query not in result and "TEST_ONLY" not in result
        no_secrets(vars(record))


@test
def test_real_uvicorn_colored_default_formatter_keeps_numeric_pid_and_redacts_color_message():
    from uvicorn.logging import DefaultFormatter
    record = logging.LogRecord("uvicorn.error", logging.INFO, __file__, 1,
                               "Started server process [%d]", (73129,), None)
    record.color_message = "Started server process [\033[36m%d\033[0m]"
    result = formatted_server_record(DefaultFormatter("%(levelprefix)s %(message)s", use_colors=True), record)
    assert "73129" in result and "%d" not in result
    # The alternate color template is another rendering path, not trusted content.
    record = logging.LogRecord("uvicorn.error", logging.INFO, __file__, 1,
        "Server listening on %s port %d", (URL, 8765), None)
    record.color_message = "Server %s port %d Authorization: " + AUTH + " Cookie: " + COOKIE
    result = formatted_server_record(DefaultFormatter("%(levelprefix)s %(message)s", use_colors=True), record)
    assert "8765" in result and "%s" not in result and "%d" not in result
    no_secrets(result)
    no_secrets(vars(record))


@test
def test_real_uvicorn_error_formatter_discards_exception_and_cached_rendering_context():
    from uvicorn.logging import DefaultFormatter
    try:
        raise RuntimeError(URL + " Authorization: " + AUTH)
    except RuntimeError as exc:
        record = logging.LogRecord("uvicorn.error", logging.ERROR, __file__, 1,
                                   "ASGI failure: %s", (exc,), sys.exc_info())
        record.color_message = "ASGI failure %s " + TOKEN
        record.exc_text = "cached traceback " + PASSWORD
        record.stack_info = "cached stack " + COOKIE
        record.headers = {"authorization": AUTH}
        result = formatted_server_record(DefaultFormatter("%(levelprefix)s %(message)s", use_colors=True), record)
    assert "UNEXPECTED_ERROR" in result
    no_secrets(result)
    no_secrets(vars(record))


def startup_logging_output(mode):
    """Run real entrypoint/Config ordering, replacing only server socket serving."""
    import io
    import runpy
    import uvicorn
    from contextlib import redirect_stdout, redirect_stderr
    from app.database import database as database_module
    output, errors = io.StringIO(), io.StringIO()
    observed = []

    def emit_requests(server=None, *args, **kwargs):
        if server is not None:
            server.started = True  # The network boundary has been replaced, not Config.
        logging.getLogger("uvicorn.error").info(
            "Started server process [%d]", 73129,
            extra={"color_message": "Started server process [\033[36m%d\033[0m]"})
        access = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1,
            '%s - "%s %s HTTP/%s" %d',
            ("127.0.0.1:54321", "GET",
             "/api/debug/status?token=" + TOKEN + "&authorization=" + AUTH + "&cookie=" + COOKIE,
             "1.1", 206), None)
        access.headers = {"Authorization": "Bearer " + AUTH, "Cookie": COOKIE}
        access.body = {"password": PASSWORD}
        logging.getLogger("uvicorn.access").handle(access)
        observed.append(access)
        try:
            raise RuntimeError(URL + " Authorization: " + AUTH)
        except RuntimeError as exc:
            failure = logging.LogRecord("uvicorn.error", logging.ERROR, __file__, 1,
                "ASGI failure: %s", (exc,), sys.exc_info())
            failure.color_message = "Failure %s " + TOKEN
            failure.headers = {"Cookie": COOKIE}
            logging.getLogger("uvicorn.error").handle(failure)
            observed.append(failure)

    with database() as (engine, root), ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {
            "DATABASE_URL": f"sqlite:///{(root / 'startup.db').as_posix()}",
            "OPERATOR_SETTINGS_PATH": str(root / "operator-settings.json"),
            "RECORDING_ROOT": str(root / "recordings"),
            "AI_ENABLED": "false", "TELEGRAM_ENABLED": "false",
        }, clear=True))
        active = config.Settings(_env_file=None, app_host="127.0.0.1", app_port=0)
        stack.enter_context(patch.object(config, "settings", active))
        stack.enter_context(patch.object(database_module, "engine", engine))
        # Fresh process-equivalent handler state; restore caller's logging afterwards.
        for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "app"):
            logger = logging.getLogger(name)
            for key, value in (("handlers", []), ("filters", []), ("level", logging.NOTSET),
                               ("propagate", True), ("disabled", False)):
                stack.enter_context(patch.object(logger, key, value))
        stack.enter_context(redirect_stdout(output))
        stack.enter_context(redirect_stderr(errors))
        if mode == "programmatic":
            stack.enter_context(patch.object(uvicorn.Server, "run", emit_requests))
            runpy.run_path(str(config.BASE_DIR / "main.py"), run_name="__main__")
        else:
            # Config precedes application import in the supported CLI path.
            stack.enter_context(patch.dict(sys.modules))
            sys.modules.pop("main", None)
            server_config = uvicorn.Config("main:app", host="127.0.0.1", port=0,
                                           lifespan="off", use_colors=True)
            server_config.load_app()
            emit_requests()
    rendered = output.getvalue() + errors.getvalue()
    assert "--- Logging error ---" not in rendered
    assert "GET" in rendered and "/api/debug/status" in rendered and "206" in rendered
    assert "73129" in rendered and "%d" not in rendered
    no_secrets(rendered)
    assert "UNEXPECTED_ERROR" in rendered and "Traceback (most recent call last)" not in rendered
    for record in observed:
        no_secrets(vars(record))


@test
def test_programmatic_main_startup_preserves_sanitized_logging_after_real_uvicorn_config():
    startup_logging_output("programmatic")


@test
def test_uvicorn_import_startup_preserves_sanitized_logging_after_real_config_load_app():
    startup_logging_output("import")


def _face_window(incarnation, revision, **changes):
    raw = {"camera_id": 1, "camera_incarnation": incarnation, "source_revision": revision,
           "window_start": "2026-12-08T10:00:00+00:00", "window_seconds": 120.5, "frames": 40,
           "unavailable_frames": 2, "deferred": 3, "attempts": 12, "threshold": 0.6,
           "outcomes": {"no_face": 1, "face_rejected": 2, "no_match_available": 3, "below_threshold": 4,
                        "pending": 0, "confirmed": 2},
           "reasons": {"FACE_TOO_SMALL": 2, "BLURRY_FACE": 2, "LOW_FACE_SCORE": 4}, "state": "MEASURED"}
    raw.update(changes)
    return raw


@test
def test_face_statistics_projection_keeps_states_apart_and_never_sums_overlapping_reasons():
    module = feature("app.services.diagnostics_service")
    ident = "a" * 32
    project = lambda raw, **kw: module.face_statistics(
        raw, **{"eligible": True, "camera_id": 1, "incarnation": ident, "source_revision": 4, **kw})
    measured = project(_face_window(ident, 4))
    assert measured["state"] == "MEASURED" and measured["attempts"] == 12 and measured["frames"] == 40
    assert sum(measured["outcomes"].values()) == measured["attempts"] and len(measured["outcomes"]) == 6
    assert measured["reasons"] == {"BLURRY_FACE": 2, "FACE_TOO_SMALL": 2, "LOW_FACE_SCORE": 4}
    assert "people" not in measured and "persons" not in measured
    # A measured zero keeps its counters; absence of a window never does.
    zero = project(_face_window(ident, 4, attempts=0, reasons={}, outcomes=dict.fromkeys(measured["outcomes"], 0)))
    assert zero["state"] == "MEASURED" and zero["attempts"] == 0 and zero["frames"] == 40
    empty = project(_face_window(ident, 4, frames=0, unavailable_frames=0, attempts=0, deferred=0, reasons={},
                                 outcomes=dict.fromkeys(measured["outcomes"], 0), state="NO_MEASUREMENT"))
    assert (empty["state"], empty["cause"], empty["attempts"], empty["frames"]) == ("NO_MEASUREMENT", "EMPTY_WINDOW", None, None)
    blocked = project(_face_window(ident, 4, frames=5, unavailable_frames=5, attempts=0, deferred=0,
                                   outcomes=dict.fromkeys(measured["outcomes"], 0), state="NO_MEASUREMENT",
                                   reasons={"GALLERY_UNAVAILABLE": 5}))
    assert (blocked["state"], blocked["cause"], blocked["attempts"], blocked["frames"]) == (
        "NO_MEASUREMENT", "ALL_FRAMES_UNAVAILABLE", None, 5)
    assert blocked["reasons"] == {"GALLERY_UNAVAILABLE": 5}
    assert project(None)["cause"] == "NOT_REPORTED" and project(None, worker_available=False)["cause"] == "WORKER_UNAVAILABLE"
    off = project(_face_window(ident, 4), eligible=False)
    assert off["state"] == "NO_AI" and off["attempts"] is None and off["outcomes"] is None
    # Another camera instance or source generation never inherits the old numbers.
    assert project(_face_window("b" * 32, 4))["cause"] == "SOURCE_CHANGED"
    assert project(_face_window(ident, 3))["cause"] == "SOURCE_CHANGED"
    assert project(_face_window(ident, 4, camera_id=2))["cause"] == "INVALID_SNAPSHOT"
    # Incoherent snapshots are hidden, not repaired or displayed.
    broken = (_face_window(ident, 4, attempts=13), _face_window(ident, 4, frames=-1), _face_window(ident, 4, deferred=True),
              _face_window(ident, 4, window_seconds=float("nan")), _face_window(ident, 4, window_start="x"),
              _face_window(ident, 4, unavailable_frames=41), _face_window(ident, 4, state="NO_AI"),
              _face_window(ident, 4, outcomes={"confirmed": 12}), _face_window(ident, 4, state="NO_MEASUREMENT"))
    for raw in broken:
        hidden = project(raw)
        assert hidden["state"] == "NO_MEASUREMENT" and hidden["cause"] == "INVALID_SNAPSHOT" and hidden["attempts"] is None, raw
    # Free text, unknown reason keys and extra fields are dropped; no name or vector leaves.
    noisy = project(_face_window(ident, 4, reasons={"FACE_TOO_SMALL": 1, URL: 5, "Иван Иванов": 2, "NO_FACE": -1},
                                 name="Иван Иванов", embedding=[0.1], image=TOKEN))
    assert noisy["reasons"] == {"FACE_TOO_SMALL": 1}
    assert not {"name", "embedding", "image", "camera_incarnation"} & noisy.keys()
    no_secrets(noisy)


@test
def test_diagnostics_projects_face_statistics_per_camera_without_old_numbers_after_replacement():
    from app.database.models import CameraProfile
    from sqlalchemy import text
    with diagnostics() as f:
        state = f.app.state
        f.active.ai_enabled = True
        with Session(f.engine) as db:
            db.get(Camera, 1).enabled = True
            db.add(Camera(id=2, name="Без AI", nvr_host="127.0.0.1", username=USERNAME, password=PASSWORD,
                          channel=2, enabled=True))
            db.flush()
            db.add_all([CameraProfile(camera_id=1, ai_enabled=True, ai_fps=4, time_tracking=False, hidden=True),
                        CameraProfile(camera_id=2, ai_enabled=False, ai_fps=None, time_tracking=False, hidden=True)])
            db.commit()
            ident = db.execute(text("SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=1")).scalar_one()
            revision = db.get(CameraProfile, 1).source_revision
        reported = {1: _face_window(ident, revision), 2: _face_window("c" * 32, 1, camera_id=2)}
        state.ai_worker = SimpleNamespace(is_alive=lambda: True, inference_snapshot=lambda: {},
                                          face_inference_unavailable=lambda: None,
                                          face_statistics_snapshot=lambda: reported)
        cameras = {row["id"]: row for row in f.client.json("GET", "/api/debug/status")["cameras"]}
        assert cameras[1]["face_statistics"]["state"] == "MEASURED" and cameras[1]["face_statistics"]["attempts"] == 12
        assert cameras[2]["face_statistics"]["state"] == "NO_AI" and cameras[2]["face_statistics"]["outcomes"] is None
        # Only collection-independent state: no collection service is configured at all.
        assert getattr(state, "face_collection", None) is None
        # Camera replaced under the same ID: the old window must not appear under the new camera.
        with Session(f.engine) as db:
            db.execute(text("UPDATE operator_camera_incarnations SET incarnation=:v WHERE camera_id=1"), {"v": "d" * 32})
            db.commit()
        replaced = f.client.json("GET", "/api/debug/export")["status"]["cameras"][0]["face_statistics"]
        assert (replaced["state"], replaced["cause"], replaced["attempts"]) == ("NO_MEASUREMENT", "SOURCE_CHANGED", None)
        # A worker that cannot report, or raises, never takes the camera table down.
        state.ai_worker = SimpleNamespace(is_alive=lambda: True, inference_snapshot=lambda: {},
                                          face_inference_unavailable=lambda: None)
        assert f.client.json("GET", "/api/debug/status")["cameras"][0]["face_statistics"]["cause"] == "WORKER_UNAVAILABLE"
        def broken():
            raise RuntimeError(URL)
        state.ai_worker.face_statistics_snapshot = broken
        view = f.client.json("GET", "/api/debug/status")
        assert view["cameras"][0]["face_statistics"]["cause"] == "WORKER_UNAVAILABLE"
        no_secrets(view)


@test
def test_face_statistics_are_no_ai_for_every_camera_while_ai_is_disabled_in_settings():
    from app.database.models import CameraProfile
    with diagnostics() as f:
        f.active.ai_enabled = False
        with Session(f.engine) as db:
            db.get(Camera, 1).enabled = True
            db.add(CameraProfile(camera_id=1, ai_enabled=True, ai_fps=4, time_tracking=False, hidden=True))
            db.commit()
        f.app.state.ai_worker = SimpleNamespace(is_alive=lambda: True, inference_snapshot=lambda: {},
                                                face_inference_unavailable=lambda: None,
                                                face_statistics_snapshot=lambda: {1: _face_window("a" * 32, 1)})
        assert f.client.json("GET", "/api/debug/status")["cameras"][0]["face_statistics"]["state"] == "NO_AI"


if __name__ == "__main__":
    failures = 0
    for case in TESTS:
        try:
            case()
            print(f"PASS {case.__name__}")
        except Exception:
            failures += 1
            print(f"FAIL {case.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - failures}/{len(TESTS)} tests passed")
    sys.exit(bool(failures))
