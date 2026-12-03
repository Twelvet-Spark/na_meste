"""Validate, persist and apply operator policy as one serialized transaction."""
import logging
from contextlib import nullcontext
from pathlib import Path

from fastapi import HTTPException
from pydantic_settings import SecretsSettingsSource

from app.config import BASE_DIR, Settings
from app.operator_settings import (
    CATEGORIES, EDITABLE, SECRET, WRITE_LOCK, OverrideError, dotenv_fields, environment_fields,
    read_document, replace_document, settings_path, source_fields, valid_telegram_chat, validate_values,
)

logger = logging.getLogger("app.operator.settings")


def _public_values(settings):
    result = {name: getattr(settings, name) for name in CATEGORIES if name != SECRET}
    token = settings.telegram_bot_token.strip()
    result["has_telegram_bot_token"] = bool(token)
    if not valid_telegram_chat(result["telegram_chat_id"]) or (token and token in result["telegram_chat_id"]):
        result["telegram_chat_id"] = ""
    return result


class SettingsService:
    def __init__(self, active, *, path=None, env_file=BASE_DIR / ".env", runtime=None):
        self.active, self.runtime = active, runtime
        self.path = Path(path) if path is not None else settings_path()
        self.env_file = env_file
        schema = Settings.model_json_schema(by_alias=False)["properties"]
        self.constraints = {key: {name: value for name, value in schema[key].items()
                                 if name in {"type", "minimum", "maximum", "exclusiveMinimum",
                                             "exclusiveMaximum", "enum", "minLength", "maxLength"}}
                            for key in CATEGORIES}

    def _effective(self, values):
        try:
            return Settings(_env_file=self.env_file, **values)
        except Exception:
            raise HTTPException(422, "OPERATOR_SETTINGS_INVALID_EFFECTIVE_CONFIG") from None

    def _snapshot(self, values, version, effective):
        try:
            environment = environment_fields(Settings)
            dotenv = dotenv_fields(Settings, self.env_file)
            secrets = source_fields(SecretsSettingsSource(Settings), Settings)
        except Exception:
            raise HTTPException(503, "OPERATOR_SETTINGS_SOURCES_UNAVAILABLE") from None
        return {
            "version": version, "values": _public_values(effective),
            "fields": {name: {
                "category": category, "read_only": name not in EDITABLE,
                "constraints": self.constraints[name], "locked": name in environment,
                "source": ("environment" if name in environment else "operator" if name in values
                           else "dotenv" if name in dotenv else "file_secret" if name in secrets else "default"),
                "overridden": name in values,
            } for name, category in CATEGORIES.items()},
        }

    def snapshot(self):
        with WRITE_LOCK:
            try:
                values, version = read_document(self.path, Settings)
            except OverrideError:
                raise HTTPException(503, "OPERATOR_SETTINGS_READ_FAILED") from None
            effective = self._effective(values)
            effective.attendance_utc_offset_minutes = self.active.attendance_utc_offset_minutes
            return self._snapshot(values, version, effective)

    def save(self, expected_version, values, reset_keys):
        # API and direct callers share validation; no token-bearing ValidationError escapes.
        if (not isinstance(expected_version, str) or len(expected_version) != 64
                or any(c not in "0123456789abcdef" for c in expected_version)
                or type(reset_keys) is not list or any(type(key) is not str for key in reset_keys)):
            raise HTTPException(422, "OPERATOR_SETTINGS_INVALID_REQUEST")
        if any(key not in EDITABLE for key in reset_keys):
            raise HTTPException(422, "OPERATOR_SETTINGS_UNKNOWN_FIELDS")
        try:
            changes = validate_values(values, Settings)
        except OverrideError as exc:
            raise HTTPException(422, str(exc)) from None
        if "telegram_chat_id" in changes and not valid_telegram_chat(changes["telegram_chat_id"]):
            raise HTTPException(422, "OPERATOR_SETTINGS_TELEGRAM_CHAT_INVALID")
        if set(changes) & set(reset_keys):
            raise HTTPException(422, "OPERATOR_SETTINGS_SAVE_RESET_OVERLAP")
        with WRITE_LOCK:
            try:
                locked = environment_fields(Settings)
            except Exception:
                raise HTTPException(503, "OPERATOR_SETTINGS_SOURCES_UNAVAILABLE") from None
            if locked & (set(changes) | set(reset_keys)):
                raise HTTPException(409, "OPERATOR_SETTINGS_ENVIRONMENT_LOCKED")
            try:
                stored, version = read_document(self.path, Settings)
            except OverrideError as exc:
                status = 503 if "READ_FAILED" in str(exc) else 409
                raise HTTPException(status, "OPERATOR_SETTINGS_EXTERNAL_CHANGE") from None
            if version != expected_version:
                raise HTTPException(409, "OPERATOR_SETTINGS_CONFLICT")
            merged = {key: value for key, value in stored.items() if key not in reset_keys}
            merged.update(changes)
            effective = self._effective(merged)
            # Only operator keys can hot-apply. Deployment resources may still
            # own their startup values even if .env was edited on disk.
            updates = {key: getattr(effective, key) for key in EDITABLE
                       if getattr(effective, key) != getattr(self.active, key)}
            candidate = self.active.model_copy(update=updates) if updates else self.active
            result = self._snapshot(merged, version, candidate)
            result["applied_keys"] = list(updates)
            prepare = self.runtime.prepare(candidate, updates) if self.runtime and updates else nullcontext()
            with prepare:
                try:
                    result["version"] = replace_document(self.path, merged, version, Settings)
                except OverrideError as exc:
                    code = str(exc)
                    raise HTTPException(409 if code == "OPERATOR_SETTINGS_CONFLICT" else 503, code) from None
                if updates:
                    # Keep existing `from app.config import settings` users
                    # attached. Publish the whole validated field set at once.
                    object.__setattr__(self.active, "__dict__", vars(candidate))
            logger.info("OPERATOR_SETTINGS_SAVED")
            return result

    def test_telegram(self):
        with WRITE_LOCK:
            if not self.active.telegram_enabled:
                return {"ok": False, "code": "TELEGRAM_DISABLED"}
            if not self.active.telegram_bot_token.strip():
                return {"ok": False, "code": "TELEGRAM_TOKEN_REQUIRED"}
            notifier = self.runtime.state.telegram if self.runtime else None
        if notifier is None:
            return {"ok": False, "code": "TELEGRAM_UNAVAILABLE"}
        return notifier.test_message()
