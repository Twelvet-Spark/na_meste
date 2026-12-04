"""Validate, persist and apply operator policy as one serialized transaction."""
import hmac
import logging
from contextlib import nullcontext
from pathlib import Path
from secrets import token_bytes

from fastapi import HTTPException
from pydantic_settings import SecretsSettingsSource

from app.config import BASE_DIR, Settings
from app.operator_settings import (
    CATEGORIES, EDITABLE, SECRET, WRITE_LOCK, OverrideError, dotenv_fields, environment_fields,
    read_document, replace_document, settings_path, source_fields, valid_telegram_chat, validate_values,
)

logger = logging.getLogger("app.operator.settings")
_REVISION_KEY = token_bytes(32)


def _opaque_revision(byte_digest):
    # Exposing an unkeyed digest would verify guesses at file contents, including secrets.
    return hmac.digest(_REVISION_KEY, bytes.fromhex(byte_digest), "sha256").hex()


def _public_chat(chat, *tokens):
    return chat if valid_telegram_chat(chat) and not any(token and token in chat for token in tokens) else None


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
        with WRITE_LOCK:
            try:
                stored, _version = read_document(self.path, Settings)
            except OverrideError:
                stored = {}
            self._running_sources = self._sources(stored)

    def _effective(self, values):
        try:
            return Settings(_env_file=self.env_file, **values)
        except Exception:
            raise HTTPException(422, "OPERATOR_SETTINGS_INVALID_EFFECTIVE_CONFIG") from None

    def _sources(self, values):
        try:
            environment = environment_fields(Settings)
            dotenv = dotenv_fields(Settings, self.env_file)
            secrets = source_fields(SecretsSettingsSource(Settings), Settings)
        except Exception:
            raise HTTPException(503, "OPERATOR_SETTINGS_SOURCES_UNAVAILABLE") from None
        return {name: ("environment" if name in environment else "operator" if name in values
                       else "dotenv" if name in dotenv else "file_secret" if name in secrets else "default")
                for name in CATEGORIES}

    def _snapshot(self, stored, version, running, disk, disk_sources, running_sources):
        tokens = running.telegram_bot_token.strip(), disk.telegram_bot_token.strip()
        values = {name: getattr(running, name) for name in CATEGORIES if name != SECRET}
        values["has_telegram_bot_token"] = bool(tokens[0])
        disk_values = {name: getattr(disk, name) for name in CATEGORIES
                       if name != SECRET and getattr(running, name) != getattr(disk, name)}
        values["telegram_chat_id"] = _public_chat(values["telegram_chat_id"], *tokens) or ""
        if "telegram_chat_id" in disk_values:
            disk_values["telegram_chat_id"] = _public_chat(disk_values["telegram_chat_id"], *tokens)
        return {
            "version": _opaque_revision(version), "values": values, "disk_values": disk_values,
            "disk_drift": bool(disk_values) or running.telegram_bot_token != disk.telegram_bot_token,
            "fields": {name: {
                "category": category, "read_only": name not in EDITABLE,
                "constraints": self.constraints[name], "locked": disk_sources[name] == "environment",
                "source": running_sources[name], "overridden": name in stored,
            } for name, category in CATEGORIES.items()},
        }

    def snapshot(self):
        with WRITE_LOCK:
            try:
                values, version = read_document(self.path, Settings)
            except OverrideError:
                raise HTTPException(503, "OPERATOR_SETTINGS_READ_FAILED") from None
            disk = self._effective(values)
            result = self._snapshot(values, version, self.active, disk, self._sources(values), self._running_sources)
            result.update(self._telegram_destination(disk.telegram_bot_token))
            return result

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
            if _opaque_revision(version) != expected_version:
                raise HTTPException(409, "OPERATOR_SETTINGS_CONFLICT")
            merged = {key: value for key, value in stored.items() if key not in reset_keys}
            merged.update(changes)
            effective = self._effective(merged)
            affected = set(changes) | set(reset_keys)
            updates = {key: getattr(effective, key) for key in EDITABLE if key in affected
                       and getattr(effective, key) != getattr(self.active, key)}
            candidate = self.active.model_copy(update=updates) if updates else self.active
            if candidate.attendance_day_gap_minutes < candidate.attendance_live_gap_minutes:
                raise HTTPException(422, "OPERATOR_SETTINGS_INVALID_EFFECTIVE_CONFIG")
            disk_sources = self._sources(merged)
            sources = self._running_sources | {key: disk_sources[key] for key in affected}
            result = self._snapshot(merged, version, candidate, effective, disk_sources, sources)
            result["applied_keys"] = list(updates)
            prepare = self.runtime.prepare(candidate, updates) if self.runtime and updates else nullcontext()
            with prepare as capture_guard:
                try:
                    result["version"] = _opaque_revision(replace_document(self.path, merged, version, Settings))
                except OverrideError as exc:
                    code = str(exc)
                    raise HTTPException(409 if code == "OPERATOR_SETTINGS_CONFLICT" else 503, code) from None
                if updates:
                    # Keep existing `from app.config import settings` users
                    # attached. Publish the whole validated field set at once.
                    with capture_guard if capture_guard is not None else nullcontext():
                        object.__setattr__(self.active, "__dict__", vars(candidate))
                self._running_sources = sources
            result.update(self._telegram_destination(effective.telegram_bot_token))
            logger.info("OPERATOR_SETTINGS_SAVED")
            return result

    def _telegram_destination(self, disk_token):
        notifier = self.runtime.state.telegram if self.runtime else None
        chat, version = notifier.delivery_route() if notifier is not None else ("", None)
        return {
            "telegram_delivery_chat_id": _public_chat(chat, self.active.telegram_bot_token.strip(), disk_token.strip()) or "",
            "telegram_route_version": version,
        }

    def test_telegram(self, expected_route_version):
        with WRITE_LOCK:
            notifier = self.runtime.state.telegram if self.runtime else None
            if notifier is None:
                if expected_route_version is not None:
                    raise HTTPException(409, "TELEGRAM_CONFIGURATION_CHANGED")
                if not self.active.telegram_enabled:
                    return {"ok": False, "code": "TELEGRAM_DISABLED"}
                if not self.active.telegram_bot_token.strip():
                    return {"ok": False, "code": "TELEGRAM_TOKEN_REQUIRED"}
                return {"ok": False, "code": "TELEGRAM_UNAVAILABLE"}
        result = notifier.test_message(expected_route_version)
        if result is None:
            raise HTTPException(409, "TELEGRAM_CONFIGURATION_CHANGED")
        return result
