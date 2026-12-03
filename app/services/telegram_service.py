"""Telegram-уведомления: очередь + фоновая отправка, авто-определение chat_id.

Токен никогда не логируется. При пустом chat_id, /start в группе позволяет
запомнить чат для этого бота. Фоновая отправка не блокирует учёт присутствия.
"""
import hashlib
import http.client
import json
import logging
import queue
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional
from uuid import uuid4

from app.config import BASE_DIR
from app.operator_settings import valid_telegram_chat

logger = logging.getLogger("app.services.telegram")

_API = "https://api.telegram.org/bot{token}/{method}"
_STATE_FILE = BASE_DIR / "data" / "telegram_chat_id.txt"


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str = ""):
        self.token = token.strip()
        self._bot_id = hashlib.sha256(self.token.encode()).hexdigest()
        self.chat_id = chat_id.strip() or self._load_state()
        self._state_lock = threading.Lock()
        self._route_version = uuid4().hex
        self._ready = threading.Event()
        self._queue: queue.Queue = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self._sender: Optional[threading.Thread] = None
        self._warned_full = False

    @property
    def configured(self) -> bool:
        return bool(self.token)

    # ----------------------------------------------------------- жизненный цикл

    def start(self, *, paused=False) -> None:
        if not self.configured:
            return
        self._sender = threading.Thread(target=self._run_sender, name="telegram-sender", daemon=True)
        self._sender.start()
        if not self.chat_id:
            threading.Thread(target=self._discover_chat_id, name="telegram-discovery", daemon=True).start()
        if not paused:
            self.activate()

    def activate(self, *, inherited_chat="") -> None:
        if inherited_chat:
            with self._state_lock:
                self.chat_id = inherited_chat
                self._route_version = uuid4().hex
        self._ready.set()

    def delivery_route(self) -> tuple[str, str]:
        with self._state_lock:
            return self.chat_id, self._route_version

    def test_message(self, expected_version: str | None) -> dict | None:
        with self._state_lock:
            if self._stop.is_set() or expected_version != self._route_version:
                return None
            # Admit precisely the observed token/chat pair. Release the lock
            # before network I/O; admitted requests may finish.
            chat_id = self.chat_id
        if not chat_id:
            return {"ok": False, "code": "TELEGRAM_CHAT_REQUIRED"}
        if not valid_telegram_chat(chat_id):
            return {"ok": False, "code": "TELEGRAM_CHAT_INVALID"}
        try:
            response = self._api("sendMessage", {
                "chat_id": chat_id, "text": "На месте: тестовое сообщение",
            }, timeout=5)
        except urllib.error.HTTPError as exc:
            return {"ok": False, "code": f"TELEGRAM_HTTP_{exc.code}"}
        except (http.client.HTTPException, OSError, ValueError):
            return {"ok": False, "code": "TELEGRAM_REQUEST_FAILED"}
        if not isinstance(response, dict) or response.get("ok") is not True:
            return {"ok": False, "code": "TELEGRAM_API_ERROR"}
        return {"ok": True}

    def stop(self) -> str:
        with self._state_lock:
            self._stop.set()
            self._ready.set()
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            return self.chat_id

    # ------------------------------------------------------------- отправка

    def send_text(self, text: str) -> None:
        self._enqueue({"kind": "text", "text": text})

    def send_photo(self, jpeg: bytes, caption: str = "") -> None:
        self._enqueue({"kind": "photo", "jpeg": jpeg, "caption": caption})

    def _enqueue(self, item: dict) -> None:
        with self._state_lock:
            if not self.configured or self._stop.is_set():
                return
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                if not self._warned_full:
                    self._warned_full = True
                    logger.warning("Telegram: очередь переполнена — часть сообщений отброшена")

    def _run_sender(self) -> None:
        self._ready.wait()
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            for attempt in range(3):
                with self._state_lock:
                    if self._stop.is_set():
                        return
                    chat_id = self.chat_id
                try:
                    if not chat_id or not valid_telegram_chat(chat_id):
                        raise ValueError("TELEGRAM_CHAT_INVALID")
                    if item["kind"] == "text":
                        self._api("sendMessage", {
                            "chat_id": chat_id, "text": item["text"],
                        })
                    else:
                        self._api_photo(chat_id, item["jpeg"], item["caption"])
                    break
                except Exception:
                    if attempt == 2:
                        logger.warning("Telegram: сообщение не отправлено")
                    elif self._stop.wait(2 * (attempt + 1)):
                        return

    # ------------------------------------------------------------ Telegram API

    def _url(self, method: str) -> str:
        if re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", self.token) is None:
            raise ValueError("TELEGRAM_TOKEN_INVALID")
        return _API.format(token=self.token, method=method)

    def _api(self, method: str, payload: dict, *, timeout=20) -> dict:
        request = urllib.request.Request(
            self._url(method),
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return json.loads(resp.read())

    def _api_photo(self, chat_id: str, jpeg: bytes, caption: str) -> None:
        boundary = "----monitor7351"
        parts = []
        for name, value in (("chat_id", chat_id), ("caption", caption)):
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
                f'\r\n\r\n{value}\r\n'.encode("utf-8")
            )
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="photo"; '
            f'filename="person.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()
            + jpeg + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        request = urllib.request.Request(
            self._url("sendPhoto"),
            data=b"".join(parts),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(request, timeout=30) as resp:
            json.loads(resp.read())

    # --------------------------------------------------- авто-определение chat_id

    def _discover_chat_id(self) -> None:
        """Опрашивает getUpdates, пока не появится чат: /start или упоминание
        бота в группе (или в личке — как запасной вариант)."""
        self._ready.wait()
        offset = 0
        while not self._stop.is_set() and not self.chat_id:
            try:
                data = self._api("getUpdates", {"offset": offset})
                candidates = []  # group before private
                for update in data.get("result", []):
                    offset = max(offset, update["update_id"] + 1)
                    chat = None
                    if "message" in update:
                        chat = update["message"]["chat"]
                    elif "my_chat_member" in update:
                        chat = update["my_chat_member"]["chat"]
                    elif "channel_post" in update:
                        chat = update["channel_post"]["chat"]
                    if not chat:
                        continue
                    chat_type = chat.get("type")
                    if chat_type in ("group", "supergroup"):
                        candidates.append((0, str(chat["id"])))
                    elif chat_type == "private" and "message" in update:
                        candidates.append((1, str(chat["id"])))
                if candidates:
                    candidates.sort()
                    _priority, chat_id = candidates[0]
                    with self._state_lock:
                        if not self._stop.is_set():
                            self._cache_chat(chat_id)
                            self.chat_id = chat_id
                            self._route_version = uuid4().hex
                    return
            except Exception:
                logger.debug("Telegram: ошибка авто-определения chat_id")
            self._stop.wait(10)

    def _cache_chat(self, chat_id: str) -> None:
        try:
            _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            _STATE_FILE.write_text(f"{self._bot_id}\n{chat_id}\n", encoding="utf-8")
        except OSError:
            logger.warning("Telegram: chat_id не сохранён")

    def _load_state(self) -> str:
        try:
            fields = _STATE_FILE.read_text(encoding="utf-8").splitlines()
            if len(fields) == 2 and fields[0] == self._bot_id:
                return fields[1].strip()
        except (OSError, UnicodeError):
            pass
        return ""
