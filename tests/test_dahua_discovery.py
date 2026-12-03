"""Dahua live channel discovery and camera setup regressions.

Run: .venv/Scripts/python.exe tests/test_dahua_discovery.py
Only loopback HTTP fixtures and temporary SQLite are used. No real device,
application lifespan, inference model, production database or media child starts.
"""
import hashlib
import json
import socket
import ssl
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import parse_http_list, parse_keqv_list
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI
from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.api import cameras
from app.database.database import get_db, immediate_session
from app.database.models import (
    AttendanceCamera, Camera, CameraArchive, Employee, PresenceSegment,
)
from app.rtsp.dahua import build_rtsp_url, mask_url
from operator_test_support import Client
from test_operator_storage import database, dump, schema, STAMP

TESTS = []
PASSWORD = "Dahua-secret:@/#%"
CGI_PATH = "/cgi-bin/configManager.cgi?action=getConfig&name=ChannelTitle"


def test(fn):
    TESTS.append(fn)
    return fn


class Publications:
    """Replace only device reader startup; verify the actual committed DB boundary."""
    ffprobe = "fixture-ffprobe"

    def __init__(self, engine):
        self.engine = engine
        self.started = []
        self.synced = []
        self.stopped = []
        self.committed_counts = []

    def status(self, camera_id):
        return {"status": "OFFLINE", "fps": 0}

    def start(self, source):
        with Session(self.engine) as db:
            camera = db.get(Camera, source.id)
            calibration = db.get(AttendanceCamera, source.id)
            assert camera is not None and calibration is not None, "Readers must start only after commit"
            assert (camera.password, camera.channel, calibration.source_revision) == (
                source.password, source.channel, source.source_revision)
            self.committed_counts.append(db.query(Camera).count())
        self.started.append(source)

    def sync(self, source, changed_fields):
        self.synced.append((source, frozenset(changed_fields)))

    def stop(self, deletion):
        self.stopped.append(deletion.id)


@contextmanager
def api():
    with database() as (engine, root):
        schema.initialize_attendance_schema(engine)
        app = FastAPI()
        app.include_router(cameras.router)
        manager = Publications(engine)
        app.state.manager = manager
        app.state.detection_state = None
        app.state.ai_worker = None

        def isolated_db():
            with Session(engine) as db:
                yield db

        app.dependency_overrides[get_db] = isolated_db
        yield Client(app), engine, manager, root


def connection(**changes):
    value = dict(nvr_host="nvr.example", rtsp_port=554, username="operator", password=PASSWORD,
                 channel=1, stream_type="main")
    value.update(changes)
    return value


def create(client, **changes):
    value = dict(name="Вход", enabled=True, **connection())
    value.update(changes)
    return client.json("POST", "/api/cameras", value, status=201)


def batch(**changes):
    value = connection()
    value.pop("channel")
    value.pop("stream_type")
    value.update(request_id=str(uuid4()), channels=[
        {"channel": 1, "name": "Вход", "stream_type": "main", "enabled": True},
        {"channel": 2, "name": "Склад", "stream_type": "sub", "enabled": True},
    ])
    value.update(changes)
    return value


def assert_private(value):
    text = json.dumps(value, ensure_ascii=False, default=str)
    assert PASSWORD not in text and "rtsp://" not in text
    if isinstance(value, dict):
        assert "password" not in value
        for nested in value.values():
            if isinstance(nested, (dict, list)):
                assert_private(nested)
    elif isinstance(value, list):
        for nested in value:
            assert_private(nested)


@contextmanager
def device(*, authentication="digest", mode="titles", body=None, redirect=None):
    """Local CGI peer validates the actual RFC digest response, not just its prefix."""
    state = SimpleNamespace(requests=[], authorized=[], mode=mode, authentication=authentication,
                            body=body, redirect=redirect, receiving=threading.Event(), release=threading.Event())
    realm, nonce = "Dahua fixture", "fixed-fixture-nonce"

    def md5(value):
        return hashlib.md5(value.encode("utf-8")).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, status, content=b"", headers=()):
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_GET(self):
            authorization = self.headers.get("Authorization", "")
            state.requests.append((self.path, authorization))
            valid = state.authentication == "none"
            if authorization.startswith("Digest "):
                fields = parse_keqv_list(parse_http_list(authorization[7:]))
                ha1 = md5(f"operator:{realm}:{PASSWORD}")
                ha2 = md5(f"GET:{self.path}")
                expected = md5(f"{ha1}:{nonce}:{fields.get('nc')}:{fields.get('cnonce')}:auth:{ha2}")
                valid = (fields.get("username") == "operator" and fields.get("realm") == realm
                         and fields.get("nonce") == nonce and fields.get("uri") == self.path
                         and fields.get("qop") == "auth" and fields.get("response") == expected)
            elif authorization.startswith("Basic ") and state.authentication == "basic":
                import base64
                valid = authorization[6:] == base64.b64encode(f"operator:{PASSWORD}".encode()).decode()
            if not valid:
                challenge = ('Basic realm="Dahua fixture"' if state.authentication == "basic" else
                             f'Digest realm="{realm}", nonce="{nonce}", algorithm=MD5, qop="auth"')
                self.reply(401, b"unauthorized", [("WWW-Authenticate", challenge)])
                return
            state.authorized.append(self.path)
            if self.path != CGI_PATH:
                self.reply(404)
            elif state.mode == "redirect":
                self.reply(302, headers=[("Location", state.redirect)])
            elif state.mode == "unsupported":
                self.reply(404, b"unsupported")
            elif state.mode == "timeout":
                time.sleep(.25)
                self.reply(200, b"table.ChannelTitle[0].Name=Late\r\n")
            elif state.mode == "hold":
                state.receiving.set()
                if state.release.wait(5):
                    self.reply(200, b"table.ChannelTitle[0].Name=Held camera\r\n")
                else:
                    self.reply(504)
            else:
                content = state.body if state.body is not None else (
                    "table.ChannelTitle[0].Name=Вход\r\n"
                    "table.ChannelTitle[1].Name=Склад = 2\r\n"
                    "table.ChannelTitle[63].Name=Последний\r\n").encode("utf-8")
                self.reply(200, content)

    class Server(ThreadingHTTPServer):
        def finish_request(self, request, client_address):
            if state.mode == "tls_failure":
                request.recv(8192)
                request.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
                return
            super().finish_request(request, client_address)

    server = Server(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.port = server.server_address[1]
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def discovery_payload(**changes):
    return {"nvr_host": "127.0.0.1", "username": "operator", "password": PASSWORD, **changes}


def discover(client, peer, **changes):
    value = discovery_payload(http_scheme="http", http_port=peer.port)
    value.update(changes)
    return client.json("POST", "/api/cameras/discover", value)


def assert_discovery_failure(value, code):
    assert value == {"channels": [], "capabilities": {"channel_titles": False}, "error_code": code}, value
    assert_private(value)


@test
def test_digest_discovery_maps_zero_based_table_titles_to_one_based_channels():
    with api() as (client, engine, _manager, _root), device() as peer:
        before = dump(engine)
        result = discover(client, peer)
        assert result == {"channels": [
            {"channel": 1, "name": "Вход"}, {"channel": 2, "name": "Склад = 2"},
            {"channel": 64, "name": "Последний"}],
            "capabilities": {"channel_titles": True}, "error_code": None}
        assert peer.requests[0] == (CGI_PATH, ""), "Do not send credentials preemptively"
        assert peer.authorized == [CGI_PATH]
        assert all(not auth.startswith("Basic ") for _path, auth in peer.requests)
        assert dump(engine) == before
        assert_private(result)


@test
def test_basic_auth_is_used_only_after_device_advertises_it():
    with api() as (client, _engine, _manager, _root), device(authentication="basic") as peer:
        result = discover(client, peer)
        assert result["capabilities"]["channel_titles"] is True
        assert peer.requests[0][1] == "" and peer.requests[-1][1].startswith("Basic ")
        assert peer.authorized == [CGI_PATH]


@test
def test_bad_auth_and_unsupported_discovery_are_not_empty_successes():
    with api() as (client, _engine, _manager, _root):
        with device() as peer:
            assert_discovery_failure(discover(client, peer, password="wrong"), "DEVICE_AUTH_FAILED")
            assert peer.authorized == []
        with device(mode="unsupported") as peer:
            assert_discovery_failure(discover(client, peer), "DISCOVERY_UNSUPPORTED")


@test
def test_discovery_malformed_out_of_range_duplicate_error_and_oversized_bodies_fail_closed():
    bodies = [b"Error\r\nBad Request\r\n", b"not channel titles", b"table.ChannelTitle[64].Name=65\r\n",
              b"table.ChannelTitle[-1].Name=zero\r\n", b"table.ChannelTitle[0].Name=\r\n",
              b"table.ChannelTitle[0].Name=A\r\ntable.ChannelTitle[0].Name=B\r\n",
              b"table.ChannelTitle[0].Name=bad\x00name\r\n", b"x" * (1024 * 1024 + 1)]
    bodies.append(b"table.ChannelTitle[" + b"9" * 5000 + b"].Name=Malformed\r\n")
    with api() as (client, _engine, _manager, _root):
        for body in bodies:
            with device(body=body) as peer:
                assert_discovery_failure(discover(client, peer), "DEVICE_PROTOCOL_ERROR")


@test
def test_discovery_timeout_is_bounded_and_distinct_from_empty_titles():
    import urllib.request
    original = urllib.request.OpenerDirector.open

    def short_open(opener, fullurl, data=None, timeout=socket._GLOBAL_DEFAULT_TIMEOUT):
        return original(opener, fullurl, data=data, timeout=.05)

    with api() as (client, _engine, _manager, _root), device(authentication="none", mode="timeout") as peer:
        with patch.object(urllib.request.OpenerDirector, "open", new=short_open):
            assert_discovery_failure(discover(client, peer), "DEVICE_TIMEOUT")


@test
def test_cgi_does_not_inherit_proxies_or_follow_redirects_with_credentials():
    with api() as (client, _engine, _manager, _root), device(authentication="none") as trap:
        proxy = f"http://127.0.0.1:{trap.port}"
        with device() as peer, patch.dict("os.environ", {
            "http_proxy": proxy, "https_proxy": proxy, "HTTP_PROXY": proxy,
            "HTTPS_PROXY": proxy, "no_proxy": "", "NO_PROXY": "",
        }):
            assert discover(client, peer)["error_code"] is None
        assert trap.requests == [], "LAN CGI must never inherit deployment proxy settings"
        with device(mode="redirect", redirect=proxy + "/credential-trap") as peer:
            assert_discovery_failure(discover(client, peer), "DEVICE_PROTOCOL_ERROR")
        assert trap.requests == [], "Even a same-network redirect must not receive a follow-up request"


@test
def test_https_transport_uses_verifying_context_and_returns_only_safe_failure():
    contexts = []
    original = ssl.create_default_context

    def capture_context(*args, **kwargs):
        context = original(*args, **kwargs)
        contexts.append(context)
        return context

    # Speaking TLS to this plaintext fixture fails the real handshake. Observing
    # the context also catches accidental CERT_NONE/check_hostname=False fallback.
    with api() as (client, _engine, _manager, _root), device(mode="tls_failure") as peer:
        with patch("ssl.create_default_context", side_effect=capture_context):
            result = discover(client, peer, http_scheme="https")
        assert contexts and all(context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
                                for context in contexts)
        assert result["channels"] == [] and result["capabilities"] == {"channel_titles": False}
        assert result["error_code"] in {"DEVICE_UNREACHABLE", "DEVICE_PROTOCOL_ERROR"}
        assert_private(result)
        import urllib.request
        failure = URLError(ssl.SSLCertVerificationError("fixture untrusted certificate"))
        with patch.object(urllib.request.OpenerDirector, "open", side_effect=failure):
            assert_discovery_failure(discover(client, peer, http_scheme="https"), "DEVICE_TLS_FAILED")


@test
def test_committed_source_change_cancels_old_discovery_but_rename_does_not():
    for update, expected in (
        ({"name": "Переименована"}, None),
        ({"password": "new-source", "channel": 2}, "SOURCE_CHANGED"),
    ):
        with api() as (client, _engine, _manager, _root), device(mode="hold") as peer:
            saved = create(client, nvr_host="127.0.0.1")
            responses, failures = [], []

            def request_discovery():
                try:
                    responses.append(discover(client, peer, camera_id=saved["id"]))
                except BaseException as exc:
                    failures.append(exc)

            worker = threading.Thread(target=request_discovery, daemon=True)
            worker.start()
            try:
                assert peer.receiving.wait(3), "Saved discovery must reach the real CGI fixture"
                client.json("PUT", f"/api/cameras/{saved['id']}", update)
            finally:
                peer.release.set()
                worker.join(3)
            assert not worker.is_alive() and not failures, failures
            assert len(responses) == 1 and responses[0]["error_code"] == expected, responses
            if expected:
                assert_discovery_failure(responses[0], expected)
            else:
                assert responses[0]["channels"] == [{"channel": 1, "name": "Held camera"}]


@test
def test_cgi_permission_failure_does_not_prevent_independent_live_probe_or_save():
    completed = SimpleNamespace(returncode=0, stdout=json.dumps({"streams": [
        {"codec_name": "h264", "width": 1920, "height": 1080, "avg_frame_rate": "25/1"}
    ]}).encode(), stderr=b"")
    with api() as (client, _engine, _manager, _root), device() as peer:
        assert_discovery_failure(discover(client, peer, password="wrong"), "DEVICE_AUTH_FAILED")
        with patch("app.services.camera_service.subprocess.run", return_value=completed), \
                patch("app.media.process_guard.MediaProcessGuard.require"):
            live = client.json("POST", "/api/cameras/test", connection())
        assert live["success"] and live["codec"] == "h264" and live["resolution"] == "1920x1080"
        saved = create(client)
        assert saved["has_password"] and saved["channel"] == 1


@test
def test_blank_password_edit_never_exposes_saved_secret():
    with api() as (client, engine, _manager, _root):
        saved = create(client)
        changed = client.json("PUT", f"/api/cameras/{saved['id']}", {"password": "", "name": "Дверь"})
        assert changed["has_password"] is True and changed["name"] == "Дверь"
        assert_private(changed)
        assert_private(client.json("GET", "/api/cameras"))
        with Session(engine) as db:
            assert db.get(Camera, saved["id"]).password == PASSWORD
        invalid = client.json("PUT", f"/api/cameras/{saved['id']}",
                              {"password": PASSWORD, "channel": None}, status=422)
        assert_private(invalid)
        invalid = client.json("POST", "/api/cameras",
                              dict(name="Invalid", **connection(password=PASSWORD * 20)), status=422)
        assert_private(invalid)


@test
def test_discovery_requires_explicit_password_before_device_contact():
    with api() as (client, _engine, _manager, _root):
        saved = create(client)
        with patch("app.services.dahua_service.DahuaClient.channel_titles") as titles:
            payload = discovery_payload(camera_id=saved["id"], http_scheme="https", http_port=8443)
            payload.pop("password")
            for credentials in (payload, dict(payload, password="")):
                body = client.json("POST", "/api/cameras/discover", credentials, status=422)
                assert_private(body)
            titles.assert_not_called()


@test
def test_rtsp_probe_only_reuses_password_for_saved_authority():
    with api() as (client, _engine, _manager, _root):
        saved = create(client, nvr_host="NVR.Example.")
        payload = connection(nvr_host="NVR.EXAMPLE", camera_id=saved["id"], password="", channel=2)
        with patch.object(cameras.service, "test_rtsp_connection",
                          return_value=cameras.service.ConnectionTestResult(success=True)) as probe:
            for changes in ({"nvr_host": "different.invalid"}, {"rtsp_port": 8554}, {"username": "other"}):
                denied = client.json("POST", "/api/cameras/test", dict(payload, **changes))
                assert denied["success"] is False and denied["error"]
                assert_private(denied)
            probe.assert_not_called()
            assert client.json("POST", "/api/cameras/test", payload)["success"]
            assert probe.call_args.kwargs["password"] == PASSWORD
            assert probe.call_args.kwargs["channel"] == 2
            assert client.json("POST", "/api/cameras/test",
                               dict(payload, rtsp_port=8554, password="explicit"))["success"]
            assert probe.call_args.kwargs["password"] == "explicit"


@test
def test_camera_save_requires_explicit_password_for_changed_authority():
    with api() as (client, engine, manager, _root):
        saved = create(client, nvr_host="NVR.Example.")
        path = f"/api/cameras/{saved['id']}"
        before = dump(engine)
        for changes in ({"nvr_host": "different.invalid"}, {"rtsp_port": 8554}, {"username": "other"}):
            for password in ({}, {"password": ""}):
                error = client.json("PUT", path, {**changes, **password}, status=422)
                assert_private(error)
        assert dump(engine) == before and manager.synced == []
        kept = client.json("PUT", path, {"nvr_host": "NVR.EXAMPLE", "channel": 2, "password": ""})
        assert kept["channel"] == 2 and manager.synced[-1][0].password == PASSWORD
        changed = client.json("PUT", path, {"rtsp_port": 8554, "password": "explicit"})
        assert changed["rtsp_port"] == 8554 and manager.synced[-1][0].password == "explicit"
        assert_private(changed)


@test
def test_bare_host_validation_rejects_url_path_userinfo_port_and_control_characters():
    invalid = ["rtsp://nvr.example", "http://nvr.example", "nvr.example/path", "user@nvr.example",
               "nvr.example:554", "nvr.example?x=1", "nvr.example#x", "nvr\\share", "bad\nname"]
    with api() as (client, engine, manager, _root):
        before = dump(engine)
        for host in invalid:
            client.json("POST", "/api/cameras", dict(name="Bad", **connection(nvr_host=host)), status=422)
            client.json("POST", "/api/cameras/discover", discovery_payload(nvr_host=host), status=422)
        assert dump(engine) == before and manager.started == []


@test
def test_ipv6_brackets_and_special_credentials_form_valid_masked_rtsp_urls():
    for host in ("2001:db8::1", "[2001:db8::1]"):
        value = build_rtsp_url(host, 554, "u@ser", "p:/@#%", 64, "sub")
        assert value == "rtsp://u%40ser:p%3A%2F%40%23%25@[2001:db8::1]:554/cam/realmonitor?channel=64&subtype=1"
        assert urlsplit(value).hostname == "2001:db8::1"
        assert mask_url(value) == "rtsp://u%40ser:***@[2001:db8::1]:554/cam/realmonitor?channel=64&subtype=1"


@test
def test_batch_creates_all_sources_atomically_before_ordered_publication():
    with api() as (client, engine, manager, _root):
        value = batch()
        result = client.json("POST", "/api/cameras/batch", value, status=201)
        saved = client.json("GET", "/api/cameras")
        assert [(row["channel"], row["name"]) for row in saved] == [(1, "Вход"), (2, "Склад")]
        assert manager.committed_counts == [2, 2], "No channel reader may see a partially saved recorder"
        assert [source.channel for source in manager.started] == [1, 2]
        assert 0 < manager.started[0].publication_sequence < manager.started[1].publication_sequence
        assert all(source.source_revision == 1 for source in manager.started)
        with engine.connect() as db:
            assert db.exec_driver_sql("SELECT count(*) FROM attendance_cameras").scalar_one() == 2
            assert db.exec_driver_sql("SELECT count(*) FROM camera_archives").scalar_one() == 0
            requests = db.exec_driver_sql("SELECT id,operation,payload_sha256,result FROM operator_requests").all()
            assert len(requests) == 1 and requests[0][0] == value["request_id"]
            assert len(requests[0][2]) == 64 and PASSWORD not in str(requests[0])
        assert_private(result)
        assert_private(saved)


@test
def test_batch_retry_replays_result_without_duplicate_rows_readers_or_persisted_credentials():
    with api() as (client, engine, manager, _root):
        value = batch()
        result = client.json("POST", "/api/cameras/batch", value, status=201)
        before = dump(engine)
        status, _headers, repeated = client.request("POST", "/api/cameras/batch", value)
        assert status in (200, 201) and repeated == result
        assert_private(client.json("POST", "/api/cameras/batch", dict(value, archive=None), status=409))
        assert dump(engine) == before and len(manager.started) == 2
        conflict = dict(value, password="changed-secret")
        client.json("POST", "/api/cameras/batch", conflict, status=409)
        conflict = dict(value, channels=[dict(value["channels"][0], name="Changed")])
        client.json("POST", "/api/cameras/batch", conflict, status=409)
        with engine.begin() as db:
            db.exec_driver_sql("UPDATE operator_requests SET operation='employee.create' WHERE id=?",
                               (value["request_id"],))
        client.json("POST", "/api/cameras/batch", value, status=409)
        assert len(manager.started) == 2


@test
def test_legacy_live_only_batch_retry_projects_saved_result_without_republishing():
    with api() as (client, engine, manager, _root):
        value = batch()
        original = client.json("POST", "/api/cameras/batch", value, status=201)

        def post_legacy(payload, archive):
            wire = json.dumps(dict(payload, archive=archive), ensure_ascii=False).encode("utf-8")
            return client.request("POST", "/api/cameras/batch", body=wire,
                                  headers={"Content-Type": "application/json"})

        legacy = {key: item for key, item in value.items() if key != "request_id"}
        stored = {"cameras": [dict(row, archive=None, password=PASSWORD) for row in original["cameras"]]}
        stored["cameras"][0]["profile"] = dict(stored["cameras"][0]["profile"], password=PASSWORD)
        stored["cameras"][0]["attendance"] = dict(stored["cameras"][0]["attendance"], password=PASSWORD)
        stored["password"] = PASSWORD

        def store_legacy(archive):
            signed = json.dumps(dict(legacy, archive=archive), sort_keys=True,
                                separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            with engine.begin() as db:
                db.exec_driver_sql("UPDATE operator_requests SET payload_sha256=?, result=? WHERE id=?",
                                   (hashlib.sha256(signed).hexdigest(), json.dumps(stored), value["request_id"]))

        store_legacy(None)
        original_id = original["cameras"][0]["id"]
        client.json("PUT", f"/api/cameras/{original_id}", {"name": "Later rename"})
        before = dump(engine)
        status, _headers, replay = client.request("POST", "/api/cameras/batch", value)
        assert status in (200, 201) and replay == original
        assert_private(replay)
        status, _headers, replay = post_legacy(value, None)
        assert status in (200, 201) and replay == original, (status, replay)
        assert_private(replay)
        for changed in (dict(value, password="different"),
                        dict(value, channels=list(reversed(value["channels"])))):
            status, _headers, denied = post_legacy(changed, None)
            assert status == 409
            assert_private(denied)
            assert "different" not in json.dumps(denied)
        fresh = dict(value, request_id=str(uuid4()), nvr_host="new-recorder.invalid")
        status, _headers, denied = post_legacy(fresh, None)
        assert status == 422
        assert_private(denied)
        client.json("POST", "/api/cameras/batch", dict(value, password="different"), status=409)
        client.json("POST", "/api/cameras/batch", dict(value, channels=list(reversed(value["channels"]))), status=409)
        assert dump(engine) == before and len(manager.started) == 2 and len(manager.synced) == 1
        configured = {"http_scheme": "http", "http_port": 80, "utc_offset_minutes": 180}
        store_legacy(configured)
        before = dump(engine)
        status, _headers, denied = post_legacy(value, configured)
        assert status == 422
        assert_private(denied)
        assert post_legacy(value, None)[0] == 409
        client.json("POST", "/api/cameras/batch", value, status=409)
        assert dump(engine) == before and len(manager.started) == 2


@test
def test_batch_rejects_duplicate_channels_existing_normalized_tuple_and_rolls_back_every_channel():
    with api() as (client, engine, manager, _root):
        create(client, nvr_host="NVR.Example", channel=2, stream_type="sub")
        before, publications = dump(engine), len(manager.started)
        client.json("POST", "/api/cameras/batch", batch(nvr_host="nvr.example"), status=409)
        assert dump(engine) == before and len(manager.started) == publications
        duplicate = [{"channel": 1, "name": "A", "stream_type": "main", "enabled": True},
                     {"channel": 1, "name": "B", "stream_type": "sub", "enabled": True}]
        actual, _headers, _body = client.request("POST", "/api/cameras/batch", batch(channels=duplicate))
        assert actual in (409, 422)
        assert dump(engine) == before and len(manager.started) == publications
        # A different username or stream is an independent logical source.
        client.json("POST", "/api/cameras/batch", batch(username="other"), status=201)
        assert len(client.json("GET", "/api/cameras")) == 3


@test
def test_full_recorder_batch_accepts_64_disabled_channels_without_starting_readers():
    with api() as (client, engine, manager, _root):
        channels = [{"channel": index, "name": f"Канал {index}", "stream_type": "main", "enabled": False}
                    for index in range(1, 65)]
        result = client.json("POST", "/api/cameras/batch", batch(channels=channels), status=201)
        saved = client.json("GET", "/api/cameras")
        assert [row["channel"] for row in saved] == list(range(1, 65))
        assert all(row["enabled"] is False for row in saved)
        assert manager.started == []
        with engine.connect() as db:
            assert db.exec_driver_sql("SELECT count(*) FROM attendance_cameras").scalar_one() == 64
        assert_private(result)


@test
def test_batch_bounds_channels_and_injected_second_insert_failure_has_no_publication_or_rows():
    with api() as (client, engine, manager, _root):
        before = dump(engine)
        for channels in ([], [{"channel": 0, "name": "Bad", "stream_type": "main", "enabled": True}],
                         [{"channel": 65, "name": "Bad", "stream_type": "main", "enabled": True}],
                         [{"channel": index, "name": "Too many", "stream_type": "main", "enabled": True}
                          for index in range(1, 66)]):
            client.json("POST", "/api/cameras/batch", batch(channels=channels), status=422)
        assert dump(engine) == before
        insertions = []

        def fail_second_camera(conn, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("INSERT INTO CAMERAS"):
                insertions.append(statement)
                if len(insertions) == 2 or executemany:
                    raise OperationalError(statement, parameters, RuntimeError("injected batch disk failure"))

        event.listen(engine, "before_cursor_execute", fail_second_camera)
        try:
            client.json("POST", "/api/cameras/batch", batch(), status=503)
        finally:
            event.remove(engine, "before_cursor_execute", fail_second_camera)
        assert insertions and dump(engine) == before
        assert manager.started == [], "A failed batch must never publish even its first channel"


@test
def test_camera_delete_cleans_up_legacy_settings_but_refuses_to_delete_history():
    with api() as (client, engine, manager, _root):
        unused = create(client)
        # Legacy configuration can still exist before the T4 schema migration.
        with immediate_session(engine) as db:
            db.add(CameraArchive(camera_id=unused["id"], http_scheme="https", http_port=8443,
                                 utc_offset_minutes=180))
        client.json("DELETE", f"/api/cameras/{unused['id']}", status=204)
        with engine.connect() as db:
            assert db.exec_driver_sql("SELECT count(*) FROM camera_archives").scalar_one() == 0
            assert db.exec_driver_sql("SELECT count(*) FROM cameras").scalar_one() == 0
        historical = create(client)
        with immediate_session(engine) as db:
            employee = Employee(name="Сотрудник")
            db.add(employee)
            db.flush()
            db.add(PresenceSegment(employee_id=employee.id, camera_id=historical["id"], started_at=STAMP,
                                   last_seen_at=STAMP, face_seen=True))
        before, stopped = dump(engine), list(manager.stopped)
        client.json("DELETE", f"/api/cameras/{historical['id']}", status=409)
        assert dump(engine) == before and manager.stopped == stopped


@test
def test_new_and_changed_camera_posts_require_operator_header_and_same_origin():
    with api() as (client, engine, manager, _root):
        before = dump(engine)
        for path, payload in (("/api/cameras", dict(name="Blocked", **connection())),
                              ("/api/cameras/batch", batch()),
                              ("/api/cameras/discover", discovery_payload())):
            client.json("POST", path, payload, status=403, operator=False)
            client.json("POST", path, payload, status=403, headers={"origin": "http://untrusted.example"})
        assert dump(engine) == before and manager.started == []
        saved = create(client)
        before = dump(engine)
        client.json("PUT", f"/api/cameras/{saved['id']}", {"name": "Blocked"}, status=403, operator=False)
        client.json("DELETE", f"/api/cameras/{saved['id']}", status=403, operator=False)
        assert dump(engine) == before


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
