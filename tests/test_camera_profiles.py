"""Camera profile, reconnect and bulk-action HTTP contracts on isolated real SQLite.

Run: .venv/Scripts/python.exe tests/test_camera_profiles.py
The router, services and transactions are real; only the RTSP reader manager is a
recording fake, so no camera, FFmpeg or model is touched.
"""
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI
from sqlalchemy import event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api import camera_groups as camera_groups_api, cameras as cameras_api
from app.ai.inference_metrics import InferenceMetrics
from app.config import settings
from app.database.database import get_db
from app.database.models import Camera, CameraGroup, CameraProfile, Workplace
from app.services import camera_service
from operator_test_support import Client
from test_operator_storage import database, schema

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


class FakeManager:
    """Records reader lifecycle calls; a camera is 'running' once started or synced enabled."""

    def __init__(self):
        self.running, self.restarted, self.synced = set(), [], []

    def status(self, camera_id):
        return {"status": "ONLINE" if camera_id in self.running else "OFFLINE"}

    def start(self, camera):
        self.running.add(camera.id)

    def sync(self, camera, changed_fields=None):
        self.synced.append((camera.id, camera.enabled, set(changed_fields or ())))
        (self.running.add if camera.enabled else self.running.discard)(camera.id)

    def restart(self, camera_id):
        if camera_id not in self.running:
            return False
        self.restarted.append(camera_id)
        return True

    def stop(self, deletion):
        self.running.discard(deletion.id)


@contextmanager
def fixture(cameras=3):
    with database() as (engine, _root):
        schema.initialize_attendance_schema(engine)
        with Session(engine) as db:
            for ident in range(1, cameras + 1):
                camera_service.create_camera(db, camera_service.CameraCreate(
                    name=f"Camera {ident}", nvr_host="unused", username="u", password="p",
                    channel=ident, stream_type="main"))
            db.add_all([Workplace(id=1, name="Касса", name_key="касса", active=True),
                        Workplace(id=2, name="Склад", name_key="склад", active=True),
                        Workplace(id=3, name="Архив", name_key="архив", active=False)])
            db.commit()
        manager = FakeManager()
        manager.running.update({1, 2})
        app = FastAPI()
        app.state.manager = manager
        app.include_router(cameras_api.router)
        app.include_router(camera_groups_api.router)

        def isolated_db():
            with Session(engine) as db:
                yield db

        app.dependency_overrides[get_db] = isolated_db
        yield SimpleNamespace(client=Client(app), app=app, engine=engine, manager=manager)

def targets(f, ids):
    catalog = {camera["id"]: camera.get("incarnation")
               for camera in f.client.json("GET", "/api/cameras?include_hidden=true")}
    return {"camera_ids": ids, "camera_incarnations": [catalog.get(key) or "0" * 32 for key in ids]}


@test
def bulk_locks_camera_incarnation_and_refuses_a_replacement_even_with_same_timestamp():
    for action in ("HIDE", "DISABLE"):
        with fixture() as f:
            payload = {**targets(f, [3, 2]), "action": action}
            with Session(f.engine) as db:
                old = db.get(Camera, 3)
                stamp = old.created_at
            assert payload["camera_incarnations"][0] != "0" * 32
            immediate_session = camera_service.immediate_session
            replaced = False

            @contextmanager
            def replace_before_writer(bind, **kwargs):
                nonlocal replaced
                if not replaced:
                    replaced = True
                    # A different connection commits after the route accepted the request,
                    # immediately before the original mutation obtains the write lock.
                    with immediate_session(bind, publish=True) as writer:
                        writer.delete(writer.get(CameraProfile, 3))
                        writer.flush()
                        writer.delete(writer.get(Camera, 3))
                        writer.flush()
                        writer.add(Camera(name="Replacement", nvr_host="unused", username="u",
                                          password="p", channel=3, stream_type="main", created_at=stamp))
                        writer.flush()
                        assert writer.query(Camera.id).filter_by(name="Replacement").scalar() == 3
                        writer.add(CameraProfile(camera_id=3, ai_enabled=True, time_tracking=False, revision=0))
                with immediate_session(bind, **kwargs) as writer:
                    yield writer

            with patch.object(camera_service, "immediate_session", replace_before_writer):
                stale, current = f.client.json("POST", "/api/cameras/bulk", payload)["results"]
            assert replaced and stale["code"] == "CAMERA_REPLACED" and not stale["ok"]
            assert current["ok"]
            replacement = f.client.json("GET", "/api/cameras/3")
            assert replacement["incarnation"] != payload["camera_incarnations"][0]
            assert replacement["enabled"] and not replacement["profile"]["hidden"]
            assert (3, False, {"enabled"}) not in f.manager.synced
            legacy = dict(camera_ids=[3], action=action)
            f.client.json("POST", "/api/cameras/bulk", legacy, status=422)
            fresh = {**targets(f, [3]), "action": action}
            assert f.client.json("POST", "/api/cameras/bulk", fresh)["results"][0]["ok"]
            replacement = f.client.json("GET", "/api/cameras/3")
            assert (replacement["enabled"], replacement["profile"]["hidden"]) == (action == "HIDE", action == "HIDE")


@test
def bulk_fails_closed_when_an_existing_camera_has_no_incarnation():
    with fixture() as f:
        payload = {**targets(f, [3, 2]), "action": "HIDE"}
        with f.engine.begin() as conn:
            conn.exec_driver_sql("DELETE FROM operator_camera_incarnations WHERE camera_id = 3")
        invalid, current = f.client.json("POST", "/api/cameras/bulk", payload)["results"]
        assert not invalid["ok"] and current["ok"]
        saved = f.client.json("GET", "/api/cameras/3")
        assert saved["incarnation"] is None and not saved["profile"]["hidden"]


def profile(f, camera_id):
    return f.client.json("GET", f"/api/cameras/{camera_id}")["profile"]


@test
def camera_responses_carry_profile_and_attendance_state():
    with fixture() as f:
        cameras = f.client.json("GET", "/api/cameras")
        assert [c["id"] for c in cameras] == [1, 2, 3]
        assert cameras[0]["profile"] == dict(
            workplace_id=None, workplace_name=None, workplace_active=None,
            ai_enabled=True, ai_fps=None, time_tracking=False, revision=0,
            continuous_recording=False, recording_intervals=[], group_id=None, group_name=None, hidden=False)
        assert cameras[0]["attendance"] == dict(source_revision=1)
        saved = f.client.json("PUT", "/api/cameras/1/profile", dict(
            expected_revision=0, workplace_id=1, ai_fps=2.5))
        assert saved["profile"] == dict(workplace_id=1, workplace_name="Касса", workplace_active=True,
                                        ai_enabled=True, ai_fps=2.5, time_tracking=False,
                                        revision=1, continuous_recording=False, recording_intervals=[],
                                        group_id=None, group_name=None, hidden=False)


@test
def profile_save_is_compare_and_set_and_validates_every_field():
    with fixture() as f:
        f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=0, ai_enabled=False))
        assert profile(f, 1)["revision"] == 1 and profile(f, 1)["ai_enabled"] is False
        f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=0, ai_enabled=True), status=409)
        assert profile(f, 1)["ai_enabled"] is False
        # Saving nothing new is not a change and must not burn a revision.
        f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=1, ai_enabled=False))
        assert profile(f, 1)["revision"] == 1
        for bad in (dict(ai_fps=0), dict(ai_fps=30.5), dict(zone="ENTRANCE"), dict(ai_enabled="yes"),
                    dict(time_tracking="yes"), dict(time_tracking=None), dict(workplace_id=0), dict(extra=1)):
            f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=1, **bad), status=422)
        f.client.json("PUT", "/api/cameras/1/profile", dict(ai_enabled=True), status=422)
        f.client.json("PUT", "/api/cameras/999/profile", dict(expected_revision=0, ai_enabled=True), status=404)


@test
def workplace_must_exist_and_be_active_unless_it_is_already_assigned():
    with fixture() as f:
        f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=0, workplace_id=99), status=422)
        f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=0, workplace_id=3), status=422)
        assert profile(f, 1)["workplace_id"] is None
        with Session(f.engine) as db:
            db.get(CameraProfile, 2).workplace_id = 2
            db.query(Workplace).filter_by(id=2).update({"active": False})
            db.commit()
        # Keeping an archived workplace is allowed; unassigning is always allowed.
        assert f.client.json("PUT", "/api/cameras/2/profile", dict(
            expected_revision=0, workplace_id=2, ai_enabled=False))["profile"]["workplace_active"] is False
        assert f.client.json("PUT", "/api/cameras/2/profile", dict(
            expected_revision=1, workplace_id=None))["profile"]["workplace_id"] is None


@test
def time_tracking_forces_ai_on_and_ai_off_forces_time_tracking_off():
    with fixture() as f:
        assert profile(f, 1)["time_tracking"] is False, "A new camera must be switched on explicitly"
        f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=0, ai_enabled=False))
        on = f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=1, time_tracking=True))["profile"]
        assert (on["ai_enabled"], on["time_tracking"], on["revision"]) == (True, True, 2)
        # Repeating the same switch is not a change.
        f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=2, time_tracking=True))
        assert profile(f, 1)["revision"] == 2
        # One save, one revision, both switches.
        off = f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=2, ai_enabled=False))["profile"]
        assert (off["ai_enabled"], off["time_tracking"], off["revision"]) == (False, False, 3)
        # Turning only time tracking off leaves AI running.
        f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=3, time_tracking=True))
        kept = f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=4, time_tracking=False))["profile"]
        assert (kept["ai_enabled"], kept["time_tracking"], kept["revision"]) == (True, False, 5)
        # Unrelated edits keep the switch.
        f.client.json("PUT", "/api/cameras/1/profile", dict(expected_revision=5, time_tracking=True))
        other = f.client.json("PUT", "/api/cameras/1/profile", dict(
            expected_revision=6, workplace_id=1, ai_fps=4))["profile"]
        assert (other["time_tracking"], other["ai_enabled"], other["workplace_id"]) == (True, True, 1)
        assert profile(f, 2)["time_tracking"] is False, "Only the saved camera changes"


@test
def the_database_refuses_time_tracking_without_ai():
    with fixture() as f:
        with f.engine.begin() as connection:
            connection.exec_driver_sql("UPDATE camera_profiles SET time_tracking=1 WHERE camera_id=1")
            connection.exec_driver_sql("UPDATE camera_profiles SET ai_enabled=0 WHERE camera_id=2")
        for statement in ("UPDATE camera_profiles SET ai_enabled=0 WHERE camera_id=1",
                          "UPDATE camera_profiles SET time_tracking=1 WHERE camera_id=2",
                          "UPDATE camera_profiles SET time_tracking=2 WHERE camera_id=3"):
            try:
                with f.engine.begin() as connection:
                    connection.exec_driver_sql(statement)
            except IntegrityError:
                pass
            else:
                raise AssertionError(f"Accepted: {statement}")
        assert [(p["ai_enabled"], p["time_tracking"]) for p in map(lambda i: profile(f, i), (1, 2, 3))] == [
            (True, True), (False, False), (True, False)]


@test
def reconnect_restarts_only_a_running_enabled_camera():
    with fixture() as f:
        status = f.client.json("POST", "/api/cameras/1/reconnect")
        assert status["status"] == "ONLINE" and f.manager.restarted == [1]
        f.client.json("POST", "/api/cameras/3/reconnect", status=409)
        f.client.json("POST", "/api/cameras/999/reconnect", status=404)
        assert f.manager.restarted == [1]
        assert f.client.request("POST", "/api/cameras/1/reconnect", operator=False)[0] == 403


@test
def bulk_actions_report_each_camera_and_never_stop_at_the_first_failure():
    with fixture() as f:
        result = f.client.json("POST", "/api/cameras/bulk", dict(
            **targets(f, [1, 999, 2]), action="ASSIGN_WORKPLACE", workplace_id=1))
        assert [(r["camera_id"], r["ok"]) for r in result["results"]] == [(1, True), (999, False), (2, True)]
        assert result["results"][1]["detail"] and result["results"][0]["detail"] is None
        assert profile(f, 1)["workplace_id"] == 1 and profile(f, 2)["workplace_id"] == 1
        archived = f.client.json("POST", "/api/cameras/bulk", dict(
            **targets(f, [3]), action="ASSIGN_WORKPLACE", workplace_id=3))
        assert archived["results"][0]["ok"] is False
        f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [1, 2]), action="ASSIGN_WORKPLACE", workplace_id=None))
        assert profile(f, 1)["workplace_id"] is None
        f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [1]), action="SET_ENTRANCE"), status=422)
        f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [1, 3]), action="AI_OFF"))
        assert not profile(f, 1)["ai_enabled"] and not profile(f, 3)["ai_enabled"]
        f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [1, 3]), action="AI_ON"))
        assert profile(f, 1)["ai_enabled"] and profile(f, 3)["ai_enabled"]


@test
def bulk_enable_and_disable_use_the_camera_update_path():
    with fixture() as f:
        result = f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [1, 3]), action="DISABLE"))
        assert all(r["ok"] for r in result["results"])
        assert (1, False, {"enabled"}) in f.manager.synced
        assert not any(c["enabled"] for c in f.client.json("GET", "/api/cameras") if c["id"] in (1, 3))
        f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [3]), action="ENABLE"))
        assert (3, True, {"enabled"}) in f.manager.synced and 3 in f.manager.running


@test
def bulk_time_actions_follow_the_profile_rules_for_every_camera():
    with fixture() as f:
        f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [1]), action="AI_OFF"))
        result = f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [1, 2, 999]), action="TIME_ON"))
        assert [(r["camera_id"], r["ok"]) for r in result["results"]] == [(1, True), (2, True), (999, False)]
        assert [(profile(f, i)["time_tracking"], profile(f, i)["ai_enabled"]) for i in (1, 2)] == [
            (True, True), (True, True)]
        f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [2]), action="AI_OFF"))
        assert (profile(f, 2)["ai_enabled"], profile(f, 2)["time_tracking"]) == (False, False)
        f.client.json("POST", "/api/cameras/bulk", dict(**targets(f, [1, 3]), action="TIME_OFF"))
        assert (profile(f, 1)["time_tracking"], profile(f, 1)["ai_enabled"]) == (False, True)
        assert profile(f, 3)["revision"] == 0, "Switching an already-off camera off is not a change"
        listed = {c["id"]: c["profile"]["time_tracking"] for c in f.client.json("GET", "/api/cameras")}
        assert listed == {1: False, 2: False, 3: False}


@test
def bulk_request_is_bounded_and_strictly_validated():
    with fixture() as f:
        one = targets(f, [1])
        for bad in (dict(**targets(f, []), action="AI_ON"), dict(**targets(f, [1, 1]), action="AI_ON"),
                    dict(**targets(f, [0]), action="AI_ON"), dict(**targets(f, list(range(1, 202))), action="AI_ON"),
                    dict(**one, action="DELETE"), dict(**one, action="ASSIGN_WORKPLACE"),
                    dict(**one, action="AI_ON", workplace_id=1), dict(**one, action="AI_ON", extra=1),
                    dict(**one, action="TIME_ON", workplace_id=1), dict(**one, action="TIME_OFF", extra=1),
                    {**one, "action": "HIDE", "camera_incarnations": ["0" * 32, "1" * 32]},
                    {**one, "action": "HIDE", "camera_incarnations": ["bad"]}):
            f.client.json("POST", "/api/cameras/bulk", bad, status=422)


@test
def deleting_a_camera_removes_its_profile():
    with fixture() as f:
        f.client.json("DELETE", "/api/cameras/3", status=204)
        with Session(f.engine) as db:
            assert db.get(CameraProfile, 3) is None and db.get(CameraProfile, 1) is not None

@test
def weekly_recording_is_atomic_and_bulk_toggles_24h_without_erasing_intervals():
    with fixture() as f:
        weekly = [{"weekday": 3, "start_minute": 600, "end_minute": 660}]
        saved = f.client.json("PUT", "/api/cameras/1/profile",
                              {"expected_revision": 0, "recording_intervals": weekly})["profile"]
        assert saved["recording_intervals"] == weekly and saved["revision"] == 1
        f.client.json("PUT", "/api/cameras/1/profile",
                      {"expected_revision": 0, "recording_intervals": []}, status=409)
        for change in (
            {"recording_intervals": weekly + [{"weekday": 3, "start_minute": 650, "end_minute": 670}]},
            {"recording_intervals": [{"weekday": 6, "start_minute": 1380, "end_minute": 60},
                                     {"weekday": 0, "start_minute": 30, "end_minute": 90}]},
            {"recording_intervals": None},
            {"recording_intervals": [{"weekday": 0, "start_minute": 0, "end_minute": 0}]},
            {"continuous_recording": None},
        ):
            f.client.json("PUT", "/api/cameras/1/profile", {"expected_revision": 1, **change}, status=422)
            assert profile(f, 1) == saved
        request = targets(f, [1, 999, 2])
        result = f.client.json("POST", "/api/cameras/bulk", {**request, "action": "RECORD_ON"})
        assert [item["ok"] for item in result["results"]] == [True, False, True]
        assert profile(f, 1)["continuous_recording"] and profile(f, 2)["continuous_recording"]
        f.client.json("POST", "/api/cameras/bulk", {**request, "action": "RECORD_OFF"})
        assert not profile(f, 1)["continuous_recording"] and not profile(f, 2)["continuous_recording"]
        assert profile(f, 1)["recording_intervals"] == weekly and profile(f, 1)["revision"] == 3
        assert profile(f, 2)["recording_intervals"] == []


@test
def camera_groups_enforce_russian_uniqueness_revision_and_complete_order():
    path = "/api/camera-groups"
    with fixture() as f:
        first = f.client.json("POST", path, {"name": "  Въезд Ё  "}, status=201)
        second = f.client.json("POST", path, {"name": "Склад"}, status=201)
        a, b = first["id"], second["id"]
        assert first["name"] == "Въезд Ё"
        f.client.json("POST", path, {"name": "вЪЕЗД ё"}, status=409)
        for name in ("   ", "ф" * 81, "Склад\x00"):
            f.client.json("POST", path, {"name": name}, status=422)
        assert [row["id"] for row in f.client.json("GET", path)] == [a, b]
        for invalid in ([b], [b, b], [b, 999]):
            f.client.json("PUT", path + "/order", {"ids": invalid}, status=422)
        ordered = f.client.json("PUT", path + "/order", {"ids": [b, a]})
        assert [row["id"] for row in ordered] == [b, a]
        assert [row["id"] for row in f.client.json("GET", path)] == [b, a]
        current = ordered[0]["revision"]
        assert current > second["revision"]
        f.client.json("PUT", f"{path}/{b}", {"name": "въезд ё", "expected_revision": current}, status=409)
        renamed = f.client.json("PUT", f"{path}/{b}", {"name": "Склад 2", "expected_revision": current})
        assert renamed["revision"] == current + 1
        f.client.json("PUT", f"{path}/{b}", {"name": "Склад 3", "expected_revision": current}, status=409)
        for method, url, body in (
            ("POST", path, {"name": "Двор"}),
            ("PUT", path + "/order", {"ids": [a, b]}),
            ("PUT", f"{path}/{b}", {"name": "Двор", "expected_revision": current + 1}),
            ("DELETE", f"{path}/{b}", None),
        ):
            assert f.client.request(method, url, body, operator=False)[0] == 403


@test
def a_group_can_be_appended_after_an_imported_maximum_sort_order():
    path = "/api/camera-groups"
    with fixture() as f, Session(f.engine) as db:
        db.add(CameraGroup(name="Из переноса", sort_order=2**63 - 1))
        db.commit()
        f.client.json("POST", path, {"name": "Новая группа"}, status=201)
        assert [row["name"] for row in f.client.json("GET", path)] == ["Из переноса", "Новая группа"]


@test
def deleted_groups_cannot_be_targeted_after_restart_and_recreation():
    path = "/api/camera-groups"
    with fixture() as f:
        old = f.client.json("POST", path, {"name": "Старая"}, status=201)
        assert f.client.request("DELETE", f"{path}/{old['id']}")[0] == 204
        f.engine.dispose()
        schema.initialize_attendance_schema(f.engine)
        new = f.client.json("POST", path, {"name": "Новая"}, status=201)
        f.client.json("PUT", f"{path}/{old['id']}",
                      {"name": "Не та группа", "expected_revision": old["revision"]}, status=404)
        bulk = f.client.json("POST", "/api/cameras/bulk",
                             {**targets(f, [1, 2]), "action": "SET_GROUP", "group_id": old["id"]})
        assert [row["ok"] for row in bulk["results"]] == [False, False]
        assert new["id"] > old["id"] and new["id"] <= 2**53 - 1
        assert f.client.json("GET", path) == [new]
        assert profile(f, 1)["group_id"] is None and profile(f, 2)["group_id"] is None


@test
def group_ids_are_js_safe_and_bulk_isolates_an_out_of_sqlite_range_camera():
    path = "/api/camera-groups"
    outside_sqlite = 2**63
    with fixture() as f:
        for group_id in (2**53, outside_sqlite):
            f.client.json("GET", f"/api/cameras?group_id={group_id}", status=422)
            f.client.json("PUT", f"{path}/{group_id}", {"name": "Склад", "expected_revision": 0}, status=422)
            f.client.json("DELETE", f"{path}/{group_id}", status=422)
            f.client.json("PUT", f"{path}/order", {"ids": [group_id]}, status=422)
            f.client.json("PUT", "/api/cameras/1/profile", {"expected_revision": 0, "group_id": group_id}, status=422)
            f.client.json("POST", "/api/cameras/bulk", {**targets(f, [1]), "action": "SET_GROUP",
                                                       "group_id": group_id}, status=422)
        result = f.client.json("POST", "/api/cameras/bulk",
                               {**targets(f, [1, outside_sqlite, 2]), "action": "HIDE"})["results"]
        assert [r["camera_id"] for r in result] == [1, str(outside_sqlite), 2]
        assert [r["ok"] for r in result] == [True, False, True]
        assert profile(f, 1)["hidden"] and profile(f, 2)["hidden"]
        with Session(f.engine) as db:
            db.add(CameraGroup(id=2**53 - 1, name="Последний допустимый"))
            db.commit()
        f.client.json("POST", path, {"name": "Нет свободного ID"}, status=409)


@test
def groups_and_visibility_preserve_source_and_recording_and_deleting_group_invalidates_draft():
    with fixture() as f:
        group_id = f.client.json("POST", "/api/camera-groups", {"name": "Склад"}, status=201)["id"]
        path = "/api/cameras/1"
        schedule = [{"weekday": 0, "start_minute": 60, "end_minute": 120}]
        saved = f.client.json("PUT", path + "/profile", {"expected_revision": 0, "group_id": group_id,
                              "hidden": True, "recording_intervals": schedule, "continuous_recording": True})
        assert saved["enabled"] and saved["status"] == "ONLINE" and saved["profile"]["ai_enabled"]
        assert saved["profile"]["group_id"] == group_id and saved["profile"]["group_name"] == "Склад"
        assert saved["profile"]["hidden"] is True
        assert f.client.json("GET", "/api/camera-groups")[0]["camera_count"] == 1
        for changes in ({"group_id": 999, "hidden": False}, {"hidden": None}, {"hidden": "true"}):
            f.client.json("PUT", path + "/profile", {"expected_revision": 1, **changes}, status=422)
            assert profile(f, 1) == saved["profile"]
        f.client.json("PUT", path + "/profile", {"expected_revision": 0, "hidden": False}, status=409)
        assert f.client.request("DELETE", f"/api/camera-groups/{group_id}")[0] == 204
        after = f.client.json("GET", path)
        assert after["attendance"] == saved["attendance"]
        assert after["profile"] == {**saved["profile"], "group_id": None, "group_name": None, "revision": 2}
        assert after["automatic_recording"]["mode"] == "continuous" and not f.manager.synced
        f.client.json("PUT", path + "/profile", {"expected_revision": 1, "hidden": False}, status=409)


@test
def bulk_group_hide_show_continue_past_a_missing_camera():
    with fixture() as f:
        group_id = f.client.json("POST", "/api/camera-groups", {"name": "Двор"}, status=201)["id"]
        url = "/api/cameras/bulk"
        candidates = targets(f, [1, 999, 2])
        for changes in ({"action": "SET_GROUP"}, {"action": "SHOW", "group_id": None}):
            f.client.json("POST", url, {**candidates, **changes}, status=422)
        for changes, expected in (
            ({"action": "SET_GROUP", "group_id": group_id}, (group_id, False)),
            ({"action": "HIDE"}, (group_id, True)),
            ({"action": "SHOW"}, (group_id, False)),
            ({"action": "SET_GROUP", "group_id": None}, (None, False)),
        ):
            response = f.client.json("POST", url, {**candidates, **changes})
            assert [row["ok"] for row in response["results"]] == [True, False, True]
            for camera_id in (1, 2):
                current = profile(f, camera_id)
                assert (current["group_id"], current["hidden"]) == expected and current["ai_enabled"]
        assert profile(f, 3)["revision"] == 0 and not f.manager.synced


@test
def catalog_filters_combine_and_metadata_queries_do_not_grow_with_camera_count():
    with fixture() as f:
        group = f.client.json("POST", "/api/camera-groups", {"name": "Склад"}, status=201)["id"]
        with f.engine.begin() as conn:
            conn.execute(Camera.__table__.insert(), [
                dict(id=i, name=f"ПРИЁМ {i}%", nvr_host="NVR.EXAMPLE", username="u", password="p",
                     channel=17, stream_type="main", enabled=True)
                for i in range(10, 1010)
            ])
            conn.execute(CameraProfile.__table__.insert(), [
                dict(camera_id=i, group_id=group, hidden=i % 2 == 0, ai_enabled=i % 2 == 1, time_tracking=False)
                for i in range(10, 1010)
            ])
        queries = []
        def count_select(_conn, _cursor, sql, *_):
            if sql.lstrip().upper().startswith("SELECT"):
                queries.append(sql)
        event.listen(f.engine, "before_cursor_execute", count_select)
        try:
            list_path = "/api/cameras"
            assert [c["id"] for c in f.client.json("GET", list_path + "?group_id=none")] == [1, 2, 3]
            small = len(queries)
            queries.clear()
            all_rows = f.client.json("GET", list_path + "?include_hidden=true")
            assert len(all_rows) == 1003 and len(queries) == small
            assert len(f.client.json("GET", list_path)) == 503
            for needle in ("приём ", "nvr.example", "17"):
                params = urlencode(dict(group_id=group, hidden="true", ai="false", q=needle))
                rows = f.client.json("GET", f"{list_path}?{params}")
                assert len(rows) == 500 and rows[0]["id"] == 10 and rows[-1]["id"] == 1008, needle
            literal = urlencode(dict(q="приём 10%", ai="false", hidden="true"))
            assert [c["id"] for c in f.client.json("GET", f"{list_path}?{literal}")] == [10]
            assert f.client.json("GET", list_path + "?q=%5F") == []
            assert len(f.client.json("GET", list_path + "?include_hidden=true&hidden=false")) == 503
        finally:
            event.remove(f.engine, "before_cursor_execute", count_select)


@test
def ai_summary_distinguishes_streaming_configuration_and_unmeasured_inference():
    with fixture() as f:
        f.client.json("PUT", "/api/cameras/1/profile", {"expected_revision": 0, "ai_fps": 2, "hidden": True})
        f.client.json("PUT", "/api/cameras/2/profile", {"expected_revision": 0, "ai_fps": 3})
        f.client.json("PUT", "/api/cameras/3", {"enabled": False})
        path = "/api/cameras/ai-summary"
        summary = f.client.json("GET", path)
        assert summary == {"worker_available": False, "ai_enabled_cameras": 3, "eligible_cameras": 2,
                           "processing_cameras": 0, "measured_cameras": 0, "target_fps": 5.0,
                           "processed_fps_10s": None}
        metrics = InferenceMetrics()
        now = time.monotonic()
        metrics.configure(1, 2., now - 1.)
        metrics.complete(1, now - .8, now - .5)
        metrics.configure(3, settings.ai_fps, now - 1.)
        metrics.complete(3, now - .8, now - .5)  # A recently disabled camera may still have samples.
        f.app.state.ai_worker = SimpleNamespace(metrics=metrics)
        summary = f.client.json("GET", path)
        assert summary == {"worker_available": True, "ai_enabled_cameras": 3, "eligible_cameras": 2,
                           "processing_cameras": 1, "measured_cameras": 1, "target_fps": 5.0,
                           "processed_fps_10s": .1}
        a, b, c = f.client.json("GET", "/api/cameras?include_hidden=true")
        assert a["ai"]["processed_fps_10s"] == .1 and a["ai"]["target_fps"] == 2.
        assert b["ai"]["processed_fps_10s"] is None and b["ai"]["target_fps"] == 3.
        assert c["ai"]["processed_fps_10s"] is None and c["ai"]["target_fps"] is None



if __name__ == "__main__":
    failed = 0
    for case in TESTS:
        try:
            case()
            print(f"PASS {case.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {case.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    raise SystemExit(bool(failed))
