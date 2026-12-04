"""Operator v11 -> v12 storage contracts using only temporary SQLite files."""
import re
import sqlite3
import sys
import traceback
from contextlib import closing
from pathlib import Path
from shutil import copyfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import event

from app.database import attendance_schema as schema, face_collection_schema
from app.database.database import register_sqlite_collations
from test_operator_storage import (
    COMMITTED_BASE_DDL, STAMP, assert_operator_current, catalog, committed_late_operator, database, dump,
    populate_late_operator_history, refused_without_mutation,
)

TESTS = []
FIRST_COLLECTION_DDL = re.compile(r'^\s*CREATE\s+TABLE\s+"?face_collection_pilots\b', re.IGNORECASE)


def test(fn):
    TESTS.append(fn)
    return fn


def old_rows(engine, predecessor):
    tables = [name for kind, name, _, _ in predecessor if kind == "table" and name != "operator_schema"]
    with engine.connect() as connection:
        return {name: connection.exec_driver_sql(f'SELECT * FROM "{name}" ORDER BY rowid').all()
                for name in (*tables, "sqlite_sequence")}


def collection_tables(engine):
    return [name for kind, name, _, _ in catalog(engine) if kind == "table" and name.startswith("face_collection_")]


@test
def test_v11_wal_backup_restores_committed_history_before_first_collection_ddl():
    with database() as (engine, root):
        committed_late_operator(engine, 11, populated=False)
        detached_backup = root / "detached-backup.db"
        with engine.connect() as keeper:
            assert keeper.exec_driver_sql("PRAGMA journal_mode=WAL").scalar_one() == "wal"
            keeper.exec_driver_sql("PRAGMA wal_autocheckpoint=0")
            keeper.commit()
            with keeper.begin():
                populate_late_operator_history(keeper)
                keeper.exec_driver_sql("UPDATE attendance_runtime SET gallery_revision=23 WHERE id=1")
            assert (root / "operator.db-wal").stat().st_size > 32

            main_only = root / "main-only.db"
            copyfile(root / "operator.db", main_only)
            with closing(sqlite3.connect(main_only)) as raw:
                register_sqlite_collations(raw)
                assert raw.execute("SELECT gallery_revision FROM attendance_runtime").fetchone() == (7,)
                assert raw.execute("SELECT count(*) FROM employee_faces").fetchone() == (0,)
            before = dump(engine)
            predecessor = catalog(engine)
            history = old_rows(engine, predecessor)

            def copy_backup(_conn, _cursor, statement, _args, _context, _many):
                if FIRST_COLLECTION_DDL.match(statement):
                    backup, = (root / "backups").glob("*.db")
                    copyfile(backup, detached_backup)

            event.listen(engine, "before_cursor_execute", copy_backup)
            try:
                schema.initialize_attendance_schema(engine)
            finally:
                event.remove(engine, "before_cursor_execute", copy_backup)

        with database() as (restored, restore_root):
            # Restore just the backed-up database file, without the source DB or WAL.
            copyfile(detached_backup, restore_root / "operator.db")
            with restored.connect() as connection:
                assert connection.exec_driver_sql("PRAGMA integrity_check").all() == [("ok",)]
                assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
                assert connection.exec_driver_sql("SELECT version FROM operator_schema").scalar_one() == 11
            assert dump(restored) == before
            schema.initialize_attendance_schema(restored)
            assert_operator_current(restored)
            assert catalog(restored) == catalog(engine)
            assert old_rows(restored, predecessor) == history


@test
def test_v11_upgrade_preserves_all_old_objects_and_matches_fresh_install():
    with database() as (engine, root):
        committed_late_operator(engine, 11)
        predecessor = catalog(engine)
        history = old_rows(engine, predecessor)
        assert all(history.values()), "The frozen fixture must exercise every retained table"
        assert not collection_tables(engine)

        def forbid_rebuild(_conn, _cursor, statement, _args, _context, _many):
            assert statement.lstrip().split(maxsplit=1)[0].upper() not in {"ALTER", "DROP"}, statement

        event.listen(engine, "before_cursor_execute", forbid_rebuild)
        try:
            schema.initialize_attendance_schema(engine)
        finally:
            event.remove(engine, "before_cursor_execute", forbid_rebuild)
        assert_operator_current(engine)
        installed = catalog(engine)
        old_names = {row[1] for row in predecessor}
        assert tuple(row for row in installed if row[1] in old_names) == predecessor
        assert all(
            table.startswith("face_collection_")
            or (kind == "trigger" and table in {"employee_faces", "face_model_metadata", "camera_profiles", "cameras"}
                and name in face_collection_schema.TRIGGERS)
            for kind, name, table, _ in installed if name not in old_names
        )
        assert old_rows(engine, predecessor) == history
        with engine.connect() as connection:
            for name in collection_tables(engine):
                assert connection.exec_driver_sql(f'SELECT count(*) FROM "{name}"').scalar_one() == 0

        upgraded = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert dump(engine) == upgraded
        assert len(list((root / "backups").glob("*.db"))) == 1
        with database() as (fresh, fresh_root):
            schema.initialize_attendance_schema(fresh)
            assert_operator_current(fresh)
            assert not (fresh_root / "backups").exists()
            normalized = lambda rows: tuple((*row[:3], schema._sql_key(row[3] or "")) for row in rows)
            assert normalized(catalog(fresh)) == normalized(installed)


@test
def test_v11_interrupted_upgrade_rolls_back_executed_ddl_and_can_retry():
    class InterruptedMigration(RuntimeError):
        pass

    with database() as (engine, root):
        committed_late_operator(engine, 11)
        before = dump(engine)

        def interrupt(_conn, _cursor, statement, _args, _context, _many):
            if FIRST_COLLECTION_DDL.match(statement):
                raise InterruptedMigration

        # The cursor executed CREATE TABLE; failing before it would not exercise DDL rollback.
        event.listen(engine, "after_cursor_execute", interrupt)
        try:
            try:
                schema.initialize_attendance_schema(engine)
            except InterruptedMigration:
                pass
            else:
                raise AssertionError("Upgrade did not reach the interruption point")
        finally:
            event.remove(engine, "after_cursor_execute", interrupt)
        assert dump(engine) == before
        with engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
        backup, = (root / "backups").glob("*.db")
        with closing(sqlite3.connect(backup)) as raw:
            register_sqlite_collations(raw)
            assert tuple(raw.iterdump()) == before

        engine.dispose()
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)
        assert len(list((root / "backups").glob("*.db"))) == 2


@test
def test_v11_preflight_refuses_reserved_names_on_foreign_objects_before_backup():
    def forbid_ddl(_conn, _cursor, sql, _args, _context, _many):
        assert sql.lstrip().split(maxsplit=1)[0].upper() not in {"CREATE", "ALTER", "DROP"}, sql

    for statement in (
        "CREATE TABLE face_collection_pilots (foreign_data TEXT)",
        'CREATE TABLE "FaCe_CoLlEcTiOn_PiLoTs" (foreign_data TEXT)',
        "CREATE VIEW face_collection_pilots AS SELECT id FROM cameras",
        "CREATE INDEX FACE_COLLECTION_PILOTS ON cameras (name)",
        "CREATE TRIGGER face_collection_pilots AFTER INSERT ON cameras BEGIN SELECT 1; END",
    ):
        with database() as (engine, root):
            committed_late_operator(engine, 11)
            with engine.begin() as connection:
                connection.exec_driver_sql(statement)
            event.listen(engine, "before_cursor_execute", forbid_ddl)
            try:
                refused_without_mutation(engine)
            finally:
                event.remove(engine, "before_cursor_execute", forbid_ddl)
            assert not (root / "backups").exists(), statement


@test
def test_v12_preflight_refuses_missing_changed_or_foreign_collection_objects():
    for statement in (
        "DROP TABLE face_collection_pilots",
        "ALTER TABLE face_collection_pilots ADD COLUMN foreign_data TEXT",
        "CREATE INDEX vendor_index ON face_collection_pilots (1)",
        "CREATE TRIGGER vendor_trigger AFTER INSERT ON face_collection_pilots BEGIN SELECT 1; END",
    ):
        with database() as (engine, root):
            schema.initialize_attendance_schema(engine)
            assert_operator_current(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql(statement)
            refused_without_mutation(engine)
            assert not (root / "backups").exists(), statement


@test
def test_unversioned_install_refuses_unknown_case_insensitive_collection_namespace():
    for statements in (
        ("CREATE TABLE face_collection_vendor_queue (event TEXT NOT NULL)",
         "INSERT INTO face_collection_vendor_queue VALUES ('external history')"),
        ("CREATE TABLE vendor (id INTEGER)", 'CREATE VIEW "FaCe_CoLlEcTiOn_Vendor" AS SELECT id FROM vendor'),
    ):
        with database() as (engine, root):
            with engine.begin() as connection:
                for statement in statements:
                    connection.exec_driver_sql(statement)
            refused_without_mutation(engine)
            assert not (root / "backups").exists()


@test
def test_v11_and_v12_require_deployed_employee_face_shape_and_index_before_writes():
    faces_ddl, index_ddl = COMMITTED_BASE_DDL[1:]
    for version in (11, 12):
        for statements in (
            ("DROP TABLE employee_faces",),
            ("ALTER TABLE employee_faces DROP COLUMN thumbnail",),
            ("DROP TABLE employee_faces", faces_ddl.replace("embedding BLOB", "embedding TEXT"), index_ddl),
            ("DROP TABLE employee_faces", faces_ddl.replace("ON DELETE CASCADE", "ON DELETE RESTRICT"), index_ddl),
            ("DROP INDEX ix_employee_faces_employee_id",),
            ("DROP INDEX ix_employee_faces_employee_id",
             "CREATE INDEX ix_employee_faces_employee_id ON employee_faces (created_at)"),
        ):
            with database() as (engine, root):
                if version == 11:
                    committed_late_operator(engine, 11, populated=False)
                else:
                    schema.initialize_attendance_schema(engine)
                # Rebuilding or removing the table simulates a file edited outside the app.
                # Restore the exact v12 triggers so the table or index alone is malformed.
                triggers = [ddl for kind, _, table, ddl in catalog(engine)
                            if kind == "trigger" and table == "employee_faces"]
                with engine.begin() as connection:
                    for statement in statements:
                        connection.exec_driver_sql(statement)
                    if len(statements) > 1 and statements[0] == "DROP TABLE employee_faces":
                        for ddl in triggers:
                            connection.exec_driver_sql(ddl)
                refused_without_mutation(engine)
                assert not (root / "backups").exists(), (version, statements)


@test
def test_v11_foreign_key_violation_in_history_is_refused_before_backup():
    with database() as (engine, root):
        committed_late_operator(engine, 11)
        with closing(sqlite3.connect(root / "operator.db")) as raw, raw:
            raw.execute("PRAGMA foreign_keys=OFF")
            raw.execute("UPDATE recording_segments SET camera_id=999")
        refused_without_mutation(engine)
        assert not (root / "backups").exists()


@test
def test_v12_refuses_orphan_camera_face_origin_before_fast_return():
    with database() as (engine, root):
        schema.initialize_attendance_schema(engine)
        with engine.begin() as connection:
            populate_late_operator_history(connection)
            connection.exec_driver_sql(
                "INSERT INTO employee_faces (id,employee_id,embedding,created_at) VALUES (6,41,x'00',?)", (STAMP,))
            connection.exec_driver_sql(
                "INSERT INTO face_collection_origins (face_id,employee_id,origin_key,created_at) "
                "VALUES (6,41,'00000000-0000-4000-8000-000000000001',?)", (STAMP,))
        with closing(sqlite3.connect(root / "operator.db")) as raw, raw:
            raw.execute("PRAGMA foreign_keys=OFF")
            raw.execute("DELETE FROM employee_faces WHERE id=6")
        refused_without_mutation(engine)
        assert not (root / "backups").exists()


@test
def test_v12_refuses_confirmed_label_whose_employee_was_deleted_outside_app():
    with database() as (engine, root):
        schema.initialize_attendance_schema(engine)
        start, capture, end = "2026-12-04 10:00:00", "2026-12-04 10:01:00", "2026-12-04 10:05:00"
        digest = "a" * 64
        with engine.begin() as connection:
            populate_late_operator_history(connection)
            connection.exec_driver_sql(
                "INSERT INTO employees (id,name,active,created_at,updated_at) VALUES (42,'Label owner',1,?,?)",
                (STAMP, STAMP))
            connection.exec_driver_sql(
                "INSERT INTO face_collection_pilots VALUES ('pilot',?,0,'[]','[]',?,'align',0.08,'{}')",
                (start, digest))
            connection.exec_driver_sql(
                "INSERT INTO face_collection_sessions (id,pilot_id,role,start_utc,end_utc) "
                "VALUES ('session','pilot','REFERENCE',?,?)", (start, end))
            connection.exec_driver_sql(
                "INSERT INTO face_collection_session_cameras "
                "(session_id,camera_id,incarnation,source_revision,camera_name) "
                "SELECT 'session',camera_id,incarnation,17,'Existing camera' FROM operator_camera_incarnations")
            connection.exec_driver_sql(
                "INSERT INTO face_collection_tracks "
                "(id,pilot_id,camera_incarnation,source_revision,stream_id,tracking_generation,track_id) "
                "SELECT 'track','pilot',incarnation,17,'stream','generation',1 FROM operator_camera_incarnations")
            connection.exec_driver_sql(
                "INSERT INTO face_collection_groups (id, session_id, camera_id, track_key_id, created_at) "
                "VALUES ('group','session',12,'track',?)", (start,))
            connection.exec_driver_sql(
                "INSERT INTO face_collection_samples (id,group_id,seq,captured_at,camera_name,native_width,"
                "native_height,sharpness,det_score,selection_reason,model_id,alignment_id,gallery_revision,"
                "crop_sha256,material_key,material_bytes,expires_at) "
                "VALUES ('sample','group',1,?,'Existing camera',50,50,12,0.8,'UNKNOWN',?,'align',0,?,'crop',10,?)",
                (capture, digest, digest, end))
            connection.exec_driver_sql(
                "UPDATE face_collection_samples SET decision='EMPLOYEE',labeled_employee_id=42,"
                "label_revision=1,labeled_at=? WHERE id='sample'", (end,))
        with closing(sqlite3.connect(root / "operator.db")) as raw, raw:
            raw.execute("PRAGMA foreign_keys=OFF")
            raw.execute("DELETE FROM employees WHERE id=42")
        refused_without_mutation(engine)
        assert not (root / "backups").exists()


@test
def test_v11_upgrade_does_not_rebind_reused_camera_or_employee_ids_to_legacy_material():
    with database() as (engine, _root):
        committed_late_operator(engine, 11)
        camera = (
            "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,"
            "stream_type,enabled,created_at,updated_at) VALUES (13,'Side door','unused',554,'u','p',1,'main',1,?,?)"
        )
        employee = (
            "INSERT INTO employees (id,name,external_id,active,created_at,updated_at) "
            "VALUES (42,?,'reused-employee',1,?,?)"
        )
        incarnation = "SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=13"
        with engine.begin() as connection:
            connection.exec_driver_sql(camera, (STAMP, STAMP))
            connection.exec_driver_sql(
                "INSERT INTO camera_profiles (camera_id,ai_enabled,time_tracking,revision,updated_at) "
                "VALUES (13,0,0,0,?)", (STAMP,))
            connection.exec_driver_sql(employee, ("Former employee", STAMP, STAMP))
            connection.exec_driver_sql("INSERT INTO employee_faces VALUES (6,42,x'0405',x'06',?)", (STAMP,))
            connection.exec_driver_sql(
                "INSERT INTO face_model_metadata VALUES (6,?,'arcface-5pt-112-v1',?)", ("e" * 64, STAMP))
            previous_camera = connection.exec_driver_sql(incarnation).scalar_one()

        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)
        tables = collection_tables(engine)
        with engine.begin() as connection:
            assert connection.exec_driver_sql(incarnation).scalar_one() == previous_camera
            connection.exec_driver_sql("DELETE FROM cameras WHERE id=13")
            connection.exec_driver_sql(camera, (STAMP, STAMP))
            assert connection.exec_driver_sql(incarnation).scalar_one() != previous_camera
            connection.exec_driver_sql("DELETE FROM employees WHERE id=42")
            connection.exec_driver_sql(employee, ("Different employee", STAMP, STAMP))
            assert connection.exec_driver_sql("SELECT id,employee_id FROM employee_faces").all() == [(5, 41)]
            assert connection.exec_driver_sql("SELECT face_id FROM face_model_metadata").all() == [(5,)]
            for name in tables:
                assert connection.exec_driver_sql(f'SELECT count(*) FROM "{name}"').scalar_one() == 0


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
