"""Versioned operator storage contracts; isolated databases only.

Run: .venv/Scripts/python.exe tests/test_operator_storage.py
All databases and backups are temporary. Legacy employees use pinned old DDL,
never the expanded Employee ORM table. Attendance fixtures are built from the frozen
v1/v2 DDL (`attendance_schema_frozen`), never from the live ORM, so an upgrade is
always validated against the deployed predecessor.
"""
import sqlite3
import sys
import tempfile
import traceback
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine, event, inspect
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.database import attendance_schema as schema
from app.database import attendance_schema_frozen as frozen
from app.database import operator_schema
from app.database.database import Base, register_sqlite_collations

TESTS = []
LEGACY_EMPLOYEE_DDL = """CREATE TABLE employees (
    id INTEGER NOT NULL,
    name VARCHAR(150) NOT NULL,
    external_id VARCHAR(64),
    active BOOLEAN NOT NULL,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL,
    PRIMARY KEY (id)
)"""
BASE_TABLES = {"cameras", "employee_faces"}
GLOBAL_DDL = (
    """CREATE TABLE global_persons (
        id INTEGER NOT NULL,
        employee_id INTEGER,
        status VARCHAR(20) NOT NULL,
        last_camera_id INTEGER,
        last_track_id INTEGER,
        created_at DATETIME NOT NULL,
        last_seen_at DATETIME NOT NULL,
        PRIMARY KEY (id),
        FOREIGN KEY(employee_id) REFERENCES employees (id) ON DELETE SET NULL,
        FOREIGN KEY(last_camera_id) REFERENCES cameras (id) ON DELETE SET NULL
    )""",
    """CREATE TABLE global_observations (
        id INTEGER NOT NULL,
        global_id INTEGER NOT NULL,
        camera_id INTEGER NOT NULL,
        track_id INTEGER NOT NULL,
        embedding BLOB NOT NULL,
        snapshot BLOB,
        created_at DATETIME NOT NULL,
        PRIMARY KEY (id),
        FOREIGN KEY(global_id) REFERENCES global_persons (id) ON DELETE CASCADE,
        FOREIGN KEY(camera_id) REFERENCES cameras (id) ON DELETE CASCADE
    )""",
    """CREATE TABLE global_events (
        id INTEGER NOT NULL,
        global_id INTEGER NOT NULL,
        event_type VARCHAR(30) NOT NULL,
        camera_id INTEGER,
        track_id INTEGER,
        payload VARCHAR(2000),
        created_at DATETIME NOT NULL,
        PRIMARY KEY (id),
        FOREIGN KEY(global_id) REFERENCES global_persons (id) ON DELETE CASCADE
    )""",
    "CREATE INDEX ix_global_events_global_id ON global_events (global_id)",
    "CREATE INDEX ix_global_observations_camera_id ON global_observations (camera_id)",
    "CREATE INDEX ix_global_observations_global_id ON global_observations (global_id)",
)
LEGACY_PRESENCE_DDL = (
    """CREATE TABLE presence_sessions (
    id INTEGER NOT NULL,
    employee_id INTEGER NOT NULL,
    camera_id INTEGER NOT NULL,
    started_at DATETIME NOT NULL,
    last_seen_at DATETIME NOT NULL,
    ended_at DATETIME,
    confidence FLOAT,
    PRIMARY KEY (id),
    FOREIGN KEY(employee_id) REFERENCES employees (id) ON DELETE CASCADE,
    FOREIGN KEY(camera_id) REFERENCES cameras (id) ON DELETE CASCADE
)""",
    "CREATE INDEX ix_presence_emp_cam_end ON presence_sessions (employee_id, camera_id, ended_at)",
    "CREATE INDEX ix_presence_sessions_employee_id ON presence_sessions (employee_id)",
    "CREATE INDEX ix_presence_sessions_camera_id ON presence_sessions (camera_id)",
)
ATTENDANCE_TABLES = {"attendance_runtime", "attendance_presence_segments"}
REMOVED_ATTENDANCE = {"attendance_cameras", "attendance_door_crossings", "attendance_manual_intervals",
                      "attendance_exclusions"}
# History the v1/v2 -> v3 upgrade deletes (pinned independently of the implementation).
DROPPED_TABLES = frozenset({
    "presence_sessions", "attendance_events", "attendance_evidence", "attendance_decisions",
    "work_sessions", "attendance_coverage_gaps", "attendance_employee_references",
    "attendance_commissions", "attendance_requests",
})
# Tables of a deployed attendance v1/v2 install.
ATTENDANCE_V2_TABLES = (DROPPED_TABLES - {"presence_sessions"}) | {"attendance_cameras", "attendance_runtime"}
OPERATOR_V1_TABLES = {"operator_schema", "workplaces", "employee_workplaces", "operator_requests"}
OPERATOR_V2_TABLES = OPERATOR_V1_TABLES | {"camera_archives"}
MEDIA_TABLES = {"recording_sessions", "recording_segments", "recording_connections", "recording_gaps"}
V4_TABLES = {"face_model_metadata", "camera_scenes", "human_visits",
             "human_visit_events", "human_journal_gaps"}
V8_TABLES = {"operator_learning_runtime", "human_visit_photo_metadata", "recognition_feedback",
             "recognition_examples"}
RETIRED = (REMOVED_ATTENDANCE | V8_TABLES | {"camera_archives", "camera_scenes", "human_visit_identity_revisions",
                                           "global_persons", "global_observations", "global_events"})
NEW_TABLES = {"camera_groups", "camera_recording_intervals", "operator_camera_incarnations"} | {
    "face_collection_" + name for name in (
        "pilots", "sessions", "session_cameras", "tracks", "groups", "samples", "reference_crops",
        "origins", "requests", "reports", "report_inputs", "report_faces",
    )
}
OPERATOR_TABLES = (OPERATOR_V1_TABLES | MEDIA_TABLES | V4_TABLES | NEW_TABLES | {"camera_profiles"}) - RETIRED
STAMP = datetime(2026, 11, 11, 4, 5, 6, 123456)

# Genuine committed-v1 fixtures are pinned independently of the implementation
# and latest ORM. An upgrade must validate this predecessor, not latest metadata.
COMMITTED_V1_ADDITIONS = (
    "first_name VARCHAR(74)",
    "last_name VARCHAR(74)",
    "revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0)",
)
COMMITTED_V1_TABLE_DDL = (
    """CREATE TABLE operator_schema (
        id INTEGER NOT NULL PRIMARY KEY CHECK (id = 1),
        version INTEGER NOT NULL CHECK (version >= 0),
        updated_at DATETIME NOT NULL
    )""",
    """CREATE TABLE workplaces (
        id INTEGER NOT NULL PRIMARY KEY,
        name VARCHAR(150) NOT NULL CHECK (length(name) BETWEEN 1 AND 150 AND name = trim(name)),
        name_key VARCHAR(450) NOT NULL,
        active BOOLEAN NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
        UNIQUE (name_key)
    )""",
    """CREATE TABLE employee_workplaces (
        employee_id INTEGER NOT NULL,
        workplace_id INTEGER NOT NULL,
        PRIMARY KEY (employee_id, workplace_id),
        FOREIGN KEY(employee_id) REFERENCES employees (id) ON DELETE CASCADE,
        FOREIGN KEY(workplace_id) REFERENCES workplaces (id) ON DELETE RESTRICT
    )""",
    """CREATE TABLE operator_requests (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        operation VARCHAR(100) NOT NULL,
        payload_sha256 VARCHAR(64) NOT NULL,
        result JSON NOT NULL,
        created_at DATETIME NOT NULL
    )""",
)

# Pinned predecessor: never obtain v2 fixtures by running the latest initializer.
COMMITTED_V2_ARCHIVE_DDL = """CREATE TABLE camera_archives (
    camera_id INTEGER NOT NULL PRIMARY KEY,
    http_scheme VARCHAR(5) NOT NULL CHECK (http_scheme IN ('http', 'https')),
    http_port INTEGER NOT NULL CHECK (http_port BETWEEN 1 AND 65535),
    utc_offset_minutes INTEGER NOT NULL CHECK (utc_offset_minutes BETWEEN -720 AND 840),
    revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0),
    updated_at DATETIME NOT NULL,
    FOREIGN KEY(camera_id) REFERENCES cameras (id) ON DELETE RESTRICT
)"""


def test(fn):
    TESTS.append(fn)
    return fn


@contextmanager
def database():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        engine = create_engine(f"sqlite:///{(root / 'operator.db').as_posix()}",
                               connect_args={"timeout": 30, "check_same_thread": False})

        @event.listens_for(engine, "connect")
        def foreign_keys(connection, _record):
            connection.execute("PRAGMA foreign_keys=ON")

        try:
            with patch.object(schema, "BACKUP_DIR", root / "backups"):
                yield engine, root
        finally:
            engine.dispose()


def old_history(connection):
    """Every kind of attendance v1/v2 history row, linked as deployed (commission <- runtime, decision -> event)."""
    connection.exec_driver_sql(
        "INSERT INTO attendance_commissions (id,request_id,actor,reason,created_at,"
        "configuration_fingerprint,acceptance_record) "
        "VALUES (1,'old-commission','Оператор','Приёмка',?,'{}','{}')", (STAMP,))
    connection.exec_driver_sql("UPDATE attendance_runtime SET commission_id=1")
    connection.exec_driver_sql(
        "INSERT INTO attendance_requests (id,operation,payload,result,created_at) "
        "VALUES ('old-decision','DECISION','{}','{}',?)", (STAMP,))
    for identifier, status in (("old-entry", "ACCEPTED"), ("old-review", "REVIEW")):
        connection.exec_driver_sql(
            "INSERT INTO attendance_events (id,source_key,source,camera_id,camera_name,recorded_at,raw,"
            "employee_id,employee_name,direction,occurred_at,status,revision,reason_codes,projection_reasons) "
            "VALUES (?,?,'CAMERA',12,'Old door',?,'{\"version\":1,\"candidate_employee_ids\":[]}',41,"
            "'Снимок события','ENTRY',?,?,0,'[]','[]')", (identifier, identifier, STAMP, STAMP, status))
    connection.exec_driver_sql(
        "INSERT INTO attendance_employee_references (event_id,employee_id,employee_name) "
        "VALUES ('old-entry',41,'Снимок ссылки')")
    connection.exec_driver_sql(
        "INSERT INTO attendance_evidence (event_id,before_jpeg,expires_at) VALUES ('old-entry',x'ff',?)", (STAMP,))
    connection.exec_driver_sql(
        "INSERT INTO work_sessions (entry_event_id,employee_id,employee_name,started_at,status,reason_codes) "
        "VALUES ('old-entry',41,'Снимок интервала',?,'OPEN','[]')", (STAMP,))
    connection.exec_driver_sql(
        "INSERT INTO attendance_coverage_gaps (id,singleton,started_at,reason_codes,source_fault_ids,"
        "reviewed,revision) VALUES (1,1,?,'[\"FRAME_GAP\"]','[]',0,0)", (STAMP,))
    connection.exec_driver_sql(
        'INSERT INTO attendance_decisions (request_id,event_id,revision,actor,reason,"before","after",'
        "created_at) VALUES ('old-decision','old-review',1,'Оператор','Посетитель','{}','{}',?)", (STAMP,))


def legacy(engine, *, attendance=False, populated=True, attendance_version=1):
    """Pre-operator database. `attendance` adds the frozen attendance v1 (or v2) catalog with history rows."""
    with engine.begin() as connection:
        connection.exec_driver_sql(LEGACY_EMPLOYEE_DDL)
        connection.exec_driver_sql("CREATE INDEX ix_employees_external_id ON employees (external_id)")
        Base.metadata.create_all(connection, tables=[table for table in Base.metadata.sorted_tables
                                                     if table.name in BASE_TABLES])
        for ddl in (*GLOBAL_DDL, *LEGACY_PRESENCE_DDL):
            connection.exec_driver_sql(ddl)
        if attendance:
            tables, indexes = frozen.SCHEMAS[attendance_version]
            for ddl in (*tables.values(), *indexes.values(), schema._ROLE_TRIGGER):
                connection.exec_driver_sql(ddl)
            connection.exec_driver_sql(
                "INSERT INTO attendance_runtime (id, schema_version, gallery_revision) VALUES (1, ?, 7)",
                (attendance_version,))
        if populated:
            connection.exec_driver_sql(
                "INSERT INTO employees (id, name, external_id, active, created_at, updated_at) "
                "VALUES (41, ?, 'old-id', 1, ?, ?)", ("Не разбивать старое имя", STAMP, STAMP))
            connection.exec_driver_sql(
                "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,"
                "stream_type,enabled,created_at,updated_at) VALUES "
                "(12,'Old door','unused',554,'user','secret',1,'main',1,?,?)", (STAMP, STAMP))
            connection.exec_driver_sql(
                "INSERT INTO presence_sessions (id,employee_id,camera_id,started_at,last_seen_at) "
                "VALUES (19,41,12,?,?)", (STAMP, STAMP))
            if attendance and attendance_version < 3:
                old_history(connection)


def committed_v1(engine, *, populated=True):
    legacy(engine, attendance=True, populated=populated)
    with engine.begin() as connection:
        for addition in COMMITTED_V1_ADDITIONS:
            connection.exec_driver_sql(f"ALTER TABLE employees ADD COLUMN {addition}")
        for ddl in COMMITTED_V1_TABLE_DDL:
            connection.exec_driver_sql(ddl)
        connection.exec_driver_sql(
            "INSERT INTO operator_schema (id,version,updated_at) VALUES (1,1,?)", (STAMP,))
        if populated:
            connection.exec_driver_sql(
                "INSERT INTO workplaces (id,name,name_key,active) VALUES (7,'Магазин','магазин',1)")
            connection.exec_driver_sql(
                "INSERT INTO employee_workplaces (employee_id,workplace_id) VALUES (41,7)")
            connection.exec_driver_sql(
                "INSERT INTO operator_requests (id,operation,payload_sha256,result,created_at) "
                "VALUES ('old-request','employee.create',?, '{\"id\":41}',?)", ("a" * 64, STAMP))


def committed_v2(engine, *, populated=True):
    committed_v1(engine, populated=populated)
    with engine.begin() as connection:
        connection.exec_driver_sql(COMMITTED_V2_ARCHIVE_DDL)
        connection.exec_driver_sql("UPDATE operator_schema SET version=2 WHERE id=1")
        if populated:
            connection.exec_driver_sql(
                "INSERT INTO camera_archives VALUES (12,'https',443,300,4,?)", (STAMP,))


COMMITTED_V3_TABLE_DDL = (
    """CREATE TABLE recording_sessions (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        camera_id INTEGER NOT NULL,
        camera_name VARCHAR(100) NOT NULL,
        source_revision INTEGER NOT NULL,
        requested_at DATETIME NOT NULL,
        started_at DATETIME,
        deadline_at DATETIME NOT NULL,
        ended_at DATETIME,
        status VARCHAR(20) NOT NULL CHECK (status IN ('STARTING','RECORDING','RECONNECTING','STOPPING','STOPPED','COMPLETED','FAILED','INTERRUPTED')),
        reason_code VARCHAR(64),
        FOREIGN KEY(camera_id) REFERENCES cameras (id) ON DELETE RESTRICT
    )""",
    """CREATE TABLE recording_connections (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        session_id VARCHAR(36) NOT NULL,
        directory VARCHAR(200) NOT NULL UNIQUE,
        source_revision INTEGER NOT NULL,
        created_at DATETIME NOT NULL,
        anchor_utc DATETIME,
        media_origin_seconds FLOAT,
        closed_at DATETIME,
        FOREIGN KEY(session_id) REFERENCES recording_sessions (id) ON DELETE RESTRICT
    )""",
    """CREATE TABLE recording_segments (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        session_id VARCHAR(36) NOT NULL,
        connection_id VARCHAR(36) NOT NULL,
        camera_id INTEGER NOT NULL,
        source_revision INTEGER NOT NULL,
        storage_key VARCHAR(250) NOT NULL UNIQUE,
        started_at DATETIME,
        ended_at DATETIME,
        duration_ms INTEGER NOT NULL DEFAULT 0 CHECK (duration_ms >= 0),
        bytes INTEGER NOT NULL DEFAULT 0 CHECK (bytes >= 0),
        codec VARCHAR(32),
        state VARCHAR(20) NOT NULL CHECK (state IN ('READY','EXPIRED','MISSING','CORRUPT','DELETING','UNINDEXED')),
        CHECK (state != 'READY' OR (started_at IS NOT NULL AND ended_at IS NOT NULL AND duration_ms > 0)),
        FOREIGN KEY(session_id) REFERENCES recording_sessions (id) ON DELETE RESTRICT,
        FOREIGN KEY(connection_id) REFERENCES recording_connections (id) ON DELETE RESTRICT,
        FOREIGN KEY(camera_id) REFERENCES cameras (id) ON DELETE RESTRICT
    )""",
    """CREATE TABLE recording_gaps (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        session_id VARCHAR(36) NOT NULL,
        started_at DATETIME NOT NULL,
        ended_at DATETIME,
        reason_code VARCHAR(64) NOT NULL,
        FOREIGN KEY(session_id) REFERENCES recording_sessions (id) ON DELETE RESTRICT
    )""",
)
COMMITTED_V3_INDEX_DDL = """CREATE UNIQUE INDEX uq_recording_active_camera
        ON recording_sessions (camera_id)
        WHERE status IN ('STARTING','RECORDING','RECONNECTING','STOPPING')"""


def committed_v3(engine):
    # Independent deployed predecessor, not the definitions being validated.
    committed_v2(engine)
    with engine.begin() as connection:
        for ddl in COMMITTED_V3_TABLE_DDL:
            connection.exec_driver_sql(ddl)
        connection.exec_driver_sql(COMMITTED_V3_INDEX_DDL)
        connection.exec_driver_sql("UPDATE operator_schema SET version=3 WHERE id=1")


def catalog(engine, names=None):
    with engine.connect() as connection:
        rows = connection.exec_driver_sql(
            "SELECT type,name,tbl_name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' "
            "ORDER BY type,name").all()
        return tuple(tuple(row) for row in rows if names is None or row[2] in names)


def dump(engine):
    with engine.connect() as connection:
        return tuple(connection.connection.driver_connection.iterdump())


def assert_operator_current(engine):
    tables = set(inspect(engine).get_table_names())
    assert OPERATOR_TABLES <= tables, f"Missing additive operator tables: {OPERATOR_TABLES - tables}"
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT id,version FROM operator_schema").all() == [(1, 12)]
        assert connection.exec_driver_sql("SELECT schema_version FROM attendance_runtime").scalar_one() == 4
        assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    assert ATTENDANCE_TABLES <= tables, f"Missing attendance tables: {ATTENDANCE_TABLES - tables}"
    assert not (DROPPED_TABLES | RETIRED) & tables
    columns = {column["name"]: column for column in inspect(engine).get_columns("employees")}
    assert {"first_name", "last_name", "revision"} <= columns.keys()
    assert columns["first_name"]["nullable"] and columns["last_name"]["nullable"]
    assert str(columns["first_name"]["type"]) == "VARCHAR(74)"
    assert str(columns["last_name"]["type"]) == "VARCHAR(74)"
    assert not columns["revision"]["nullable"]
    assert str(columns["revision"]["default"]).strip("()'\"") == "0"


def refused_without_mutation(engine):
    before = dump(engine)
    try:
        schema.initialize_attendance_schema(engine)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Unknown/partial operator or employee schema must fail closed")
    assert dump(engine) == before, "Refused preflight must not repair, seed, or migrate anything"


@test
def test_v6_migration_preserves_visits_images_and_attendance_with_backup():
    from datetime import timedelta
    from uuid import UUID
    from app.database import operator_schema as op
    from app.database.models import Camera, Employee, HumanVisit, PresenceSegment
    from app.time_utils import utcnow
    photo = b"\xff\xd8saved-person\xff\xd9"
    with database() as (engine, root):
        with engine.begin() as connection:
            op.create_legacy_employees(connection)
            for addition in op.EMPLOYEE_ADDITIONS:
                connection.exec_driver_sql(f"ALTER TABLE employees ADD COLUMN {addition}")
            Base.metadata.create_all(connection, tables=[t for t in Base.metadata.sorted_tables
                                                         if t.name in BASE_TABLES])
            for ddl in GLOBAL_DDL:
                connection.exec_driver_sql(ddl)
            for ddl in (*op.SCHEMAS[6].values(), *op.INDEXES[6].values()):
                connection.exec_driver_sql(ddl)
            for ddl in (*frozen.V3_TABLES.values(), *frozen.V3_INDEXES.values(), schema._ROLE_TRIGGER):
                connection.exec_driver_sql(ddl)
            connection.exec_driver_sql("INSERT INTO operator_schema VALUES (1,6,?)", (utcnow().isoformat(sep=" "),))
            connection.exec_driver_sql("INSERT INTO attendance_runtime (id, gallery_revision) VALUES (1,0)")
        identifier = str(UUID(int=1))
        with Session(engine) as db:
            db.add(Employee(id=7, name="Existing employee"))
            db.add(Camera(id=1, name="Existing camera", nvr_host="unused",
                          username="unused", password="unused", channel=1))
            db.flush()
            db.add(PresenceSegment(employee_id=7, camera_id=1, started_at=utcnow() - timedelta(hours=1),
                                   last_seen_at=utcnow(), face_seen=True))
            db.add(HumanVisit(
                id=identifier, camera_id=1, tracking_generation=str(UUID(int=100)), track_id=1,
                source_revision=1, stream_id=str(UUID(int=200)), started_at=utcnow() - timedelta(seconds=7),
                last_seen_at=utcnow(), status="PROVISIONAL", employee_id=7, identity_state="FACE_CONFIRMED",
                last_bbox=[.1, .2, .4, .9], max_person_score=.85, snapshot=photo,
                face_thumbnail=b"\xff\xd8saved-face\xff\xd9", image_expires_at=utcnow() + timedelta(days=2)))
            db.commit()
        before = dump(engine)
        schema.initialize_attendance_schema(engine)
        with Session(engine) as db:
            assert db.get(HumanVisit, identifier).snapshot == photo
            assert db.get(HumanVisit, identifier).employee_id == 7
            assert db.query(PresenceSegment).count() == 1
        backups = list((root / "backups").glob("*.db"))
        assert len(backups) == 1
        with closing(sqlite3.connect(backups[0])) as backup:
            assert tuple(backup.iterdump()) == before
        installed = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert dump(engine) == installed


@test
def test_populated_legacy_upgrade_backs_up_once_and_preserves_ids_and_names():
    with database() as (engine, root):
        legacy(engine)
        before = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)
        backups = list((root / "backups").glob("*.db"))
        assert len(backups) == 1
        with closing(sqlite3.connect(backups[0])) as backup:
            assert backup.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert tuple(backup.iterdump()) == before
            assert backup.execute("SELECT id,employee_id,camera_id FROM presence_sessions").fetchall() == [(19, 41, 12)]
        with engine.connect() as connection:
            assert connection.exec_driver_sql(
                "SELECT id,name,external_id,first_name,last_name,revision FROM employees").all() == [
                    (41, "Не разбивать старое имя", "old-id", None, None, 0)]
            assert connection.exec_driver_sql(
                "SELECT id,schema_version,gallery_revision FROM attendance_runtime").all() == [(1, 4, 0)]
        installed = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert dump(engine) == installed
        assert len(list((root / "backups").glob("*.db"))) == 1


@test
def test_attendance_v1_upgrade_drops_history_keeps_gallery_and_leaves_it_only_in_the_backup():
    with database() as (engine, root):
        legacy(engine, attendance=True)
        before = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)
        with engine.connect() as connection:
            assert connection.exec_driver_sql(
                "SELECT id,schema_version,gallery_revision FROM attendance_runtime").all() == [(1, 4, 7)]
        assert [column["name"] for column in inspect(engine).get_columns("attendance_runtime")] == [
            "id", "schema_version", "gallery_revision"], "Commission/monitor columns must not survive"
        backups = list((root / "backups").glob("*.db"))
        assert len(backups) == 1, "Already installed attendance still needs a backup before any DDL"
        with closing(sqlite3.connect(backups[0])) as backup:
            assert tuple(backup.iterdump()) == before
            # The deleted history exists nowhere but in this backup.
            assert backup.execute("SELECT employee_name FROM attendance_events WHERE id='old-entry'"
                                  ).fetchall() == [("Снимок события",)]
            assert backup.execute("SELECT employee_name FROM work_sessions").fetchall() == [("Снимок интервала",)]


@test
def test_fresh_and_upgraded_installations_converge_on_the_current_versions():
    with database() as (fresh, root), database() as (upgraded, _other), database() as (from_v5, _third):
        schema.initialize_attendance_schema(fresh)
        assert_operator_current(fresh)
        assert not list((root / "backups").glob("*.db"))
        legacy(upgraded, attendance=True, populated=False)
        schema.initialize_attendance_schema(upgraded)
        assert_operator_current(upgraded)
        committed_v5(from_v5, populated=False)
        schema.initialize_attendance_schema(from_v5)
        assert_operator_current(from_v5)
        normalized = lambda engine: tuple((kind, name, table, schema._sql_key(sql or ""))
                                          for kind, name, table, sql in catalog(engine))
        assert normalized(fresh) == normalized(upgraded), "Fresh install must take the same pinned employee ALTER path"
        assert normalized(fresh) == normalized(from_v5)
        before = dump(fresh)
        schema.initialize_attendance_schema(fresh)
        assert dump(fresh) == before


@test
def test_unversioned_partial_operator_tables_refused_before_attendance_install():
    for partial in ("CREATE TABLE workplaces (id INTEGER PRIMARY KEY)",
                    "CREATE TABLE operator_schema (id INTEGER, version INTEGER, updated_at DATETIME)",
                    "ALTER TABLE employees ADD COLUMN first_name VARCHAR(74)"):
        with database() as (engine, root):
            legacy(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql(partial)
            refused_without_mutation(engine)
            assert not list((root / "backups").glob("*.db"))


@test
def test_malformed_legacy_employee_shape_refused_before_any_ddl():
    for alteration in ("ALTER TABLE employees ADD COLUMN surprise INTEGER",
                       "DROP INDEX ix_employees_external_id"):
        with database() as (engine, root):
            legacy(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql(alteration)
            refused_without_mutation(engine)
            assert not list((root / "backups").glob("*.db"))


@test
def test_unknown_committed_operator_version_refused_without_fixed_version_check():
    with database() as (engine, _root):
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)
        with engine.begin() as connection:
            # Higher nonnegative versions must be representable, but this binary refuses them.
            connection.exec_driver_sql("UPDATE operator_schema SET version=42 WHERE id=1")
        refused_without_mutation(engine)


@test
def test_committed_v1_missing_index_fk_default_or_table_is_not_repaired():
    mutations = [
        "DROP TABLE operator_requests",
        "UPDATE sqlite_master SET sql=replace(sql,'ON DELETE RESTRICT','ON DELETE CASCADE') "
        "WHERE name='employee_workplaces'",
        "UPDATE sqlite_master SET sql=replace(sql,'DEFAULT 0','DEFAULT 9') WHERE name='employees'",
    ]
    for mutation in mutations:
        with database() as (engine, _root):
            committed_v1(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql("PRAGMA writable_schema=ON")
                connection.exec_driver_sql(mutation)
                connection.exec_driver_sql("PRAGMA writable_schema=OFF")
            refused_without_mutation(engine)
    with database() as (engine, _root):
        committed_v1(engine)
        with engine.begin() as connection:
            indexes = connection.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='workplaces' "
                "AND sql IS NOT NULL").scalars().all()
            if indexes:
                name = indexes[0].replace('"', '""')
                connection.exec_driver_sql(f'DROP INDEX "{name}"')
            else:
                connection.exec_driver_sql("PRAGMA writable_schema=ON")
                connection.exec_driver_sql(
                    "UPDATE sqlite_master SET sql=replace(sql,'UNIQUE (name_key)','UNIQUE (name)') "
                    "WHERE name='workplaces'")
                connection.exec_driver_sql("PRAGMA writable_schema=OFF")
        refused_without_mutation(engine)


@test
def test_operator_ddl_failure_rolls_back_employee_alters_and_version_marker():
    with database() as (engine, root):
        legacy(engine, attendance=True)
        before = dump(engine)
        triggered = False

        def fail_ddl(connection, cursor, statement, parameters, context, executemany):
            nonlocal triggered
            if statement.lstrip().upper().startswith("CREATE TABLE") and "workplaces" in statement.lower():
                triggered = True
                raise OperationalError(statement, parameters, RuntimeError("injected DDL failure"))

        event.listen(engine, "before_cursor_execute", fail_ddl)
        try:
            try:
                schema.initialize_attendance_schema(engine)
            except (RuntimeError, OperationalError):
                pass
        finally:
            event.remove(engine, "before_cursor_execute", fail_ddl)
        assert triggered, "Upgrade must actually attempt additive operator DDL"
        assert dump(engine) == before
        assert len(list((root / "backups").glob("*.db"))) == 1
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)


@test
def test_operator_backup_failure_refuses_even_when_attendance_is_recognized():
    with database() as (engine, root):
        legacy(engine, attendance=True)
        (root / "backups").write_text("not a directory", encoding="utf-8")
        before = dump(engine)
        try:
            schema.initialize_attendance_schema(engine)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Populated attendance-v1 upgrade must fail when backup cannot be written")
        assert dump(engine) == before


@test
def test_bad_attendance_preflight_never_installs_operator_objects():
    with database() as (engine, root):
        legacy(engine, attendance=True)
        with engine.begin() as connection:
            connection.exec_driver_sql("DROP INDEX uq_work_sessions_open_employee")
        refused_without_mutation(engine)
        assert not OPERATOR_TABLES & set(inspect(engine).get_table_names())
        assert not list((root / "backups").glob("*.db"))


@test
def test_genuine_committed_v1_upgrades_only_additions_after_verified_backup():
    with database() as (engine, root):
        committed_v1(engine)
        before = dump(engine)
        v1_sql = catalog(engine, OPERATOR_V1_TABLES | {"employees"})
        attempted = []

        def observe_archive_ddl(connection, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("CREATE TABLE") and "camera_archives" in statement:
                backups = list((root / "backups").glob("*.db"))
                assert len(backups) == 1, "Backup must precede the first v2 DDL"
                with closing(sqlite3.connect(backups[0])) as backup:
                    assert backup.execute("PRAGMA integrity_check").fetchone() == ("ok",)
                    assert tuple(backup.iterdump()) == before
                attempted.append(statement)

        event.listen(engine, "before_cursor_execute", observe_archive_ddl)
        try:
            schema.initialize_attendance_schema(engine)
        finally:
            event.remove(engine, "before_cursor_execute", observe_archive_ddl)
        assert attempted, "Committed v1 must be explicitly migrated, not silently treated as latest"
        assert_operator_current(engine)
        assert not DROPPED_TABLES & set(inspect(engine).get_table_names())
        assert catalog(engine, OPERATOR_V1_TABLES | {"employees"}) == v1_sql
        with engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT * FROM employee_workplaces").all() == [(41, 7)]
            assert connection.exec_driver_sql(
                "SELECT id,result FROM operator_requests").all() == [("old-request", '{"id":41}')]
            assert connection.exec_driver_sql("SELECT id,name FROM cameras").all() == [(12, "Old door")]
        installed = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert dump(engine) == installed and len(list((root / "backups").glob("*.db"))) == 1


@test
def test_committed_v1_archive_ddl_failure_rolls_back_and_retry_converges_with_fresh():
    with database() as (engine, root):
        committed_v1(engine)
        before, attempted = dump(engine), []

        def fail_archive_ddl(connection, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("CREATE TABLE") and "camera_archives" in statement:
                attempted.append(statement)
                raise OperationalError(statement, parameters, RuntimeError("injected v2 DDL failure"))

        event.listen(engine, "before_cursor_execute", fail_archive_ddl)
        try:
            try:
                schema.initialize_attendance_schema(engine)
            except (RuntimeError, OperationalError):
                pass
        finally:
            event.remove(engine, "before_cursor_execute", fail_archive_ddl)
        assert attempted, "v1→v2 must attempt additive archive DDL"
        assert dump(engine) == before and len(list((root / "backups").glob("*.db"))) == 1
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)
        normalized = lambda db: tuple((kind, name, table, schema._sql_key(sql or ""))
                                      for kind, name, table, sql in catalog(db))
        with database() as (fresh, _other):
            schema.initialize_attendance_schema(fresh)
            assert_operator_current(fresh)
            assert normalized(engine) == normalized(fresh)


@test
def test_committed_v1_failed_backup_leaves_version_and_schema_untouched():
    with database() as (engine, root):
        committed_v1(engine)
        (root / "backups").write_text("not a directory", encoding="utf-8")
        refused_without_mutation(engine)


@test
def test_committed_v1_with_unversioned_archive_or_unknown_objects_is_refused():
    for mutation in (
        "CREATE TABLE camera_archives (camera_id INTEGER PRIMARY KEY)",
        "CREATE INDEX unrecognized_workplace_index ON workplaces (active)",
        "CREATE TABLE recording_sessions (id TEXT PRIMARY KEY)",
    ):
        with database() as (engine, root):
            committed_v1(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql(mutation)
            refused_without_mutation(engine)
            assert not list((root / "backups").glob("*.db"))


@test
def test_committed_v2_archive_default_fk_constraints_and_extra_objects_fail_closed():
    for mutation in (
        "DROP TABLE camera_archives",
        "UPDATE sqlite_master SET sql=replace(sql,'ON DELETE RESTRICT','ON DELETE CASCADE') "
        "WHERE name='camera_archives'",
        "UPDATE sqlite_master SET sql=replace(sql,'DEFAULT 0','DEFAULT 9') WHERE name='camera_archives'",
        "CREATE INDEX unrecognized_archive_index ON camera_archives (http_port)",
    ):
        with database() as (engine, _root):
            committed_v2(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql("PRAGMA writable_schema=ON")
                connection.exec_driver_sql(mutation)
                connection.exec_driver_sql("PRAGMA writable_schema=OFF")
            refused_without_mutation(engine)


@test
def test_committed_v2_upgrades_media_after_backup_without_rewriting_predecessors():
    with database() as (engine, root):
        committed_v2(engine)
        before = dump(engine)
        old_sql = catalog(engine, OPERATOR_V1_TABLES | {"employees"})
        attempted = []

        def observe(connection, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("CREATE TABLE") and statement.lstrip().split()[2] in MEDIA_TABLES:
                backups = list((root / "backups").glob("*.db"))
                assert len(backups) == 1, "Backup must precede every v3 DDL"
                with closing(sqlite3.connect(backups[0])) as backup:
                    assert tuple(backup.iterdump()) == before
                    assert backup.execute("PRAGMA integrity_check").fetchone() == ("ok",)
                attempted.append(statement)

        event.listen(engine, "before_cursor_execute", observe)
        try:
            schema.initialize_attendance_schema(engine)
        finally:
            event.remove(engine, "before_cursor_execute", observe)
        assert_operator_current(engine)
        assert len(attempted) == 4
        assert catalog(engine, OPERATOR_V1_TABLES | {"employees"}) == old_sql
        with closing(sqlite3.connect(next((root / "backups").glob("*.db")))) as backup:
            assert backup.execute(
                "SELECT camera_id,http_scheme,http_port,utc_offset_minutes,revision FROM camera_archives"
            ).fetchall() == [(12, "https", 443, 300, 4)]
        installed = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert dump(engine) == installed
        assert len(list((root / "backups").glob("*.db"))) == 1


@test
def test_v3_failure_rolls_back_all_media_ddl_and_keeps_committed_v2():
    with database() as (engine, root):
        committed_v2(engine)
        before, attempted = dump(engine), []

        def fail(connection, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("CREATE TABLE") and "recording_segments" in statement:
                attempted.append(statement)
                raise OperationalError(statement, parameters, RuntimeError("injected v3 DDL failure"))

        event.listen(engine, "before_cursor_execute", fail)
        try:
            try:
                schema.initialize_attendance_schema(engine)
            except (RuntimeError, OperationalError):
                pass
        finally:
            event.remove(engine, "before_cursor_execute", fail)
        assert attempted, "v2 must explicitly attempt v3 DDL"
        assert dump(engine) == before
        assert len(list((root / "backups").glob("*.db"))) == 1
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)


@test
def test_v2_failed_backup_and_unversioned_media_are_refused_before_recovery():
    with database() as (engine, root):
        committed_v2(engine)
        (root / "backups").write_text("not a directory", encoding="utf-8")
        refused_without_mutation(engine)
    for table in sorted(MEDIA_TABLES):
        with database() as (engine, root):
            committed_v2(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql(f"CREATE TABLE {table} (id TEXT PRIMARY KEY)")
            refused_without_mutation(engine)
            assert not list((root / "backups").glob("*.db"))


@test
def test_v3_preflight_rejects_missing_active_index_changed_ready_check_and_fk():
    for mutation in ("index", "ready", "fk"):
        with database() as (engine, _root):
            schema.initialize_attendance_schema(engine)
            assert_operator_current(engine)
            with engine.begin() as connection:
                if mutation == "index":
                    rows = connection.exec_driver_sql(
                        "SELECT name FROM sqlite_master WHERE type='index' "
                        "AND tbl_name='recording_sessions' AND sql LIKE '%WHERE%'").all()
                    assert len(rows) == 1, "Exactly one partial active-camera uniqueness index is required"
                    name = rows[0][0].replace('"', '""')
                    connection.exec_driver_sql(f'DROP INDEX "{name}"')
                else:
                    connection.exec_driver_sql("PRAGMA writable_schema=ON")
                    if mutation == "ready":
                        connection.exec_driver_sql(
                            "UPDATE sqlite_master SET sql=replace(sql, 'READY', 'BROKEN') "
                            "WHERE name='recording_segments'")
                    else:
                        connection.exec_driver_sql(
                            "UPDATE sqlite_master SET sql=replace(sql, 'RESTRICT', 'CASCADE') "
                            "WHERE name='recording_connections'")
                    connection.exec_driver_sql("PRAGMA writable_schema=OFF")
            refused_without_mutation(engine)


@test
def test_v3_upgrade_backs_up_before_v4_and_preserves_existing_ddl():
    with database() as (engine, root):
        committed_v3(engine)
        before = dump(engine)
        # Everything the work-time upgrade or later operator steps rebuild, drop or add.
        changed = V4_TABLES | ATTENDANCE_TABLES | ATTENDANCE_V2_TABLES | DROPPED_TABLES | RETIRED | NEW_TABLES | {"camera_profiles"}
        old_sql = tuple(row for row in catalog(engine) if row[2] not in changed)
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)
        # Added legacy-table triggers do not replace any predecessor object.
        added_triggers = {"operator_camera_incarnation_after_insert"} | (
            operator_schema.V12_TRIGGERS.keys() - operator_schema.V11_TRIGGERS.keys())
        assert tuple(row for row in catalog(engine) if row[2] not in changed
                     and not (row[0] == "trigger" and row[1] in added_triggers)) == old_sql
        backups = list((root / "backups").glob("*.db"))
        assert len(backups) == 1
        with closing(sqlite3.connect(backups[0])) as backup:
            assert tuple(backup.iterdump()) == before
        installed = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert dump(engine) == installed


@test
def test_v4_ddl_failure_rolls_back_to_complete_v3():
    with database() as (engine, root):
        committed_v3(engine)
        before = dump(engine)

        def fail(connection, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("CREATE TABLE HUMAN_VISIT_EVENTS"):
                raise OperationalError(statement, parameters, RuntimeError("injected v4 failure"))

        event.listen(engine, "before_cursor_execute", fail)
        try:
            try:
                schema.initialize_attendance_schema(engine)
            except OperationalError:
                pass
            else:
                raise AssertionError("V4 installation did not attempt event DDL")
        finally:
            event.remove(engine, "before_cursor_execute", fail)
        assert dump(engine) == before
        assert len(list((root / "backups").glob("*.db"))) == 1
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)


@test
def test_v4_visit_references_and_face_data_survive_restart():
    from sqlalchemy.exc import IntegrityError
    from app.database.models import Camera, CameraProfile, Employee, EmployeeFace, FaceModelMetadata, HumanVisit, HumanVisitEvent
    from datetime import timedelta
    with database() as (engine, _root):
        committed_v3(engine)
        schema.initialize_attendance_schema(engine)
        visit_id = "c813bfbd-c07e-4ddf-b375-6ae323fc9e97"
        with Session(engine) as db:
            # These owners have no attendance/legacy history: only the visit
            # can protect them from deletion.
            db.add(Employee(id=42, name="Visit owner"))
            db.add(Camera(id=13, name="Visit camera", nvr_host="unused", username="u",
                          password="p", channel=1))
            db.add(EmployeeFace(id=73, employee_id=41, embedding=b"legacy", created_at=STAMP))
            db.flush()
            db.add(CameraProfile(camera_id=13, ai_enabled=True, time_tracking=False))
            db.add(FaceModelMetadata(face_id=73, model_id="a" * 64,
                                     alignment_id="arcface-5pt-112-v1"))
            db.add(HumanVisit(id=visit_id, camera_id=13,
                              tracking_generation="6d30f65c-d051-43ed-a92e-973080160a12",
                              track_id=1, source_revision=1,
                              stream_id="62c8547e-1227-4d38-b67e-d57b3f53d201",
                              started_at=STAMP, last_seen_at=STAMP,
                              status="PROVISIONAL", employee_id=42,
                              identity_state="FACE_CONFIRMED", last_bbox=[.1, .2, .3, .4],
                              max_person_score=.9, image_expires_at=STAMP + timedelta(days=30)))
            db.flush()
            db.add(HumanVisitEvent(id="1480a1bd-0927-4d7f-92ea-a74be7760fb3",
                                   visit_id=visit_id, dedupe_key="first-seen",
                                   type="FIRST_SEEN", occurred_at=STAMP, payload={"transition_seq": 0}))
            db.commit()
        for table, key in (("employees", 42), ("cameras", 13)):
            try:
                with engine.begin() as connection:
                    connection.exec_driver_sql(f"DELETE FROM {table} WHERE id=?", (key,))
            except IntegrityError:
                pass
            else:
                raise AssertionError(f"Visit failed to protect {table}")
        from fastapi import HTTPException
        from app.services import employee_service, camera_service
        with Session(engine) as db:
            for action, model, key in ((employee_service.delete_employee, Employee, 42),
                                       (camera_service.delete_camera, Camera, 13)):
                try:
                    action(db, db.get(model, key))
                except HTTPException as exc:
                    assert exc.status_code == 409, "Visit history must be a conflict, not a DB outage"
                else:
                    raise AssertionError("Visit owner deletion was accepted")
        schema.initialize_attendance_schema(engine)
        with Session(engine) as db:
            assert db.get(HumanVisitEvent, "1480a1bd-0927-4d7f-92ea-a74be7760fb3").visit_id == visit_id
            assert db.get(HumanVisit, visit_id).last_seen_at == STAMP
            assert db.get(EmployeeFace, 73).embedding == b"legacy"


def committed_v4(engine):
    # The frozen v4 definitions are the deployed predecessor of the profile upgrade.
    committed_v3(engine)
    with engine.begin() as connection:
        for name, ddl in operator_schema.V4_TABLES.items():
            if name not in operator_schema.V3_TABLES:
                connection.exec_driver_sql(ddl)
        for name, ddl in operator_schema.V4_INDEXES.items():
            if name not in operator_schema.V3_INDEXES:
                connection.exec_driver_sql(ddl)
        connection.exec_driver_sql("UPDATE operator_schema SET version=4 WHERE id=1")


@test
def test_v4_upgrade_turns_retired_ai_cameras_into_profiles_and_backs_up_scenes():
    import os
    for legacy_value, expected in (("12,14", {12: 1, 13: 0, 14: 1}), ("", {12: 1, 13: 1, 14: 1})):
        with database() as (engine, root):
            committed_v4(engine)
            with engine.begin() as connection:
                for ident in (13, 14):
                    connection.exec_driver_sql(
                        "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,"
                        "stream_type,enabled,created_at,updated_at) VALUES "
                        f"({ident},'Camera {ident}','unused',554,'user','secret',{ident},'main',1,?,?)",
                        (STAMP, STAMP))
                connection.exec_driver_sql(
                    "INSERT INTO attendance_cameras (camera_id, role, enabled, revision, source_revision, "
                    "updated_at) VALUES (12, 'ENTRY', 0, 0, 1, ?)", (STAMP,))
                connection.exec_driver_sql(
                    "INSERT INTO camera_scenes (camera_id, revision, source_revision, reference_width, "
                    "reference_height, geometry, updated_at) VALUES (12, 2, 1, 1920, 1080, ?, ?)",
                    ('{"version":1,"floor":null,"objects":[],"metric":null}', STAMP))
            with patch.dict(os.environ, {"AI_CAMERAS": legacy_value}):
                schema.initialize_attendance_schema(engine)
            assert_operator_current(engine)
            with engine.connect() as connection:
                rows = connection.exec_driver_sql(
                    "SELECT camera_id, workplace_id, ai_enabled, ai_fps, time_tracking, revision "
                    "FROM camera_profiles ORDER BY camera_id").all()
                assert rows == [(cid, None, expected[cid], None, expected[cid], 0) for cid in (12, 13, 14)]
            with closing(sqlite3.connect(next((root / "backups").glob("*.db")))) as backup:
                assert backup.execute("SELECT revision, source_revision FROM camera_scenes").fetchone() == (2, 1)


def committed_v5(engine, *, populated=True):
    """Operator v5 on attendance v2: the last deployed state before all-camera work-time tracking."""
    legacy(engine, attendance=True, populated=populated, attendance_version=2)
    with engine.begin() as connection:
        for addition in COMMITTED_V1_ADDITIONS:
            connection.exec_driver_sql(f"ALTER TABLE employees ADD COLUMN {addition}")
        for ddl in (*operator_schema.V5_TABLES.values(), *operator_schema.V5_INDEXES.values()):
            connection.exec_driver_sql(ddl)
        connection.exec_driver_sql("INSERT INTO operator_schema (id,version,updated_at) VALUES (1,5,?)", (STAMP,))
        if populated:
            connection.exec_driver_sql(
                "INSERT INTO workplaces (id,name,name_key,active) VALUES (7,'Магазин','магазин',1)")
            connection.exec_driver_sql(
                "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,"
                "stream_type,enabled,created_at,updated_at) VALUES "
                "(13,'Hall','unused',554,'user','secret',2,'main',1,?,?)", (STAMP, STAMP))
            connection.exec_driver_sql(
                "INSERT INTO attendance_cameras (camera_id,role,enabled,revision,source_revision,line_start,"
                "line_end,inside_point,door_kind,door_top,reference_width,reference_height,updated_at) VALUES "
                "(12,'BOTH',1,3,2,'[0.2, 0.8]','[0.6, 0.8]','[0.4, 0.95]','DOOR','[[0.2, 0.1], [0.6, 0.1]]',"
                "1000,500,?), (13,NULL,0,0,1,NULL,NULL,NULL,NULL,NULL,NULL,NULL,?)", (STAMP, STAMP))
            connection.exec_driver_sql(
                "INSERT INTO camera_profiles (camera_id,workplace_id,zone,ai_enabled,ai_fps,revision,updated_at) "
                "VALUES (12,7,'ENTRANCE',1,2.5,3,?), (13,NULL,'INTERIOR',0,NULL,0,?)", (STAMP, STAMP))


@test
def test_committed_v5_upgrade_tracks_time_where_ai_ran_and_drops_history_after_verified_backup():
    with database() as (engine, root):
        committed_v5(engine)
        before = dump(engine)
        with engine.connect() as connection:
            gates = connection.exec_driver_sql("SELECT * FROM attendance_cameras ORDER BY camera_id").all()
        checked = []

        def observe(connection, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith(("CREATE TABLE", "DROP TABLE")):
                backups = list((root / "backups").glob("*.db"))
                assert len(backups) == 1, "Backup must precede every upgrade DDL statement"
                with closing(sqlite3.connect(backups[0])) as backup:
                    assert backup.execute("PRAGMA integrity_check").fetchone() == ("ok",)
                    assert tuple(backup.iterdump()) == before
                checked.append(statement.lstrip().split("(")[0].strip())

        event.listen(engine, "before_cursor_execute", observe)
        try:
            schema.initialize_attendance_schema(engine)
        finally:
            event.remove(engine, "before_cursor_execute", observe)
        assert "DROP TABLE attendance_events" in checked and "DROP TABLE attendance_commissions" in checked
        assert_operator_current(engine)
        with engine.connect() as connection:
            assert connection.exec_driver_sql(
                "SELECT id,schema_version,gallery_revision FROM attendance_runtime").all() == [(1, 4, 7)]
            assert connection.exec_driver_sql(
                "SELECT camera_id,workplace_id,ai_enabled,ai_fps,time_tracking,revision,source_revision "
                "FROM camera_profiles ORDER BY camera_id").all() == [(12, 7, 1, 2.5, 1, 3, 2), (13, None, 0, None, 0, 0, 1)]
            assert connection.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE name='ix_camera_profiles_workplace'").all() == [
                    ("ix_camera_profiles_workplace",)]
        backups = list((root / "backups").glob("*.db"))
        with closing(sqlite3.connect(backups[0])) as backup:
            assert backup.execute("SELECT * FROM attendance_cameras ORDER BY camera_id").fetchall() == gates
            assert backup.execute("SELECT count(*) FROM attendance_events").fetchone() == (2,)
            assert backup.execute("SELECT count(*) FROM presence_sessions").fetchone() == (1,)
        installed = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert dump(engine) == installed and len(list((root / "backups").glob("*.db"))) == 1


@test
def test_work_time_upgrade_failure_rolls_back_dropped_history_and_retry_converges():
    with database() as (engine, root):
        committed_v5(engine)
        before, attempted = dump(engine), []

        def fail(connection, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("DROP TABLE ATTENDANCE_COMMISSIONS"):
                attempted.append(statement)
                raise OperationalError(statement, parameters, RuntimeError("injected last-step failure"))

        event.listen(engine, "before_cursor_execute", fail)
        try:
            try:
                schema.initialize_attendance_schema(engine)
            except OperationalError:
                pass
            else:
                raise AssertionError("The upgrade never reached its last step")
        finally:
            event.remove(engine, "before_cursor_execute", fail)
        assert attempted
        assert dump(engine) == before, "History dropped before the failure must come back"
        assert len(list((root / "backups").glob("*.db"))) == 1
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)


@test
def test_committed_v5_failed_backup_refuses_before_any_history_is_dropped():
    with database() as (engine, root):
        committed_v5(engine)
        (root / "backups").write_text("not a directory", encoding="utf-8")
        refused_without_mutation(engine)


V8_OBJECTS = (("index", "ix_recognition_examples_model"), ("index", "ix_recognition_feedback_visit_created"),
              ("index", "ix_recognition_feedback_employee_created"), ("table", "recognition_examples"),
              ("table", "recognition_feedback"), ("table", "human_visit_photo_metadata"),
              ("table", "operator_learning_runtime"))
VISIT_SHA = "c" * 64


def committed_v7(engine):
    """Build the committed v7/v3 catalog independently of the current initializer."""
    committed_v5(engine)
    with engine.begin() as connection:
        for table in ("attendance_evidence", "attendance_employee_references", "attendance_decisions",
                      "work_sessions", "attendance_events", "attendance_requests", "attendance_coverage_gaps",
                      "attendance_runtime", "attendance_commissions", "presence_sessions"):
            connection.exec_driver_sql(f"DROP TABLE {table}")
        for name, ddl in frozen.V3_TABLES.items():
            if name != "attendance_cameras":
                connection.exec_driver_sql(ddl)
        for ddl in frozen.V3_INDEXES.values():
            connection.exec_driver_sql(ddl)
        connection.exec_driver_sql("INSERT INTO attendance_runtime (id,gallery_revision) VALUES (1,7)")
        connection.exec_driver_sql("DROP INDEX ix_camera_profiles_workplace")
        connection.exec_driver_sql("ALTER TABLE camera_profiles RENAME TO legacy_profiles")
        connection.exec_driver_sql(operator_schema.V6_CAMERA_PROFILES_DDL)
        connection.exec_driver_sql("INSERT INTO camera_profiles SELECT camera_id,workplace_id,zone,ai_enabled,"
                                   "ai_fps,ai_enabled,revision,updated_at FROM legacy_profiles")
        connection.exec_driver_sql("DROP TABLE legacy_profiles")
        connection.exec_driver_sql(operator_schema.V6_INDEXES["ix_camera_profiles_workplace"])
        connection.exec_driver_sql(operator_schema.V7_TABLES["human_visit_identity_revisions"])
        connection.exec_driver_sql(operator_schema.V7_INDEXES["ix_visit_identity_revision"])
        connection.exec_driver_sql("UPDATE operator_schema SET version=7 WHERE id=1")
        assert operator_schema.preflight(connection) == 7
        connection.exec_driver_sql(
            "INSERT INTO human_visits (id,camera_id,tracking_generation,track_id,source_revision,stream_id,"
            "started_at,last_seen_at,ended_at,status,employee_id,identity_state,last_bbox,max_person_score,"
            "snapshot,face_thumbnail,image_expires_at) VALUES ('visit-1',12,'generation-1',3,1,'stream-1',?,?,?,"
            "'CLOSED',41,'FACE_CONFIRMED','[1,2,3,4]',0.9,x'ffd8aa',x'ffd8bb',?)",
            (STAMP, STAMP, STAMP, "2026-12-11 00:00:00"))
        connection.exec_driver_sql(
            "INSERT INTO human_visit_identity_revisions (visit_id,revision,mode,employee_id,actor,reason,"
            "created_at,request_id) VALUES ('visit-1',1,'EMPLOYEE',41,'Оператор','Проверка',?,?)",
            (STAMP, "11111111-1111-4111-8111-111111111111"))
        connection.exec_driver_sql(
            "INSERT INTO employee_faces (id,employee_id,embedding,thumbnail,created_at) "
            "VALUES (5,41,x'0102',x'03',?)", (STAMP,))
        connection.exec_driver_sql(
            "INSERT INTO attendance_presence_segments (employee_id,camera_id,started_at,last_seen_at,face_seen) "
            "VALUES (41,12,?,?,1)", (STAMP, STAMP))


def preserved_state(engine):
    tables = ("human_visits", "human_visit_events", "human_journal_gaps", "employee_faces", "face_model_metadata",
              "attendance_presence_segments", "employees", "cameras", "workplaces", "employee_workplaces",
              "operator_requests", *sorted(MEDIA_TABLES))
    state = {}
    with engine.connect() as connection:
        for name in tables:
            columns = ",".join(r[1] for r in connection.exec_driver_sql(f"PRAGMA table_info({name})") if r[1] != "global_id")
            state[name] = connection.exec_driver_sql(f"SELECT {columns} FROM {name} ORDER BY 1").all()
    return state


@test
def test_v7_populated_upgrade_backs_up_before_learning_ddl_then_retires_it():
    with database() as (engine, root):
        committed_v7(engine)
        assert not any(name == "operator_learning_runtime" for _kind, name, *_rest in catalog(engine))
        before, preserved = dump(engine), preserved_state(engine)
        checked = []

        def observe(connection, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("CREATE TABLE") and any(
                    statement.lstrip().split()[2] == name for name in V8_TABLES):
                backups = list((root / "backups").glob("*.db"))
                assert len(backups) == 1, "Backup must precede the first v8 DDL"
                with closing(sqlite3.connect(backups[0])) as backup:
                    assert tuple(backup.iterdump()) == before
                checked.append(statement)

        event.listen(engine, "before_cursor_execute", observe)
        try:
            schema.initialize_attendance_schema(engine)
        finally:
            event.remove(engine, "before_cursor_execute", observe)
        assert len(checked) == 4
        assert_operator_current(engine)
        assert preserved_state(engine) == preserved
        assert not set(V8_OBJECTS) & {(kind, name) for kind, name, *_rest in catalog(engine)}
        assert len(list((root / "backups").glob("*.db"))) == 1
        installed = dump(engine)
        schema.initialize_attendance_schema(engine)
        assert dump(engine) == installed and len(list((root / "backups").glob("*.db"))) == 1


@test
def test_v7_upgrade_converges_with_fresh_install_catalog():
    with database() as (fresh, _root), database() as (upgraded, _other):
        schema.initialize_attendance_schema(fresh)
        committed_v7(upgraded)
        schema.initialize_attendance_schema(upgraded)
        normalized = lambda engine: tuple((kind, name, table, schema._sql_key(sql or ""))
                                          for kind, name, table, sql in catalog(engine))
        assert normalized(fresh) == normalized(upgraded)


@test
def test_v8_failure_rolls_back_every_learning_object_and_seed_and_retry_converges():
    for marker in ("CREATE TABLE RECOGNITION_EXAMPLES", "INSERT INTO OPERATOR_LEARNING_RUNTIME",
                   "UPDATE OPERATOR_SCHEMA SET VERSION=8"):
        with database() as (engine, root):
            committed_v7(engine)
            before, attempted = dump(engine), []

            def fail(connection, cursor, statement, parameters, context, executemany, marker=marker):
                if " ".join(statement.split()).upper().startswith(marker):
                    attempted.append(statement)
                    raise OperationalError(statement, parameters, RuntimeError("injected v8 failure"))

            event.listen(engine, "before_cursor_execute", fail)
            try:
                try:
                    schema.initialize_attendance_schema(engine)
                except OperationalError:
                    pass
                else:
                    raise AssertionError(f"{marker} was never reached")
            finally:
                event.remove(engine, "before_cursor_execute", fail)
            assert attempted
            assert dump(engine) == before, "A failed v8 upgrade must leave committed v7 untouched"
            with engine.connect() as connection:
                assert operator_schema.preflight(connection) == 7
            assert len(list((root / "backups").glob("*.db"))) == 1
            schema.initialize_attendance_schema(engine)
            assert_operator_current(engine)


@test
def test_v7_failed_backup_refuses_before_learning_ddl():
    with database() as (engine, root):
        committed_v7(engine)
        (root / "backups").write_text("not a directory", encoding="utf-8")
        refused_without_mutation(engine)


@test
def test_v8_preflight_rejects_changed_missing_and_unexpected_learning_objects():
    mutations = (
        "DROP INDEX ix_recognition_examples_model",
        "CREATE INDEX unexpected_operator_index ON recognition_examples (model_id)",
        "DROP TABLE recognition_examples",
        "ALTER TABLE operator_learning_runtime ADD COLUMN extra INTEGER",
    )
    for statement in mutations:
        with database() as (engine, root):
            committed_v8(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql(statement)
            before = dump(engine)
            try:
                schema.initialize_attendance_schema(engine)
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"Drifted v8 catalog accepted: {statement}")
            assert dump(engine) == before


def learning_parents(connection):
    connection.exec_driver_sql(
        "INSERT INTO employees (id,name,external_id,active,created_at,updated_at) VALUES (41,'A','e',1,?,?)",
        (STAMP, STAMP))
    connection.exec_driver_sql(
        "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,stream_type,enabled,"
        "created_at,updated_at) VALUES (12,'C','unused',554,'u','p',1,'main',1,?,?)", (STAMP, STAMP))
    connection.exec_driver_sql(
        "INSERT INTO human_visits (id,camera_id,tracking_generation,track_id,source_revision,stream_id,"
        "started_at,last_seen_at,status,identity_state,last_bbox,max_person_score,image_expires_at) VALUES "
        "('visit-1',12,'g',1,1,'s',?,?,'ACTIVE','UNKNOWN','[1,2,3,4]',0.5,?)", (STAMP, STAMP, STAMP))


FEEDBACK_COLUMNS = ("id", "visit_id", "employee_id", "action", "source", "source_sha256", "image_sha256", "crop",
                    "captured_at", "image_jpeg", "actor", "reason", "created_at", "identity_revision", "face_id",
                    "face_key", "face_status", "revoked_at", "revoked_by", "revoke_reason")


def insert(connection, table, columns, defaults, **override):
    values = {**defaults, **override}
    connection.exec_driver_sql(
        f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})",
        tuple(values[name] for name in columns))


FEEDBACK = {"id": "00000000-0000-4000-8000-000000000001", "visit_id": "visit-1", "employee_id": 41,
            "action": "ACCEPT", "source": "PHOTO_CROP", "source_sha256": "a" * 64, "image_sha256": "b" * 64,
            "crop": "[0.1, 0.2, 0.8, 0.9]", "captured_at": "2026-11-11 04:05:06.123", "image_jpeg": b"\xff",
            "actor": "Оператор", "reason": "Проверка", "created_at": "2026-11-11 04:05:07",
            "identity_revision": None, "face_id": None, "face_key": None, "face_status": "INELIGIBLE",
            "revoked_at": None, "revoked_by": None, "revoke_reason": None}
EXAMPLE_COLUMNS = ("feedback_id", "modality", "polarity", "model_id", "alignment_id", "embedding")
EXAMPLE = {"feedback_id": FEEDBACK["id"], "modality": "BODY", "polarity": "POSITIVE", "model_id": "d" * 64,
           "alignment_id": None, "embedding": b"\0" * 2048}
METADATA_COLUMNS = ("visit_id", "sha256", "captured_at", "frame_seq", "native_width", "native_height")
METADATA = {"visit_id": "visit-1", "sha256": VISIT_SHA, "captured_at": "2026-11-11 04:05:06.250000",
            "frame_seq": 0, "native_width": 16, "native_height": 32}

def committed_v8(engine, *, populated=True):
    if populated:
        committed_v7(engine)
    else:
        legacy(engine, attendance=True, populated=False, attendance_version=3)
    with engine.begin() as connection:
        if not populated:
            for addition in COMMITTED_V1_ADDITIONS:
                connection.exec_driver_sql(f"ALTER TABLE employees ADD COLUMN {addition}")
            for ddl in (*operator_schema.V8_TABLES.values(), *operator_schema.V8_INDEXES.values()):
                connection.exec_driver_sql(ddl)
            connection.exec_driver_sql("INSERT INTO operator_schema VALUES (1,8,?)", (STAMP,))
        else:
            for name in operator_schema.V8_TABLES.keys() - operator_schema.V7_TABLES.keys():
                connection.exec_driver_sql(operator_schema.V8_TABLES[name])
            for name in operator_schema.V8_INDEXES.keys() - operator_schema.V7_INDEXES.keys():
                connection.exec_driver_sql(operator_schema.V8_INDEXES[name])
            connection.exec_driver_sql("UPDATE operator_schema SET version=8 WHERE id=1")
        connection.exec_driver_sql("INSERT INTO operator_learning_runtime (id) VALUES (1)")


def populate_v8_history(connection):
    connection.exec_driver_sql("UPDATE operator_learning_runtime SET revision=5")
    connection.exec_driver_sql("UPDATE attendance_cameras SET source_revision=17 WHERE camera_id=12")
    connection.exec_driver_sql("INSERT INTO global_persons VALUES (9,41,'ACTIVE',12,3,?,?)", (STAMP, STAMP))
    connection.exec_driver_sql("UPDATE human_visits SET global_id=9 WHERE id='visit-1'")
    connection.exec_driver_sql("INSERT INTO global_observations VALUES (1,9,12,3,x'0a',x'0b',?)", (STAMP,))
    connection.exec_driver_sql("INSERT INTO global_events VALUES (1,9,'person_seen',12,3,'{}',?)", (STAMP,))
    connection.exec_driver_sql("INSERT INTO camera_archives VALUES (12,'https',443,300,4,?)", (STAMP,))
    connection.exec_driver_sql("INSERT INTO camera_scenes VALUES (12,2,17,1000,500,'{}',?)", (STAMP,))
    connection.exec_driver_sql("INSERT INTO attendance_door_crossings VALUES (1,'old',12,41,'ENTRY',?,?)", (STAMP, STAMP))
    for table in ("attendance_manual_intervals", "attendance_exclusions"):
        connection.exec_driver_sql(
            f"INSERT INTO {table} VALUES (1,'old',41,'2026-11-10 12:00','2026-11-10 13:00','a','r',?,NULL,NULL,NULL)",
            (STAMP,))
    insert(connection, "human_visit_photo_metadata", METADATA_COLUMNS, METADATA)
    insert(connection, "recognition_feedback", FEEDBACK_COLUMNS, FEEDBACK)
    insert(connection, "recognition_examples", EXAMPLE_COLUMNS, EXAMPLE)
    connection.exec_driver_sql("INSERT INTO face_model_metadata VALUES (5,?,'arcface-5pt-112-v1',?)", ("e" * 64, STAMP))
    connection.exec_driver_sql("INSERT INTO employee_workplaces VALUES (41,7)")
    connection.exec_driver_sql("INSERT INTO operator_requests VALUES ('old','camera.batch',?,'{}',?)",
                               ("a" * 64, STAMP))
    connection.exec_driver_sql("INSERT INTO human_visit_events VALUES ('event-1','visit-1','first','FIRST_SEEN',?,'{}')", (STAMP,))
    connection.exec_driver_sql("INSERT INTO human_journal_gaps VALUES ('gap-1',12,'generation-1',?,NULL,'RESTART')", (STAMP,))
    connection.exec_driver_sql(
        "INSERT INTO recording_sessions (id,camera_id,camera_name,source_revision,requested_at,deadline_at,status) "
        "VALUES ('rec',12,'Old door',17,?,?,'STOPPED')", (STAMP, STAMP))
    connection.exec_driver_sql(
        "INSERT INTO recording_connections (id,session_id,directory,source_revision,created_at) "
        "VALUES ('conn','rec','synthetic',17,?)", (STAMP,))
    connection.exec_driver_sql(
        "INSERT INTO recording_segments (id,session_id,connection_id,camera_id,source_revision,storage_key,state) "
        "VALUES ('segment','rec','conn',12,17,'synthetic.mkv','MISSING')")
    connection.exec_driver_sql("INSERT INTO recording_gaps VALUES ('rec-gap','rec',?,NULL,'RESTART')", (STAMP,))



def rejected(engine, table, columns, defaults, **override):
    from sqlalchemy.exc import IntegrityError
    with engine.connect() as connection:
        try:
            insert(connection, table, columns, defaults, **override)
        except IntegrityError:
            return True
        finally:
            connection.rollback()
    return False


def accepted(engine, table, columns, defaults, **override):
    with engine.connect() as connection:
        try:
            insert(connection, table, columns, defaults, **override)
        finally:
            connection.rollback()


def assert_learning_constraints(engine):
    """Identical contract for the frozen DDL and the ORM-created test schema."""
    first, second, third = (f"00000000-0000-4000-8000-00000000000{i}" for i in (1, 2, 3))
    with engine.begin() as connection:
        learning_parents(connection)
        connection.exec_driver_sql(
            "INSERT INTO human_visits (id,camera_id,tracking_generation,track_id,source_revision,stream_id,"
            "started_at,last_seen_at,status,identity_state,last_bbox,max_person_score,image_expires_at) VALUES "
            "('visit-2',12,'g',2,1,'s',?,?,'ACTIVE','UNKNOWN','[1,2,3,4]',0.5,?)", (STAMP, STAMP, STAMP))
        insert(connection, "recognition_feedback", FEEDBACK_COLUMNS, FEEDBACK)
        # Boundary-valid rows: integer crop, no capture time/image, full face pair, complete revoke triple.
        insert(connection, "recognition_feedback", FEEDBACK_COLUMNS, FEEDBACK,
               id=second, crop="[0, 0, 1, 1]", captured_at=None, image_jpeg=None, face_id=5, face_key="c" * 64,
               face_status="ADDED", identity_revision=1, revoked_at="2026-11-11 05:00:00",
               revoked_by="Оператор", revoke_reason="Ошибка")
        insert(connection, "recognition_feedback", FEEDBACK_COLUMNS, FEEDBACK,
               id=third, captured_at="2026-11-11 04:05:06.123000", action="REJECT", source="UPLOAD",
               image_jpeg=b"x" * 262144, face_status="NEGATIVE_ADDED")
        insert(connection, "recognition_examples", EXAMPLE_COLUMNS, EXAMPLE)
        insert(connection, "recognition_examples", EXAMPLE_COLUMNS, EXAMPLE, modality="FACE", polarity="NEGATIVE",
                alignment_id="aligned")
        insert(connection, "human_visit_photo_metadata", METADATA_COLUMNS, METADATA)
    fresh_feedback = {**FEEDBACK, "id": "00000000-0000-4000-8000-0000000000ff"}
    accepted(engine, "recognition_feedback", FEEDBACK_COLUMNS, fresh_feedback)  # control: only overrides fail
    bad_feedback = (
        {"action": "MAYBE"}, {"source": "FILE"}, {"source_sha256": "A" * 64}, {"source_sha256": "a" * 63},
        {"source_sha256": "a" * 64 + "\0suffix"}, {"source_sha256": b"a" * 64},
        {"image_sha256": "b" * 65}, {"image_sha256": "g" * 64}, {"crop": "[0.5, 0.2, 0.5, 0.9]"},
        {"crop": "[0, 0, 1, 2]"}, {"crop": '[0, 0, "1", 1]'}, {"crop": '{"a": 1}'}, {"crop": "[0, 0, 1]"},
        {"crop": "[0.2, 0.6, 0.8, 0.1]"}, {"crop": "[-0.1, 0, 1, 1]"}, {"crop": "not json"}, {"crop": None},
        {"captured_at": "2026-11-11 04:05:06.123456"}, {"captured_at": "2026-11-11T04:05:06"},
        {"captured_at": "not a date"}, {"image_jpeg": b"x" * 262145}, {"image_jpeg": "text"},
        {"actor": "   "}, {"actor": ""}, {"actor": "x" * 101}, {"reason": " "}, {"reason": "x" * 1001},
        {"actor": "\t\r\n"}, {"reason": "Example\0hidden"},
        {"face_id": 5}, {"face_key": "k"}, {"face_id": 0, "face_key": "k"}, {"face_status": "DONE"},
        {"employee_id": 999}, {"visit_id": "missing"}, {"identity_revision": 0}, {"id": "short"},
        {"created_at": None},
        {"revoked_at": "2026-11-11 05:00:00"}, {"revoked_by": "Оператор"}, {"revoke_reason": "Ошибка"},
        {"revoked_at": "2026-11-11 05:00:00", "revoked_by": "Оператор"},
        {"revoked_at": "2026-11-11 05:00:00", "revoked_by": "Оператор", "revoke_reason": " "},
        {"revoked_at": "2026-11-11 05:00:00", "revoked_by": " ", "revoke_reason": "Ошибка"},
    )
    for override in bad_feedback:
        assert rejected(engine, "recognition_feedback", FEEDBACK_COLUMNS, fresh_feedback, **override), \
            f"Invalid feedback accepted: {override}"
    for override in ({"feedback_id": second}, {"feedback_id": third}):
        accepted(engine, "recognition_examples", EXAMPLE_COLUMNS, EXAMPLE, **override)  # controls
    bad_examples = (
        {"embedding": b"\0" * 2047}, {"embedding": b"\0" * 2049}, {"embedding": "x" * 2048},
        {"model_id": "d" * 63}, {"feedback_id": second, "modality": "FACE", "polarity": "POSITIVE",
                                 "alignment_id": "aligned"},
        {"feedback_id": second, "modality": "FACE", "alignment_id": None, "polarity": "NEGATIVE"},
        {"feedback_id": second, "alignment_id": "aligned"}, {"feedback_id": second, "modality": "ARM"},
        {"feedback_id": second, "polarity": "NEUTRAL"},
        {},  # duplicates (feedback_id, modality)
        {"feedback_id": "00000000-0000-4000-8000-0000000000aa"},  # missing feedback FK
    )
    for override in bad_examples:
        assert rejected(engine, "recognition_examples", EXAMPLE_COLUMNS, EXAMPLE, **override), \
            f"Invalid example accepted: {override}"
    second_visit = {**METADATA, "visit_id": "visit-2"}
    accepted(engine, "human_visit_photo_metadata", METADATA_COLUMNS, second_visit)
    for override in ({"sha256": "G" * 64}, {"sha256": "c" * 63}, {"frame_seq": -1}, {"native_width": 0},
                     {"native_height": -5}, {"captured_at": "2026-11-11 04:05:06.123456"},
                     {"frame_seq": 2.5}, {"native_width": "wide"},
                     {"captured_at": None}, {"visit_id": "missing"}, {"visit_id": "visit-1"}):
        assert rejected(engine, "human_visit_photo_metadata", METADATA_COLUMNS, second_visit, **override), \
            f"Invalid metadata accepted: {override}"
    with engine.connect() as connection:
        for statement in ("DELETE FROM human_visits WHERE id='visit-1'", "DELETE FROM employees WHERE id=41",
                          f"DELETE FROM recognition_feedback WHERE id='{first}'"):
            try:
                connection.exec_driver_sql(statement)
            except Exception as exc:
                assert "FOREIGN KEY" in str(exc).upper(), exc
            else:
                raise AssertionError(f"ON DELETE RESTRICT not enforced: {statement}")
            finally:
                connection.rollback()


def assert_runtime_singleton(engine, *, seeded):
    with engine.begin() as connection:
        if not seeded:
            assert connection.exec_driver_sql("SELECT count(*) FROM operator_learning_runtime").scalar_one() == 0, \
                "Only the frozen install may seed the learning runtime"
            connection.exec_driver_sql("INSERT INTO operator_learning_runtime (id) VALUES (1)")
        assert connection.exec_driver_sql("SELECT id,revision FROM operator_learning_runtime").all() == [(1, 0)], \
            "revision must default to 0"
    from sqlalchemy.exc import IntegrityError
    for statement in ("INSERT INTO operator_learning_runtime (id,revision) VALUES (2,0)",
                      "INSERT INTO operator_learning_runtime (id,revision) VALUES (1,0)",
                      "UPDATE operator_learning_runtime SET revision=-1",
                      "UPDATE operator_learning_runtime SET id=2"):
        with engine.connect() as connection:
            try:
                connection.exec_driver_sql(statement)
            except IntegrityError:
                pass
            else:
                raise AssertionError(f"Learning runtime accepted: {statement}")
            finally:
                connection.rollback()


@test
def test_frozen_v8_learning_constraints_reject_malformed_rows():
    with database() as (engine, _root):
        committed_v8(engine, populated=False)
        assert_runtime_singleton(engine, seeded=True)
        assert_learning_constraints(engine)


# These two pre-operator tables were created by the deployed ORM. The v10/v11
# fixtures must not pick up changes from today's metadata.
COMMITTED_BASE_DDL = (
    """CREATE TABLE cameras (
        id INTEGER NOT NULL,
        name VARCHAR(100) NOT NULL,
        nvr_host VARCHAR(255) NOT NULL,
        rtsp_port INTEGER NOT NULL,
        username VARCHAR(100) NOT NULL,
        password VARCHAR(255) NOT NULL,
        channel INTEGER NOT NULL,
        stream_type VARCHAR(10) NOT NULL,
        enabled BOOLEAN NOT NULL,
        created_at DATETIME NOT NULL,
        updated_at DATETIME NOT NULL,
        PRIMARY KEY (id)
    )""",
    """CREATE TABLE employee_faces (
        id INTEGER NOT NULL,
        employee_id INTEGER NOT NULL,
        embedding BLOB NOT NULL,
        thumbnail BLOB,
        created_at DATETIME NOT NULL,
        PRIMARY KEY (id),
        FOREIGN KEY(employee_id) REFERENCES employees (id) ON DELETE CASCADE
    )""",
    "CREATE INDEX ix_employee_faces_employee_id ON employee_faces (employee_id)",
)


def committed_late_operator(engine, version, *, populated=True):
    """Build a released v10/v11 file from pinned DDL, without running startup."""
    tables, triggers = {
        10: (operator_schema.V10_TABLES, operator_schema.V9_TRIGGERS),
        11: (operator_schema.V11_TABLES, operator_schema.V11_TRIGGERS),
    }[version]
    with engine.begin() as connection:
        connection.exec_driver_sql(LEGACY_EMPLOYEE_DDL)
        connection.exec_driver_sql("CREATE INDEX ix_employees_external_id ON employees (external_id)")
        for addition in COMMITTED_V1_ADDITIONS:
            connection.exec_driver_sql(f"ALTER TABLE employees ADD COLUMN {addition}")
        for ddl in (*COMMITTED_BASE_DDL, *tables.values(), *operator_schema.V9_INDEXES.values(),
                    *triggers.values(), *frozen.V4_TABLES.values(), *frozen.V4_INDEXES.values()):
            connection.exec_driver_sql(ddl)
        if version == 11:
            connection.exec_driver_sql(
                "CREATE INDEX ix_presence_segments_employee_last_seen "
                "ON attendance_presence_segments (employee_id, last_seen_at)")
        connection.exec_driver_sql("INSERT INTO operator_schema VALUES (1,?,?)", (version, STAMP))
        connection.exec_driver_sql("INSERT INTO attendance_runtime (id,gallery_revision) VALUES (1,7)")
        if populated:
            populate_late_operator_history(connection)


def populate_late_operator_history(connection):
    connection.exec_driver_sql(
        "INSERT INTO employees (id,name,external_id,active,revision,created_at,updated_at) "
        "VALUES (41,'Existing employee','old-id',1,6,?,?)", (STAMP, STAMP))
    connection.exec_driver_sql(
        "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,"
        "stream_type,enabled,created_at,updated_at) "
        "VALUES (12,'Existing camera','unused',554,'u','p',1,'main',1,?,?)", (STAMP, STAMP))
    connection.exec_driver_sql("INSERT INTO workplaces VALUES (7,'Зал','зал',1)")
    connection.exec_driver_sql("INSERT INTO employee_workplaces VALUES (41,7)")
    connection.exec_driver_sql("INSERT INTO operator_requests VALUES ('old-request','camera.batch',?,'{}',?)",
                               ("a" * 64, STAMP))
    connection.exec_driver_sql("INSERT INTO camera_groups VALUES (8,'Двери',0,?,?,5)", (STAMP, STAMP))
    connection.exec_driver_sql(
        "INSERT INTO camera_profiles (camera_id,workplace_id,group_id,ai_enabled,ai_fps,time_tracking,revision,"
        "source_revision,hidden,continuous_recording,updated_at) VALUES (12,7,8,1,2.5,1,3,17,1,1,?)", (STAMP,))
    connection.exec_driver_sql("INSERT INTO camera_recording_intervals VALUES (12,3,60,120)")
    connection.exec_driver_sql(
        "INSERT INTO employee_faces VALUES (5,41,x'0102',x'03',?)", (STAMP,))
    connection.exec_driver_sql(
        "INSERT INTO face_model_metadata VALUES (5,?,'arcface-5pt-112-v1',?)", ("e" * 64, STAMP))
    connection.exec_driver_sql(
        "INSERT INTO attendance_presence_segments VALUES (19,41,12,?,?,1)", (STAMP, STAMP))
    connection.exec_driver_sql(
        "INSERT INTO human_visits (id,camera_id,tracking_generation,track_id,source_revision,stream_id,"
        "started_at,last_seen_at,ended_at,status,employee_id,identity_state,last_bbox,max_person_score,"
        "snapshot,face_thumbnail,image_expires_at) VALUES ('visit-1',12,'generation-1',3,17,'stream-1',?,?,?,"
        "'CLOSED',41,'FACE_CONFIRMED','[1,2,3,4]',0.9,x'ffd8aa',x'ffd8bb',?)",
        (STAMP, STAMP, STAMP, "2026-12-11 00:00:00"))
    connection.exec_driver_sql(
        "INSERT INTO human_visit_events VALUES ('event-1','visit-1','first','FIRST_SEEN',?,'{}')", (STAMP,))
    connection.exec_driver_sql("INSERT INTO human_journal_gaps VALUES ('gap-1',12,'generation-1',?,NULL,'RESTART')",
                               (STAMP,))
    connection.exec_driver_sql(
        "INSERT INTO recording_sessions (id,camera_id,camera_name,source_revision,requested_at,deadline_at,status) "
        "VALUES ('rec',12,'Existing camera',17,?,?,'STOPPED')", (STAMP, STAMP))
    connection.exec_driver_sql(
        "INSERT INTO recording_connections (id,session_id,directory,source_revision,created_at) "
        "VALUES ('conn','rec','synthetic',17,?)", (STAMP,))
    connection.exec_driver_sql(
        "INSERT INTO recording_segments (id,session_id,connection_id,camera_id,source_revision,storage_key,state) "
        "VALUES ('segment','rec','conn',12,17,'synthetic.mkv','MISSING')")
    connection.exec_driver_sql("INSERT INTO recording_gaps VALUES ('rec-gap','rec',?,?,'RESTART')", (STAMP, STAMP))


@test
def test_current_preflight_refuses_missing_overlap_trigger_and_retired_tables():
    for statement in ("DROP TRIGGER camera_recording_intervals_no_overlap_update",
                      "CREATE TABLE global_events (id INTEGER PRIMARY KEY)",
                      "CREATE TABLE camera_archives (camera_id INTEGER PRIMARY KEY)"):
        with database() as (engine, root):
            schema.initialize_attendance_schema(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql(statement)
            refused_without_mutation(engine)
            assert not (root / "backups").exists()


@test
def test_deployed_catalogs_v1_to_v7_are_still_recognized():
    assert set(range(1, 8)) <= operator_schema.SCHEMAS.keys() & operator_schema.INDEXES.keys()
    assert set(operator_schema.V8_TABLES) - set(operator_schema.V7_TABLES) == V8_TABLES
    assert RETIRED.isdisjoint(operator_schema.V9_TABLES)
    for version in range(1, 8):
        assert not V8_TABLES & set(operator_schema.SCHEMAS[version])


@test
def test_operator_v9_upgrade_preserves_groups_and_persists_identity_after_last_delete():
    with database() as (engine, root):
        with engine.begin() as connection:
            operator_schema.create_legacy_employees(connection)
            for addition in operator_schema.EMPLOYEE_ADDITIONS:
                connection.exec_driver_sql(f"ALTER TABLE employees ADD COLUMN {addition}")
            Base.metadata.tables["cameras"].create(connection)
            for ddl in (*operator_schema.V9_TABLES.values(), *operator_schema.V9_INDEXES.values(),
                        *operator_schema.V9_TRIGGERS.values(),
                        *frozen.V4_TABLES.values(), *frozen.V4_INDEXES.values()):
                connection.exec_driver_sql(ddl)
            connection.exec_driver_sql("INSERT INTO operator_schema VALUES (1,9,?)", (STAMP,))
            connection.exec_driver_sql("INSERT INTO attendance_runtime (id,gallery_revision) VALUES (1,7)")
            connection.exec_driver_sql(
                "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,stream_type,"
                "enabled,created_at,updated_at) VALUES (12,'Door','unused',554,'u','p',1,'main',1,?,?)", (STAMP, STAMP))
            connection.exec_driver_sql("INSERT INTO camera_groups VALUES (7,'Первый',1,?,?,5),(8,'Второй',0,?,?,6)",
                                       (STAMP, STAMP, STAMP, STAMP))
            connection.exec_driver_sql(
                "INSERT INTO camera_profiles (camera_id,group_id,ai_enabled,time_tracking,revision,source_revision,"
                "hidden,continuous_recording,updated_at) VALUES (12,8,1,1,17,3,1,1,?)", (STAMP,))
            connection.exec_driver_sql("INSERT INTO camera_recording_intervals VALUES (12,3,60,120)")
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)
        with closing(sqlite3.connect(next((root / "backups").glob("*.db")))) as backup:
            assert backup.execute("SELECT version FROM operator_schema").fetchone() == (9,)
        with engine.begin() as connection:
            assert connection.exec_driver_sql(
                "SELECT id,sort_order,revision FROM camera_groups ORDER BY id").all() == [(7, 1, 5), (8, 0, 6)]
            assert connection.exec_driver_sql(
                "SELECT camera_id,group_id,revision,source_revision,hidden,continuous_recording FROM camera_profiles"
            ).all() == [(12, 8, 17, 3, 1, 1)]
            assert connection.exec_driver_sql("SELECT * FROM camera_recording_intervals").all() == [(12, 3, 60, 120)]
            assert connection.exec_driver_sql("SELECT gallery_revision FROM attendance_runtime").scalar_one() == 7
            connection.exec_driver_sql("DELETE FROM camera_groups")
            assert connection.exec_driver_sql("SELECT group_id FROM camera_profiles").scalar_one() is None
        engine.dispose()
        schema.initialize_attendance_schema(engine)
        assert len(list((root / "backups").glob("*.db"))) == 1
        with engine.begin() as connection:
            ident = connection.exec_driver_sql("INSERT INTO camera_groups (name,created_at,updated_at)"
                                               " VALUES ('Новая',?,?)", (STAMP, STAMP)).lastrowid
            assert ident == 9


@test
def test_v8_v3_wal_upgrade_preserves_journal_children_and_source_revision():
    with database() as (engine, root):
        committed_v8(engine)
        with engine.connect() as keeper:
            assert keeper.exec_driver_sql("PRAGMA journal_mode=WAL").scalar_one() == "wal"
            keeper.exec_driver_sql("PRAGMA wal_autocheckpoint=0")
            keeper.commit()
            with keeper.begin():
                populate_v8_history(keeper)
            assert (root / "operator.db-wal").stat().st_size > 32
            before, preserved = dump(engine), preserved_state(engine)
            assert all(preserved.values())
            checked = []

            def check_backup(_conn, _cursor, statement, _args, _context, _many):
                if statement == "DROP TABLE recognition_examples":
                    with closing(sqlite3.connect(next((root / "backups").glob("*.db")))) as backup:
                        assert backup.execute("PRAGMA integrity_check").fetchone() == ("ok",)
                        assert tuple(backup.iterdump()) == before
                        assert all(backup.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in RETIRED)
                    checked.append(statement)

            event.listen(engine, "before_cursor_execute", check_backup)
            try:
                schema.initialize_attendance_schema(engine)
            finally:
                event.remove(engine, "before_cursor_execute", check_backup)
            assert checked
            assert_operator_current(engine)
            assert preserved_state(engine) == preserved
            assert not any(table in RETIRED for _, _, table, _ in catalog(engine))
            assert "global_id" not in {column["name"] for column in inspect(engine).get_columns("human_visits")}
            with engine.connect() as connection:
                assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
                assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
                assert connection.exec_driver_sql("SELECT gallery_revision FROM attendance_runtime").scalar_one() == 7
                assert connection.exec_driver_sql(
                    "SELECT camera_id,workplace_id,ai_enabled,ai_fps,time_tracking,revision,source_revision,"
                    "group_id,hidden,continuous_recording FROM camera_profiles ORDER BY camera_id").all() == [
                        (12,7,1,2.5,1,3,17,None,0,0), (13,None,0,None,0,0,1,None,0,0)]
                assert connection.exec_driver_sql("SELECT count(*) FROM camera_groups").scalar_one() == 0
                assert connection.exec_driver_sql("SELECT count(*) FROM camera_recording_intervals").scalar_one() == 0
            after = dump(engine)
            schema.initialize_attendance_schema(engine)
            assert dump(engine) == after and len(list((root / "backups").glob("*.db"))) == 1


@test
def test_v8_v3_failed_backup_and_late_ddl_rollback_preserve_db_and_foreign_keys():
    with database() as (engine, root):
        committed_v8(engine)
        with engine.begin() as connection:
            populate_v8_history(connection)
        before = dump(engine)
        (root / "backups").write_text("not a directory", encoding="utf-8")
        refused_without_mutation(engine)
        (root / "backups").unlink()

        def fail(_conn, _cursor, statement, parameters, _context, _many):
            if statement.startswith("ALTER TABLE ") and statement.endswith(' RENAME TO "human_visits"'):
                raise OperationalError(statement, parameters, RuntimeError("injected table replacement failure"))

        event.listen(engine, "before_cursor_execute", fail)
        try:
            try:
                schema.initialize_attendance_schema(engine)
            except OperationalError as exc:
                assert "injected table replacement failure" in str(exc)
            else:
                raise AssertionError("Migration did not reach the injected failure")
        finally:
            event.remove(engine, "before_cursor_execute", fail)
        assert dump(engine) == before
        with engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
            assert operator_schema.preflight(connection) == 8 and schema._preflight(connection) == 3
        with closing(sqlite3.connect(next((root / "backups").glob("*.db")))) as backup:
            assert tuple(backup.iterdump()) == before
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)


@test
def test_group_name_uniqueness_and_schedule_constraints_are_enforced_in_sqlite():
    from sqlalchemy.exc import IntegrityError

    with database() as (engine, _root):
        schema.initialize_attendance_schema(engine)
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,"
                "stream_type,enabled,created_at,updated_at) VALUES (12,'Test','unused',554,'x','x',1,'main',1,?,?)",
                (STAMP, STAMP))
            connection.exec_driver_sql(
                "INSERT INTO camera_groups (id,name,created_at,updated_at) VALUES (4,'Въезд Ё',?,?)", (STAMP, STAMP))
            connection.exec_driver_sql(
                "INSERT INTO camera_profiles (camera_id,group_id,ai_enabled,time_tracking,revision,updated_at) "
                "VALUES (12,4,1,0,0,?)", (STAMP,))
            connection.exec_driver_sql("INSERT INTO camera_recording_intervals VALUES (12,0,60,120),(12,0,120,1440)")
            for sql, args in (
                ("INSERT INTO camera_groups (name,created_at,updated_at) VALUES ('вЪЕЗД ё',?,?)", (STAMP, STAMP)),
                ("INSERT INTO camera_recording_intervals VALUES (12,0,119,122)", ()),
                ("INSERT INTO camera_recording_intervals VALUES (12,7,0,60)", ()),
                ("INSERT INTO camera_recording_intervals VALUES (12,2,1380,60)", ()),
                ("UPDATE camera_recording_intervals SET start_minute=119 WHERE end_minute=1440", ()),
            ):
                try:
                    connection.exec_driver_sql(sql, args)
                except IntegrityError:
                    pass
                else:
                    raise AssertionError(sql)
            connection.exec_driver_sql("DELETE FROM camera_groups WHERE id=4")
            assert connection.exec_driver_sql("SELECT group_id FROM camera_profiles").scalar_one() is None
            connection.exec_driver_sql("DELETE FROM cameras WHERE id=12")
            assert connection.exec_driver_sql("SELECT count(*) FROM camera_recording_intervals").scalar_one() == 0


@test
def test_conflicting_global_table_is_not_treated_as_legacy_data():
    for name in ("global_events", "GLOBAL_EVENTS", "global_observations", "global_persons"):
        with database() as (engine, root):
            with engine.begin() as connection:
                connection.exec_driver_sql(f"CREATE TABLE {name} (message TEXT NOT NULL)")
                connection.exec_driver_sql(f"INSERT INTO {name} VALUES ('Third-party event')")
            refused_without_mutation(engine)
            assert not (root / "backups").exists()
    with database() as (engine, root):
        legacy(engine)
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TRIGGER third_party_global_event AFTER INSERT ON global_events BEGIN SELECT 1; END")
        refused_without_mutation(engine)
        assert not (root / "backups").exists()


@test
def test_unsupported_version_pairings_are_refused_without_backup_or_ddl():
    for attendance in (0, 1, 2):
        with database() as (engine, root):
            committed_v8(engine, populated=False)
            with engine.begin() as connection:
                for table in frozen.V3_TABLES:
                    connection.exec_driver_sql(f"DROP TABLE {table}")
                if attendance:
                    tables, indexes = frozen.SCHEMAS[attendance]
                    for ddl in (*tables.values(), *indexes.values(), schema._ROLE_TRIGGER):
                        connection.exec_driver_sql(ddl)
                    connection.exec_driver_sql("INSERT INTO attendance_runtime (id,schema_version) VALUES (1,?)",
                                               (attendance,))
            refused_without_mutation(engine)
            assert not (root / "backups").exists()


@test
def test_missing_legacy_camera_revision_with_newer_history_is_refused():
    for history_table in ("human_visits", "recording_sessions", "recording_connections", "recording_segments",
                          "camera_scenes"):
        with database() as (engine, root):
            committed_v8(engine)
            with engine.begin() as connection:
                populate_v8_history(connection)
                for table in ("human_visits", "camera_scenes", "recording_sessions", "recording_connections",
                              "recording_segments"):
                    connection.exec_driver_sql(f"UPDATE {table} SET source_revision=?", (17 if table == history_table else 1,))
                connection.exec_driver_sql("DELETE FROM attendance_cameras WHERE camera_id=12")
            refused_without_mutation(engine)
            assert not (root / "backups").exists()


@test
def test_restart_with_a_missing_source_profile_fails_closed():
    with database() as (engine, root):
        legacy(engine)
        schema.initialize_attendance_schema(engine)
        with engine.begin() as connection:
            connection.exec_driver_sql("DELETE FROM camera_profiles WHERE camera_id=12")
        refused_without_mutation(engine)
        assert len(list((root / "backups").glob("*.db"))) == 1


@test
def test_operator_v10_identity_migration_backs_up_and_rolls_back_without_touching_history():
    with database() as (engine, root):
        committed_late_operator(engine, 10)
        before = dump(engine)
        backups = set((root / "backups").glob("*.db"))
        failure_seen = []

        def fail_after_backfill(_conn, _cursor, statement, _args, _context, _many):
            if statement.startswith("CREATE TRIGGER operator_camera_incarnation_after_insert"):
                failure_seen.append(statement)
                raise RuntimeError("test: abort after backfill")

        event.listen(engine, "before_cursor_execute", fail_after_backfill)
        try:
            try:
                schema.initialize_attendance_schema(engine)
            except RuntimeError as exc:
                assert str(exc) == "test: abort after backfill"
            else:
                raise AssertionError("Migration committed despite the injected failure")
        finally:
            event.remove(engine, "before_cursor_execute", fail_after_backfill)
        assert failure_seen and dump(engine) == before
        saved = set((root / "backups").glob("*.db")) - backups
        assert len(saved) == 1
        with closing(sqlite3.connect(saved.pop())) as backup:
            register_sqlite_collations(backup)
            assert backup.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert tuple(backup.iterdump()) == before
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)
        with engine.connect() as connection:
            assert connection.exec_driver_sql(
                "SELECT sql FROM sqlite_master WHERE name='ix_presence_segments_employee_last_seen'").scalar_one() == (
                "CREATE INDEX ix_presence_segments_employee_last_seen "
                "ON attendance_presence_segments (employee_id, last_seen_at)")
            plan = " ".join(row[3] for row in connection.exec_driver_sql(
                "EXPLAIN QUERY PLAN SELECT employee_id, last_seen_at FROM attendance_presence_segments "
                "WHERE employee_id=? AND last_seen_at>=? ORDER BY last_seen_at DESC", (1, STAMP)))
            assert "ix_presence_segments_employee_last_seen" in plan and "USE TEMP B-TREE" not in plan
        with engine.connect() as connection:
            tokens = connection.exec_driver_sql("SELECT camera_id, incarnation FROM operator_camera_incarnations").all()
            assert len(tokens) == 1 and tokens[0][0] == 12 and len(tokens[0][1]) == 32
        engine.dispose()
        schema.initialize_attendance_schema(engine)
        with engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT camera_id, incarnation FROM operator_camera_incarnations").all() == tokens
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1


@test
def test_presence_last_seen_index_is_exact_and_a_missing_or_altered_copy_fails_closed():
    with database() as (engine, _root):
        legacy(engine)
        schema.initialize_attendance_schema(engine)
        for statements in (
            ("DROP INDEX ix_presence_segments_employee_last_seen",),
            ("DROP INDEX ix_presence_segments_employee_last_seen",
             "CREATE INDEX ix_presence_segments_employee_last_seen ON attendance_presence_segments (last_seen_at)"),
            ("DROP INDEX ix_presence_segments_employee_last_seen",
             "CREATE INDEX ix_presence_segments_employee_last_seen ON attendance_presence_segments "
             "(employee_id, last_seen_at) WHERE face_seen = 1"),
        ):
            with engine.begin() as connection:
                for statement in statements:
                    connection.exec_driver_sql(statement)
            refused_without_mutation(engine)
            with engine.begin() as connection:
                connection.exec_driver_sql("DROP INDEX IF EXISTS ix_presence_segments_employee_last_seen")
                connection.exec_driver_sql(
                    "CREATE INDEX ix_presence_segments_employee_last_seen "
                    "ON attendance_presence_segments (employee_id, last_seen_at)")
        schema.initialize_attendance_schema(engine)
        assert_operator_current(engine)


@test
def test_camera_incarnation_survives_reuse_of_id_and_timestamp_even_when_foreign_keys_are_off():
    with database() as (engine, _root):
        legacy(engine)
        schema.initialize_attendance_schema(engine)
        with engine.begin() as connection:
            old, created = connection.exec_driver_sql(
                "SELECT incarnation, created_at FROM cameras JOIN operator_camera_incarnations ON camera_id = id "
                "WHERE id=12").one()
            connection.exec_driver_sql("DELETE FROM camera_profiles WHERE camera_id=12")
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            connection.exec_driver_sql("DELETE FROM cameras WHERE id=12")
            assert connection.exec_driver_sql("SELECT count(*) FROM operator_camera_incarnations").scalar_one() == 0
            connection.exec_driver_sql(
                "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,stream_type,enabled,"
                "created_at,updated_at) VALUES (12,'Same','unused',554,'u','p',1,'main',1,?,?)", (created, created))
            first = connection.exec_driver_sql("SELECT incarnation FROM operator_camera_incarnations WHERE camera_id=12").scalar_one()
        assert first != old and len(first) == 32
        with engine.connect() as connection:
            raw = connection.connection.driver_connection
            raw.execute("PRAGMA foreign_keys=OFF")
            connection.exec_driver_sql("DELETE FROM cameras WHERE id=12")
            assert connection.exec_driver_sql("SELECT incarnation FROM operator_camera_incarnations").scalar_one() == first
            connection.exec_driver_sql(
                "INSERT INTO cameras (id,name,nvr_host,rtsp_port,username,password,channel,stream_type,enabled,"
                "created_at,updated_at) VALUES (12,'Again','unused',554,'u','p',1,'main',1,?,?)", (created, created))
            second = connection.exec_driver_sql("SELECT incarnation FROM operator_camera_incarnations").scalar_one()
            connection.commit()
            raw.execute("PRAGMA foreign_keys=ON")
        assert second not in (old, first)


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
