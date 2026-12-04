"""Versioned SQLite attendance installation with frozen predecessor checks.

Preflight never repairs a partial/unknown installation. Explicit BEGIN IMMEDIATE
makes SQLite DDL and the committed version marker one indivisible transaction.
"""
import logging
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from sqlalchemy import Engine

from app.config import BASE_DIR
from app.database.database import Base, register_sqlite_collations
from app.database import attendance_schema_frozen as frozen, face_collection_schema
from app.database import models  # register all original and attendance tables
from app.time_utils import utcnow

logger = logging.getLogger("app.database.attendance")
BACKUP_DIR = BASE_DIR / "data" / "backups"
SCHEMA_VERSION = 4
_KNOWN_TABLES = frozenset(frozen.V1_TABLES) | frozenset(frozen.V3_TABLES) | {"work_sessions"}
# Committed pairs from the released installers. Operator 0 with attendance 1
# predates the first operator schema; 0/0 may be empty or pre-attendance.
_ATTENDANCE_BY_OPERATOR = {
    0: {0, 1}, 1: {1}, 2: {1}, 3: {1}, 4: {1},
    5: {2}, 6: {3}, 7: {3}, 8: {3}, 9: {4}, 10: {4}, 11: {4}, 12: {4},
}
# Plain (employee, last sighting) index for bounded "who is present now" lookups. It is
# not part of frozen attendance v4; operator v11 requires it and installs it in the same
# backed-up transaction, while this module tolerates it only with exactly this definition.
PRESENCE_LAST_SEEN_INDEX = "ix_presence_segments_employee_last_seen"
PRESENCE_LAST_SEEN_DDL = (f"CREATE INDEX {PRESENCE_LAST_SEEN_INDEX} "
                          "ON attendance_presence_segments (employee_id, last_seen_at)")
_ROLE_TRIGGER = """CREATE TRIGGER attendance_camera_role_retained
BEFORE UPDATE OF role ON attendance_cameras
WHEN OLD.role IS NOT NULL AND NEW.role IS NULL
BEGIN
    SELECT RAISE(ABORT, 'Assigned attendance camera role cannot be erased');
END"""


def _refuse(detail: str) -> RuntimeError:
    return RuntimeError(f"Attendance schema refused: {detail}. Restore a pre-attendance backup or repair the installation explicitly.")


def _sql_key(sql: str) -> tuple[str, ...]:
    # Pin generated DDL while ignoring only whitespace between SQL tokens.
    # Quoted literals/identifiers retain their exact spelling and delimiters:
    # 'ENTRY' differs from 'entry', and "enabled = 1" is not enabled = 1.
    # Keeping words separate also avoids equating NOT NULL with NOTNULL.
    return tuple(re.findall(
        r"""'(?:''|[^'])*'|"(?:[^"]|"")*"|`(?:[^`]|``)*`|\[[^\]]*\]|[A-Za-z_]\w*|\d+|[^\s]""",
        sql.strip().removesuffix(";"),
    ))


def _catalog(connection) -> dict[str, tuple[str, str | None, str]]:
    rows = connection.exec_driver_sql(
        "SELECT name, type, sql, tbl_name FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"
    ).all()
    return {name: (kind, sql, table) for name, kind, sql, table in rows}


def _preflight(connection) -> int:
    """Return 0 when absent, else the version of a complete, recognized installation."""
    catalog = _catalog(connection)
    attendance_objects = {
        name for name, (_kind, _sql, table) in catalog.items()
        if name.startswith("attendance_") or name == "work_sessions" or table in _KNOWN_TABLES
    }
    if not attendance_objects:
        return 0
    if "attendance_runtime" not in catalog:
        raise _refuse("partial attendance schema without a committed version")
    try:
        versions = connection.exec_driver_sql(
            "SELECT id, schema_version FROM attendance_runtime"
        ).all()
    except Exception as exc:
        raise _refuse("missing or unreadable committed version") from exc
    if len(versions) != 1 or versions[0][0] != 1 or versions[0][1] not in frozen.SCHEMAS:
        raise _refuse(f"unknown or uncommitted version {versions!r}")
    version = versions[0][1]

    tables, indexes = frozen.SCHEMAS[version]
    expected_objects = set(tables) | set(indexes)
    for name, expected in {**tables, **indexes}.items():
        stored = catalog.get(name)
        kind = "index" if name in indexes else "table"
        if stored is None or stored[0] != kind or _sql_key(stored[1] or "") != _sql_key(expected):
            raise _refuse(f"{kind} {name} differs from version {version}"
                          + (" (columns/constraints/foreign keys)" if kind == "table" else ""))
    if version < 4:
        expected_objects.add("attendance_camera_role_retained")
        trigger = catalog.get("attendance_camera_role_retained")
        if trigger is None or trigger[0] != "trigger" or _sql_key(trigger[1] or "") != _sql_key(_ROLE_TRIGGER):
            raise _refuse(f"assigned-camera role protection differs from version {version}")
    optional = catalog.get(PRESENCE_LAST_SEEN_INDEX)
    if optional is not None:
        if (optional[0] != "index" or optional[2] != "attendance_presence_segments"
                or _sql_key(optional[1] or "") != _sql_key(PRESENCE_LAST_SEEN_DDL)):
            raise _refuse(f"index {PRESENCE_LAST_SEEN_INDEX} differs from its canonical definition")
        expected_objects.add(PRESENCE_LAST_SEEN_INDEX)
    if attendance_objects != expected_objects:
        raise _refuse(f"unexpected attendance schema objects {sorted(attendance_objects - expected_objects)!r}")
    return version


def _ensure_presence_last_seen_index(connection) -> None:
    if connection.exec_driver_sql("SELECT 1 FROM sqlite_master WHERE type='index' AND name=?",
                                  (PRESENCE_LAST_SEEN_INDEX,)).first() is None:
        connection.exec_driver_sql(PRESENCE_LAST_SEEN_DDL)


def _has_rows(connection) -> bool:
    tables = [name for name, (kind, _sql, _table) in _catalog(connection).items() if kind == "table"]
    for name in tables:
        quoted = '"' + name.replace('"', '""') + '"'
        if connection.exec_driver_sql(f"SELECT 1 FROM {quoted} LIMIT 1").first() is not None:
            return True
    return False


def _install_attendance(connection, installed: int) -> None:
    gallery_revision = 0
    if installed:
        gallery_revision = connection.exec_driver_sql(
            "SELECT gallery_revision FROM attendance_runtime WHERE id=1").scalar_one()
        for table in reversed(frozen.SCHEMAS[installed][0]):
            if table != "attendance_presence_segments":
                connection.exec_driver_sql(f"DROP TABLE {table}")
    if installed < 3:
        connection.exec_driver_sql(frozen.V4_TABLES["attendance_presence_segments"])
        for ddl in frozen.V4_INDEXES.values():
            connection.exec_driver_sql(ddl)
    connection.exec_driver_sql(frozen.V4_TABLES["attendance_runtime"])
    connection.exec_driver_sql("INSERT INTO attendance_runtime (id, gallery_revision) VALUES (1, ?)",
                               (gallery_revision,))
    connection.exec_driver_sql("DROP TABLE IF EXISTS presence_sessions")


def _backup(connection) -> Path:
    """Back up through an independent read connection under the writer lock.

    A RESERVED SQLite lock permits readers but excludes other writers. Using a
    separate source avoids sqlite3.backup waiting on its own write transaction.
    """
    main_file = next((row[2] for row in connection.exec_driver_sql("PRAGMA database_list") if row[1] == "main"), "")
    if not main_file:
        raise _refuse("a populated legacy database must be file-backed for backup")
    backup_path = None
    created = False
    try:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        backup_path = BACKUP_DIR / f"pre-attendance-{utcnow().strftime('%Y%m%dT%H%M%S%fZ')}.db"
        # Never overwrite an existing backup, even on a timestamp collision.
        with backup_path.open("xb"):
            created = True
        source_uri = Path(main_file).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(source_uri, uri=True, timeout=30)) as source:
            with closing(sqlite3.connect(backup_path, timeout=30)) as target:
                register_sqlite_collations(target)
                source.backup(target)
                if target.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                    raise RuntimeError("backup integrity check failed")
    except Exception as exc:
        if created and backup_path is not None:
            backup_path.unlink(missing_ok=True)
        raise RuntimeError("Pre-attendance backup failed; no schema changes were made") from exc
    logger.info("Legacy database backup created: %s", backup_path)
    return backup_path


def _require_foreign_keys(connection, table=None):
    pragma = "PRAGMA main.foreign_key_check"
    if table is not None:
        pragma += f'("{table}")'
    violation = connection.exec_driver_sql(pragma).first()
    if violation is not None:
        raise _refuse(f"foreign key violation in {violation[0]} referencing {violation[2]}")


def initialize_attendance_schema(engine: Engine) -> None:
    """Validate both schemas before installing either on one backed-up transaction."""
    if engine.dialect.name != "sqlite":
        raise RuntimeError("Attendance startup requires SQLite; other database dialects are unsupported")
    from app.database import operator_schema
    with engine.connect() as connection:
        raw = connection.connection.driver_connection
        foreign_keys = raw.execute("PRAGMA foreign_keys").fetchone()[0]
        # DROP TABLE on a rebuilt parent must not cascade into retained children.
        # SQLite requires the change before BEGIN; check all references before commit.
        raw.execute("PRAGMA foreign_keys=OFF")
        try:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            attendance = _preflight(connection)
            operator_installed = operator_schema.preflight(connection)
            if attendance not in _ATTENDANCE_BY_OPERATOR[operator_installed]:
                raise _refuse(f"inconsistent attendance/operator versions ({attendance}/{operator_installed})")
            if attendance == SCHEMA_VERSION and operator_installed == operator_schema.VERSION:
                # Check live gallery/collection references without scanning old visit,
                # recording and attendance histories on every restart.
                for table in ("employee_faces", "face_model_metadata", *face_collection_schema.TABLES):
                    _require_foreign_keys(connection, table)
                connection.commit()
                return
            if operator_installed == 11:
                _require_foreign_keys(connection)
            operator_schema.check_legacy_source_revisions(connection, operator_installed)
            if _has_rows(connection):
                _backup(connection)
            existing = _catalog(connection)
            if "employees" not in existing:
                operator_schema.create_legacy_employees(connection)
            excluded = operator_schema.TABLES | frozen.V4_TABLES.keys() | {"employees"}
            for table in Base.metadata.sorted_tables:
                if table.name not in excluded and table.name not in existing:
                    table.create(connection)
            operator_schema.install(connection, operator_installed, attendance_installed=bool(attendance))
            if attendance != SCHEMA_VERSION:
                _install_attendance(connection, attendance)
            _ensure_presence_last_seen_index(connection)
            if (_preflight(connection) != SCHEMA_VERSION
                    or operator_schema.preflight(connection) != operator_schema.VERSION):
                raise _refuse("installation did not reach the current versions")
            _require_foreign_keys(connection)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            raw.execute(f"PRAGMA foreign_keys={foreign_keys}")
