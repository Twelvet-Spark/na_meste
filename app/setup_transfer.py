"""Versioned, authenticated setup transfer; never SQL, pickle, archives or video."""
import base64
import binascii
import json
import os
from datetime import datetime
from typing import Annotated, Literal

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.rtsp.dahua import normalize_host

MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_BODY_BYTES = MAX_FILE_BYTES + 16 * 1024
HEADER = b"NMSETUP\x00\x01"
OVERHEAD = 8 + 1 + 16 + 12 + 16
ID = Annotated[int, Field(strict=True, ge=1, le=2**53-1)]
Port = Annotated[int, Field(strict=True, ge=1, le=65535)]
FaceModelID = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")]
ALIGNMENT_ID = "arcface-5pt-112-v1"
TRANSFER_VERSION = 8
# Logical projection shared by v7 and v8; not the installation schema version.
TRANSFER_OPERATOR_SCHEMA_VERSION = 9
MAX_RECORDING_INTERVALS = 100000
MAX_STANDARD_FACES_PER_EMPLOYEE = 15
MAX_CAMERA_FACES_PER_EMPLOYEE = 5


class TransferError(Exception):
    def __init__(self, code: str, status_code: int = 422):
        self.code, self.status_code = code, status_code
        super().__init__(code)


class CameraReferenceRepairRequired(TransferError):
    def __init__(self, employee_id: int, face_id: int):
        super().__init__("TRANSFER_CAMERA_REFERENCE_REPAIR_REQUIRED", 409)
        self.employee_id = str(employee_id)
        self.face_id = str(face_id)


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True)


def _date(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or not 1 <= parsed.year <= 9998:
        raise ValueError("invalid date")
    return value


class DatedRecord(Record):
    created_at: str
    _dates = field_validator("created_at")(_date)


class CameraRecord(DatedRecord):
    id: ID
    name: str = Field(min_length=1, max_length=100)
    nvr_host: str = Field(min_length=1, max_length=255)
    rtsp_port: Port
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(max_length=255, repr=False)
    channel: int = Field(ge=1, le=64)
    stream_type: Literal["main", "sub"]
    enabled: bool
    updated_at: str
    _updated = field_validator("updated_at")(_date)

    @field_validator("nvr_host")
    @classmethod
    def host(cls, value):
        normalize_host(value)  # Validate, never silently rewrite the stored address.
        return value


class WorkplaceRecord(Record):
    id: ID
    name: str = Field(min_length=1, max_length=150)
    active: bool

    @field_validator("name")
    @classmethod
    def name_value(cls, value):
        if value != " ".join(value.split()):
            raise ValueError("invalid workplace name")
        return value


class EmployeeRecord(DatedRecord):
    id: ID
    name: str = Field(min_length=1, max_length=150)
    first_name: str | None = Field(max_length=74)
    last_name: str | None = Field(max_length=74)
    external_id: str | None = Field(max_length=64)
    active: bool
    updated_at: str
    _updated = field_validator("updated_at")(_date)


class LegacyFaceRecord(DatedRecord):
    id: ID
    employee_id: ID
    embedding: str = Field(repr=False, min_length=2732, max_length=2732)
    thumbnail: str | None = Field(repr=False, max_length=1398104)

    @field_validator("embedding")
    @classmethod
    def embedding_value(cls, value):
        raw = decode_binary(value)
        if len(raw) != 2048:
            raise ValueError("invalid embedding")
        # Shape/encoding is a wire constraint; validity in the destination vector
        # space is decided during preparation, never inferred from legacy bytes.
        return value

    @field_validator("thumbnail")
    @classmethod
    def thumbnail_value(cls, value):
        if value is None:
            return None
        raw = decode_binary(value)
        if len(raw) > 1024*1024:
            raise ValueError("image too large")
        # Unusable legacy thumbnails are retained as bounded opaque bytes. Only the
        # shared aligned-JPEG preparation helper may turn them into usable samples.
        return value


class FaceRecord(LegacyFaceRecord):
    face_model_id: FaceModelID | None
    alignment_id: str | None = Field(min_length=1, max_length=40)

    @model_validator(mode="after")
    def provenance(self):
        if (self.face_model_id is None) != (self.alignment_id is None):
            raise ValueError("incomplete provenance")
        return self


class CameraOriginRecord(DatedRecord):
    origin_key: str = Field(min_length=36, max_length=36,
                            pattern=r"^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$")
    camera_name: str | None = Field(min_length=1, max_length=100)


class FaceRecordV8(FaceRecord):
    camera_origin: CameraOriginRecord | None = None

    @model_validator(mode="after")
    def camera_provenance(self):
        if self.camera_origin is not None and self.face_model_id is None:
            raise ValueError("camera reference requires model provenance")
        return self


class CameraGroupRecord(DatedRecord):
    id: ID
    name: str = Field(min_length=1, max_length=80)
    sort_order: int = Field(ge=-(2**63), le=2**63-1)
    updated_at: str
    _updated = field_validator("updated_at")(_date)

    @field_validator("name")
    @classmethod
    def group_name(cls, value):
        if "\0" in value or not value.strip(" \t\n\v\f\r"):
            raise ValueError("invalid camera group name")
        return value


class RecordingIntervalRecord(Record):
    camera_id: ID
    weekday: int = Field(ge=0, le=6)
    start_minute: int = Field(ge=0, lt=1440)
    end_minute: int = Field(gt=0, le=1440)

    @model_validator(mode="after")
    def ordered_minutes(self):
        if self.end_minute <= self.start_minute:
            raise ValueError("recording interval must end after it starts on the same day")
        return self


class _ProfileRecord(Record):
    camera_id: ID
    workplace_id: ID | None
    ai_enabled: bool
    ai_fps: float | None = Field(gt=0, le=30)


class LegacyCameraProfileRecord(_ProfileRecord):
    """Version 3 profile: time tracking did not exist yet; the zone is ignored."""
    zone: object = None


class _TrackingProfileRecord(_ProfileRecord):
    time_tracking: bool

    @model_validator(mode="after")
    def tracking_needs_ai(self):
        if self.time_tracking and not self.ai_enabled:
            raise ValueError("time tracking requires AI")
        return self


class LegacyTrackingProfileRecord(_TrackingProfileRecord):
    zone: object = None


class CameraProfileRecord(_TrackingProfileRecord):
    group_id: ID | None
    hidden: bool
    continuous_recording: bool


class AssignmentRecord(Record):
    employee_id: ID
    workplace_id: ID


class TransferCounts(Record):
    cameras: int
    workplaces: int
    employees: int
    faces: int
    assignments: int
    camera_groups: int
    recording_intervals: int
    profiles: int


class _SetupRecords(Record):
    exported_at: str
    embedding_encoding: Literal["float32-le-512"]
    cameras: list[CameraRecord] = Field(max_length=10000)
    workplaces: list[WorkplaceRecord] = Field(max_length=10000)
    employees: list[EmployeeRecord] = Field(max_length=10000)
    faces: list[LegacyFaceRecord] = Field(max_length=150000, repr=False)
    assignments: list[AssignmentRecord] = Field(max_length=100000)
    _export_date = field_validator("exported_at")(_date)

    @model_validator(mode="after")
    def references(self):
        def unique(rows, key):
            ids = [getattr(r, key) for r in rows]
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate identifier")
            return set(ids)
        cameras = unique(self.cameras, "id")
        employees = unique(self.employees, "id")
        workplaces = unique(self.workplaces, "id")
        unique(self.faces, "id")
        profiles = getattr(self, "profiles", [])
        if not unique(profiles, "camera_id") <= cameras:
            raise ValueError("missing camera")
        if any(r.workplace_id is not None and r.workplace_id not in workplaces for r in profiles):
            raise ValueError("missing workplace")
        if any(r.employee_id not in employees for r in self.faces):
            raise ValueError("missing employee")
        links = {(r.employee_id, r.workplace_id) for r in self.assignments}
        if len(links) != len(self.assignments) or any(e not in employees or w not in workplaces for e, w in links):
            raise ValueError("invalid assignment")
        if len({r.name.casefold() for r in self.workplaces}) != len(self.workplaces):
            raise ValueError("duplicate workplace")
        return self

    def counts(self) -> TransferCounts:
        return TransferCounts(**{key: len(getattr(self, key, [])) for key in TransferCounts.model_fields})


class _LegacySetupRecords(_SetupRecords):
    attendance_schema_version: Literal[1]
    # These sections are accepted in authenticated old files but their records
    # are neither interpreted nor written to the new database.
    archives: list[object] = Field(default_factory=list, max_length=10000)
    calibrations: list[object] = Field(default_factory=list, max_length=10000)
    scenes: list[object] = Field(default_factory=list, max_length=10000)


class LegacySetupDocument(_LegacySetupRecords):
    """Authenticated v1 data only; its package name never selects a runtime model."""
    transfer_version: Literal[1]
    operator_schema_version: Literal[3]
    embedding_model: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class SetupDocumentV2(_LegacySetupRecords):
    transfer_version: Literal[2]
    operator_schema_version: Literal[4]
    face_model_id: FaceModelID
    faces: list[FaceRecord] = Field(max_length=150000, repr=False)


class SetupDocumentV3(_LegacySetupRecords):
    """Authenticated v3 data: profiles without time tracking."""
    transfer_version: Literal[3]
    attendance_schema_version: Literal[2]
    operator_schema_version: Literal[5]
    face_model_id: FaceModelID
    faces: list[FaceRecord] = Field(max_length=150000, repr=False)
    profiles: list[LegacyCameraProfileRecord] = Field(max_length=10000)


class SetupDocumentV4(_LegacySetupRecords):
    transfer_version: Literal[4]
    attendance_schema_version: Literal[3]
    operator_schema_version: Literal[6]
    face_model_id: FaceModelID
    faces: list[FaceRecord] = Field(max_length=150000, repr=False)
    profiles: list[LegacyTrackingProfileRecord] = Field(max_length=10000)


class SetupDocumentV5(SetupDocumentV4):
    transfer_version: Literal[5]
    operator_schema_version: Literal[7]


class SetupDocumentV6(SetupDocumentV5):
    transfer_version: Literal[6]
    operator_schema_version: Literal[8]


class _ScheduledSetupRecords(_SetupRecords):
    attendance_schema_version: Literal[4]
    operator_schema_version: Literal[9]
    face_model_id: FaceModelID
    faces: list[FaceRecord] = Field(max_length=150000, repr=False)
    profiles: list[CameraProfileRecord] = Field(max_length=10000)
    camera_groups: list[CameraGroupRecord] = Field(max_length=10000)
    recording_intervals: list[RecordingIntervalRecord] = Field(max_length=MAX_RECORDING_INTERVALS)

    @model_validator(mode="after")
    def recording_settings(self):
        groups = {row.id for row in self.camera_groups}
        if len(groups) != len(self.camera_groups) or len({r.name.casefold() for r in self.camera_groups}) != len(groups):
            raise ValueError("duplicate camera group")
        if any(row.group_id is not None and row.group_id not in groups for row in self.profiles):
            raise ValueError("missing camera group")
        profiles = {row.camera_id for row in self.profiles}
        last_day, last_end = None, 0
        for row in sorted(self.recording_intervals, key=lambda r: (r.camera_id, r.weekday, r.start_minute)):
            day = row.camera_id, row.weekday
            if row.camera_id not in profiles or (day == last_day and row.start_minute < last_end):
                raise ValueError("missing camera profile or overlapping recording intervals")
            last_day, last_end = day, row.end_minute
        return self


class SetupDocumentV7(_ScheduledSetupRecords):
    transfer_version: Literal[7]


class SetupDocument(_ScheduledSetupRecords):
    transfer_version: Literal[8]
    faces: list[FaceRecordV8] = Field(max_length=150000, repr=False)

    @model_validator(mode="after")
    def face_origin_limits(self):
        standard_counts, camera_counts, origin_keys = {}, {}, set()
        for face in self.faces:
            origin = face.camera_origin
            if origin is None:
                counts, maximum = standard_counts, MAX_STANDARD_FACES_PER_EMPLOYEE
            else:
                if origin.origin_key in origin_keys:
                    raise ValueError("duplicate camera origin")
                origin_keys.add(origin.origin_key)
                counts, maximum = camera_counts, MAX_CAMERA_FACES_PER_EMPLOYEE
            count = counts.get(face.employee_id, 0) + 1
            if count > maximum:
                raise ValueError("too many faces from one enrollment path")
            counts[face.employee_id] = count
        return self


TransferDocument = (SetupDocument | SetupDocumentV7 | SetupDocumentV6 | SetupDocumentV5 | SetupDocumentV4
                    | SetupDocumentV3 | SetupDocumentV2 | LegacySetupDocument)


def decode_binary(value: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("invalid binary data") from None


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _bounded_json(payload: bytes):
    if len(payload) > MAX_FILE_BYTES - OVERHEAD:
        raise TransferError("TRANSFER_TOO_LARGE", 413)
    # Bound containers BEFORE json.loads builds Python objects. A byte limit alone
    # permits millions of tiny dicts. This scanner only budgets; json.loads remains
    # the syntax/UTF-8 authority, including escapes and duplicate keys.
    limits = {"cameras": 10000, "archives": 10000, "calibrations": 10000,
              "workplaces": 10000, "employees": 10000, "faces": 150000,
              "assignments": 100000, "scenes": 10000, "profiles": 10000, "camera_groups": 10000,
              "recording_intervals": MAX_RECORDING_INTERVALS}
    stack = []  # kind, item/member count, awaiting array item, maximum
    quoted = escaped = False
    start = 0
    root_key = None
    nodes = 0
    for index, char in enumerate(payload):
        if quoted:
            if escaped:
                escaped = False
            elif char == 92:
                escaped = True
            elif char == 34:
                quoted = False
                if len(stack) == 1 and stack[0][0] == 123:
                    token = payload[start:index+1]
                    root_key = token if len(token) <= 128 else None
            continue
        if char in (9, 10, 13, 32):
            continue
        if stack and stack[-1][0] == 91 and stack[-1][2] and char != 93:
            stack[-1][1] += 1
            stack[-1][2] = False
            if stack[-1][1] > stack[-1][3]:
                raise TransferError("TRANSFER_TOO_LARGE", 413)
        if char == 34:
            quoted, start = True, index
        elif char in (91, 123):
            maximum = 150000
            if char == 91 and len(stack) == 1 and root_key is not None:
                maximum = limits.get(json.loads(root_key), maximum)
            stack.append([char, 0, char == 91, maximum])
            nodes += 1
            if len(stack) > 16:
                raise TransferError("TRANSFER_INVALID")
        elif char in (93, 125):
            if stack:
                stack.pop()
        elif char == 44:
            nodes += 1
            if stack and stack[-1][0] == 91:
                stack[-1][2] = True
        elif char == 58 and stack and stack[-1][0] == 123:
            stack[-1][1] += 1
            if stack[-1][1] > 32:
                raise TransferError("TRANSFER_INVALID")
        if nodes > 2_000_000:
            raise TransferError("TRANSFER_TOO_LARGE", 413)
    return json.loads(payload, object_pairs_hook=_unique_keys,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))


def validate_document(payload: bytes, *, expected_face_model_id: str | None = None) -> TransferDocument:
    try:
        raw = _bounded_json(payload)
        if not isinstance(raw, dict):
            raise TransferError("TRANSFER_INVALID")
        version = raw.get("transfer_version")
        schemas = {1: (3, 1), 2: (4, 1), 3: (5, 2), 4: (6, 3), 5: (7, 3),
                   6: (8, 3), 7: (TRANSFER_OPERATOR_SCHEMA_VERSION, 4),
                   8: (TRANSFER_OPERATOR_SCHEMA_VERSION, 4)}.get(version) if type(version) is int else None
        if schemas is None or any(type(raw.get(k)) is not type(v) or raw.get(k) != v for k, v in (
            ("operator_schema_version", schemas[0]), ("attendance_schema_version", schemas[1]),
            ("embedding_encoding", "float32-le-512"))):
            raise TransferError("TRANSFER_INCOMPATIBLE")
        model = {1: LegacySetupDocument, 2: SetupDocumentV2, 3: SetupDocumentV3,
                 4: SetupDocumentV4, 5: SetupDocumentV5, 6: SetupDocumentV6,
                 7: SetupDocumentV7, 8: SetupDocument}[version]
        result = model.model_validate(raw)
        if version >= 2 and expected_face_model_id is not None:
            if result.face_model_id != expected_face_model_id or any(
                face.face_model_id is not None and (
                    face.face_model_id != expected_face_model_id or face.alignment_id != ALIGNMENT_ID
                ) for face in result.faces
            ):
                raise TransferError("TRANSFER_MODEL_MISMATCH")
        return result
    except TransferError:
        raise
    except (ValueError, TypeError, ValidationError, RecursionError, OverflowError):
        raise TransferError("TRANSFER_INVALID") from None


def _key(password: str, salt: bytes) -> bytes:
    raw = password.encode("utf-8")
    if not 12 <= len(raw) <= 1024:
        raise TransferError("TRANSFER_PASSWORD_INVALID")
    return Scrypt(salt=salt, length=32, n=32768, r=8, p=1).derive(raw)


def encode_transfer(document: TransferDocument, password: str) -> bytes:
    # iterencode avoids constructing an over-limit serialized string before checking.
    output = bytearray()
    for chunk in json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(document.model_dump()):
        encoded = chunk.encode("utf-8")
        if len(output) + len(encoded) > MAX_FILE_BYTES - OVERHEAD:
            raise TransferError("TRANSFER_TOO_LARGE", 413)
        output.extend(encoded)
    # Models may have been constructed unsafely by a caller; the export must still validate.
    validate_document(output)
    salt, nonce = os.urandom(16), os.urandom(12)
    header = HEADER + salt + nonce
    return header + AESGCM(_key(password, salt)).encrypt(nonce, bytes(output), header)


def decode_transfer(blob: bytes, password: str, *, expected_face_model_id: str | None = None) -> TransferDocument:
    if len(blob) > MAX_FILE_BYTES:
        raise TransferError("TRANSFER_TOO_LARGE", 413)
    if len(blob) < OVERHEAD or blob[:8] != HEADER[:8]:
        raise TransferError("TRANSFER_INVALID")
    if blob[8] != 1:
        raise TransferError("TRANSFER_INCOMPATIBLE")
    try:
        plaintext = AESGCM(_key(password, blob[9:25])).decrypt(blob[25:37], blob[37:], blob[:37])
    except InvalidTag:
        raise TransferError("TRANSFER_PASSWORD_OR_FILE_INVALID") from None
    return validate_document(plaintext, expected_face_model_id=expected_face_model_id)
