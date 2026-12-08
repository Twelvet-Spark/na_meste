"""Build immutable, paired reports from the pilot's frozen gallery and stopped windows."""
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.face_recognition import is_normalized_embedding, stored_embedding
from app.database.database import immediate_session, read_snapshot
from app.database.models import (
    AttendanceRuntime, Employee, EmployeeFace as Face, FaceCollectionGroup as Group,
    FaceCollectionOrigin as Origin, FaceCollectionPilot as Pilot, FaceCollectionReferenceCrop as ReferenceCrop,
    FaceCollectionReport as Report, FaceCollectionReportFace as ReportFace, FaceCollectionReportInput as ReportInput,
    FaceCollectionRequest, FaceCollectionSample as Sample, FaceCollectionSession as Window,
    FaceCollectionSessionCamera as Camera, FaceCollectionTrack as Track, FaceModelMetadata as Metadata,
)
from app.services.face_collection import FaceCollection, FaceCollectionError, _iso
from app.services.face_evaluation_scores import EvaluationAttempt, THRESHOLDS, score_paired
from app.services.face_material import InvalidMaterial, MaterialUnavailable, _InvalidObject, _crop_digest

_OPERATION = "CREATE_EVALUATION_REPORT"
_EXCLUSIONS = ("unlabeled_or_skipped", "reference_overlap", "duplicate_evaluation",
               "conflicting_labels", "damaged_or_incompatible", "employee_outside")
_TRACK = (Track.camera_incarnation, Track.source_revision, Track.stream_id, Track.tracking_generation, Track.track_id)
_PUBLIC_METADATA = ("model_id", "alignment_id", "min_margin", "capture_policy", "g0_revision", "gallery_revision",
                    "periods", "camera_names")


@dataclass(slots=True)
class _Inputs:
    manifest: dict
    cameras: dict
    samples: list
    owners: set[int]
    reference_crops: set[str]
    g0: list
    additions: list
    faces: list


def _digest(value) -> str:
    return sha256(json.dumps(value, default=_iso, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _conflict(code: str, message: str) -> FaceCollectionError:
    return FaceCollectionError(code, message, 409)


def _baseline_changed() -> FaceCollectionError:
    return _conflict("BASELINE_CHANGED", "Исходные эталоны или состав активных сотрудников изменились. "
                     "Сравнение с исходной галереей невозможно.")


def _inputs_changed() -> FaceCollectionError:
    return _conflict("REPORT_INPUTS_CHANGED", "Данные проверки изменились во время расчёта. Повторите расчёт.")


def _storage_unavailable() -> FaceCollectionError:
    return FaceCollectionError("REPORT_MATERIAL_UNAVAILABLE", "Хранилище материалов проверки недоступно.", 503)


def _receipt(db: Session, request_id: str, digest: str) -> str | None:
    receipt = db.get(FaceCollectionRequest, request_id)
    if receipt is None:
        return None
    if receipt.operation != _OPERATION or receipt.payload_sha256 != digest:
        raise _conflict("REQUEST_CONFLICT", "Этот запрос уже использован с другими данными.")
    return receipt.result["report_id"]


def _periods(db: Session, pilot_id: str, now: datetime) -> dict:
    windows = db.execute(select(Window.id, Window.role, Window.start_utc, Window.end_utc, Window.stopped_at,
                                Window.state).where(Window.pilot_id == pilot_id)
                         .order_by(Window.start_utc, Window.id))
    periods, ends_by_role = {}, {}
    for row in windows:
        if row.state == "ACTIVE" or row.stopped_at is None or min(row.end_utc, row.stopped_at) > now:
            raise _conflict("PILOT_NOT_STOPPED", "Завершите все сеансы пилота перед расчётом отчёта.")
        end = min(row.end_utc, row.stopped_at)
        other = "REFERENCE" if row.role == "EVALUATION" else "EVALUATION"
        if end > row.start_utc and ends_by_role.get(other, datetime.min) > row.start_utc:
            raise _conflict("PILOT_WINDOW_CONFLICT", "Окна сбора эталонов и проверки пересекаются.")
        if end > row.start_utc:
            ends_by_role[row.role] = max(ends_by_role.get(row.role, end), end)
        periods[row.id] = {"session_id": row.id, "role": row.role, "start_utc": _iso(row.start_utc),
                           "end_utc": _iso(end)}
    if {period["role"] for period in periods.values()} != {"REFERENCE", "EVALUATION"}:
        raise _conflict("PILOT_WINDOWS_REQUIRED", "Нужны отдельные завершённые сеансы эталонов и проверки.")
    return periods


def _gallery(db: Session, pilot: Pilot, *, vectors: bool):
    # Only baseline IDs and this pilot's accepted additions can enter the comparison.
    stmt = (select(Face.id, Face.employee_id, Face.embedding, Face.thumbnail, Metadata.model_id, Metadata.alignment_id,
                   Origin.employee_id.label("origin_owner"), Origin.origin_key, Origin.source_sample_id,
                   Origin.source_track_id, Origin.crop_sha256, *_TRACK)
            .select_from(Face).outerjoin(Metadata, Metadata.face_id == Face.id)
            .outerjoin(Origin, Origin.face_id == Face.id).outerjoin(Track, Track.id == Origin.source_track_id))
    expected = {face["face_id"]: (face["employee_id"], face["embedding_sha256"]) for face in pilot.g0_faces}
    owners = {owner["employee_id"] for owner in pilot.active_owners}
    g0, additions, memberships, provenance = [], [], [], []
    reference_tracks, reference_crops = set(), set()

    def record(row, baseline):
        blob = row.embedding
        digest = sha256(blob).hexdigest() if isinstance(blob, bytes) else None
        compatible = (row.model_id, row.alignment_id) == (pilot.model_id, pilot.alignment_id)
        vector = stored_embedding(blob) if vectors and compatible else None
        if baseline:
            if (not compatible or (row.employee_id, digest) != expected.pop(row.id)
                    or (vectors and vector is None)):
                raise _baseline_changed()
            memberships.append(("G0", row.id, digest))
            if vectors:
                g0.append((row.employee_id, vector))
            if row.thumbnail is not None:
                try:
                    # Imported camera faces have no local crop digest; compatible
                    # ordinary aligned thumbnails can also duplicate holdout pixels.
                    crop_hash = _crop_digest(row.thumbnail).hex()
                except InvalidMaterial:
                    pass
                else:
                    reference_crops.add(crop_hash)
                    provenance.append((row.id, crop_hash))
        else:
            if (not compatible or digest is None or row.employee_id not in owners or row.employee_id != row.origin_owner
                    or not (row.source_sample_id and row.source_track_id and row.crop_sha256)
                    or (vectors and vector is None)):
                raise _conflict("PILOT_REFERENCE_CHANGED", "Принятый эталон пилота повреждён или несовместим.")
            if vectors:
                additions.append((row.employee_id, vector))
        memberships.append(("G1", row.id, digest))
        if row.origin_key is not None:
            provenance.append((row.id, row.origin_key, row.source_sample_id, row.source_track_id, row.crop_sha256))
            if row.source_track_id is not None:
                reference_tracks.add(tuple(row[-len(_TRACK):]))
            if row.crop_sha256 is not None:
                reference_crops.add(row.crop_sha256)

    baseline_ids = sorted(expected)
    for offset in range(0, len(baseline_ids), 512):
        for row in db.execute(stmt.where(Face.id.in_(baseline_ids[offset:offset + 512])).order_by(Face.id)):
            record(row, baseline=True)
    if expected:
        raise _baseline_changed()
    baseline_ids = set(baseline_ids)
    for row in db.execute(stmt.where(Origin.pilot_id == pilot.id).order_by(Face.id)):
        if row.id not in baseline_ids:
            record(row, baseline=False)
    return g0, additions, memberships, provenance, reference_tracks, reference_crops


def _read_inputs(db: Session, pilot_id: str, now: datetime, *, vectors: bool = False) -> _Inputs:
    pilot = db.get(Pilot, pilot_id)
    if pilot is None:
        raise FaceCollectionError("PILOT_NOT_FOUND", "Пилот не найден.", 404)
    periods = _periods(db, pilot_id, now)
    owners = [{"employee_id": employee_id, "created_at": _iso(created_at)} for employee_id, created_at in db.execute(
        select(Employee.id, Employee.created_at).where(Employee.active.is_(True)).order_by(Employee.id))]
    if owners != pilot.active_owners:
        raise _baseline_changed()

    g0, additions, faces, provenance, reference_tracks, reference_crops = _gallery(db, pilot, vectors=vectors)
    reference_tracks.update(tuple(row) for row in db.execute(select(*_TRACK).where(
        Track.pilot_id == pilot_id, Track.reference_seen.is_(True))))
    reference_crops.update(db.scalars(select(ReferenceCrop.crop_sha256).where(ReferenceCrop.pilot_id == pilot_id)))

    cameras = db.execute(select(Camera.session_id, Camera.camera_id, Camera.camera_name, Camera.incarnation,
                                Camera.source_revision, Camera.released_at, Window.start_utc,
                                Window.end_utc, Window.stopped_at)
                         .join(Window, Window.id == Camera.session_id)
                         .where(Window.pilot_id == pilot_id, Window.role == "EVALUATION")
                         .order_by(Window.start_utc, Camera.session_id, Camera.camera_id)).all()
    samples = db.execute(select(Sample.id, Sample.label_revision, Sample.decision, Sample.labeled_employee_id,
                                Sample.model_id, Sample.alignment_id, Sample.gallery_revision, Sample.expires_at,
                                Sample.captured_at, Sample.crop_sha256, Sample.material_key, Sample.material_bytes,
                                Sample.promoted, Group.session_id, Group.camera_id, Group.track_key_id, *_TRACK)
                         .select_from(Sample).join(Group, Group.id == Sample.group_id).join(Window, Window.id == Group.session_id)
                         .join(Track, Track.id == Group.track_key_id)
                         .where(Window.pilot_id == pilot_id, Window.role == "EVALUATION")
                         .order_by(Sample.captured_at, Group.camera_id, Sample.seq, Sample.id)).all()
    reference_crops.update(sample.crop_sha256 for sample in samples
                           if tuple(sample[-len(_TRACK):]) in reference_tracks)
    manifest = {"model_id": pilot.model_id, "alignment_id": pilot.alignment_id, "min_margin": pilot.min_margin,
                "capture_policy": pilot.capture_policy, "g0_revision": pilot.g0_revision,
                "gallery_revision": db.scalar(select(AttendanceRuntime.gallery_revision).where(AttendanceRuntime.id == 1)),
                "periods": list(periods.values()), "camera_names": {row.incarnation: row.camera_name for row in cameras},
                "thresholds": list(THRESHOLDS)}
    # Live publication revision is informational: unrelated live faces are not part of G0/G1.
    manifest["scope_sha256"] = _digest((manifest["periods"], [tuple(row) for row in cameras], owners, faces, provenance,
                                        sorted(reference_tracks), sorted(reference_crops),
                                        [(tuple(row), row.expires_at <= now) for row in samples]))
    return _Inputs(manifest, {(row.session_id, row.camera_id): row for row in cameras}, samples,
                   {row["employee_id"] for row in owners}, reference_crops, g0, additions, faces)


def _require_storage(collection: FaceCollection) -> None:
    try:
        collection.material.require_available()
    except MaterialUnavailable as exc:
        raise _storage_unavailable() from exc


def _material(collection: FaceCollection, sample):
    try:
        return collection.material.read(sample.material_key, expected_bytes=sample.material_bytes)
    except (InvalidMaterial, _InvalidObject):
        return None
    except MaterialUnavailable as exc:
        raise _storage_unavailable() from exc


def _material_hash(material) -> list[str] | None:
    return [sha256(material.jpeg).hexdigest(), sha256(material.vector).hexdigest()] if material is not None else None


def _same_material(collection: FaceCollection, sources, hashes: dict) -> bool:
    return all(_material_hash(_material(collection, sample)) == hashes[sample.id]
               for sample in sources if sample.id in hashes)


def _conflicting_crops(samples) -> set[str]:
    labels, conflicts = {}, set()
    for sample in samples:
        if sample.decision in ("EMPLOYEE", "NON_EMPLOYEE"):
            digest = sample.crop_sha256
            if labels.setdefault(digest, sample.labeled_employee_id) != sample.labeled_employee_id:
                conflicts.add(digest)
    return conflicts


def _prepare(collection: FaceCollection, inputs: _Inputs, now: datetime):
    seen_crops, attempts, material_hashes, exclusions = set(), [], {}, {}
    reproducible = True
    selected = []
    manifest = inputs.manifest
    conflicting_crops = _conflicting_crops(inputs.samples)
    for sample in inputs.samples:
        slot = inputs.cameras[(sample.session_id, sample.camera_id)]
        track = tuple(sample[-len(_TRACK):])
        cutoff = min(slot.end_utc, slot.stopped_at, slot.released_at or slot.stopped_at)
        employee_id = sample.labeled_employee_id
        if sample.expires_at <= now:
            reproducible = False
        if sample.promoted or sample.crop_sha256 in inputs.reference_crops:
            reason = "reference_overlap"
        elif sample.crop_sha256 in conflicting_crops:
            reason = "conflicting_labels"
        elif sample.decision in ("UNLABELED", "SKIPPED"):
            reason = "unlabeled_or_skipped"
        elif (sample.expires_at <= now or not slot.start_utc <= sample.captured_at < cutoff
              or track[:2] != (slot.incarnation, slot.source_revision)
              or (sample.model_id, sample.alignment_id, sample.gallery_revision)
              != (manifest["model_id"], manifest["alignment_id"], manifest["g0_revision"])):
            reason = "damaged_or_incompatible"
        elif sample.decision == "EMPLOYEE" and employee_id not in inputs.owners:
            reason = "employee_outside"
        else:
            material = _material(collection, sample)
            material_hashes[sample.id] = _material_hash(material)
            try:
                usable = (material is not None and is_normalized_embedding(material.vector)
                          and _crop_digest(material.jpeg).hex() == sample.crop_sha256)
            except InvalidMaterial:
                usable = False
            if not usable:
                reason = "damaged_or_incompatible"
                reproducible = False
            elif sample.crop_sha256 in seen_crops:
                reason = "duplicate_evaluation"
            else:
                reason = None
                seen_crops.add(sample.crop_sha256)
                attempts.append(EvaluationAttempt(slot.incarnation, sample.track_key_id, employee_id, material.vector))
        if reason is not None:
            exclusions.setdefault(slot.incarnation, Counter())[reason] += 1
        selected.append((sample.id, sample.label_revision, reason))
    manifest["samples"] = selected
    manifest["materials"] = material_hashes
    return attempts, exclusions, reproducible


def _include_exclusions(aggregate: dict, exclusions: dict) -> None:
    site = Counter()
    for camera_id, scope in aggregate["cameras"].items():
        counts = exclusions.get(camera_id, {})
        scope["exclusions"] = {key: counts.get(key, 0) for key in _EXCLUSIONS}
        site.update(counts)
    aggregate["site"]["exclusions"] = {key: site[key] for key in _EXCLUSIONS}


def _view(report: Report, *, current: bool, reproducible: bool) -> dict:
    return {"id": report.id, "pilot_id": report.pilot_id, "created_at": _iso(report.created_at),
            "is_current": current, "reproducible": reproducible, "input_sha256": report.input_sha256,
            "aggregate": report.aggregates, **{key: report.input_manifest[key] for key in _PUBLIC_METADATA}}


def create_report(collection: FaceCollection, request_id: str, pilot_id: str) -> dict:
    digest = _digest(pilot_id)

    def snapshot(db):
        prior = _receipt(db, request_id, digest)
        return prior, None if prior else _read_inputs(db, pilot_id, now, vectors=True)

    now = collection.clock()
    prior, inputs = read_snapshot(collection.engine, snapshot)
    if prior is not None:
        return get_report(collection, prior)
    _require_storage(collection)
    attempts, exclusions, reproducible = _prepare(collection, inputs, now)
    aggregate = score_paired(inputs.g0, inputs.additions, attempts, min_margin=inputs.manifest["min_margin"],
                             camera_ids=inputs.manifest["camera_names"])
    _include_exclusions(aggregate, exclusions)
    manifest = inputs.manifest
    input_sha256 = _digest({key: value for key, value in manifest.items() if key != "gallery_revision"})

    # File reads finish before SQLite is touched again; the writer lock is held only
    # for the digest of database-side inputs and the inserts below.
    if not _same_material(collection, inputs.samples, manifest["materials"]):
        raise _inputs_changed()
    with immediate_session(collection.engine) as db:
        prior = _receipt(db, request_id, digest)
        if prior is None:
            return _persist(db, collection, request_id, digest, pilot_id, inputs, input_sha256, aggregate,
                            reproducible)
    return get_report(collection, prior)


def _persist(db: Session, collection: FaceCollection, request_id: str, digest: str, pilot_id: str,
             inputs: _Inputs, input_sha256: str, aggregate: dict, reproducible: bool) -> dict:
    created_at = collection.clock()
    try:
        fresh = _read_inputs(db, pilot_id, created_at)
    except FaceCollectionError as exc:
        raise _inputs_changed() from exc
    if fresh.manifest["scope_sha256"] != inputs.manifest["scope_sha256"]:
        raise _inputs_changed()
    report = Report(id=str(uuid4()), pilot_id=pilot_id, created_at=created_at, input_sha256=input_sha256,
                    input_manifest=inputs.manifest, aggregates=aggregate, is_current=True,
                    reproducible=reproducible)
    db.add(report)
    db.flush()
    db.add_all(ReportInput(report_id=report.id, sample_id=sample.id, label_revision=sample.label_revision)
               for sample in inputs.samples)
    db.add_all(ReportFace(report_id=report.id, gallery=gallery, face_id=face_id, embedding_sha256=face_hash)
               for gallery, face_id, face_hash in inputs.faces)
    db.add(FaceCollectionRequest(id=request_id, operation=_OPERATION, payload_sha256=digest,
                                 result={"report_id": report.id}, created_at=created_at))
    db.flush()
    return _view(report, current=True, reproducible=reproducible)


def _report_sources(db: Session, report_id: str, now: datetime):
    report = db.get(Report, report_id)
    if report is None:
        raise FaceCollectionError("REPORT_NOT_FOUND", "Отчёт не найден.", 404)
    current = report.is_current
    if current:
        try:
            current = (_read_inputs(db, report.pilot_id, now).manifest["scope_sha256"]
                       == report.input_manifest["scope_sha256"])
        except FaceCollectionError:
            current = False
    sources = ()
    if (current or report.reproducible) and report.input_manifest["samples"]:
        sources = db.execute(select(Sample.id, Sample.expires_at, Sample.material_key, Sample.material_bytes)
                             .select_from(Sample).join(ReportInput, ReportInput.sample_id == Sample.id)
                             .where(ReportInput.report_id == report.id)).all()
    return report, current, sources


def get_report(collection: FaceCollection, report_id: str) -> dict:
    now = collection.clock()
    report, current, sources = read_snapshot(collection.engine, lambda db: _report_sources(db, report_id, now))
    manifest = report.input_manifest
    reproducible = report.reproducible
    if current or reproducible:
        try:
            unchanged = (len(sources) == len(manifest["samples"])
                         and _same_material(collection, sources, manifest["materials"]))
        except FaceCollectionError as exc:
            if exc.code != "REPORT_MATERIAL_UNAVAILABLE":
                raise
            # A storage outage must not hide the immutable historical numbers.
            unchanged = False
        current = current and unchanged
        reproducible = reproducible and unchanged and all(source.expires_at > now for source in sources)
    return _view(report, current=current, reproducible=reproducible)


def list_reports(collection: FaceCollection, pilot_id: str | None = None) -> list[dict]:
    stmt = select(Report.id, Report.pilot_id, Report.created_at).order_by(Report.created_at.desc(), Report.id.desc())
    if pilot_id is not None:
        stmt = stmt.where(Report.pilot_id == pilot_id)
    return read_snapshot(collection.engine, lambda db: [
        {"id": row.id, "pilot_id": row.pilot_id, "created_at": _iso(row.created_at)} for row in db.execute(stmt)
    ])
