"""Promote confirmed camera crops without inference and revoke by durable provenance."""
import json
import logging
from hashlib import sha256
from math import isfinite
from uuid import uuid4

import numpy as np
from fastapi import HTTPException
from sqlalchemy import func, select

from app.ai.face_detector import ALIGNMENT_ID
from app.ai.face_recognition import is_normalized_embedding
from app.database.database import immediate_session, read_snapshot
from app.database.models import (
    Employee, EmployeeFace, FaceCollectionGroup as Group, FaceCollectionOrigin as Origin,
    FaceCollectionPilot as Pilot, FaceCollectionRequest, FaceCollectionSample as Sample,
    FaceCollectionSession as CaptureSession,
)
from app.services import employee_service as employees
from app.services.face_collection import FaceCollectionError
from app.services.face_material import InvalidMaterial, MaterialUnavailable, _crop_digest
from app.time_utils import utcnow

logger = logging.getLogger(__name__)
_PROMOTE = "PROMOTE_SAMPLE"
_REVOKE = "REVOKE_CAMERA_FACE"


def _conflict(code, message):
    return FaceCollectionError(code, message, 409)


def _unavailable():
    return _conflict("SAMPLE_UNAVAILABLE", "Образец больше недоступен или повреждён. Обновите группу.")


def _disabled():
    return FaceCollectionError("FACE_COLLECTION_UNAVAILABLE", "Материалы сбора лиц недоступны.", 503)


def _fingerprint(*values):
    return sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def _receipt(db, request_id, operation, digest):
    row = db.get(FaceCollectionRequest, request_id)
    if row is None:
        return None
    if row.operation != operation or row.payload_sha256 != digest:
        raise _conflict("REQUEST_CONFLICT", "Этот запрос уже использован с другими данными.")
    return row.result


def _check_employee(employee, expected_revision, *, require_active=False):
    if employee is None or (require_active and not employee.active):
        raise _conflict("EMPLOYEE_UNAVAILABLE", "Сотрудник изменился или больше недоступен.")
    if employee.revision != expected_revision:
        raise _conflict("EMPLOYEE_REVISION_CONFLICT", "Карточка сотрудника изменилась. Обновите её и повторите действие.")


def _target(db, sample_id, label_revision, employee_revision, now):
    row = db.execute(
        select(Sample, Employee, Group.track_key_id, CaptureSession.pilot_id, CaptureSession.role, Pilot.capture_policy)
        .select_from(Sample)
        .join(Group, Group.id == Sample.group_id)
        .join(CaptureSession, CaptureSession.id == Group.session_id)
        .join(Pilot, Pilot.id == CaptureSession.pilot_id)
        .outerjoin(Employee, Employee.id == Sample.labeled_employee_id)
        .where(Sample.id == sample_id, Sample.expires_at > now)
    ).one_or_none()
    if row is None:
        raise _unavailable()
    sample, employee, track_id, pilot_id, role, policy = row
    if sample.label_revision != label_revision:
        raise _conflict("LABEL_REVISION_CONFLICT", "Метка образца изменилась. Обновите группу.")
    if role != "REFERENCE":
        raise _conflict("SAMPLE_NOT_REFERENCE", "В проверочном сеансе можно сохранить метку, но не эталон.")
    if sample.decision != "EMPLOYEE":
        raise _conflict("SAMPLE_NOT_EMPLOYEE", "Сначала сохраните метку «Это сотрудник» для образца.")
    if sample.promoted:
        raise _conflict("SAMPLE_ALREADY_PROMOTED", "Образец уже добавлен в эталоны сотрудника.")
    _check_employee(employee, employee_revision, require_active=True)
    min_size = max(48, policy["min_face_size"])
    if (min(sample.native_width, sample.native_height) < min_size
            or not (isfinite(sample.det_score) and sample.det_score >= policy["min_det_score"])
            or not (isfinite(sample.sharpness) and sample.sharpness >= policy["min_blur"])):
        raise _conflict("CAMERA_REFERENCE_QUALITY",
                        f"Качество образца не соответствует условиям съёмки эталона (не менее {min_size} px).")
    return sample, employee, track_id, pilot_id


def _binding(sample, employee, track_id, pilot_id):
    return (sample.material_key, sample.material_bytes, sample.crop_sha256, sample.model_id,
            sample.alignment_id, track_id, pilot_id, employee.id, employee.created_at)


def _prepare(collection, sample, employee, track_id, pilot_id):
    try:
        material = collection.material.read(sample.material_key, expected_bytes=sample.material_bytes)
        if _crop_digest(material.jpeg).hex() != sample.crop_sha256 or not is_normalized_embedding(material.vector):
            raise _unavailable()
    except (InvalidMaterial, MaterialUnavailable) as exc:
        raise _unavailable() from exc
    prepared = employees.PreparedFace("Камерный образец", material.vector.astype(np.float32, copy=False).tobytes(),
                                      material.jpeg, sample.model_id, sample.alignment_id)
    return _binding(sample, employee, track_id, pilot_id), prepared


def _published(db, runtime, result):
    # The mutation is durable before this runs. Only the publication status may change on replay.
    store = getattr(runtime, "embedding_store", None)
    published = False
    if store is not None:
        try:
            if not store.has_snapshot or store.revision < result["gallery_revision"]:
                employees.refresh_gallery(db, store)
            published = store.has_snapshot and store.revision >= result["gallery_revision"]
        except Exception:
            logger.warning("Committed camera reference change has not been published to the live gallery")
    return {**result, "published": published}


def _republish(db, runtime, result):
    try:
        with employees.enrollment_slot(getattr(runtime, "enrollment_lock", None)):
            return _published(db, runtime, result)
    except HTTPException:
        # The durable receipt still answers the request if a hot model swap owns the lease.
        return {**result, "published": False}


def _mutate(db, runtime, request_id, operation, digest, change):
    with employees.enrollment_slot(getattr(runtime, "enrollment_lock", None)):
        with immediate_session(db.get_bind().engine, publish=True) as writer:
            result = _receipt(writer, request_id, operation, digest)
            if result is None:
                employee, origin = change(writer)
                employee.revision += 1
                employee.updated_at = utcnow()
                employees.advance_gallery(writer)
                result = {"committed": True, "employee_id": employee.id, "employee_revision": employee.revision,
                          "gallery_revision": employees.gallery_revision(writer), "face_id": origin.face_id,
                          "sample_id": origin.source_sample_id, "owner_token": origin.origin_key}
                writer.add(FaceCollectionRequest(id=request_id, operation=operation, payload_sha256=digest,
                                                 result=result))
        return _published(db, runtime, result)


def _prior(db, request_id, operation, digest):
    try:
        return _receipt(db, request_id, operation, digest)
    finally:
        db.rollback()


def promote(db, runtime, sample_id, request_id, expected_label_revision, expected_employee_revision):
    digest = _fingerprint(sample_id, expected_label_revision, expected_employee_revision)
    prior = _prior(db, request_id, _PROMOTE, digest)
    if prior is not None:
        return _republish(db, runtime, prior)

    collection = getattr(runtime, "face_collection", None)
    if collection is None or not collection.config.face_collection_enabled:
        raise _disabled()
    try:
        # Lease the private material during disk I/O, without holding SQLite's writer lock or the model lease.
        with collection.storage_guard():
            target = read_snapshot(collection.engine, lambda snapshot: _target(
                snapshot, sample_id, expected_label_revision, expected_employee_revision, collection.clock()))
            binding, prepared = _prepare(collection, *target)
    except FaceCollectionError:
        # An identical concurrent command can commit between the initial receipt read and preparation.
        prior = _prior(db, request_id, _PROMOTE, digest)
        if prior is not None:
            return _republish(db, runtime, prior)
        raise

    def change(writer):
        if getattr(runtime, "face_collection", None) is not collection or not collection.config.face_collection_enabled:
            raise _disabled()
        sample, employee, track_id, pilot_id = _target(writer, sample_id, expected_label_revision,
                                                      expected_employee_revision, collection.clock())
        if binding != _binding(sample, employee, track_id, pilot_id):
            raise _unavailable()
        # The shared enrollment lock pins this state through transaction admission, commit and publication.
        model_id, engine = getattr(runtime, "face_model_id", None), getattr(runtime, "face_engine", None)
        if (engine is None or model_id is None or engine.model_id != model_id or sample.model_id != model_id
                or engine.alignment_id != ALIGNMENT_ID or sample.alignment_id != ALIGNMENT_ID):
            raise _conflict("FACE_MODEL_CONFLICT", "Модель или выравнивание изменились. Нужен новый камерный образец.")
        limit = collection.config.face_collection_camera_reference_limit
        count = writer.scalar(select(func.count(Origin.face_id)).where(Origin.employee_id == employee.id))
        if count >= limit:
            raise _conflict("CAMERA_REFERENCE_LIMIT", f"У сотрудника уже {count} камерных эталонов (лимит {limit}). "
                            "Сначала явно удалите один из них.")
        if employees.prepared_face_errors(writer, employee.id, [prepared], model_id):
            raise _conflict("CAMERA_REFERENCE_IDENTITY_CONFLICT", "Лицо совпадает с другим активным сотрудником.")
        face, = employees.insert_prepared_faces(writer, employee.id, [prepared])
        origin = Origin(face_id=face.id, employee_id=employee.id, origin_key=str(uuid4()), pilot_id=pilot_id,
                        source_sample_id=sample.id, source_track_id=track_id, crop_sha256=sample.crop_sha256,
                        camera_name=sample.camera_name, created_at=face.created_at)
        writer.add(origin)  # The origin trigger marks the sample promoted even if capture is now stopped.
        return employee, origin

    return _mutate(db, runtime, request_id, _PROMOTE, digest, change)


def revoke(db, runtime, employee_id, face_id, request_id, expected_employee_revision, owner_token):
    digest = _fingerprint(employee_id, face_id, expected_employee_revision, owner_token)
    prior = _prior(db, request_id, _REVOKE, digest)
    if prior is not None:
        return _republish(db, runtime, prior)

    def change(writer):
        employee = writer.get(Employee, employee_id)
        _check_employee(employee, expected_employee_revision)
        origin = writer.get(Origin, face_id)
        face = writer.get(EmployeeFace, face_id)
        if (origin is None or face is None or origin.employee_id != employee_id or face.employee_id != employee_id
                or origin.origin_key != owner_token):
            raise _conflict("FACE_OWNER_CONFLICT", "Камерный эталон изменился или не принадлежит сотруднику.")
        writer.delete(origin)
        writer.flush()  # The origin trigger releases the label, and its FK protects the face until this delete.
        writer.delete(face)
        return employee, origin

    return _mutate(db, runtime, request_id, _REVOKE, digest, change)
