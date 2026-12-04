"""Immutable pilot inputs, captured in the caller's SQLite snapshot."""
from datetime import timezone
from hashlib import sha256

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.face_detector import ALIGNMENT_ID
from app.ai.face_recognition import stored_embedding
from app.database.models import AttendanceRuntime, Employee, EmployeeFace, FaceModelMetadata


def _capture_policy(values: dict) -> dict:
    return {
        "version": 1,
        "min_face_size": max(48, values["live_face_min_size"]),
        # Match the live detector and blur quality filters in RecognitionService.
        "min_det_score": .8,
        "min_blur": 20.,
        "weak_threshold": .65,
        "live_threshold": values["min_recognition_confidence"],
        "top_n": values["face_collection_top_n"],
        "min_confirmations": values["min_confirmations"],
        "retry_interval": values["face_recognition_retry_interval"],
        "face_window": values["live_face_window"],
        "recheck_interval": values["live_face_recheck_interval"],
    }


def capture_policy(config) -> dict:
    """Describe effective collection and live evidence settings, not their defaults."""
    return _capture_policy(vars(config))


def snapshot(db: Session, model_id: str, config) -> dict:
    """Read pilot columns inside the supplied explicit transaction; never store vectors twice."""
    # SettingsService publishes all effective fields by replacing this mapping.
    values = vars(config)
    policy, min_margin = _capture_policy(values), values["live_face_margin"]
    revision = db.execute(select(AttendanceRuntime.gallery_revision).where(AttendanceRuntime.id == 1)).scalar_one()
    owners = [
        {"employee_id": employee_id, "created_at": created_at.replace(tzinfo=timezone.utc).isoformat()}
        for employee_id, created_at in db.execute(
            select(Employee.id, Employee.created_at).where(Employee.active.is_(True)).order_by(Employee.id))
    ]
    compatible_faces = (
        select(EmployeeFace.id, EmployeeFace.employee_id, EmployeeFace.embedding)
        .join(Employee, Employee.id == EmployeeFace.employee_id)
        .join(FaceModelMetadata, FaceModelMetadata.face_id == EmployeeFace.id)
        .where(Employee.active.is_(True), FaceModelMetadata.model_id == model_id,
               FaceModelMetadata.alignment_id == ALIGNMENT_ID)
        .order_by(EmployeeFace.id)
        .execution_options(yield_per=256)
    )
    faces = [
        {"face_id": face_id, "employee_id": employee_id, "embedding_sha256": sha256(blob).hexdigest()}
        for face_id, employee_id, blob in db.execute(compatible_faces)
        if stored_embedding(blob) is not None
    ]
    return {"g0_revision": revision, "g0_faces": faces, "active_owners": owners, "model_id": model_id,
            "alignment_id": ALIGNMENT_ID, "min_margin": min_margin, "capture_policy": policy}
