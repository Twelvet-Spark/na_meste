"""Atomic multipart employee onboarding and final-photo-set replacement."""
import hashlib
import json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from app.api.operator_security import require_operator_request
from app.api.photo_upload import MAX_PHOTO_BYTES, PhotoUploadRoute
from app.config import settings
from app.database.database import get_db, read_snapshot
from app.database.models import Employee
from app.services import employee_service as service
from app.services.employee_directory import employee_badges



router = APIRouter(prefix="/api/employees", tags=["employees"], route_class=PhotoUploadRoute)


def _employee_or_404(db, employee_id):
    employee = service.get_employee(db, employee_id)
    if employee is None:
        raise HTTPException(404, "Сотрудник не найден")
    return employee


def _refresh(request, db):
    service.refresh_gallery(db, getattr(request.app.state, "embedding_store", None))


def _enrollment_lock(request):
    return getattr(request.app.state, "enrollment_lock", None)


def _model_id(request):
    return getattr(request.app.state, "face_model_id", None)


def _camera_faces_limit(request):
    service = getattr(request.app.state, "settings_service", None)
    return (settings if service is None else service.active).face_collection_camera_reference_limit


def _view(request, db, employee):
    result = service.employee_out(db, employee, model_id=_model_id(request),
                                  camera_faces_limit=_camera_faces_limit(request))
    engine = getattr(request.app.state, "face_engine", None)
    store = getattr(request.app.state, "embedding_store", None)
    worker = getattr(request.app.state, "ai_worker", None)
    live = getattr(worker, "service", None)
    live_faces = getattr(live, "faces", None)
    durable_revision = result["gallery_revision"]
    result["face_runtime_available"] = (
        engine is not None and store is not None and live_faces is not None
        and getattr(live, "store", None) is store and _model_id(request) is not None
        and engine.model_id == live_faces.model_id == store.model_id == _model_id(request)
        and durable_revision is not None and store.revision == durable_revision)
    return result


async def _read_form(request, model, *, creating):
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise HTTPException(415, "Отправьте metadata и фотографии как multipart/form-data")
    async with request.form(max_files=15, max_fields=1, max_part_size=64 * 1024) as form:
        values = form.getlist("metadata")
        if len(values) != 1 or not isinstance(values[0], str) or len(values[0].encode("utf-8")) > 64 * 1024:
            raise HTTPException(422, "metadata должен быть JSON размером не более 64 КиБ")
        if any(key not in {"metadata", "files"} for key in form):
            raise HTTPException(422, "Неизвестное поле формы")
        try:
            metadata = model.model_validate_json(values[0])
        except ValidationError as exc:
            # Never echo raw multipart bytes or untrusted photos in validation JSON.
            errors = [{"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]}
                      for item in exc.errors(include_input=False, include_context=False)]
            raise HTTPException(422, errors) from exc
        uploads = form.getlist("files")
        if any(not isinstance(item, UploadFile) for item in uploads):
            raise HTTPException(422, "files должны быть файлами")
        count = len(uploads) if creating else len(uploads) + len(metadata.keep_face_ids)
        if not 1 <= count <= 15:
            raise HTTPException(422, "Итоговый набор должен содержать 1–15 фотографий")
        contents = []
        for upload in uploads:
            contents.append((upload.filename or "photo", await upload.read(MAX_PHOTO_BYTES + 1)))
        return metadata, contents


def _prepare(contents, request, lock):
    with service.enrollment_slot(lock):
        if _model_id(request) is None:
            raise HTTPException(503, {"code": "FACE_MODEL_UNAVAILABLE"})
        if not contents:
            return []
        engine = getattr(request.app.state, "face_engine", None)
        if engine is None or engine.model_id != _model_id(request):
            raise HTTPException(503, {"code": "FACE_MODEL_UNAVAILABLE"})
        prepared, errors = [], []
        for index, (filename, image) in enumerate(contents):
            result = service.prepare_face(image, engine, filename)
            if isinstance(result, service.FaceEnrollResult):
                errors.append({"index": index, "filename": filename, "error": result.error})
            else:
                prepared.append(result)
        if errors:
            raise service.photo_failure(errors)
        return prepared


def _create(request, db, metadata, contents, lock):
    canonical = metadata.model_dump(mode="json", exclude={"request_id"})
    payload = {"metadata": canonical, "files": [hashlib.sha256(content).hexdigest() for _name, content in contents]}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                       separators=(",", ":")).encode("utf-8")).hexdigest()
    replay = service.committed_request(db, metadata.request_id, digest, operation="employee.create")
    db.rollback()
    if replay is not None:
        return replay
    prepared = _prepare(contents, request, lock)
    service.create_employee_with_faces(db, metadata, prepared, digest, model_id=_model_id(request),
                                       camera_faces_limit=_camera_faces_limit(request))
    # Always return the transaction's frozen result, including a racing replay.
    result = service.committed_request(db, metadata.request_id, digest, operation="employee.create")
    _refresh(request, db)
    return result


@router.get("")
def api_list_employees(request: Request, compact: bool = False, db: Session = Depends(get_db)):
    if compact:
        people = select(Employee.id, Employee.name, Employee.first_name, Employee.last_name,
                        Employee.external_id, Employee.active)
        return read_snapshot(db.get_bind(), lambda snapshot: employee_badges(snapshot, people))
    return read_snapshot(db.get_bind(), lambda snapshot: [
        _view(request, snapshot, employee) for employee in service.list_employees(snapshot)
    ])


@router.post("", status_code=201)
async def api_create_employee(request: Request, db: Session = Depends(get_db)):
    metadata, contents = await _read_form(request, service.EmployeeCreate, creating=True)
    return await run_in_threadpool(_create, request, db, metadata, contents, _enrollment_lock(request))


@router.get("/{employee_id}")
def api_get_employee(employee_id: int, request: Request, faces: bool = False, db: Session = Depends(get_db)):
    return read_snapshot(db.get_bind(), lambda snapshot: _view(
        request, snapshot, _employee_or_404(snapshot, employee_id)))


@router.put("/{employee_id}", dependencies=[Depends(require_operator_request)])
def api_update_employee(employee_id: int, payload: service.EmployeeUpdate, request: Request,
                        db: Session = Depends(get_db)):
    employee = service.update_employee(db, _employee_or_404(db, employee_id), payload)
    result = _view(request, db, employee)
    _refresh(request, db)
    return result


@router.delete("/{employee_id}", status_code=204, dependencies=[Depends(require_operator_request)])
def api_delete_employee(employee_id: int, request: Request, db: Session = Depends(get_db)):
    journal = getattr(request.app.state, "human_journal", None)
    presence = getattr(request.app.state, "presence", None)

    def has_pending(key):
        return ((journal is not None and journal.has_employee_work(key))
                or (presence is not None and presence.has_employee_work(key)))

    service.delete_employee(db, _employee_or_404(db, employee_id), has_pending=has_pending)
    _refresh(request, db)
    return None


def _replace(request, db, employee_id, metadata, contents, lock):
    prepared = _prepare(contents, request, lock)
    employee = service.replace_employee_faces(db, employee_id, metadata.expected_revision,
                                              metadata.keep_face_ids, prepared, model_id=_model_id(request))
    result = _view(request, db, employee)
    _refresh(request, db)
    return result


@router.put("/{employee_id}/faces")
async def api_replace_faces(employee_id: int, request: Request, db: Session = Depends(get_db)):
    metadata, contents = await _read_form(request, service.FaceSetUpdate, creating=False)
    return await run_in_threadpool(_replace, request, db, employee_id, metadata, contents, _enrollment_lock(request))


@router.get("/{employee_id}/faces/{face_id}/thumbnail")
def api_face_thumbnail(employee_id: int, face_id: int, db: Session = Depends(get_db)):
    face = service.get_face(db, employee_id, face_id)
    if face is None or not face.thumbnail:
        raise HTTPException(404, "Миниатюра не найдена")
    return Response(content=face.thumbnail, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
