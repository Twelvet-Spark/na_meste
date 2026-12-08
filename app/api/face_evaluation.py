"""Explicit calculations and historical aggregates for the collection operator desk."""
from contextlib import contextmanager
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict
from sqlalchemy.exc import SQLAlchemyError

from app.api.face_collection import Collection, _service_errors
from app.api.operator_security import require_operator_request
from app.services import face_evaluation

router = APIRouter(prefix="/api/face-collection", tags=["face-collection"])


class ReportCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    pilot_id: UUID


@contextmanager
def _response(response: Response):
    response.headers["Cache-Control"] = "no-store"
    with _service_errors():
        try:
            yield
        except SQLAlchemyError:
            raise HTTPException(503, {"code": "STORAGE_UNAVAILABLE", "message": "База данных недоступна."}) from None


@router.post("/reports", status_code=201, dependencies=[Depends(require_operator_request)])
def create_report(payload: ReportCommand, collection: Collection, response: Response):
    with _response(response):
        return face_evaluation.create_report(collection, str(payload.request_id), str(payload.pilot_id))


@router.get("/reports")
def list_reports(collection: Collection, response: Response, pilot_id: UUID | None = None):
    with _response(response):
        return face_evaluation.list_reports(collection, str(pilot_id) if pilot_id is not None else None)


@router.get("/reports/{report_id}")
def get_report(report_id: UUID, collection: Collection, response: Response):
    with _response(response):
        return face_evaluation.get_report(collection, str(report_id))
