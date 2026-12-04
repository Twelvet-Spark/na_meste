"""Explicit operator mutations for camera references, independent of batch labeling."""
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.face_collection import _service_errors
from app.api.operator_security import require_operator_request
from app.database.database import get_db
from app.services import face_references

router = APIRouter(tags=["face-collection"], dependencies=[Depends(require_operator_request)])

_SQLITE_MAX = 2**63 - 1
Revision = Annotated[StrictInt, Field(ge=0, le=_SQLITE_MAX)]
EntityID = Annotated[int, Path(ge=1, le=_SQLITE_MAX)]


class ReferenceMutation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    expected_employee_revision: Revision


class PromoteReference(ReferenceMutation):
    expected_label_revision: Revision


class RevokeReference(ReferenceMutation):
    owner_token: UUID


@contextmanager
def _mutation(response):
    response.headers["Cache-Control"] = "no-store"
    with _service_errors():
        try:
            yield
        except SQLAlchemyError:
            raise HTTPException(503, {"code": "STORAGE_UNAVAILABLE", "message": "База данных недоступна."}) from None


@router.post("/api/face-collection/samples/{sample_id}/promote")
def promote(sample_id: UUID, payload: PromoteReference, request: Request, response: Response,
            db: Session = Depends(get_db)):
    with _mutation(response):
        return face_references.promote(db, request.app.state, str(sample_id), str(payload.request_id),
                                       payload.expected_label_revision, payload.expected_employee_revision)


@router.delete("/api/employees/{employee_id}/camera-faces/{face_id}")
def revoke(employee_id: EntityID, face_id: EntityID, payload: RevokeReference, request: Request, response: Response,
           db: Session = Depends(get_db)):
    with _mutation(response):
        return face_references.revoke(db, request.app.state, employee_id, face_id, str(payload.request_id),
                                      payload.expected_employee_revision, str(payload.owner_token))
