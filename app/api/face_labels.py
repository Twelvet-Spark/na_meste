"""Operator-only labeling endpoints under the opt-in collection API."""
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from app.api.face_collection import Collection, PositiveSQLiteInteger, _service_errors
from app.api.operator_security import require_operator_request
from app.services import face_labels

router = APIRouter(prefix="/api/face-collection", tags=["face-collection"])

_SQLITE_MAX = 2**63 - 1
_NO_STORE = {"Cache-Control": "no-store"}
CameraFilter = Annotated[int | None, Query(ge=1, le=_SQLITE_MAX)]
DecimalID = Annotated[str, Field(strict=True, pattern=r"^[1-9][0-9]{0,18}$")]
LabelDecision = Literal["EMPLOYEE", "NON_EMPLOYEE", "SKIPPED"]
LabelStatus = Literal["UNLABELED", "EMPLOYEE", "NON_EMPLOYEE", "SKIPPED"]


class LabelSample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: UUID
    label_revision: Annotated[StrictInt, Field(ge=0, le=_SQLITE_MAX)]


class LabelSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    group_id: UUID
    samples: list[LabelSample] = Field(min_length=1, max_length=100)
    decision: LabelDecision
    employee_id: PositiveSQLiteInteger | DecimalID | None = None
    employee_created_at: str | None = Field(default=None, strict=True, min_length=25, max_length=32)

    @field_validator("employee_id")
    @classmethod
    def normalize_employee_id(cls, value):
        if value is None:
            return None
        value = int(value)
        if value > _SQLITE_MAX:
            raise ValueError("Недопустимый идентификатор сотрудника")
        return value

    @model_validator(mode="after")
    def validate_selection(self):
        if len({sample.id for sample in self.samples}) != len(self.samples):
            raise ValueError("Образец указан повторно")
        if self.decision == "EMPLOYEE":
            if self.employee_id is None or self.employee_created_at is None:
                raise ValueError("Укажите сотрудника из списка")
        elif self.employee_id is not None or self.employee_created_at is not None:
            raise ValueError("Сотрудник допустим только для решения «Это сотрудник»")
        return self


@router.get("/groups")
def groups(collection: Collection, response: Response, camera_id: CameraFilter = None, session_id: UUID | None = None,
           group_id: UUID | None = None, status: LabelStatus | None = None,
           candidate_id: Annotated[str | None, Query(max_length=56)] = None,
           cursor: Annotated[str | None, Query(max_length=2048)] = None,
           limit: Annotated[int, Query(ge=1, le=100)] = 25):
    response.headers.update(_NO_STORE)
    with _service_errors():
        return face_labels.list_groups(collection, camera_id=camera_id, session_id=str(session_id) if session_id else None,
                                       group_id=str(group_id) if group_id else None, status=status,
                                       candidate_id=candidate_id, cursor=cursor, limit=limit)


@router.get("/candidates")
def candidates(collection: Collection, response: Response, camera_id: CameraFilter = None, session_id: UUID | None = None):
    response.headers.update(_NO_STORE)
    with _service_errors():
        return {"candidates": face_labels.list_candidates(collection, camera_id=camera_id,
                                                         session_id=str(session_id) if session_id else None)}


@router.get("/employees")
def employees(collection: Collection, response: Response):
    response.headers.update(_NO_STORE)
    with _service_errors():
        return {"employees": face_labels.list_employees(collection)}


@router.get("/groups/{group_id}/samples")
def samples(group_id: UUID, collection: Collection, response: Response):
    response.headers.update(_NO_STORE)
    with _service_errors():
        return {"samples": face_labels.list_samples(collection, str(group_id))}


@router.get("/samples/{sample_id}/image")
def image(sample_id: UUID, collection: Collection):
    jpeg = face_labels.sample_image(collection, str(sample_id))
    if jpeg is None:
        raise HTTPException(404, {"code": "IMAGE_NOT_FOUND", "message": "Изображение больше недоступно."},
                            headers=_NO_STORE)
    return Response(jpeg, media_type="image/jpeg", headers=_NO_STORE)


@router.post("/labels", dependencies=[Depends(require_operator_request)])
def labels(payload: LabelSelection, collection: Collection, response: Response):
    response.headers.update(_NO_STORE)
    with _service_errors():
        return face_labels.save_labels(collection, payload.model_dump(mode="json"))
