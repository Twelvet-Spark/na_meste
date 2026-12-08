"""Operator controls for bounded camera-face collection sessions."""
from contextlib import contextmanager
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from app.ai.face_detector import ALIGNMENT_ID
from app.api.operator_security import require_operator_request
from app.services.face_collection import FaceCollection, FaceCollectionError

router = APIRouter(prefix="/api/face-collection", tags=["face-collection"])

PositiveSQLiteInteger = Annotated[StrictInt, Field(ge=1, le=2**63 - 1)]


class SessionCamera(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera_id: PositiveSQLiteInteger
    incarnation: str = Field(strict=True, min_length=32, max_length=32, pattern="^[0-9a-f]+$")
    source_revision: PositiveSQLiteInteger


class SessionStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    pilot_id: UUID | None = None
    role: Literal["REFERENCE", "EVALUATION"]
    duration_minutes: StrictInt = Field(ge=1, le=480)
    cameras: list[SessionCamera] = Field(min_length=1, max_length=200)

    @field_validator("cameras")
    @classmethod
    def unique_cameras(cls, cameras: list[SessionCamera]) -> list[SessionCamera]:
        if len({camera.camera_id for camera in cameras}) != len(cameras):
            raise ValueError("Камера указана повторно")
        return cameras


def _collection(request: Request) -> FaceCollection:
    collection = getattr(request.app.state, "face_collection", None)
    if collection is None:
        raise HTTPException(503, {"code": "FACE_COLLECTION_UNAVAILABLE", "message": "Сбор лиц недоступен"})
    return collection


Collection = Annotated[FaceCollection, Depends(_collection)]

def _live_model(request: Request) -> tuple[str | None, int | None]:
    worker = getattr(request.app.state, "ai_worker", None)
    if worker is None or not worker.is_alive():
        return None, None
    faces, store = worker.service.faces, worker.service.store
    if faces is None or store is None or store.model_id != faces.model_id or faces.alignment_id != ALIGNMENT_ID:
        return None, None
    return faces.model_id, store.revision


@contextmanager
def _service_errors():
    try:
        yield
    except FaceCollectionError as exc:
        raise HTTPException(exc.status_code, {"code": exc.code, "message": str(exc)}) from None


@router.post("/sessions", status_code=201, dependencies=[Depends(require_operator_request)])
def start_session(payload: SessionStart, request: Request, collection: Collection):
    # The writer resolves the receipt before it needs a live model or camera.
    with _service_errors():
        model_id, gallery_revision = _live_model(request)
        return collection.start_session(payload.model_dump(mode="json"), model_id, gallery_revision=gallery_revision)


@router.get("/sessions")
def list_sessions(collection: Collection):
    with _service_errors():
        return collection.list_sessions()


@router.post("/sessions/{session_id}/stop", dependencies=[Depends(require_operator_request)])
def stop_session(session_id: UUID, collection: Collection):
    with _service_errors():
        return collection.stop_session(str(session_id))


@router.delete("/sessions/{session_id}", status_code=204, dependencies=[Depends(require_operator_request)])
def delete_session(session_id: UUID, collection: Collection,
                   acknowledge_report_loss: Literal["true", "false"] = "false"):
    with _service_errors():
        collection.delete_session(str(session_id), acknowledge_report_loss=acknowledge_report_loss == "true")
    return Response(status_code=204)
