"""Local recording, bounded catalog queries and process-local browser playback."""
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator
from sqlalchemy.orm import Session

from app.api.operator_security import require_operator_request
from app.database.database import get_db
from app.database.operator_schema import MAX_GROUP_ID
from app.media import recording_catalog
from app.services.recording_service import RecordingManager, SessionView
from app.media.playback import timestamp

router = APIRouter(prefix="/api/recordings", tags=["recordings"])


CameraIds = Annotated[list[Annotated[int, Field(gt=0, le=9_007_199_254_740_991)]] | None, Query(max_length=200)]
GroupFilter = Annotated[int, Field(ge=1, le=MAX_GROUP_ID)] | Literal["none"] | None
PageLimit = Annotated[int, Query(ge=1, le=5000)]
PageOffset = Annotated[int, Query(ge=0, le=9_007_199_254_740_991)]


class RecordingStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera_id: StrictInt = Field(gt=0)
    request_id: UUID
    duration_seconds: StrictInt = Field(default=86400, ge=60, le=86400)


def get_manager(request: Request) -> RecordingManager:
    manager = getattr(request.app.state, "recordings", None)
    if manager is None:
        raise HTTPException(503, getattr(request.app.state, "recording_error", "MEDIA_STORAGE_UNAVAILABLE"))
    return manager


@router.post("/sessions", response_model=SessionView, status_code=201,
             dependencies=[Depends(require_operator_request)])
def start_session(payload: RecordingStart, response: Response, manager=Depends(get_manager)):
    result = manager.start(payload.camera_id, payload.request_id, payload.duration_seconds)
    if result._replayed:
        response.status_code = 200
    return result


@router.get("/sessions", response_model=list[SessionView])
def list_sessions(camera_id: CameraIds = None, group_id: GroupFilter = None, hidden: bool | None = None,
                  start: str | None = Query(default=None, alias="from"),
                  end: str | None = Query(default=None, alias="to"),
                  limit: int = Query(default=50, ge=1, le=200), offset: PageOffset = 0,
                  manager=Depends(get_manager)):
    if (start is None) != (end is None):
        raise HTTPException(422, "RECORDING_RANGE_REQUIRED")
    period = recording_catalog.catalog_range(start, end) if start is not None else None
    return manager.list_sessions(camera_ids=camera_id, scope=recording_catalog.camera_scope(group_id, hidden),
                                 period=period, limit=limit, offset=offset)


@router.get("/status")
def status(manager=Depends(get_manager)):
    return manager.snapshot()


@router.get("/sessions/{session_id}", response_model=SessionView)
def get_session(session_id: UUID, manager=Depends(get_manager)):
    return manager.get(session_id)


@router.post("/sessions/{session_id}/stop", response_model=SessionView,
             dependencies=[Depends(require_operator_request)])
def stop_session(session_id: UUID, manager=Depends(get_manager)):
    return manager.stop(session_id)


class PlaybackStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera_id: StrictInt = Field(gt=0)
    at: datetime
    request_id: UUID

    @field_validator("at", mode="before")
    @classmethod
    def explicit_timestamp(cls, value):
        return timestamp(value).replace(tzinfo=timezone.utc)


def get_playback_manager(request: Request):
    manager = getattr(request.app.state, "playbacks", None)
    if manager is None:
        raise HTTPException(503, getattr(request.app.state, "playback_error", None) or "PLAYBACK_UNAVAILABLE")
    return manager


@router.get("/timeline")
def timeline(start: str = Query(alias="from"), end: str = Query(alias="to"),
             camera_id: CameraIds = None, group_id: GroupFilter = None, hidden: bool | None = None,
             grouped: bool = False, limit: PageLimit = 2000, offset: PageOffset = 0, db: Session = Depends(get_db)):
    return recording_catalog.timeline(db, camera_id, start, end, grouped=grouped, limit=limit, offset=offset,
                                      scope=recording_catalog.camera_scope(group_id, hidden))


@router.get("/days")
def days(start: str = Query(alias="from"), end: str = Query(alias="to"),
         camera_id: CameraIds = None, group_id: GroupFilter = None, hidden: bool | None = None,
         limit: PageLimit = 1000, offset: PageOffset = 0, db: Session = Depends(get_db)):
    return recording_catalog.days(db, camera_id, start, end, limit=limit, offset=offset,
                                  scope=recording_catalog.camera_scope(group_id, hidden))


@router.get("/cameras")
def cameras(start: str = Query(alias="from"), end: str = Query(alias="to"),
            camera_id: CameraIds = None, group_id: GroupFilter = None, hidden: bool | None = None,
            limit: PageLimit = 200, offset: PageOffset = 0, db: Session = Depends(get_db)):
    return recording_catalog.cameras(db, camera_id, start, end, limit=limit, offset=offset,
                                     scope=recording_catalog.camera_scope(group_id, hidden))


@router.post("/playbacks", status_code=202, dependencies=[Depends(require_operator_request)])
def create_playback(payload: PlaybackStart, manager=Depends(get_playback_manager)):
    return manager.create(payload.camera_id, payload.at, payload.request_id)


@router.get("/playbacks/{playback_id}")
def get_playback(playback_id: UUID, manager=Depends(get_playback_manager)):
    return manager.get(playback_id)


@router.delete("/playbacks/{playback_id}", dependencies=[Depends(require_operator_request)])
def cancel_playback(playback_id: UUID, manager=Depends(get_playback_manager)):
    return manager.cancel(playback_id)


@router.get("/playbacks/{playback_id}/manifest.m3u8")
def playback_manifest(playback_id: UUID, manager=Depends(get_playback_manager)):
    return Response(manager.manifest(playback_id), media_type="application/vnd.apple.mpegurl",
                    headers={"Cache-Control": "no-store"})


@router.get("/playbacks/{playback_id}/segments/{sequence}.ts")
def playback_segment(playback_id: UUID, sequence: int, manager=Depends(get_playback_manager)):
    if sequence < 0:
        raise HTTPException(404, "PLAYBACK_SEGMENT_NOT_FOUND")
    return manager.segment(playback_id, sequence)
