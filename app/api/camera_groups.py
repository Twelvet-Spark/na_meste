"""Operator camera-group catalog."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.operator_security import require_operator_request
from app.database.database import get_db
from app.services import camera_group_service as service

router = APIRouter(prefix="/api/camera-groups", tags=["camera-groups"])


@router.get("")
def list_groups(db: Session = Depends(get_db)) -> list[service.GroupOut]:
    return service.list_groups(db)


@router.post("", status_code=201, dependencies=[Depends(require_operator_request)])
def create_group(payload: service.GroupCreate, db: Session = Depends(get_db)) -> service.GroupOut:
    return service.create_group(db, payload)


@router.put("/order", dependencies=[Depends(require_operator_request)])
def reorder_groups(payload: service.GroupOrder, db: Session = Depends(get_db)) -> list[service.GroupOut]:
    return service.reorder_groups(db, payload)


@router.put("/{group_id}", dependencies=[Depends(require_operator_request)])
def rename_group(group_id: int, payload: service.GroupUpdate, db: Session = Depends(get_db)) -> service.GroupOut:
    return service.rename_group(db, group_id, payload)


@router.delete("/{group_id}", status_code=204, dependencies=[Depends(require_operator_request)])
def delete_group(group_id: int, db: Session = Depends(get_db)):
    service.delete_group(db, group_id)
