"""Camera groups are catalog metadata, independent of workplace and runtime."""
from contextlib import contextmanager
from typing import Annotated

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, field_validator
from sqlalchemy import func, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.database import immediate_session
from app.database.models import CameraGroup, CameraProfile
from app.database.operator_schema import MAX_GROUP_ID, group_id_high_water
from app.time_utils import utcnow

GroupId = Annotated[StrictInt, Field(ge=1, le=MAX_GROUP_ID)]


class GroupCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]

    @field_validator("name")
    @classmethod
    def validate_name(cls, name):
        if "\x00" in name:
            raise ValueError("Недопустимый символ в названии группы")
        return name


class GroupUpdate(GroupCreate):
    expected_revision: StrictInt = Field(ge=0)


class GroupOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ids: list[GroupId]

    @field_validator("ids")
    @classmethod
    def unique_ids(cls, ids):
        if len(ids) != len(set(ids)):
            raise ValueError("Номера групп не должны повторяться")
        return ids


class GroupOut(BaseModel):
    id: int
    name: str
    sort_order: int
    revision: int
    camera_count: int


def _view(row, count):
    return GroupOut(id=row.id, name=row.name, sort_order=row.sort_order,
                    revision=row.revision, camera_count=count)


def list_groups(db: Session) -> list[GroupOut]:
    return [_view(row, count) for row, count in db.query(CameraGroup, func.count(CameraProfile.camera_id))
            .outerjoin(CameraProfile, CameraProfile.group_id == CameraGroup.id)
            .group_by(CameraGroup.id).order_by(CameraGroup.sort_order, CameraGroup.id)]


@contextmanager
def _edit_groups(db: Session):
    engine = db.get_bind().engine
    db.rollback()
    try:
        with immediate_session(engine) as writer:
            yield writer
    except IntegrityError as exc:
        raise HTTPException(409, "Группа с таким названием уже существует") from exc
    except SQLAlchemyError as exc:
        raise HTTPException(503, "База данных недоступна") from exc


def _group_or_404(db: Session, group_id: int):
    row = db.get(CameraGroup, group_id)
    if row is None:
        raise HTTPException(404, "Группа камер не найдена")
    return row


def create_group(db: Session, data: GroupCreate) -> GroupOut:
    with _edit_groups(db) as writer:
        if group_id_high_water(writer.connection()) >= MAX_GROUP_ID:
            raise HTTPException(409, "Нет доступных номеров групп камер")
        last = writer.query(func.max(CameraGroup.sort_order)).scalar()
        # Imports may have saturated the SQLite integer range; ties sort by ID.
        row = CameraGroup(name=data.name, sort_order=0 if last is None else min(last + 1, 2**63 - 1))
        writer.add(row)
        writer.flush()
        return _view(row, 0)


def rename_group(db: Session, group_id: int, data: GroupUpdate) -> GroupOut:
    with _edit_groups(db) as writer:
        row = _group_or_404(writer, group_id)
        if row.revision != data.expected_revision:
            raise HTTPException(409, "Группа изменилась; обновите список")
        if row.name != data.name:
            row.name = data.name
            row.revision += 1
        count = writer.query(func.count()).select_from(CameraProfile).filter_by(group_id=group_id).scalar()
        return _view(row, count)


def reorder_groups(db: Session, data: GroupOrder) -> list[GroupOut]:
    with _edit_groups(db) as writer:
        groups = {row.id: row for row in writer.query(CameraGroup)}
        if groups.keys() != set(data.ids):
            raise HTTPException(422, "Передайте полный список номеров существующих групп")
        for position, group_id in enumerate(data.ids):
            row = groups[group_id]
            if row.sort_order != position:
                row.sort_order = position
                row.revision += 1
        return list_groups(writer)


def delete_group(db: Session, group_id: int) -> None:
    with _edit_groups(db) as writer:
        row = _group_or_404(writer, group_id)
        # The FK's SET NULL alone would not invalidate open camera-profile drafts.
        writer.execute(update(CameraProfile).where(CameraProfile.group_id == group_id).values(
            group_id=None, revision=CameraProfile.revision + 1, updated_at=utcnow(),
        ))
        writer.delete(row)
