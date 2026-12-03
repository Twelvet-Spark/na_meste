"""Shared work-time input types and UTC/date helpers."""
from datetime import date, datetime, timezone
from typing import Annotated

from pydantic import AfterValidator

from app.time_utils import day_bounds


def milliseconds(value: datetime) -> datetime:
    try:
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value.replace(microsecond=value.microsecond // 1000 * 1000)
    except OverflowError as exc:
        raise ValueError("Timestamp cannot be represented in UTC") from exc


def _attendance_date(value: date) -> date:
    """Validate both bounds once at every public date-input boundary."""
    day_bounds(value)
    return value


AttendanceDate = Annotated[date, AfterValidator(_attendance_date)]
