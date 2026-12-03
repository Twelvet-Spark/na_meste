"""Pure work-time computation for one employee and one workplace calendar day.

Inputs are naive-UTC instants. A day is the half-open interval [lower, upper).
No I/O and no clocks: callers pass `as_of`, so results are deterministic.
Work time is the union of the face presence segments, bridged across gaps up to
`attendance_live_gap_minutes` (a running day) or `attendance_day_gap_minutes` (a finished day).
"""
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Literal

from app.config import settings


@dataclass(frozen=True, slots=True)
class Span:
    start: datetime
    end: datetime


@dataclass(frozen=True, slots=True)
class Mark(Span):
    camera_id: int | None


@dataclass(frozen=True, slots=True)
class DayResult:
    method: Literal["LIVE", "FINAL"]
    sessions: tuple[Span, ...]
    worked: timedelta
    first: datetime | None
    last: datetime | None
    last_mark: Mark | None


def _clip(mark: Mark, lower: datetime, upper: datetime) -> Mark | None:
    if mark.start == mark.end:
        return mark if lower <= mark.start < upper else None
    if mark.end == lower:
        # last_seen_at is an inclusive observation: a segment ending exactly at `lower` still touches the day.
        return replace(mark, start=lower)
    clipped = replace(mark, start=max(mark.start, lower), end=min(mark.end, upper))
    return clipped if clipped.start < clipped.end else None


def compute_day(*, segments: list[Mark], lower: datetime, upper: datetime, as_of: datetime,
                gap_minutes: int | None = None) -> DayResult:
    final = as_of >= upper
    if gap_minutes is None:
        gap_minutes = (settings.attendance_day_gap_minutes if final else
                       settings.attendance_live_gap_minutes)
    bridge = timedelta(minutes=gap_minutes)
    marks = [c for c in (_clip(mark, lower, upper) for mark in segments) if c is not None]

    method = "FINAL" if final else "LIVE"
    if not marks:
        return DayResult(method, (), timedelta(0), None, None, None)

    last_mark = max(marks, key=lambda m: m.end)
    marks.sort(key=lambda m: (m.start, m.end))
    pieces: list[Span] = []
    for mark in marks:
        if pieces and mark.start <= pieces[-1].end:
            if mark.end > pieces[-1].end:
                pieces[-1] = Span(pieces[-1].start, mark.end)
        else:
            pieces.append(Span(mark.start, mark.end))

    sessions: list[Span] = []
    current = pieces[0]
    for previous, following in zip(pieces, pieces[1:]):
        if following.start - previous.end <= bridge:
            current = Span(current.start, following.end)
        else:
            sessions.append(current)
            current = following
    sessions.append(current)
    worked = sum((s.end - s.start for s in sessions), timedelta(0))
    return DayResult(method, tuple(sessions), worked, pieces[0].start, pieces[-1].end, last_mark)
