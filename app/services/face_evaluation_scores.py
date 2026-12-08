"""Paired, single-face recognition counts for one prepared evaluation population."""
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import chain
from operator import itemgetter

import numpy as np

from app.ai.face_recognition import normalized_embedding

THRESHOLDS = (.50, .55, .60, .65)
_Templates = Iterable[tuple[int, np.ndarray]]
_Hit = tuple[int, float]


@dataclass(frozen=True, slots=True)
class EvaluationAttempt:
    camera_id: str  # Camera incarnation, not its reusable catalog ID.
    track_id: str
    employee_id: int | None  # None means the face is labeled as an outsider.
    embedding: np.ndarray


class _Gallery:
    def __init__(self, templates: _Templates):
        self.owners: list[int] = []
        starts, vectors = [], []
        # Live refresh orders by owner, then face ID. Stable sorting keeps the
        # caller's face-ID order within each owner and resolves ties by owner ID.
        for owner, vector in sorted(templates, key=itemgetter(0)):
            if not self.owners or self.owners[-1] != owner:
                self.owners.append(owner)
                starts.append(len(vectors))
            vectors.append(vector)
        self.matrix = np.stack(vectors) if vectors else None
        self.starts = np.asarray(starts, dtype=np.intp) if len(starts) < len(vectors) else None

    def qualified_hit(self, query: np.ndarray, min_margin: float) -> _Hit | None:
        if self.matrix is None:
            return None
        scores = self.matrix @ query
        if self.starts is not None:
            scores = np.maximum.reduceat(scores, self.starts)
        winner = int(np.argmax(scores))
        score = float(scores[winner])
        if score < THRESHOLDS[0]:
            return None
        if len(scores) == 1:
            next_score = 0.
        else:
            scores[winner] = -np.inf
            next_score = float(np.max(scores))
        return (self.owners[winner], score) if score - next_score >= min_margin else None


def _galleries(g0: _Templates, additions: _Templates) -> tuple[_Gallery, _Gallery]:
    added = tuple(additions)
    if not added:
        baseline = _Gallery(g0)
        return baseline, baseline
    base = tuple(g0)
    # Separate complete matrices match live float32 matvec rounding. Scoring
    # base/additions as disjoint blocks can flip an exact-boundary decision.
    return _Gallery(base), _Gallery(chain(base, added))


@dataclass(slots=True)
class _Tally:
    correct: int = 0
    wrong: int = 0
    false_accept: int = 0
    correct_employees: set[int] = field(default_factory=set)

    def record(self, owner: int, employee_id: int | None) -> None:
        if employee_id is None:
            self.false_accept += 1
        elif owner == employee_id:
            self.correct += 1
            self.correct_employees.add(employee_id)
        else:
            self.wrong += 1

    def merge(self, other: "_Tally") -> None:
        self.correct += other.correct
        self.wrong += other.wrong
        self.false_accept += other.false_accept
        self.correct_employees.update(other.correct_employees)

    def report(self, employee_attempts: int, outsider_attempts: int) -> dict:
        return {
            "employee_correct": self.correct,
            "employee_wrong": self.wrong,
            "employee_no_decision": employee_attempts - self.correct - self.wrong,
            "outsider_false_accept": self.false_accept,
            "outsider_rejected": outsider_attempts - self.false_accept,
            "distinct_employees_correct": len(self.correct_employees),
        }


def _record_hit(tallies: list[_Tally], hit: _Hit | None, employee_id: int | None) -> None:
    if hit is not None:
        owner, score = hit
        for threshold, tally in zip(THRESHOLDS, tallies):
            if score < threshold:
                break
            tally.record(owner, employee_id)


@dataclass(slots=True)
class _Scope:
    employee_attempts: int = 0
    outsider_attempts: int = 0
    employees: set[int] = field(default_factory=set)
    tracks: set[str] = field(default_factory=set)
    g0: list[_Tally] = field(default_factory=lambda: [_Tally() for _ in THRESHOLDS])
    g1: list[_Tally] = field(default_factory=lambda: [_Tally() for _ in THRESHOLDS])

    def record(self, attempt: EvaluationAttempt, g0_hit: _Hit | None, g1_hit: _Hit | None) -> None:
        self.tracks.add(attempt.track_id)
        employee_id = attempt.employee_id
        if employee_id is None:
            self.outsider_attempts += 1
        else:
            self.employee_attempts += 1
            self.employees.add(employee_id)
        _record_hit(self.g0, g0_hit, employee_id)
        _record_hit(self.g1, g1_hit, employee_id)

    def merge(self, other: "_Scope") -> None:
        self.employee_attempts += other.employee_attempts
        self.outsider_attempts += other.outsider_attempts
        self.employees.update(other.employees)
        for total, camera in zip(chain(self.g0, self.g1), chain(other.g0, other.g1)):
            total.merge(camera)

    def report(self, distinct_tracks: int) -> dict:
        return {
            "employee_attempts": self.employee_attempts,
            "outsider_attempts": self.outsider_attempts,
            "distinct_tracks": distinct_tracks,
            "distinct_employees": len(self.employees),
            "thresholds": [
                {"threshold": threshold,
                 "g0": g0.report(self.employee_attempts, self.outsider_attempts),
                 "g1": g1.report(self.employee_attempts, self.outsider_attempts)}
                for threshold, g0, g1 in zip(THRESHOLDS, self.g0, self.g1)
            ],
        }


def score_paired(
    g0: _Templates,
    additions: _Templates,
    attempts: Iterable[EvaluationAttempt],
    *,
    min_margin: float,
    camera_ids: Iterable[str] = (),
) -> dict:
    """Score both galleries over the same attempts without loading live state.

    Templates are validated stored float32 vectors in face-ID order within
    owner. The caller filters and deduplicates attempts before scoring; track
    keys must be stable across capture sessions within each camera incarnation.
    """
    cameras = {camera_id: _Scope() for camera_id in camera_ids}
    pending = iter(attempts)
    first = next(pending, None)
    if first is not None:
        baseline, comparison = _galleries(g0, additions)
        for attempt in chain((first,), pending):
            query = normalized_embedding(attempt.embedding)
            if query is None:
                raise ValueError("Invalid evaluation embedding")
            before = baseline.qualified_hit(query, min_margin)
            after = before if comparison is baseline else comparison.qualified_hit(query, min_margin)
            camera = cameras.get(attempt.camera_id)
            if camera is None:
                camera = cameras[attempt.camera_id] = _Scope()
            camera.record(attempt, before, after)

    site = _Scope()
    site_tracks = 0
    camera_reports = {}
    for camera_id, camera in sorted(cameras.items()):
        site.merge(camera)
        # Track keys are camera-local; employees are deduplicated site-wide.
        distinct_tracks = len(camera.tracks)
        site_tracks += distinct_tracks
        camera_reports[camera_id] = camera.report(distinct_tracks)
    return {"site": site.report(site_tracks), "cameras": camera_reports}
