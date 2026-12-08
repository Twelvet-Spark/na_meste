"""Synthetic, single-face outcomes for paired galleries and the live matcher."""
import sys
import unittest
from math import sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.ai.face_detector import ALIGNMENT_ID
from app.ai.face_recognition import EmbeddingStore, normalized_embedding
from app.database.models import AttendanceRuntime, Base, Employee, EmployeeFace, FaceModelMetadata
from app.services.face_evaluation_scores import EvaluationAttempt, score_paired

MODEL_ID = "a" * 64
OUTCOME_KEYS = (
    "employee_correct", "employee_wrong", "employee_no_decision",
    "outsider_false_accept", "outsider_rejected", "distinct_employees_correct",
)


def _query(*scores):
    vector = np.zeros(512, dtype=np.float32)
    vector[:len(scores)] = scores
    vector[-1] = sqrt(1 - sum(float(score) ** 2 for score in scores))
    return vector


def _outcomes(scope):
    return [
        (row["threshold"], *(tuple(row[gallery][key] for key in OUTCOME_KEYS)
                              for gallery in ("g0", "g1")))
        for row in scope["thresholds"]
    ]


def _population(scope):
    return tuple(scope[key] for key in ("employee_attempts", "outsider_attempts", "distinct_tracks", "distinct_employees"))


def _add_templates(db, templates):
    for owner, vector in templates:
        face = EmployeeFace(employee_id=owner, embedding=vector.tobytes())
        db.add(face)
        db.flush()
        db.add(FaceModelMetadata(face_id=face.id, model_id=MODEL_ID, alignment_id=ALIGNMENT_ID))


class FaceEvaluationScores(unittest.TestCase):
    def test_four_threshold_matrix_and_camera_scoped_unique_denominators(self):
        g0 = [(1, _query(1.)), (2, _query(0., 1.))]
        additions = [(1, _query(0., 0., 1.)), (2, _query(0., 0., 0., 1.))]
        attempts = [
            # These two faces count separately but share the same track and person.
            EvaluationAttempt("original", "a", 1, _query(.61, .29, .1, .73)),
            EvaluationAttempt("original", "a", 1, _query(.50, .2, .59, .2)),
            EvaluationAttempt("original", "b", 2, _query(.57, .525, 0., .60)),  # margin blocks both
            EvaluationAttempt("original", "x", None, _query(.56, .1, .1, .66)),
            # Same person and track token, but a different camera incarnation.
            EvaluationAttempt("replacement", "a", 1, _query(.67, .1, .15, 0.)),
            EvaluationAttempt("replacement", "y", None, _query(.4, .35, .50, .21)),
            EvaluationAttempt("replacement", "c", 3, _query(.1, .7, .1, .1)),  # no template
        ]
        report = score_paired(iter(g0), iter(additions), iter(attempts), min_margin=.08)
        first, second, site = report["cameras"]["original"], report["cameras"]["replacement"], report["site"]

        self.assertEqual(_population(first), (3, 1, 3, 2))
        self.assertEqual(_population(second), (2, 1, 3, 2))
        self.assertEqual(_population(site), (5, 2, 6, 3))
        self.assertEqual(_outcomes(first), [
            (.50, (2, 0, 1, 1, 0, 1), (1, 1, 1, 1, 0, 1)),
            (.55, (1, 0, 2, 1, 0, 1), (1, 1, 1, 1, 0, 1)),
            (.60, (1, 0, 2, 0, 1, 1), (0, 1, 2, 1, 0, 0)),
            (.65, (0, 0, 3, 0, 1, 0), (0, 1, 2, 1, 0, 0)),
        ])
        self.assertEqual(_outcomes(second), [
            (.50, (1, 1, 0, 0, 1, 1), (1, 1, 0, 1, 0, 1)),
            (.55, (1, 1, 0, 0, 1, 1), (1, 1, 0, 0, 1, 1)),
            (.60, (1, 1, 0, 0, 1, 1), (1, 1, 0, 0, 1, 1)),
            (.65, (1, 1, 0, 0, 1, 1), (1, 1, 0, 0, 1, 1)),
        ])
        self.assertEqual(_outcomes(site), [
            (.50, (3, 1, 1, 1, 1, 1), (2, 2, 1, 2, 0, 1)),
            (.55, (2, 1, 2, 1, 1, 1), (2, 2, 1, 1, 1, 1)),
            (.60, (2, 1, 2, 0, 2, 1), (1, 2, 2, 1, 1, 1)),
            (.65, (1, 1, 3, 0, 2, 1), (1, 2, 2, 1, 1, 1)),
        ])
        self.assertEqual(score_paired(g0, additions, reversed(attempts), min_margin=.08), report)

    def test_configured_camera_with_no_eligible_faces_has_zero_denominators(self):
        report = score_paired([], [], [], min_margin=.08, camera_ids=["never-seen"])
        self.assertEqual(_population(report["site"]), (0, 0, 0, 0))
        self.assertEqual(report["cameras"]["never-seen"], report["site"])
        zero = (0, 0, 0, 0, 0, 0)
        self.assertEqual(_outcomes(report["site"]), [(t, zero, zero) for t in (.50, .55, .60, .65)])

    def test_single_face_decisions_match_live_on_fixed_galleries(self):
        below_half = float(np.nextafter(np.float32(.50), np.float32(0.)))
        sparse_cases = [
            # base, additions, margin, (G0, G1) accepted owner at .50
            ("same owner templates / exact margin", [(2, .50), (1, .625), (1, .62)], [(1, .75)], .125, (1, 1)),
            ("new leader", [(1, .625), (2, .5)], [(2, .875)], .125, (1, 2)),
            ("new runner blocks", [(1, .625), (2, .25)], [(3, .60)], .125, (1, None)),
            ("three tied owners, lower ID wins", [(3, .625), (2, .625)], [(1, .625)], 0., (2, 1)),
            ("tie below margin", [(2, .625), (1, .625)], [], .01, (None, None)),
            ("negative runner is not zeroed", [(1, .50), (2, -.125)], [], .60, (1, 1)),
            ("above threshold only after addition", [(1, below_half)], [(1, .50)], .125, (None, 1)),
            ("float32 .65 is below Python .65", [(1, .65)], [], .125, (1, 1)),
            ("single owner still needs margin", [(1, .625)], [], .65, (None, None)),
            ("empty baseline", [], [(1, .50)], .50, (None, 1)),
            ("both empty", [], [], 0., (None, None)),
        ]
        query = 3 * _query(1.)  # live matching normalizes its query
        cases = [(name, query, [(owner, _query(score)) for owner, score in base],
                  [(owner, _query(score)) for owner, score in additions], margin, expected)
                 for name, base, additions, margin, expected in sparse_cases]
        # An OpenBLAS remainder kernel can put this dense row at .50 in one
        # gallery and one float32 ULP below .50 in the other. Whatever the
        # platform's rounding, each complete matrix must agree with live.
        rng = np.random.default_rng(5)
        dense_query = normalized_embedding(rng.standard_normal(512))
        rows = rng.standard_normal((4, 512))
        orthogonal = normalized_embedding(rows[0] - np.dot(rows[0], dense_query) * dense_query)
        rows[0] = .50 * dense_query + sqrt(.75) * orthogonal
        dense = [(owner, normalized_embedding(row)) for owner, row in enumerate(rows, 1)]
        cases.append(("dense scores near the boundary", dense_query, dense[:1], dense[1:], .125, None))
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine, tables=[
            AttendanceRuntime.__table__, Employee.__table__, EmployeeFace.__table__, FaceModelMetadata.__table__,
        ])
        with Session(engine) as db:
            db.add(AttendanceRuntime(id=1))
            db.add_all(Employee(id=owner, name=f"fixture {owner}") for owner in range(1, 5))
            db.commit()
            store = EmbeddingStore(MODEL_ID)
            for name, query, g0, additions, min_margin, accepted_at_half in cases:
                with self.subTest(name=name):
                    report = score_paired(g0, additions, [EvaluationAttempt("camera", "one", 1, query)],
                                          min_margin=min_margin)
                    db.query(FaceModelMetadata).delete()
                    db.query(EmployeeFace).delete()
                    for gallery, new_rows in (("g0", g0), ("g1", additions)):
                        _add_templates(db, new_rows)
                        db.commit()
                        store.refresh(db)
                        match = store.match(query)
                        rows = report["site"]["thresholds"]
                        for row in rows:
                            accepted = (match.employee_id if match.score >= row["threshold"]
                                        and match.margin >= min_margin else None)
                            if row["threshold"] == .50 and accepted_at_half is not None:
                                self.assertEqual(accepted, accepted_at_half[gallery == "g1"])
                            if accepted is None:
                                expected_outcome = (0, 0, 1, 0, 0, 0)
                            elif accepted == 1:
                                expected_outcome = (1, 0, 0, 0, 0, 1)
                            else:
                                expected_outcome = (0, 1, 0, 0, 0, 0)
                            self.assertEqual(tuple(row[gallery][key] for key in OUTCOME_KEYS), expected_outcome)


if __name__ == "__main__":
    unittest.main(verbosity=2)
