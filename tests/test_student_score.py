"""Property tests for the DC-NSC scorer.

Run from the repository root:

    python -m unittest discover -s tests

These tests pin the two claims the report makes about the scorer: the ablation
is exactly the additive baseline, and the calibration changes the score only
through the depth term. They use the archived panel, so they also catch a
broken data path.
"""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER = ROOT / "neural-spectral-capacity" / "nsc-starter"
sys.path.insert(0, str(STARTER))

import student_score  # noqa: E402
from nsc import original_nsc  # noqa: E402

DATA = STARTER / "data"


def toy_config(depth: int, width: int = 128, heads: int = 8,
               inner: int = 512) -> dict:
    """Return a minimal configuration in the archive's schema."""
    return {"d_model": width, "n_layer": depth, "n_head": heads,
            "d_inner": inner}


class StudentScoreTest(unittest.TestCase):
    """Behavioural contract of score() and ablation()."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.architectures = json.loads((DATA / "architectures.json").read_text())

    def test_ablation_is_the_baseline(self) -> None:
        """ablation() must reproduce original_nsc for every archived config."""
        for config_id, config in self.architectures.items():
            with self.subTest(config=config_id):
                self.assertEqual(student_score.ablation(config),
                                 original_nsc(config))

    def test_score_matches_closed_form(self) -> None:
        """score() equals log(NSC) - gamma*log(depth)."""
        config = toy_config(depth=6)
        expected = (math.log(original_nsc(config))
                    - student_score.GAMMA * math.log(6))
        self.assertAlmostEqual(student_score.score(config), expected, places=12)

    def test_depth_gain_is_sublinear(self) -> None:
        """Doubling depth raises the score, but by less than the capacity gain."""
        shallow, deep = toy_config(depth=4), toy_config(depth=8)
        capacity_ratio = original_nsc(deep) / original_nsc(shallow)
        score_gain = student_score.score(deep) - student_score.score(shallow)
        self.assertGreater(score_gain, 0.0)
        self.assertLess(score_gain, math.log(capacity_ratio))
        # With twice the layers the capacity ratio is 2 and the penalty 2**0.2,
        # so the score gain is 0.8*log(2).
        self.assertAlmostEqual(score_gain, 0.8 * math.log(2), places=9)

    def test_rejects_zero_depth(self) -> None:
        """A non-positive layer count is a schema error, not a silent zero."""
        with self.assertRaises(ValueError):
            student_score.score(toy_config(depth=0))

    def test_scores_are_finite_on_the_panel(self) -> None:
        """Every archived configuration must produce a finite score."""
        for config_id, config in self.architectures.items():
            with self.subTest(config=config_id):
                self.assertTrue(math.isfinite(student_score.score(config)))


if __name__ == "__main__":
    unittest.main()
