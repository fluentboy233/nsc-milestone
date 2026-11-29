"""Tests for the ceiling analysis.

Run from the repository root:

    python -m unittest discover -s tests

These pin the two claims the report takes from `analysis/ceiling.py`: the
least-squares helper is correct, and the measured noise floor separates the
pooled from the within-width scale.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis import ceiling  # noqa: E402


class SolveTest(unittest.TestCase):
    """The small least-squares solver."""

    def test_recovers_known_line(self) -> None:
        """y = 2 + 3x is recovered exactly from three points."""
        design = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
        coefficients = ceiling.solve(design, [2.0, 5.0, 8.0])
        self.assertAlmostEqual(coefficients[0], 2.0, places=10)
        self.assertAlmostEqual(coefficients[1], 3.0, places=10)

    def test_recovers_plane(self) -> None:
        """A two-feature linear function is recovered exactly."""
        points = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (2.0, 3.0)]
        design = [[1.0, a, b] for a, b in points]
        values = [1.0 + 2.0 * a - 0.5 * b for a, b in points]
        coefficients = ceiling.solve(design, values)
        for got, want in zip(coefficients, (1.0, 2.0, -0.5)):
            self.assertAlmostEqual(got, want, places=10)


class PanelTest(unittest.TestCase):
    """Measurements on the archived development split."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = ceiling.panel("development")

    def test_panel_size(self) -> None:
        """The development split has 100 architectures and four widths."""
        self.assertEqual(len(self.rows), 100)
        self.assertEqual(len({row["width"] for row in self.rows}), 4)

    def test_noise_floor_separates_scales(self) -> None:
        """Pooled scatter exceeds within-width scatter, both are small."""
        floor = ceiling.noise_floor(self.rows)
        self.assertGreater(floor["pooled"], floor["within"])
        self.assertGreater(floor["within"], 0.0)
        self.assertLess(floor["pooled"], 0.2)

    def test_selection_covers_eight_cells(self) -> None:
        """Four caps times two k values."""
        scores = ceiling.score_of(self.rows, "dc")
        result = ceiling.selection(self.rows, scores)
        self.assertEqual(len(result["cells"]), 8)
        self.assertGreater(result["mean"], 0.0)
        self.assertGreaterEqual(result["worst"], result["mean"])

    def test_loo_predictions_are_out_of_fold(self) -> None:
        """Leave-one-out produces one prediction per architecture."""
        predictions = ceiling.loo_predictions(ceiling.FEATURES, self.rows)
        self.assertEqual(len(predictions), len(self.rows))
        self.assertGreater(
            ceiling.rho([-value for value in predictions], self.rows), 0.9)


if __name__ == "__main__":
    unittest.main()
