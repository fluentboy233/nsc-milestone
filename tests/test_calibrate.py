"""Tests for the exponent estimator.

Run from the repository root:

    python -m unittest discover -s tests

The estimator is just least squares, so a synthetic panel with a known exponent
must be recovered exactly; on the real panel the capacity slope must be
negative, otherwise the score direction would be meaningless.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis import calibrate, ceiling  # noqa: E402


def synthetic(gamma: float, count: int = 40) -> list[dict[str, float]]:
    """Build rows whose implied exponent is exactly `gamma`."""
    rows = []
    for index in range(count):
        log_nsc = 5.0 + 0.1 * index
        log_l = 1.0 + 0.02 * (index % 15)
        rows.append({
            "log_nsc": log_nsc,
            "log_L": log_l,
            "log_ppl": 7.0 - 0.25 * log_nsc + 0.25 * gamma * log_l,
        })
    return rows


class FitGammaTest(unittest.TestCase):
    """The implied exponent gamma = -c / b."""

    def test_recovers_known_exponent(self) -> None:
        """A synthetic panel with gamma = 0.4 is recovered exactly."""
        result = calibrate.fit_gamma(synthetic(0.4))
        self.assertAlmostEqual(result["b"], -0.25, places=8)
        self.assertAlmostEqual(result["gamma"], 0.4, places=8)

    def test_bootstrap_interval_contains_truth(self) -> None:
        """The percentile interval of a noiseless panel collapses near 0.4."""
        interval = calibrate.bootstrap_gamma(synthetic(0.4), replicates=60)
        self.assertLess(interval["low"], 0.4 + 1e-9)
        self.assertGreater(interval["high"], 0.4 - 1e-9)

    def test_rejects_positive_capacity_slope(self) -> None:
        """A positive capacity slope means the score direction is wrong."""
        rows = [{"log_nsc": 0.0, "log_L": 0.0, "log_ppl": 1.0},
                {"log_nsc": 1.0, "log_L": 0.0, "log_ppl": 1.5},
                {"log_nsc": 0.0, "log_L": 1.0, "log_ppl": 1.1}]
        with self.assertRaises(ValueError):
            calibrate.fit_gamma(rows)

    def test_archived_panel_gives_plausible_exponent(self) -> None:
        """On the real panel the exponent is positive and finite."""
        result = calibrate.fit_gamma(ceiling.panel("development"))
        self.assertLess(result["b"], 0.0)
        self.assertGreater(result["gamma"], 0.0)
        self.assertTrue(math.isfinite(result["gamma"]))


if __name__ == "__main__":
    unittest.main()
