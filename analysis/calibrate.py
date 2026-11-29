"""Estimate the depth exponent instead of hand-selecting it.

Regress log perplexity on log NSC and log depth over the development split:

    log ppl = a + b * log NSC + c * log L

The submitted score is S = log NSC - gamma * log L, which is the predicted
log-perplexity direction rescaled: a higher S predicts a lower ppl exactly when
b < 0, and the implied exponent is gamma = -c / b. The script reports that
estimate with a bootstrap interval over architectures, so the exponent can be
read as a fitted coefficient with uncertainty rather than a swept knob.

Development split only; no final labels are read.

Usage:
    python analysis/calibrate.py
"""
from __future__ import annotations

import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis import ceiling  # noqa: E402

FEATURES = ("log_nsc", "log_L")
REPLICATES = 4000
SEED = 11


def fit_gamma(rows: list[dict[str, float]]) -> dict[str, float]:
    """Least-squares coefficients and the implied exponent for one sample."""
    design = [[1.0] + [row[name] for name in FEATURES] for row in rows]
    values = [row["log_ppl"] for row in rows]
    coefficients = ceiling.solve(design, values)
    intercept, slope_capacity, slope_depth = coefficients
    if slope_capacity >= 0:
        raise ValueError("capacity slope must be negative for the score to make sense")
    return {
        "intercept": intercept,
        "b": slope_capacity,
        "c": slope_depth,
        "gamma": -slope_depth / slope_capacity,
    }


def bootstrap_gamma(rows: list[dict[str, float]],
                    replicates: int = REPLICATES,
                    seed: int = SEED) -> dict[str, float]:
    """Percentile interval for the implied exponent, resampling architectures."""
    rng = random.Random(seed)
    draws = []
    for _ in range(replicates):
        sample = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        try:
            draws.append(fit_gamma(sample)["gamma"])
        except ValueError:
            continue
    draws.sort()
    return {
        "low": draws[int(0.025 * len(draws))],
        "high": draws[int(0.975 * len(draws))],
        "median": statistics.median(draws),
        "replicates": float(len(draws)),
    }


def main() -> int:
    """Print the fitted exponent and its bootstrap interval."""
    rows = ceiling.panel("development")
    point = fit_gamma(rows)
    interval = bootstrap_gamma(rows)
    print(f"log ppl = {point['intercept']:.3f} "
          f"{point['b']:+.3f} log NSC {point['c']:+.3f} log L")
    print(f"implied gamma = -c/b = {point['gamma']:.3f} "
          f"95% CI [{interval['low']:.3f}, {interval['high']:.3f}] "
          f"median {interval['median']:.3f} (reps={int(interval['replicates'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
