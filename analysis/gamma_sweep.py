"""Reproduce the depth-exponent sweep that chose gamma = 0.2.

Development split only. For each gamma the script reports the pooled rank
correlation and the mean/worst budgeted Top-k regret over the eight
(cap, k) cells, which is the table in Section 3 of `docs/PROTOCOL.md`.

This is the development record behind the submitted score; it is not a
selection procedure on the final split.

Usage:
    python analysis/gamma_sweep.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis import ceiling  # noqa: E402

GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def main() -> int:
    """Print rho and selection regret for each depth exponent."""
    rows = ceiling.panel("development")
    print(f"{'gamma':>6s} {'rho':>7s} {'mean regret':>12s} {'worst':>7s}")
    for gamma in GRID:
        scores = [row["log_nsc"] - gamma * row["log_L"] for row in rows]
        result = ceiling.selection(rows, scores)
        print(f"{gamma:6.1f} {ceiling.rho(scores, rows):.4f} "
              f"{result['mean']:12.4f} {result['worst']:7.4f}")
    print("gamma = 0.2 is the submitted value; the flat region 0.1-0.3 is the"
          " reported sensitivity.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
