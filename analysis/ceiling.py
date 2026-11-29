"""How much can any specification-only score gain on this panel?

Three measurements, all on the development split:

1. **Noise floor.** Regress log perplexity on log NSC and look at the residual
   standard deviation, pooled and inside a hidden-width group. This is the
   scatter the label carries once the specification is already accounted for.
2. **Regret in noise units.** Express each budgeted Top-k regret as a multiple
   of that standard deviation, so a selection error can be compared with the
   label noise it has to beat.
3. **Feature bound.** Fit a linear calibration of log perplexity on four
   specification features with leave-one-out predictions (the model never sees
   the architecture it scores) and report its rank correlation and selection
   regret. This bounds what added features can buy. It is *not* a submitted
   method: the calibration is supervised and therefore not training-free.

Usage:
    python analysis/ceiling.py
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER = ROOT / "neural-spectral-capacity" / "nsc-starter"
sys.path.insert(0, str(STARTER))

from evaluate import (  # noqa: E402
    BUDGETS,
    K_VALUES,
    correlation,
    ranks,
    select_trials,
)
from nsc import original_nsc  # noqa: E402

DATA = STARTER / "data"
GAMMA = 0.2
FEATURES = ("log_nsc", "log_d", "log_L", "log_ratio")


def panel(split: str) -> list[dict[str, float]]:
    """Load one split with the features and outcomes used below."""
    configs = json.loads((DATA / "architectures.json").read_text())
    splits = json.loads((DATA / "splits.json").read_text())
    labels = json.loads((DATA / (split + "_labels.json")).read_text())
    resources = json.loads((DATA / "resources.json").read_text())
    field = "valid_ppl" if split == "development" else "test_ppl"
    rows = []
    for config_id in splits[split]:
        config = configs[config_id]
        heads = config["n_head"]
        inner = config["d_inner"]
        heads = [heads] * config["n_layer"] if isinstance(heads, int) else heads
        inner = [inner] * config["n_layer"] if isinstance(inner, int) else inner
        width = config["d_model"]
        nsc = original_nsc(config)
        rows.append({
            "ppl": labels[config_id][field],
            "log_ppl": math.log(labels[config_id][field]),
            "nsc": nsc,
            "log_nsc": math.log(nsc),
            "log_d": math.log(width),
            "log_L": math.log(config["n_layer"]),
            "log_ratio": math.log(statistics.mean(inner) / width),
            "total": resources[config_id]["total"],
            "width": width,
        })
    return rows


def solve(design: list[list[float]], values: list[float]) -> list[float]:
    """Least-squares coefficients for a small design matrix (Gaussian elimination)."""
    size = len(design[0])
    matrix = [[sum(point[a] * point[b] for point in design) for b in range(size)]
              for a in range(size)]
    vector = [sum(point[a] * value for point, value in zip(design, values))
              for a in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(matrix[r][column]))
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        vector[column], vector[pivot] = vector[pivot], vector[column]
        for row in range(column + 1, size):
            factor = matrix[row][column] / matrix[column][column]
            for k in range(column, size):
                matrix[row][k] -= factor * matrix[column][k]
            vector[row] -= factor * vector[column]
    coefficients = [0.0] * size
    for row in range(size - 1, -1, -1):
        known = sum(matrix[row][k] * coefficients[k] for k in range(row + 1, size))
        coefficients[row] = (vector[row] - known) / matrix[row][row]
    return coefficients


def ols(features: tuple[str, ...], rows: list[dict[str, float]]) -> list[float]:
    """Predictions of log perplexity from an in-sample linear fit."""
    design = [[1.0] + [row[name] for name in features] for row in rows]
    coefficients = solve(design, [row["log_ppl"] for row in rows])
    return [sum(c * value for c, value in zip(coefficients, point))
            for point in design]


def loo_predictions(features: tuple[str, ...],
                    rows: list[dict[str, float]]) -> list[float]:
    """Leave-one-out predictions of log perplexity under a linear model."""
    predictions = []
    for held_out in range(len(rows)):
        train = rows[:held_out] + rows[held_out + 1:]
        design = [[1.0] + [row[name] for name in features] for row in train]
        coefficients = solve(design, [row["log_ppl"] for row in train])
        point = [1.0] + [rows[held_out][name] for name in features]
        predictions.append(sum(c * value for c, value in zip(coefficients, point)))
    return predictions


def residuals(rows: list[dict[str, float]]) -> list[float]:
    """Residuals of log perplexity after a log-NSC fit on the given rows."""
    predictions = ols(("log_nsc",), rows)
    return [row["log_ppl"] - prediction
            for row, prediction in zip(rows, predictions)]


def noise_floor(rows: list[dict[str, float]]) -> dict[str, float]:
    """Pooled and within-width residual standard deviations."""
    pooled = statistics.pstdev(residuals(rows))
    within: list[float] = []
    for width in sorted({row["width"] for row in rows}):
        group = [row for row in rows if row["width"] == width]
        within.extend(residuals(group))
    return {"pooled": pooled, "within": statistics.pstdev(within)}


def score_of(rows: list[dict[str, float]], kind: str) -> list[float]:
    """Higher-is-better score for one of the two submitted variants."""
    if kind == "nsc":
        return [row["log_nsc"] for row in rows]
    if kind == "dc":
        return [row["log_nsc"] - GAMMA * row["log_L"] for row in rows]
    raise ValueError(f"unknown score: {kind}")


def selection(rows: list[dict[str, float]],
              scores: list[float]) -> dict[str, object]:
    """Mean/worst regret plus each cell's regret and log-gap over the oracle."""
    ppl = [row["ppl"] for row in rows]
    total = [row["total"] for row in rows]
    cells = []
    for budget in BUDGETS:
        pool = [i for i, size in enumerate(total) if size <= budget]
        for k in K_VALUES:
            trial = select_trials(pool, scores, k, ppl, 202627 + budget + k)
            pick = max(pool, key=lambda i: scores[i])
            oracle = min(pool, key=lambda i: ppl[i])
            cells.append({
                "budget": budget,
                "k": k,
                "regret": trial["mean_regret"],
                "log_gap": math.log(ppl[pick] / ppl[oracle]),
            })
    regrets = [cell["regret"] for cell in cells]
    return {"mean": sum(regrets) / len(regrets), "worst": max(regrets),
            "cells": cells}


def rho(scores: list[float], rows: list[dict[str, float]]) -> float | None:
    """Spearman correlation of a score with negative perplexity."""
    return correlation(ranks(scores), ranks([-row["ppl"] for row in rows]))


def main() -> int:
    """Print the three measurements for the development split."""
    rows = panel("development")
    floor = noise_floor(rows)
    print(f"noise floor: pooled sd={floor['pooled']:.4f} "
          f"within-width sd={floor['within']:.4f}")

    dc = selection(rows, score_of(rows, "dc"))
    worst_cell = max(dc["cells"], key=lambda cell: cell["log_gap"])
    print(f"largest DC-NSC cell: {worst_cell['regret']:.2f} perplexity "
          f"({worst_cell['budget'] / 1e6:.0f}M, k={worst_cell['k']}), "
          f"log gap={worst_cell['log_gap']:.3f} "
          f"= {worst_cell['log_gap'] / floor['pooled']:.1f} pooled sigma "
          f"= {worst_cell['log_gap'] / floor['within']:.1f} within-width sigma")

    for kind, label in (("nsc", "NSC"), ("dc", "DC-NSC")):
        result = selection(rows, score_of(rows, kind))
        print(f"{label:7s} rho={rho(score_of(rows, kind), rows):.4f} "
              f"mean regret={result['mean']:.4f} worst={result['worst']:.4f}")

    predictions = [-value for value in loo_predictions(FEATURES, rows)]
    result = selection(rows, predictions)
    print(f"feature bound (LOO, {len(FEATURES)} features): "
          f"rho={rho(predictions, rows):.4f} "
          f"mean regret={result['mean']:.4f} worst={result['worst']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
