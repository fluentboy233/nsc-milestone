"""Audit: every number in the report's Table 1 must match the result files.

Parses the Markdown table in ``report.md``, recomputes each cell from
``results_development.json`` / ``results_final.json``, and fails if a cell
differs from the committed value beyond its printed rounding. This is the
report-side counterpart of the unit tests: the paper cannot drift away from
the artefacts it cites.

Usage:
    python _tools/check_report_numbers.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report.md"
TOLERANCE = 0.0006  # cells are printed to three decimals

METHOD_KEYS = {
    "Parameters": "reported_parameters",
    "Reported parameters": "reported_parameters",
    "Reference FLOPs": "reference_flops",
    "NSC (ablation)": "original_nsc",
    "DC-NSC (ours)": "student",
    "Random": "random",
}
COLUMNS = ("rho dev", "rho final", "tau-b dev", "tau-b final",
           "ctrl-tau dev", "ctrl-tau final", "regret dev", "regret final")


def load(name: str) -> dict:
    """Read one evaluator output file."""
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def mean_regret(data: dict, key: str) -> float:
    """Mean Top-k regret over the eight (cap, k) cells."""
    values = [cell["methods"][key]["mean_regret"] for cell in data["selection"]]
    return sum(values) / len(values)


def expected(split: dict) -> dict[str, dict[str, float]]:
    """Recompute every Table 1 cell for one split."""
    out: dict[str, dict[str, float]] = {}
    for label, key in METHOD_KEYS.items():
        row = {"regret": mean_regret(split, key)}
        if key != "random":
            stats = split["ranking"][key]
            row["rho"] = stats["spearman_rho"]
            row["tau"] = stats["all_pairs"]["tau_b"]
            row["ctrl"] = stats["size_controlled_pairs"]["tau_b"]
        out[label] = row
    return out


def parse_table() -> list[list[str]]:
    """Return the nine-column data rows of the report's Table 1."""
    rows = []
    for line in REPORT.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) == 9 and cells[0] in METHOD_KEYS:
            rows.append(cells)
    return rows


def metric_of(column: str) -> str:
    """Map a column label to the metric key used above."""
    if column.startswith("rho"):
        return "rho"
    if column.startswith("tau"):
        return "tau"
    if column.startswith("ctrl"):
        return "ctrl"
    return "regret"


def main() -> int:
    """Compare each parsed cell against the recomputed value."""
    expectation = {
        "dev": expected(load("results_development.json")),
        "final": expected(load("results_final.json")),
    }
    rows = parse_table()
    failures = 0
    for row in rows:
        label, values = row[0], row[1:]
        for column, printed in zip(COLUMNS, values):
            if printed in ("—", "-", ""):
                continue
            split = "dev" if column.endswith("dev") else "final"
            reference = expectation[split][label].get(metric_of(column))
            if reference is None:
                print(f"FAIL {label} / {column}: no reference value")
                failures += 1
            elif abs(float(printed) - reference) > TOLERANCE:
                print(f"FAIL {label} / {column}: report {printed} vs "
                      f"computed {reference:.6f}")
                failures += 1
    if failures:
        print(f"{failures} mismatched cells")
        return 1
    print(f"OK: {len(rows)} table rows match the committed results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
