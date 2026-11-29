"""Within-width control for the matched-size claim in the report.

The size-controlled pair statistic is a pairwise version of "does capacity
still discriminate at matched size?". This script gives the group-level
version: split each panel into its four hidden-width groups
(64/128/256/512), correlate scores with perplexity inside each group, and
report the mean and median of the four per-group rho values.

Development and final splits are read separately; the final split is not used
for any choice here, only reported.

Usage:
    python _tools/within_width_control.py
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

from evaluate import correlation, ranks  # noqa: E402
from nsc import original_nsc  # noqa: E402

DATA = STARTER / "data"
GAMMA = 0.2


def panel(split: str) -> list[dict[str, float]]:
    """Return per-architecture width, perplexity, NSC and DC-NSC scores."""
    configs = json.loads((DATA / "architectures.json").read_text())
    splits = json.loads((DATA / "splits.json").read_text())
    labels = json.loads((DATA / (split + "_labels.json")).read_text())
    field = "valid_ppl" if split == "development" else "test_ppl"
    rows = []
    for config_id in splits[split]:
        config = configs[config_id]
        nsc = original_nsc(config)
        rows.append({
            "width": config["d_model"],
            "ppl": labels[config_id][field],
            "nsc": nsc,
            "dc": math.log(nsc) - GAMMA * math.log(config["n_layer"]),
        })
    return rows


def main() -> int:
    """Print per-width and averaged rank correlations for both splits."""
    for split in ("development", "final"):
        rows = panel(split)
        print(f"\n{split}")
        for key in ("nsc", "dc"):
            rhos = []
            for width in sorted({row["width"] for row in rows}):
                group = [row for row in rows if row["width"] == width]
                rho = correlation(ranks([row[key] for row in group]),
                                  ranks([-row["ppl"] for row in group]))
                rhos.append(rho)
                print(f"  {key:3s} d={width:4d} n={len(group):2d} rho={rho:+.3f}")
            print(f"  {key:3s} mean={statistics.mean(rhos):+.3f} "
                  f"median={statistics.median(rhos):+.3f}")
    print("\nPooled rho is in results_{development,final}.json "
          "(original_nsc and student rows).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
