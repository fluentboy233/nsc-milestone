"""Paired bootstrap confidence interval for the DC-NSC rank gain.

The unit of resampling is the architecture, as the course protocol prescribes:
the harness gives every architecture one recorded endpoint, so the resampling
distribution describes how much the reported Spearman difference could move if
a different, equally sized sample of architectures had been archived. It is
not training-seed uncertainty.

Development and final splits are resampled separately; neither run touches the
other's labels.

Usage:
    python _tools/bootstrap_ci.py
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER = ROOT / "neural-spectral-capacity" / "nsc-starter"
sys.path.insert(0, str(STARTER))

from evaluate import correlation, ranks  # noqa: E402
from nsc import original_nsc  # noqa: E402

DATA = STARTER / "data"
GAMMA = 0.2
REPLICATES = 4000
SEED = 7


def panel(split: str) -> tuple[list[float], list[float], list[float]]:
    """Return aligned perplexity, baseline NSC and DC-NSC scores for a split."""
    configs = json.loads((DATA / "architectures.json").read_text())
    splits = json.loads((DATA / "splits.json").read_text())
    labels = json.loads((DATA / (split + "_labels.json")).read_text())
    field = "valid_ppl" if split == "development" else "test_ppl"
    ppl, baseline, calibrated = [], [], []
    for config_id in splits[split]:
        config = configs[config_id]
        nsc = original_nsc(config)
        ppl.append(labels[config_id][field])
        baseline.append(nsc)
        calibrated.append(math.log(nsc) - GAMMA * math.log(config["n_layer"]))
    return ppl, baseline, calibrated


def spearman(scores: list[float], ppl: list[float]) -> float | None:
    """Rank correlation of scores against negative perplexity (higher is better)."""
    return correlation(ranks(scores), ranks([-value for value in ppl]))


def bootstrap(ppl, baseline, calibrated, replicates: int = REPLICATES,
              seed: int = SEED) -> dict[str, float]:
    """Percentile interval for the paired difference in Spearman rho."""
    rng = random.Random(seed)
    size = len(ppl)
    differences = []
    for _ in range(replicates):
        draws = [rng.randrange(size) for _ in range(size)]
        sample_ppl = [ppl[i] for i in draws]
        base = spearman([baseline[i] for i in draws], sample_ppl)
        ours = spearman([calibrated[i] for i in draws], sample_ppl)
        if base is not None and ours is not None:
            differences.append(ours - base)
    differences.sort()
    low = differences[int(0.025 * len(differences))]
    high = differences[int(0.975 * len(differences)) - 1]
    return {
        "low": low,
        "high": high,
        "mean": sum(differences) / len(differences),
        "positive": sum(1 for value in differences if value > 0) / len(differences),
        "replicates": float(len(differences)),
    }


def main() -> int:
    """Print the point estimate and interval for both splits."""
    for split in ("development", "final"):
        ppl, baseline, calibrated = panel(split)
        point = spearman(calibrated, ppl) - spearman(baseline, ppl)
        interval = bootstrap(ppl, baseline, calibrated)
        print(f"{split:12s} rho NSC={spearman(baseline, ppl):.4f} "
              f"DC-NSC={spearman(calibrated, ppl):.4f} delta={point:+.4f}")
        print(f"{'':12s} 95% CI [{interval['low']:+.4f}, {interval['high']:+.4f}]  "
              f"P(delta>0)={interval['positive']:.2f}  "
              f"reps={int(interval['replicates'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
