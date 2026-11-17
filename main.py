"""Development-split ranking experiment.

Loads only development architectures and their validation perplexity
(``valid_ppl``). This script never opens ``final_labels.json`` and never
reads a ``test_ppl`` field.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def starter_root() -> Path:
    """Locate the NSC starter directory from this file or the process cwd."""
    here = Path(__file__).resolve().parent
    candidates = (
        here,
        here / "neural-spectral-capacity" / "nsc-starter",
        Path.cwd(),
        Path.cwd() / "neural-spectral-capacity" / "nsc-starter",
    )
    for candidate in candidates:
        if (candidate / "nsc.py").is_file() and (candidate / "evaluate.py").is_file():
            return candidate
    raise FileNotFoundError("Could not find nsc.py and evaluate.py")


ROOT: Path = starter_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import correlation, ranks, select_trials  # noqa: E402
from nsc import original_nsc  # noqa: E402

FORBIDDEN_FILES: frozenset[str] = frozenset({"final_labels.json"})
K_VALUES: tuple[int, ...] = (1, 5, 10)
SELECT_SEED: int = 1


def load_json(path: Path) -> Any:
    """Read one allowed JSON file. Held-out label files are rejected by name."""
    if path.name in FORBIDDEN_FILES or "test_ppl" in path.name:
        raise RuntimeError(f"Refusing to read held-out file: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_development_panel() -> tuple[list[float], list[float], list[float]]:
    """Build aligned PPL, NSC, and reported-parameter lists for development."""
    data_dir = ROOT / "data"
    architectures: dict[str, dict[str, Any]] = load_json(data_dir / "architectures.json")
    splits: dict[str, list[str]] = load_json(data_dir / "splits.json")
    resources: dict[str, dict[str, float]] = load_json(data_dir / "resources.json")
    labels: dict[str, dict[str, float]] = load_json(data_dir / "development_labels.json")

    development_ids: list[str] = list(splits["development"])
    if len(development_ids) != 100:
        raise ValueError(f"Expected 100 development configs, found {len(development_ids)}")

    ppls: list[float] = []
    nscs: list[float] = []
    resource_totals: list[float] = []
    for config_id in development_ids:
        ppls.append(float(labels[config_id]["valid_ppl"]))
        nscs.append(float(original_nsc(architectures[config_id])))
        resource_totals.append(float(resources[config_id]["total"]))
    return ppls, nscs, resource_totals


def higher_is_better_ppl_ranks(ppl_ranks: list[float]) -> list[float]:
    """Reverse ascending PPL ranks so a lower perplexity gets a larger rank.

    ``ranks`` gives smaller numbers to smaller inputs. ``original_nsc`` and
    reported ``total`` are higher-is-better, so the PPL rank is reflected
    before ``correlation``. That is the same sign convention as
    ``evaluate.py``, which correlates scores with ``-valid_ppl``.
    """
    panel_size = len(ppl_ranks)
    return [(panel_size + 1) - rank for rank in ppl_ranks]


def require_correlation(x: list[float], y: list[float]) -> float:
    """Return a finite Pearson correlation of two rank vectors."""
    rho = correlation(x, y)
    if rho is None:
        raise ValueError("Spearman correlation is undefined")
    return float(rho)


def topk_regrets(nscs: list[float], ppls: list[float]) -> dict[int, float]:
    """Regret of the k highest-NSC configs against the best PPL in the panel.

    ``select_trials`` picks the k largest scores (ties shuffled) and reports
    mean best PPL minus the minimum PPL in the pool.
    """
    pool: list[int] = list(range(len(ppls)))
    regrets: dict[int, float] = {}
    for k in K_VALUES:
        trial = select_trials(pool, nscs, k, ppls, SELECT_SEED)
        regrets[k] = float(trial["mean_regret"])
    return regrets


def load_expected() -> dict[str, Any]:
    """Load the published development reference next to the starter data."""
    candidates = (
        ROOT / "data" / "expected_development.json",
        ROOT / "expected_development.json",
    )
    for path in candidates:
        if path.is_file():
            payload = load_json(path)
            if not isinstance(payload, dict):
                raise TypeError(f"Expected a JSON object in {path}")
            return payload
    raise FileNotFoundError("expected_development.json was not found")


def main() -> None:
    """Score the development panel, print correlations, regret, and the reference."""
    ppls, nscs, resource_totals = load_development_panel()
    ppl_ranks: list[float] = ranks(ppls)
    nsc_ranks: list[float] = ranks(nscs)
    resource_ranks: list[float] = ranks(resource_totals)
    quality_ranks: list[float] = higher_is_better_ppl_ranks(ppl_ranks)

    nsc_rho: float = require_correlation(nsc_ranks, quality_ranks)
    resource_rho: float = require_correlation(resource_ranks, quality_ranks)
    regrets: dict[int, float] = topk_regrets(nscs, ppls)
    expected: dict[str, Any] = load_expected()
    expected_ranking: dict[str, Any] = expected["ranking"]
    expected_nsc: float = float(expected_ranking["original_nsc"]["spearman_rho"])
    expected_resources: float = float(expected_ranking["reported_parameters"]["spearman_rho"])

    print(f"NSC vs PPL Spearman rho: {nsc_rho:.4f}")
    print(f"resource total vs PPL Spearman rho: {resource_rho:.4f}")
    print(f"expected original_nsc rho: {expected_nsc:.4f}")
    print(f"expected reported_parameters rho: {expected_resources:.4f}")
    print(f"NSC rho minus expected: {nsc_rho - expected_nsc:.4f}")
    print(f"resource rho minus expected: {resource_rho - expected_resources:.4f}")
    for k, regret in regrets.items():
        print(f"k={k} NSC regret: {regret:.4f}")


if __name__ == "__main__":
    main()
