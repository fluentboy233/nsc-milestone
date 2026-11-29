"""Build the two figures used in the final project report.

Figure 1 (ranking): development perplexity against NSC, and the depth
diagnostic that motivates the calibration.
Figure 2 (selection): Top-1 regret under a parameter cap on both splits.

Run after ``evaluate.py`` has written ``results_development.json`` and
``results_final.json``:

    python plot_report_figures.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
STARTER = ROOT / "neural-spectral-capacity" / "nsc-starter"
sys.path.insert(0, str(STARTER))

from evaluate import correlation, ranks  # noqa: E402
from nsc import original_nsc  # noqa: E402

DATA = STARTER / "data"
METHOD_STYLE = {
    "original_nsc": ("NSC", "#111111", "o", "-"),
    "student": ("DC-NSC", "#c0392b", "s", "-"),
    "reported_parameters": ("Parameters", "#2e86c1", "^", "--"),
    "reference_flops": ("Reference FLOPs", "#7d3c98", "D", ":"),
    "random": ("Random", "#95a5a6", "x", ":"),
}


def load_panel(split: str):
    """Return (ppl, nsc, depth, params) for one split."""
    configs = json.loads((DATA / "architectures.json").read_text())
    resources = json.loads((DATA / "resources.json").read_text())
    splits = json.loads((DATA / "splits.json").read_text())
    labels = json.loads((DATA / (split + "_labels.json")).read_text())
    field = "valid_ppl" if split == "development" else "test_ppl"
    ppl, nsc, depth, params = [], [], [], []
    for cid in splits[split]:
        config = configs[cid]
        ppl.append(labels[cid][field])
        nsc.append(original_nsc(config))
        depth.append(config["n_layer"])
        params.append(resources[cid]["total"])
    return ppl, nsc, depth, params


def fit(x, y):
    """Ordinary least squares slope and intercept of y on x."""
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((v - mx) ** 2 for v in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    slope = sxy / sxx
    return slope, my - slope * mx


def figure_ranking():
    """Scatter of perplexity against NSC plus the depth residual diagnostic."""
    ppl, nsc, depth, _ = load_panel("development")
    log_nsc = [math.log(v) for v in nsc]
    log_ppl = [math.log(v) for v in ppl]

    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=300)

    left = axes[0]
    scatter = left.scatter(nsc, ppl, c=depth, cmap="viridis", s=16,
                           linewidths=0, alpha=0.9)
    slope, intercept = fit(log_nsc, ppl)
    xs = [min(nsc), max(nsc)]
    left.plot(xs, [intercept + slope * math.log(v) for v in xs],
              color="#c0392b", linewidth=1.1)
    left.set_xscale("log")
    left.set_xlabel("NSC (log scale)", fontsize=8)
    left.set_ylabel("Validation perplexity", fontsize=8)
    left.set_title("(a) NSC ranks development perplexity", fontsize=8)
    left.tick_params(labelsize=7)
    colorbar = figure.colorbar(scatter, ax=left, pad=0.02, fraction=0.05)
    colorbar.set_label("depth", fontsize=7)
    colorbar.ax.tick_params(labelsize=6)

    right = axes[1]
    slope_fit, intercept_fit = fit(log_nsc, log_ppl)
    residual = [v - (intercept_fit + slope_fit * u) for u, v in zip(log_nsc, log_ppl)]
    right.scatter(depth, residual, s=16, color="#2e86c1", linewidths=0,
                  alpha=0.85)
    slope_r, intercept_r = fit(depth, residual)
    levels = sorted(set(depth))
    right.plot(levels, [intercept_r + slope_r * v for v in levels],
               color="#111111", linewidth=1.1)
    right.axhline(0.0, color="#999999", linewidth=0.7, linestyle=":")
    rho = correlation(ranks(depth), ranks(residual))
    right.set_xlabel("Number of layers", fontsize=8)
    right.set_ylabel("Residual of log perplexity", fontsize=8)
    right.set_title(f"(b) Depth bias at equal NSC (rho = {rho:+.2f})", fontsize=8)
    right.tick_params(labelsize=7)

    figure.tight_layout(pad=0.4)
    figure.savefig(ROOT / "fig1_ranking.png", bbox_inches="tight")
    plt.close(figure)
    print("wrote fig1_ranking.png")


def figure_selection():
    """Top-1 regret against the parameter cap on both splits."""
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), dpi=300,
                                sharey=True)
    plotted = ("original_nsc", "student", "reported_parameters", "random")
    handles = []
    for axis, split, title in zip(
        axes, ("development", "final"),
        ("(a) Development split", "(b) Final split"),
    ):
        data = json.loads((ROOT / f"results_{split}.json").read_text())
        for method in plotted:
            label, colour, marker, style = METHOD_STYLE[method]
            caps, regrets = [], []
            for cell in data["selection"]:
                if cell["k"] != 1:
                    continue
                entry = cell["methods"][method]
                caps.append(cell["parameter_cap"] / 1e6)
                regrets.append(entry["mean_regret"])
            line, = axis.plot(caps, regrets, marker=marker, color=colour,
                              linestyle=style, linewidth=1.1, markersize=3.2,
                              label=label)
            handles.append(line)
        axis.set_xlabel("Parameter cap (millions)", fontsize=8)
        axis.set_title(title, fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(True, linewidth=0.3, alpha=0.5)
        axis.set_xticks([10, 20, 30, 50])
    axes[0].set_ylabel("Top-1 regret (perplexity)", fontsize=8)
    figure.legend(handles[:4], [h.get_label() for h in handles[:4]],
                  loc="lower center", ncol=4, frameon=False, fontsize=7,
                  bbox_to_anchor=(0.5, -0.06))
    figure.tight_layout(pad=0.4)
    figure.savefig(ROOT / "fig2_selection.png", bbox_inches="tight")
    plt.close(figure)
    print("wrote fig2_selection.png")


if __name__ == "__main__":
    figure_ranking()
    figure_selection()
