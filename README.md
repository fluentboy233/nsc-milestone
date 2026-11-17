# Neural Spectral Capacity (NSC) Evaluation Milestone

Training-free comparison of Neural Spectral Capacity and reported parameter count as proxies for Transformer validation perplexity. This milestone reports development-split results only.

English | [简体中文](README.zh.md)

## Results at a glance

| Proxy | Spearman rho vs `valid_ppl` (development, n=100) | Top-1 / 5 / 10 NSC regret |
| --- | ---: | ---: |
| Reported parameter total | 0.7279 | — |
| `original_nsc` | **0.9697** | **0.0000 / 0.0000 / 0.0000** |

![Ranking Comparison](ranking_comparison.png)

*Figure 1.* Validation perplexity against reported parameter total (left) and `original_nsc` (right, log axis). The least-squares trendline follows `log(NSC)` on the right. Regenerate with `python plot_results.py`; the write-up is in [`milestone_report.md`](milestone_report.md).

## Environment

- Python 3.10 or later
- Standard library only for the checks and the experiment; no installation step
- `matplotlib` is needed only to redraw `ranking_comparison.png`

## Layout

| Path | Role |
| --- | --- |
| `neural-spectral-capacity/nsc-starter/check_starter.py` | Checks the Marchenko–Pastur identities, numerical convergence, reorder invariance, rank and selection helpers, the 200-configuration split, and data hashes. |
| `main.py` | Development-split ranking experiment: Spearman correlation and Top-k regret. |
| `plot_results.py` | Draws the two-panel resource-versus-NSC scatter and writes `ranking_comparison.png`. Needs `matplotlib`. |
| `ranking_comparison.png` | Figure 1: development perplexity against both proxies. |
| `neural-spectral-capacity/nsc-starter/data/` | Architectures, splits, resources, and development labels. The experiment reads `valid_ppl` only. |

`milestone_report.md` is the written milestone draft; `README.zh.md` is this file in Chinese.

## How to run

Commands below assume the project root as the starting directory.

### 1. Check the mathematics and the data

```sh
python neural-spectral-capacity/nsc-starter/check_starter.py
```

The same command can be run as `python check_starter.py` after changing into `neural-spectral-capacity/nsc-starter/`.

Expected output begins with:

```text
PASS: MP identities/convergence, reorder controls, resource arithmetic,
rank ties, selection, 200 configurations, split separation and data hashes.
```

### 2. Run the development-split experiment

```sh
python main.py
```

Expected lines include:

```text
NSC vs PPL Spearman rho: 0.9697
resource total vs PPL Spearman rho: 0.7279
```

Both values match the published development reference (`NSC rho minus expected: 0.0000` and `resource rho minus expected: 0.0000`). On the full development pool, Top-1, Top-5, and Top-10 NSC regret are `0.0000`.

### 3. Regenerate the figure (optional)

```sh
python plot_results.py
```

This rewrites `ranking_comparison.png` in the working directory. It reuses `load_development_panel()` from `main.py`, so it reads the same development rows and no held-out label file.

## Data isolation

Development and final configurations are disjoint. `main.py` loads `development_labels.json` and uses only `valid_ppl`. It refuses to open `final_labels.json` or any path whose name contains `test_ppl`. Final labels are not used in this milestone.
