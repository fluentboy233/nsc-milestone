# Depth-Calibrated Neural Spectral Capacity (DC-NSC)

Training-free proxy for Transformer language-model quality, evaluated on the
200-architecture panel supplied with CS5491. The repository contains the
scorer, the frozen evaluation harness, the two result files, the figures and
the final report.

**Final report:** [`Project_Report.pdf`](Project_Report.pdf) (source:
[`report.md`](report.md)).
**Repository state graded:** tag `final`. The scorer that produced the
final-split results is pinned separately at tag `frozen` (commit `61e2efa`);
see `docs/PROTOCOL.md` §2.1.

## Method in one paragraph

NSC scores an architecture from its specification alone: it sums, over layers,
the Marchenko–Pastur estimate of the additive reference capacity of the Q/K/V,
attention-output and feed-forward projections. Capacity is additive in the
number of layers while the benefit of an extra layer is not, so at equal
capacity deeper stacks train worse than the score predicts (residual of log
perplexity against depth: Spearman rho = +0.33 on the development split).
DC-NSC divides out a power of the depth:

    S(x) = log NSC(x) - gamma * log n_layer,   gamma = 0.2

`gamma` was selected on the development split only. Setting `gamma = 0`
recovers the baseline exactly, which is what the ablation returns. The scorer
sees only the architecture configuration: no label files, no architecture IDs.

## Results

Rank correlation with trained perplexity, and mean Top-k regret over the eight
(parameter cap, k) cells of the harness protocol (caps 10M/20M/30M/50M, k = 1
and 3).

| Method | rho dev | rho final | size-controlled tau dev | size-controlled tau final | regret dev | regret final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reported parameters | 0.728 | 0.742 | 0.133 | 0.276 | 0.694 | 2.455 |
| Reference FLOPs | 0.968 | 0.965 | 0.622 | 0.330 | 0.958 | 0.885 |
| NSC (ablation) | 0.970 | 0.966 | 0.622 | 0.330 | 0.969 | 0.885 |
| DC-NSC (this repository) | 0.972 | 0.971 | 0.600 | 0.308 | 0.726 | 0.849 |
| Random selection | — | — | — | — | 10.563 | 10.059 |

## Layout

| Path | Role |
| --- | --- |
| `neural-spectral-capacity/nsc-starter/student_score.py` | The method: `score()` (DC-NSC) and `ablation()` (gamma = 0). |
| `neural-spectral-capacity/nsc-starter/evaluate.py` | Harness: rank correlations, size-controlled pairs, capped Top-k selection with 200 fixed-seed tie trials. |
| `neural-spectral-capacity/nsc-starter/nsc.py` | MP quadrature, per-layer and original NSC, resource estimates. |
| `neural-spectral-capacity/nsc-starter/check_starter.py` | Numerical and data-integrity checks. |
| `neural-spectral-capacity/nsc-starter/data/` | Architectures, splits, resources, development and final labels. |
| *Provenance* | `nsc.py`, `evaluate.py`, `check_starter.py` and `data/` are supplied with the course and left unmodified; see `docs/PROTOCOL.md` §2.2. |
| `results_development.json`, `results_final.json` | Full harness output used in the report. |
| `plot_report_figures.py` | Builds `fig1_ranking.png` and `fig2_selection.png` from those files. |
| `report.md`, `Project_Report.pdf` | Report source and submitted PDF. |
| `main.py` | Development-split quick check: Spearman rho and Top-1/5/10 regret on the unrestricted pool. |
| `tests/test_student_score.py` | Property tests: the ablation equals the baseline, the score matches its closed form, depth gains are sublinear, bad depth is rejected. |
| `analysis/ceiling.py` | Noise floor, regret in sigma units and the leave-one-out feature bound behind the report's Ceiling paragraph. |
| `analysis/gamma_sweep.py` | Reproduces the development sweep that chose `gamma = 0.2`. |
| `analysis/calibrate.py` | Estimates the exponent by regression (`gamma` = 0.27, 95% interval [0.15, 0.38]). |
| `_tools/bootstrap_ci.py` | Paired bootstrap over architectures for the rho gain reported in the report. |
| `_tools/check_report_numbers.py` | Recomputes every cell of Table 1 from the result files and fails on a mismatch. |
| `docs/PROTOCOL.md` | Boundaries, decision log (including rejected alternatives), controls and threats to validity. |
| `_tools/` | PDF builders for the report (`md2pdf.py`, `build_report_pdf.py`); not needed to reproduce the experiments. |
| `requirements.txt` | `matplotlib`, needed only to redraw the two figures. |

## Environment

- Python 3.10 or later. The checks, the harness and the scorer use the
  standard library only, so steps 1-3 below need no installation.
- `matplotlib` (see `requirements.txt`) is needed only to redraw the two
  figures: `pip install -r requirements.txt`.
- No API key, model download or GPU is involved. Total runtime of all nine
  steps is under 20 s on an ordinary laptop; per-step timings are given below.

## Reproducing every number in the report

Run from the repository root. On a 2023 laptop (Python 3.10, CPU only) the
nine steps take about 1 s, 2 s, 2 s, 2 s, 4 s, 5 s, 1 s, 3 s and 2 s respectively; every
step is deterministic, so re-running them rewrites the committed files byte for
byte (the evaluator JSON differs only in its wall-clock `scoring_seconds`).

### 1. Check the mathematics and the data

```sh
python neural-spectral-capacity/nsc-starter/check_starter.py
```

Expected output begins with `PASS: MP identities/convergence, reorder
controls, resource arithmetic, rank ties, selection, 200 configurations, split
separation and data hashes.`

### 2. Scorer tests

```sh
python -m unittest discover -s tests
```

Fifteen property tests across two files: the ablation equals the baseline on all
200 architectures, `score()` matches its closed form, doubling the depth raises
the score by exactly `0.8 log 2` for a fixed per-layer configuration, a zero
layer count is rejected, every archived configuration receives a finite score,
and the exponent estimator recovers a known synthetic exponent. Takes about 1 s.

### 3. Development split (the only split used for design choices)

```sh
cd neural-spectral-capacity/nsc-starter
python evaluate.py --split development --output ../../results_development.json
cd ../..
```

Expected ranking lines:

```text
original_nsc         rho=  0.969745 tau=  0.861414 controlled_tau=  0.622222
student              rho=  0.972397 tau=  0.870303 controlled_tau=  0.600000
ablation             rho=  0.969745 tau=  0.861414 controlled_tau=  0.622222
reported_parameters  rho=  0.727873 tau=  0.575758 controlled_tau=  0.133333
```

### 4. Final split (frozen; run once for the report)

```sh
cd neural-spectral-capacity/nsc-starter
python evaluate.py --split final --output ../../results_final.json
cd ../..
```

Expected ranking lines:

```text
original_nsc         rho=  0.965941 tau=  0.843232 controlled_tau=  0.329730
student              rho=  0.970813 tau=  0.858182 controlled_tau=  0.308108
reported_parameters  rho=  0.741854 tau=  0.589495 controlled_tau=  0.275676
```

### 5. Figures

```sh
python plot_report_figures.py
```

Rewrites `fig1_ranking.png` (perplexity against NSC, plus the depth-residual
diagnostic) and `fig2_selection.png` (Top-1 regret against the parameter cap,
both splits).

### 6. Controls: rank-gain interval and within-width check

```sh
python _tools/bootstrap_ci.py
python _tools/within_width_control.py
```

Resamples the 100 architectures of each split with replacement (4000 draws,
seed 7) and reports the percentile interval of the rho difference:

```text
development  rho NSC=0.9697 DC-NSC=0.9724 delta=+0.0027
             95% CI [-0.0094, +0.0146]  P(delta>0)=0.70  reps=4000
final        rho NSC=0.9659 DC-NSC=0.9708 delta=+0.0049
             95% CI [-0.0053, +0.0163]  P(delta>0)=0.85  reps=4000
```

Both intervals include zero, which is why the report treats the gain as small
rather than significant. Takes about 5 s.

The second command splits each panel by hidden width and correlates inside each
group. Expected summary lines:

```text
nsc mean=+0.933 median=+0.929      (development)
dc  mean=+0.931 median=+0.924
nsc mean=+0.848 median=+0.907      (final)
dc  mean=+0.840 median=+0.897
```

Capacity therefore keeps most of its ranking power inside a single width, so
the pooled correlation is not width in disguise. Takes about 1 s.

### 7. Report PDF (optional)

```sh
python _tools/build_report_pdf.py
```

Rewrites `Project_Report.pdf` from `report.md` at A4, Times New Roman 12 pt,
2.5 cm margins. Needs a Chromium-based browser (Edge or Chrome) for the print.

### 8. Audit the paper against the artefacts

```sh
python _tools/check_report_numbers.py
```

Recomputes every cell of Table 1 from `results_development.json` and
`results_final.json` and fails if a printed value disagrees beyond its
rounding. Expected output: `OK: 5 table rows match the committed results`.
Takes about 1 s. `docs/PROTOCOL.md` records the rest of the protocol — scope,
decision log with the alternatives that were rejected, controls and threats to
validity.

### 9. Ceiling analysis and the development decision log

```sh
python analysis/ceiling.py
python analysis/gamma_sweep.py
python analysis/calibrate.py
```

Expected output:

```text
noise floor: pooled sd=0.0850 within-width sd=0.0410
largest DC-NSC cell: 3.17 perplexity (20M, k=1), log gap=0.101 = 1.2 pooled sigma = 2.5 within-width sigma
NSC     rho=0.9697 mean regret=0.9686 worst=3.1748
DC-NSC  rho=0.9724 mean regret=0.7260 worst=3.1748
feature bound (LOO, 4 features): rho=0.9787 mean regret=0.8559 worst=3.1748
```

This is the evidence behind the report's Ceiling paragraph: the label's own
scatter (0.041-0.085 in log units) is larger than the differences between the
scores, and even a supervised four-feature calibration reaches only rho 0.979
without improving selection.

The second command reproduces the development sweep that chose `gamma = 0.2`:

```text
 gamma     rho  mean regret   worst
   0.0 0.9697       0.9686  3.1748
   0.1 0.9715       0.7260  3.1748
   0.2 0.9724       0.7260  3.1748
   0.3 0.9703       0.7260  3.1748
   0.4 0.9686       0.8609  3.1748
   0.5 0.9580       1.0577  3.1748
```

The third estimates the same exponent by regression instead of sweeping it:

```text
log ppl = 5.446 -0.260 log NSC +0.069 log L
implied gamma = -c/b = 0.266 95% CI [0.149, 0.375] median 0.267 (reps=4000)
```

The swept value lies inside that interval, so the exponent is a fitted
coefficient with uncertainty rather than an arbitrary choice. All three take
about 4 s.

## Data isolation

Development and final configurations are disjoint and share no identifiers.
All design choices — including `gamma` — were made on the development split
with validation perplexity only. The final split (`test_ppl`) was scored only
after the scorer was frozen; the committed `results_final.json` is that run,
and the command in step 3 reproduces it exactly. `main.py` refuses to open
`final_labels.json`; the harness loads only the split it is asked for.

## Scope of the evidence

The archive records one endpoint per architecture and omits training seeds,
token counts, hardware and the exact training revision, so results here are
rankings on a fixed archive, not seed-level significance claims. The panel is
a GPT-2/Transformer-XL configuration family with adaptive embeddings and
memory, not a modern pre-normalized decoder. The final split is an
architecture hold-out from the same archive, not an independent benchmark.
The 200 trials in the harness measure tie-breaking randomness only.

## References

- B. Zhu, Z. Zhao, Y. Lu. *Neural Spectral Capacity: Measuring and Designing
  Architectures from Network Specification Alone.*
  [arXiv:2609.23087](https://arxiv.org/abs/2609.23087)
- M. Javaheripi et al. *LiteTransformerSearch: Training-free Neural
  Architecture Search for Efficient Language Models.* NeurIPS 2022.
  [arXiv:2203.02094](https://arxiv.org/abs/2203.02094)