# Protocol, decision log and integrity notes

This file records what the project claims, what it deliberately does not
claim, which alternatives were tried and rejected, and which automated checks
guard the paper's numbers. It complements the report (`report.md`,
`Project_Report.pdf`) and the README.

## 1. Boundaries: what the evidence supports

Supported by this repository:

- On this 200-architecture panel (100 development / 100 final), NSC ranks
  trained perplexity far better than reported parameter count, both pooled
  (rho 0.97 vs 0.73) and inside a single hidden width (rho 0.93 development,
  0.91 median final).
- The additive aggregate has a measurable depth bias at equal capacity
  (residual rho +0.33), and a one-parameter depth calibration removes part of
  it, with a small, *not statistically distinguishable* rank gain (bootstrap
  interval of the difference includes zero).
- Under hard parameter caps, capacity-based ranking recovers near-optimal
  designs on both splits (mean Top-1/Top-3 regret 0.73 development, 0.85
  final), while parameter count is competitive on development but collapses on
  final (2.46).

Not supported, and not claimed:

- Any seed-level significance statement. The archive holds one endpoint per
  architecture and no training seeds, token counts, hardware or training
  revision; the 200 harness trials measure tie-breaking only.
- Generalisation to other architecture families. The panel is a
  GPT-2/Transformer-XL configuration family with adaptive embeddings and
  memory.
- That the calibration is a better *ranker* than NSC in a practically
  meaningful sense: the gain is inside the bootstrap interval.
- That DC-NSC dominates. It is slightly worse on both matched-size controls
  (size-controlled pair tau and within-width rho).

## 2. Data isolation and freezing

1. Development split: 100 architectures, labels = `valid_ppl`. Every design
   choice (score family, `gamma`, figure layout, metric definitions) was made
   on this split.
2. Final split: 100 disjoint architectures, labels = `test_ppl`. Scored only
   after the scorer was frozen; the committed `results_final.json` is that
   run.
3. `main.py` refuses to open `final_labels.json` or any path containing
   `test_ppl`; the harness loads only the split it is asked for.
4. The frozen run is reproducible: re-running the documented commands rewrites
   the JSON files byte for byte apart from the wall-clock `scoring_seconds`
   fields, and rewrites both figures with identical SHA-256 hashes.

## 2.1 Provenance of the frozen method

| Item | Value |
| --- | --- |
| Scorer frozen at | commit `61e2efa` (2026-11-29 16:35:58 +08:00) |
| Scorer file | `neural-spectral-capacity/nsc-starter/student_score.py` |
| Final labels first read | `results_final.json`, recorded in the same commit |
| Commits after freezing | report, documentation, figures, tests and `analysis/`; none touch the scorer |
| Machine-checkable record | tag `frozen`; `git log --oneline -- neural-spectral-capacity/nsc-starter/student_score.py` |
| Reproduce the development choice | `python analysis/gamma_sweep.py` |

Tag `frozen` marks the graded scorer, so `git show frozen:neural-spectral-capacity/nsc-starter/student_score.py`
prints exactly the code that produced `results_final.json`; a reviewer can diff
it against any later version.

Why this matters: the course holds the final labels out "by protocol, not by
software", so a record like this is the only available evidence. The honest
statement is that the *method* was frozen before the final split was scored,
and that everything added afterwards is either development-only
(`analysis/ceiling.py`, `analysis/gamma_sweep.py`) or descriptive of the frozen
scores (`_tools/bootstrap_ci.py`, `_tools/within_width_control.py`). The final
split can no longer serve as a confirmatory hold-out for a *new* method, and no
such claim is made.

Limitation of the record: git cannot prove the ordering between "freeze" and
"first final read", because both land in the same commit. The development
record (the gamma sweep, the decision log) and the absence of later scorer
edits are what a reviewer can check.

## 2.2 What is supplied and what is ours

| Supplied with the course, unmodified | Authored in this repository |
| --- | --- |
| `nsc.py`, `evaluate.py`, `check_starter.py`, `student_score.py` (template), `data/`, `expected_development.json`, the starter `README.md` | `student_score.py` (the method), `plot_report_figures.py`, `plot_results.py`, `main.py`, `analysis/`, `tests/`, `_tools/`, `report.md`, this file, the top-level `README.md` |

`git diff 1d9d990 HEAD -- neural-spectral-capacity/nsc-starter/nsc.py
neural-spectral-capacity/nsc-starter/evaluate.py
neural-spectral-capacity/nsc-starter/check_starter.py
neural-spectral-capacity/nsc-starter/data` is empty: the harness and the data
are byte-identical to the starter. Every line of method code lives in
`student_score.py`, and every reported number comes from running the supplied
harness on it.

## 3. Decision log (development split only)

All numbers below are development-split, 100 architectures, harness protocol
(eight cap/k cells, 200 tie trials). "regret" is the mean over those cells.

| Candidate | rho | mean regret | Outcome |
| --- | ---: | ---: | --- |
| Additive NSC (baseline) | 0.9697 | 0.9686 | Baseline |
| Depth calibration, `gamma` = 0.1 | 0.9715 | 0.7260 | Flat region |
| **Depth calibration, `gamma` = 0.2** | **0.9724** | **0.7260** | **Kept** |
| Depth calibration, `gamma` = 0.3 | 0.9703 | 0.7260 | Flat region |
| Depth calibration, `gamma` = 0.4 | 0.9686 | 0.8609 | Degrading |
| Depth calibration, `gamma` = 0.5 | 0.9580 | 1.0577 | Rejected |
| Size calibration `log NSC + 0.1 log P_proj` (specification-only) | 0.9698 | 0.7260 | Rejected: no rank gain over depth, same single-cell fix |
| Size calibration `log NSC + 0.1 log(total)` (archive field) | 0.9723 | 0.7260 | Rejected: the scorer cannot read the archive field, and the term drifts toward a parameter prior |
| Positional weights, `alpha` = 0.5 | 0.9708 | 0.7260 | Rejected: no better than depth, no mechanism story |
| Positional weights, `alpha` = -1 | 0.9343 | 0.6318 | Rejected: rank agreement collapses |
| Bottleneck aggregation (min over layers) | 0.7948 | — | Rejected |
| Harmonic aggregation | 0.8441 | — | Rejected |
| Geometric aggregation | 0.9700 | — | Rejected: indistinguishable from the sum, more complex |
| Estimated exponent from `log ppl ~ log NSC + log L` | 0.266 (95% CI [0.149, 0.375]) | — | Cross-check only: the fitted exponent agrees with the swept value, so `gamma` is a fitted coefficient, not an arbitrary knob |
| Four-feature linear calibration, leave-one-out (`analysis/ceiling.py`) | 0.9787 | 0.8559 | Rejected as a method: supervised, so not training-free, and selection is no better. Kept as the measured feature ceiling |

`gamma` was chosen by scanning {0, 0.1, ..., 1.5} and preferring rank
agreement, with selection regret as a tie-break, because the two objectives
disagree at this sample size. The choice is disclosed in the report as a
possible source of mild overfitting to the development selection metric.

## 4. Controls and automated checks

| Check | Command | What it pins |
| --- | --- | --- |
| Numerical / data integrity | `python neural-spectral-capacity/nsc-starter/check_starter.py` | MP identities and convergence, reorder invariance, resource arithmetic, split separation, data hashes |
| Scorer contract | `python -m unittest discover -s tests` | Ablation equals baseline on all 200 architectures; closed-form agreement; sublinear depth gain; invalid depth rejected; finite scores |
| Paper ↔ artefacts | `python _tools/check_report_numbers.py` | Every cell of Table 1 recomputed from the result files |
| Uncertainty | `python _tools/bootstrap_ci.py` | Paired bootstrap over architectures for the rho difference |
| Matched-size control | `python _tools/within_width_control.py` | Per-width rank correlations (mean 0.93 development, 0.85 final) |
| Headroom | `python analysis/ceiling.py` | Noise floor (0.085 pooled, 0.041 within width), regret in sigma, leave-one-out feature bound (rho 0.979, regret 0.856) |
| Depth-exponent choice | `python analysis/gamma_sweep.py` | Reproduces the development sweep behind `gamma` = 0.2 |
| Exponent estimate | `python analysis/calibrate.py` | Fitted exponent `gamma` = 0.27 with a 95% bootstrap interval [0.15, 0.38] |
| Reproducibility | the seven README commands | JSON identical apart from timings; figures byte-identical |

`_tools/check_report_numbers.py` is the guard against the paper drifting away
from the artefacts: it fails if any printed table cell disagrees with the
committed JSON beyond its rounding.

## 5. Threats to validity

- **Single endpoint per architecture.** No seed variance, so differences below
  the bootstrap interval are not interpretable; we say so rather than
  reporting p-values.
- **Step-like selection metric.** One architecture flips a cap cell by tenths
  of a perplexity; the development ranking of methods (parameters best)
  reversed on final, which we report as a warning rather than hiding.
- **Cost mismatch.** The score excludes embeddings and the LM head, while the
  caps use the archive's reported `total`; the two cost objects correlate at
  rho ≈ 0.72 in log space.
- **Tuning on the development selection metric.** `gamma` was chosen with that
  metric as a tie-break; the final split is an honest but single check.
- **Panel identity.** GPT-2/Transformer-XL-style configurations with adaptive
  embeddings and memory, not a modern pre-normalized decoder.
- **The final split is no longer a clean hold-out for new analysis.** It was
  observed while the method was being developed, so every analysis added after
  that point is either development-only or explicitly labelled diagnostic; we
  make no confirmatory claim from it.

## 6. Change log

- `1d9d990` — milestone: development-split report, figure, docs.
- `61e2efa` — final project: DC-NSC, dev/final results, report.
- `13ee236` — paired bootstrap, scorer tests, README reproduction steps.
- `b46593b` — within-width control, table typography, protocol log, paper audit.
- Ceiling analysis (`analysis/ceiling.py`): noise floor, regret in sigma units,
  leave-one-out feature bound; reported in the Ceiling paragraph of §3.
- Later commits refine byline and the authored text; the tag `final` points at
  the graded commit.
