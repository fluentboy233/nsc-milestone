# Depth-Calibrated Neural Spectral Capacity for Training-Free Ranking and Budgeted Architecture Selection

Zhang Xingyang (72655355) · Wang Leyi (72655017) · Xia Yizhe (72655343)

CS5491 Course Project — Final Report

Code and data: https://github.com/fluentboy233/nsc-milestone (tag `final`)

## 1. Motivation and problem

Architecture search for language models is usually steered by resource proxies: parameter count, multiply-accumulate operations, or measured latency. These quantities are cheap and hardware-meaningful, but they are monotone in *size*, not in *quality*. Two designs with the same parameter budget can differ in depth, width, head count and feed-forward allocation, and those structural choices are invisible to a scalar total. A proxy that is cheap to compute but blind to shape will therefore order candidate designs poorly, and the error is largest exactly where search matters: inside a fixed budget.

Neural Spectral Capacity (NSC) is a training-free alternative. From the architecture specification alone it estimates the additive reference capacity of the projection matrices, using a random-matrix (Marchenko–Pastur) approximation instead of a trained run. On the 200-architecture panel shipped with this course, NSC ranks archived validation perplexity far better than parameter count does. This report asks three questions about that statistic.

**RQ1 (global ranking).** Does NSC, and a calibrated variant of it, rank held-out architectures by trained perplexity more faithfully than parameter count and reference FLOPs?

**RQ2 (matched size).** At matched hidden width and near-matched parameter count, does capacity still discriminate quality, or is the advantage only size in disguise?

**RQ3 (budgeted selection).** Under a hard parameter cap, does ranking by capacity recover the best model in the feasible pool, and can a simple, motivated calibration improve that decision?

The contribution is a diagnostic of the additive aggregate's depth bias, one calibration that removes part of it, and a frozen hold-out that reports gains and failures.

## 2. Method

### 2.1 Baseline score

For a configuration with hidden width *d*, *L* layers, *H_l* heads and feed-forward width *f_l*, the baseline adds one term per layer:

NSC(x) = Σ_l [3 H_l ψ(d, d/H_l) + ψ(d, d) + 2 ψ(d, f_l)],

with a fixed initialization scale σ = 0.02. Here ψ is the Marchenko–Pastur approximation to E[log det(I + WᵀW)] for a random Gaussian matrix W, evaluated by a deterministic composite Simpson rule after a change of variables. Embeddings, biases, normalization and the language-model head are excluded, so the score is a property of the computation graph, not of the vocabulary. The terms are summed, and a larger score means greater reference capacity, hence (by hypothesis) lower perplexity.

### 2.2 Why the additive aggregate needs a correction

Figure 1(a) shows why NSC is a strong baseline: log perplexity is almost linear in log NSC, and the relationship is tight across two orders of magnitude of capacity. That tightness also sets the ceiling for any modification. To find the leftover structure, we regress log perplexity on log NSC over the development split and correlate the residual with structural features. Parameter count, FLOPs, FFN width and FFN spread are nearly uncorrelated with the residual (|rho| ≤ 0.09), but **depth is**: rho = +0.33 (Figure 1(b)). At equal reference capacity, deeper stacks train worse than the score predicts. Capacity is additive in *L*, while the marginal benefit of an extra residual block is not; the sum therefore over-rewards depth, and the bias is strongest where capacity per parameter is highest, i.e. deep and narrow designs.

The same failure is visible in selection. Under a 20M parameter cap on the development split, the highest-NSC design is *d*=512, *L*=6 with an FFN width ratio of 2.8 (capacity 4879, perplexity 33.13), whereas the best feasible design is *d*=256, *L*=13, ratio 4.5 (capacity 3670, perplexity 29.95). The score prefers width purchased by a shallow stack; the archive prefers a balanced one.

### 2.3 Depth-calibrated NSC (DC-NSC)

We therefore score

S(x) = log NSC(x) − γ log L,

which divides out a power of the depth, S ∝ NSC / L^γ. The exponent γ was selected on the development split only, by sweeping γ ∈ {0, 0.1, …, 1.5} and maximising rank agreement, with mean Top-k selection regret as a tie-break. γ = 0.2 gave the best rank agreement (rho 0.9724 against 0.9697 for γ = 0); performance is flat for γ ∈ [0.1, 0.3] and degrades sharply beyond 0.5, where the score starts to prefer shallow models outright. The ablation returns γ = 0, i.e. the unmodified additive NSC, so it disables exactly the proposed mechanism and nothing else. Both use only the specification; neither reads labels or architecture identifiers.

### 2.4 Evaluation protocol

The panel contains 200 architectures, split 100/100 into development (validation perplexity) and final (test perplexity) sets with no shared identifiers. Every design choice above was made on the development split; the final split was scored only after the method was frozen. We report Spearman's rho over average ranks, Kendall's tau-b over all pairs, and tau-b restricted to *size-controlled* pairs (same hidden width, parameter ratio ≥ 0.90, 180 pairs on the development split). Selection uses the harness protocol: within a parameter cap of 10M, 20M, 30M or 50M, pick the *k* = 1 or *k* = 3 highest-scoring designs before revealing outcomes; regret is the best revealed perplexity minus the best perplexity anywhere in the feasible pool. Ties and random selection are averaged over 200 fixed-seed trials; the spread is tie-breaking noise, not training-seed uncertainty. Baselines are the archive's reported parameter total, reference FLOPs (dense MACs at a fixed key length of 384), and uniform random selection.

## 3. Results

Table 1 collects the ranking metrics and the mean regret over the eight (cap, *k*) cells on both splits.

| Method | rho dev | rho final | tau-b dev | tau-b final | ctrl-tau dev | ctrl-tau final | regret dev | regret final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parameters | 0.728 | 0.742 | 0.576 | 0.589 | 0.133 | 0.276 | 0.694 | 2.455 |
| Reference FLOPs | 0.968 | 0.965 | 0.858 | 0.842 | 0.622 | 0.330 | 0.958 | 0.885 |
| NSC (ablation) | 0.970 | 0.966 | 0.861 | 0.843 | 0.622 | 0.330 | 0.969 | 0.885 |
| DC-NSC (ours) | 0.972 | 0.971 | 0.870 | 0.858 | 0.600 | 0.308 | 0.726 | 0.849 |
| Random | — | — | — | — | — | — | 10.563 | 10.059 |

*Table 1.* Ranking and budgeted-selection metrics. "ctrl-tau" is the size-controlled Kendall tau-b; "regret" is the mean Top-k regret over four caps and *k* ∈ {1, 3}.

**RQ1.** NSC's advantage over parameter count is large and replicates: rho 0.970 vs 0.728 on development and 0.966 vs 0.742 on final. Reference FLOPs sits just below NSC on both splits (0.968, 0.965): dense-operation count is a good proxy, and capacity adds only a little on top of raw cost. The calibration improves rank agreement on both splits (0.970 → 0.972 development, 0.966 → 0.971 final) and on all-pairs tau-b, but the gain is under one percent and, with a baseline already at 0.97, at the noise level of a 100-architecture panel.

**RQ2.** Matching size is where the proxies separate. Within same-width pairs whose parameter counts agree to 10%, NSC's tau-b is 0.622 against 0.133 for parameters: at essentially equal cost, capacity still orders quality, which parameter count cannot do. Ranking inside each width group confirms it (mean rho 0.93 development, 0.85 final; medians 0.93 and 0.91, against 0.97 pooled), so the signal is not width in disguise. DC-NSC is slightly *worse* on both controls (pair tau 0.600/0.308; within-width 0.93/0.84): the depth penalty buys global agreement and budgeted decisions at a small cost at matched size.

**RQ3.** Selection is the only metric with a decision payoff, and it is where the results are most interesting. On the development split the raw cap-filling baseline (parameters) is the best single method (mean regret 0.694), and NSC is the worst of the non-random methods (0.969), driven by two mistakes: at 10M it picks a 16-layer, *d*=128 design with capacity 2014 (perplexity 39.54) instead of the *d*=256 design at 37.60, and at 30M it picks a *d*=512 stack at 30.07 instead of 28.27. DC-NSC repairs the first exactly (regret 1.94 → 0.00) and leaves the second untouched (3.17), dropping mean regret to 0.726. The remaining 20M error — the *d*=512, *L*=6 pick discussed in Section 2.2 — is not a depth error at all, and no depth exponent fixes it.

On the frozen final split the ordering of methods changes. NSC-family scores are stable (mean regret 0.885 for NSC, 0.849 for DC-NSC), while parameters degrades sharply to 2.455, with a regret of 8.44 at the 20M cap, where it selects the largest feasible model instead of the best one. The development split made parameters look best; on held-out architectures it is the least reliable of the four scored methods. A single-endpoint archive makes selection volatile — one or two architectures move the mean by tenths of a perplexity — and the DC-NSC gain is correspondingly narrow: one cell at 20M (1.14 → 0.85), which we report as such rather than as a general improvement.

**Ceiling.** Two measurements bound the headroom. Regressing log perplexity on log NSC leaves a residual standard deviation of 0.085 in log units — about ±9% in perplexity — and 0.041 inside a hidden-width group; the largest remaining selection error is 0.101 in log units, i.e. 1.2 pooled and 2.5 within-width sigma. A four-feature linear calibration, fitted with leave-one-out so that no architecture is scored by a model that has seen it, lifts rho to 0.979 but leaves selection unchanged (0.856) and cannot repair that cell. The distance from 0.970 to 0.979 is therefore the practical ceiling for this feature set, and it is smaller than the scatter of the labels themselves.

![Figure 1](fig1_ranking.png)


*Figure 1.* (a) Validation perplexity against NSC on the 100 development configurations, coloured by depth; the line is a least-squares fit of perplexity on log NSC. (b) Residual of log perplexity after that fit, against depth; the solid line is the fitted trend and rho = +0.33 is the Spearman correlation between residual and depth. The positive slope is the bias that DC-NSC removes.

![Figure 2](fig2_selection.png)

*Figure 2.* Top-1 regret under a parameter cap, development (a) and final (b). NSC and DC-NSC coincide except at 10M on development and 20M on final; parameter count is competitive only on the development split and fails badly on the final one.

## 4. Insights and limitations

Four findings seem robust enough to state. (i) Capacity is nearly linear in log perplexity, so a structural modification moves ranking metrics by a fraction of a percent; the decision metric is where gains can appear. (ii) The additive aggregate has a real, measurable depth bias, and a one-parameter correction removes part of it — but not all of it: at the 20M cap the error comes from the width/FFN balance, which a depth exponent cannot see. One scalar cannot represent a two-dimensional shape trade-off. (iii) Size matching is the strongest evidence for capacity as a proxy: at equal width and near-equal parameters, parameter count has almost no ranking power (tau-b 0.13), and this replicates on the final split. (iv) Selection metrics on a 100-architecture split are coarse and step-like; the development ranking of methods (parameters best) reversed on the final split, which is a warning against tuning a score to the selection metric of a small panel.

The limitations are those of the archive, not only of the method. Each architecture has one recorded endpoint; training seeds, token counts, the exact training revision and hardware are absent, so nothing here is a seed-level significance claim, and the 200 trials measure tie-breaking, not training variance. The panel is a GPT-2/Transformer-XL configuration family with adaptive embeddings and memory, not a modern pre-normalized decoder; generalisation to other families is untested. The final split is an architecture hold-out from the same archive, not an independent benchmark. Our own caveats: γ was tuned on the development selection metric, so the final split is an honest but single check; the score excludes embeddings and the LM head while the caps use the archive's reported *total* (log-space rho ≈ 0.72 between the two cost objects); and a paired bootstrap over architectures gives a 95% interval for the rho gain of [−0.009, +0.015] on development and [−0.005, +0.016] on final, i.e. a gain indistinguishable from zero at this panel size.

## 5. Conclusion

NSC is a strong training-free proxy on this panel: it ranks trained perplexity far better than parameter count (rho 0.97 vs 0.73) and remains informative at matched size, where parameter count carries almost no signal. Its additive form nevertheless over-rewards depth, and a one-parameter depth calibration (γ = 0.2) improves rank agreement on both splits and repairs one of the two budgeted-selection failures, while slightly weakening the matched-size regime. The remaining failure — a wide, shallow design chosen at a 20M cap — marks the limit of a single scalar statistic and points to separating attention from feed-forward width, measured against more than one trained endpoint per architecture.

## References

[1] B. Zhu, Z. Zhao, Y. Lu. Neural Spectral Capacity: Measuring and Designing Architectures from Network Specification Alone. arXiv:2609.23087.

[2] M. Javaheripi et al. LiteTransformerSearch: Training-free Neural Architecture Search for Efficient Language Models. NeurIPS 2022. arXiv:2203.02094.

[3] V. A. Marchenko, L. A. Pastur. Distribution of eigenvalues for some sets of random matrices. Mathematics of the USSR-Sbornik, 1967.

[4] W. H. Press et al. Numerical Recipes: The Art of Scientific Computing, 3rd ed. Cambridge University Press, 2007. (Composite Simpson quadrature.)

[5] M. G. Kendall. Rank Correlation Methods, 4th ed. Griffin, 1970. (Tau-b with ties.)
