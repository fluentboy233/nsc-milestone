"""Depth-calibrated Neural Spectral Capacity (DC-NSC).

Method
------
The baseline ``original_nsc`` adds the reference capacity of every layer with
equal weight and ignores how many layers there are. A diagnostic on the 100
development configurations shows a systematic bias in that aggregate: after
regressing log(valid perplexity) on log(original NSC), the residual correlates
with depth at Spearman rho = +0.33, i.e. at equal reference capacity a deeper
stack is predicted to be better than it actually trains. The cause is that
capacity is additive in depth while the benefit of an extra layer is not.

The proposed score therefore divides out a power of the depth:

    S(config) = log(original_nsc(config)) - GAMMA * log(n_layer)

``GAMMA = 0.2`` was selected on the development split only, by a sweep over
{0, 0.1, ..., 1.5} that maximises rank agreement and, as a tie-break, minimises
mean Top-k regret over the eight (parameter cap, k) cells of the harness.
GAMMA = 0 disables the mechanism and reproduces the baseline exactly, which is
what :func:`ablation` returns.

Only the architecture specification is read. The scorer never opens a label
file or looks up an architecture identifier.
"""
from __future__ import annotations

import math

from nsc import original_nsc

GAMMA = 0.2
"""Depth-calibration exponent; 0 recovers the unmodified additive score."""


def score(config):
    """Return log-capacity net of a power-law depth penalty.

    Higher values predict lower trained perplexity. The depth term is a
    property of the computation graph (number of residual blocks), not of the
    training data, so the score stays training-free.
    """
    depth = int(config["n_layer"])
    if depth < 1:
        raise ValueError("n_layer must be a positive integer")
    capacity = original_nsc(config)
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError("NSC must be finite and positive")
    return math.log(capacity) - GAMMA * math.log(depth)


def ablation(config):
    """Disable only the depth calibration, leaving the additive NSC intact."""
    return original_nsc(config)
