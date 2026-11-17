"""Scatter comparison of resource total and NSC against development PPL."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt

from main import load_development_panel

LOGGER = logging.getLogger(__name__)


def fit_line(x_values: list[float], y_values: list[float]) -> tuple[float, float]:
    """Ordinary least squares slope and intercept of y on x."""
    count = len(x_values)
    if count < 2 or count != len(y_values):
        raise ValueError("Trendline requires two aligned series of equal length")
    mean_x = sum(x_values) / count
    mean_y = sum(y_values) / count
    variance = sum((value - mean_x) ** 2 for value in x_values)
    if variance == 0:
        raise ValueError("Trendline is undefined when x is constant")
    covariance = sum(
        (x_value - mean_x) * (y_value - mean_y)
        for x_value, y_value in zip(x_values, y_values)
    )
    slope = covariance / variance
    intercept = mean_y - slope * mean_x
    return slope, intercept


def trend_segment(
    x_values: list[float],
    y_values: list[float],
    *,
    log_x: bool,
) -> tuple[list[float], list[float]]:
    """Return the endpoints of a straight trendline.

    On a logarithmic x-axis the fit is linear in log(x), so the drawn
    segment is straight in the displayed coordinates.
    """
    if log_x:
        if any(value <= 0 for value in x_values):
            raise ValueError("Logarithmic NSC axis requires positive scores")
        predictors = [math.log(value) for value in x_values]
        slope, intercept = fit_line(predictors, y_values)
        x_line = [min(x_values), max(x_values)]
        y_line = [intercept + slope * math.log(value) for value in x_line]
        return x_line, y_line
    slope, intercept = fit_line(x_values, y_values)
    x_line = [min(x_values), max(x_values)]
    y_line = [intercept + slope * value for value in x_line]
    return x_line, y_line


def plot_comparison(
    ppls: list[float],
    nscs: list[float],
    resource_totals: list[float],
    output_path: Path,
) -> None:
    """Draw resource and NSC scatters and save them side by side."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    resource_axis = axes[0]
    resource_axis.scatter(resource_totals, ppls, c="red", s=28, alpha=0.85)
    resource_x, resource_y = trend_segment(resource_totals, ppls, log_x=False)
    resource_axis.plot(resource_x, resource_y, color="black", linewidth=1.5)
    resource_axis.set_xlabel("Resource Total")
    resource_axis.set_ylabel("Valid PPL")
    resource_axis.set_title("Resource (Total) vs Valid PPL (Spearman rho = 0.7279)")

    nsc_axis = axes[1]
    nsc_axis.scatter(nscs, ppls, c="blue", s=28, alpha=0.85)
    nsc_x, nsc_y = trend_segment(nscs, ppls, log_x=True)
    nsc_axis.plot(nsc_x, nsc_y, color="black", linewidth=1.5)
    nsc_axis.set_xscale("log")
    nsc_axis.set_xlabel("Original NSC")
    nsc_axis.set_ylabel("Valid PPL")
    nsc_axis.set_title("NSC vs Valid PPL (Spearman rho = 0.9697)")

    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def main() -> None:
    """Load the development panel and write ranking_comparison.png."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ppls, nscs, resource_totals = load_development_panel()
    output_path = Path.cwd() / "ranking_comparison.png"
    plot_comparison(ppls, nscs, resource_totals, output_path)
    LOGGER.info("Saved %s", output_path)


if __name__ == "__main__":
    main()
