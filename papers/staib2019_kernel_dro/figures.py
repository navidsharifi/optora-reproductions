"""Figures of the report, drawn from the curve record and the claim records."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from matplotlib.figure import Figure

from optora_reproductions.figures import FigureSpec, Theme
from optora_reproductions.results import ClaimResult

from .claims import (
    EASY_BEST_NORM,
    EASY_BEST_PRODUCT,
    HARD_BEST_NORM,
    HARD_BEST_PRODUCT,
)

LABELS = {
    "norm": r"$\lambda \|f\|_\sigma^2$",
    "product": r"$\lambda \|f^2\|_{\sigma/\sqrt{2}}^2$ (paper)",
    "code": r"$\lambda \|a\|_4^2$ (authors' code)",
}
PAPER_BEST = {
    "easy": (EASY_BEST_NORM, EASY_BEST_PRODUCT),
    "hard": (HARD_BEST_NORM, HARD_BEST_PRODUCT),
}
NOTEBOOK_LABELS = (
    r"authors' notebook, $\lambda \|f\|_\sigma^2$",
    "authors' notebook, new regularizer",
)
RELATIVE_RANGE = (1e-3, 1e3)
"""Range of the strength relative to the best one that the panels show."""
ERROR_FLOOR = 1e-17
"""Lower end of the logarithmic error axis, where an exact zero is drawn."""


def _draw_regularizers(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the population RMSE of each regularizer against its strength.

    Each strength is divided by the arm's best strength, as Figure 1 of the
    paper shifts its two axes, so the minima line up at 1. The bands are
    95% intervals over trials. The dotted lines are the best mean RMSEs of
    the authors' notebooks, which the paper values of c1 and c2 come from.
    """
    figure = Figure(figsize=(9.6, 4.3), layout="constrained")
    panels = figure.subplots(1, 2)
    for axes, (regime, claim_id) in zip(
        panels, (("easy", "c1"), ("hard", "c2")), strict=True
    ):
        arms = curves[regime]["arms"]
        for arm, color in zip(LABELS, theme.series, strict=False):
            lambdas = torch.tensor(arms[arm]["lambdas"])
            mean = torch.tensor(arms[arm]["mean"])
            half = torch.tensor(arms[arm]["half_width"])
            relative = lambdas / lambdas[torch.argmin(mean)]
            axes.plot(relative, mean, color=color, label=LABELS[arm])
            axes.fill_between(
                relative, mean - half, mean + half, color=color, alpha=0.22
            )
        for value, name in zip(PAPER_BEST[regime], NOTEBOOK_LABELS, strict=True):
            axes.axhline(value, color=theme.muted, linestyle=":", linewidth=1.2)
            axes.text(
                0.99,
                value,
                name,
                transform=axes.get_yaxis_transform(),
                ha="right",
                va="bottom",
                fontsize=7.5,
                color=theme.secondary,
            )
        best = min(min(arms[arm]["mean"]) for arm in LABELS)
        worst = max(*PAPER_BEST[regime], *(min(arms[arm]["mean"]) for arm in LABELS))
        axes.set_ylim(0.8 * best, 1.6 * worst)
        axes.set_xscale("log")
        axes.set_xlim(*RELATIVE_RANGE)
        result = results[claim_id]
        axes.set_title(
            f"{regime.capitalize()} regime, gap {result.mean:.4f} "
            f"(paper {result.claim.paper_value:.4f})"
        )
        axes.set_xlabel(r"$\lambda / \lambda^\star$ of each regularizer")
        axes.set_ylabel("population RMSE")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3)
    return figure


def _draw_identities(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    r"""Draw the error of Optora's MMD worst case against the closed forms.

    The horizontal axis is the condition number of the Gram matrix. Lemma
    5.1 instances use the paper's Gaussian kernel and are solved in float64
    (claim c3) and in float32. Lemma 5.2 instances use
    $K = aI + b\mathbf 1 \mathbf 1^\top$ (claim c4). The dashed line is
    $\kappa(K)$ times the float64 epsilon, the size of the change in the
    worst case that a rounding error in $K$ can cause.
    """
    lemma51, lemma52 = curves["lemma51"], curves["lemma52"]
    floor = [max(error, ERROR_FLOOR) for error in lemma51["error"]]
    floor32 = [max(error, ERROR_FLOOR) for error in lemma51["error_float32"]]
    floor52 = [max(error, ERROR_FLOOR) for error in lemma52["error"]]
    condition = lemma51["condition"]
    epsilon = torch.finfo(torch.float64).eps
    figure = Figure(figsize=(6.4, 4.2), layout="constrained")
    axes = figure.subplots()
    first, second, third = theme.series[0], theme.series[1], theme.series[2]
    axes.plot(condition, floor, "o", color=first, label="Lemma 5.1, float64 (c3)")
    axes.plot(condition, floor32, "s", color=second, label="Lemma 5.1, float32")
    axes.plot(lemma52["condition"], floor52, "^", color=third, label="Lemma 5.2 (c4)")
    span = sorted([*condition, *lemma52["condition"]])
    axes.plot(
        span,
        [value * epsilon for value in span],
        color=first,
        linestyle="--",
        linewidth=1.2,
        label=r"$\kappa(K)\,\varepsilon_{64}$",
    )
    axes.axhline(
        results["c3"].claim.tolerance,
        color=theme.muted,
        linewidth=1.2,
        label="tolerance of c3 and c4",
    )
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_title("MMD worst case against the closed forms")
    axes.set_xlabel(r"condition number $\kappa(K)$")
    axes.set_ylabel("error / loss spread")
    axes.legend(loc="upper left", fontsize=8)
    return figure


FIGURES = (
    FigureSpec("regularizers", _draw_regularizers),
    FigureSpec("identities", _draw_identities),
)
