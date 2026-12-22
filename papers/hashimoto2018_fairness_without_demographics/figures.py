"""Figures of the report, drawn from the curve record and the claim records."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from optora_reproductions.figures import FigureSpec, Theme, paper_band
from optora_reproductions.results import ClaimResult

from .claims import DRO_MINORITY_ACCURACY, ERM_MINORITY_ACCURACY

ARM_LABELS = {
    "erm": "ERM",
    "fixed": r"authors' loss, fixed $\eta = 0.95$",
    "dro": "Optora chi-square DRO, Eq. (5)",
}
ARM_COLOURS = {"erm": 0, "fixed": 1, "dro": 2}
CONVENTION_LABELS = {
    "erm": "ERM",
    "eq5": "Eq. (5) radius",
    "code": "authors' code radius",
    "tight": r"radius $1/\alpha_{\min} - 1$",
}
CONVENTION_COLOURS = {"erm": 0, "eq5": 2, "code": 3, "tight": 4}


def _band(
    axes: Axes,
    theme: Theme,
    quantiles: Mapping[str, list[float]],
    colour: int,
    label: str,
) -> None:
    """Draw the median over replicates and the band from its 10% to 90% quantile."""
    rounds = range(len(quantiles["q50"]))
    axes.plot(rounds, quantiles["q50"], color=theme.series[colour], label=label)
    axes.fill_between(
        rounds,
        quantiles["q10"],
        quantiles["q90"],
        color=theme.series[colour],
        alpha=0.2,
    )


def _draw_dynamics(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the minority accuracy and proportion over the rounds, as Figure 5.

    Each point is a running mean over the next `window` rounds. Lines are
    medians over replicates and bands span the 10% to 90% quantiles. The
    crosses are the medians read off Figure 5 at the round that c1 uses.
    """
    dynamics = curves["dynamics"]
    report = dynamics["report_round"]
    figure = Figure(figsize=(9.6, 4.2), layout="constrained")
    accuracy_axes, proportion_axes = figure.subplots(1, 2)
    for arm, label in ARM_LABELS.items():
        _band(
            accuracy_axes,
            theme,
            dynamics[arm]["minority_accuracy"],
            ARM_COLOURS[arm],
            label,
        )
        _band(
            proportion_axes,
            theme,
            dynamics[arm]["minority_proportion"],
            ARM_COLOURS[arm],
            label,
        )
    for arm, value in (("erm", ERM_MINORITY_ACCURACY), ("dro", DRO_MINORITY_ACCURACY)):
        accuracy_axes.plot(
            report,
            value,
            "X",
            color=theme.series[ARM_COLOURS[arm]],
            markersize=9,
            markeredgecolor=theme.ink,
            label=f"{arm.upper()} median read off Figure 5",
        )
    result = results["c1"]
    accuracy_axes.set_title(
        f"Minority accuracy, DRO minus ERM {result.mean:.3f} "
        f"(paper {result.claim.paper_value:.3f})"
    )
    accuracy_axes.set_xlabel(f"round (mean over the next {dynamics['window']})")
    accuracy_axes.set_ylabel("held-out accuracy of the minority group")
    proportion_axes.set_title("Minority proportion of the users")
    proportion_axes.set_xlabel(f"round (mean over the next {dynamics['window']})")
    proportion_axes.set_ylabel("proportion")
    handles, labels = accuracy_axes.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=8)
    return figure


def _draw_imbalance(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the group accuracies against the minority proportion, as Figure 6.

    Solid lines are the minority group and dotted lines the majority, each
    the mean over seeds. The marker with an error bar is the paper value of
    c2 and its tolerance.
    """
    imbalance = curves["imbalance"]
    fractions = imbalance["fractions"]
    figure = Figure(figsize=(6.4, 4.4), layout="constrained")
    axes = figure.subplots()
    for arm, label in ARM_LABELS.items():
        colour = theme.series[ARM_COLOURS[arm]]
        axes.plot(
            fractions, imbalance[arm]["minority"], "o-", color=colour, label=label
        )
        axes.plot(
            fractions, imbalance[arm]["majority"], "o:", color=colour, markersize=3
        )
    result = results["c2"]
    axes.errorbar(
        [min(fractions)],
        [result.claim.paper_value],
        yerr=[result.claim.tolerance],
        fmt="X",
        color=theme.muted,
        markersize=9,
        capsize=4,
        label="paper (c2) and tolerance",
    )
    axes.set_xscale("log")
    axes.set_title(f"DRO minority accuracy at 1%, {result.mean:.3f}")
    axes.set_xlabel("minority proportion")
    axes.set_ylabel("held-out accuracy (solid minority, dotted majority)")
    axes.legend(loc="lower right", fontsize=8)
    return figure


def _draw_median(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the median risk curves and their minimizers, as Figure 2.

    Each curve is the mean over seeds, divided by its minimum so that the
    three fit one axis. Vertical lines mark the mean estimate, and the
    shaded interval is the paper value of c4 and its tolerance.
    """
    median = curves["median"]
    figure = Figure(figsize=(6.4, 4.2), layout="constrained")
    axes = figure.subplots()
    claim = results["c4"].claim
    axes.axvspan(
        claim.paper_value - claim.tolerance,
        claim.paper_value + claim.tolerance,
        color=theme.muted,
        alpha=0.16,
        label="paper (c4) and tolerance",
    )
    for name, curve in median["risks"].items():
        colour = theme.series[CONVENTION_COLOURS[name]]
        lowest = min(curve)
        axes.plot(
            median["grid"],
            [value / lowest for value in curve],
            color=colour,
            label=CONVENTION_LABELS[name],
        )
        estimates = median["estimates"][name]
        axes.axvline(
            sum(estimates) / len(estimates), color=colour, linestyle="--", linewidth=1
        )
    axes.set_ylim(0.9, 3.0)
    axes.set_title(f"Median estimation, Eq. (5) estimate {results['c4'].mean:.3f}")
    axes.set_xlabel(r"estimate $\theta$ (majority at $-1$, minority at $+1$)")
    axes.set_ylabel("risk / its minimum")
    axes.legend(loc="upper center", fontsize=8)
    return figure


def _draw_dual(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    r"""Draw the minimizing $\eta$ of Eq. (5) over the rounds and at round 0.

    Lines are medians over replicates of the dual variable at each arm's
    fitted model. The markers at round 0 are the DRO fits under each radius
    convention, and the shaded band is the fixed $\eta = 0.95$ of the
    authors' code with the tolerance of c3.
    """
    dynamics = curves["dynamics"]
    figure = Figure(figsize=(6.4, 4.2), layout="constrained")
    axes = figure.subplots()
    paper_band(axes, theme, results["c3"], label=r"fixed $\eta$")
    for arm in ("fixed", "dro"):
        _band(axes, theme, dynamics[arm]["eta"], ARM_COLOURS[arm], ARM_LABELS[arm])
    spacing = max(1, len(dynamics["dro"]["eta"]["q50"]) // 80)
    for offset, (name, values) in enumerate(curves["round_zero_eta"].items()):
        axes.plot(
            [offset * spacing] * len(values),
            values,
            "D",
            color=theme.series[CONVENTION_COLOURS[name]],
            markersize=5,
            label=f"round 0, {CONVENTION_LABELS[name]}",
        )
    axes.set_title(rf"Dual variable of Eq. (5), round-0 mean {results['c3'].mean:.3f}")
    axes.set_xlabel("round")
    axes.set_ylabel(r"minimizing $\eta$")
    axes.legend(loc="upper right", fontsize=7.5)
    return figure


FIGURES = (
    FigureSpec("dynamics", _draw_dynamics),
    FigureSpec("imbalance", _draw_imbalance),
    FigureSpec("median", _draw_median),
    FigureSpec("dual", _draw_dual),
)
