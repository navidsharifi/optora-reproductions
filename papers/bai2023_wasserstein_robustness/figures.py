"""Figures of the report, drawn from the curve record and the claim records.

Our values are filled markers in the first series colour, with their 95%
bootstrap intervals over test images, and the paper's values are hollow
markers in the muted colour. Only the `l_inf` networks of the claims are
drawn.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from optora_reproductions.figures import FigureSpec, Theme
from optora_reproductions.results import ClaimResult

from .paper_values import TABLE_1

BUDGETS = {4: "2/255", 8: "4/255"}
"""Integer budgets of the pointwise references, with their labels."""
MARKERS = {4: "o", 8: "s"}


def _linf(curves: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        network["statistics"]
        for network in curves["networks"].values()
        if network["family"] == "linf"
    ]


def _percent(entry: Mapping[str, Any], part: str) -> float:
    value: float = entry[part]
    return 100.0 * value


def _paper_pairs(
    first: list[Mapping[str, Any]], second: list[Mapping[str, Any]], scale: float
) -> tuple[list[float], list[float]]:
    """Return the paper's values of the pairs that the paper prints."""
    pairs = [
        (scale * a["paper"], scale * b["paper"])
        for a, b in zip(first, second, strict=True)
        if a["paper"] is not None and b["paper"] is not None
    ]
    return [a for a, _ in pairs], [b for _, b in pairs]


def _diagonal(axes: Axes, theme: Theme, low: float, high: float) -> None:
    axes.plot([low, high], [low, high], color=theme.muted, linewidth=1.0, zorder=0)


def _draw_accuracy_drop(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the W_2 accuracy against the W_inf accuracy of every network.

    The layout follows the left panel of Figure 2 of the paper. Points below
    the diagonal lose accuracy to the distributional attack (claim c1).
    """
    figure = Figure(figsize=(5.0, 4.4), layout="constrained")
    axes = figure.subplots()
    values = []
    for dt, label in BUDGETS.items():
        pointwise = [s[f"winf_linf_{dt}"] for s in _linf(curves)]
        distributional = [s[f"w2_linf_redlr_{dt}"] for s in _linf(curves)]
        x = [_percent(e, "ours") for e in pointwise]
        y = [_percent(e, "ours") for e in distributional]
        axes.errorbar(
            x,
            y,
            xerr=[
                [v - _percent(e, "low") for v, e in zip(x, pointwise, strict=True)],
                [_percent(e, "high") - v for v, e in zip(x, pointwise, strict=True)],
            ],
            yerr=[
                [
                    v - _percent(e, "low")
                    for v, e in zip(y, distributional, strict=True)
                ],
                [
                    _percent(e, "high") - v
                    for v, e in zip(y, distributional, strict=True)
                ],
            ],
            fmt=MARKERS[dt],
            color=theme.series[0],
            markersize=6,
            elinewidth=0.8,
            label=f"ours, $\\delta$ = {label}",
        )
        paper_x, paper_y = _paper_pairs(pointwise, distributional, 100.0)
        axes.plot(
            paper_x,
            paper_y,
            MARKERS[dt],
            markerfacecolor="none",
            markeredgecolor=theme.muted,
            markersize=8,
            label=f"paper, $\\delta$ = {label}",
        )
        values += x + y + paper_x + paper_y
    _diagonal(axes, theme, min(values) - 2.0, max(values) + 2.0)
    axes.set_title(r"Pointwise vs distributional attack, $\ell_\infty$")
    axes.set_xlabel(r"accuracy under $(W_\infty, \ell_\infty)$, PGD-50 (%)")
    axes.set_ylabel(r"accuracy under $(W_2, \ell_\infty)$, W-PGD-ReDLR (%)")
    axes.legend(loc="upper left", fontsize=8.5)
    return figure


def _draw_bounds(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the bounds R^u and R^l against R, as in the top row of Figure 3.

    A network whose two bounds lie on either side of the diagonal satisfies
    claim c4, and the distances to the diagonal at 4/255 are claims c5a and
    c5b.
    """
    figure = Figure(figsize=(8.6, 4.0), layout="constrained")
    panels = figure.subplots(1, 2)
    for axes, (dt, label) in zip(panels, BUDGETS.items(), strict=True):
        key = f"winf_linf_ce_{dt}"
        stats = _linf(curves)
        values = []
        for part, marker, slot, name in (
            ("upper", "^", 0, "$R^u$"),
            ("lower", "v", 2, "$R^l$"),
        ):
            x = [s[f"{key}/ratio"]["ours"] for s in stats]
            y = [s[f"{key}/{part}"]["ours"] for s in stats]
            axes.plot(
                x,
                y,
                marker,
                color=theme.series[slot],
                markersize=6,
                label=f"{name}, ours",
            )
            paper_x, paper_y = _paper_pairs(
                [s[f"{key}/ratio"] for s in stats],
                [s[f"{key}/{part}"] for s in stats],
                1.0,
            )
            axes.plot(
                paper_x,
                paper_y,
                marker,
                markerfacecolor="none",
                markeredgecolor=theme.muted,
                markersize=8,
                label=f"{name}, paper",
            )
            values += x + y + paper_x + paper_y
        _diagonal(axes, theme, min(values) - 0.01, max(values) + 0.01)
        axes.xaxis.set_major_locator(MaxNLocator(5))
        axes.set_title(f"$(W_\\infty, \\ell_\\infty)$, CE, $\\delta$ = {label}")
        axes.set_xlabel("$R = A_\\delta / A$")
    panels[0].set_ylabel("bound")
    figure.legend(*panels[1].get_legend_handles_labels(), loc="outside right upper")
    return figure


def _draw_losses(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the mean W-PGD accuracy of the three losses at (W_2, l_inf, 8/255).

    Claim c3 is the ordering of the three bars of a group. The paper's bars
    are the means of Table 1 over 60 networks, ours over the nine.
    """
    losses = {"ce": "CE", "dlr": "DLR", "redlr": "ReDLR"}
    ours = []
    for loss in losses:
        entries = [s[f"w2_linf_{loss}_16"] for s in _linf(curves)]
        ours.append(sum(_percent(e, "ours") for e in entries) / len(entries))
    paper = list(TABLE_1["linf"][1:])
    figure = Figure(figsize=(5.0, 3.6), layout="constrained")
    axes = figure.subplots()
    positions = range(len(losses))
    width = 0.38
    axes.bar(
        [p - width / 2 for p in positions],
        ours,
        width,
        color=theme.series[0],
        label="ours, nine networks",
    )
    axes.bar(
        [p + width / 2 for p in positions],
        paper,
        width,
        color=theme.muted,
        alpha=0.6,
        label="paper, Table 1",
    )
    axes.set_xticks(list(positions), list(losses.values()))
    axes.set_title(r"W-PGD loss at $(W_2, \ell_\infty)$, $\delta$ = 8/255")
    axes.set_ylim(0.0, 100.0)
    axes.set_ylabel("mean accuracy (%)")
    axes.legend(loc="upper right")
    return figure


RADII = {
    "linf": (r"\ell_\infty", ("1/510", "1/255", "2/255", "4/255", "8/255")),
    "l2": (r"\ell_2", ("1/32", "1/16", "1/8", "1/4", "1/2")),
}
"""Ground norm and the labels of the five integer budgets 1, 2, 4, 8, 16."""


def _w2_ratios(
    curves: Mapping[str, Any], family: str, field: str
) -> dict[int, float | None]:
    """Return the mean of $R = A_\\delta / A$ over the networks, per budget.

    At the budgets 1 and 2 the ratio is the one recorded with the bounds,
    Tables 6 and 8 for the paper. At 4, 8 and 16 it is the accuracy over the
    clean accuracy, Tables 3 and 4 for the paper. A budget without a value
    for every network gives `None`.
    """
    ground = family
    networks = [
        network["statistics"]
        for network in curves["networks"].values()
        if network["family"] == family
    ]
    means: dict[int, float | None] = {}
    for dt in (1, 2, 4, 8, 16):
        values = []
        for stats in networks:
            if dt <= 2:
                values.append(stats[f"w2_{ground}_redlr_{dt}/ratio"][field])
            else:
                attacked = stats[f"w2_{ground}_redlr_{dt}"][field]
                clean = stats["clean"][field]
                values.append(
                    None if attacked is None or clean is None else attacked / clean
                )
        known = [v for v in values if v is not None]
        means[dt] = sum(known) / len(known) if len(known) == len(values) else None
    return means


def _draw_w2_ratio(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the mean ratio $R$ under $(W_2, \\ell_r)$ against the radius.

    The radius axis is logarithmic in base 2, so halving the radius moves a
    point one tick to the left. The paper's two smallest radii come from
    Tables 6 and 8 and the three largest from Tables 3 and 4.
    """
    figure = Figure(figsize=(8.6, 3.8), layout="constrained")
    panels = figure.subplots(1, 2)
    for axes, (family, (ground, labels)) in zip(panels, RADII.items(), strict=True):
        ours = _w2_ratios(curves, family, "ours")
        paper = _w2_ratios(curves, family, "paper")
        budgets = list(ours)
        axes.plot(
            budgets,
            list(ours.values()),
            "o-",
            color=theme.series[0],
            markersize=6,
            label="ours",
        )
        for subset, marker, name in (
            ((4, 8, 16), "s", "paper, accuracy tables"),
            ((1, 2), "D", "paper, bound tables"),
        ):
            points = [(dt, paper[dt]) for dt in subset if paper[dt] is not None]
            if points:
                axes.plot(
                    [dt for dt, _ in points],
                    [value for _, value in points],
                    marker,
                    markerfacecolor="none",
                    markeredgecolor=theme.muted,
                    markersize=8,
                    label=name,
                )
        axes.set_xscale("log", base=2)
        axes.set_xticks(budgets, labels)
        axes.minorticks_off()
        axes.set_title(f"$(W_2, {ground})$, W-PGD-ReDLR")
        axes.set_xlabel(r"radius $\delta$")
    panels[0].set_ylabel(r"mean $R = A_\delta / A$")
    panels[0].legend(loc="lower left", fontsize=8.5)
    return figure


FIGURES = (
    FigureSpec("accuracy_drop", _draw_accuracy_drop),
    FigureSpec("bounds", _draw_bounds),
    FigureSpec("losses", _draw_losses),
    FigureSpec("w2_ratio", _draw_w2_ratio),
)
