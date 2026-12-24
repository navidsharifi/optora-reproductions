"""Figures of the report, drawn from the curve record and the claim records."""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from optora_reproductions.figures import FigureSpec, Theme
from optora_reproductions.results import ClaimResult

from .claims import C1_TAU, WORST_CLASS_TAU

FAMILY_COLOURS = {"erm": 0, "agnostic": 1, "advshift": 2, "optora": 3}
FAMILY_NAMES = {
    "erm": "ERM",
    "agnostic": "Agnostic",
    "advshift": "AdvShift",
    "optora": "Optora KL worst case",
}
STYLES = (":", "--", "-")
"""Line style of the smallest, middle and largest parameter of a family."""


def _mean(series: Sequence[Sequence[float]]) -> list[float]:
    """Return the mean over seeds of equally long series."""
    return [statistics.fmean(values) for values in zip(*series, strict=True)]


def _parameter(entry: Mapping[str, Any]) -> float:
    if entry["method"] == "agnostic":
        return float(entry["step_size"])
    return float(entry["radius"])


def _label(entry: Mapping[str, Any]) -> str:
    name = FAMILY_NAMES[entry["method"]]
    if entry["method"] == "erm":
        return name
    symbol = r"$\eta$" if entry["method"] == "agnostic" else "$r$"
    return f"{name}, {symbol} = {_parameter(entry):g}"


def _style(methods: Mapping[str, Mapping[str, Any]], entry: Mapping[str, Any]) -> str:
    """Return the line style of `entry` from its rank within its family."""
    family = sorted(
        {
            _parameter(other)
            for other in methods.values()
            if other["method"] == entry["method"]
        }
    )
    rank = family.index(_parameter(entry))
    return STYLES[min(len(STYLES) - 1, rank + len(STYLES) - len(family))]


def _claim_point(
    axes: Axes, theme: Theme, tau: float, result: ClaimResult | None
) -> None:
    """Mark the value read off the paper at `tau`, with its tolerance as error bar."""
    if result is None:
        return
    claim = result.claim
    axes.errorbar(
        [tau],
        [claim.paper_value],
        yerr=[[claim.tolerance], [claim.tolerance]],
        fmt="x",
        color=theme.ink,
        capsize=4,
        label=f"paper, AdvShift $r$ = 0.1 ({claim.claim_id})",
    )


def _draw_shift(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the error under label shift minus that of ERM, as Figure 9.

    Every line is the mean over seeds of the difference to the ERM model of
    the same seed, in percentage points. The crosses mark the values read
    off Figure 9 that claims c1 to c3 test, with their tolerance.
    """
    taus, methods = curves["taus"], curves["methods"]
    erm = methods["erm"]
    figure = Figure(figsize=(10.4, 4.4), layout="constrained")
    panels = figure.subplots(1, 2, sharex=True)
    for axes, split, title in zip(
        panels,
        ("train", "evaluation"),
        ("Training set", "Test set"),
        strict=True,
    ):
        baseline = erm[split]
        for entry in methods.values():
            differences = [
                [value - base for value, base in zip(run, ref, strict=True)]
                for run, ref in zip(entry[split], baseline, strict=True)
            ]
            axes.plot(
                taus,
                _mean(differences),
                linestyle=_style(methods, entry),
                color=theme.series[FAMILY_COLOURS[entry["method"]]],
                label=_label(entry),
            )
        axes.set_title(title)
        axes.set_xlabel(r"KL threshold $\tau$")
    _claim_point(panels[0], theme, WORST_CLASS_TAU, results.get("c3"))
    _claim_point(panels[1], theme, C1_TAU, results.get("c1"))
    _claim_point(panels[1], theme, WORST_CLASS_TAU, results.get("c2"))
    panels[0].set_ylabel("error minus ERM error (points)")
    handles, labels = panels[1].get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    figure.legend(
        unique.values(), unique.keys(), loc="outside right center", fontsize=8
    )
    return figure


def _draw_absolute(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the test error under label shift of ERM and of each middle parameter.

    Lines are means over seeds and bands span the smallest and largest seed,
    as the unnormalised Figure 10(b).
    """
    taus, methods = curves["taus"], curves["methods"]
    figure = Figure(figsize=(6.4, 4.2), layout="constrained")
    axes = figure.subplots()
    for entry in methods.values():
        if _style(methods, entry) != "--" and entry["method"] != "erm":
            continue
        colour = theme.series[FAMILY_COLOURS[entry["method"]]]
        runs = entry["evaluation"]
        axes.plot(taus, _mean(runs), color=colour, label=_label(entry))
        axes.fill_between(
            taus,
            [min(values) for values in zip(*runs, strict=True)],
            [max(values) for values in zip(*runs, strict=True)],
            color=colour,
            alpha=0.18,
        )
    axes.set_title("Test error under adversarial label shift")
    axes.set_xlabel(r"KL threshold $\tau$")
    axes.set_ylabel("error (%)")
    axes.legend(loc="lower right")
    return figure


def _draw_weights(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the class weights after training in decreasing order, as Figure 4.

    Each line is the mean over seeds of the sorted weights of one method at
    its middle parameter. The dotted line is the uniform weight 1 / 100.
    """
    methods = curves["methods"]
    figure = Figure(figsize=(6.4, 4.2), layout="constrained")
    axes = figure.subplots()
    uniform = 0.0
    for entry in methods.values():
        if entry["method"] == "erm":
            uniform = statistics.fmean(_mean(entry["weights"]))
            continue
        if _style(methods, entry) != "--":
            continue
        weights = _mean(entry["weights"])
        axes.plot(
            range(1, len(weights) + 1),
            weights,
            color=theme.series[FAMILY_COLOURS[entry["method"]]],
            label=_label(entry),
        )
    axes.axhline(uniform, color=theme.muted, linestyle=":", linewidth=1.2)
    axes.set_yscale("log")
    axes.set_title("Class weights after training")
    axes.set_xlabel("class, by decreasing weight")
    axes.set_ylabel(r"weight $\pi(y)$")
    axes.legend(loc="upper right")
    return figure


def _draw_appendix_d(
    theme: Theme, curves: Mapping[str, Any], results: Mapping[str, ClaimResult]
) -> Figure:
    """Draw the KL worst case of the losses (1, 2, 4) against the radius.

    The line is Optora's worst-case expected loss over the KL ball around
    the uniform distribution. The cross is the solution that Appendix D
    reports, at its own KL divergence, and the dot is Optora's maximizer at
    the radius of claim c6.
    """
    example = curves["appendix_d"]
    figure = Figure(figsize=(6.4, 4.2), layout="constrained")
    axes = figure.subplots()
    axes.plot(
        example["radii"],
        example["worst_case"],
        color=theme.series[3],
        label="Optora worst case (Gibbs tilt)",
    )
    axes.plot(
        [example["radius"]],
        [example["maximizer_value"]],
        "o",
        color=theme.series[3],
        label=f"maximizer at $r$ = {example['radius']:g}, "
        f"log-ratio {example['log_ratio']:.3f}",
    )
    axes.plot(
        [example["reported_divergence"]],
        [example["reported_value"]],
        "x",
        color=theme.ink,
        markersize=9,
        label=f"Appendix D solution, log-ratio {example['reported_log_ratio']:.3f}",
    )
    axes.set_title("Appendix D, losses (1, 2, 4) and a uniform nominal")
    axes.set_xlabel("KL radius $r$")
    axes.set_ylabel("expected loss")
    axes.legend(loc="lower right")
    return figure


FIGURES = (
    FigureSpec("shift", _draw_shift),
    FigureSpec("absolute", _draw_absolute),
    FigureSpec("weights", _draw_weights),
    FigureSpec("appendix_d", _draw_appendix_d),
)
