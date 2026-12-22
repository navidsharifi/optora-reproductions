"""Run the three experiments and write the claim records and the curve record.

Usage::

    python -m papers.hashimoto2018_fairness_without_demographics.run \
        --config papers/hashimoto2018_fairness_without_demographics/configs/smoke.toml
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from optora_reproductions.config import load_config
from optora_reproductions.results import (
    ClaimResult,
    make_result,
    write_curves,
    write_result,
)
from optora_reproductions.seeding import seed_everything

from . import PAPER_ID
from .claims import CLAIMS
from .config import Config
from .data import Users, draw_users, median_targets, poisson_size, stack_users
from .model import (
    CONVENTIONS,
    Objective,
    dro_objective,
    erm_objective,
    eta_star,
    fit,
    fixed_eta_objective,
    group_accuracy,
    group_risks,
    logistic_losses,
    median_risks,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPOSITORY_ROOT / "results"
RUNS_DIR = REPOSITORY_ROOT / "runs" / PAPER_ID
ARMS = ("erm", "fixed", "dro")
BALANCED = (0.5, 0.5)
HELD_OUT_SEED = 1_000_003
"""Seed of the held-out sample of the imbalance experiment.

The authors draw it with seed 0, which here would share its normal draws
with the training sample of seed 0, so a seed outside every seed list is
used instead.
"""
C2_FRACTION = 0.01
"""Minority proportion at which claim c2 reads the DRO accuracy."""
QUANTILES = (0.1, 0.5, 0.9)
"""Quantiles over replicates drawn in Figure 5, as in the authors' code."""
MEDIAN_ESTIMATORS = ("erm", "eq5", "tight")
CURVE_POINTS = 400
"""Largest number of grid intervals of a median risk curve in the record."""


@dataclass(frozen=True)
class Trajectory:
    """One arm of the repeated classification, for every replicate.

    Attributes:
        accuracy: Held-out accuracy of each group, shape `(R, T, 2)`.
        proportions: Group proportions of each round, shape `(R, T, 2)`.
        eta: Minimizing dual variable of Eq. (5) at the fitted model,
            shape `(R, T)`.
    """

    accuracy: torch.Tensor
    proportions: torch.Tensor
    eta: torch.Tensor

    def minority(self, series: torch.Tensor) -> torch.Tensor:
        """Select the group with the lower mean proportion of each replicate.

        Args:
            series: Values of each group, shape `(R, T, 2)`.

        Returns:
            The values of the minority group, shape `(R, T)`.
        """
        group = self.proportions.mean(dim=1).argmin(dim=-1)
        index = group[:, None, None].expand(-1, series.shape[1], 1)
        return series.gather(-1, index).squeeze(-1)


@dataclass(frozen=True)
class Median:
    """The median estimation of Figure 2, for every seed.

    Attributes:
        grid: Candidate estimates, shape `(g,)`.
        risks: Risk curve of each estimator, shape `(S, g)`.
        estimates: Minimizer of each risk curve, shape `(S,)`.
        group_risks: Mean absolute error of each group at the estimate,
            shape `(S, 2)`, group 1 the minority.
    """

    grid: torch.Tensor
    risks: dict[str, torch.Tensor]
    estimates: dict[str, torch.Tensor]
    group_risks: dict[str, torch.Tensor]


@dataclass(frozen=True)
class Outcome:
    """Everything one run measures.

    Attributes:
        trajectories: Repeated classification of each arm.
        duals: Minimizing dual variable at round 0 of each radius
            convention, shape `(R,)`.
        imbalance: Held-out accuracy of each arm in the imbalance
            experiment, shape `(S, F, 2)`, group 1 the minority.
        median: The median estimation.
    """

    trajectories: dict[str, Trajectory]
    duals: dict[str, torch.Tensor]
    imbalance: dict[str, torch.Tensor]
    median: Median


def _to(users: Users, device: torch.device) -> Users:
    return Users._make(tensor.to(device) for tensor in users)


def _objective(arm: str, mask: torch.Tensor, config: Config) -> Objective:
    if arm == "erm":
        return erm_objective(mask)
    if arm == "fixed":
        return fixed_eta_objective(mask, config.fixed_eta)
    return dro_objective(mask, CONVENTIONS["eq5"](config.alpha_min))


def _round_users(
    generators: Sequence[torch.Generator],
    proportions: torch.Tensor,
    expected: torch.Tensor,
    dtype: torch.dtype,
) -> Users:
    """Draw the training users of one round of every replicate."""
    return stack_users(
        [
            draw_users(generator, share, poisson_size(generator, users), dtype)
            for generator, share, users in zip(
                generators, proportions, expected, strict=True
            )
        ]
    )


def simulate(config: Config, arm: str) -> Trajectory:
    r"""Run the repeated classification of one arm, as the authors' `toy_data.py`.

    Each round draws the training users from the current proportions,
    fits the arm's model, measures the accuracy of each group on a balanced
    held-out sample, and updates the expected users as
    $\lambda_k \leftarrow \lambda_k \min(a_k / s, c) + b$. Every arm starts
    each replicate from the same seed.

    Args:
        config: Settings of the run.
        arm: `"erm"`, `"fixed"` or `"dro"`.

    Returns:
        The accuracy, the proportions and the dual variable of each round.
    """
    dtype, device = getattr(torch, config.dtype), torch.device(config.device)
    generators = [seed_everything(seed) for seed in config.replicates]
    expected = torch.full(
        (len(generators), 2), config.initial_users, dtype=torch.float64
    )
    balanced = torch.tensor(BALANCED, dtype=torch.float64)
    radius = CONVENTIONS["eq5"](config.alpha_min)
    rate = config.erm_learning_rate if arm == "erm" else config.dro_learning_rate
    accuracy, proportions, etas = [], [], []
    for round_index in range(config.rounds):
        share = expected / expected.sum(dim=-1, keepdim=True)
        train = _to(_round_users(generators, share, expected, dtype), device)
        held = stack_users(
            [
                draw_users(generator, balanced, config.held_out, dtype)
                for generator in generators
            ]
        )
        params = fit(train, _objective(arm, train.mask, config), config.steps, rate)
        score = group_accuracy(params, _to(held, device))
        etas.append(eta_star(logistic_losses(params, train), train.mask, radius))
        accuracy.append(score)
        proportions.append(share)
        retention = torch.clamp(
            score.cpu().double() / config.retention_scale, max=config.retention_cap
        )
        expected = expected * retention + config.new_users
        if (round_index + 1) % 50 == 0:
            print(f"{arm}: round {round_index + 1} of {config.rounds}", flush=True)
    return Trajectory(
        accuracy=torch.stack(accuracy, dim=1).cpu(),
        proportions=torch.stack(proportions, dim=1).to(dtype),
        eta=torch.stack(etas, dim=1).cpu(),
    )


def round_zero_duals(config: Config) -> dict[str, torch.Tensor]:
    """Fit the DRO model of round 0 under each radius convention.

    The training users are those of round 0 of `simulate`. A convention
    whose radius is not positive at `config.alpha_min` is left out.

    Args:
        config: Settings of the run.

    Returns:
        The minimizing dual variable of each replicate, by convention.
    """
    dtype, device = getattr(torch, config.dtype), torch.device(config.device)
    generators = [seed_everything(seed) for seed in config.replicates]
    expected = torch.full(
        (len(generators), 2), config.initial_users, dtype=torch.float64
    )
    share = expected / expected.sum(dim=-1, keepdim=True)
    train = _to(_round_users(generators, share, expected, dtype), device)
    duals = {}
    for name, convention in CONVENTIONS.items():
        radius = convention(config.alpha_min)
        if radius <= 0.0:
            continue
        objective = dro_objective(train.mask, radius)
        params = fit(train, objective, config.steps, config.dro_learning_rate)
        duals[name] = eta_star(logistic_losses(params, train), train.mask, radius).cpu()
    return duals


def imbalance(config: Config) -> dict[str, torch.Tensor]:
    """Fit every arm on static samples with a minority of each proportion.

    All seeds and proportions form one batch. Group 1 is the minority, and
    every model is scored on one balanced held-out sample.

    Args:
        config: Settings of the run.

    Returns:
        The accuracy of each group, shape `(S, F, 2)`, by arm.
    """
    dtype, device = getattr(torch, config.dtype), torch.device(config.device)
    balanced = torch.tensor(BALANCED, dtype=torch.float64)
    samples = []
    for seed in config.imbalance_seeds:
        generator = seed_everything(seed)
        for fraction in config.minority_fractions:
            share = torch.tensor([1.0 - fraction, fraction], dtype=torch.float64)
            samples.append(
                draw_users(generator, share, config.imbalance_samples, dtype)
            )
    train = _to(stack_users(samples), device)
    held_out = draw_users(
        torch.Generator().manual_seed(HELD_OUT_SEED),
        balanced,
        config.imbalance_held_out,
        dtype,
    )
    held = _to(stack_users([held_out] * len(samples)), device)
    shape = (len(config.imbalance_seeds), len(config.minority_fractions), 2)
    accuracy = {}
    for arm in ARMS:
        objective = _objective(arm, train.mask, config)
        params = fit(
            train, objective, config.imbalance_steps, config.imbalance_learning_rate
        )
        accuracy[arm] = group_accuracy(params, held).reshape(shape).cpu()
    return accuracy


def median(config: Config) -> Median:
    """Minimize the mean and the chi-square worst-case absolute error on a grid.

    Args:
        config: Settings of the run.

    Returns:
        The risk curves, the estimates and the group risks of each seed.
    """
    dtype = getattr(torch, config.dtype)
    grid = torch.linspace(-2.0, 2.0, config.median_grid_points, dtype=dtype)
    risks: dict[str, list[torch.Tensor]] = {name: [] for name in MEDIAN_ESTIMATORS}
    targets_and_groups = [
        median_targets(
            seed_everything(seed), config.median_samples, config.median_minority, dtype
        )
        for seed in config.median_seeds
    ]
    for targets, _ in targets_and_groups:
        risks["erm"].append((grid[:, None] - targets[None, :]).abs().mean(dim=-1))
        for name in MEDIAN_ESTIMATORS[1:]:
            radius = CONVENTIONS[name](config.median_alpha_min)
            risks[name].append(median_risks(grid, targets, radius))
    stacked = {name: torch.stack(curves) for name, curves in risks.items()}
    estimates = {name: grid[curves.argmin(dim=-1)] for name, curves in stacked.items()}
    groups = {
        name: torch.cat(
            [
                group_risks(estimate[None], targets, group)
                for estimate, (targets, group) in zip(
                    values, targets_and_groups, strict=True
                )
            ]
        )
        for name, values in estimates.items()
    }
    return Median(grid, stacked, estimates, groups)


def measure(config: Config) -> Outcome:
    """Run the three experiments.

    Args:
        config: Settings of the run.

    Returns:
        Everything the claims, the curves and the table read.
    """
    trajectories = {arm: simulate(config, arm) for arm in ARMS}
    duals = round_zero_duals(config)
    print("round 0 duals done", flush=True)
    accuracy = imbalance(config)
    print("imbalance done", flush=True)
    return Outcome(trajectories, duals, accuracy, median(config))


def running_mean(series: torch.Tensor, window: int) -> torch.Tensor:
    """Return the mean of every `window` consecutive rounds.

    Args:
        series: Values of shape `(R, T)`.
        window: Number of rounds of each mean.

    Returns:
        Means of shape `(R, T - window + 1)`, entry `t` over rounds
        `t, ..., t + window - 1`.
    """
    return series.unfold(-1, window, 1).mean(dim=-1)


def minority_accuracy(trajectory: Trajectory, window: int) -> torch.Tensor:
    """Return the running mean of the minority accuracy, shape `(R, T - window + 1)`."""
    return running_mean(trajectory.minority(trajectory.accuracy), window)


def _fraction_index(config: Config) -> int:
    if C2_FRACTION not in config.minority_fractions:
        raise ValueError(f"minority_fractions must contain {C2_FRACTION} for claim c2")
    return config.minority_fractions.index(C2_FRACTION)


def claim_values(config: Config, outcome: Outcome) -> list[list[float]]:
    """Measure every claim, one value per replicate or seed.

    For c1 the value of replicate $r$ is the running mean of its DRO
    minority accuracy minus that of its ERM minority accuracy, both over
    the rounds from `report_round` on. Each arm's minority is the group
    with the lower mean proportion over the run. For c2 it is the
    minority accuracy of the DRO model at a 1% minority.

    Args:
        config: Settings of the run.
        outcome: Output of `measure`.

    Returns:
        One list per claim in `CLAIMS` order.
    """
    dro, erm = (
        minority_accuracy(outcome.trajectories[arm], config.window)[
            :, config.report_round
        ]
        for arm in ("dro", "erm")
    )
    minority = outcome.imbalance["dro"][:, _fraction_index(config), 1]
    return [
        (dro - erm).tolist(),
        minority.tolist(),
        outcome.duals["eq5"].tolist(),
        outcome.median.estimates["eq5"].tolist(),
    ]


def claim_seeds(config: Config) -> list[tuple[int, ...]]:
    """Return the seeds behind each claim's values, in `CLAIMS` order."""
    return [
        config.replicates,
        config.imbalance_seeds,
        config.replicates,
        config.median_seeds,
    ]


def _results(config: Config, outcome: Outcome) -> list[ClaimResult]:
    return [
        make_result(PAPER_ID, claim, seeds, values, config.device)
        for claim, seeds, values in zip(
            CLAIMS, claim_seeds(config), claim_values(config, outcome), strict=True
        )
    ]


def run(config: Config) -> list[ClaimResult]:
    """Run everything and build one record per claim.

    Args:
        config: Settings of the run.

    Returns:
        One record per entry of `CLAIMS`, in the same order.
    """
    return _results(config, measure(config))


def _quantiles(series: torch.Tensor) -> dict[str, list[float]]:
    levels = torch.tensor(QUANTILES, dtype=series.dtype)
    values = torch.quantile(series, levels, dim=0)
    return {
        f"q{round(100 * level)}": row.tolist()
        for level, row in zip(QUANTILES, values, strict=True)
    }


def curve_record(config: Config, outcome: Outcome) -> dict[str, Any]:
    """Return the series behind the figures.

    Args:
        config: Settings of the run.
        outcome: Output of `measure`.

    Returns:
        For each arm the 10%, 50% and 90% quantiles over replicates of the
        running means of the minority accuracy and proportion and of the
        dual variable; the round-0 dual variables by convention; the mean
        group accuracies of the imbalance experiment; and the mean median
        risk curves on a grid of at most `CURVE_POINTS` intervals.
    """
    dynamics: dict[str, Any] = {
        "window": config.window,
        "report_round": config.report_round,
    }
    for arm, trajectory in outcome.trajectories.items():
        dynamics[arm] = {
            "minority_accuracy": _quantiles(
                minority_accuracy(trajectory, config.window)
            ),
            "minority_proportion": _quantiles(
                running_mean(trajectory.minority(trajectory.proportions), config.window)
            ),
            "eta": _quantiles(trajectory.eta),
        }
    imbalanced: dict[str, Any] = {"fractions": list(config.minority_fractions)}
    for arm, accuracy in outcome.imbalance.items():
        mean = accuracy.mean(dim=0)
        imbalanced[arm] = {
            "majority": mean[:, 0].tolist(),
            "minority": mean[:, 1].tolist(),
        }
    result = outcome.median
    stride = max(1, (result.grid.shape[0] - 1) // CURVE_POINTS)
    return {
        "dynamics": dynamics,
        "round_zero_eta": {
            name: values.tolist() for name, values in outcome.duals.items()
        },
        "imbalance": imbalanced,
        "median": {
            "grid": result.grid[::stride].tolist(),
            "risks": {
                name: curves.mean(dim=0)[::stride].tolist()
                for name, curves in result.risks.items()
            },
            "estimates": {
                name: values.tolist() for name, values in result.estimates.items()
            },
            "group_risks": {
                name: values.mean(dim=0).tolist()
                for name, values in result.group_risks.items()
            },
        },
    }


def table(config: Config, outcome: Outcome) -> str:
    """Format the main numbers of the run as Markdown tables.

    Args:
        config: Settings of the run.
        outcome: Output of `measure`.

    Returns:
        Four Markdown tables, one per experiment and one of dual variables.
    """
    start = config.report_round
    lines = [
        f"| Arm | Minority accuracy, rounds {start} to {start + config.window - 1} "
        "(median, 10% to 90%) | Minority proportion | Median eta |",
        "| --- | --- | --- | --- |",
    ]
    for arm, trajectory in outcome.trajectories.items():
        accuracy = minority_accuracy(trajectory, config.window)[:, start]
        share = running_mean(
            trajectory.minority(trajectory.proportions), config.window
        )[:, start]
        low, middle, high = torch.quantile(
            accuracy, torch.tensor(QUANTILES, dtype=accuracy.dtype)
        )
        eta = float(trajectory.eta[:, start:].median())
        lines.append(
            f"| {arm} | {float(middle):.3f} ({float(low):.3f} to {float(high):.3f}) | "
            f"{float(share.median()):.3f} | {eta:.3f} |"
        )
    lines += [
        "",
        "| Convention | Radius | Round-0 eta (mean, min to max) |",
        "| --- | --- | --- |",
    ]
    for name, values in outcome.duals.items():
        radius = CONVENTIONS[name](config.alpha_min)
        lines.append(
            f"| {name} | {radius:.4g} | {float(values.mean()):.4f} "
            f"({float(values.min()):.4f} to {float(values.max()):.4f}) |"
        )
    lines += [
        "",
        "| Minority proportion | "
        + " | ".join(f"{arm} minority / majority" for arm in ARMS)
        + " |",
    ]
    lines.append("| --- |" + " --- |" * len(ARMS))
    for index, fraction in enumerate(config.minority_fractions):
        cells = []
        for arm in ARMS:
            mean = outcome.imbalance[arm][:, index].mean(dim=0)
            cells.append(f"{float(mean[1]):.3f} / {float(mean[0]):.3f}")
        lines.append(f"| {fraction:g} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Estimator | Radius | Estimate (mean, std) | Majority risk | Minority risk |",
    ]
    lines.append("| --- | --- | --- | --- | --- |")
    result = outcome.median
    for name in MEDIAN_ESTIMATORS:
        radius = 0.0 if name == "erm" else CONVENTIONS[name](config.median_alpha_min)
        estimate, groups = result.estimates[name], result.group_risks[name].mean(dim=0)
        spread = float(estimate.std()) if estimate.numel() > 1 else 0.0
        lines.append(
            f"| {name} | {radius:.4g} | {float(estimate.mean()):.4f} ({spread:.4f}) | "
            f"{float(groups[0]):.4f} | {float(groups[1]):.4f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, run, and write the records, curves and table.

    Args:
        argv: Command-line arguments without the program name.
    """
    parser = argparse.ArgumentParser(description="Run the reproduction.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--table-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args(argv)
    config = load_config(args.config, Config)

    outcome = measure(config)
    summary = table(config, outcome)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    (args.table_dir / f"{args.config.stem}_table.md").write_text(
        summary + "\n", encoding="utf-8"
    )
    print(summary)
    write_curves(PAPER_ID, curve_record(config, outcome), args.output_dir)
    for result in _results(config, outcome):
        path = write_result(result, args.output_dir)
        status = "within" if result.within_tolerance else "outside"
        print(
            f"{result.claim.claim_id}: mean {result.mean:.6g}, std {result.std:.3g} "
            f"({status} tolerance) -> {path}"
        )


if __name__ == "__main__":
    main()
