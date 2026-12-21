"""Run the Section 6 experiment and the Section 5 checks, and write the records.

Usage::

    python -m papers.staib2019_kernel_dro.run \
        --config papers/staib2019_kernel_dro/configs/smoke.toml
"""

from __future__ import annotations

import argparse
import math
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
from .config import Config, lambda_grid
from .data import gaussian_kernel, population, target, training_sets
from .model import (
    lemma51_exact,
    lemma52_closed_form,
    mmd_worst_case,
    newton_fit,
    norm_fit,
    population_rmse,
    spectral_basis,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPOSITORY_ROOT / "results"
RUNS_DIR = REPOSITORY_ROOT / "runs" / PAPER_ID
ARMS = ("norm", "product", "code", "product_check")
NEWTON_ARMS = {
    "product": ("product", "cutoff"),
    "code": ("code", "cutoff"),
    "product_check": ("product", "check_cutoff"),
}
"""Regularizer and cutoff setting of each Newton-fitted arm."""
REGIMES = ("easy", "hard")
CONFIDENCE = 1.96
"""Normal quantile of the 95% intervals, as in the authors' notebooks."""


@dataclass(frozen=True)
class Regime:
    """Population RMSE of every arm over the trials of one regime.

    Attributes:
        lambdas: Regularization strengths of each arm, shape `(m,)`.
        rmse: Population RMSE of each arm, shape `(trials, m)`.
        decrement: Largest Newton decrement of the last iteration over
            trials and strengths, for the Newton-fitted arms.
        rank: Mean number of kept eigenvectors of $K$ over trials, at the
            `cutoff` and at the `check_cutoff` setting.
    """

    lambdas: dict[str, torch.Tensor]
    rmse: dict[str, torch.Tensor]
    decrement: dict[str, float]
    rank: dict[str, float]

    def best(self, arm: str) -> int:
        """Index of the strength with the lowest mean RMSE over trials."""
        return int(torch.argmin(self.rmse[arm].mean(dim=0)))


@dataclass(frozen=True)
class Identities:
    r"""Errors of Optora's MMD worst case against Lemmas 5.1 and 5.2.

    Every error is the largest over the radii, divided by the loss spread
    $\max_i \ell_i - \min_i \ell_i$.

    Attributes:
        condition: Condition number of each Lemma 5.1 Gram matrix.
        lemma51: Float64 error of each Lemma 5.1 instance.
        lemma51_float32: The same instance solved in float32.
        lemma52: Float64 error of each Lemma 5.2 instance, the largest over
            the pairs $(a, b)$.
        lemma52_condition: Condition number $(a + n b) / a$ of each pair.
    """

    condition: list[float]
    lemma51: list[float]
    lemma51_float32: list[float]
    lemma52: list[float]
    lemma52_condition: list[float]


def fit_regime(
    config: Config,
    regime: str,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> Regime:
    """Fit every arm on every trial of a regime and measure its RMSE.

    All arms see the same training sets, so their comparison is paired, as
    in the authors' notebooks. `product_check` refits `product` at the
    smaller `check_cutoff`.

    Args:
        config: Settings of the run.
        regime: `"easy"` or `"hard"`.
        inputs: Population inputs of shape `(N,)` on the run's device.
        targets: $h$ on the population, shape `(N,)`.

    Returns:
        The RMSE of every arm, trial and strength.
    """
    trials = getattr(config, f"{regime}_trials")
    grids = {"norm": "norm"} | {arm: spec[0] for arm, spec in NEWTON_ARMS.items()}
    lambdas = {
        arm: lambda_grid(getattr(config, f"{regime}_{grid}_grid")).to(inputs)
        for arm, grid in grids.items()
    }
    rmse: dict[str, list[torch.Tensor]] = {arm: [] for arm in ARMS}
    decrements: dict[str, list[torch.Tensor]] = {arm: [] for arm in NEWTON_ARMS}
    ranks: dict[str, list[torch.Tensor]] = {"cutoff": [], "check_cutoff": []}
    for start in range(0, trials, config.trial_batch):
        seeds = range(start, min(start + config.trial_batch, trials))
        x, y = training_sets(
            inputs,
            seeds,
            getattr(config, f"{regime}_num_samples"),
            getattr(config, f"{regime}_noise_std"),
            config.bandwidth,
        )
        kernel = gaussian_kernel(x, x, config.bandwidth)
        kernel_half = gaussian_kernel(x, x, math.sqrt(2.0) * config.bandwidth)
        bases = {name: spectral_basis(kernel, getattr(config, name)) for name in ranks}
        for name, basis in bases.items():
            ranks[name].append(torch.sum(1.0 - basis.dropped, dim=-1))
        fits = {"norm": norm_fit(bases["cutoff"], y, lambdas["norm"])}
        for arm, (regularizer, cutoff) in NEWTON_ARMS.items():
            fits[arm], decrement = newton_fit(
                bases[cutoff],
                kernel_half,
                y,
                lambdas[arm],
                regularizer,
                config.newton_iterations,
            )
            decrements[arm].append(decrement.amax())
        for arm, coefficients in fits.items():
            rmse[arm].append(
                population_rmse(coefficients, x, inputs, targets, config.bandwidth)
            )
    return Regime(
        lambdas=lambdas,
        rmse={arm: torch.cat(values) for arm, values in rmse.items()},
        decrement={
            arm: float(torch.stack(values).amax()) for arm, values in decrements.items()
        },
        rank={name: float(torch.cat(values).mean()) for name, values in ranks.items()},
    )


def _instance(
    config: Config, inputs: torch.Tensor, seed: int, num_samples: int, regime: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the squared residuals of a `norm` fit and the inputs of one set."""
    x, y = training_sets(
        inputs,
        [seed],
        num_samples,
        getattr(config, f"{regime}_noise_std"),
        config.bandwidth,
    )
    kernel = gaussian_kernel(x, x, config.bandwidth)
    lambdas = torch.tensor([config.loss_lambda], dtype=x.dtype)
    coefficients = norm_fit(spectral_basis(kernel, config.cutoff), y, lambdas)[:, 0]
    fitted = (kernel @ coefficients.unsqueeze(-1)).squeeze(-1)
    return ((fitted - y) ** 2)[0], x[0]


def _relative_error(
    worst_case: torch.Tensor, reference: torch.Tensor, loss: torch.Tensor
) -> float:
    spread = loss.amax() - loss.amin()
    return float(((worst_case.double() - reference).abs() / spread).amax())


def check_identities(config: Config) -> Identities:
    r"""Compare Optora's worst case of problem (23) with Lemmas 5.1 and 5.2.

    The Lemma 5.1 instances are the hard regime's noise on
    `lemma51_num_samples` points with the paper's Gaussian kernel, solved
    in float64 and in float32 against the exact closed form. The Lemma 5.2
    instances are the easy regime's noise on `lemma52_num_samples` points
    with $K = aI + b\mathbf 1 \mathbf 1^\top$. Every radius is a fraction
    of the largest radius at which $q \ge 0$ is inactive.

    Args:
        config: Settings of the run.

    Returns:
        The errors of every instance.
    """
    inputs = population(config.population_seed, config.population_size, torch.float64)
    fractions = torch.tensor(config.radius_fractions, dtype=torch.float64)
    result = Identities([], [], [], [], [])
    for seed in config.mmd_seeds:
        loss, x = _instance(config, inputs, seed, config.lemma51_num_samples, "hard")
        gram = gaussian_kernel(x, x, config.bandwidth)
        closed = lemma51_exact(loss, gram)
        radii = fractions * closed.largest_radius
        reference = closed.mean + radii * closed.slope
        eigenvalues = torch.linalg.eigvalsh(gram)
        result.condition.append(float(eigenvalues[-1] / eigenvalues[0].abs()))
        result.lemma51.append(
            _relative_error(mmd_worst_case(loss, gram, radii), reference, loss)
        )
        result.lemma51_float32.append(
            _relative_error(
                mmd_worst_case(loss.float(), gram.float(), radii.float()),
                reference,
                loss,
            )
        )

        loss, _ = _instance(config, inputs, seed, config.lemma52_num_samples, "easy")
        size = loss.shape[0]
        ones = torch.ones(size, size, dtype=loss.dtype)
        errors, conditions = [], []
        pairs = config.lemma52_coefficients
        for a, b in zip(pairs[::2], pairs[1::2], strict=True):
            closed = lemma52_closed_form(loss, a)
            radii = fractions * closed.largest_radius
            gram = a * torch.eye(size, dtype=loss.dtype) + b * ones
            worst_case = mmd_worst_case(loss, gram, radii)
            errors.append(
                _relative_error(worst_case, closed.mean + radii * closed.slope, loss)
            )
            conditions.append((a + size * b) / a)
        result.lemma52.append(max(errors))
        result.lemma52_condition.append(max(conditions))
    return result


def measure(config: Config) -> tuple[dict[str, Regime], Identities]:
    """Run both regimes and the identity checks.

    Args:
        config: Settings of the run.

    Returns:
        The regimes by name and the identity errors.
    """
    seed_everything(config.population_seed)
    dtype = getattr(torch, config.dtype)
    inputs = population(config.population_seed, config.population_size, dtype)
    inputs = inputs.to(config.device)
    targets = target(inputs, config.bandwidth)
    regimes = {}
    for regime in REGIMES:
        regimes[regime] = fit_regime(config, regime, inputs, targets)
        print(f"{regime} regime done", flush=True)
    return regimes, check_identities(config)


def claim_values(
    regimes: dict[str, Regime], identities: Identities
) -> list[list[float]]:
    """Measure every claim, one value per trial or instance.

    For c1 and c2 the value of trial $t$ is its `norm` RMSE minus its
    `product` RMSE, each at the strength with the lowest mean RMSE over
    trials. Their mean is the difference of the two best mean RMSEs that
    Figure 1 compares.

    Args:
        regimes: Output of `fit_regime` by regime name.
        identities: Output of `check_identities`.

    Returns:
        One list per claim in `CLAIMS` order.
    """
    gaps = []
    for name in REGIMES:
        regime = regimes[name]
        norm = regime.rmse["norm"][:, regime.best("norm")]
        product = regime.rmse["product"][:, regime.best("product")]
        gaps.append((norm - product).tolist())
    return [*gaps, identities.lemma51, identities.lemma52]


def claim_seeds(config: Config) -> list[tuple[int, ...]]:
    """Return the seeds behind each claim's values, in `CLAIMS` order."""
    return [
        tuple(range(config.easy_trials)),
        tuple(range(config.hard_trials)),
        config.mmd_seeds,
        config.mmd_seeds,
    ]


def _results(
    config: Config, regimes: dict[str, Regime], identities: Identities
) -> list[ClaimResult]:
    return [
        make_result(PAPER_ID, claim, seeds, values, config.device)
        for claim, seeds, values in zip(
            CLAIMS,
            claim_seeds(config),
            claim_values(regimes, identities),
            strict=True,
        )
    ]


def run(config: Config) -> list[ClaimResult]:
    """Run everything and build one record per claim.

    Args:
        config: Settings of the run.

    Returns:
        One record per entry of `CLAIMS`, in the same order.
    """
    return _results(config, *measure(config))


def curve_record(regimes: dict[str, Regime], identities: Identities) -> dict[str, Any]:
    """Return the series behind the figures.

    Args:
        regimes: Output of `fit_regime` by regime name.
        identities: Output of `check_identities`.

    Returns:
        For each regime and arm the strengths, the mean RMSE over trials
        and the half-width of its 95% interval, the Newton decrements, the
        mean numbers of kept eigenvectors, and the identity errors with the
        condition numbers.
    """
    record: dict[str, Any] = {}
    for name, regime in regimes.items():
        arms = {}
        for arm in ARMS:
            rmse = regime.rmse[arm]
            half_width = CONFIDENCE * rmse.std(dim=0) / math.sqrt(rmse.shape[0])
            arms[arm] = {
                "lambdas": regime.lambdas[arm].tolist(),
                "mean": rmse.mean(dim=0).tolist(),
                "half_width": half_width.tolist(),
            }
        record[name] = {
            "arms": arms,
            "newton_decrement": regime.decrement,
            "rank": regime.rank,
        }
    record["lemma51"] = {
        "condition": identities.condition,
        "error": identities.lemma51,
        "error_float32": identities.lemma51_float32,
    }
    record["lemma52"] = {
        "condition": identities.lemma52_condition,
        "error": identities.lemma52,
    }
    return record


def table(regimes: dict[str, Regime], identities: Identities) -> str:
    """Format the best strength of every arm and the identity errors.

    Args:
        regimes: Output of `fit_regime` by regime name.
        identities: Output of `check_identities`.

    Returns:
        Two Markdown tables.
    """
    lines = [
        "| Regime | Arm | Kept eigenvectors | Best lambda | Grid edge | Mean RMSE "
        "| 95% half-width | Newton decrement |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, regime in regimes.items():
        for arm in ARMS:
            best = regime.best(arm)
            rmse = regime.rmse[arm][:, best]
            edge = best in (0, regime.lambdas[arm].shape[0] - 1)
            half_width = CONFIDENCE * float(rmse.std()) / math.sqrt(rmse.shape[0])
            decrement = regime.decrement.get(arm)
            rank = regime.rank[NEWTON_ARMS.get(arm, ("", "cutoff"))[1]]
            lines.append(
                f"| {name} | {arm} | {rank:.1f} | "
                f"{float(regime.lambdas[arm][best]):.4g} | "
                f"{'yes' if edge else 'no'} | {float(rmse.mean()):.6f} | "
                f"{half_width:.6f} | "
                f"{'' if decrement is None else f'{decrement:.2e}'} |"
            )
    lines += [
        "",
        "| Instance | kappa(K) | Lemma 5.1 float64 | Lemma 5.1 float32 "
        "| kappa(K) * eps32 | Lemma 5.2 float64 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    epsilon = torch.finfo(torch.float32).eps
    for index, condition in enumerate(identities.condition):
        lines.append(
            f"| {index} | {condition:.2e} | {identities.lemma51[index]:.2e} | "
            f"{identities.lemma51_float32[index]:.2e} | {condition * epsilon:.2e} | "
            f"{identities.lemma52[index]:.2e} |"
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

    regimes, identities = measure(config)
    summary = table(regimes, identities)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    (args.table_dir / f"{args.config.stem}_table.md").write_text(
        summary + "\n", encoding="utf-8"
    )
    print(summary)
    write_curves(PAPER_ID, curve_record(regimes, identities), args.output_dir)
    for result in _results(config, regimes, identities):
        path = write_result(result, args.output_dir)
        status = "within" if result.within_tolerance else "outside"
        print(
            f"{result.claim.claim_id}: mean {result.mean:.6g}, std {result.std:.3g} "
            f"({status} tolerance) -> {path}"
        )


if __name__ == "__main__":
    main()
