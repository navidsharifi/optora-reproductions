"""Settings of the experiment, loaded from `configs/*.toml`."""

from __future__ import annotations

from dataclasses import dataclass

_DTYPES = ("float32", "float64")


def _check_seeds(name: str, seeds: tuple[int, ...]) -> None:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"{name} must be nonempty and distinct, got {seeds}")


def _check_fraction(name: str, value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {value}")


@dataclass(frozen=True)
class Config:
    r"""Settings of the three experiments of the reproduction.

    The repeated classification of Section 5.1 (claims c1 and c3) follows
    the authors' `toy_data.py`. Each round draws a Poisson number of users
    from the current group proportions, fits a logistic regression with
    unit-norm weights, and updates the expected user counts as
    $\lambda_k \leftarrow \lambda_k \min(a_k / s, c) + b$, where $a_k$ is
    the held-out accuracy of group $k$. The static imbalance experiment of
    Figure 6 (claim c2) and the median estimation of Figure 2 (claim c4)
    use the same models without the dynamics.

    Attributes:
        replicates: Seeds of the replicates of the repeated classification.
        rounds: Number of rounds of each replicate.
        initial_users: Expected number of users of each group at round 0.
        new_users: New users $b$ of each group per round.
        retention_scale: Accuracy $s$ at which retention reaches 1.
        retention_cap: Largest retention $c$.
        held_out: Size of the balanced held-out sample of each round.
        steps: Optimizer steps of each fit in the repeated classification.
        erm_learning_rate: Learning rate of the ERM fits.
        dro_learning_rate: Learning rate of the DRO fits.
        alpha_min: Smallest group proportion that the DRO radius protects.
        fixed_eta: Dual variable of the authors' fixed-eta DRO loss.
        window: Rounds of the running mean in Figure 5.
        report_round: Start of the running mean that c1 reads.
        imbalance_seeds: Seeds of the static imbalance experiment.
        minority_fractions: Minority proportions of Figure 6.
        imbalance_samples: Training size of each static fit.
        imbalance_held_out: Size of the balanced held-out sample.
        imbalance_steps: Optimizer steps of each static fit.
        imbalance_learning_rate: Learning rate of every static fit.
        median_seeds: Seeds of the median estimation.
        median_samples: Sample size of the median estimation.
        median_minority: Proportion of the minority group at $+1$.
        median_alpha_min: Smallest group proportion of its DRO radius.
        median_grid_points: Points of the grid of estimates on $[-2, 2]$.
        dtype: Floating-point type, `"float32"` or `"float64"`.
        device: PyTorch device.
    """

    replicates: tuple[int, ...]
    rounds: int
    initial_users: float
    new_users: float
    retention_scale: float
    retention_cap: float
    held_out: int
    steps: int
    erm_learning_rate: float
    dro_learning_rate: float
    alpha_min: float
    fixed_eta: float
    window: int
    report_round: int
    imbalance_seeds: tuple[int, ...]
    minority_fractions: tuple[float, ...]
    imbalance_samples: int
    imbalance_held_out: int
    imbalance_steps: int
    imbalance_learning_rate: float
    median_seeds: tuple[int, ...]
    median_samples: int
    median_minority: float
    median_alpha_min: float
    median_grid_points: int
    dtype: str = "float64"
    device: str = "cpu"

    def __post_init__(self) -> None:
        for name in ("replicates", "imbalance_seeds", "median_seeds"):
            _check_seeds(name, getattr(self, name))
        if self.rounds < 1 or self.window < 1:
            raise ValueError("rounds and window must be positive")
        if not 0 <= self.report_round <= self.rounds - self.window:
            raise ValueError("report_round must leave a full window before the end")
        if self.initial_users <= 0.0 or self.new_users < 0.0:
            raise ValueError("initial_users must be positive and new_users >= 0")
        if self.retention_scale <= 0.0 or not 0.0 < self.retention_cap <= 1.0:
            raise ValueError(
                "retention_scale must be positive, retention_cap in (0, 1]"
            )
        for name in ("held_out", "imbalance_held_out", "imbalance_samples"):
            if getattr(self, name) < 2:
                raise ValueError(f"{name} must be at least 2")
        if min(self.steps, self.imbalance_steps) < 1:
            raise ValueError("steps and imbalance_steps must be positive")
        for name in (
            "erm_learning_rate",
            "dro_learning_rate",
            "imbalance_learning_rate",
            "fixed_eta",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        for name in ("alpha_min", "median_alpha_min", "median_minority"):
            _check_fraction(name, getattr(self, name))
        if not self.minority_fractions:
            raise ValueError("minority_fractions must be nonempty")
        for fraction in self.minority_fractions:
            _check_fraction("every minority fraction", fraction)
        if self.median_samples < 2 or self.median_grid_points < 3:
            raise ValueError("median_samples >= 2 and median_grid_points >= 3")
        if self.dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {_DTYPES}, got {self.dtype!r}")
