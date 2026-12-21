"""Settings of the experiment, loaded from `configs/*.toml`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

_DTYPES = ("float32", "float64")


def lambda_grid(spec: tuple[float, ...]) -> torch.Tensor:
    """Return the regularization strengths described by a grid spec.

    Args:
        spec: `(first exponent, last exponent, number of points)` of a
            base-10 logarithmic grid, as `numpy.logspace` takes them.

    Returns:
        The float64 grid of shape `(number of points,)`.

    Raises:
        ValueError: If `spec` is not three numbers with at least one point.
    """
    if len(spec) != 3 or spec[2] < 1 or spec[2] != int(spec[2]):
        raise ValueError(f"a grid spec is (start, stop, count), got {spec}")
    return torch.logspace(spec[0], spec[1], int(spec[2]), dtype=torch.float64)


@dataclass(frozen=True)
class Config:
    r"""Settings of the Section 6 experiment and the Section 5 checks.

    The regression experiment has an easy and a hard regime. Each fits
    Gaussian kernel ridge regression on `*_trials` independent samples and
    reports the population RMSE for three regularizers. `norm` is
    $\lambda \lVert f \rVert_\sigma^2$, `product` is the paper's
    $\lambda \lVert f^2 \rVert_{\sigma/\sqrt 2}^2$, and `code` is what the
    authors' code evaluates for the latter (see `model.code_regularizer`).

    Attributes:
        population_seed: Seed of the population sample.
        population_size: Number of points of the population.
        bandwidth: Bandwidth $\sigma$ of the Gaussian kernel and of the
            target $h = k_\sigma(1, \cdot) - k_\sigma(-1, \cdot)$.
        easy_num_samples: Sample size $n$ of the easy regime.
        easy_noise_std: Standard deviation of the label noise, easy regime.
        easy_trials: Number of resampled training sets, easy regime. Trial
            $t$ draws its sample with seed $t$.
        hard_num_samples: Sample size $n$ of the hard regime.
        hard_noise_std: Standard deviation of the label noise, hard regime.
        hard_trials: Number of resampled training sets, hard regime.
        easy_norm_grid: Grid spec (see `lambda_grid`) of `norm`, easy.
        easy_product_grid: Grid spec of `product`, easy.
        easy_code_grid: Grid spec of `code`, easy.
        hard_norm_grid: Grid spec of `norm`, hard.
        hard_product_grid: Grid spec of `product`, hard.
        hard_code_grid: Grid spec of `code`, hard.
        cutoff: Relative eigenvalue cutoff of the fits. Every arm fits $f$
            in the span of the eigenvectors of $K$ with eigenvalue above
            `cutoff` times the largest (see `model.spectral_basis`).
        check_cutoff: A smaller cutoff at which the `product` arm is fitted
            again, as the `product_check` arm, to show how much the result
            depends on the cutoff.
        newton_iterations: Newton iterations of the `product` and `code`
            fits.
        trial_batch: Trials fitted together in one batch.
        mmd_seeds: Seeds of the instances of claims c3 and c4.
        lemma51_num_samples: Support size of the c3 instances.
        lemma52_num_samples: Support size of the c4 instances.
        loss_lambda: Strength of the `norm` fit whose squared residuals are
            the losses of the c3 and c4 instances.
        radius_fractions: Radii of c3 and c4 as fractions of the largest
            radius at which $q \ge 0$ is inactive, each in `(0, 1)`.
        lemma52_coefficients: Flat pairs $(a, b)$ of the c4 Gram matrices
            $aI + b\mathbf 1 \mathbf 1^\top$.
        dtype: Floating-point type of the regression, `"float32"` or
            `"float64"`.
        device: PyTorch device of the regression.
    """

    population_seed: int
    population_size: int
    bandwidth: float
    easy_num_samples: int
    easy_noise_std: float
    easy_trials: int
    hard_num_samples: int
    hard_noise_std: float
    hard_trials: int
    easy_norm_grid: tuple[float, ...]
    easy_product_grid: tuple[float, ...]
    easy_code_grid: tuple[float, ...]
    hard_norm_grid: tuple[float, ...]
    hard_product_grid: tuple[float, ...]
    hard_code_grid: tuple[float, ...]
    cutoff: float
    check_cutoff: float
    newton_iterations: int
    trial_batch: int
    mmd_seeds: tuple[int, ...]
    lemma51_num_samples: int
    lemma52_num_samples: int
    loss_lambda: float
    radius_fractions: tuple[float, ...]
    lemma52_coefficients: tuple[float, ...]
    dtype: str = "float64"
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.population_size < 2 or self.bandwidth <= 0.0:
            raise ValueError("population_size must be >= 2 and bandwidth positive")
        for name in ("easy", "hard"):
            if getattr(self, f"{name}_num_samples") < 2:
                raise ValueError(f"{name}_num_samples must be at least 2")
            if getattr(self, f"{name}_noise_std") < 0.0:
                raise ValueError(f"{name}_noise_std must be nonnegative")
            if getattr(self, f"{name}_trials") < 2:
                raise ValueError(f"{name}_trials must be at least 2")
            for arm in ("norm", "product", "code"):
                lambda_grid(getattr(self, f"{name}_{arm}_grid"))
        if not 0.0 < self.check_cutoff < self.cutoff < 1.0:
            raise ValueError("the cutoffs must satisfy 0 < check_cutoff < cutoff < 1")
        if self.newton_iterations < 1 or self.trial_batch < 1:
            raise ValueError("newton_iterations and trial_batch must be positive")
        if not self.mmd_seeds or len(set(self.mmd_seeds)) != len(self.mmd_seeds):
            raise ValueError("mmd_seeds must be nonempty and distinct")
        if min(self.lemma51_num_samples, self.lemma52_num_samples) < 2:
            raise ValueError("the c3 and c4 support sizes must be at least 2")
        if self.loss_lambda <= 0.0:
            raise ValueError(f"loss_lambda must be positive, got {self.loss_lambda}")
        if not self.radius_fractions or not all(
            0.0 < fraction < 1.0 for fraction in self.radius_fractions
        ):
            raise ValueError("radius_fractions must be nonempty and in (0, 1)")
        pairs = self.lemma52_coefficients
        if not pairs or len(pairs) % 2 or not all(a > 0.0 for a in pairs[::2]):
            raise ValueError("lemma52_coefficients must be pairs (a, b) with a > 0")
        if not all(b >= 0.0 for b in pairs[1::2]):
            raise ValueError("lemma52_coefficients must have b >= 0")
        if self.dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {_DTYPES}, got {self.dtype!r}")
