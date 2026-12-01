r"""Accuracies, the bounds of Section 5, and bootstrap intervals over test images.

Every statistic is a function of per-image arrays and of a matrix of image
weights $w \in \mathbb R^{B \times n}$. With all weights equal to one it is
the statistic of the test set, and with the counts of a resample drawn with
replacement it is the statistic of that resample. All statistics of one run
read the same weight matrices, so the intervals are paired across networks,
attacks and claims.

With $S$ the correctly classified clean images, $A = \hat P(S)$,
$V(0) = \mathbb E_{\hat P} J$, $W(0) = \mathbb E_{\hat P}[J \mid S^c]$ and
$Q_\delta$ the W-FGSM end point, the bounds of the ratio
$R = A_\delta / A$ are

$$
R^u = \frac{Q_\delta(S)}{A}, \qquad
R^l = \min\Big\{
    \frac{W(0) - \mathbb E_{Q_\delta} J}{W(0) - V(0)},\
    \frac{W(0) - V(0) - \delta \Upsilon}{W(0) - V(0)} \Big\},
$$

Eq. (12) and Eqs. (13)-(14) with $R^l = \min\{\tilde R^l, \bar R^l\}$, as in
Section 6.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from prototypes.continuous_wasserstein import conjugate

Statistic = Callable[[torch.Tensor], torch.Tensor]
"""Map from image weights of shape `(B, n)` to one value per row, `(B,)`."""


def unit_weights(num_examples: int) -> torch.Tensor:
    """Return the weights of the test set itself, shape `(1, n)`, float64."""
    return torch.ones((1, num_examples), dtype=torch.float64)


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Return the weighted mean of per-image `values` for every row of `weights`.

    Args:
        values: Per-image values of shape `(n,)`, any real or boolean dtype.
        weights: Image weights of shape `(B, n)`, float64.

    Returns:
        Tensor of shape `(B,)`.
    """
    return weights @ values.to(weights.dtype) / weights.sum(1)


@dataclass(frozen=True)
class BoundInputs:
    r"""Per-image inputs of the bounds, from one W-FGSM run.

    Attributes:
        clean_correct: Whether each clean image is classified correctly.
        clean_loss: Loss $J$ of each clean image.
        gradient_norm: $\lVert \nabla_x J \rVert_s$ of each clean image.
        step_correct: Whether each image at $Q_\delta$ is classified
            correctly.
        step_loss: Loss of each image at $Q_\delta$.
        radius: Radius $\delta$ of the ball.
        order: Wasserstein order $p$.
    """

    clean_correct: torch.Tensor
    clean_loss: torch.Tensor
    gradient_norm: torch.Tensor
    step_correct: torch.Tensor
    step_loss: torch.Tensor
    radius: float
    order: float


@dataclass(frozen=True)
class Bounds:
    r"""The bounds of $R$ for every row of the image weights.

    Attributes:
        upper: $R^u$, shape `(B,)`.
        lower: $R^l$, shape `(B,)`.
        lower_first_order: $\tilde R^l$, the term with the W-FGSM loss.
        lower_linear: $\bar R^l$, the term with $\delta \Upsilon$.
        sensitivity: $\Upsilon$.
    """

    upper: torch.Tensor
    lower: torch.Tensor
    lower_first_order: torch.Tensor
    lower_linear: torch.Tensor
    sensitivity: torch.Tensor


def bounds(inputs: BoundInputs, weights: torch.Tensor) -> Bounds:
    """Compute $R^u$ and $R^l$ under the image weights.

    Args:
        inputs: Per-image inputs from W-FGSM.
        weights: Image weights of shape `(B, n)`, float64.

    Returns:
        The bounds for every row of `weights`.
    """
    correct = inputs.clean_correct
    accuracy = weighted_mean(correct, weights)
    loss = inputs.clean_loss.to(weights.dtype)
    expected = weighted_mean(loss, weights)
    wrong = (~correct).to(weights.dtype)
    expected_wrong = (weights @ (loss * wrong)) / (weights @ wrong)
    dual_order = conjugate(inputs.order)
    sensitivity = weighted_mean(
        inputs.gradient_norm.to(weights.dtype).pow(dual_order), weights
    ).pow(1.0 / dual_order)
    shifted = weighted_mean(inputs.step_loss, weights)
    gap = expected_wrong - expected
    first_order = (expected_wrong - shifted) / gap
    linear = (gap - inputs.radius * sensitivity) / gap
    return Bounds(
        upper=weighted_mean(inputs.step_correct, weights) / accuracy,
        lower=torch.minimum(first_order, linear),
        lower_first_order=first_order,
        lower_linear=linear,
        sensitivity=sensitivity,
    )


def ratio(
    attacked: torch.Tensor, clean: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Return $R = A_\\delta / A$ for every row of the image weights.

    Args:
        attacked: Whether each image survives the attack, shape `(n,)`.
        clean: Whether each clean image is classified correctly.
        weights: Image weights of shape `(B, n)`, float64.

    Returns:
        Tensor of shape `(B,)`.
    """
    return weighted_mean(attacked, weights) / weighted_mean(clean, weights)


def resample_weights(
    num_examples: int, resamples: int, generator: torch.Generator
) -> torch.Tensor:
    """Draw the counts of `resamples` bootstrap resamples of the images.

    Args:
        num_examples: Number of images $n$.
        resamples: Number of resamples $B$.
        generator: CPU generator the draws come from.

    Returns:
        Counts of shape `(B, n)`, float64, each row summing to $n$.
    """
    indices = torch.randint(
        num_examples, (resamples, num_examples), generator=generator
    )
    counts = torch.zeros((resamples, num_examples), dtype=torch.float64)
    return counts.scatter_add_(1, indices, torch.ones_like(counts))


def bootstrap(
    statistics: Mapping[str, Statistic],
    num_examples: int,
    resamples: int,
    seed: int,
    chunk: int = 200,
    level: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap intervals over the test images, paired across statistics.

    Args:
        statistics: Statistics by name.
        num_examples: Number of images $n$.
        resamples: Number of resamples.
        seed: Seed of the resamples.
        chunk: Resamples drawn at a time, which bounds the memory.
        level: Coverage of the intervals.

    Returns:
        The lower and upper end of the interval of every statistic. A value
        that is not finite in a resample is left out of its interval.
    """
    generator = torch.Generator().manual_seed(seed)
    draws: dict[str, list[torch.Tensor]] = {name: [] for name in statistics}
    for start in range(0, resamples, chunk):
        weights = resample_weights(
            num_examples, min(chunk, resamples - start), generator
        )
        for name, statistic in statistics.items():
            draws[name].append(statistic(weights))
    tail = (1.0 - level) / 2.0
    quantiles = torch.tensor([tail, 1.0 - tail], dtype=torch.float64)
    intervals = {}
    for name, values in draws.items():
        finite = torch.cat(values)
        finite = finite[torch.isfinite(finite)]
        low, high = torch.quantile(finite, quantiles).tolist()
        intervals[name] = (low, high)
    return intervals
