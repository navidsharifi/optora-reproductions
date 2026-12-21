r"""Synthetic data of Section 6.

The population is $10^4$ draws of $x \sim N(0, 1)$, and the target is
$h = k_\sigma(1, \cdot) - k_\sigma(-1, \cdot)$, an element of the RKHS of
the Gaussian kernel $k_\sigma(x, y) = \exp(-(x - y)^2 / (2\sigma^2))$. A
training set draws $n$ points of the population with replacement, as the
authors' `sample_from_population` does, and observes $y = h(x) + \epsilon$
with Gaussian noise.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def gaussian_kernel(
    left: torch.Tensor, right: torch.Tensor, bandwidth: float
) -> torch.Tensor:
    r"""Evaluate the Gaussian kernel between two sets of scalar inputs.

    Args:
        left: Inputs of shape `(..., m)`.
        right: Inputs of shape `(..., n)`.
        bandwidth: Bandwidth $\sigma$.

    Returns:
        Kernel matrix of shape `(..., m, n)` with entries
        $\exp(-(x_i - y_j)^2 / (2\sigma^2))$.
    """
    difference = left.unsqueeze(-1) - right.unsqueeze(-2)
    return torch.exp(-(difference**2) / (2.0 * bandwidth**2))


def target(x: torch.Tensor, bandwidth: float) -> torch.Tensor:
    r"""Evaluate the ground truth $h = k_\sigma(1, \cdot) - k_\sigma(-1, \cdot)$.

    Args:
        x: Inputs of any shape.
        bandwidth: Bandwidth $\sigma$.

    Returns:
        $h(x)$, of the same shape as `x`.
    """
    scale = 2.0 * bandwidth**2
    return torch.exp(-((x - 1.0) ** 2) / scale) - torch.exp(-((x + 1.0) ** 2) / scale)


def population(seed: int, size: int, dtype: torch.dtype) -> torch.Tensor:
    """Draw the population inputs from a standard Gaussian.

    Args:
        seed: Seed of the draw.
        size: Number of points.
        dtype: Floating-point type of the result.

    Returns:
        Inputs of shape `(size,)` on CPU.
    """
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(size, generator=generator, dtype=dtype)


def training_sets(
    inputs: torch.Tensor,
    seeds: Sequence[int],
    num_samples: int,
    noise_std: float,
    bandwidth: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resample one noisy training set per seed from the population.

    Each seed draws its indices with replacement and then its noise from
    its own CPU generator, so a trial does not depend on the others.

    Args:
        inputs: Population inputs of shape `(N,)`.
        seeds: Seeds of the training sets.
        num_samples: Sample size $n$.
        noise_std: Standard deviation of the Gaussian label noise.
        bandwidth: Bandwidth of the target.

    Returns:
        Inputs and labels, each of shape `(len(seeds), num_samples)`, on
        the device and in the dtype of `inputs`.
    """
    xs, noises = [], []
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        index = torch.randint(0, inputs.shape[0], (num_samples,), generator=generator)
        xs.append(index)
        noises.append(torch.randn(num_samples, generator=generator, dtype=inputs.dtype))
    x = inputs[torch.stack(xs).to(inputs.device)]
    noise = torch.stack(noises).to(inputs.device)
    return x, target(x, bandwidth) + noise_std * noise
