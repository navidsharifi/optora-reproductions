r"""Synthetic data of Sections 4.2 and 5.1, as the authors' code draws it.

The classification task has two groups of users with features
$x = \mu_k + \delta$, $\delta \sim N(0, I/4)$, centred at
$\mu_0 = (-1.5, 0)$ and $\mu_1 = (1.5, 0)$, the layout of Figure 1. The
label of a user is the sign of $d_k^\top \delta$ with $d_k = (\mp 2/3,
\sqrt 8 / 3)$, so classifying by $x_2 > 0$ is accurate on both groups but
the best linear classifier of one group is at chance on the other. The
text of Section 5.1 puts $\mu_1$ at $(0, 1.5)$ and writes $d_k$ as
$(\mp 3/2, \sqrt 8 / 3)$; both read as typos against the code and Figure 1.

The median estimation task has a majority group at $-1$ and a minority
group at $+1$, each with spread $N(0, 1/25)$.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch

MEANS = ((-1.5, 0.0), (1.5, 0.0))
DIRECTIONS = ((-2.0 / 3.0, math.sqrt(8.0) / 3.0), (2.0 / 3.0, math.sqrt(8.0) / 3.0))
NOISE_SCALE = 0.5
MEDIAN_CENTRES = (-1.0, 1.0)
MEDIAN_SCALE = 0.2


class Users(NamedTuple):
    r"""A batch of samples of users, padded to a common size.

    Attributes:
        features: Features of shape `(b, m, 2)`, zero where padded.
        score: $d_k^\top \delta$ of shape `(b, m)`, whose sign is the label.
        group: Group index of shape `(b, m)`, 0 where padded.
        mask: 1 for a user and 0 for padding, shape `(b, m)`.
    """

    features: torch.Tensor
    score: torch.Tensor
    group: torch.Tensor
    mask: torch.Tensor

    @property
    def labels(self) -> torch.Tensor:
        """Binary labels, 1 where the score is positive."""
        return (self.score > 0).to(self.features.dtype)


def draw_users(
    generator: torch.Generator,
    proportions: torch.Tensor,
    size: int,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw `size` users of the two groups, as the authors' `draw_xyz`.

    Args:
        generator: Source of randomness of this sample.
        proportions: Group proportions of shape `(2,)`.
        size: Number of users.
        dtype: Floating-point type of the features.

    Returns:
        Features of shape `(size, 2)`, scores of shape `(size,)` and group
        indices of shape `(size,)`.
    """
    group = torch.multinomial(
        proportions.to(torch.float64), size, replacement=True, generator=generator
    )
    deviation = NOISE_SCALE * torch.randn(size, 2, generator=generator, dtype=dtype)
    means = torch.tensor(MEANS, dtype=dtype)[group]
    directions = torch.tensor(DIRECTIONS, dtype=dtype)[group]
    return means + deviation, torch.sum(directions * deviation, dim=-1), group


def stack_users(
    samples: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Users:
    """Pad samples of different sizes into one batch.

    Args:
        samples: Outputs of `draw_users`, one per batch element.

    Returns:
        The padded batch.
    """
    size = max(features.shape[0] for features, _, _ in samples)
    dtype = samples[0][0].dtype
    batch = len(samples)
    features = torch.zeros(batch, size, 2, dtype=dtype)
    score = torch.zeros(batch, size, dtype=dtype)
    group = torch.zeros(batch, size, dtype=torch.long)
    mask = torch.zeros(batch, size, dtype=dtype)
    for index, (x, s, g) in enumerate(samples):
        count = x.shape[0]
        features[index, :count] = x
        score[index, :count] = s
        group[index, :count] = g
        mask[index, :count] = 1.0
    return Users(features, score, group, mask)


def poisson_size(generator: torch.Generator, expected_users: torch.Tensor) -> int:
    """Draw the number of users of a round, a Poisson count per group.

    Args:
        generator: Source of randomness of the replicate.
        expected_users: Expected users of each group, shape `(2,)`.

    Returns:
        The total number of users, at least 2 so a fit has data.
    """
    counts = torch.poisson(expected_users.to(torch.float64), generator=generator)
    return max(int(counts.sum()), 2)


def median_targets(
    generator: torch.Generator,
    size: int,
    minority: float,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw the targets of the median estimation of Figure 2.

    Args:
        generator: Source of randomness.
        size: Number of targets.
        minority: Proportion of the group at $+1$.
        dtype: Floating-point type.

    Returns:
        Targets of shape `(size,)` and group indices of shape `(size,)`,
        1 for the minority.
    """
    group = (
        torch.rand(size, generator=generator, dtype=torch.float64) < minority
    ).long()
    spread = MEDIAN_SCALE * torch.randn(size, generator=generator, dtype=dtype)
    return torch.tensor(MEDIAN_CENTRES, dtype=dtype)[group] + spread, group
