r"""The attack losses of the paper, per example, as in the authors' `loss_fns.py`.

With $z$ the logits, $z_{(1)} \ge z_{(2)} \ge z_{(3)}$ the three largest and
$y$ the label, the difference of logits ratio of Croce and Hein (2020) is

$$
\mathrm{DLR}(z, y) = -\frac{z_y - \max_{i \ne y} z_i}{z_{(1)} - z_{(3)}},
$$

and the rectified version of Eq. (10) of Bai et al. (2023) keeps it only on
correctly classified examples,

$$
\mathrm{ReDLR}(z, y) = -\frac{z_y - z_{(2)}}{z_{(1)} - z_{(3)}}
    \mathbb 1\{z_y = z_{(1)}\},
$$

so it is zero once an example is misclassified and the attack spends no
budget on it. Both add $10^{-12}$ to the denominator, as the authors do.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from torch.nn import functional

EPS = 1e-12
"""Guard of the denominators, the constant `EPS` of the authors' code."""

Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""Map from logits of shape `(n, k)` and labels of shape `(n,)` to `(n,)`."""


def cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return the cross-entropy loss of every example."""
    return functional.cross_entropy(logits, labels, reduction="none")


def _sorted(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the sorted logits, the indicator of a correct top class, and $z_y$."""
    values, indices = logits.sort(dim=1)
    correct = (indices[:, -1] == labels).to(logits.dtype)
    true = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    return values, correct, true


def dlr(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return the difference of logits ratio loss of every example.

    Raises:
        ValueError: If there are fewer than three classes.
    """
    if logits.shape[1] < 3:
        raise ValueError(f"DLR needs at least three classes, got {logits.shape[1]}")
    values, correct, true = _sorted(logits, labels)
    runner_up = values[:, -2] * correct + values[:, -1] * (1.0 - correct)
    return -(true - runner_up) / (values[:, -1] - values[:, -3] + EPS)


def redlr(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return the rectified difference of logits ratio loss of every example.

    Raises:
        ValueError: If there are fewer than three classes.
    """
    if logits.shape[1] < 3:
        raise ValueError(f"ReDLR needs at least three classes, got {logits.shape[1]}")
    values, correct, true = _sorted(logits, labels)
    return -(true - values[:, -2]) / (values[:, -1] - values[:, -3] + EPS) * correct


LOSSES: Mapping[str, Loss] = {"ce": cross_entropy, "dlr": dlr, "redlr": redlr}
"""The three losses by the names used in records and configurations."""
