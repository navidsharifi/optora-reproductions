from __future__ import annotations

import pytest
import torch
from torch.nn import functional

from ..losses import EPS, LOSSES, cross_entropy, dlr, redlr


def _logits(
    seed: int = 0, n: int = 16, k: int = 10
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, k, generator=generator, dtype=torch.float64)
    labels = torch.randint(k, (n,), generator=generator)
    return logits, labels


def _authors_dlr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """`DLR.forward` of the authors' `loss_fns.py`."""
    x_sorted, ind_sorted = x.sort(dim=1)
    ind = (ind_sorted[:, -1] == y).float()
    u = torch.arange(x.shape[0])
    return -(x[u, y] - x_sorted[:, -2] * ind - x_sorted[:, -1] * (1.0 - ind)) / (
        x_sorted[:, -1] - x_sorted[:, -3] + EPS
    )


def _authors_redlr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """`ReDLR.forward` of the authors' `loss_fns.py`."""
    x_sorted, ind_sorted = x.sort(dim=1)
    ind = (ind_sorted[:, -1] == y).float()
    u = torch.arange(x.shape[0])
    return (
        -(x[u, y] - x_sorted[:, -2]) / (x_sorted[:, -1] - x_sorted[:, -3] + EPS) * ind
    )


def test_cross_entropy_is_per_example() -> None:
    logits, labels = _logits()

    torch.testing.assert_close(
        cross_entropy(logits, labels),
        functional.cross_entropy(logits, labels, reduction="none"),
    )


@pytest.mark.parametrize("seed", range(5))
def test_dlr_and_redlr_match_the_authors(seed: int) -> None:
    logits, labels = _logits(seed)

    torch.testing.assert_close(dlr(logits, labels), _authors_dlr(logits, labels))
    torch.testing.assert_close(redlr(logits, labels), _authors_redlr(logits, labels))


def test_redlr_is_zero_on_misclassified_examples_and_dlr_on_correct_ones() -> None:
    logits, labels = _logits(n=64)
    correct = logits.argmax(1) == labels

    assert (redlr(logits, labels)[~correct] == 0).all()
    torch.testing.assert_close(
        redlr(logits, labels)[correct], dlr(logits, labels)[correct]
    )
    assert (dlr(logits, labels)[~correct] > 0).all()
    assert (dlr(logits, labels)[correct] < 0).all()


def test_dlr_is_invariant_to_shifting_and_scaling_the_logits() -> None:
    logits, labels = _logits()

    torch.testing.assert_close(dlr(3.0 * logits + 7.0, labels), dlr(logits, labels))


def test_dlr_and_redlr_need_three_classes() -> None:
    logits, labels = _logits(k=2)

    with pytest.raises(ValueError, match="three classes"):
        dlr(logits, labels)
    with pytest.raises(ValueError, match="three classes"):
        redlr(logits, labels)


def test_losses_are_differentiable_in_the_logits() -> None:
    logits, labels = _logits()
    for loss in LOSSES.values():
        points = logits.clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(loss(points, labels).sum(), points)
        assert torch.isfinite(gradient).all()
