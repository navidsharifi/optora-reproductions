"""Tests of the logistic model, the objectives and the dual variable."""

from __future__ import annotations

import math

import optora
import pytest
import torch
import torch.nn.functional as F

from ..data import Users, draw_users, stack_users
from ..model import (
    CONVENTIONS,
    dro_objective,
    dual_value,
    erm_objective,
    eta_star,
    fit,
    fixed_eta_objective,
    group_accuracy,
    group_risks,
    initial_parameters,
    logistic_losses,
    logits,
    median_risks,
)

F64 = torch.float64


def users(sizes: tuple[int, ...] = (40, 25), share: float = 0.3) -> Users:
    proportions = torch.tensor([1.0 - share, share], dtype=F64)
    return stack_users(
        [
            draw_users(torch.Generator().manual_seed(seed), proportions, size)
            for seed, size in enumerate(sizes)
        ]
    )


def test_conventions_at_the_papers_alpha_min() -> None:
    radii = {name: convention(0.2) for name, convention in CONVENTIONS.items()}

    assert radii == pytest.approx({"eq5": 32.0, "code": 6.0, "tight": 4.0})
    assert CONVENTIONS["eq5"](0.1) == pytest.approx(162.0)


def test_eq5_radius_gives_the_constant_of_eq5() -> None:
    alpha = 0.2

    constant = math.sqrt(1.0 + CONVENTIONS["eq5"](alpha))

    assert constant == pytest.approx(math.sqrt(2.0 * (1.0 / alpha - 1.0) ** 2 + 1.0))


def test_initial_parameters_match_a_seeded_linear_layer() -> None:
    torch.manual_seed(0)
    layer = torch.nn.Linear(2, 1)
    expected = torch.cat([layer.weight.detach()[0], layer.bias.detach()]).double()

    torch.manual_seed(5)
    state = torch.random.get_rng_state()
    params = initial_parameters()

    assert torch.equal(params, expected)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_logistic_losses_equal_binary_cross_entropy() -> None:
    batch = users()
    params = torch.tensor([[0.6, 0.8, -0.1], [1.0, 0.0, 0.3]], dtype=F64)

    losses = logistic_losses(params, batch)

    expected = F.binary_cross_entropy_with_logits(
        logits(params, batch.features), batch.labels, reduction="none"
    )
    torch.testing.assert_close(losses, expected, rtol=1e-12, atol=1e-12)


def test_erm_and_fixed_eta_objectives_ignore_padding() -> None:
    losses = torch.tensor([[0.5, 1.5, 9.0], [0.2, 1.2, 2.0]], dtype=F64)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=F64)

    erm = erm_objective(mask)(losses)
    fixed = fixed_eta_objective(mask, 1.0)(losses)

    torch.testing.assert_close(erm, torch.tensor([1.0, 3.4 / 3.0], dtype=F64))
    torch.testing.assert_close(
        fixed, torch.tensor([0.125, (0.04 + 1.0) / 3.0], dtype=F64)
    )


def test_dro_objective_of_a_padded_batch_equals_each_unpadded_one() -> None:
    torch.manual_seed(0)
    losses = torch.rand(2, 6, dtype=F64)
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0], [1.0] * 6], dtype=F64)

    padded = dro_objective(mask, 3.0)(losses)

    first = dro_objective(torch.ones(1, 4, dtype=F64), 3.0)(losses[:1, :4])
    second = dro_objective(torch.ones(1, 6, dtype=F64), 3.0)(losses[1:])
    torch.testing.assert_close(
        padded, torch.cat([first, second]), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("radius", [0.5, 4.0, 32.0])
def test_eta_star_attains_optoras_worst_case(radius: float) -> None:
    torch.manual_seed(1)
    losses = torch.rand(3, 200, dtype=F64) ** 2
    mask = torch.ones_like(losses)
    mask[1, 150:] = 0.0

    eta = eta_star(losses, mask, radius)

    worst_case = dro_objective(mask, radius)(losses)
    torch.testing.assert_close(
        dual_value(losses, mask, radius, eta), worst_case, rtol=1e-12, atol=1e-12
    )


def test_eta_star_minimizes_the_dual_on_a_grid() -> None:
    torch.manual_seed(2)
    losses = torch.rand(1, 300, dtype=F64)
    mask = torch.ones_like(losses)
    radius = 6.0

    eta = eta_star(losses, mask, radius)

    grid = torch.linspace(-1.0, 1.0, 4001, dtype=F64)
    values = dual_value(losses.expand(4001, -1), mask.expand(4001, -1), radius, grid)
    assert float(dual_value(losses, mask, radius, eta)) <= float(values.min()) + 1e-12
    assert abs(float(eta) - float(grid[values.argmin()])) < 1e-3


def test_eta_star_is_the_largest_loss_when_the_ball_reaches_a_point_mass() -> None:
    losses = torch.tensor([[0.1, 0.4, 2.0]], dtype=F64)
    mask = torch.ones_like(losses)

    eta = eta_star(losses, mask, 100.0)

    assert float(eta) == pytest.approx(2.0, abs=1e-12)
    assert float(dual_value(losses, mask, 100.0, eta)) == pytest.approx(2.0)


def test_fit_projects_the_weights_to_unit_norm() -> None:
    batch = users()

    params = fit(batch, erm_objective(batch.mask), steps=10, learning_rate=0.1)

    norms = torch.linalg.vector_norm(params[:, :2], dim=-1)
    torch.testing.assert_close(norms, torch.ones(2, dtype=F64))
    assert not params.requires_grad


def test_fit_treats_every_batch_element_independently() -> None:
    batch = users((40, 25))

    together = fit(batch, dro_objective(batch.mask, 4.0), steps=30, learning_rate=0.1)

    for index, size in enumerate((40, 25)):
        alone = Users._make(tensor[index : index + 1, :size] for tensor in batch)
        single = fit(alone, dro_objective(alone.mask, 4.0), steps=30, learning_rate=0.1)
        torch.testing.assert_close(together[index], single[0], rtol=1e-10, atol=1e-12)


def test_fit_starts_every_element_from_the_same_point() -> None:
    batch = users()

    params = fit(batch, erm_objective(batch.mask), steps=0, learning_rate=0.1)

    start = initial_parameters()
    torch.testing.assert_close(params, start.expand(2, 3))


def test_dro_fit_raises_the_minority_accuracy_over_erm() -> None:
    batch = users((2000,), share=0.1)
    held = users((4000,), share=0.5)

    erm = fit(batch, erm_objective(batch.mask), steps=300, learning_rate=0.1)
    dro = fit(batch, dro_objective(batch.mask, 32.0), steps=300, learning_rate=0.1)

    minority = 1
    assert float(group_accuracy(dro, held)[0, minority]) > float(
        group_accuracy(erm, held)[0, minority]
    )


def test_group_accuracy_counts_each_group_and_skips_padding() -> None:
    features = torch.tensor(
        [[[1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 0.0]]], dtype=F64
    )
    score = torch.tensor([[1.0, 1.0, -1.0, 1.0]], dtype=F64)
    group = torch.tensor([[0, 0, 1, 1]])
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=F64)
    params = torch.tensor([[0.0, 1.0, 0.0]], dtype=F64)

    accuracy = group_accuracy(params, Users(features, score, group, mask))

    assert accuracy.tolist() == [[0.5, 0.0]]


def test_median_risks_equal_optoras_worst_case() -> None:
    targets = torch.tensor([-1.0, -0.9, -1.1, 1.0], dtype=F64)
    estimates = torch.tensor([-1.0, 0.0, 0.5], dtype=F64)

    risks = median_risks(estimates, targets, 9.0)

    losses = (estimates[:, None] - targets).abs()
    ambiguity_set = optora.ChiSquareAmbiguitySet(
        torch.full((4,), 0.25, dtype=F64), radius=9.0
    )
    torch.testing.assert_close(risks, ambiguity_set.worst_case_expectation(losses))
    assert torch.all(risks >= losses.mean(dim=-1) - 1e-12)


def test_group_risks_are_the_mean_absolute_error_of_each_group() -> None:
    targets = torch.tensor([-1.0, -0.8, 1.0], dtype=F64)
    group = torch.tensor([0, 0, 1])

    risks = group_risks(torch.tensor([0.0], dtype=F64), targets, group)

    torch.testing.assert_close(risks, torch.tensor([[0.9, 1.0]], dtype=F64))
