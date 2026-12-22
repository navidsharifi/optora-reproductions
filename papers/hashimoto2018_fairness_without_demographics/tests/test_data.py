"""Tests of the synthetic users and median targets."""

from __future__ import annotations

import math

import pytest
import torch

from ..data import (
    DIRECTIONS,
    MEANS,
    MEDIAN_CENTRES,
    NOISE_SCALE,
    draw_users,
    median_targets,
    poisson_size,
    stack_users,
)

F64 = torch.float64


def generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_draw_users_matches_the_authors_layout() -> None:
    share = torch.tensor([0.3, 0.7], dtype=F64)

    x, score, group = draw_users(generator(), share, 20_000)

    assert x.shape == (20_000, 2) and score.shape == group.shape == (20_000,)
    assert abs(float(group.double().mean()) - 0.7) < 0.02
    deviation = x - torch.tensor(MEANS, dtype=F64)[group]
    assert abs(float(deviation.std()) - NOISE_SCALE) < 0.01
    expected = torch.sum(torch.tensor(DIRECTIONS, dtype=F64)[group] * deviation, dim=-1)
    torch.testing.assert_close(score, expected, rtol=0.0, atol=1e-12)


def test_labels_follow_the_second_coordinate_on_both_groups() -> None:
    x, score, group = draw_users(generator(), torch.tensor([0.5, 0.5]), 20_000)

    agreement = ((x[:, 1] > 0) == (score > 0)).double().mean()
    assert float(agreement) > 0.75


def test_a_group_of_proportion_zero_never_appears() -> None:
    _, _, group = draw_users(generator(), torch.tensor([1.0, 0.0]), 500)

    assert int(group.sum()) == 0


def test_draws_depend_only_on_the_generator() -> None:
    share = torch.tensor([0.5, 0.5], dtype=F64)
    torch.manual_seed(123)

    first = draw_users(generator(7), share, 50)
    torch.manual_seed(456)
    second = draw_users(generator(7), share, 50)

    for left, right in zip(first, second, strict=True):
        assert torch.equal(left, right)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_draw_users_keeps_the_requested_dtype(dtype: torch.dtype) -> None:
    x, score, _ = draw_users(generator(), torch.tensor([0.5, 0.5]), 10, dtype)

    assert x.dtype == score.dtype == dtype


def test_stack_users_pads_with_masked_zeros() -> None:
    share = torch.tensor([0.5, 0.5], dtype=F64)
    small, large = (
        draw_users(generator(0), share, 3),
        draw_users(generator(1), share, 5),
    )

    users = stack_users([small, large])

    assert users.features.shape == (2, 5, 2)
    assert users.mask.tolist() == [[1.0, 1.0, 1.0, 0.0, 0.0], [1.0] * 5]
    assert torch.equal(users.features[0, :3], small[0])
    assert torch.equal(users.score[1], large[1])
    assert torch.equal(users.group[0, :3], small[2])
    assert float(users.features[0, 3:].abs().sum()) == 0.0
    assert users.labels.tolist()[1] == (large[1] > 0).double().tolist()


def test_poisson_size_has_the_expected_mean_and_a_floor_of_two() -> None:
    sizes = [
        poisson_size(generator(seed), torch.tensor([60.0, 40.0])) for seed in range(400)
    ]

    assert abs(sum(sizes) / len(sizes) - 100.0) < 2.0
    assert poisson_size(generator(), torch.tensor([0.0, 0.0])) == 2


def test_median_targets_have_the_two_groups_of_figure_2() -> None:
    targets, group = median_targets(generator(), 20_000, 0.1)

    assert abs(float(group.double().mean()) - 0.1) < 0.01
    for index, centre in enumerate(MEDIAN_CENTRES):
        members = targets[group == index]
        assert abs(float(members.mean()) - centre) < 0.01
        assert abs(float(members.std()) - 0.2) < 0.01
    assert not math.isnan(float(targets.sum()))
