"""Tests of the synthetic data of Section 6."""

from __future__ import annotations

import pytest
import torch

from ..data import gaussian_kernel, population, target, training_sets

F64 = torch.float64
ROUNDING = 1e-15
"""A few float64 epsilons. A vectorized `exp` may round one argument
differently at different array positions, so values of order one that are
equal in exact arithmetic are compared at this tolerance."""


def test_gaussian_kernel_matches_its_formula() -> None:
    left = torch.tensor([0.0, 1.0, -2.0], dtype=F64)
    right = torch.tensor([0.5, -1.0], dtype=F64)

    kernel = gaussian_kernel(left, right, 2.0)

    expected = torch.exp(-((left[:, None] - right[None, :]) ** 2) / 8.0)
    assert kernel.shape == (3, 2)
    assert torch.allclose(kernel, expected, rtol=0.0, atol=ROUNDING)


def test_gaussian_kernel_batches_and_has_a_unit_diagonal() -> None:
    x = torch.randn(4, 6, dtype=F64, generator=torch.Generator().manual_seed(0))

    kernel = gaussian_kernel(x, x, 1.0)

    assert kernel.shape == (4, 6, 6)
    assert torch.allclose(kernel, kernel.mT, rtol=0.0, atol=ROUNDING)
    assert torch.equal(
        torch.diagonal(kernel, dim1=-2, dim2=-1), torch.ones(4, 6, dtype=F64)
    )


@pytest.mark.parametrize("bandwidth", [1.0, 0.5])
def test_target_is_the_difference_of_two_kernel_sections(bandwidth: float) -> None:
    x = torch.linspace(-3.0, 3.0, 13, dtype=F64)
    centres = torch.tensor([1.0, -1.0], dtype=F64)

    sections = gaussian_kernel(x, centres, bandwidth)

    assert torch.allclose(
        target(x, bandwidth), sections[:, 0] - sections[:, 1], rtol=0.0, atol=ROUNDING
    )


def test_target_is_odd_and_positive_on_the_right() -> None:
    x = torch.linspace(-3.0, 3.0, 601, dtype=F64)

    values = target(x, 1.0)

    assert torch.allclose(target(-x, 1.0), -values, rtol=0.0, atol=ROUNDING)
    assert (values[x > 0] > 0).all()


def test_population_is_reproducible_and_standard_normal() -> None:
    first = population(1, 10_000, F64)

    assert torch.equal(first, population(1, 10_000, F64))
    assert not torch.equal(first, population(2, 10_000, F64))
    assert first.dtype == F64 and first.shape == (10_000,)
    assert abs(float(first.mean())) < 0.05
    assert abs(float(first.std()) - 1.0) < 0.05


def test_training_sets_resample_the_population_with_noise() -> None:
    inputs = population(1, 50, F64)

    x, y = training_sets(inputs, [0, 1, 2], 7, 0.0, 1.0)

    assert x.shape == y.shape == (3, 7)
    assert torch.isin(x, inputs).all()
    assert torch.allclose(y, target(x, 1.0), rtol=0.0, atol=ROUNDING)


def test_a_trial_does_not_depend_on_the_other_trials() -> None:
    inputs = population(1, 200, F64)

    batch = training_sets(inputs, [3, 4, 5], 9, 0.3, 1.0)
    alone = training_sets(inputs, [4], 9, 0.3, 1.0)

    assert torch.equal(batch[0][1], alone[0][0])
    assert torch.allclose(batch[1][1], alone[1][0], rtol=0.0, atol=ROUNDING)


def test_noise_has_the_requested_scale() -> None:
    inputs = population(1, 1000, F64)

    x, y = training_sets(inputs, range(200), 50, 0.5, 1.0)

    assert abs(float((y - target(x, 1.0)).std()) - 0.5) < 0.02
