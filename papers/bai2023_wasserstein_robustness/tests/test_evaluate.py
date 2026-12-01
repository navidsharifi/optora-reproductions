from __future__ import annotations

import math

import pytest
import torch

from ..evaluate import (
    BoundInputs,
    bootstrap,
    bounds,
    ratio,
    resample_weights,
    unit_weights,
    weighted_mean,
)


def _inputs(order: float, seed: int = 0, n: int = 200) -> BoundInputs:
    generator = torch.Generator().manual_seed(seed)
    clean_correct = torch.rand(n, generator=generator) < 0.8
    clean_loss = torch.rand(n, generator=generator) + 2.0 * (~clean_correct)
    return BoundInputs(
        clean_correct=clean_correct,
        clean_loss=clean_loss,
        gradient_norm=torch.rand(n, generator=generator),
        step_correct=clean_correct & (torch.rand(n, generator=generator) < 0.9),
        step_loss=clean_loss + 0.1 * torch.rand(n, generator=generator),
        radius=0.05,
        order=order,
    )


def _paper_bounds(inputs: BoundInputs) -> tuple[float, float]:
    """Eqs. (12)-(14) of the paper written out with plain means."""
    correct = inputs.clean_correct
    accuracy = correct.double().mean()
    v0 = inputs.clean_loss.double().mean()
    w0 = inputs.clean_loss.double()[~correct].mean()
    q = 1.0 if inputs.order == math.inf else 2.0
    upsilon = inputs.gradient_norm.double().pow(q).mean().pow(1 / q)
    upper = inputs.step_correct.double().mean() / accuracy
    tilde = (w0 - inputs.step_loss.double().mean()) / (w0 - v0)
    bar = (w0 - v0 - inputs.radius * upsilon) / (w0 - v0)
    return float(upper), float(min(tilde, bar))


def test_weighted_mean_with_unit_weights_is_the_mean() -> None:
    values = torch.tensor([1.0, 2.0, 6.0])

    torch.testing.assert_close(
        weighted_mean(values, unit_weights(3)), torch.tensor([3.0], dtype=torch.float64)
    )


def test_weighted_mean_with_counts_is_the_mean_of_the_resample() -> None:
    values = torch.tensor([1.0, 2.0, 6.0, 10.0])
    counts = torch.tensor([[0.0, 2.0, 1.0, 1.0]], dtype=torch.float64)

    torch.testing.assert_close(
        weighted_mean(values, counts),
        torch.tensor([(2.0 + 2.0 + 6.0 + 10.0) / 4], dtype=torch.float64),
    )


@pytest.mark.parametrize("order", [math.inf, 2.0])
def test_bounds_follow_equations_12_to_14(order: float) -> None:
    inputs = _inputs(order)

    result = bounds(inputs, unit_weights(200))

    upper, lower = _paper_bounds(inputs)
    assert float(result.upper[0]) == pytest.approx(upper)
    assert float(result.lower[0]) == pytest.approx(lower)
    torch.testing.assert_close(
        result.lower, torch.minimum(result.lower_first_order, result.lower_linear)
    )


def test_bounds_on_a_resample_equal_bounds_on_the_resampled_arrays() -> None:
    inputs = _inputs(2.0)
    indices = torch.randint(200, (200,), generator=torch.Generator().manual_seed(1))
    counts = torch.bincount(indices, minlength=200).double().unsqueeze(0)
    resampled = BoundInputs(
        clean_correct=inputs.clean_correct[indices],
        clean_loss=inputs.clean_loss[indices],
        gradient_norm=inputs.gradient_norm[indices],
        step_correct=inputs.step_correct[indices],
        step_loss=inputs.step_loss[indices],
        radius=inputs.radius,
        order=inputs.order,
    )

    weighted = bounds(inputs, counts)
    direct = bounds(resampled, unit_weights(200))

    torch.testing.assert_close(weighted.upper, direct.upper)
    torch.testing.assert_close(weighted.lower, direct.lower)


def test_ratio_is_attacked_over_clean_accuracy() -> None:
    clean = torch.tensor([True, True, True, False])
    attacked = torch.tensor([True, False, False, False])

    torch.testing.assert_close(
        ratio(attacked, clean, unit_weights(4)),
        torch.tensor([1.0 / 3.0], dtype=torch.float64),
    )


def test_resample_weights_are_counts_summing_to_n() -> None:
    weights = resample_weights(50, 7, torch.Generator().manual_seed(0))

    assert weights.shape == (7, 50)
    assert (weights >= 0).all()
    torch.testing.assert_close(
        weights.sum(1), torch.full((7,), 50.0, dtype=torch.float64)
    )
    torch.testing.assert_close(weights, weights.round())


def test_bootstrap_interval_covers_the_estimate_and_is_reproducible() -> None:
    values = (torch.arange(400) % 5 == 0).double()
    statistics = {"mean": lambda weights: weighted_mean(values, weights)}

    first = bootstrap(statistics, 400, 300, seed=3, chunk=64)
    second = bootstrap(statistics, 400, 300, seed=3, chunk=64)

    low, high = first["mean"]
    assert low < 0.2 < high
    assert high - low == pytest.approx(2 * 1.96 * math.sqrt(0.2 * 0.8 / 400), rel=0.25)
    assert first == second


def test_bootstrap_pairs_statistics_on_the_same_resamples() -> None:
    values = torch.rand(100, generator=torch.Generator().manual_seed(2))
    statistics = {
        "mean": lambda weights: weighted_mean(values, weights),
        "shifted": lambda weights: weighted_mean(values + 1.0, weights),
    }

    intervals = bootstrap(statistics, 100, 200, seed=0)

    assert intervals["shifted"][0] == pytest.approx(intervals["mean"][0] + 1.0)
    assert intervals["shifted"][1] == pytest.approx(intervals["mean"][1] + 1.0)


def test_bootstrap_drops_values_that_are_not_finite() -> None:
    def statistic(weights: torch.Tensor) -> torch.Tensor:
        values = weights[:, 0].clone()
        values[0] = float("nan")
        return values

    low, high = bootstrap({"first": statistic}, 10, 20, seed=0)["first"]

    assert math.isfinite(low) and math.isfinite(high)
