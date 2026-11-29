from __future__ import annotations

import math

import pytest
import torch

from prototypes.continuous_wasserstein import (
    conjugate,
    first_order_sensitivity,
    project_ball,
    steepest_ascent,
    transport_cost,
    wasserstein_distance,
)

THREATS = [(math.inf, math.inf), (math.inf, 2.0), (2.0, math.inf), (2.0, 2.0)]
EPS = 1e-8


def _images(seed: int, n: int = 6, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 4, 4, generator=generator, dtype=dtype)


def _authors_conjugates(order: float, ground: float) -> tuple[int, int]:
    """The integers `q` and `s` that the authors' code takes as arguments."""
    return (1 if order == math.inf else 2), (1 if ground == math.inf else 2)


def _authors_data_dist(
    first: torch.Tensor | int, second: torch.Tensor, q: int, s: int
) -> float:
    """`Attacker.data_dist` of the authors' `attacker.py`."""
    r = float("inf") if s == 1 else 2
    p = float("inf") if q == 1 else 2
    norm = (first - second).norm(p=r, dim=(1, 2, 3))
    return float(norm.pow(p).mean().pow(1 / p).item())


def _authors_adv_dir(grad: torch.Tensor, q: int, s: int) -> torch.Tensor:
    """`Attacker.adv_dir` of the authors' `attacker.py`, after the gradient."""
    grad_norm: torch.Tensor = grad.norm(p=s, dim=(1, 2, 3)).reshape((-1, 1, 1, 1))
    direction = (
        torch.sign(grad) * torch.abs(grad).pow(s - 1) * (grad_norm + EPS).pow(q - s)
    )
    if q == 1:
        return direction
    return direction / (_authors_data_dist(0, direction, q, s) + EPS)


def _authors_proj(
    x_cur: torch.Tensor, x: torch.Tensor, delta: float, q: int, s: int
) -> torch.Tensor:
    """`Attacker.proj` of the authors' `attacker.py`, for the cases we share."""
    if q == 1:
        assert s == 1
        return x + (x_cur - x).clamp(-delta, delta)
    dist = _authors_data_dist(x_cur, x, q, s)
    r = min(1.0, delta / (dist + EPS))
    img_dist = (x_cur - x).norm(p=float("inf"), dim=(1, 2, 3)).reshape(-1, 1, 1, 1)
    if s == 1:
        return x + (x_cur - x).clamp(-r * img_dist, r * img_dist)
    return x + (x_cur - x) * r


def test_conjugate_of_two_and_infinity() -> None:
    assert conjugate(2.0) == 2.0
    assert conjugate(math.inf) == 1.0


@pytest.mark.parametrize("exponent", [1.0, 3.0, 0.5])
def test_unsupported_exponents_are_rejected(exponent: float) -> None:
    images = _images(0)
    with pytest.raises(ValueError, match="2 or math.inf"):
        conjugate(exponent)
    with pytest.raises(ValueError, match="2 or math.inf"):
        transport_cost(images, images, exponent)
    with pytest.raises(ValueError, match="2 or math.inf"):
        first_order_sensitivity(images, exponent, 2.0)
    with pytest.raises(ValueError, match="2 or math.inf"):
        steepest_ascent(images, exponent, 2.0)
    with pytest.raises(ValueError, match="2 or math.inf"):
        project_ball(images, images, 0.1, exponent, 2.0)


def test_transport_cost_is_the_norm_of_each_move() -> None:
    inputs = torch.zeros(2, 1, 2, 2)
    points = torch.tensor([[3.0, 0.0, 0.0, 4.0], [1.0, -2.0, 2.0, 0.0]]).reshape(
        2, 1, 2, 2
    )

    assert transport_cost(points, inputs, 2.0).tolist() == [5.0, 3.0]
    assert transport_cost(points, inputs, math.inf).tolist() == [4.0, 2.0]


def test_transport_cost_rejects_mismatched_or_unbatched_points() -> None:
    with pytest.raises(ValueError, match="same shape"):
        transport_cost(torch.zeros(2, 3), torch.zeros(3, 3), 2.0)
    with pytest.raises(ValueError, match="shape"):
        transport_cost(torch.zeros(3), torch.zeros(3), 2.0)


def test_wasserstein_distance_is_root_mean_square_or_maximum() -> None:
    inputs = torch.zeros(2, 2)
    points = torch.tensor([[3.0, 4.0], [0.0, 0.0]])

    torch.testing.assert_close(
        wasserstein_distance(points, inputs, 2.0, 2.0), torch.tensor(math.sqrt(12.5))
    )
    torch.testing.assert_close(
        wasserstein_distance(points, inputs, math.inf, 2.0), torch.tensor(5.0)
    )
    torch.testing.assert_close(
        wasserstein_distance(points, inputs, math.inf, math.inf), torch.tensor(4.0)
    )


@pytest.mark.parametrize(("order", "ground"), THREATS)
def test_first_order_sensitivity_matches_its_definition(
    order: float, ground: float
) -> None:
    gradient = _images(1)
    q, s = _authors_conjugates(order, ground)
    norms = gradient.flatten(1).norm(p=s, dim=1)

    expected = norms.pow(q).mean().pow(1 / q)

    torch.testing.assert_close(
        first_order_sensitivity(gradient, order, ground), expected
    )


@pytest.mark.parametrize(("order", "ground"), THREATS)
def test_steepest_ascent_matches_the_authors_adv_dir(
    order: float, ground: float
) -> None:
    gradient = _images(2)
    q, s = _authors_conjugates(order, ground)

    torch.testing.assert_close(
        steepest_ascent(gradient, order, ground), _authors_adv_dir(gradient, q, s)
    )


@pytest.mark.parametrize(("order", "ground"), THREATS)
def test_steepest_ascent_has_unit_cost_and_attains_the_sensitivity(
    order: float, ground: float
) -> None:
    gradient = _images(3)
    direction = steepest_ascent(gradient, order, ground, eps=0.0)

    cost = wasserstein_distance(direction, torch.zeros_like(direction), order, ground)
    rate = (gradient * direction).flatten(1).sum(1).mean()

    torch.testing.assert_close(cost, torch.tensor(1.0, dtype=cost.dtype))
    torch.testing.assert_close(rate, first_order_sensitivity(gradient, order, ground))


@pytest.mark.parametrize(("order", "ground"), THREATS)
def test_no_unit_cost_move_increases_the_loss_faster(
    order: float, ground: float
) -> None:
    gradient = _images(4)
    best = first_order_sensitivity(gradient, order, ground)
    zero = torch.zeros_like(gradient)
    for seed in range(20):
        move = _images(100 + seed)
        move = move / wasserstein_distance(move, zero, order, ground)

        assert (gradient * move).flatten(1).sum(1).mean() <= best + 1e-12


def test_steepest_ascent_of_the_pointwise_threats() -> None:
    gradient = _images(5)

    torch.testing.assert_close(
        steepest_ascent(gradient, math.inf, math.inf), gradient.sign()
    )
    norms = gradient.flatten(1).norm(dim=1).reshape(-1, 1, 1, 1)
    torch.testing.assert_close(
        steepest_ascent(gradient, math.inf, 2.0, eps=0.0), gradient / norms
    )


@pytest.mark.parametrize(("order", "ground"), THREATS)
def test_a_zero_gradient_gives_a_zero_direction(order: float, ground: float) -> None:
    gradient = torch.zeros(3, 2, 2, 2)
    gradient[0] = 1.0

    direction = steepest_ascent(gradient, order, ground)

    assert torch.isfinite(direction).all()
    assert (direction[1:] == 0).all()


@pytest.mark.parametrize(
    ("order", "ground"), [(math.inf, math.inf), (2.0, math.inf), (2.0, 2.0)]
)
def test_project_ball_matches_the_authors_proj(order: float, ground: float) -> None:
    inputs = _images(6)
    points = inputs + 0.5 * _images(7)
    q, s = _authors_conjugates(order, ground)

    torch.testing.assert_close(
        project_ball(points, inputs, 0.3, order, ground),
        _authors_proj(points, inputs, 0.3, q, s),
    )


def test_pointwise_l2_projection_only_shrinks_moves_outside_the_ball() -> None:
    inputs = torch.zeros(2, 1, 1, 2)
    points = torch.tensor([[0.3, 0.4], [3.0, 4.0]]).reshape(2, 1, 1, 2)

    projected = project_ball(points, inputs, 1.0, math.inf, 2.0, eps=0.0)

    torch.testing.assert_close(projected[0], points[0])
    torch.testing.assert_close(projected[1], points[1] / 5.0)


@pytest.mark.parametrize(("order", "ground"), THREATS)
@pytest.mark.parametrize("radius", [0.0, 0.05, 2.0])
def test_projected_points_lie_in_the_ball_and_projection_is_idempotent(
    order: float, ground: float, radius: float
) -> None:
    inputs = _images(8)
    points = inputs + _images(9)

    projected = project_ball(points, inputs, radius, order, ground)

    cost = wasserstein_distance(projected, inputs, order, ground)
    assert cost <= radius * (1 + 1e-9) + 1e-12
    torch.testing.assert_close(
        project_ball(projected, inputs, radius, order, ground), projected
    )


@pytest.mark.parametrize(("order", "ground"), THREATS)
def test_points_inside_the_ball_are_left_unchanged(order: float, ground: float) -> None:
    inputs = _images(10)
    points = inputs + 1e-3 * _images(11)

    torch.testing.assert_close(
        project_ball(points, inputs, 10.0, order, ground), points
    )


def test_project_ball_accepts_a_tensor_radius_and_rejects_a_negative_one() -> None:
    inputs = _images(12)
    points = inputs + _images(13)

    torch.testing.assert_close(
        project_ball(points, inputs, torch.tensor(0.2, dtype=torch.float64), 2.0, 2.0),
        project_ball(points, inputs, 0.2, 2.0, 2.0),
    )
    with pytest.raises(ValueError, match="nonnegative"):
        project_ball(points, inputs, -0.1, 2.0, 2.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(("order", "ground"), THREATS)
def test_dtype_is_preserved(dtype: torch.dtype, order: float, ground: float) -> None:
    inputs = _images(14, dtype=dtype)
    gradient = _images(15, dtype=dtype)

    direction = steepest_ascent(gradient, order, ground)
    projected = project_ball(inputs + direction, inputs, 0.1, order, ground)

    assert direction.dtype == dtype
    assert projected.dtype == dtype
    assert first_order_sensitivity(gradient, order, ground).dtype == dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(("order", "ground"), THREATS)
def test_cuda_matches_cpu(order: float, ground: float) -> None:
    inputs = _images(16)
    gradient = _images(17)
    device = torch.device("cuda")

    direction = steepest_ascent(gradient.to(device), order, ground)
    projected = project_ball(
        inputs.to(device) + direction, inputs.to(device), 0.1, order, ground
    )

    torch.testing.assert_close(
        direction.cpu(), steepest_ascent(gradient, order, ground)
    )
    torch.testing.assert_close(
        projected.cpu(),
        project_ball(
            inputs + steepest_ascent(gradient, order, ground),
            inputs,
            0.1,
            order,
            ground,
        ),
    )
