r"""Wasserstein balls over a continuous input space, in their constrained form.

Bai, He, Jiang and Obloj (2023) let an adversary move each input $x_i$ of an
empirical distribution $\hat P = \frac1n \sum_i \delta_{x_i}$ to a point
$x_i + d_i$, and measure the move by the $p$-Wasserstein distance with the
ground norm $\lVert \cdot \rVert_r$. For the coupling that pairs each input with
its own image, the cost is

$$
\mathcal W_{p}(\hat P, \hat Q) \le
\Big( \frac1n \sum_{i=1}^n \lVert d_i \rVert_r^p \Big)^{1/p},
\qquad
\mathcal W_{\infty}(\hat P, \hat Q) \le \max_i \lVert d_i \rVert_r,
$$

so $p = \infty$ bounds every example by itself (the pointwise threat model of
adversarial training) and $p < \infty$ lets the adversary spend its budget
unevenly. Let $q$ and $s$ be the conjugates of $p$ and $r$. By Theorem 4.1 of
the paper, which builds on Bartl, Drapeau, Obloj and Wiesel (2021), the
worst-case loss over the ball of radius $\delta$ is

$$
V(\delta) = V(0) + \delta\, \Upsilon + o(\delta), \qquad
\Upsilon = \Big( \mathbb E_{\hat P} \lVert \nabla_x J(x) \rVert_s^q \Big)^{1/q},
$$

and the first-order optimal move pushes each point along the direction of
their Eq. (11). This module provides that sensitivity, that direction and
the projection back onto the ball, for $p, r \in \{2, \infty\}$, the four
threat models the paper studies. Each function works on a batch with the
examples along the first dimension, keeps every value on the device of its
inputs and reads nothing back to the host.
"""

from __future__ import annotations

import math

import torch

EXPONENTS: tuple[float, ...] = (2.0, math.inf)
"""Supported values of the Wasserstein order $p$ and the ground norm $r$."""

EPS = 1e-8
"""Guard against division by zero, the constant `EPS` of the authors' code."""


def _check_exponent(name: str, value: float) -> None:
    if value not in EXPONENTS:
        raise ValueError(f"{name} must be 2 or math.inf, got {value}")


def _check_batch(name: str, tensor: torch.Tensor) -> None:
    if tensor.ndim < 2:
        raise ValueError(
            f"{name} must have shape (n, ...) with at least one dimension per "
            f"example, got {tuple(tensor.shape)}"
        )


def conjugate(exponent: float) -> float:
    r"""Return the conjugate exponent $e^* = e / (e - 1)$ of 2 or $\infty$.

    Args:
        exponent: 2 or `math.inf`.

    Returns:
        2 for 2, and 1 for `math.inf`.

    Raises:
        ValueError: If `exponent` is neither 2 nor `math.inf`.
    """
    _check_exponent("exponent", exponent)
    return 1.0 if exponent == math.inf else 2.0


def transport_cost(
    points: torch.Tensor, inputs: torch.Tensor, ground: float
) -> torch.Tensor:
    r"""Return the cost $\lVert x_i + d_i - x_i \rVert_r$ of moving every example.

    Args:
        points: Moved points of shape `(n, ...)`.
        inputs: Original points, of the same shape as `points`.
        ground: Ground norm $r$, 2 or `math.inf`.

    Returns:
        Tensor of shape `(n,)`, the norm of each move over every dimension
        but the first.

    Raises:
        ValueError: If the shapes differ, the batch has no example dimension,
            or `ground` is not supported.
    """
    _check_exponent("ground", ground)
    if points.shape != inputs.shape:
        raise ValueError(
            f"points of shape {tuple(points.shape)} and inputs of shape "
            f"{tuple(inputs.shape)} must have the same shape"
        )
    _check_batch("points", points)
    costs: torch.Tensor = torch.linalg.vector_norm(
        (points - inputs).flatten(1), ord=ground, dim=1
    )
    return costs


def wasserstein_distance(
    points: torch.Tensor, inputs: torch.Tensor, order: float, ground: float
) -> torch.Tensor:
    r"""Return the cost of the coupling that pairs each example with its move.

    The cost is $(\frac1n \sum_i \lVert d_i \rVert_r^p)^{1/p}$ for $p = 2$ and
    $\max_i \lVert d_i \rVert_r$ for $p = \infty$, an upper bound on the
    $p$-Wasserstein distance between the two empirical distributions.

    Args:
        points: Moved points of shape `(n, ...)`.
        inputs: Original points, of the same shape as `points`.
        order: Wasserstein order $p$, 2 or `math.inf`.
        ground: Ground norm $r$, 2 or `math.inf`.

    Returns:
        Scalar tensor.

    Raises:
        ValueError: If an exponent is not supported or the shapes differ.
    """
    _check_exponent("order", order)
    costs = transport_cost(points, inputs, ground)
    if order == math.inf:
        return costs.amax()
    return costs.square().mean().sqrt()


def first_order_sensitivity(
    gradient: torch.Tensor, order: float, ground: float
) -> torch.Tensor:
    r"""Return $\Upsilon = (\mathbb E \lVert \nabla_x J \rVert_s^q)^{1/q}$.

    It is the derivative of the worst-case loss $V(\delta)$ at $\delta = 0$
    (Theorem 4.1 of Bai et al. 2023), with $q$ and $s$ the conjugates of the
    order $p$ and the ground norm $r$.

    Args:
        gradient: Gradient of the loss of each example with respect to its
            input, of shape `(n, ...)`.
        order: Wasserstein order $p$, 2 or `math.inf`.
        ground: Ground norm $r$, 2 or `math.inf`.

    Returns:
        Scalar tensor.

    Raises:
        ValueError: If an exponent is not supported or `gradient` has no
            example dimension.
    """
    _check_batch("gradient", gradient)
    dual_order, dual_ground = conjugate(order), conjugate(ground)
    norms: torch.Tensor = torch.linalg.vector_norm(
        gradient.flatten(1), ord=dual_ground, dim=1
    )
    return norms.pow(dual_order).mean().pow(1.0 / dual_order)


def steepest_ascent(
    gradient: torch.Tensor, order: float, ground: float, eps: float = EPS
) -> torch.Tensor:
    r"""Return the first-order worst-case move of every example, of unit cost.

    With $g_i = \nabla_x J(x_i)$, the direction of Eq. (11) of Bai et al.
    (2023) is $h(g_i) \lVert g_i \rVert_s^{q-1}$, where $h(g)$ is the
    maximizer of $\langle h, g \rangle$ over the unit ball of
    $\lVert \cdot \rVert_r$. Written out, as in the authors' `adv_dir`,

    $$
    u_i = \operatorname{sign}(g_i) \lvert g_i \rvert^{s-1}
        (\lVert g_i \rVert_s + \epsilon)^{q-s},
    $$

    which is $\operatorname{sign}(g_i)$ for $(p, r) = (\infty, \infty)$ and
    $g_i / \lVert g_i \rVert_2$ for $(\infty, 2)$, so each example moves by
    a unit step of its own. For $p = 2$ the field is divided by its cost
    $(\frac1n \sum_i \lVert u_i \rVert_r^2)^{1/2}$, so the examples with the
    largest gradients take the largest share of a unit budget.

    Args:
        gradient: Gradient of the loss of each example with respect to its
            input, of shape `(n, ...)`.
        order: Wasserstein order $p$, 2 or `math.inf`.
        ground: Ground norm $r$, 2 or `math.inf`.
        eps: Guard added to the norms before they divide.

    Returns:
        Tensor of the shape of `gradient`.

    Raises:
        ValueError: If an exponent is not supported or `gradient` has no
            example dimension.
    """
    _check_exponent("order", order)
    _check_batch("gradient", gradient)
    dual_order, dual_ground = conjugate(order), conjugate(ground)
    shape = (-1,) + (1,) * (gradient.ndim - 1)
    norms: torch.Tensor = torch.linalg.vector_norm(
        gradient.flatten(1), ord=dual_ground, dim=1
    )
    direction = (
        gradient.sign()
        * gradient.abs().pow(dual_ground - 1.0)
        * (norms + eps).pow(dual_order - dual_ground).reshape(shape)
    )
    if order == math.inf:
        return direction
    zero = torch.zeros_like(direction)
    return direction / (wasserstein_distance(direction, zero, order, ground) + eps)


def project_ball(
    points: torch.Tensor,
    inputs: torch.Tensor,
    radius: float | torch.Tensor,
    order: float,
    ground: float,
    eps: float = EPS,
) -> torch.Tensor:
    r"""Map moved points back into the Wasserstein ball of radius $\delta$.

    For $p = \infty$ every move $d_i$ is projected onto its own ball
    $\{\lVert d \rVert_r \le \delta\}$, by clipping for $r = \infty$ and by
    rescaling for $r = 2$. For $p = 2$ the moves are contracted jointly by
    $\kappa = \min\{1, \delta / (C + \epsilon)\}$, where $C$ is the cost of
    `wasserstein_distance`. For $r = 2$ this rescaling is the Euclidean
    projection onto the ball. For $r = \infty$ each move is clipped to
    $\kappa \lVert d_i \rVert_\infty$, as in the authors' `proj`, which
    reaches the boundary but is not the Euclidean projection. Every result
    lies in the ball.

    Args:
        points: Moved points of shape `(n, ...)`.
        inputs: Original points, of the same shape as `points`.
        radius: Radius $\delta \ge 0$, a float or a scalar tensor.
        order: Wasserstein order $p$, 2 or `math.inf`.
        ground: Ground norm $r$, 2 or `math.inf`.
        eps: Guard added to the costs before they divide.

    Returns:
        Points of the shape of `points`.

    Raises:
        ValueError: If an exponent is not supported, the shapes differ, or a
            float `radius` is negative.
    """
    _check_exponent("order", order)
    if isinstance(radius, float | int) and radius < 0:
        raise ValueError(f"radius must be nonnegative, got {radius}")
    costs = transport_cost(points, inputs, ground)
    moves = points - inputs
    shape = (-1,) + (1,) * (moves.ndim - 1)
    if order == math.inf:
        if ground == math.inf:
            bound = torch.as_tensor(radius, dtype=moves.dtype, device=moves.device)
            return inputs + torch.minimum(torch.maximum(moves, -bound), bound)
        scale = torch.clamp(radius / (costs + eps), max=1.0)
        return inputs + moves * scale.reshape(shape)
    contraction = torch.clamp(
        radius / (wasserstein_distance(points, inputs, order, ground) + eps), max=1.0
    )
    if ground == 2.0:
        return inputs + moves * contraction
    bound = (contraction * costs).reshape(shape)
    return inputs + torch.minimum(torch.maximum(moves, -bound), bound)
