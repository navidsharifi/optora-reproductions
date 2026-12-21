"""Tests of the regularizers, the fits and the MMD closed forms."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
import scipy.optimize
import torch
from torch.func import grad, hessian

from ..data import gaussian_kernel, population, target, training_sets
from ..model import (
    REGULARIZERS,
    Regularizer,
    code_regularizer,
    lemma51_exact,
    lemma52_closed_form,
    mmd_worst_case,
    newton_fit,
    norm_fit,
    population_rmse,
    product_regularizer,
    spectral_basis,
)

F64 = torch.float64
SQRT2 = math.sqrt(2.0)
OBJECTIVE_RTOL = 1e-8
"""Rounding floor of the objective. With kappa(K) = 2e8 the coefficients reach
|a| = 300, and two float64 formulas for tr((D_a K)^4) then differ by 4e-9."""


def points(size: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(size, dtype=F64, generator=torch.Generator().manual_seed(seed))


def product_by_matrix_power(a: torch.Tensor, kernel_half: torch.Tensor) -> torch.Tensor:
    return torch.trace(torch.linalg.matrix_power(torch.diag(a) @ kernel_half, 4))


def product_by_expansion(a: torch.Tensor, x: torch.Tensor, bandwidth: float) -> float:
    """Compute the squared norm of f^2 in H_{sigma/sqrt2} from Lemma B.1.

    Each product k(x_i, .) k(x_j, .) is k_{sqrt2 sigma}(x_i, x_j) times the
    kernel section of bandwidth sigma / sqrt2 at the midpoint, so f^2 is a
    finite expansion in that RKHS and its norm follows from the reproducing
    property. This route never uses Corollary B.1.
    """
    weights = a[:, None] * a[None, :] * gaussian_kernel(x, x, SQRT2 * bandwidth)
    midpoints = 0.5 * (x[:, None] + x[None, :])
    sections = gaussian_kernel(
        midpoints.reshape(-1), midpoints.reshape(-1), bandwidth / SQRT2
    )
    flat = weights.reshape(-1)
    return float(flat @ sections @ flat)


def authors_square_reg(d: np.ndarray, kernel: np.ndarray) -> tuple[float, np.ndarray]:
    """Port of `fn_and_grad_square_reg` from the authors' repository, as is."""
    rows = kernel.shape[0]
    t_1 = d[:, np.newaxis] * kernel
    value = np.trace(t_1**4) ** 0.5
    gradient = (
        (4 * (np.trace((kernel * d[np.newaxis, :]) ** 4) ** (0.5 - 1))) / 2
    ) * np.diag(np.dot(np.eye(rows, rows) * (t_1**3), kernel))
    return float(value), gradient


@pytest.mark.parametrize("bandwidth", [1.0, 0.7])
def test_product_regularizer_is_the_squared_norm_of_f_squared(
    bandwidth: float,
) -> None:
    x, a = points(6, 1), points(6, 2)
    kernel_half = gaussian_kernel(x, x, SQRT2 * bandwidth)

    value = product_regularizer(a, kernel_half).value

    assert math.isclose(
        float(value), product_by_expansion(a, x, bandwidth), rel_tol=1e-10
    )
    assert math.isclose(
        float(value), float(product_by_matrix_power(a, kernel_half)), rel_tol=1e-12
    )


def test_code_regularizer_matches_the_authors_function() -> None:
    x, a = points(8, 3), points(8, 4)
    kernel = gaussian_kernel(x, x, 1.0)
    kernel_half = gaussian_kernel(x, x, SQRT2)

    value, gradient = authors_square_reg(a.numpy(), kernel.numpy() ** 0.5)
    ours = code_regularizer(a, kernel_half)

    assert math.isclose(float(ours.value), value, rel_tol=1e-12)
    assert np.allclose(ours.gradient.numpy(), gradient, rtol=1e-12, atol=0.0)
    assert math.isclose(float(ours.value), float(torch.sum(a**4).sqrt()), rel_tol=1e-12)


def test_code_regularizer_differs_from_the_paper() -> None:
    x, a = points(8, 3), points(8, 4)
    kernel_half = gaussian_kernel(x, x, SQRT2)

    code = float(code_regularizer(a, kernel_half).value)
    paper = float(product_regularizer(a, kernel_half).value)

    assert abs(code - paper) > 0.1 * paper
    assert abs(code - math.sqrt(paper)) > 0.1 * math.sqrt(paper)


@pytest.mark.parametrize(
    ("function", "reference"),
    [
        (product_regularizer, product_by_matrix_power),
        (
            code_regularizer,
            lambda a, k: torch.sqrt(torch.trace((a[:, None] * k) ** 4)),
        ),
    ],
    ids=["product", "code"],
)
def test_derivatives_match_automatic_differentiation(
    function: Regularizer, reference: Callable[..., torch.Tensor]
) -> None:
    x, a = points(7, 5), points(7, 6)
    kernel_half = gaussian_kernel(x, x, SQRT2)

    value, gradient, curvature = function(a, kernel_half)

    assert torch.allclose(value, reference(a, kernel_half), rtol=1e-12, atol=0.0)
    expected_gradient = grad(lambda v: reference(v, kernel_half))(a)
    expected_hessian = hessian(lambda v: reference(v, kernel_half))(a)
    assert torch.allclose(gradient, expected_gradient, rtol=1e-10, atol=1e-12)
    assert torch.allclose(curvature, expected_hessian, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", sorted(REGULARIZERS))
def test_line_values_match_the_regularizer_along_the_line(name: str) -> None:
    derivatives, line_values = REGULARIZERS[name]
    x = points(5, 7)
    a = torch.stack([points(5, 8), points(5, 9)])
    direction = torch.stack([points(5, 10), points(5, 11)])
    kernel_half = gaussian_kernel(x, x, SQRT2)
    steps = torch.tensor([0.0, 0.25, 1.0, 3.0], dtype=F64)

    values = line_values(a, direction, kernel_half, steps)

    expected = torch.stack(
        [derivatives(a + t * direction, kernel_half).value for t in steps]
    )
    assert values.shape == (4, 2)
    assert torch.allclose(values, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", sorted(REGULARIZERS))
def test_regularizers_are_convex(name: str) -> None:
    x = points(9, 12)
    kernel_half = gaussian_kernel(x, x, SQRT2)
    a = torch.stack([points(9, seed) for seed in range(20, 30)])

    curvature = REGULARIZERS[name][0](a, kernel_half).hessian

    eigenvalues = torch.linalg.eigvalsh(curvature)
    scale = eigenvalues.abs().amax(dim=-1, keepdim=True)
    assert (eigenvalues >= -1e-10 * scale).all()


def test_spectral_basis_whitens_the_kept_eigenvectors() -> None:
    x = torch.stack([points(6, 13), points(6, 14)])
    kernel = gaussian_kernel(x, x, 1.0)

    basis = spectral_basis(kernel, 1e-14)

    assert torch.equal(basis.dropped, torch.zeros(2, 6, dtype=F64))
    identity = torch.eye(6, dtype=F64).expand(2, -1, -1)
    whitened = basis.synthesis.mT @ kernel @ basis.synthesis
    assert torch.allclose(whitened, identity, atol=1e-8)
    fitted = basis.eigenvectors * basis.root.unsqueeze(-2)
    assert torch.allclose(kernel @ basis.synthesis, fitted, atol=1e-12)


def test_spectral_basis_drops_the_numerically_singular_directions() -> None:
    x = torch.tensor([[-1.0, 0.0, 1e-9, 1.0]], dtype=F64)
    kernel = gaussian_kernel(x, x, 1.0)

    basis = spectral_basis(kernel, 1e-8)

    assert basis.dropped.tolist() == [[1.0, 0.0, 0.0, 0.0]]
    assert torch.equal(basis.root[:, 0], torch.zeros(1, dtype=F64))
    assert torch.equal(basis.synthesis[..., 0], torch.zeros(1, 4, dtype=F64))
    assert torch.isfinite(basis.synthesis).all()


def test_norm_fit_is_kernel_ridge_regression() -> None:
    x = torch.stack([points(6, 13), points(6, 14)])
    y = torch.stack([points(6, 15), points(6, 16)])
    kernel = gaussian_kernel(x, x, 1.0)
    lambdas = torch.tensor([0.1, 1.0, 10.0], dtype=F64)

    a = norm_fit(spectral_basis(kernel, 1e-14), y, lambdas)

    assert a.shape == (2, 3, 6)
    for batch in range(2):
        for index, strength in enumerate(lambdas):
            system = kernel[batch] + strength * torch.eye(6, dtype=F64)
            assert torch.allclose(system @ a[batch, index], y[batch], atol=1e-12)


def test_norm_fit_minimizes_over_the_kept_span() -> None:
    x, y = training_sets(population(1, 300, F64), [0, 1], 20, 1.0, 1.0)
    kernel = gaussian_kernel(x, x, 1.0)
    basis = spectral_basis(kernel, 1e-8)
    lambdas = torch.tensor([0.01, 1.0], dtype=F64)

    a = norm_fit(basis, y, lambdas)

    kept = basis.eigenvectors * (1.0 - basis.dropped).unsqueeze(-2)
    assert torch.allclose(kept @ kept.mT @ a.mT, a.mT, atol=1e-12)
    gradient = (
        2.0
        * kernel.unsqueeze(1)
        @ (
            (kernel.unsqueeze(1) + lambdas[:, None, None] * torch.eye(20, dtype=F64))
            @ a.unsqueeze(-1)
            - y[:, None, :, None]
        )
    )
    projected = basis.synthesis.unsqueeze(1).mT @ gradient
    assert float(projected.abs().amax()) < 1e-10


def lbfgs_fit(
    kernel: torch.Tensor,
    kernel_half: torch.Tensor,
    y: torch.Tensor,
    strength: float,
    name: str,
) -> tuple[torch.Tensor, float]:
    """Fit with SciPy's L-BFGS-B, as the authors' `fit_krr_both_regularizers`."""
    derivatives = REGULARIZERS[name][0]

    def objective(a: np.ndarray) -> tuple[float, np.ndarray]:
        point = torch.from_numpy(a)
        residual = kernel @ point - y
        value, gradient, _ = derivatives(point, kernel_half)
        total = residual @ residual + strength * value
        slope = 2.0 * kernel @ residual + strength * gradient
        return float(total), slope.numpy()

    start = torch.linalg.solve(kernel + torch.eye(kernel.shape[0], dtype=F64), y)
    solution = scipy.optimize.minimize(
        objective,
        start.numpy(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 100_000, "gtol": 1e-12, "ftol": 1e-16},
    )
    return torch.from_numpy(solution.x), float(solution.fun)


@pytest.mark.parametrize("name", sorted(REGULARIZERS))
def test_newton_fit_reaches_the_minimizer(name: str) -> None:
    r"""Compare Newton with L-BFGS-B by objective value and by fitted values.

    The objective $F$ is $\lVert K a - y \rVert^2$ plus a convex penalty,
    so $F(a) - F(a^\star) \ge \lVert K (a - a^\star) \rVert^2$ at the
    minimizer $a^\star$. The fitted values of two points are therefore
    within the sum of the square roots of their objective gaps. Here
    $\kappa(K)$ is about $2 \times 10^8$, so L-BFGS-B stops at
    coefficients that depend on the platform, and only this bound is
    stable.
    """
    x, y = training_sets(population(1, 300, F64), [0], 8, 0.3, 1.0)
    kernel = gaussian_kernel(x, x, 1.0)
    kernel_half = gaussian_kernel(x, x, SQRT2)
    lambdas = torch.tensor([0.1, 3.0], dtype=F64)
    basis = spectral_basis(kernel, 1e-14)

    a, decrement = newton_fit(basis, kernel_half, y, lambdas, name, 40)

    assert torch.equal(basis.dropped, torch.zeros_like(basis.dropped))
    assert a.shape == (1, 2, 8) and decrement.shape == (1, 2)
    derivatives = REGULARIZERS[name][0]
    for index, strength in enumerate(lambdas.tolist()):
        reference, best = lbfgs_fit(kernel[0], kernel_half[0], y[0], strength, name)
        residual = kernel[0] @ a[0, index] - y[0]
        value = float(
            residual @ residual
            + strength * derivatives(a[0, index], kernel_half[0]).value
        )
        noise = OBJECTIVE_RTOL * best
        assert value <= best + noise
        distance = torch.linalg.vector_norm(kernel[0] @ (a[0, index] - reference))
        assert float(distance) <= math.sqrt(max(best - value, 0.0) + noise) + math.sqrt(
            noise
        )
    assert float(decrement.amax()) < 1e-12


@pytest.mark.parametrize("name", sorted(REGULARIZERS))
def test_newton_fit_is_stationary_on_the_kept_span(name: str) -> None:
    x, y = training_sets(population(1, 300, F64), [0, 1], 20, 1.0, 1.0)
    kernel = gaussian_kernel(x, x, 1.0)
    kernel_half = gaussian_kernel(x, x, SQRT2)
    basis = spectral_basis(kernel, 1e-8)
    lambdas = torch.tensor([1e-3, 1.0, 1e3], dtype=F64)

    a, decrement = newton_fit(basis, kernel_half, y, lambdas, name, 40)

    assert float(basis.dropped.sum()) > 0.0
    kept = basis.eigenvectors * (1.0 - basis.dropped).unsqueeze(-2)
    assert torch.allclose(kept @ kept.mT @ a.mT, a.mT, rtol=1e-10, atol=1e-10)
    gram, half = kernel.unsqueeze(1), kernel_half.unsqueeze(1)
    residual = (gram @ a.unsqueeze(-1)).squeeze(-1) - y.unsqueeze(1)
    penalty = REGULARIZERS[name][0](a, half).gradient
    gradient = (
        2.0 * (gram @ residual.unsqueeze(-1)).squeeze(-1) + lambdas[:, None] * penalty
    )
    projected = (basis.synthesis.unsqueeze(1).mT @ gradient.unsqueeze(-1)).squeeze(-1)
    assert float(projected.abs().amax()) < 1e-6
    assert float(decrement.amax()) < 1e-12


def test_population_rmse_is_zero_for_the_target_itself() -> None:
    centres = torch.tensor([[1.0, -1.0]], dtype=F64)
    coefficients = torch.tensor([[[1.0, -1.0], [0.0, 0.0]]], dtype=F64)
    inputs = population(1, 500, F64)
    targets = target(inputs, 1.0)

    rmse = population_rmse(coefficients, centres, inputs, targets, 1.0)

    assert rmse.shape == (1, 2)
    assert float(rmse[0, 0]) < 1e-15
    assert math.isclose(float(rmse[0, 1]), float(targets.square().mean().sqrt()))


def well_conditioned(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(-3.0, 3.0, size, dtype=F64)
    return points(size, 17).square(), torch.exp(-(x[:, None] - x[None, :]).abs())


def test_lemma51_exact_matches_float64_on_a_well_conditioned_kernel() -> None:
    loss, gram = well_conditioned(6)

    closed = lemma51_exact(loss, gram)

    inverse = torch.linalg.inv(gram)
    ones = torch.ones(6, dtype=F64)
    squared = loss @ inverse @ loss - (ones @ inverse @ loss) ** 2 / (
        ones @ inverse @ ones
    )
    assert math.isclose(closed.slope, float(squared.sqrt()), rel_tol=1e-12)
    assert math.isclose(closed.mean, float(loss.mean()), rel_tol=1e-15)


def test_lemma51_maximizer_touches_the_simplex_at_the_largest_radius() -> None:
    loss, gram = well_conditioned(6)
    closed = lemma51_exact(loss, gram)
    inverse = torch.linalg.inv(gram)
    ones = torch.ones(6, dtype=F64)
    shift = (ones @ inverse @ loss) / (ones @ inverse @ ones)
    direction = inverse @ (loss - shift) / closed.slope

    weights = 1.0 / 6.0 + closed.largest_radius * direction

    assert math.isclose(float(weights.sum()), 1.0, rel_tol=1e-12)
    assert abs(float(weights.min())) < 1e-12
    discrepancy = (weights - 1.0 / 6.0) @ gram @ (weights - 1.0 / 6.0)
    assert math.isclose(float(discrepancy.sqrt()), closed.largest_radius, rel_tol=1e-10)
    assert math.isclose(
        float(weights @ loss),
        closed.mean + closed.largest_radius * closed.slope,
        rel_tol=1e-10,
    )


def test_lemma51_exact_agrees_with_lemma52() -> None:
    loss = points(7, 18).square()
    for a, b in ((1.0, 0.0), (0.5, 2.0)):
        gram = a * torch.eye(7, dtype=F64) + b * torch.ones(7, 7, dtype=F64)

        exact, closed = lemma51_exact(loss, gram), lemma52_closed_form(loss, a)

        assert math.isclose(exact.slope, closed.slope, rel_tol=1e-12)
        assert math.isclose(exact.largest_radius, closed.largest_radius, rel_tol=1e-12)


def test_lemma51_exact_rejects_a_singular_gram_matrix() -> None:
    x = torch.tensor([0.0, 1.0, 1.0], dtype=F64)

    with pytest.raises(ValueError, match="singular"):
        lemma51_exact(points(3, 19).square(), gaussian_kernel(x, x, 1.0))


def test_lemma51_exact_is_unaffected_by_conditioning() -> None:
    x = torch.linspace(-0.3, 0.3, 8, dtype=F64)
    gram = gaussian_kernel(x, x, 1.0)
    loss = points(8, 20).square()
    eigenvalues = torch.linalg.eigvalsh(gram)

    closed = lemma51_exact(loss, gram)

    assert float(eigenvalues[-1] / eigenvalues[0]) > 1e12
    assert math.isfinite(closed.slope) and closed.largest_radius > 0.0


def test_mmd_worst_case_equals_lemma52_below_the_largest_radius() -> None:
    loss = points(10, 21).square()
    closed = lemma52_closed_form(loss, 0.5)
    radii = torch.tensor([0.2, 0.8], dtype=F64) * closed.largest_radius
    gram = 0.5 * torch.eye(10, dtype=F64) + torch.ones(10, 10, dtype=F64)

    worst_case = mmd_worst_case(loss, gram, radii)

    expected = closed.mean + radii * closed.slope
    assert worst_case.shape == (2,)
    assert torch.allclose(
        worst_case, expected, rtol=0.0, atol=1e-8 * float(loss.amax())
    )


def test_mmd_worst_case_stays_below_the_relaxation_beyond_it() -> None:
    loss, gram = well_conditioned(6)
    closed = lemma51_exact(loss, gram)
    radii = torch.tensor([2.0, 5.0], dtype=F64) * closed.largest_radius

    worst_case = mmd_worst_case(loss, gram, radii)

    assert (worst_case < closed.mean + radii * closed.slope).all()
    assert (worst_case <= loss.amax() + 1e-12).all()
