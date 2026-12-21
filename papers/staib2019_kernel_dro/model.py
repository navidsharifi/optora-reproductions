r"""Kernel ridge regression of Section 6 and the MMD checks of Section 5.

A model is $f = \sum_i a_i k_\sigma(x_i, \cdot)$ with coefficients $a$, fit
by minimizing $\sum_i (f(x_i) - y_i)^2 + \lambda R(a)$, the sum of squared
errors that the authors' `fit_krr_both_regularizers` uses. Three
regularizers are compared.

- `norm`, $R(a) = a^\top K a = \lVert f \rVert_\sigma^2$.
- `product`, $R(a) = \lVert f^2 \rVert_{\sigma/\sqrt 2}^2 =
  \mathrm{tr}((D_a \tilde K)^4)$ with $\tilde K = k_{\sqrt 2 \sigma}(x_i,
  x_j)$ and $D_a = \mathrm{diag}(a)$, by Corollary B.1 of the paper.
- `code`, what the authors' `fn_and_grad_square_reg(a, K ** 0.5)`
  evaluates. Its `np.trace(T_1 ** 4) ** 0.5` raises $D_a \tilde K$ to the
  fourth power elementwise, so it equals $\sqrt{\sum_i a_i^4 \tilde
  K_{ii}^4} = \lVert a \rVert_4^2$ for a Gaussian kernel.

All three are convex in $a$. The `product` regularizer is $\mathrm{tr}(A^4)$
with $A = \sum_i a_i z_i z_i^\top$ linear in $a$, and $t \mapsto t^4$ is
convex, so the trace function is too. `norm` has a closed-form minimizer.
The other two are minimized by Newton's method with exact Hessians,
batched over trials and regularization strengths. Every arm fits $f$ in
the span of the numerically resolved eigenvectors of $K$ (see
`spectral_basis`), because $K$ is numerically singular at the sample sizes
of Section 6.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from typing import NamedTuple

import optora
import torch

from .data import gaussian_kernel

LINE_SEARCH_STEPS = 52
r"""Backtracking steps $2^0, 2^{-1}, \dots, 2^{-51}$ of the line search."""
ARMIJO = 1e-4
"""Sufficient-decrease constant of the line search."""


class Derivatives(NamedTuple):
    """Value, gradient and Hessian of a regularizer.

    Attributes:
        value: Shape `(...)`.
        gradient: Shape `(..., n)`.
        hessian: Shape `(..., n, n)`.
    """

    value: torch.Tensor
    gradient: torch.Tensor
    hessian: torch.Tensor


Regularizer = Callable[[torch.Tensor, torch.Tensor], Derivatives]
LineValues = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
]


def _trace_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return `tr(left @ right)` without forming the product."""
    return torch.sum(left * right.mT, dim=(-2, -1))


def product_regularizer(a: torch.Tensor, kernel_half: torch.Tensor) -> Derivatives:
    r"""Evaluate $R(a) = \mathrm{tr}((D_a \tilde K)^4)$ and its derivatives.

    With $B_k = (\tilde K D_a)^k \tilde K$, which is symmetric, the
    gradient is $4\,\mathrm{diag}(B_3)$ and the Hessian is
    $4\,(2 B_0 \circ B_2 + B_1 \circ B_1)$, from differentiating each of the
    four factors $D_a$ in turn.

    Args:
        a: Coefficients of shape `(..., n)`.
        kernel_half: $\tilde K = k_{\sqrt 2 \sigma}(x_i, x_j)$ of shape
            `(..., n, n)`, broadcast against `a`.

    Returns:
        The value, gradient and Hessian.
    """
    scaled = kernel_half * a.unsqueeze(-2)
    first = scaled @ kernel_half
    second = scaled @ first
    third = scaled @ second
    diagonal = torch.diagonal(third, dim1=-2, dim2=-1)
    hessian = 4.0 * (2.0 * kernel_half * second + first * first)
    return Derivatives(torch.sum(a * diagonal, dim=-1), 4.0 * diagonal, hessian)


def code_regularizer(a: torch.Tensor, kernel_half: torch.Tensor) -> Derivatives:
    r"""Evaluate the authors' implementation of the `product` regularizer.

    Their `np.trace(T_1 ** 4) ** 0.5` with `T_1 = d[:, None] * K` keeps
    only the diagonal of the elementwise fourth power, so with
    $u_i = a_i \tilde K_{ii}$ it is $\sqrt{s}$ for $s = \sum_i u_i^4$.

    Args:
        a: Coefficients of shape `(..., n)`, not all zero.
        kernel_half: $\tilde K$ of shape `(..., n, n)`.

    Returns:
        The value, gradient and Hessian.
    """
    diagonal = torch.diagonal(kernel_half, dim1=-2, dim2=-1)
    u = a * diagonal
    total = torch.sum(u**4, dim=-1, keepdim=True)
    root = torch.sqrt(total)
    gradient = 2.0 * u**3 * diagonal / root
    hessian = torch.diag_embed(6.0 * (u * diagonal) ** 2 / root) - (
        gradient.unsqueeze(-1) * gradient.unsqueeze(-2) / root.unsqueeze(-1)
    )
    return Derivatives(root.squeeze(-1), gradient, hessian)


def _product_line(
    a: torch.Tensor,
    direction: torch.Tensor,
    kernel_half: torch.Tensor,
    steps: torch.Tensor,
) -> torch.Tensor:
    r"""Evaluate $\mathrm{tr}((D_{a + t d} \tilde K)^4)$ at every step $t$.

    The value is a quartic in $t$. With $A = D_a \tilde K$ and
    $B = D_d \tilde K$ its coefficients are $\mathrm{tr}(A^4)$,
    $4\,\mathrm{tr}(A^3 B)$, $4\,\mathrm{tr}(A^2 B^2) + 2\,\mathrm{tr}((AB)^2)$,
    $4\,\mathrm{tr}(A B^3)$ and $\mathrm{tr}(B^4)$, so three products give
    the whole line.

    Args:
        a: Coefficients of shape `(..., n)`.
        direction: Search direction of shape `(..., n)`.
        kernel_half: $\tilde K$ of shape `(..., n, n)`.
        steps: Step sizes of shape `(s,)`.

    Returns:
        Values of shape `(s, ...)`.
    """
    left = a.unsqueeze(-1) * kernel_half
    right = direction.unsqueeze(-1) * kernel_half
    left_square, right_square, cross = left @ left, right @ right, left @ right
    coefficients = (
        _trace_product(left_square, left_square),
        4.0 * _trace_product(left_square, cross),
        4.0 * _trace_product(left_square, right_square)
        + 2.0 * _trace_product(cross, cross),
        4.0 * _trace_product(cross, right_square),
        _trace_product(right_square, right_square),
    )
    t = steps.reshape(-1, *([1] * (a.dim() - 1)))
    value = coefficients[4] * t
    for coefficient in reversed(coefficients[1:4]):
        value = (value + coefficient) * t
    return value + coefficients[0]


def _code_line(
    a: torch.Tensor,
    direction: torch.Tensor,
    kernel_half: torch.Tensor,
    steps: torch.Tensor,
) -> torch.Tensor:
    """Evaluate `code_regularizer` at `a + t * direction` for every step `t`."""
    diagonal = torch.diagonal(kernel_half, dim1=-2, dim2=-1)
    t = steps.reshape(-1, *([1] * a.dim()))
    u = (a + t * direction) * diagonal
    return torch.sqrt(torch.sum(u**4, dim=-1))


REGULARIZERS: dict[str, tuple[Regularizer, LineValues]] = {
    "product": (product_regularizer, _product_line),
    "code": (code_regularizer, _code_line),
}
"""Newton-fitted regularizers with their values along a search line."""


class SpectralBasis(NamedTuple):
    r"""Coordinates of $f$ in the numerically resolved eigenvectors of $K$.

    With $K = U \Lambda U^\top$, the coordinates are $c = \Lambda^{1/2}
    U^\top a$, so $\lVert f \rVert_\sigma = \lVert c \rVert$ and $K a = U
    \Lambda^{1/2} c$. Only eigenvectors with eigenvalue above the cutoff
    are kept, and the others get zero weight.

    Attributes:
        eigenvectors: $U$ of shape `(b, n, n)`.
        root: $\Lambda^{1/2}$ on the kept eigenvalues and 0 elsewhere,
            shape `(b, n)`.
        synthesis: $W = U \Lambda^{-1/2}$ on the kept columns and 0
            elsewhere, so $a = W c$, shape `(b, n, n)`.
        dropped: 1 for the dropped eigenvectors and 0 for the kept ones,
            shape `(b, n)`.
    """

    eigenvectors: torch.Tensor
    root: torch.Tensor
    synthesis: torch.Tensor
    dropped: torch.Tensor


def spectral_basis(kernel: torch.Tensor, cutoff: float) -> SpectralBasis:
    r"""Keep the eigenvectors of $K$ with eigenvalue above `cutoff` times the largest.

    A Gaussian Gram matrix on a standard normal sample is numerically
    singular for $n \ge 20$, with eigenvalues down to the rounding level.
    An eigenvector $u_j$ with a tiny eigenvalue $\lambda_j$ gives a unit
    RKHS norm function $\lambda_j^{-1/2} \sum_i u_{ij} k(x_i, \cdot)$ that
    vanishes at the training points, so the fit cannot see it while the
    `product` regularizer still can. In float64 its coefficients are lost
    to rounding, and Newton steps along it diverge. Truncating the spectrum
    at a relative cutoff keeps the numerical rank of $K$, the standard
    truncated eigendecomposition.

    Args:
        kernel: Gram matrices of shape `(b, n, n)`.
        cutoff: Relative eigenvalue cutoff in `(0, 1)`.

    Returns:
        The basis.
    """
    eigenvalues, eigenvectors = torch.linalg.eigh(kernel)
    kept = eigenvalues > cutoff * eigenvalues[..., -1:]
    root = torch.where(kept, eigenvalues.clamp_min(0.0).sqrt(), 0.0)
    inverse = torch.where(kept, 1.0 / torch.where(kept, root, 1.0), 0.0)
    return SpectralBasis(
        eigenvectors=eigenvectors,
        root=root,
        synthesis=eigenvectors * inverse.unsqueeze(-2),
        dropped=(~kept).to(kernel.dtype),
    )


def norm_fit(
    basis: SpectralBasis, labels: torch.Tensor, lambdas: torch.Tensor
) -> torch.Tensor:
    r"""Minimize $\lVert K a - y \rVert^2 + \lambda a^\top K a$ exactly.

    In the coordinates of `basis` the objective is
    $\sum_j (\lambda_j^{1/2} c_j - u_j^\top y)^2 + \lambda c_j^2$, so
    $a = \sum_j u_j\, u_j^\top y / (\lambda_j + \lambda)$ over the kept
    eigenvectors. With every eigenvector kept this is the kernel ridge
    solution $(K + \lambda I)^{-1} y$.

    Args:
        basis: Output of `spectral_basis`.
        labels: Labels of shape `(b, n)`.
        lambdas: Strengths of shape `(m,)`, all positive.

    Returns:
        Coefficients of shape `(b, m, n)`.
    """
    projection = (basis.eigenvectors.mT @ labels.unsqueeze(-1)).mT
    kept = 1.0 - basis.dropped.unsqueeze(1)
    weights = kept / (basis.root.unsqueeze(1) ** 2 + lambdas[:, None])
    coefficients: torch.Tensor = (weights * projection) @ basis.eigenvectors.mT
    return coefficients


def newton_fit(
    basis: SpectralBasis,
    kernel_half: torch.Tensor,
    labels: torch.Tensor,
    lambdas: torch.Tensor,
    regularizer: str,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Minimize $\lVert K a - y \rVert^2 + \lambda R(a)$ by Newton's method.

    The iterations run in the coordinates $c$ of `basis`, where the fit
    term is $\sum_j (\lambda_j^{1/2} c_j - u_j^\top y)^2$ with Hessian
    $2\Lambda$, and $R$ is evaluated at $a = W c$. Its Hessian $W^\top
    \nabla^2 R\, W$ is positive semidefinite because $R$ is convex, so the
    Newton matrix is positive definite on the kept coordinates. The dropped
    coordinates get a unit diagonal and a zero gradient, so they stay 0.

    Each step backtracks with the Armijo rule. The current value in the
    Armijo test comes from the same line formula at step zero, so rounding
    differences between the formula and `REGULARIZERS` cannot reject a
    step. The iterations run without host synchronization. The start is
    `norm_fit` at $\lambda = 1$.

    Args:
        basis: Output of `spectral_basis` for the Gram matrices $K$.
        kernel_half: Gram matrices $\tilde K$ of shape `(b, n, n)`.
        labels: Labels of shape `(b, n)`.
        lambdas: Strengths of shape `(m,)`.
        regularizer: A key of `REGULARIZERS`.
        iterations: Number of Newton iterations.

    Returns:
        Coefficients $a$ of shape `(b, m, n)`, and the Newton decrement
        $-g^\top d / 2$ of the last iteration, of shape `(b, m)`.
    """
    derivatives, line_values = REGULARIZERS[regularizer]
    root = basis.root.unsqueeze(1)
    synthesis = basis.synthesis.unsqueeze(1)
    half = kernel_half.unsqueeze(1)
    projection = (basis.eigenvectors.mT @ labels.unsqueeze(-1)).mT
    strength = lambdas[:, None]
    coordinates = (root * projection / (root**2 + 1.0)).expand(-1, lambdas.shape[0], -1)
    fixed = torch.diag_embed(2.0 * root**2 + basis.dropped.unsqueeze(1))
    steps = 0.5 ** torch.arange(
        LINE_SEARCH_STEPS, dtype=lambdas.dtype, device=lambdas.device
    )
    grid = torch.cat((torch.zeros_like(steps[:1]), steps))
    decrement = torch.zeros_like(coordinates[..., 0])

    for _ in range(iterations):
        a = (synthesis @ coordinates.unsqueeze(-1)).squeeze(-1)
        _, gradient, hessian = derivatives(a, half)
        residual = root * coordinates - projection
        gradient = 2.0 * root * residual + strength * (
            synthesis.mT @ gradient.unsqueeze(-1)
        ).squeeze(-1)
        hessian = fixed + strength.unsqueeze(-1) * (synthesis.mT @ hessian @ synthesis)
        direction = -torch.linalg.solve(hessian, gradient)
        slope = torch.sum(gradient * direction, dim=-1)
        trial = coordinates + grid.reshape(-1, 1, 1, 1) * direction
        fit = torch.sum((root * trial - projection) ** 2, dim=-1)
        moved = (synthesis @ direction.unsqueeze(-1)).squeeze(-1)
        values = fit + strength.squeeze(-1) * line_values(a, moved, half, grid)
        bound = values[0] + ARMIJO * steps.reshape(-1, 1, 1) * slope
        accepted = values[1:] <= bound
        first = torch.argmax(accepted.to(torch.int8), dim=0)
        step = torch.where(accepted.any(dim=0), steps[first], torch.zeros_like(slope))
        coordinates = coordinates + step.unsqueeze(-1) * direction
        decrement = -0.5 * slope
    return (synthesis @ coordinates.unsqueeze(-1)).squeeze(-1), decrement


def population_rmse(
    coefficients: torch.Tensor,
    train_inputs: torch.Tensor,
    population_inputs: torch.Tensor,
    population_targets: torch.Tensor,
    bandwidth: float,
) -> torch.Tensor:
    r"""Return $\sqrt{\mathbb E_{\mathbb P}[(f(x) - h(x))^2]}$ for every fit.

    Args:
        coefficients: Coefficients of shape `(b, m, n)`.
        train_inputs: Training inputs of shape `(b, n)`.
        population_inputs: Population inputs of shape `(N,)`.
        population_targets: $h$ on the population, shape `(N,)`.
        bandwidth: Bandwidth $\sigma$.

    Returns:
        Population RMSE of shape `(b, m)`.
    """
    features = gaussian_kernel(population_inputs, train_inputs, bandwidth)
    predictions = features @ coefficients.mT
    errors = predictions - population_targets[:, None]
    return torch.sqrt(torch.mean(errors**2, dim=-2))


class ClosedForm(NamedTuple):
    r"""Exact solution of the support-constrained problem without $q \ge 0$.

    Attributes:
        mean: $\ell^\top \mathbf 1 / n$.
        slope: $\sqrt{\ell^\top K^{-1} \ell - (\mathbf 1^\top K^{-1}
            \ell)^2 / \mathbf 1^\top K^{-1} \mathbf 1}$, so the value of
            Eq. (25) is `mean + radius * slope`.
        largest_radius: Largest radius at which the maximizer of Lemma 5.1
            stays nonnegative, so that Eq. (25) is the value of problem (23).
    """

    mean: float
    slope: float
    largest_radius: float


def _solve_exact(
    matrix: list[list[Fraction]], columns: list[list[Fraction]]
) -> list[list[Fraction]]:
    """Solve `matrix @ x = column` for every column by exact elimination.

    Raises:
        ValueError: If `matrix` is singular.
    """
    size = len(matrix)
    rows = [matrix[i] + [column[i] for column in columns] for i in range(size)]
    for pivot in range(size):
        best = max(range(pivot, size), key=lambda row: abs(rows[row][pivot]))
        if rows[best][pivot] == 0:
            raise ValueError("the Gram matrix is singular")
        rows[pivot], rows[best] = rows[best], rows[pivot]
        head = rows[pivot][pivot]
        rows[pivot] = [entry / head for entry in rows[pivot]]
        for row in range(size):
            if row != pivot and rows[row][pivot] != 0:
                factor = rows[row][pivot]
                rows[row] = [
                    entry - factor * lead
                    for entry, lead in zip(rows[row], rows[pivot], strict=True)
                ]
    return [[rows[i][size + j] for i in range(size)] for j in range(len(columns))]


def lemma51_exact(loss: torch.Tensor, gram: torch.Tensor) -> ClosedForm:
    r"""Evaluate Lemma 5.1 in exact rational arithmetic.

    Every float64 entry of `loss` and `gram` is a rational number, so
    $K^{-1}\ell$ and $K^{-1}\mathbf 1$ are computed without rounding, and
    the only rounding is the final square root. The result does not depend
    on the condition number of $K$, which for a Gaussian kernel on a few
    points of a standard normal sample already exceeds $10^8$.

    The maximizer is $w = \mathbf 1/n + \epsilon\, r/\sqrt Q$ with
    $r = K^{-1}(\ell - \lambda^\star \mathbf 1)$, $\lambda^\star =
    \mathbf 1^\top K^{-1}\ell / \mathbf 1^\top K^{-1}\mathbf 1$ and $Q$ the
    squared slope (Appendix C), so it stays nonnegative up to
    $\epsilon = \sqrt Q \min_{r_i < 0} 1 / (n\, |r_i|)$.

    Args:
        loss: Losses of shape `(n,)`, float64 on CPU.
        gram: Positive definite Gram matrix of shape `(n, n)`, float64 on CPU.

    Returns:
        The closed form.
    """
    values = [Fraction(value) for value in loss.tolist()]
    matrix = [[Fraction(value) for value in row] for row in gram.tolist()]
    size = len(values)
    solution_loss, solution_one = _solve_exact(matrix, [values, [Fraction(1)] * size])
    loss_inverse_one = sum(solution_loss, Fraction(0))
    one_inverse_one = sum(solution_one, Fraction(0))
    shift = loss_inverse_one / one_inverse_one
    squared = (
        sum((v * s for v, s in zip(values, solution_loss, strict=True)), Fraction(0))
        - loss_inverse_one * shift
    )
    direction = [
        s - shift * t for s, t in zip(solution_loss, solution_one, strict=True)
    ]
    slope = math.sqrt(squared)
    negative = [-entry for entry in direction if entry < 0]
    largest = slope * float(min(Fraction(1, size) / entry for entry in negative))
    return ClosedForm(float(sum(values) / size), slope, largest)


def lemma52_closed_form(loss: torch.Tensor, a: float) -> ClosedForm:
    r"""Evaluate Lemma 5.2 for $K = aI + b\mathbf 1 \mathbf 1^\top$.

    Here $\lambda^\star$ is the mean, $K^{-1}(\ell - \lambda^\star\mathbf 1)
    = (\ell - \bar\ell)/a$ and the slope is $a^{-1/2}\sqrt n\,\mathrm{sd}$,
    independent of $b$. The maximizer is nonnegative up to
    $\epsilon = \sqrt a\, \mathrm{sd} / (\sqrt n\, (\bar\ell - \min_i \ell_i))$.

    Args:
        loss: Losses of shape `(n,)`, not all equal.
        a: Diagonal coefficient $a > 0$.

    Returns:
        The closed form.
    """
    size = loss.shape[-1]
    mean = loss.mean()
    deviation = torch.sqrt(torch.mean((loss - mean) ** 2))
    slope = deviation * math.sqrt(size / a)
    largest = math.sqrt(a) * deviation / (math.sqrt(size) * (mean - loss.min()))
    return ClosedForm(float(mean), float(slope), float(largest))


def mmd_worst_case(
    loss: torch.Tensor, gram: torch.Tensor, radii: torch.Tensor
) -> torch.Tensor:
    """Solve problem (23) with Optora at every radius.

    Args:
        loss: Losses of shape `(n,)`.
        gram: Gram matrix of shape `(n, n)`.
        radii: Radii of shape `(r,)`.

    Returns:
        Worst-case expectations of shape `(r,)`, under the uniform nominal.
    """
    size = loss.shape[-1]
    nominal = torch.full((size,), 1.0 / size, dtype=loss.dtype, device=loss.device)
    ambiguity_set = optora.MMDAmbiguitySet(nominal, gram, radius=radii)
    return ambiguity_set.worst_case_expectation(loss.expand(radii.shape[0], -1))
