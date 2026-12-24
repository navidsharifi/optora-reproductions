r"""Independent check against a conic solver (workflow step 6).

The worst case over label distributions within a KL ball,
$\max_q \ell^\top q$ subject to $\sum_k q_k \log(q_k / p_k) \le \tau$ and
$q \in \Delta$, is an exponential-cone program that CVXPY solves without any
Optora code. It scores every model under label shift (claims c1 to c5) and
is the problem of Appendix D (claim c6).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ..claims import APPENDIX_D_LOSSES, APPENDIX_D_RADIUS, APPENDIX_D_SOLUTION
from ..model import shifted_error, worst_case_distribution
from ..run import appendix_d

cp = pytest.importorskip("cvxpy")


def solve_with_cvxpy(loss: np.ndarray, nominal: np.ndarray, radius: float) -> float:
    q = cp.Variable(loss.shape[0], nonneg=True)
    constraints = [cp.sum(q) == 1, cp.sum(cp.rel_entr(q, nominal)) <= radius]
    problem = cp.Problem(cp.Maximize(loss @ q), constraints)
    problem.solve(solver="CLARABEL")
    return float(problem.value)


@pytest.mark.parametrize("radius", [0.01, 0.1, 1.0, 3.0])
def test_shifted_error_matches_cvxpy_on_one_hundred_classes(radius: float) -> None:
    generator = np.random.default_rng(7)
    error = generator.beta(2.0, 3.0, size=100)
    nominal = np.full(100, 0.01)

    curve = shifted_error(
        torch.tensor(error),
        torch.tensor(nominal),
        torch.tensor([radius], dtype=torch.float64),
    )

    assert math.isclose(
        float(curve[0]), solve_with_cvxpy(error, nominal, radius), abs_tol=1e-6
    )


def test_appendix_d_maximizer_matches_cvxpy_and_beats_the_reported_solution() -> None:
    losses = np.array(APPENDIX_D_LOSSES)
    nominal = np.full(3, 1.0 / 3.0)

    reference = solve_with_cvxpy(losses, nominal, APPENDIX_D_RADIUS)
    example = appendix_d()

    assert math.isclose(example["maximizer_value"], reference, abs_tol=1e-6)
    assert example["reported_value"] < reference - 1e-3
    assert example["reported_divergence"] < APPENDIX_D_RADIUS
    assert example["reported"] == pytest.approx(list(APPENDIX_D_SOLUTION))


def test_appendix_d_maximizer_is_a_gibbs_distribution() -> None:
    losses = torch.tensor(APPENDIX_D_LOSSES, dtype=torch.float64)
    nominal = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)

    q = worst_case_distribution(losses, nominal, APPENDIX_D_RADIUS)

    assert appendix_d()["log_ratio"] == pytest.approx(1.5, abs=1e-9)
    slope = torch.log(q[1:] / q[0]) / (losses[1:] - losses[0])
    assert torch.allclose(slope, slope[0].expand(2))
