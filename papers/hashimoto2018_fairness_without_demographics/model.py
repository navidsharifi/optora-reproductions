r"""Logistic regression with the ERM, fixed-eta and chi-square DRO objectives.

A model has weights $w \in \mathbb R^2$ and an intercept $b$, stored as
`params = (w_1, w_2, b)`, and the loss of a user is the logistic loss of
the logit $w^\top x + b$. As in the authors' `torch_logreg.train`, every
fit starts from the same initialization, takes full-batch steps of
`torch.optim.ASGD`, and divides $(w, b)$ by $\lVert w \rVert$ after each
step, which fixes the margin scale.

Three objectives are compared over the empirical distribution
$\hat P$ of the training sample.

- `erm`, the mean loss.
- `dro`, the chi-square worst case $\sup_{Q : D_{\chi^2}(Q \| \hat P) \le r}
  \mathbb E_Q[\ell]$ from Optora's `ChiSquareAmbiguitySet`, which equals
  $\inf_\eta \sqrt{1 + r}\, \mathbb E_{\hat P}[(\ell - \eta)_+^2]^{1/2} + \eta$
  (Duchi and Namkoong 2021). With $r = 2 (1/\alpha_{\min} - 1)^2$ this is
  Eq. (5) of the paper, whose constant is
  $C = (2 (1/\alpha_{\min} - 1)^2 + 1)^{1/2}$.
- `fixed`, the authors' Figure 5 loss $\mathbb E_{\hat P}[(\ell - \eta)_+^2]$
  at the fixed $\eta = 0.95$, the minimization of Eq. (6).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

import optora
import torch
import torch.nn.functional as F

from .data import Users

Objective = Callable[[torch.Tensor], torch.Tensor]

CONVENTIONS: dict[str, Callable[[float], float]] = {
    "eq5": lambda alpha: 2.0 * (1.0 / alpha - 1.0) ** 2,
    "code": lambda alpha: 0.5 * (1.0 / alpha - 1.0) ** 2 - 2.0,
    "tight": lambda alpha: 1.0 / alpha - 1.0,
}
r"""Radius of Optora's chi-square ball for a smallest group proportion.

`eq5` matches the constant of Eq. (5). `code` matches the constant
$C = (2\rho - 1)^{1/2}$, $\rho = (1/\alpha - 1)^2 / 4$, of the authors'
`dual_robust_opt.py`, so $r = C^2 - 1$. `tight` is the divergence
$1/\alpha - 1$ of a group of proportion $\alpha$ with its own support,
the smallest radius for which the bound of Proposition 2 holds for every
such group.
"""
BISECTION_STEPS = 200
"""Bisection steps of `eta_star`, enough to reach float64 resolution."""


@functools.cache
def _initial_parameters() -> tuple[float, float, float]:
    generator_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(0)
        layer = torch.nn.Linear(2, 1)
        weight, bias = layer.weight.detach()[0], layer.bias.detach()
    finally:
        torch.random.set_rng_state(generator_state)
    return float(weight[0]), float(weight[1]), float(bias[0])


def initial_parameters(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Return the initialization of every fit, `torch.nn.Linear(2, 1)` under seed 0.

    Args:
        dtype: Floating-point type.

    Returns:
        `(w_1, w_2, b)` of shape `(3,)`.
    """
    return torch.tensor(_initial_parameters(), dtype=dtype)


def logits(params: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    """Return $w^\\top x + b$ for every user.

    Args:
        params: Parameters of shape `(b, 3)`.
        features: Features of shape `(b, m, 2)`.

    Returns:
        Logits of shape `(b, m)`.
    """
    return torch.sum(features * params[:, None, :2], dim=-1) + params[:, None, 2]


def logistic_losses(params: torch.Tensor, users: Users) -> torch.Tensor:
    """Return the logistic loss of every user.

    Args:
        params: Parameters of shape `(b, 3)`.
        users: The batch of users.

    Returns:
        Losses of shape `(b, m)`, including the padded entries.
    """
    signs = 2.0 * users.labels - 1.0
    return F.softplus(-signs * logits(params, users.features))


def erm_objective(mask: torch.Tensor) -> Objective:
    """Return the mean loss over the users of each batch element."""
    counts = mask.sum(dim=-1)
    return lambda losses: torch.sum(mask * losses, dim=-1) / counts


def fixed_eta_objective(mask: torch.Tensor, eta: float) -> Objective:
    """Return the authors' Figure 5 loss, the mean of $(\\ell - \\eta)_+^2$."""
    counts = mask.sum(dim=-1)
    return lambda losses: (
        torch.sum(mask * torch.clamp(losses - eta, min=0.0) ** 2, dim=-1) / counts
    )


def dro_objective(mask: torch.Tensor, radius: float) -> Objective:
    """Return the chi-square worst case over the empirical distribution.

    Padded entries get zero nominal mass, which Optora's chi-square set
    accepts, so batch elements of different sizes share one call.

    Args:
        mask: 1 for a user and 0 for padding, shape `(b, m)`.
        radius: Radius of the chi-square ball, Optora's convention.

    Returns:
        The objective, which maps losses of shape `(b, m)` to `(b,)`.
    """
    nominal = mask / mask.sum(dim=-1, keepdim=True)
    ambiguity_set = optora.ChiSquareAmbiguitySet(nominal, radius=radius)
    return ambiguity_set.worst_case_expectation


def fit(
    users: Users,
    objective: Objective,
    steps: int,
    learning_rate: float,
) -> torch.Tensor:
    """Fit one logistic regression per batch element.

    The batch elements share the optimizer, but the objective is a sum
    over them, so each one follows its own gradient, and ASGD acts on every
    coordinate separately.

    Args:
        users: Training users of each batch element.
        objective: Maps losses of shape `(b, m)` to values of shape `(b,)`.
        steps: Number of full-batch ASGD steps.
        learning_rate: Learning rate of ASGD.

    Returns:
        Parameters of shape `(b, 3)` with $\\lVert w \\rVert = 1$.
    """
    batch, dtype = users.features.shape[0], users.features.dtype
    start = initial_parameters(dtype).to(users.features.device)
    params = start.expand(batch, 3).clone().requires_grad_(True)
    optimizer = torch.optim.ASGD([params], lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad()
        torch.autograd.backward(objective(logistic_losses(params, users)).sum())
        optimizer.step()
        with torch.no_grad():
            params /= torch.linalg.vector_norm(params[:, :2], dim=-1, keepdim=True)
    return params.detach()


def group_accuracy(params: torch.Tensor, users: Users) -> torch.Tensor:
    """Return the accuracy of each model on each group.

    Args:
        params: Parameters of shape `(b, 3)`.
        users: Held-out users.

    Returns:
        Accuracies of shape `(b, 2)`.
    """
    correct = (logits(params, users.features) * users.score > 0).to(params.dtype)
    members = F.one_hot(users.group, 2).to(params.dtype) * users.mask[..., None]
    hits = torch.sum(members * correct[..., None], dim=-2)
    return hits / members.sum(dim=-2).clamp_min(1.0)


def eta_star(losses: torch.Tensor, mask: torch.Tensor, radius: float) -> torch.Tensor:
    r"""Return the minimizer of the dual objective of Eq. (5) over $\eta$.

    The objective is $F(\eta) = C\, \mathbb E[(\ell - \eta)_+^2]^{1/2} + \eta$
    with $C = \sqrt{1 + r}$, and the expectation is over the users of each
    batch element. $F$ is convex with derivative
    $1 - C\, \mathbb E[(\ell - \eta)_+] / \mathbb E[(\ell - \eta)_+^2]^{1/2}$,
    which increases in $\eta$, so a bisection on its sign finds the
    minimizer. Below $\min \ell - \sigma / \sqrt{C^2 - 1}$ the derivative is
    negative. When it stays negative up to $\max \ell$, the worst case is
    the largest loss and the minimizer is $\max \ell$.

    Args:
        losses: Losses of shape `(b, m)`.
        mask: 1 for a user and 0 for padding, shape `(b, m)`.
        radius: Positive radius of the chi-square ball.

    Returns:
        Minimizers of shape `(b,)`.
    """
    weights = mask / mask.sum(dim=-1, keepdim=True)
    constant = math.sqrt(1.0 + radius)
    mean = torch.sum(weights * losses, dim=-1)
    spread = torch.sqrt(torch.sum(weights * (losses - mean[:, None]) ** 2, dim=-1))
    smallest = torch.where(mask > 0, losses, torch.inf).amin(dim=-1)
    low = torch.minimum(smallest, mean - spread / math.sqrt(constant**2 - 1.0)) - 1.0
    high = torch.where(mask > 0, losses, -torch.inf).amax(dim=-1)
    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (low + high)
        excess = torch.clamp(losses - middle[:, None], min=0.0)
        first = torch.sum(weights * excess, dim=-1)
        second = torch.sum(weights * excess**2, dim=-1)
        rising = constant * first < torch.sqrt(second)
        low = torch.where(rising, low, middle)
        high = torch.where(rising, middle, high)
    return 0.5 * (low + high)


def dual_value(
    losses: torch.Tensor, mask: torch.Tensor, radius: float, eta: torch.Tensor
) -> torch.Tensor:
    r"""Return $F(\eta) = \sqrt{1 + r}\, \mathbb E[(\ell - \eta)_+^2]^{1/2} + \eta$.

    Args:
        losses: Losses of shape `(b, m)`.
        mask: 1 for a user and 0 for padding, shape `(b, m)`.
        radius: Radius of the chi-square ball.
        eta: Dual variables of shape `(b,)`.

    Returns:
        Values of shape `(b,)`.
    """
    weights = mask / mask.sum(dim=-1, keepdim=True)
    excess = torch.clamp(losses - eta[:, None], min=0.0)
    second = torch.sum(weights * excess**2, dim=-1)
    return math.sqrt(1.0 + radius) * torch.sqrt(second) + eta


def median_risks(
    estimates: torch.Tensor, targets: torch.Tensor, radius: float
) -> torch.Tensor:
    r"""Return the chi-square worst case of $|\theta - Z|$ at every estimate.

    Args:
        estimates: Candidate estimates $\theta$ of shape `(g,)`.
        targets: Targets $Z$ of shape `(n,)`.
        radius: Radius of the chi-square ball.

    Returns:
        Worst-case risks of shape `(g,)`.
    """
    losses = (estimates[:, None] - targets[None, :]).abs()
    nominal = torch.full_like(targets, 1.0 / targets.shape[0])
    ambiguity_set = optora.ChiSquareAmbiguitySet(nominal, radius=radius)
    return ambiguity_set.worst_case_expectation(losses)


def group_risks(
    estimates: torch.Tensor, targets: torch.Tensor, group: torch.Tensor
) -> torch.Tensor:
    r"""Return the mean of $|\theta - Z|$ over each group, at every estimate.

    Args:
        estimates: Candidate estimates of shape `(g,)`.
        targets: Targets of shape `(n,)`.
        group: Group index of each target, shape `(n,)`, values 0 and 1.

    Returns:
        Risks of shape `(g, 2)`.
    """
    losses = (estimates[:, None] - targets[None, :]).abs()
    members = F.one_hot(group, 2).to(targets.dtype)
    return losses @ members / members.sum(dim=0)
