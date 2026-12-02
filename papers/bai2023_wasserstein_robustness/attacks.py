r"""W-PGD and W-FGSM over a Wasserstein ball, as in the authors' `attacker.py`.

An attack moves the whole test set at once. From $x^0 = x$ it takes $T$ steps

$$
x^{t+1} = \operatorname{clip}_{[0, 1]}\Big(
    \Pi_\delta\big(x^t + \alpha\, u(\nabla_x J(x^t))\big) \Big),
\qquad \alpha = \frac{\rho\, \delta}{T},
$$

where $u$ is the first-order worst-case direction of Eq. (11) and
$\Pi_\delta$ maps back into the ball of radius $\delta$ around $x$. W-PGD
uses $T = 50$ and $\rho = 1.875$ (`ITR` and `RATIO` in the code, not stated
in the paper). W-FGSM is the single step $T = 1$, $\rho = 1$, whose end point
is the first-order worst case $Q_\delta$ behind the bounds of Section 5.
There is no random start. The accuracy of an attack is the smallest
accuracy over $x^1, \dots, x^T$, and the attack keeps the first iterate
that reaches it, as the authors' `attack` does.

The direction $u$ is `optora.dro.steepest_ascent`. $\Pi_\delta$ is
`optora.dro.project_ball` for $(W_\infty, \ell_\infty)$ and
$(W_2, \ell_2)$, where it is the same map as the authors' `proj`. For the
other two threat models `authors_projection` keeps the authors' operator,
so the results compare with the paper's own attack. For
$(W_\infty, \ell_2)$ their `proj` rescales every move onto the sphere
$\lVert d_i \rVert_2 = \delta$, also when the move is shorter. For
$(W_2, \ell_\infty)$ it clips every move to $\kappa \lVert d_i \rVert_\infty$
with one factor $\kappa = \min\{1, \delta / C\}$, where $C$ is the cost of
the coupling. That map reaches the boundary of the ball but is not the
Euclidean projection that `project_ball` computes.

The authors evaluate each iterate in a pass of its own after the step. Here
the forward pass that differentiates $x^t$ also records its predictions and
losses, which are the same numbers, so a $T$-step attack costs $T$ forward
and backward passes and one forward pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from optora.dro import (
    project_ball,
    steepest_ascent,
    transport_cost,
    wasserstein_distance,
)
from torch import nn

from .losses import LOSSES, Loss
from .paper_values import budget

STEPS = 50
"""Steps of W-PGD (`ITR` in the authors' code)."""
STEP_RATIO = 1.875
"""Step size of W-PGD as a multiple of $\\delta / T$ (`RATIO` in the code)."""
EPS = 1e-8
"""Guard of the norms, the constant `EPS` of the authors' `attacker.py`."""


def conjugate(exponent: float) -> float:
    r"""Return the conjugate exponent $e / (e - 1)$ of 2 or $\infty$.

    Args:
        exponent: 2 or `math.inf`.

    Returns:
        2 for 2, and 1 for `math.inf`.

    Raises:
        ValueError: If `exponent` is neither 2 nor `math.inf`.
    """
    if exponent not in (2.0, math.inf):
        raise ValueError(f"exponent must be 2 or math.inf, got {exponent}")
    return 1.0 if exponent == math.inf else 2.0


@dataclass(frozen=True)
class ThreatModel:
    r"""The threat model $(W_p, \ell_r)$.

    Attributes:
        order: Wasserstein order $p$, 2 or `math.inf`.
        ground: Ground norm $r$, 2 or `math.inf`.
    """

    order: float
    ground: float

    def __post_init__(self) -> None:
        conjugate(self.order)
        conjugate(self.ground)

    @property
    def name(self) -> str:
        """Identifier such as `"winf_linf"`."""

        def label(exponent: float) -> str:
            return "inf" if exponent == math.inf else "2"

        return f"w{label(self.order)}_l{label(self.ground)}"


POINTWISE_LINF = ThreatModel(math.inf, math.inf)
DISTRIBUTIONAL_LINF = ThreatModel(2.0, math.inf)
POINTWISE_L2 = ThreatModel(math.inf, 2.0)
DISTRIBUTIONAL_L2 = ThreatModel(2.0, 2.0)


@dataclass(frozen=True)
class Attack:
    """One attack: a threat model, a loss and an integer budget.

    Attributes:
        threat: Threat model.
        loss: `"ce"`, `"dlr"` or `"redlr"`.
        dt: Integer budget of the authors' `main.py`.
    """

    threat: ThreatModel
    loss: str
    dt: int

    def __post_init__(self) -> None:
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {sorted(LOSSES)}, got {self.loss}")
        if self.dt < 1:
            raise ValueError(f"dt must be positive, got {self.dt}")

    @property
    def radius(self) -> float:
        r"""Radius $\delta$ of the ball."""
        return budget(self.dt, self.threat.ground)

    @property
    def key(self) -> str:
        """Identifier such as `"winf_linf_ce_8"`, used in records."""
        return f"{self.threat.name}_{self.loss}_{self.dt}"


@dataclass(frozen=True)
class Trajectory:
    """Per-example statistics of an attack.

    Attributes:
        clean_correct: Whether each clean image is classified correctly,
            shape `(n,)`.
        clean_loss: Loss of each clean image, shape `(n,)`.
        gradient_norm: Dual norm $\\lVert \\nabla_x J \\rVert_s$ of the loss
            gradient of each clean image, shape `(n,)`.
        correct: Correctness of each image after each step, shape `(T, n)`.
        loss: Loss of each image after each step, shape `(T, n)`.
    """

    clean_correct: torch.Tensor
    clean_loss: torch.Tensor
    gradient_norm: torch.Tensor
    correct: torch.Tensor
    loss: torch.Tensor

    @property
    def accuracy(self) -> torch.Tensor:
        """Accuracy after each step, shape `(T,)`."""
        return self.correct.to(torch.float64).mean(1)

    @property
    def best_step(self) -> torch.Tensor:
        """Index of the first step of smallest accuracy, a scalar tensor."""
        return self.accuracy.argmin()

    @property
    def best_correct(self) -> torch.Tensor:
        """Correctness of each image at the best step, shape `(n,)`."""
        return self.correct[self.best_step]

    def cpu(self) -> Trajectory:
        """Return the trajectory on the host."""
        return Trajectory(
            self.clean_correct.cpu(),
            self.clean_loss.cpu(),
            self.gradient_norm.cpu(),
            self.correct.cpu(),
            self.loss.cpu(),
        )


def authors_projection(
    points: torch.Tensor,
    inputs: torch.Tensor,
    radius: float,
    threat: ThreatModel,
) -> torch.Tensor:
    r"""Map moved points back to the ball as the authors' `proj` does.

    Args:
        points: Moved points of shape `(n, ...)`.
        inputs: Original points, of the same shape.
        radius: Radius $\delta$.
        threat: Threat model.

    Returns:
        `optora.dro.project_ball`, except for $(W_\infty, \ell_2)$, where
        every move is rescaled to length $\delta$, and for
        $(W_2, \ell_\infty)$, where every move is clipped to
        $\kappa \lVert d_i \rVert_\infty$.
    """
    shape = (-1,) + (1,) * (points.ndim - 1)
    moves = points - inputs
    if threat == POINTWISE_L2:
        lengths: torch.Tensor = transport_cost(points, inputs, threat.ground)
        return inputs + moves * (radius / (lengths + EPS)).reshape(shape)
    if threat == DISTRIBUTIONAL_LINF:
        cost: torch.Tensor = wasserstein_distance(
            points, inputs, threat.order, threat.ground
        )
        factor = torch.clamp(radius / (cost + EPS), max=1.0)
        bound = factor * transport_cost(points, inputs, threat.ground).reshape(shape)
        return inputs + torch.minimum(torch.maximum(moves, -bound), bound)
    projected: torch.Tensor = project_ball(
        points, inputs, radius, threat.order, threat.ground
    )
    return projected


def _forward(
    network: nn.Module,
    loss_fn: Loss,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    gradient: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate every example and, if `gradient` is given, fill it in place.

    Args:
        network: Frozen network in eval mode.
        loss_fn: Per-example loss.
        inputs: Points of shape `(n, ...)`.
        labels: Labels of shape `(n,)`.
        batch_size: Examples per pass.
        gradient: Tensor of the shape of `inputs` that receives the gradient
            of each example's loss with respect to its point, or `None`.

    Returns:
        Correctness and loss of each example, each of shape `(n,)`.
    """
    correct = torch.empty(labels.shape, dtype=torch.bool, device=labels.device)
    losses = torch.empty(labels.shape, dtype=inputs.dtype, device=inputs.device)
    for start in range(0, labels.shape[0], batch_size):
        batch = slice(start, start + batch_size)
        points = inputs[batch].detach().requires_grad_(gradient is not None)
        with torch.set_grad_enabled(gradient is not None):
            logits = network(points)
            values = loss_fn(logits, labels[batch])
            if gradient is not None:
                (gradient[batch],) = torch.autograd.grad(values.sum(), points)
        correct[batch] = logits.argmax(1) == labels[batch]
        losses[batch] = values.detach()
    return correct, losses


def w_pgd(
    network: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    attack: Attack,
    steps: int = STEPS,
    step_ratio: float = STEP_RATIO,
    batch_size: int = 500,
) -> Trajectory:
    r"""Run W-PGD on the whole set of images.

    Args:
        network: Frozen network in eval mode.
        inputs: Images of shape `(n, ...)` with pixels in $[0, 1]$.
        labels: Labels of shape `(n,)`.
        attack: Threat model, loss and budget.
        steps: Number of steps $T$.
        step_ratio: Step size $\alpha$ as a multiple of $\delta / T$.
        batch_size: Examples per pass.

    Returns:
        The statistics of the clean images and of every iterate, on the
        device of `inputs`.

    Raises:
        ValueError: If `steps` or `batch_size` is not positive.
    """
    if steps < 1 or batch_size < 1:
        raise ValueError(
            f"steps and batch_size must be positive, got {steps}, {batch_size}"
        )
    loss_fn = LOSSES[attack.loss]
    threat = attack.threat
    step = step_ratio * attack.radius / steps
    origin = inputs.detach()
    points = origin.clone()
    gradient = torch.empty_like(origin)
    correct = torch.empty(
        (steps, *labels.shape), dtype=torch.bool, device=labels.device
    )
    losses = torch.empty(
        (steps, *labels.shape), dtype=origin.dtype, device=origin.device
    )
    clean_correct, clean_loss = _forward(
        network, loss_fn, points, labels, batch_size, gradient
    )
    norm = conjugate(threat.ground)
    gradient_norm = torch.linalg.vector_norm(gradient.flatten(1), ord=norm, dim=1)
    for t in range(steps):
        if t > 0:
            correct[t - 1], losses[t - 1] = _forward(
                network, loss_fn, points, labels, batch_size, gradient
            )
        moved = points + step * steepest_ascent(gradient, threat.order, threat.ground)
        points = authors_projection(moved, origin, attack.radius, threat).clamp(
            0.0, 1.0
        )
    correct[-1], losses[-1] = _forward(
        network, loss_fn, points, labels, batch_size, None
    )
    return Trajectory(clean_correct, clean_loss, gradient_norm, correct, losses)


def w_fgsm(
    network: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    attack: Attack,
    batch_size: int = 500,
) -> Trajectory:
    r"""Run W-FGSM, the single step of size $\delta$ (the authors' `wfgsm`).

    Its end point is the first-order worst case $Q_\delta$ of Theorem 4.1,
    and with the clean statistics it gives every input of the bounds.
    """
    return w_pgd(network, inputs, labels, attack, 1, 1.0, batch_size)
