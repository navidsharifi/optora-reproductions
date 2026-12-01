r"""Continuous Wasserstein adversary, in its Lagrangian and constrained forms.

For a loss $\ell(\theta; z)$ and the transport cost
$c(z, z_0) = \lVert z - z_0 \rVert_2^2$, Sinha, Namkoong and Duchi (2018)
replace the Wasserstein ball by the penalty

$$
\phi_\gamma(\theta; z_0) = \sup_{z} \big\{ \ell(\theta; z) - \gamma\, c(z, z_0) \big\},
$$

the robust surrogate of their Eq. (2b), whose empirical mean is the dual
objective of the ball by their Proposition 1. When $z \mapsto \ell(\theta; z)$
has $L$-Lipschitz gradients and $\gamma > L$, the inner problem is strongly
concave and gradient ascent finds its maximizer $T_\gamma(\theta; z_0)$, the
transport (Monge) map of their Eq. (9). `transport` holds this form.

Bai, He, Jiang and Obloj (2023) keep the ball itself, of radius $\delta$ in
the $p$-Wasserstein distance with an $\ell_r$ ground norm, and attack it by
projected ascent along the first-order worst-case direction. `ball` holds
that direction, the projection and the first-order sensitivity of the
worst-case loss.

The prototype is shaped by these two reproductions before it is proposed to
Optora.
"""

from .ball import (
    conjugate,
    first_order_sensitivity,
    project_ball,
    steepest_ascent,
    transport_cost,
    wasserstein_distance,
)
from .transport import squared_distance, transport_map

__all__ = [
    "conjugate",
    "first_order_sensitivity",
    "project_ball",
    "squared_distance",
    "steepest_ascent",
    "transport_cost",
    "transport_map",
    "wasserstein_distance",
]
