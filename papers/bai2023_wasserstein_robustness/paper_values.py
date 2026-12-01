r"""Values printed in the paper, transcribed for the networks we reproduce.

Every number below was copied from Appendix H of the camera-ready version
(the accepted manuscript in Oxford's repository, identical to arXiv v1 in
every value used here) and checked digit by digit. The claim values in
`claims.py` and the paper markers of the figures are computed from these
rows, never typed a second time.

Budgets are stored as the integer `dt` of the authors' `main.py`, which sets
$\delta = \mathrm{dt} / 510$ for $\ell_\infty$ and $\delta = \mathrm{dt} / 32$
for $\ell_2$. So 2/255 is `dt = 4` and 1/2 is `dt = 16`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

LINF_SCALE = 510
"""Denominator of an $\\ell_\\infty$ budget in the authors' code."""
L2_SCALE = 32
"""Denominator of an $\\ell_2$ budget in the authors' code."""


def budget(dt: int, ground: float) -> float:
    r"""Return the radius $\delta$ of the integer budget `dt`, as the authors do.

    Args:
        dt: Integer budget of the authors' `main.py`.
        ground: Ground norm $r$, `math.inf` or 2.

    Returns:
        `dt / 510` for $\ell_\infty$ and `dt / 32` for $\ell_2$.
    """
    return dt / (LINF_SCALE if ground == math.inf else L2_SCALE)


@dataclass(frozen=True)
class AccuracyTable:
    """A table of clean and adversarial accuracies, in percent.

    Attributes:
        location: Table of the paper.
        ground: Ground norm $r$ of both threat models of the table.
        budgets: Integer budgets of the column pairs, in order.
        rows: Per network, the clean accuracy followed by the $W_\\infty$
            and $W_2$ accuracies of each budget.
    """

    location: str
    ground: float
    budgets: tuple[int, ...]
    rows: Mapping[str, tuple[float, ...]]

    def __post_init__(self) -> None:
        for name, row in self.rows.items():
            if len(row) != 1 + 2 * len(self.budgets):
                raise ValueError(f"{self.location}, {name}: row has {len(row)} values")

    def clean(self, network: str) -> float:
        """Return the clean accuracy of `network`."""
        return self.rows[network][0]

    def pointwise(self, network: str, dt: int) -> float:
        """Return the $W_\\infty$ accuracy of `network` at budget `dt`."""
        return self.rows[network][1 + 2 * self.budgets.index(dt)]

    def distributional(self, network: str, dt: int) -> float:
        """Return the $W_2$ accuracy of `network` at budget `dt`."""
        return self.rows[network][2 + 2 * self.budgets.index(dt)]


@dataclass(frozen=True)
class BoundTable:
    r"""A table of the ratio $R = A_\delta / A$ and its bounds.

    Attributes:
        location: Table of the paper.
        order: Wasserstein order $p$ of the threat model.
        ground: Ground norm $r$ of the threat model.
        loss: Loss the bounds are computed with.
        budgets: Integer budgets of the column groups, in order.
        rows: Per network, the triple $(R, R^u - R, R^l - R)$ of each
            budget.
    """

    location: str
    order: float
    ground: float
    loss: str
    budgets: tuple[int, ...]
    rows: Mapping[str, tuple[float, ...]]

    def __post_init__(self) -> None:
        for name, row in self.rows.items():
            if len(row) != 3 * len(self.budgets):
                raise ValueError(f"{self.location}, {name}: row has {len(row)} values")

    def _triple(self, network: str, dt: int) -> tuple[float, float, float]:
        start = 3 * self.budgets.index(dt)
        ratio, upper, lower = self.rows[network][start : start + 3]
        return ratio, upper, lower

    def ratio(self, network: str, dt: int) -> float:
        """Return $R$ of `network` at budget `dt`."""
        return self._triple(network, dt)[0]

    def upper_gap(self, network: str, dt: int) -> float:
        """Return $R^u - R$ of `network` at budget `dt`."""
        return self._triple(network, dt)[1]

    def lower_gap(self, network: str, dt: int) -> float:
        """Return $R - R^l$ of `network` at budget `dt`, a nonnegative gap."""
        return -self._triple(network, dt)[2]


LINF_NETWORKS: tuple[str, ...] = (
    "Addepalli2021Towards_RN18",
    "Addepalli2022Efficient_RN18",
    "Andriushchenko2020Understanding",
    "Gowal2021Improving_R18_ddpm_100m",
    "Rade2021Helper_R18_ddpm",
    "Rade2021Helper_R18_extra",
    "Rebuffi2021Fixing_R18_ddpm",
    "Sehwag2021Proxy_R18",
    "Wong2020Fast",
)
"""The nine $\\ell_\\infty$ networks of the ResNet-18 class in Tables 4, 7, 8."""

L2_NETWORKS: tuple[str, ...] = (
    "Rade2021Helper_R18_ddpm",
    "Rebuffi2021Fixing_R18_cutmix_ddpm",
    "Sehwag2021Proxy_R18",
)
"""The three $\\ell_2$ networks of the ResNet-18 class in Tables 3, 5, 6."""

TABLE_1: Mapping[str, tuple[float, float, float, float]] = {
    "linf": (57.66, 61.32, 79.00, 45.46),
    "l2": (75.78, 74.62, 78.69, 61.69),
}
"""Table 1, mean accuracy over RobustBench in percent: AutoAttack ($W_\\infty$),
then W-PGD with CE, DLR and ReDLR ($W_2$), at 8/255 and 1/2."""

TABLE_3 = AccuracyTable(
    location="Table 3",
    ground=2.0,
    # The paper prints the third header as 1/8; its W_inf column holds the
    # RobustBench AutoAttack accuracy at 1/2, so the budget is 1/2.
    budgets=(4, 8, 16),
    rows={
        "Rade2021Helper_R18_ddpm": (90.57, 88.03, 83.57, 84.58, 77.26, 76.15, 62.74),
        "Rebuffi2021Fixing_R18_cutmix_ddpm": (
            90.33,
            87.48,
            84.24,
            84.48,
            78.38,
            75.86,
            63.85,
        ),
        "Sehwag2021Proxy_R18": (89.76, 87.08, 83.34, 83.87, 77.62, 74.41, 65.02),
    },
)

TABLE_4 = AccuracyTable(
    location="Table 4",
    ground=math.inf,
    budgets=(4, 8, 16),
    rows={
        "Addepalli2021Towards_RN18": (80.23, 73.85, 68.54, 66.70, 58.76, 51.06, 42.91),
        "Addepalli2022Efficient_RN18": (
            85.71,
            79.16,
            71.75,
            71.37,
            59.59,
            52.48,
            37.84,
        ),
        "Andriushchenko2020Understanding": (
            79.85,
            72.30,
            66.16,
            64.45,
            55.83,
            43.93,
            37.86,
        ),
        "Gowal2021Improving_R18_ddpm_100m": (
            87.35,
            82.08,
            76.83,
            76.22,
            68.16,
            58.63,
            51.17,
        ),
        "Rade2021Helper_R18_ddpm": (86.86, 81.12, 75.67, 74.39, 64.92, 57.09, 43.99),
        "Rade2021Helper_R18_extra": (89.02, 83.21, 77.16, 76.36, 66.10, 57.67, 43.38),
        "Rebuffi2021Fixing_R18_ddpm": (83.53, 77.99, 71.46, 71.68, 61.83, 56.66, 44.26),
        "Sehwag2021Proxy_R18": (84.59, 79.25, 73.87, 72.74, 64.73, 55.54, 46.58),
        "Wong2020Fast": (83.34, 75.77, 69.60, 67.23, 58.38, 43.21, 36.96),
    },
)

TABLE_5 = BoundTable(
    location="Table 5",
    order=math.inf,
    ground=2.0,
    loss="ce",
    budgets=(4, 8),
    rows={
        "Rade2021Helper_R18_ddpm": (0.9720, 0.0017, -0.0124, 0.9339, 0.0061, -0.0209),
        "Rebuffi2021Fixing_R18_cutmix_ddpm": (
            0.9686,
            0.0032,
            -0.0150,
            0.9352,
            0.0061,
            -0.0339,
        ),
        "Sehwag2021Proxy_R18": (0.9703, 0.0028, -0.0133, 0.9344, 0.0057, -0.0271),
    },
)

TABLE_6 = BoundTable(
    location="Table 6",
    order=2.0,
    ground=2.0,
    loss="redlr",
    budgets=(1, 2),
    rows={
        "Rade2021Helper_R18_ddpm": (0.9879, 0.0055, -0.0530, 0.9802, 0.0075, -0.0871),
        "Rebuffi2021Fixing_R18_cutmix_ddpm": (
            0.9894,
            0.0034,
            -0.0711,
            0.9791,
            0.0081,
            -0.1104,
        ),
        "Sehwag2021Proxy_R18": (0.9890, 0.0039, -0.0558, 0.9789, 0.0097, -0.0868),
    },
)

TABLE_7 = BoundTable(
    location="Table 7",
    order=math.inf,
    ground=math.inf,
    loss="ce",
    budgets=(4, 8),
    rows={
        "Addepalli2021Towards_RN18": (0.9205, 0.0172, -0.0234, 0.8314, 0.0403, -0.0390),
        "Addepalli2022Efficient_RN18": (
            0.9236,
            0.0126,
            -0.0194,
            0.8327,
            0.0329,
            -0.0312,
        ),
        "Andriushchenko2020Understanding": (
            0.9054,
            0.0125,
            -0.0200,
            0.8071,
            0.0296,
            -0.0496,
        ),
        "Gowal2021Improving_R18_ddpm_100m": (
            0.9397,
            0.0065,
            -0.0166,
            0.8726,
            0.0117,
            -0.0387,
        ),
        "Rade2021Helper_R18_ddpm": (0.9339, 0.0098, -0.0203, 0.8564, 0.0220, -0.0407),
        "Rade2021Helper_R18_extra": (0.9347, 0.0095, -0.0183, 0.8578, 0.0220, -0.0370),
        "Rebuffi2021Fixing_R18_ddpm": (
            0.9337,
            0.0078,
            -0.0140,
            0.8584,
            0.0242,
            -0.0270,
        ),
        "Sehwag2021Proxy_R18": (0.9369, 0.0091, -0.0209, 0.8598, 0.0240, -0.0364),
        "Wong2020Fast": (0.9093, 0.0128, -0.0282, 0.8068, 0.0301, -0.0608),
    },
)

TABLE_8 = BoundTable(
    location="Table 8",
    order=2.0,
    ground=math.inf,
    loss="redlr",
    budgets=(1, 2),
    rows={
        "Addepalli2021Towards_RN18": (0.9762, 0.0080, -0.1301, 0.9533, 0.0202, -0.1902),
        "Addepalli2022Efficient_RN18": (
            0.9740,
            0.0088,
            -0.1012,
            0.9534,
            0.0195,
            -0.1480,
        ),
        "Andriushchenko2020Understanding": (
            0.9679,
            0.0140,
            -0.0969,
            0.9438,
            0.0294,
            -0.1357,
        ),
        "Gowal2021Improving_R18_ddpm_100m": (
            0.9797,
            0.0069,
            -0.1049,
            0.9626,
            0.0160,
            -0.1520,
        ),
        "Rade2021Helper_R18_ddpm": (0.9778, 0.0056, -0.1266, 0.9627, 0.0098, -0.1904),
        "Rade2021Helper_R18_extra": (0.9784, 0.0127, -0.0720, 0.9587, 0.0244, -0.1073),
        "Rebuffi2021Fixing_R18_ddpm": (
            0.9758,
            0.0104,
            -0.0855,
            0.9564,
            0.0194,
            -0.1276,
        ),
        "Sehwag2021Proxy_R18": (0.9795, 0.0071, -0.0964, 0.9609, 0.0154, -0.1370),
        "Wong2020Fast": (0.9674, 0.0163, -0.0901, 0.9448, 0.0268, -0.1281),
    },
)

SPEEDUP = 50.0
"""Section 6, "Bounds R^l, R^u compute ca. 50 times faster" than the PGD-50
attacks."""

BOUND_TABLES: tuple[BoundTable, ...] = (TABLE_5, TABLE_6, TABLE_7, TABLE_8)
