r"""Claims reproduced from Bai, He, Jiang and Obloj (NeurIPS 2023).

Pre-registered before any full run. The metrics, paper values and tolerances
are the acceptance criteria approved in plan step 2c on 2026-11-29 and
revised the same day to top-venue standards. The paper reports per-network
values only in Appendix H, so every paper value is the mean over the nine
$\ell_\infty$ networks of `paper_values.LINF_NETWORKS`, computed from the
transcribed rows. The test set (CIFAR-10, 10,000 images) and the networks
are the paper's own, so each comparison is paired.

Accuracies are in percent and differences of accuracies in percentage
points. $R = A_\delta / A$ is the ratio of the adversarial to the clean
accuracy, and $R^u$ and $R^l$ are its upper bound (Eq. 12) and lower bound
(Eqs. 13 and 14). The $W_\infty$ reference accuracy is the per-image
combination of PGD-50 with the CE and DLR losses (Appendix F), and the
$W_2$ reference is W-PGD-50 with the ReDLR loss (Section 6).
"""

from __future__ import annotations

import math
import statistics

from optora_reproductions.results import Claim

from .paper_values import LINF_NETWORKS, SPEEDUP, TABLE_1, TABLE_4, TABLE_7

_C1 = statistics.fmean(
    TABLE_4.pointwise(name, 8) - TABLE_4.distributional(name, 8)
    for name in LINF_NETWORKS
)
_C2 = statistics.fmean(TABLE_4.distributional(name, 16) for name in LINF_NETWORKS)
_C3 = float(TABLE_1["linf"][3] < TABLE_1["linf"][1] < TABLE_1["linf"][2])
_C4 = statistics.fmean(
    float(TABLE_7.upper_gap(name, dt) >= 0.0 and TABLE_7.lower_gap(name, dt) >= 0.0)
    for name in LINF_NETWORKS
    for dt in TABLE_7.budgets
)
_C5A = statistics.fmean(TABLE_7.upper_gap(name, 8) for name in LINF_NETWORKS)
_C5B = statistics.fmean(TABLE_7.lower_gap(name, 8) for name in LINF_NETWORKS)

CLAIMS: tuple[Claim, ...] = (
    Claim(
        claim_id="c1",
        location="Table 4 and Section 6, (W_inf, l_inf) vs (W_2, l_inf) at 4/255",
        metric="mean over nine networks of A(W_inf) - A(W_2) at 4/255, points",
        paper_value=_C1,
        tolerance=1.5,
    ),
    Claim(
        claim_id="c2",
        location="Table 4, (W_2, l_inf) at 8/255, W-PGD-ReDLR",
        metric="mean over nine networks of A(W_2) at 8/255, percent",
        paper_value=_C2,
        tolerance=1.0,
    ),
    Claim(
        claim_id="c3",
        location="Table 1 and Section 6 (drop 'only realized using the ReDLR loss')",
        metric="1 if mean A_ReDLR < A_CE < A_DLR of W-PGD at (W_2, l_inf, 8/255)",
        paper_value=_C3,
        tolerance=0.0,
    ),
    Claim(
        claim_id="c4",
        location="Table 7, (W_inf, l_inf), CE bounds at 2/255 and 4/255",
        metric="fraction of the 18 network-budget cells with R^l <= R <= R^u",
        paper_value=_C4,
        tolerance=0.0,
    ),
    Claim(
        claim_id="c5a",
        location="Table 7, (W_inf, l_inf), CE bounds at 4/255",
        metric="mean over nine networks of R^u - R",
        paper_value=_C5A,
        tolerance=0.01,
    ),
    Claim(
        claim_id="c5b",
        location="Table 7, (W_inf, l_inf), CE bounds at 4/255",
        metric="mean over nine networks of R - R^l",
        paper_value=_C5B,
        tolerance=0.01,
    ),
    Claim(
        claim_id="c6",
        location="Section 6 ('Bounds R^l, R^u compute ca. 50 times faster')",
        metric="mean over nine networks of log10(PGD-50 time / bound time)",
        paper_value=math.log10(SPEEDUP),
        tolerance=0.5,
    ),
)
