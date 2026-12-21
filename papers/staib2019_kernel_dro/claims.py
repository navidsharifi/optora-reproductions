"""Claims reproduced from Staib and Jegelka (NeurIPS 2019), Sections 5 and 6.

Pre-registered before any full run. The paper values and tolerances below
are the acceptance criteria approved in plan step 2c on 2026-12-21.

The paper values of c1 and c2 are the best mean population RMSE printed by
the authors' notebooks, which drew Figure 1. Each tolerance is half the
paper value. Claims c3 and c4 are identities, so their paper value is 0
and their tolerance is 100 times the float64 accuracy that Optora documents
for `MMDAmbiguitySet`, about `tol = 1e-10` times the loss spread.
"""

from optora_reproductions.results import Claim

EASY_BEST_NORM = 0.02294265699986862
EASY_BEST_PRODUCT = 0.01926243231105392
HARD_BEST_NORM = 0.3234443821941659
HARD_BEST_PRODUCT = 0.3075278492603594

CLAIMS: tuple[Claim, ...] = (
    Claim(
        claim_id="c1",
        location="Section 6 and Figure 1, left (easy regime)",
        metric="best mean population RMSE with ||f||^2 minus with ||f^2||^2",
        paper_value=EASY_BEST_NORM - EASY_BEST_PRODUCT,
        tolerance=0.5 * (EASY_BEST_NORM - EASY_BEST_PRODUCT),
    ),
    Claim(
        claim_id="c2",
        location="Section 6 and Figure 1, right (hard regime)",
        metric="best mean population RMSE with ||f||^2 minus with ||f^2||^2",
        paper_value=HARD_BEST_NORM - HARD_BEST_PRODUCT,
        tolerance=0.5 * (HARD_BEST_NORM - HARD_BEST_PRODUCT),
    ),
    Claim(
        claim_id="c3",
        location="Lemma 5.1, Eq. (25)",
        metric="max error of the MMD worst case vs the closed form, per loss spread",
        paper_value=0.0,
        tolerance=1e-8,
    ),
    Claim(
        claim_id="c4",
        location="Lemma 5.2 and Eq. (26), K = aI + b11^T",
        metric="max error of the MMD worst case vs mean + eps sqrt(n Var / a)",
        paper_value=0.0,
        tolerance=1e-8,
    ),
)
