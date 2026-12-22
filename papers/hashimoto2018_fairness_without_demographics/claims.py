"""Claims reproduced from Hashimoto, Srivastava, Namkoong and Liang (ICML 2018).

Pre-registered before any full run. The paper values and tolerances below
are the acceptance criteria approved in plan step 2c on 2026-12-22.

The paper prints no table, so the values of c1 and c2 are read off Figures
5 and 6, which the authors' `toy_data.py` drew. The value of c3 is stated
in Section 5.1 and that of c4 in Section 4.2. Every claim is judged on the
DRO model that minimizes the chi-square worst case of Eq. (5), computed by
Optora's `ChiSquareAmbiguitySet`.

- c1. Figure 5 shows the median over 10 replicates of the minority
  accuracy, as a running mean over 50 rounds. At round 450 it is about
  0.80 under DRO and 0.665 under ERM. The tolerance is half the gap.
- c2. Figure 6 shows a DRO minority accuracy of about 0.78 at a 1%
  minority, and the text says at least 75%. The tolerance covers both.
- c3. Section 5.1 calls eta = 0.95 the optimal dual solution for
  alpha_min = 0.2. The tolerance is about a tenth of it.
- c4. Section 4.2 says DRO returns an estimate close to the fair value 0,
  while ERM returns about -1. The tolerance is half of that distance.
"""

from optora_reproductions.results import Claim

ERM_MINORITY_ACCURACY = 0.665
DRO_MINORITY_ACCURACY = 0.80

CLAIMS: tuple[Claim, ...] = (
    Claim(
        claim_id="c1",
        location="Section 5.1 and Figure 5",
        metric="minority accuracy at round 450, DRO minus ERM",
        paper_value=DRO_MINORITY_ACCURACY - ERM_MINORITY_ACCURACY,
        tolerance=0.5 * (DRO_MINORITY_ACCURACY - ERM_MINORITY_ACCURACY),
    ),
    Claim(
        claim_id="c2",
        location="Section 5.1 and Figure 6",
        metric="DRO minority accuracy with a 1% minority",
        paper_value=0.78,
        tolerance=0.05,
    ),
    Claim(
        claim_id="c3",
        location="Section 5.1, Eq. (5)",
        metric="optimal dual variable eta of Eq. (5) at alpha_min = 0.2, round 0",
        paper_value=0.95,
        tolerance=0.1,
    ),
    Claim(
        claim_id="c4",
        location="Section 4.2 and Figure 2",
        metric="DRO median estimate with a 10% minority (fair value 0)",
        paper_value=0.0,
        tolerance=0.25,
    ),
)
