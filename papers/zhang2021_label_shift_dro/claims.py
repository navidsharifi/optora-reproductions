"""Claims reproduced from Zhang, Menon, Veit, Bhojanapalli, Kumar and Sra (ICLR 2021).

Pre-registered before any full run. The paper values and tolerances below
are the acceptance criteria approved in plan step 2c on 2026-12-24.

The paper prints no table of results. The values of c1 to c5 are read off
Figure 9 (CIFAR-100, error of each method minus that of ERM, in percentage
points) at 600 dpi, and c6 is printed in Appendix D. For every model the
error under a label shift of size tau is the largest error over the label
distributions within KL divergence tau of the label distribution of the
split, computed by Optora's `KLAmbiguitySet`. At tau = 5, above
log(100) = 4.6, it is the error of the worst class.

- c1. AdvShift with radius 0.1 lowers the validation error at tau = 2 by
  about 8.5 points. The worst case at tau = 2 averages over a few dozen
  classes, so 3 points covers the spread of three seeds.
- c2. The same at tau = 5, about 10.6 points. The error of a single class
  over 100 test images has a binomial standard error of about 4.6 points,
  so the tolerance is 4.
- c3. On the training set at tau = 5 the reduction is about 22.3 points.
  The tolerance of 5 allows for a network whose fit to the training set
  differs from the paper's.
- c4. Appendix C.3 says that Agnostic "eventually matches the performance
  of AdvShift with a large adversarial radius". At tau = 5 Agnostic with
  step size 0.1 and AdvShift with radius 0.3 both reach about -10.4, so the
  difference is 0, with the tolerance of a difference of two worst classes.
- c5. Section 4.2 says that smaller radii give smaller improvements. At
  tau = 5 AdvShift reaches -10.6 with radius 0.1 and -7.2 with radius
  0.01, a difference of -3.4.
- c6. Appendix D maximizes the expected loss of the losses (1, 2, 4) over
  the KL ball of radius 0.01 around the uniform distribution and reports
  the solution (0.283, 0.322, 0.395), whose log-ratio
  (log p_a - log p_c) / (log p_b - log p_c) is 1.64 rather than the 1.5 of
  a Gibbs distribution. The tolerance is the rounding of the printed value.
"""

from optora_reproductions.results import Claim

APPENDIX_D_LOSSES = (1.0, 2.0, 4.0)
APPENDIX_D_RADIUS = 0.01
APPENDIX_D_SOLUTION = (0.283, 0.322, 0.395)
"""Solution that Appendix D reports for the KL-constrained maximization."""

C1_TAU = 2.0
WORST_CLASS_TAU = 5.0
"""KL threshold of c2 to c5, above log(100), so the error of the worst class."""

CLAIMS: tuple[Claim, ...] = (
    Claim(
        claim_id="c1",
        location="Section 4.2 and Figure 9(b)",
        metric="validation error at tau = 2, AdvShift r = 0.1 minus ERM (points)",
        paper_value=-8.5,
        tolerance=3.0,
    ),
    Claim(
        claim_id="c2",
        location="Section 4.2 and Figure 9(b)",
        metric="validation error at tau = 5, AdvShift r = 0.1 minus ERM (points)",
        paper_value=-10.6,
        tolerance=4.0,
    ),
    Claim(
        claim_id="c3",
        location="Section 4.2 and Figure 9(a)",
        metric="training error at tau = 5, AdvShift r = 0.1 minus ERM (points)",
        paper_value=-22.3,
        tolerance=5.0,
    ),
    Claim(
        claim_id="c4",
        location="Appendix C.3 and Figure 9(b)",
        metric="validation error at tau = 5, Agnostic 0.1 minus AdvShift r = 0.3",
        paper_value=0.0,
        tolerance=3.0,
    ),
    Claim(
        claim_id="c5",
        location="Section 4.2 and Figure 9(b)",
        metric="validation error at tau = 5, AdvShift r = 0.1 minus r = 0.01",
        paper_value=-3.4,
        tolerance=3.0,
    ),
    Claim(
        claim_id="c6",
        location="Appendix D",
        metric="log-ratio of the KL-constrained maximizer of the losses (1, 2, 4)",
        paper_value=1.64,
        tolerance=0.01,
    ),
)
