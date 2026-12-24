# Fairness without demographics in repeated loss minimization

> Status. `partially reproduced`

## Reference

Tatsunori B. Hashimoto, Megha Srivastava, Hongseok Namkoong and Percy
Liang. Fairness without demographics in repeated loss minimization.
Proceedings of the 35th International Conference on Machine Learning
(ICML 2018), PMLR 80, pp. 1929-1938. arXiv:1806.08010.

Citation checked against the PMLR proceedings page and
arXiv:1806.08010v2 on 2026-12-22. The authors' code is the CodaLab
worksheet `0x17a501d37bbe49279b0c70ae10813f4c`, whose simulation bundle
`0x5745334dcafb41bf9122525152adb686` holds `toy_data.py` (Figures 1, 5
and 6) and `mean_estimate.py` (Figure 2). It has no license, so this
reproduction reimplements the experiments and does not copy the code.

## Claim

When users leave a service that serves them badly, ERM can shrink a
minority group round after round until the model ignores it, which the
paper calls disparity amplification. The paper proposes to minimize the
worst-case risk over a chi-square ball around the empirical distribution,
which bounds the risk of every group whose proportion is at least
$\alpha_{\min}$ without knowing the groups. Its Eq. (5) writes this risk
in dual form,

$$
\mathcal R_{\mathrm{dual}}(\theta; \eta)
= C \, \mathbb E_{\hat P}\big[(\ell(\theta; Z) - \eta)_+^2\big]^{1/2} + \eta,
\qquad C = \big(2 (1/\alpha_{\min} - 1)^2 + 1\big)^{1/2},
$$

minimized jointly over $\theta$ and $\eta$ (Duchi and Namkoong 2021).
Section 5.1 runs the dynamics on a synthetic two-group classification
task, and Section 4.2 shows the effect on a median estimate.

| Claim id | Statement |
| --- | --- |
| c1 | After 450 rounds of the dynamics, DRO keeps the minority accuracy higher than ERM does (Figure 5) |
| c2 | Trained on a sample with a 1% minority, DRO still reaches about 0.78 accuracy on the minority (Figure 6) |
| c3 | The optimal dual variable of Eq. (5) at $\alpha_{\min} = 0.2$ is $\eta = 0.95$ (Section 5.1) |
| c4 | With a 10% minority, the DRO median estimate is close to the fair value 0, while ERM returns about $-1$ (Section 4.2 and Figure 2) |

The paper prints no table. The values of c1 and c2 are read off Figures 5
and 6, c3 is stated in the text, and c4 is the fair value of Section 4.2.
The location, metric, paper value and tolerance of each claim are fixed
in `claims.py`, committed before the full run.

## Setup

| Item | Value |
| --- | --- |
| Data | Two groups centred at $(-1.5, 0)$ and $(1.5, 0)$ with deviation $\delta \sim N(0, I/4)$ and label $\mathrm{sign}(d_k^\top \delta)$, $d_k = (\mp 2/3, \sqrt 8 / 3)$, as in the authors' `toy_data.py` |
| Dynamics (c1, c3) | 10 replicates of 500 rounds. Each round draws a Poisson number of users with mean $\lambda_0 + \lambda_1$, fits a model and updates $\lambda_k \leftarrow \lambda_k \min(a_k / 0.85, 0.99) + 50$, where $a_k$ is the accuracy on a balanced held-out sample of 5000. $\lambda_k = 1000$ at round 0 |
| Model | Logistic regression on $(x_1, x_2)$ with an intercept. Full-batch ASGD from the same initialization every round, with $(w, b)$ divided by $\lVert w \rVert$ after each step, 2000 steps |
| Arms | `erm`, the mean loss, learning rate 0.01. `dro`, the chi-square worst case at the radius of Eq. (5), the claimed arm, learning rate 0.1. `fixed`, the authors' loss $\mathbb E[(\ell - 0.95)_+^2]$, learning rate 0.1 |
| Imbalance (c2) | 10000 training points with a minority of 1%, 5%, 7%, 10%, 15%, 20% and 50%, 5000 steps at learning rate 0.1, a balanced held-out sample of 1000, five seeds |
| Median (c4) | 1000 targets, 90% near $-1$ and 10% near $+1$, each with spread $N(0, 1/25)$. The estimate minimizes the risk of $\lvert \theta - Z \rvert$ on a grid of 4001 points over $[-2, 2]$, five seeds |
| Summary | Each arm's minority is the group with the lower mean proportion. Figure 5 shows running means over 50 rounds, with the median and the 10% and 90% quantiles over replicates |
| Optora components | `optora.ChiSquareAmbiguitySet` |
| Precision | float64, on CPU |
| Differences from the paper | See below |

Differences from the paper and from the authors' code:

- The text of Section 5.1 puts the second group at $(0, 1.5)$, writes
  $d_k$ as $(\mp 3/2, \sqrt 8 / 3)$ and uses $\nu(x) = 1 - x$ with
  $b_k = 1000$. We follow the code, which drew Figures 5 and 6 and agrees
  with Figure 1.
- The authors' code does not minimize Eq. (5). Figure 5 fixes
  $\eta = 0.95$ and minimizes $\mathbb E[(\ell - \eta)_+^2]$, the form of
  Eq. (6). The claimed `dro` arm minimizes the worst case over $\theta$
  with $\eta$ at its optimum, which Optora's `ChiSquareAmbiguitySet`
  computes exactly, and the `fixed` arm repeats the code.
- Optora's ball is $D_{\chi^2}(Q \| \hat P) = \sum_i (q_i - p_i)^2 / p_i
  \le r$, the definition of the paper, so its worst case equals
  $\sqrt{1 + r} \, \mathbb E[(\ell - \eta)_+^2]^{1/2} + \eta$ at the
  optimal $\eta$. The constant $C$ of Eq. (5) corresponds to
  $r = 2 (1/\alpha_{\min} - 1)^2$, which is 32 at $\alpha_{\min} = 0.2$.
  The paper and the code use three other radii for the same
  $\alpha_{\min}$: $(1/\alpha_{\min} - 1)^2 = 16$ in Proposition 2,
  $r = 6$ from the constant of the authors' `dual_robust_opt.py`, and
  the divergence $1/\alpha_{\min} - 1 = 4$ of a group of proportion
  $\alpha_{\min}$ with its own support. The c3 check refits round 0 at
  32, 6 and 4.
- The authors' `mean_estimate.py` sets $\alpha_{\min} = 0.3$ through a
  constant $C = \sqrt 2 (1/\alpha_{\min} - 1)$, while the caption of
  Figure 2 says 0.1. We use 0.1 at the radius of Eq. (5), 162, and also
  report the radius 9 of the divergence bound.
- Figure 5 shows the 10% and 90% quantiles over replicates, as the code
  computes them, although its caption says quartiles.
- Every draw comes from a seeded PyTorch generator instead of NumPy. The
  imbalance experiment draws its held-out sample with seed 1000003
  instead of seed 0, because seed 0 also draws a training sample and the
  two would share their normal draws.

## Run

```bash
python -m papers.hashimoto2018_fairness_without_demographics.run --config papers/hashimoto2018_fairness_without_demographics/configs/smoke.toml
python -m papers.hashimoto2018_fairness_without_demographics.run --config papers/hashimoto2018_fairness_without_demographics/configs/full.toml
```

## Result

See the results table in the root `README.md`, generated from
`results/hashimoto2018_fairness_without_demographics.<claim_id>.json`.

The figures under Findings are drawn by `python -m tools.figures` from
those records and from the curve record
`results/curves/hashimoto2018_fairness_without_demographics.json`.

## Findings

Full run on 2026-12-23 with Optora 0.5.1, float64, on the laptop CPU,
which took 4 hours 56 minutes. The complete table is in
`runs/hashimoto2018_fairness_without_demographics/full_table.md`.

| Claim | Paper | This run (mean, sample std) | Within tolerance |
| --- | --- | --- | --- |
| c1 | 0.135 | 0.247 (std 0.0038, 10 replicates) | no |
| c2 | 0.78 | 0.573 (std 0.024, 5 seeds) | no |
| c3 | 0.95 | 0.830 (std 0.015, 10 replicates) | no |
| c4 | 0 | -0.056 (std 0.027, 5 seeds) | yes |

One claim of four is within its tolerance. Claim c1 fails because the
effect is larger than in the paper, not smaller, and the other two
failures do not come from Optora's solver, as explained below.

### Disparity amplification (c1)

| Arm | Minority accuracy, rounds 450 to 499 (median, 10% to 90%) | Minority proportion | Median $\eta$ |
| --- | --- | --- | --- |
| ERM | 0.556 (0.552 to 0.564) | 0.031 | 0.741 |
| authors' loss, fixed $\eta = 0.95$ | 0.800 (0.797 to 0.801) | 0.491 | 0.834 |
| Optora chi-square DRO, Eq. (5) | 0.804 (0.803 to 0.805) | 0.503 | 0.828 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dynamics-dark.svg">
  <img alt="Minority accuracy and minority proportion over 500 rounds for ERM, the authors' fixed-eta loss and Optora's chi-square DRO. Both robust arms stay near 0.80 accuracy and a proportion of 0.5 throughout. Under ERM the minority shrinks to about 3% of the users and its accuracy falls to about 0.56, below the value of 0.665 read off Figure 5." src="figures/dynamics-light.svg">
</picture>

Lines are medians over the 10 replicates of a running mean over the next
50 rounds, and bands span the 10% to 90% quantiles. The crosses are the
values read off Figure 5 at round 450.

Claim c1 holds in its direction and lies outside its tolerance because
the gap is larger than in the paper. Optora's DRO arm keeps the minority
accuracy at 0.804, which matches the 0.80 of Figure 5, and keeps the two
groups at equal size. The authors' fixed-$\eta$ loss gives the same
dynamics. Under ERM the minority shrinks to 3.1% of the users and its
accuracy falls to 0.556, where Figure 5 shows about 0.665. The gap is
0.247 against 0.135, with a tolerance of 0.0675.

The low ERM accuracy fits the size of the group. In the static experiment
below, ERM reaches 0.537 on a 1% minority and 0.563 on a 5% minority, so
a group of 3% falls in that range, and an accuracy of 0.665 corresponds
to a minority between 10% and 15%. Our ERM dynamics therefore lose more
of the minority than the run behind Figure 5. The setup follows the
authors' code, and we have not found the difference.

### Imbalance (c2)

| Minority proportion | ERM, minority / majority | fixed $\eta$, minority / majority | DRO, minority / majority |
| --- | --- | --- | --- |
| 0.01 | 0.537 / 0.874 | 0.623 / 0.878 | 0.573 / 0.898 |
| 0.05 | 0.563 / 0.862 | 0.732 / 0.860 | 0.703 / 0.864 |
| 0.07 | 0.581 / 0.858 | 0.750 / 0.856 | 0.726 / 0.861 |
| 0.1 | 0.619 / 0.864 | 0.757 / 0.854 | 0.751 / 0.858 |
| 0.15 | 0.659 / 0.863 | 0.760 / 0.850 | 0.755 / 0.854 |
| 0.2 | 0.696 / 0.858 | 0.769 / 0.847 | 0.767 / 0.849 |
| 0.5 | 0.812 / 0.832 | 0.807 / 0.832 | 0.811 / 0.832 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/imbalance-dark.svg">
  <img alt="Held-out accuracy of the minority and the majority against the minority proportion for the three arms, on a log axis. At a 1% minority the DRO arm reaches 0.57 on the minority, well below the paper value of 0.78 and its tolerance. Both robust arms improve on ERM at every proportion below one half and stay below 0.78 there." src="figures/imbalance-light.svg">
</picture>

Each value is the mean over five seeds, solid lines for the minority and
dotted lines for the majority.

Claim c2 does not reproduce. With a 1% minority, Optora's DRO arm reaches
0.573 on the minority, against about 0.78 in Figure 6 and a tolerance of
0.05. The fixed-$\eta$ arm, which trains the loss of the authors' code
with their learning rate and number of steps, reaches 0.623, so the gap
does not come from the exact worst case. Neither robust arm reaches 0.78
at any minority below one half. Figure 6 also shows about
0.97 on the majority under ERM and 0.81 under DRO at 1%, while our three
arms all stay between 0.874 and 0.898 there.

A 1% group lies far below $\alpha_{\min} = 0.2$, the smallest proportion
whose risk the chi-square ball of Eq. (5) bounds, so the method gives no
guarantee at that size. DRO still improves on ERM, by 0.036 at a 1%
minority and by 0.140 at a 5% minority.

### Dual variable (c3)

| Radius convention | Radius | Round-0 $\eta$ (mean, min to max) |
| --- | --- | --- |
| Eq. (5) | 32 | 0.830 (0.812 to 0.853) |
| authors' code | 6 | 0.661 (0.652 to 0.671) |
| $1/\alpha_{\min} - 1$ | 4 | 0.617 (0.610 to 0.623) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dual-dark.svg">
  <img alt="The minimizing eta of Eq. (5) over 500 rounds for the DRO arm and the fixed-eta arm, both near 0.83 throughout and below the band from 0.85 to 1.05 around the paper's 0.95. Markers at round 0 show the DRO fits under three radius conventions, near 0.83, 0.66 and 0.62." src="figures/dual-light.svg">
</picture>

Lines are medians over replicates of the minimizing $\eta$ at each fitted
model, with the 10% to 90% band. The shaded band is $\eta = 0.95$ with the
tolerance of c3.

Claim c3 is outside its tolerance. At round 0 the $\eta$ that minimizes
Eq. (5) at $\alpha_{\min} = 0.2$ is 0.830 on average over the 10
replicates, below the band from 0.85 to 1.05. The minimizing $\eta$ grows
with the radius, from 0.617 at radius 4 and 0.661 at the radius of the
authors' code to 0.830 at the radius 32 of Eq. (5), the largest of the
conventions. It stays near 0.83 over all 500 rounds, for the DRO models
and also for the models trained with the fixed $\eta = 0.95$. So on this
task 0.95 is not the optimal dual variable of Eq. (5) under any of the
radii that the paper or the code uses, and the paper does not say how it
was obtained. This agrees with the imbalance results, where the fixed
$\eta = 0.95$ helps the minority more than the radius of Eq. (5) does.

Each $\eta$ comes from a bisection in `model.py`. In the tests, the dual
value at the bisected $\eta$ equals Optora's chi-square worst case to
$10^{-12}$ at radii 0.5, 4 and 32.

### Median estimation (c4)

| Estimator | Radius | Estimate (mean, std) | Majority risk | Minority risk |
| --- | --- | --- | --- | --- |
| ERM | 0 | -0.973 (0.012) | 0.161 | 1.977 |
| Eq. (5), $\alpha_{\min} = 0.1$ | 162 | -0.056 (0.027) | 0.945 | 1.060 |
| $1/\alpha_{\min} - 1$ | 9 | -0.139 (0.027) | 0.862 | 1.144 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/median-dark.svg">
  <img alt="Risk of the median estimate divided by its minimum, for ERM and for DRO at two radii, against the estimate. ERM is minimized near -1, next to the majority. Both DRO risks are minimized close to 0, inside the tolerance band of the fair value." src="figures/median-light.svg">
</picture>

Each curve is the mean over five seeds, divided by its minimum. Dashed
lines mark the mean estimates and the shaded interval is the fair value 0
with the tolerance of c4.

Claim c4 reproduces. With a 10% minority the ERM estimate is -0.973,
next to the majority, while DRO at the radius of Eq. (5) returns -0.056,
close to the fair value 0, and brings the two group risks to 0.945 and
1.060. The smaller radius 9 gives -0.139.

Optora. The run needed no change to Optora and found no defect or gap in
its documentation. `ChiSquareAmbiguitySet` served as the training
objective of a model refitted 500 times in each of 10 replicates, and as
the exact evaluation of Eq. (5) for every fitted model.
