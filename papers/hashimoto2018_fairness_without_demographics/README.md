# Fairness without demographics in repeated loss minimization

> Status. `in progress`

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

Pending the full run.
