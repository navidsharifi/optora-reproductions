# Wasserstein distributional robustness of neural networks

> Status. `in progress`

## Reference

Xingjian Bai, Guangyi He, Yifan Jiang and Jan Obłój. Wasserstein
distributional robustness of neural networks. Advances in Neural
Information Processing Systems 36 (NeurIPS 2023). arXiv:2306.09844.

Citation checked on 2026-11-29 against the accepted manuscript in the
Oxford Research Archive (`uuid:59fa653c-c90b-40dc-8c3e-1c4f0ceb5ab4`),
which carries the NeurIPS 2023 footer and links the proceedings entry. Its
tables agree with arXiv v1 in every value used here. Section, table and
equation numbers follow this camera-ready version, which moves the full
tables to Appendix H. The authors' code is at
https://github.com/JanObloj/W-DRO-Adversarial-Methods (commit 1cf1c4c).

## Claim

Let $J(x, y)$ be the loss of a classifier on an image $x$ with label $y$,
and $P$ the test distribution. The paper replaces the usual pointwise
threat model, where each image moves within its own $\ell_r$ ball, by a
$p$-Wasserstein ball of radius $\delta$ around $P$ with the ground cost
$\lVert x - x' \rVert_r$ and the labels held fixed. For $p = \infty$ this is
the pointwise attack, and for $p = 2$ the adversary may move some images
far and others not at all, as long as the root-mean-square move stays
below $\delta$. With $q$ and $s$ the conjugates of $p$ and $r$, Theorem 4.1
gives the first-order expansion of the worst-case loss,

$$
V(\delta) = \sup_{Q:\, \mathcal W_p(Q, P) \le \delta} \mathbb E_Q J
= V(0) + \delta \Upsilon + o(\delta), \qquad
\Upsilon = \big(\mathbb E_P \lVert \nabla_x J \rVert_s^q\big)^{1/q},
$$

and the first-order optimal move. Iterating that move with a projection
back onto the ball gives the attack W-PGD (Eq. 11), which reduces to FGSM
and PGD for $p = r = \infty$. Section 5 turns the same expansion into
bounds on the ratio $R = A_\delta / A$ of adversarial to clean accuracy.
The upper bound $R^u$ (Eq. 12) is the accuracy after one first-order step,
and the lower bound $R^l$ (Eqs. 13 and 14) needs only the clean losses,
$\Upsilon$ and the loss after that step, so both cost about one gradient
pass. Section 6 tests the attack and the bounds on RobustBench networks
for CIFAR-10.

| Claim id | Statement |
| --- | --- |
| c1 | At the budget 4/255 the distributional attack $(W_2, \ell_\infty)$ costs the nine networks 9.20 more accuracy points on average than the pointwise attack $(W_\infty, \ell_\infty)$ (Table 4, Section 6) |
| c2 | Under $(W_2, \ell_\infty)$ at 8/255, W-PGD with the ReDLR loss leaves a mean accuracy of 42.77% (Table 4) |
| c3 | At $(W_2, \ell_\infty, 8/255)$ the ReDLR loss gives the strongest W-PGD attack and DLR the weakest, $A_{\mathrm{ReDLR}} < A_{\mathrm{CE}} < A_{\mathrm{DLR}}$ (Table 1, 45.46%, 61.32% and 79.00% over 60 networks) |
| c4 | Under $(W_\infty, \ell_\infty)$ the bounds bracket the ratio, $R^l \le R \le R^u$, for every network at 2/255 and 4/255 (Table 7) |
| c5a | At 4/255 the upper bound exceeds $R$ by 0.0263 on average (Table 7) |
| c5b | At 4/255 the lower bound lies 0.0400 below $R$ on average (Table 7) |
| c6 | The bounds compute about 50 times faster than a PGD-50 attack (Section 6) |

The paper prints per-network values only in Appendix H. We reproduce the
nine $\ell_\infty$ networks of the ResNet-18 class that appear in Tables 4,
7 and 8, the only ones that fit a 6 GB GPU, and every paper value is the
mean of their rows. The rows are transcribed in `paper_values.py` and the
claim values in `claims.py` are computed from them. The test set and the
networks are the paper's own, so each comparison is paired. The
tolerances were fixed before any attack ran. They allow for the drift
between our software and the authors' (a few tenths of a point), for the
unstated combination of the two pointwise losses (up to about one point,
c1 and c5), and for unknown hardware (a factor of about 3, c6). c3 and c4
are exact. c3 asks for the ordering only, since Table 1 averages 60
networks and the size of the gaps need not carry over to our nine.

## Setup

| Item | Value |
| --- | --- |
| Optora components | None in the experiment. The attack needs a constrained Wasserstein ball over a continuous input space, which Optora 0.4.0 does not have. It is written as `prototypes.continuous_wasserstein` (`steepest_ascent`, `project_ball`, `first_order_sensitivity`) next to the penalized `transport_map` that the Sinha et al. reproduction needed, for one later Optora issue. The tests check it against a verbatim port of the authors' `adv_dir` and `proj` |
| Data | The CIFAR-10 test set, 10,000 images, read through `torchvision.datasets.CIFAR10` (MD5 checked) and scaled to $[0, 1]$ as the authors' `ToTensor` does, without normalization |
| Networks | For $\ell_\infty$ (Tables 4, 7, 8) Addepalli2021Towards_RN18, Addepalli2022Efficient_RN18, Andriushchenko2020Understanding, Gowal2021Improving_R18_ddpm_100m, Rade2021Helper_R18_ddpm, Rade2021Helper_R18_extra, Rebuffi2021Fixing_R18_ddpm, Sehwag2021Proxy_R18, Wong2020Fast. For $\ell_2$ (Tables 3, 5, 6, reported without a claim) Rade2021Helper_R18_ddpm, Rebuffi2021Fixing_R18_cutmix_ddpm, Sehwag2021Proxy_R18. All from the RobustBench model zoo at commit 78fcc9e, 11.2 to 12.6 M parameters, in eval mode |
| Budgets | $\delta = \mathrm{dt}/510$ for $\ell_\infty$ and $\mathrm{dt}/32$ for $\ell_2$, as in the authors' `main.py` |
| W-PGD | 50 steps of size $1.875\,\delta / 50$ from the clean images, no random start, the projection and a clip to $[0, 1]$ after each step, and the accuracy taken as the minimum over the 50 iterates, all as in the authors' `attacker.py`. For $p = 2$ the direction and the projection act on the whole test set at once |
| W-FGSM and bounds | One step of size $\delta$. Its end point is $Q_\delta$, and with the clean losses, the mean clean loss of the misclassified images $W(0)$ and $\Upsilon$ it gives $R^u = Q_\delta(S)/A$ and $R^l = \min\{\tilde R^l, \bar R^l\}$ (Eqs. 12 to 14) |
| References | For $(W_\infty, \ell_r)$ at the two small budgets, PGD-50 with CE and with DLR, an image counting as robust only if it survives both. For $(W_2, \ell_r)$, W-PGD-50 with ReDLR |
| Uncertainty | 95% percentile intervals from 2,000 bootstrap resamples of the test images, the same resamples for every statistic, so the intervals are paired across networks and claims. The selected iterate of each attack is held fixed in a resample. Two attacks of Wong2020Fast, $(W_\infty, \ell_\infty)$ with CE and $(W_2, \ell_\infty)$ with ReDLR at 4/255, run twice to measure the run-to-run spread of the GPU |
| Seeds | The attacks draw no random numbers. Seed 42 of the authors' `main.py` seeds the bootstrap |
| Precision | float32, with TensorFloat-32 in the cuDNN convolutions (PyTorch's default) and nondeterministic cuDNN kernels, whose effect the repeated network measures |
| Hardware | RTX 3050 Laptop 6 GB |

Choices recorded before any full run.

- The step size and the number of steps of W-PGD are in the code only.
  The paper leaves out the ratio 1.875.
- Appendix F calls the pointwise reference "a combination PGD-50 attack
  based on CE, DLR losses" without saying how the two combine. We take the
  standard ensemble reading of AutoAttack (Croce and Hein, 2020), an image
  counting as robust only if both attacks fail on it, and report the lower
  of the two single-loss accuracies next to it.
- For $(W_\infty, \ell_2)$ the authors' `proj` rescales every move to
  length $\delta$, also a move that is shorter. It is a map onto the
  sphere, not a projection onto the ball, and the first step of W-PGD
  already jumps to the sphere. We keep it for the $\ell_2$ networks so
  that they compare with the paper, while the prototype's `project_ball`
  is the Euclidean projection. No claim depends on this case.
- For $(W_2, \ell_\infty)$ the authors' `proj` shrinks the $\ell_\infty$
  radius of every move by one common factor. It reaches the boundary of
  the ball but is not the Euclidean projection onto it. The prototype
  keeps this operator and its docstring says so.
- The authors evaluate each iterate in a pass of its own. Here the forward
  pass that differentiates an iterate also records its predictions and
  losses, which are the same numbers, and the images run in batches of 250
  instead of 32. The networks run in eval mode, so the batch size changes
  only the rounding. A test checks that the attacks agree step by step
  with a port of the authors' `Attacker`. Saving the separate evaluation
  makes our PGD-50 about a quarter cheaper than the authors' loop, since a
  forward pass costs about a third of a forward and backward pass. That
  lowers the ratio of c6 by about 0.1 in $\log_{10}$, well inside its
  tolerance, and the report states it next to the result.
- The paper's own numbers disagree in two places. The arXiv text of
  Figure 3 says the $W_2$ reference uses DLR, which the camera-ready
  corrects to ReDLR. For Rebuffi2021Fixing_R18_ddpm at 4/255, Table 7
  gives $R = 0.8584$ while Table 4 implies $71.68/83.53 = 0.8581$. The
  third budget of Table 3 is printed as 1/8 and is 1/2.
- The text calls the bounds "ca. 50 times faster" than PGD-50 in Section 6
  and "orders of magnitude faster" than AutoAttack in Table 2. c6 tests
  the first statement. AutoAttack, the WideResNets and the CIFAR-100 and
  ImageNet results of Appendix F are out of scope, as are the
  out-of-sample results of Section 5, which the paper leaves to future
  work.
- A pilot on 2026-11-29 checked the setup without attacking the test
  set. Eleven networks reproduce the clean accuracy of Table 4 or Table 3
  exactly and Andriushchenko2020Understanding differs by one image (79.84%
  against 79.85%), inside the 0.05-point gate. On random images a W-PGD
  step over 10,000 images takes about 8 s for the ResNet-18 and
  PreActResNet-18 networks and 13 s for the DM-PreActResNet-18 networks.
  Batches of 500 overflow the 6 GB of the GPU for the latter and run 3.7
  times slower, so the run uses 250. Channels-last memory and cuDNN
  autotuning changed the time by less than 4%, so the run keeps PyTorch's
  defaults. The full run takes about 18 hours.

## Run

```bash
python -m papers.bai2023_wasserstein_robustness.run --config papers/bai2023_wasserstein_robustness/configs/smoke.toml
python -m papers.bai2023_wasserstein_robustness.run --config papers/bai2023_wasserstein_robustness/configs/full.toml
```

The full run needs the `adversarial` extra. It saves every finished
network under `runs/bai2023_wasserstein_robustness/full/`, and the same
command with `--resume` continues at the first missing network. Before
any attack it checks that the clean accuracy of each network is within
0.05 points (5 images) of Table 4 or Table 3, and stops otherwise.

## Result

See the results table in the root `README.md`, generated from
`results/bai2023_wasserstein_robustness.<claim_id>.json`.

## Findings

Not run yet.
