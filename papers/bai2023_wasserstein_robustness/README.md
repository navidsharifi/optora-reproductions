# Wasserstein distributional robustness of neural networks

> Status. `reproduced`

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
| Optora components | `optora.dro.steepest_ascent` for the direction of Eq. (11), `optora.dro.project_ball` for the projection under $(W_\infty, \ell_\infty)$ and $(W_2, \ell_2)$, and `transport_cost` and `wasserstein_distance` for the costs, all added in Optora 0.5.0 ([optora#130](https://github.com/navidsharifi/optora/issues/130)). Under $(W_\infty, \ell_2)$ and $(W_2, \ell_\infty)$ the attack keeps the authors' own `proj`. The first full run used the prototype these functions came from, `prototypes.continuous_wasserstein`, with Optora 0.4.0, and the rerun below uses the released functions with Optora 0.5.1. The tests check the attack against a port of the authors' `adv_dir` and `proj` |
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

The figures under Findings are drawn by `python -m tools.figures` from
those records and from the curve record
`results/curves/bai2023_wasserstein_robustness.json`.

## Findings

Full run on 2026-11-30 and 2026-12-01 on the RTX 3050, with the settings
above and Optora 0.4.0 installed. The twelve networks took about 16
hours. A rerun with Optora 0.5.1, split over three sessions from
2026-12-17 to 2026-12-21 with `--resume`, took 15.9 hours and gives the
values below. Every statistic of every network, with its 95% interval and
the paper value, is in `runs/bai2023_wasserstein_robustness/full_table.md`.

| Claim | Paper | This run (95% interval) | Within tolerance |
| --- | --- | --- | --- |
| c1 | 9.20 | 9.02 [8.69, 9.37] | yes |
| c2 | 42.77 | 43.38 [42.54, 44.23] | yes |
| c3 | 1 | 1 [1, 1] | yes |
| c4 | 1 | 1 [1, 1] | yes |
| c5a | 0.0263 | 0.0265 [0.0251, 0.0281] | yes |
| c5b | 0.0400 | 0.0399 [0.0351, 0.0449] | yes |
| c6 | 1.70 | 1.52 | yes |

All seven records reproduce, in both runs. Between the two runs every
clean accuracy and every $W_\infty$ attack on the nine $\ell_\infty$
networks is identical, and the bounds move by at most 0.0002. The $W_2$
attacks with the ReDLR and CE losses move by at most 5 of the 10,000
images, since the run does not fix the cuDNN algorithms. With the DLR
loss at 8/255 they move by up to 83 images (Addepalli2022Efficient_RN18,
81.13% to 80.30%), because the DLR accuracy of that attack is still
falling at the last of the 50 steps. No claim uses that attack alone, and
c1 and c2 move by less than 0.004 points.

Since the test images and the networks are
the paper's own, most numbers can also be checked one at a time. Every
clean accuracy agrees with Tables 3 and 4 to within one image. The
pointwise accuracies under $(W_\infty, \ell_\infty)$ and
$(W_\infty, \ell_2)$ differ from the paper by at most 0.67 points
(Wong2020Fast at 4/255), and the bounds $R^u$ and $R^l$ of Tables 5 and 7
by at most 0.0003. For each of these numbers the paper value lies inside
our 95% interval.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/accuracy_drop-dark.svg">
  <img alt="Accuracy of the nine networks under the distributional attack against their accuracy under the pointwise attack, at 2/255 and 4/255, ours and the paper's. Every point lies below the diagonal and ours sit on the paper's." src="figures/accuracy_drop-light.svg">
</picture>

The figure follows the left panel of Figure 2 of the paper. Every network
lies below the diagonal at both budgets, so the $W_2$ adversary always
finds accuracy that the pointwise one cannot remove. At 4/255 the mean
gap is 9.02 points against 9.20 (c1). If the pointwise reference is read
as the lower of the CE and DLR accuracies instead of their per-image
combination, the gap becomes 9.42, so the combination that the paper
leaves unstated moves c1 by 0.39 points.

The $W_2$ accuracies agree with Table 4 to 0.03 points on average at
2/255 and to 0.17 at 4/255, but at 8/255 ours are 0.61 points higher on
average (c2) and up to 1.12 points for Rade2021Helper_R18_extra, outside
our interval for two networks. We found no algorithmic difference. The
attack agrees step by step with a port of the authors' `Attacker`, and a
repeated run changes at most one image. The gap growing with the radius
is consistent with rounding, since the joint $W_2$ projection couples all
10,000 images through one common factor in each of the 50 steps, but
without the authors' hardware we cannot test this.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/losses-dark.svg">
  <img alt="Mean accuracy of the nine networks under W-PGD with the CE, DLR and ReDLR losses at 8/255, ours next to the means of Table 1. ReDLR is lowest and DLR highest in both." src="figures/losses-light.svg">
</picture>

ReDLR gives the strongest attack and DLR the weakest (c3), with mean
accuracies of 43.38%, 60.18% and 80.12% for ReDLR, CE and DLR against
45.46%, 61.32% and 79.00% over the 60 networks of Table 1. The gap
between CE and ReDLR is 16.80 points against 15.86.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/bounds-dark.svg">
  <img alt="Upper and lower bounds against the ratio R for the nine networks under the pointwise threat model at 2/255 and 4/255, ours and the paper's. Upper bounds lie above the diagonal and lower bounds below it, ours on the paper's." src="figures/bounds-light.svg">
</picture>

The figure follows the top row of Figure 3 of the paper. The bounds
bracket $R$ in all 18 cells of c4, with the smallest margin 0.0063 for
Gowal2021Improving_R18_ddpm_100m at 2/255, and at 4/255 they lie 0.0265
above and 0.0399 below $R$ on average (c5a, c5b). Our bounds also bracket
$R$ in the 30 cells without a claim, the $\ell_2$ networks of Tables 5
and 6 and the $W_2$ cells of Table 8. The smallest margin there is 0.0015,
for Rade2021Helper_R18_ddpm under $(W_\infty, \ell_2)$ at 1/8.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/w2_ratio-dark.svg">
  <img alt="Mean ratio R under the W_2 threat models against the radius on a base-2 logarithmic axis, ours as a line and the paper's as markers. The paper's accuracy tables lie on our line, while its bound tables lie one radius step to the right of it." src="figures/w2_ratio-light.svg">
</picture>

Tables 6 and 8, which give the $W_2$ bounds at the two smallest radii,
disagree with the rest of the paper. For all twelve networks their $R$
and $R^u$ at the stated radius equal ours at half that radius, to within
0.0004. In the figure this puts the paper's two left points one step to
the right of our line, while the radii of Tables 3 and 4 agree with ours.
This is what one would see if the attacks behind the two bound tables ran
at half the stated radius. The paper's $R^l$ in the same tables matches
ours at neither radius under the readings we tried ($\Upsilon$ from the
ReDLR or the CE loss, with $q = 1$ or $q = 2$), and the code that computes
the bounds is not in the authors' repository, so we leave it open. No
claim depends on these tables.

The bounds took 9.4 to 9.6 s for the ResNet-18 and PreActResNet-18
networks and 15.0 s for the four DM-PreActResNet-18 networks, and a PGD-50
attack took 326 to 545 s, a speedup between 34.7 and 36.2. Two networks
are the exception. Gowal2021Improving_R18_ddpm_100m and
Sehwag2021Proxy_R18 were the first networks of the second and third
session, and their median bound times are 20.1 s and 12.2 s, with
speedups of 27.2 and 27.4. All five timed repeats of Gowal2021 and the
last three of Sehwag2021 are slow, and so is the first PGD-50 attack of
Gowal2021 (585 s against 545 s), so the machine itself was slower for the
first minutes of these sessions. This lowers c6 to $10^{1.52}$ on
average. Over the other seven networks the mean is 1.549, against 1.550
for the same seven networks in the first run, which gave 1.55 over all
nine. As stated before the run, our PGD-50 records each iterate in
the pass that differentiates it and is about a quarter cheaper than the
authors' loop. With a separate evaluation pass the ratio would rise by
about $\log_{10}(4/3) = 0.12$ to 1.65, against the paper's "ca. 50 times".

The two attacks of Wong2020Fast that ran twice changed by at most one
image (0.01 points), so the nondeterministic cuDNN kernels move no claim.
A W-PGD step took 6.6 s and 10.9 s for the two network classes, below
the 8 s and 13 s of the pilot, and the run took about 16 hours against
the 18 estimated.

Optora. The first full run used no Optora component, because Optora 0.4.0
had no constrained Wasserstein adversary over a continuous input space. The
prototype `prototypes.continuous_wasserstein` ran unchanged in all 128
W-PGD attacks and 48 bound computations. The paper needs three batched
operations that keep every value on the device, the steepest ascent
direction of Eq. (11) for $p, r \in \{2, \infty\}$, the projection onto
the ball (per example for $p = \infty$, joint for $p = 2$) and the
first-order sensitivity $\Upsilon$. They were proposed in
[optora#130](https://github.com/navidsharifi/optora/issues/130) and
added to Optora 0.5.0, which computes the exact Euclidean projection for
every threat model. The authors' map for $(W_2, \ell_\infty)$ reaches the
boundary of the ball but is not that projection, so the attack keeps it,
as it keeps their map for $(W_\infty, \ell_2)$, and takes everything else
from Optora.

One more difference is numerical. The authors' `adv_dir` adds $10^{-8}$
to every gradient norm before it divides, while `steepest_ascent` divides
by the exact norm, as Eq. (11) does. The two directions differ only for
images whose gradient norm is close to $10^{-8}$. We ran the four
pointwise $\ell_2$ attacks on Sehwag2021Proxy_R18 with both directions
back to back. The accuracy at the best step moved by at most two of the
10,000 images, which is as much as the same code moves between two runs
on this GPU, since the run does not fix the cuDNN algorithms. Every claim
rests on accuracies and bounds, so the recorded results stand. The rerun
with Optora 0.5.1 confirms the move, with every claim in tolerance and
every difference to the prototype run within the run-to-run variation
described above.
