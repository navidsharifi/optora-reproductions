# Coping with label shift via distributionally robust optimisation

> Status. `in progress`

## Reference

Jingzhao Zhang, Aditya Krishna Menon, Andreas Veit, Srinadh Bhojanapalli,
Sanjiv Kumar and Suvrit Sra. Coping with label shift via distributionally
robust optimisation. International Conference on Learning Representations
(ICLR 2021). arXiv:2010.12230.

Citation checked in plan step 2b and again against arXiv:2010.12230v3
(17 August 2021, "Published as a conference paper at ICLR 2021") on
2026-12-24. Section, equation, figure and appendix numbers below follow
v3. Neither the paper nor its arXiv page links any code, so the method is
implemented from Algorithm 1 and Appendix B.

## Claim

Under label shift the test distribution keeps $p(x \mid y)$ of training
and changes only the label distribution. The paper asks for one model that
does well on every label distribution close to the training one, and
minimizes the worst-case risk over a KL ball of label distributions around
the empirical one $p_{\mathrm{emp}}$,

$$
\min_\theta \max_{\pi \in \mathcal P} \mathbb E_\pi\big[\ell(x, y, \theta)\big],
\qquad
\mathcal P = \big\{\pi \in \Delta^L : D_{\mathrm{KL}}(\pi \,\|\, p_{\mathrm{emp}}) \le r\big\}
$$

(Eq. 3). Its algorithm, AdvShift (Algorithm 1), alternates an SGD step on
the loss reweighted by $\pi(y) / p_{\mathrm{emp}}(y)$ with a proximal
mirror-ascent step on $\pi$ (Lemma 2). Models are scored under adversarial
label shift. For a threshold $\tau$ the score is the largest error over the
label distributions within KL divergence $\tau$ of the label distribution
of the evaluated split (Section 4.1), so $\tau = 0$ is the plain error and
any $\tau$ above $\log 100 = 4.6$ gives the error of the worst class.

The main experiment trains a ResNet-50 on ImageNet for 90 epochs, which a
6 GB GPU cannot do in reasonable time. Appendix C.3 repeats it on CIFAR-100
with a ResNet-18, and Appendix D solves a three-class example. Both are
reproduced here.

| Claim id | Statement |
| --- | --- |
| c1 | AdvShift with $r = 0.1$ lowers the CIFAR-100 validation error at $\tau = 2$ by about 8.5 points relative to ERM (Figure 9b) |
| c2 | It lowers the validation error at $\tau = 5$, the error of the worst class, by about 10.6 points (Figure 9b) |
| c3 | It lowers the training error at $\tau = 5$ by about 22.3 points (Figure 9a) |
| c4 | Agnostic eventually matches AdvShift with a large radius, both near $-10.4$ at $\tau = 5$ for step size 0.1 and $r = 0.3$ (Appendix C.3, Figure 9b) |
| c5 | Smaller radii give smaller gains, $-10.6$ at $r = 0.1$ against $-7.2$ at $r = 0.01$ (Section 4.2, Figure 9b) |
| c6 | The maximizer of the expected loss of the losses (1, 2, 4) over the KL ball of radius 0.01 around the uniform distribution is not a Gibbs distribution, with log-ratio 1.64 rather than 1.5 (Appendix D) |

The paper prints no table of results. The values of c1 to c5 are read off
Figure 9 at 600 dpi, and c6 is printed in Appendix D. The location, metric,
paper value and tolerance of each claim are fixed in `claims.py`, committed
before the full run. A single class has 100 test images, so its error has
a binomial standard error of about 4.6 points, and the tolerances of the
worst-class claims allow for that.

c6 needs no training, and it was solved with Optora when the claims were
set. The maximizer of a linear function over a KL ball is a Gibbs tilt of
the nominal (Hu and Hong 2013), and at radius 0.01 the tilt has log-ratio
1.500 and expected loss 2.5111. The solution that Appendix D reports has
KL divergence 0.0096 and expected loss 2.507, so it lies strictly inside
the ball and below the maximum. The claim is registered as the paper
states it, and its record will show the gap.

## Setup

| Item | Value |
| --- | --- |
| Data | CIFAR-100 through `torchvision.datasets.CIFAR100`, which checks the MD5 digest of the archive. 50,000 training images, 500 per class, and 10,000 test images, 100 per class. The test set plays the part of the paper's validation set |
| Augmentation | Random 32 by 32 crop of the image padded by 4 pixels and a horizontal flip with probability one half, on the GPU |
| Model | ResNet-18 for 32 by 32 images, with a 3 by 3 stem, no max pooling and stage widths 16, 32, 64 and 128, 713,076 parameters |
| Optimizer | SGD with momentum 0.9 and weight decay $5 \cdot 10^{-4}$, batch size 128, learning rate 0.1 with a cosine schedule to zero, 200 epochs, bfloat16 autocast |
| Methods | ERM. Agnostic, exponentiated-gradient ascent on the class weights with no constraint, step sizes 0.001, 0.01 and 0.1. AdvShift, Algorithm 1 with $r$ = 0.01, 0.1 and 0.3. The Optora arm with the same three radii (see below) |
| Shared by the robust methods | The importance-weighted loss of Section 3.1, $p_{\mathrm{emp}}$ as a moving average of the minibatch label distributions with decay 0.999 (Appendix B), and class losses clipped at 2 before the class weights see them (Section 3.5) |
| AdvShift | $2 \gamma_c \lambda = 1$ as in Appendix B, so $\alpha = 1$ when $D_{\mathrm{KL}}(\pi \,\|\, p_{\mathrm{emp}}) > r$ and $\alpha = 0$ otherwise. The step size $\eta_\pi$ and the stabiliser $\epsilon$ come from the pilot |
| Evaluation | The error of each class after the last epoch and its worst case over $D_{\mathrm{KL}}(q \,\|\, p) \le \tau$ for 51 thresholds on $[0, 5]$, where $p$ is the label distribution of the split, in one call of `optora.KLAmbiguitySet` with a tensor of radii. A test checks it against CVXPY |
| Seeds | 0, 1 and 2, each method paired with ERM of the same seed |
| Optora components | `optora.KLAmbiguitySet`, `optora.KLDivergence`, `optora.OnlineGroupDRO` |
| Hardware | RTX 3050 Laptop GPU, 6 GB |

The paper tunes $\eta_\pi$ and reports neither it nor $\epsilon$. The
pilot (`pilot.py`, `configs/pilot.toml`) trains AdvShift with $r = 0.1$ and
one seed for every pair of $\eta_\pi \in \{0.01, 0.1, 1\}$ and
$\epsilon \in \{0, 10^{-3}\}$. It trains on the training set without 50
images of each class and scores each pair on those 5,000 held-out images,
so the test set is never read. The pair with the lowest held-out error,
averaged over the 51 thresholds, goes into `configs/full.toml` before the
full run.

Differences from the paper:

- ImageNet is not run. The CIFAR-100 schedule and the width of the
  network are not given in the paper. Appendix C.3 calls its ResNet-18
  underparameterised, and the ERM model of Figure 10 keeps about 22%
  training error at $\tau = 0$, which a standard ResNet-18 with about
  11 million parameters would not. The narrow widths follow that reading.
- Step 7 of Algorithm 1 reads the class losses at the parameters after the
  SGD step. They are read from the forward pass of the same step instead,
  which saves a second forward pass per step.
- Section 3.5 adds the constant $\epsilon$ to the adversarial distribution,
  while the caption of Figure 6 says it is added to the gradient updates.
  It is added to every class weight after each step, followed by a new
  normalization.
- Section 3 defines $d(p, q) = \mathbb E_{y \sim q}[-\log p(y) / q(y)]$,
  which is $D_{\mathrm{KL}}(q \,\|\, p)$ and would make the ball of Eq. (3)
  $D_{\mathrm{KL}}(p_{\mathrm{emp}} \,\|\, \pi) \le r$. Eq. (4), Algorithm
  1, Lemma 2 and Appendix E all use $D_{\mathrm{KL}}(\pi \,\|\,
  p_{\mathrm{emp}})$, and the curves of Figure 10 level off before
  $\tau = 5$ as this direction implies, since
  $D_{\mathrm{KL}}(\pi \,\|\, \mathrm{uniform}) \le \log 100$. Both
  training and evaluation use $D_{\mathrm{KL}}(\pi \,\|\, p_{\mathrm{emp}})$.
- Section 3.6 describes Agnostic (Mohri et al. 2019) as projected
  gradient descent-ascent. Here it is the exponentiated-gradient ascent of
  Sagawa et al. (2020), which is AdvShift with $r = +\infty$, so its step
  sizes are not on the same scale as the paper's.
- The Optora arm is not in the paper. It sets $\pi$ to the exact maximizer
  of the expected class loss over the same KL ball, taken for a moving
  average of the class-loss estimates with decay 0.999, instead of taking
  one mirror step. It tests whether solving the inner problem of Eq. (3)
  exactly changes the result.
- Every run requests deterministic kernels, and class sums are one-hot
  products, so a seed fixes a run on one machine.

## Run

```bash
python -m papers.zhang2021_label_shift_dro.run --config papers/zhang2021_label_shift_dro/configs/smoke.toml
python -m papers.zhang2021_label_shift_dro.pilot --config papers/zhang2021_label_shift_dro/configs/pilot.toml --resume
python -m papers.zhang2021_label_shift_dro.run --config papers/zhang2021_label_shift_dro/configs/full.toml --resume --max-runs 5
```

Every finished training run is saved under
`runs/zhang2021_label_shift_dro/<config stem>/`, so a run that stops loses
only the network in training. With `--max-runs N` a call trains at most
`N` runs that are not saved yet and then stops, and the same command
continues from there. The records, the table and the curve record are
written by the call that finds every run saved. On the RTX 3050 one run of
200 epochs takes about 29 minutes for ERM and AdvShift, 33 for Agnostic
and 41 for the Optora arm, whose exact solve adds about 9 ms to each step.
A seed is ten runs, about 5.6 hours, and the full run of three seeds about
17 hours, so `--max-runs 5` gives sessions of about three hours. The pilot
has six runs of about 26 minutes.

## Result

See the results table in the root `README.md`, generated from
`results/zhang2021_label_shift_dro.<claim_id>.json`.

The figures under Findings are drawn by `python -m tools.figures` from
those records and from the curve record
`results/curves/zhang2021_label_shift_dro.json`.

## Findings

Pending the pilot and the full run.
