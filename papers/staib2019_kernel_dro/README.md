# Distributionally robust optimization and generalization in kernel methods

> Status. `in progress`

## Reference

Matthew Staib and Stefanie Jegelka. Distributionally robust optimization
and generalization in kernel methods. Advances in Neural Information
Processing Systems 32 (NeurIPS 2019), pp. 9134-9144. arXiv:1905.10943.

Citation checked against the NeurIPS proceedings and arXiv:1905.10943v1
on 2026-12-21. The authors' code is at
<https://github.com/mstaib/mmd-dro-code> (commit `1e2120c`). It has no
license, so this reproduction reimplements the experiment and does not
copy the code.

## Claim

The paper bounds the worst-case risk over an MMD ball around the
empirical distribution and derives from it a new regularizer for kernel
ridge regression with a Gaussian kernel $k_\sigma$. For
$f = \sum_i a_i k_\sigma(x_i, \cdot)$ the usual penalty is
$\lambda \lVert f \rVert_\sigma^2$, and the new one is

$$
\lambda \lVert f^2 \rVert_{\sigma/\sqrt 2}^2
= \lambda \, \mathrm{tr}\big((D_a \tilde K)^4\big),
\qquad \tilde K_{ij} = k_{\sqrt 2 \sigma}(x_i, x_j),
$$

by Corollary B.1. Section 6 fits both to $y = h(x) + \varepsilon$ with
$h = k_\sigma(1, \cdot) - k_\sigma(-1, \cdot)$ and $x \sim N(0, 1)$, and
Figure 1 shows that the new penalty reaches a lower population RMSE in an
easy and a hard regime. Section 5 also gives the exact worst case of the
MMD problem with the support of the distribution fixed to the samples,
which is the problem that `optora.MMDAmbiguitySet` solves.

| Claim id | Statement |
| --- | --- |
| c1 | In the easy regime the best mean population RMSE with $\lambda \lVert f^2 \rVert_{\sigma/\sqrt 2}^2$ is lower than with $\lambda \lVert f \rVert_\sigma^2$ |
| c2 | The same holds in the hard regime |
| c3 | While $q \ge 0$ is inactive, the worst case of problem (23) equals the closed form of Lemma 5.1, Eq. (25) |
| c4 | For $K = aI + b \mathbf 1 \mathbf 1^\top$ the worst case is the mean plus $\epsilon \sqrt{n \, \mathrm{Var} / a}$, as in Lemma 5.2 and Eq. (26) |

The paper value of c1 and c2 is the gap between the two best mean RMSEs
that the authors' notebooks print for Figure 1, and the tolerance is half
of that gap. Claims c3 and c4 are identities with paper value 0. Their
tolerance is 100 times the float64 accuracy that Optora documents for
`MMDAmbiguitySet`. The location, metric, paper value and tolerance of each
claim are fixed in `claims.py`, committed before the full run.

## Setup

| Item | Value |
| --- | --- |
| Data | Population of $10^4$ draws of $N(0, 1)$. Each trial resamples $n$ points with replacement and adds Gaussian noise |
| Regimes | Easy, $n = 100$, noise sd 0.1, 100 trials. Hard, $n = 20$, noise sd 1, 1000 trials |
| Kernel | Gaussian, $\sigma = 1$ |
| Fit | Sum of squared errors on the training points plus the penalty, as in the authors' `fit_krr_both_regularizers`, over the eigenvectors of $K$ with eigenvalue above $10^{-8}$ times the largest |
| Regularizers | `norm`, $a^\top K a$, solved in closed form. `product`, $\mathrm{tr}((D_a \tilde K)^4)$ from the paper, the claimed arm. `code`, $\lVert a \rVert_4^2$, what the authors' code evaluates (see below) |
| Strengths | `norm` and `code` on the authors' grids, $10^{-2}$ to $10$ (easy) and $10^{-2}$ to $10^2$ (hard) for `norm`, $1$ to $10^3$ (easy) and $10^{-1}$ to $10^3$ (hard) for `code`. `product` on $10^{-4}$ to $10^4$ with 33 points |
| Selection | The strength with the lowest mean population RMSE over trials, per arm and regime |
| MMD checks | `optora.MMDAmbiguitySet` with a uniform nominal at 0.1, 0.5 and 0.9 times the largest radius where $q \ge 0$ stays inactive. Losses are squared residuals of a kernel ridge fit, five seeds. Lemma 5.1 uses the Gaussian Gram matrix on 10 points, in float64 and float32. Lemma 5.2 uses 100 points with $(a, b) \in \{(1, 0), (0.5, 1)\}$ |
| Optora components | `optora.MMDAmbiguitySet` |
| Precision | float64, on CPU |
| Differences from the paper | See below |

Differences from the paper and from the authors' code:

- Section 6 states $n = 10^3$ and $10^2$, while the
  notebooks that drew Figure 1 use $n = 100$ and $20$. We follow the
  notebooks, because the paper values come from them.
- The authors' `fn_and_grad_square_reg`
  computes `np.trace(T_1 ** 4) ** 0.5` with the elementwise power, which
  keeps only the diagonal of $D_a \tilde K$ and gives
  $\lVert a \rVert_4^2$ for a Gaussian kernel. That is neither
  $\mathrm{tr}((D_a \tilde K)^4)$ nor its square root. The claims are
  judged on the paper's regularizer, and the `code` arm shows what the
  notebooks measured.
- The paper's regularizer has a different scale from the code's, so it
  gets a wider grid of its own.
- The Gaussian Gram matrix is numerically singular at these sample
  sizes, with eigenvalues down to the rounding level. Every arm therefore
  fits $f$ in the span of the eigenvectors of $K$ whose eigenvalue
  exceeds $10^{-8}$ times the largest, which is a truncated
  eigendecomposition. In the full span the coefficients $a$ grow large,
  $\mathrm{tr}((D_a \tilde K)^4)$ loses its accuracy to cancellation, and
  Newton steps diverge. The `product_check` arm refits the paper's
  regularizer with the cutoff $10^{-10}$ to show how much the result
  depends on it.
- The notebooks also fit $\lambda = 0$. We leave it out for the same
  reason.
- The penalized fits use Newton's method with exact Hessians instead of
  SciPy's L-BFGS-B, and the trials draw from a seeded PyTorch generator
  instead of NumPy. Both penalties are convex, so both optimizers reach
  the same minimum, and the tests check Newton against L-BFGS-B on a well
  conditioned Gram matrix.
- The Gaussian Gram matrix on 10 standard normal points is badly
  conditioned, with condition numbers far above $10^8$, so $K^{-1}$ in
  the reference value of Eq. (25) is computed in exact rational
  arithmetic.

## Run

```bash
python -m papers.staib2019_kernel_dro.run --config papers/staib2019_kernel_dro/configs/smoke.toml
python -m papers.staib2019_kernel_dro.run --config papers/staib2019_kernel_dro/configs/full.toml
```

## Result

See the results table in the root `README.md`, generated from
`results/staib2019_kernel_dro.<claim_id>.json`.

The figures under Findings are drawn by `python -m tools.figures` from
those records and from the curve record
`results/curves/staib2019_kernel_dro.json`.

## Findings

Pending the full run.
