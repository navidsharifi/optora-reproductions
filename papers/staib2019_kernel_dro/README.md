# Distributionally robust optimization and generalization in kernel methods

> Status. `partially reproduced`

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

Full run on 2026-12-21 with Optora 0.5.1, float64, on the laptop CPU,
which took 2 minutes 39 seconds. The complete table is in
`runs/staib2019_kernel_dro/full_table.md`.

| Claim | Paper | This run (mean, sample std) | Within tolerance |
| --- | --- | --- | --- |
| c1 | 0.0037 | -0.0026 (std 0.0024, 100 trials) | no |
| c2 | 0.0159 | 0.0199 (std 0.033, 1000 trials) | yes |
| c3 | 0 | 3.3e-5 (std 7.3e-5, 5 instances) | no |
| c4 | 0 | 3.7e-12 (std 2.9e-12, 5 instances) | yes |

### Regularizers (c1 and c2)

| Regime | Regularizer | Best $\lambda$ | Mean RMSE | 95% half-width | Authors' notebook |
| --- | --- | --- | --- | --- | --- |
| easy | $\lVert f \rVert_\sigma^2$ | 0.316 | 0.02353 | 0.00137 | 0.02294 |
| easy | $\lVert f^2 \rVert_{\sigma/\sqrt 2}^2$ (paper) | 0.178 | 0.02613 | 0.00140 | |
| easy | $\lVert a \rVert_4^2$ (authors' code) | 17.8 | 0.01973 | 0.00124 | 0.01926 |
| hard | $\lVert f \rVert_\sigma^2$ | 1.47 | 0.31287 | 0.00805 | 0.32344 |
| hard | $\lVert f^2 \rVert_{\sigma/\sqrt 2}^2$ (paper) | 1 | 0.29292 | 0.00846 | |
| hard | $\lVert a \rVert_4^2$ (authors' code) | 14.7 | 0.29650 | 0.00840 | 0.30753 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/regularizers-dark.svg">
  <img alt="Population RMSE against the regularization strength relative to the best one, for the RKHS norm, the paper's regularizer and the regularizer of the authors' code. In the easy regime the paper's regularizer lies above the norm and the code's lies below it. In the hard regime both lie below the norm." src="figures/regularizers-light.svg">
</picture>

Each curve is the mean over trials with its 95% band, and each strength is
divided by the best one of its arm, as Figure 1 shifts its axes. The
dotted lines are the best values of the authors' notebooks.

Claim c2 reproduces. In the hard regime the paper's regularizer lowers the
best mean RMSE by 0.0199, with a paired 95% interval of $\pm 0.0020$ over
the 1000 trials, against 0.0159 in the notebook.

Claim c1 does not reproduce. In the easy regime the paper's regularizer is
worse than the RKHS norm by 0.0026, with a paired 95% interval of
$\pm 0.0005$ over the 100 trials. The regularizer that the authors' code
evaluates, $\lVert a \rVert_4^2$, is better than the norm by 0.0038, which
matches the 0.0037 of the notebook. So the left panel of Figure 1
reproduces with the function in the code and not with the regularizer that
the paper derives. In the hard regime the two give similar gains, 0.0199
and 0.0164.

Three checks support this reading. Every best strength lies inside its
grid. The Newton decrement of the last iteration is at most
$6 \cdot 10^{-14}$ for the paper's regularizer, so the fits are converged.
Refitting with the eigenvalue cutoff $10^{-10}$ instead of $10^{-8}$
changes its best mean RMSE by $8 \cdot 10^{-6}$ in the easy regime and
$3 \cdot 10^{-5}$ in the hard one, far below either gap. The run uses the
sample sizes of the notebooks, so it does not test $n = 10^3$, the size
that Section 6 states for the easy regime.

### MMD worst case (c3 and c4)

| Instance | $\kappa(K)$ | Lemma 5.1, float64 | $\kappa(K)\,\varepsilon_{64}$ | Lemma 5.1, float32 | Lemma 5.2, float64 |
| --- | --- | --- | --- | --- | --- |
| 0 | 1.3e15 | 1.6e-4 | 2.9e-1 | 6.5e-2 | 2.4e-12 |
| 1 | 2.4e12 | 9.2e-7 | 5.4e-4 | 7.7e-2 | 4.7e-13 |
| 2 | 3.1e12 | 3.2e-8 | 7.0e-4 | 5.3e-2 | 7.3e-12 |
| 3 | 2.9e10 | 2.9e-9 | 6.4e-6 | 2.1e-2 | 2.2e-12 |
| 4 | 1.0e12 | 1.6e-7 | 2.3e-4 | 8.2e-2 | 6.1e-12 |

Every error is the largest over the three radii, divided by the loss
spread. The condition number is that of the Gaussian Gram matrix of the
Lemma 5.1 instance.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/identities-dark.svg">
  <img alt="Error of Optora's MMD worst case against the closed forms, as a function of the condition number of the Gram matrix. The Lemma 5.2 errors are near 1e-12. The float64 errors of Lemma 5.1 grow with the condition number and stay below the condition number times the float64 epsilon, and four of the five are above the tolerance. The float32 errors are between 1e-2 and 1e-1." src="figures/identities-light.svg">
</picture>

Claim c4 reproduces. For $K = aI + b \mathbf 1 \mathbf 1^\top$ Optora's
worst case equals the mean plus $\epsilon \sqrt{n \, \mathrm{Var} / a}$ to
within $7.3 \cdot 10^{-12}$ of the loss spread, so the solver returns the
variance expansion of Lemma 5.2 exactly while $q \ge 0$ is inactive.

Claim c3 is outside its tolerance, and the reason is numerical. The
identity of Lemma 5.1 is the same one that c4 confirms on a well
conditioned matrix. On the paper's Gaussian kernel the Gram matrix of 10
standard normal points has a condition number between $2.9 \cdot 10^{10}$
and $1.3 \cdot 10^{15}$. The worst case depends on $K^{-1}$, so a rounding
error in $K$ can move it by about $\kappa(K)\,\varepsilon_{64}$ relative
to the loss spread. Every float64 error is at least two orders of
magnitude below that level, and the reference value carries no such error
because it is computed in exact rational arithmetic. The tolerance
$10^{-8}$ came from the docstring of `MMDAmbiguitySet`, which gives the
float64 accuracy as about `tol` times the loss spread and names the
condition number only for float32. Only the instance with the smallest
condition number meets it.

In float32 the error is 2% to 8% of the loss spread. For these matrices
$\kappa(K)\,\varepsilon_{32}$ exceeds 1, so the float32 accuracy that
Optora documents gives no guarantee here, and its advice to pass float64
inputs when $\kappa(K)$ is large applies.

Optora. The solver did not fail on any instance. The run found one gap in
the documentation, that the float64 accuracy of `MMDAmbiguitySet` also
degrades with $\kappa(K)$, at about $\kappa(K)\,\varepsilon_{64}$ times
the loss spread, and the docstring of Optora 0.5.1 states this only for
float32. It was reported as
[optora#150](https://github.com/navidsharifi/optora/issues/150), and
[optora#151](https://github.com/navidsharifi/optora/pull/151) added the
float64 case to the docstring and to the numerics page of the
documentation.
