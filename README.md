# Optora reproductions

[![CI](https://github.com/navidsharifi/optora-reproductions/actions/workflows/ci.yml/badge.svg)](https://github.com/navidsharifi/optora-reproductions/actions/workflows/ci.yml)
[![Optora DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23850922.svg)](https://doi.org/10.5281/zenodo.23850922)

Reproductions of published distributionally robust optimization (DRO)
papers with [Optora](https://github.com/navidsharifi/optora), a PyTorch
library for DRO ([documentation](https://navidsharifi.github.io/optora/)).

Each reproduction installs the released `optora` package from PyPI and uses
its public API only. A claim counts as reproduced when the mean over seeds
lies within a tolerance that was committed before the full run. When a
result disagrees with the paper, we trace the cause, and problems in the
library are reported on the Optora issue tracker.

## Results

<!-- results-table:start -->
| Paper | Claim | Metric | Paper value | Ours, mean (std) | Seeds | Tolerance | Within tolerance | Device | optora |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [bai2023_wasserstein_robustness](papers/bai2023_wasserstein_robustness/README.md) | c1 | mean over nine networks of A(W_inf) - A(W_2) at 4/255, points | 9.204 | 9.023 (0) | 1 | 1.5 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [bai2023_wasserstein_robustness](papers/bai2023_wasserstein_robustness/README.md) | c2 | mean over nine networks of A(W_2) at 8/255, percent | 42.77 | 43.38 (0) | 1 | 1 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [bai2023_wasserstein_robustness](papers/bai2023_wasserstein_robustness/README.md) | c3 | 1 if mean A_ReDLR < A_CE < A_DLR of W-PGD at (W_2, l_inf, 8/255) | 1 | 1 (0) | 1 | 0 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [bai2023_wasserstein_robustness](papers/bai2023_wasserstein_robustness/README.md) | c4 | fraction of the 18 network-budget cells with R^l <= R <= R^u | 1 | 1 (0) | 1 | 0 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [bai2023_wasserstein_robustness](papers/bai2023_wasserstein_robustness/README.md) | c5a | mean over nine networks of R^u - R | 0.02631 | 0.02652 (0) | 1 | 0.01 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [bai2023_wasserstein_robustness](papers/bai2023_wasserstein_robustness/README.md) | c5b | mean over nine networks of R - R^l | 0.04004 | 0.03991 (0) | 1 | 0.01 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [bai2023_wasserstein_robustness](papers/bai2023_wasserstein_robustness/README.md) | c6 | mean over nine networks of log10(PGD-50 time / bound time) | 1.699 | 1.524 (0) | 1 | 0.5 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [duchi2019_variance_regularization](papers/duchi2019_variance_regularization/README.md) | c1 | fraction of replications with robust risk below ERM risk | 1 | 1 (0) | 3 | 0 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [duchi2019_variance_regularization](papers/duchi2019_variance_regularization/README.md) | c2 | mean risk of the robust solution | 6.32e-18 | 0 (0) | 3 | 1e-08 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [duchi2019_variance_regularization](papers/duchi2019_variance_regularization/README.md) | c3 | mean robust risk divided by mean ERM risk | 0.182 | 0.005475 (0.001256) | 3 | 0.05 | no | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [hashimoto2018_fairness_without_demographics](papers/hashimoto2018_fairness_without_demographics/README.md) | c1 | minority accuracy at round 450, DRO minus ERM | 0.135 | 0.2469 (0.00383) | 10 | 0.0675 | no | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
| [hashimoto2018_fairness_without_demographics](papers/hashimoto2018_fairness_without_demographics/README.md) | c2 | DRO minority accuracy with a 1% minority | 0.78 | 0.5733 (0.02439) | 5 | 0.05 | no | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
| [hashimoto2018_fairness_without_demographics](papers/hashimoto2018_fairness_without_demographics/README.md) | c3 | optimal dual variable eta of Eq. (5) at alpha_min = 0.2, round 0 | 0.95 | 0.8297 (0.0151) | 10 | 0.1 | no | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
| [hashimoto2018_fairness_without_demographics](papers/hashimoto2018_fairness_without_demographics/README.md) | c4 | DRO median estimate with a 10% minority (fair value 0) | 0 | -0.0558 (0.02747) | 5 | 0.25 | yes | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
| [ho2018_fast_bellman_updates](papers/ho2018_fast_bellman_updates/README.md) | c1 | max absolute error of q(xi) against the HiGHS linear program | 0 | 1.847e-13 (0) | 5 | 1e-09 | yes | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
| [ho2018_fast_bellman_updates](papers/ho2018_fast_bellman_updates/README.md) | c2 | log10 of LP time over Optora time for one q(xi), S = 400 | 3 | 1.855 (0.01883) | 5 | 1 | no | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
| [levy2020_large_scale_dro](papers/levy2020_large_scale_dro/README.md) | c1 | full-batch epochs to 2% of opt / best minibatch epochs, CVaR | 9 | 8.733 (0.06242) | 5 | 4.5 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [levy2020_large_scale_dro](papers/levy2020_large_scale_dro/README.md) | c2 | full-batch epochs to 2% of opt / best minibatch epochs, chi-square | 9.5 | 9.475 (0.2779) | 5 | 4.75 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [levy2020_large_scale_dro](papers/levy2020_large_scale_dro/README.md) | c3 | full-batch epochs to 2% of opt / best minibatch epochs, penalty | 16.2 | 11.62 (0.127) | 5 | 8.1 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [levy2020_large_scale_dro](papers/levy2020_large_scale_dro/README.md) | c4 | 1 - worst-group test loss of DRO / of the better ERM, mean of 3 losses | 0.2225 | 0.1494 (0.001327) | 5 | 0.0475 | no | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [mohajerin2018_wasserstein_dro](papers/mohajerin2018_wasserstein_dro/README.md) | c1 | max_i \|x_N(eps)_i - 1/m\| at eps = 1, N = 300 | 0 | 1.621e-09 (3.644e-09) | 200 | 0.001 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [mohajerin2018_wasserstein_dro](papers/mohajerin2018_wasserstein_dro/README.md) | c2 | indicator of J(x_N) <= J_N(eps) at eps = 1, N = 300 | 1 | 1 (0) | 200 | 0.02 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [mohajerin2018_wasserstein_dro](papers/mohajerin2018_wasserstein_dro/README.md) | c3 | J at eps = 1e-4 minus J at the radius of lowest mean J, N = 30 | 0.2 | 0.154 (0.1184) | 200 | 0.1 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sagawa2020_group_dro](papers/sagawa2020_group_dro/README.md) | c1 | min over ERM and group DRO of the worst-group training accuracy | 1 | 1 (0) | 1 | 0.01 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sagawa2020_group_dro](papers/sagawa2020_group_dro/README.md) | c2 | ERM average test accuracy minus worst-group test accuracy | 0.373 | 0.2812 (0) | 1 | 0.15 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sagawa2020_group_dro](papers/sagawa2020_group_dro/README.md) | c3 | group DRO minus ERM worst-group test accuracy, strong L2 penalty | 0.633 | 0.5701 (0) | 1 | 0.2 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sagawa2020_group_dro](papers/sagawa2020_group_dro/README.md) | c4 | group DRO minus ERM worst-group test accuracy, early stopping | 0.793 | 0.672 (0.01338) | 5 | 0.2 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sagawa2020_group_dro](papers/sagawa2020_group_dro/README.md) | c5 | ERM minus group DRO average test accuracy, mean of the two regimes | -0.0015 | 0.00566 (0) | 1 | 0.03 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sinha2018_certifiable_robustness](papers/sinha2018_certifiable_robustness/README.md) | c1 | certificate minus test worst-case loss at rho_hat_n, synthetic WRM | 0.0056 | -0.0009066 (0.00296) | 5 | 0.05 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sinha2018_certifiable_robustness](papers/sinha2018_certifiable_robustness/README.md) | c2 | min over ERM, FGM, IFGM, PGM and WRM of the clean test accuracy | 0.99 | 0.9895 (0.0009423) | 5 | 0.005 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sinha2018_certifiable_robustness](papers/sinha2018_certifiable_robustness/README.md) | c3 | certificate minus test worst-case loss at rho_hat_n, MNIST WRM | 0.378 | 0.3739 (0.004377) | 5 | 0.15 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sinha2018_certifiable_robustness](papers/sinha2018_certifiable_robustness/README.md) | c4 | ERM minus WRM test error, l2 PGM attack at the training radius | 0.085 | 0.0915 (0.01378) | 5 | 0.05 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sinha2018_certifiable_robustness](papers/sinha2018_certifiable_robustness/README.md) | c5 | min over FGM, IFGM and PGM minus WRM test error, linf PGM attack | 0.105 | 0.09406 (0.014) | 5 | 0.07 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [sinha2018_certifiable_robustness](papers/sinha2018_certifiable_robustness/README.md) | c6 | log10 of rho_hat_test(ERM) / rho_hat_test(WRM) at the training gamma | 2.44 | 2.627 (0.07267) | 5 | 0.5 | yes | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 0.5.1 |
| [staib2019_kernel_dro](papers/staib2019_kernel_dro/README.md) | c1 | best mean population RMSE with \|\|f\|\|^2 minus with \|\|f^2\|\|^2 | 0.00368 | -0.002597 (0.002396) | 100 | 0.00184 | no | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
| [staib2019_kernel_dro](papers/staib2019_kernel_dro/README.md) | c2 | best mean population RMSE with \|\|f\|\|^2 minus with \|\|f^2\|\|^2 | 0.01592 | 0.01994 (0.03262) | 1000 | 0.007958 | yes | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
| [staib2019_kernel_dro](papers/staib2019_kernel_dro/README.md) | c3 | max error of the MMD worst case vs the closed form, per loss spread | 0 | 3.271e-05 (7.252e-05) | 5 | 1e-08 | no | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
| [staib2019_kernel_dro](papers/staib2019_kernel_dro/README.md) | c4 | max error of the MMD worst case vs mean + eps sqrt(n Var / a) | 0 | 3.685e-12 (2.865e-12) | 5 | 1e-08 | yes | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 0.5.1 |
<!-- results-table:end -->

The table is generated from `results/` by `python -m tools.results_table`
and checked in CI. Each report shows its main results as figures, which
`python -m tools.figures` draws from the same records.

## Running a reproduction

Python 3.11 or newer is required. For a GPU, install PyTorch from the
[PyTorch index](https://pytorch.org/get-started/locally/) before the
package itself. The full run of `bai2023_wasserstein_robustness` also
needs the `adversarial` extra, which installs the RobustBench model zoo.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev,reference,vision,plot]"
python -m papers.<paper_id>.run --config papers/<paper_id>/configs/full.toml
python -m tools.results_table
python -m tools.figures
```

Every paper also has a `smoke.toml` that runs in seconds on CPU. The test
suite runs all of them.

```bash
pytest && ruff check . && ruff format --check . && mypy
```

## Layout

| Path | Content |
| --- | --- |
| `papers/<paper_id>/` | One reproduction, with its report in `README.md` and the figures of the report in `figures/` |
| `papers/_template/` | Starting point, copied by `python -m tools.new_paper <paper_id>` |
| `results/` | One JSON record per reproduced claim, and one curve record per paper in `curves/` |
| `notebooks/` | One generated Google Colab notebook with every paper's report and recorded results ([open in Colab](https://colab.research.google.com/github/navidsharifi/optora-reproductions/blob/main/notebooks/reproductions.ipynb)) |
| `optora_reproductions/` | Shared helpers for settings, seeding, result records and figures |
| `prototypes/` | Components Optora does not ship yet, kept here until upstreamed |
| `tools/` | Generators of the results table, the report figures and the notebook, and the paper scaffolder |

## Citation

`CITATION.cff` holds the citation metadata of this repository, which
GitHub shows as "Cite this repository". Work that uses the library itself
should cite Optora by its DOI,
[10.5281/zenodo.23850922](https://doi.org/10.5281/zenodo.23850922).

## License

MIT, see `LICENSE`.
