r"""Reproduction of Bai, He, Jiang and Obloj (NeurIPS 2023).

"Wasserstein distributional robustness of neural networks".

The paper attacks a classifier over a $p$-Wasserstein ball of radius
$\delta$ around the test distribution, with an $\ell_r$ ground norm. For
$p = \infty$ this is the usual pointwise attack, and for $p = 2$ the
adversary may spend its budget unevenly across images. From the
first-order expansion $V(\delta) = V(0) + \delta \Upsilon + o(\delta)$ of the
worst-case loss (Theorem 4.1) the paper builds an attack (W-PGD) and cheap
upper and lower bounds on the ratio $R = A_\delta / A$ of adversarial to
clean accuracy (Section 5). We rerun both on the paper's CIFAR-10 test set
and RobustBench networks with the continuous-Wasserstein prototype of this
repository.
"""

PAPER_ID: str = __name__.rpartition(".")[2]
