r"""Reproduction of Staib and Jegelka (NeurIPS 2019), Sections 5 and 6.

Gaussian kernel ridge regression with the regularizer
$\lVert f^2 \rVert_{\sigma/\sqrt 2}^2$ that the paper derives from MMD DRO,
compared with $\lVert f \rVert_\sigma^2$, and Optora's exact worst case
over the support-constrained MMD ball checked against the closed forms of
Lemmas 5.1 and 5.2. See `README.md` for the setup and the claims.
"""

PAPER_ID: str = __name__.rpartition(".")[2]
