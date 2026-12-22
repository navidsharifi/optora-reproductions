r"""Reproduction of Hashimoto, Srivastava, Namkoong and Liang (ICML 2018).

Repeated loss minimization with users who leave when their group is
served badly, comparing ERM with the chi-square DRO objective of Eq. (5)
on the synthetic classification task of Section 5.1, the static imbalance
experiment of Figure 6 and the median estimation of Figure 2. The DRO
objective is Optora's `ChiSquareAmbiguitySet`. See `README.md` for the
setup and the claims.
"""

PAPER_ID: str = __name__.rpartition(".")[2]
