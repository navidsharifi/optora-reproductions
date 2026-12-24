r"""Reproduction of Zhang, Menon, Veit, Bhojanapalli, Kumar and Sra (ICLR 2021).

Distributionally robust optimization over the label distribution, with an
ambiguity set of label distributions within a KL ball around the
empirical one (Eq. 3). The CIFAR-100 experiment of Appendix C.3 compares
ERM, the unconstrained minimax method Agnostic and the paper's AdvShift
under adversarial label shift, and an Optora arm solves the KL worst case
of the same ball exactly with `optora.KLAmbiguitySet`, which also scores
every model. The three-class example of Appendix D is solved with the same
set. See `README.md` for the setup and the claims.
"""

PAPER_ID: str = __name__.rpartition(".")[2]
