# Prototypes

Candidate Optora components that a reproduction needs and Optora does not
ship yet. The first one is the continuous-adversary Wasserstein inner
maximization in `continuous_wasserstein/`. Two reproductions use it, so
its API is shaped by two independent consumers before it is proposed
upstream. Sinha, Namkoong and Duchi (ICLR 2018) need the penalized form
(`transport.py`), which Optora has since merged as
`optora.dro.transport_map`. Bai, He, Jiang and Obłój (NeurIPS 2023) need
the constrained ball (`ball.py`), with the first-order ascent direction,
the projection and the first-order sensitivity of the worst-case loss.

A prototype lives here until a reproduction has shown which API it really
needs. It is then proposed upstream as an Optora issue, implemented in
Optora with Optora's own test suites, and the prototype is archived once
the reproduction imports the released version.

Each prototype keeps its own tests in `tests/prototypes/` so the later
Optora implementation can be checked against it.
