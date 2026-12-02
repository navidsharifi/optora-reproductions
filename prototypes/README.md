# Prototypes

Candidate Optora components that a reproduction needs and Optora does not
ship yet. There is none at the moment.

A prototype lives here until a reproduction has shown which API it really
needs. It is then proposed upstream as an Optora issue, implemented in
Optora with Optora's own test suites, and the prototype is archived once
the reproduction imports the released version.

Each prototype keeps its own tests in `tests/prototypes/` so the later
Optora implementation can be checked against it.

## Archived

| Prototype | Used by | Upstream | Released in |
| --- | --- | --- | --- |
| `continuous_wasserstein` | Sinha, Namkoong and Duchi (2018), Bai, He, Jiang and Obłój (2023) | `optora.dro.transport_map` ([optora#122](https://github.com/navidsharifi/optora/issues/122)), `steepest_ascent`, `project_ball` and `first_order_sensitivity` ([optora#130](https://github.com/navidsharifi/optora/issues/130)) | 0.5.0 |

The code of an archived prototype stays in the git history. The
`continuous_wasserstein` version that the full runs of both papers used
is the one on `main` before the switch to Optora 0.5.0.
