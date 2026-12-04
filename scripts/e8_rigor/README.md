# e8: rigor tooling (see ../../docs/briefs/BRIEF_RIGOR.md)

Validated, inference-only. Run with: uv run --no-project --with numpy --with pandas --with scipy python <f>

- algebra2.py   proves the coherence identity exactly on a random prior / random hypothesis space (1e-16).
- algebra3.py   same check on this project's stored fitted models (1e-6, float32 precision).
- coh2.py       THE TEST: weighted-least-squares curl test of strong-sampling Bayes, with positive and
                negative controls, applied to the 55 one-example human sets. -> RSS/df = 0.72.
- power2.py     calibration + power of that test vs responses-per-judgment and violation size.
- redund.py     measures size-principle strength from nested human example sets. -> narrowing 0.102.
- lattice.py    inventory of nested / overlapping / V / diamond structure among the 255 example sets.
- power.py      sets-needed power analysis for per-set r comparisons from the pilot variance.

SUPERSEDED, kept as a warning: an earlier alternating-optimisation version of coh2 reported
"LR/df = 407, humans are not Bayesian". It was a broken optimiser: the positive control failed too.
Never report a falsification without a model that must pass and a model that must fail.
