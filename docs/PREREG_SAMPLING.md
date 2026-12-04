# e10 sampling-instruction manipulation — predictions written before data (2026-12-01)

Question: is Haiku's exchange-rate violation a *belief about how examples were chosen* (Bayes with
pedagogical / typicality sampling) or *example-driven cueing* that ignores the stated sampling process?

Conditions (only the sentence on how examples were chosen differs): base (existing e9 data, "picked these
random examples"), teacher, random (explicit uniform RNG, "not chosen to be typical or helpful").
Same sets, K and modes as e9. Analysis code identical to e9 (exch.py, rules.py, size.py).

| measure | sampling-belief account predicts | cueing account predicts |
|---|---|---|
| exchange ratio (direct, think) | random ≈ 1 (or clearly < base); teacher ≥ base | random ≈ base, all ≫ 1 |
| rule-level Q/df (think) | random near Bayesian null; teacher > random | random ≈ teacher ≈ base |
| divides asymmetry (direct) | shrinks under random | unchanged |
| β (think) / excess narrowing | teacher > random (pedagogical → stronger size principle) | no clear ordering |

Manipulation check: if no measure differs between teacher and random, Haiku did not take up the
instruction and the run cannot separate the accounts (report as such). Primary test: exchange ratio
under random vs base, per mode; difference judged by a bootstrap over the 55 example sets.

## Amendment 1 (2026-12-01, before any thinking-mode manipulation data)

A first launch (1,499 quick-mode calls, kept in `data/e10_sampling/attempt1_degenerate.jsonl`, not analysed)
showed that in quick mode the new wordings make Haiku answer with only the shown example (random 90%,
teacher 72%). A wording pilot (`e10_wording_pilot.py`, `wording_pilot.jsonl`) showed quick mode does this
even under the base wording (36%), while thinking mode generalises under every wording (0-7% such answers,
~30 numbers). The quick-mode manipulation would compare different mixtures of "refuse" and "generalise",
so the experiment is run in **thinking mode only** (55 one-example sets + 83 size sets, K = 50 per
condition), with the wordings unchanged. Predictions above apply to the thinking-mode rows.
