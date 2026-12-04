# Phase 2 brief: environment vs learner in the number game, and what the network computes

You ran the phase-1 pilot in `/home/zehua/oeis-pilot/` (package, scripts, `REPORT.md`,
cached data in `data/`). This brief extends it. Everything you need beyond that
directory is below. Reuse the phase-1 package; add new code as new modules and
scripts, and write results to `REPORT_PHASE2.md`.

## 0. Where we are and why these experiments

**Setup recap.** Number game: see example numbers from an unknown concept in
1..100, judge membership of others. A permutation-invariant transformer is trained
from scratch on OEIS sequences restricted to 1..100 (examples sampled from a set,
100 sigmoid outputs, BCE). **OEIS-Bayes** (hypotheses = OEIS sets, prior = sampling
weights, strong-sampling likelihood) is the network's infinite-capacity limit.
Gaps decompose into **environment** (humans vs OEIS-Bayes) and **learner**
(OEIS-Bayes vs network). Human data: Bigelow & Piantadosi (2016), 255 example sets.

**Phase-1 findings.** Every OEIS weighting reaches mean per-set r of about 0.43;
the handcrafted Tenenbaum model reaches 0.60; human split-half about 0.70. Networks
match OEIS-Bayes on human sets at every size, so the learner gap is about zero and
the gap is environmental. Two failure modes: obscure small sets capture the
posterior ({2,8,16,64} for `16,8,2,64`), and there is no magnitude similarity
(`16,23,19,20`). 19% of sequences collapse to {1,k} fragments. The powers-of-2
holdout was confounded by near-miss sets.

**Closest prior work (position against it).** Lake, Jagadish & Jiang (2026),
"More accurate behavioral predictions with hybrid Bayesian-connectionist models",
arXiv 2608.22154 ("BBT"). They distill a Tenenbaum-style Bayesian model (handcrafted
rules plus intervals) into a ~30M transformer, then fine-tune it on the same
Bigelow & Piantadosi data, reaching r of about 0.81, and analyze hypothesis use
with a supervised decomposition. Read its number-game section before starting.
Our differences: no handcrafted prior (environment instead), no fitting to humans
beyond a few interpretable parameters on a fixed half, an exact Bayes reference
for the decomposition, a theory of the failure mode, and mechanistic probing.
Keep those differences intact in every design choice.

**Other references to skim as needed.** Shai et al. 2024 (arXiv 2405.15943,
belief states linearly decodable in transformers); Raventós et al. 2023 (arXiv
2306.15063, task diversity: memorizing vs generalizing ICL); Wurgaft et al. 2025
(arXiv 2506.17859); Kantamneni & Tegmark 2025 (arXiv 2502.00873, numbers on a
helix with Fourier features of periods 2, 5, 10, 100); SAE caution: arXiv
2501.17727 (random networks can score well on SAE metrics).

## 1. Ground rules

- **Fixed split.** Reuse the phase-1 random half of the 255 human sets as `dev`
  and keep the other half as `test`. Anything fitted to humans (at most a few
  scalars) is fitted on `dev` only; report `test`. Report all-255 numbers only for
  models with nothing fitted.
- **Metrics.** Main: mean per-set Pearson r with the yes-proportion. Also report
  held-out log-likelihood after a one-parameter response-noise link
  `p' = (1 - e) p + e / 2`, with `e` fitted on `dev`. Bootstrap 95% CIs over
  example sets for every headline number.
- **Memorization control.** Split OEIS distinct sets 90/10 into train/held-out
  sets once, and report network vs OEIS-Bayes on examples drawn from held-out sets
  too. The OEIS-Bayes used for "learner gap" is always the one built on the
  network's training sets.
- **Resources.** Check free disk first: `/home` was 99% full. Do not delete
  `raw/oeisdata` (the user decides). Keep new data small. At most about 12 GB RAM
  and 4 data workers unless the node clearly allows more; each training run
  under about 1 hour. Fix and log seeds; save configs and metrics as JSON.
- **Order.** Follow the tiers in Section 1a strictly.

## 1a. Priorities: no ambitious bets

The project must produce a complete, defensible result whatever the outcomes. Every
experiment in Tiers 1 and 2 is an exact computation, a derivation, or a small fit,
so each yields a reportable answer either way. Tier 3 contains the only real bets.

| Tier | Experiments | Rule |
|---|---|---|
| 1, core | E0, E1, E2, E3 | Must be finished and written up in the report before anything else starts. These alone define the paper. |
| 2 | E4 | Start only after Tier 1 is written up. |
| 3, optional | E5, E6 | Start only after Tiers 1 and 2 are written up. A clean null with an explanation is an acceptable outcome. Stop when time runs out; do not compromise Tier 1 quality for them. |

**Framing to keep in mind.** Phase 1 found the learner gap is about zero: the
network behaves like exact Bayes over its training environment. A reader may ask why
a network is needed. The answer, which the report should state, is that the network
is the empirical test of whether anything beyond the environment matters for
human-like generalization, and "nothing, in the data-rich regime" is itself a
finding. Tier 1 explains what the environment gets wrong and why. Do not chase a
non-zero learner gap by changing designs after seeing results.

## 2. Tier 1: day-one controls

**E0. Fragment hygiene, as a sweep, not a choice.** Rebuild the environment with a
minimum in-range set size m in {2, 3, 4, 5, 6}. For each m, report the number of
sets, prior mass on classic concepts, and OEIS-Bayes r (all 255) for `per_set`,
`log_count` and `cited`. Pick m for later sections by a rule stated before
looking at human numbers: the smallest m that removes the {1,k} fragments. Show
the sweep anyway.

**E1. Decompose the 0.43 vs 0.60 gap: a 2x2.** Rule source {Tenenbaum's math
rules, OEIS sets} crossed with intervals {absent, present}. With intervals present,
use Tenenbaum's interval prior (uniform over intervals of length up to 20) and a
single mixing weight fitted on `dev`. Also report the mixture with weight fixed at
0.5. Questions: how much of the gap is just "no intervals"? Do OEIS rules plus
intervals match Tenenbaum's rules plus intervals? Report r on `test` with CIs.

## 3. Tier 1 core science (E2, E3), then Tier 2 (E4)

**E2. Condensation: why a big catalog of small sets fails under the size principle.**
Posterior weight for set s is `w(s) |s|^(-n) 1[X subset s]`, a Boltzmann weight
with energy `-log w(s) + n log|s|`. A natural concept h loses to a subset h' that
contains the examples whenever `w(h')/w(h) > (|h'|/|h|)^n`. With many random-ish
small sets, some subset of h containing the examples almost always exists, so the
posterior "condenses" onto idiosyncratic sets as the catalog grows.
- *Theory (write as a clear derivation in the report).* Under a simple random
  model, e.g. the catalog contains N random subsets with size distribution p(k)
  matched to OEIS and weights w, derive the expected posterior mass that stays on
  the true concept h for an n-example set, as a function of N, n and |h|. Give the
  critical N (or prior decay) where the natural concept loses majority mass. Check
  the formula against simulation.
- *Experiment.* Subsample the OEIS catalog uniformly to N distinct sets on a log
  grid (e.g. 100 to 94k), several seeds each, always building OEIS-Bayes from the
  subsample. Plot human r (all 255) and "capture" (posterior mass on the single
  top set, and whether it is a classic concept) vs N. Variant: classic concepts
  always included plus N random others. The prediction is a curve that rises and
  then falls in N. Report whatever it actually does, and whether the theory's
  critical N matches the observed peak or decline.

**E3. Spectral structure of the environment vs humans.** Build the weighted
co-membership matrix `C_ij = sum_s w(s) 1[i in s] 1[j in s] / |s|` over 1..100
(state any normalization). Eigendecompose; plot the top 10 eigenvectors over 1..100
and name what they encode (parity, residues mod 3/5, last digit, powers,
magnitude?). Build the human counterpart from Bigelow & Piantadosi: a 100x100
co-generalization matrix (e.g. correlation across example sets of yes-proportions
for numbers i and j, using pairs both probed). Compare the two: matrix correlation,
principal-angle overlap of top-k subspaces, and which human eigenvectors (likely
magnitude) have no environment counterpart. Optional: compare 0..9 structure to
Shepard, Kilpatric & Cunningham (1975) digit similarity if you can find the data.

**E4 (Tier 2). Salience reweighting with few parameters.** Prior
`w(s) proportional to exp(theta . f(s))`, features fixed in advance: log in-range
size, log A-number of the lowest sequence, log(1 + duplicate count),
log(1 + citations), keyword indicators (core, nice, easy). Fit theta (5 to 7
scalars) on `dev` by maximizing per-set r or log-likelihood; report `test`. Fit
with and without the interval component of E1. Report the fitted theta with CIs and
interpret it: what makes a concept salient? Contrast explicitly with BBT's full
fine-tuning: our claim is "the right hypotheses, reweighted by a few interpretable
cultural features," not "a flexible model fits humans."

## 4. Tier 3, optional: learner-side experiment

**E5. Input representation, in the regime where it can matter.** In the data-rich
regime every encoding converges to the same OEIS-Bayes limit, so representation
effects can show up only with scarce data or on held-out concept families.
- Encodings: (a) arbitrary learned tokens (phase-1 baseline); (b) magnitude:
  scalar value plus Fourier features with periods 2, 5, 10, 100, fed through a
  learned projection; (c) decimal digits: tens and units embeddings summed;
  (d) b + c. Same transformer otherwise; match parameter counts within 10%.
- Data regimes: train on 1%, 10% and 100% of training sets (by distinct set,
  weighting fixed from Section 2).
- Strict family holdout. Hold out families: powers of 2, multiples of 7, squares,
  numbers ending in 3. Remove from training every set with Jaccard overlap >= 0.5
  with any held-out family set, and report how many sets this removes.
- Measures: on held-out families, membership AUC for the true concept given 3
  examples, compared with OEIS-Bayes (which cannot represent them); human r on
  `test` and specifically on the `16,23,19,20`-type similarity sets (identify the
  Bigelow & Piantadosi sets whose human responses are best explained by intervals
  in E1, chosen on `dev`).
- Outcome table: encoding x data regime x {held-out-family AUC, human r}.

## 5. Tier 3, optional: mechanistic analysis

Use the 1M arbitrary-token model and the best E5 encoding model. The question:
how does a network that matches Bayes over ~94k hypotheses implement it, as a
lookup over hypotheses or as a compressed factorized basis?

**E6a. Probes, with targets chosen to be identifiable.** The prediction is a
linear map of the posterior, and with 94k hypotheses the full posterior is not
identifiable from behavior, so do not probe the full posterior. Probe, per layer,
residual stream at the pooled position:
1. sanity: the 100-dim predictive (must be decodable);
2. family posteriors computed from OEIS-Bayes: P(concept consists of numbers
   congruent to r mod k | X) for k = 2..10; P(all members are powers of some
   base); P(concept is interval-like); P(last digit is d);
3. the posterior entropy and the top-1 posterior mass (a condensation readout).
Controls: same probe on an identically shaped randomly initialized network; a
network trained with shuffled set-to-example assignments; held-out inputs only;
linear vs 1-hidden-layer MLP probe; report probe accuracy minus control.

**E6b. Causal test.** For each successful family probe, steer along the probe
direction (or ablate it) and compare the change in outputs with the change
OEIS-Bayes predicts when that family's posterior is shifted by the same amount.
Report agreement as correlation across inputs.

**E6c. Stretch: unsupervised basis.** Train a sparse autoencoder on pooled
activations; compare its features with the E3 eigenvectors and with Tenenbaum's
handcrafted families, with a random-network SAE as control. Skip if E6a is weak.

## 6. Out of scope for this phase

LLM probing (contaminated: LLMs have read number-game papers), Wikipedia-derived
environments (disk), and new human experiments. Note anything you see that bears on
them.

## 7. Deliverable

`REPORT_PHASE2.md`, written as notes for a researcher:
1. a bottom line of one paragraph per section, stating for each experiment
   whether it was completed, partial or not started;
2. for each experiment, the table or figure, CIs, and one or two sentences of
   interpretation;
3. the E2 derivation written out step by step, with the simulation check;
4. what failed, what was skipped and why, surprises, and deviations from this
   brief;
5. a recommendation: which three results make the strongest paper, given that
   BBT exists, and a one-paragraph statement of the paper's central claim that
   holds using Tier 1 results alone;
6. exact commands to reproduce.

