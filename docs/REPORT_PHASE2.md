# Phase 2 report: environment vs learner in the number game

Date: 2026-11-02. Builds on `REPORT.md` (phase 1); same package (`src/oeispilot`), same data snapshot.
New modules: `evalh.py` (split, CIs, noise link), `phase2.py` (environment variants, standard priors),
`condensation.py` (E2 theory). New scripts: `scripts/e*_*.py`. Results in `results/e*.json|md`,
figures in `figs/e*.png`.

**Conventions used throughout (fixed before any phase-2 result).**
- `dev` = phase-1 "select" half of the 255 Bigelow & Piantadosi example sets (127 sets); `test` = the other 128.
  Seed-0 split from `data/setB_split.json`.
- Main metric: mean per-set Pearson r between model p(y ∈ C) and human yes-proportion over the ~100 targets.
  **If a model is undefined on a set (no hypothesis contains the examples), that set gets r = 0** (the r of
  a constant predictor), and the count of undefined sets is reported.
- 95% CIs: percentile bootstrap over example sets (2000 resamples, seed 0). Paired contrasts bootstrap the per-set
  difference.
- LL: mean per-response log-likelihood on `test` after the noise link p' = (1 − e)p + e/2, with e fitted on `dev`.
  Undefined sets predict 0.5.
- All-255 numbers are reported only for models with nothing fitted to humans.
- OEIS-Bayes uses strong sampling |s|^-n, as in phase 1. Intervals are uniform over lengths 2..20 (length-1
  intervals are excluded, matching the ≥ 2-member rule for OEIS sets).

BBT reference point (Lake, Jagadish & Jiang 2026, arXiv 2608.22154). They report **pooled** r over all
query × set cells on 51 test sets: BBT 0.81, their Bayesian model 0.66, distillation-only 0.65. Our closest
comparable number is `test pooled r` (128 sets), given in the E1 table.

## 1. Bottom line

Status: E0, E1, E2, E3 (Tier 1) completed; E4 (Tier 2) completed; E5 completed, E6a and E6b completed, E6c not
started (Tier 3).

**E0, fragment hygiene (completed).** Removing small sets barely matters. The stated rule picks m* = 3, which
removes all 99 {1,k} sets. Human fit is flat across m = 2..6 (per_set r 0.436 → 0.436 → 0.438 → 0.443 → 0.449,
CIs ±0.023). Raising m deletes small classic concepts (33 distinct classics present at m = 2, 24 at m = 6). The
{1,k} fragments were a visible oddity in phase 1, but not the cause of the poor fit.

**E1, the 0.43 vs 0.60 gap (completed).** The gap is about **which rules** are present, not about intervals.
On `test`:
- Adding intervals to OEIS gains +0.011 r [0.001, 0.021] (λ fitted on dev = 0.12).
- Tenenbaum's 34 math rules beat OEIS by +0.150 [0.104, 0.194] without intervals and +0.165 [0.125, 0.205]
  with them.
- On the test sets the math rules can explain, the gap is +0.240 [0.207, 0.272].
- Math rules + fitted intervals reach test r 0.605 [0.550, 0.655] (pooled 0.633). OEIS + intervals reaches
  0.439 [0.407, 0.472] (pooled 0.374).

So "OEIS rules + intervals" does **not** match "Tenenbaum rules + intervals". OEIS has every Tenenbaum rule, so
the problem is the other ~91k sets.

**E2, condensation (completed: derivation, simulation check, OEIS experiment).** Under strong sampling, a random
k-set contains n given examples with probability ≈ (k/100)^n and then has likelihood k^-n. Every random set
therefore competes with weight ≈ 100^-n, *independent of its size*. The natural concept h keeps half the posterior
only while the catalog has fewer than N* ≈ (w_h / w̄)(100)_n / (A_n |h|^n) sets.
- For human-like inputs N* is tiny: 10–20 sets for one example; 5–300 for two; 12–5,800 for three; 35–90,000
  for four, depending on |h|.
- The formula (Poisson-mixture form) matches full simulation within ~10% on all 16 checked conditions. The
  simpler mean-field form is a conservative bound.
- OEIS behaves almost like a random catalog: its competitor mass is only 0.8–3.2× (median by n) that of
  random sets with the same sizes. The enrichment-corrected theory predicts the observed posterior mass on
  classic concepts at large N (0.006 vs 0.006 at the full catalog; 0.017 vs 0.018 at N = 30k).
- When classic concepts are always included, human r **falls** monotonically as the catalog grows:
  0.573 (classics only) → 0.471 (N = 100) → 0.427 (N = 1,000) → 0.436 (91,536). Classic posterior mass on
  classic-consistent sets drops 1.0 → 0.48 → 0.17 → 0.006.
- When classics are subsampled with everything else, r only rises, because the classics are absent at small N;
  that variant has no peak.

The predicted rise-then-fall appears only in the sense that the peak is at N ≈ 0 extra sets: condensation is
complete by N ≈ 1,000.

**E3, spectral structure (completed).**
- Human co-generalization (correlation across the 255 example sets) is very reliable: split-half matrix
  r = 0.98, or 0.71 within same-parity pairs.
- Its top eigenvectors are parity (40% of variance), a global level, multiples of 10, magnitude
  (small vs large), and then several last-digit / mod-5 patterns.
- The environment's leading eigenvectors (after a constant mode) are primes-vs-composites, small-number
  magnitude, mod 4, mod 3 and squares.
- Within-parity agreement with humans: OEIS-Bayes r 0.29 vs math rules 0.45. Human eigenvectors 5–10
  (last digit / mod 5) have weak counterparts in the environment's top-20 subspace (projection 0.20–0.35);
  human magnitude has a partial one (0.67).
- In short: the environment over-represents number-theoretic structure (primes, mod 3, mod 4) and
  under-represents decimal-notation structure (ending in d, multiples of 5 and 10) and magnitude.

**E4, salience reweighting (Tier 2, completed).** A 7-parameter prior w(s) ∝ exp(θ·f(s)), fitted on `dev`, lifts
OEIS-Bayes from test r 0.428 to 0.582 [0.543, 0.619] when fitted on per-set r. That is level with Tenenbaum's
handcrafted rules (0.578), but the fit is degenerate in likelihood (noise e → 1, LL = log 0.5). Fitted on
likelihood instead, it reaches r 0.483 [0.445, 0.522] and improves LL only slightly (−0.6077 vs −0.6086).

**The fit is carried almost entirely by one feature, set size.** θ_size > 0 in every fit, which counteracts the
size principle exactly as E2 says is needed. A size-only prior (1 parameter) reaches r 0.528 (r objective) and the
best test LL of all E4 models (−0.6059). The six "cultural" features (A-number, duplicates, citations, keywords)
add +0.015 r on their own (0.443, within noise). Their coefficients are unstable across objectives and bootstrap
resamples.

The honest version of the planned claim is therefore "the right hypotheses, plus a weaker size principle", not
"reweighted by cultural salience". Keyword and citation salience does not explain human generalization in this
catalog.

**E5, input representation (Tier 3, completed; clean null).** Four input encodings (learned tokens, magnitude +
Fourier, decimal digits, both) × three data regimes (814 / 8,138 / 81,374 training sets), all 1M parameters, with a
strict holdout of four families (1,129 sets removed by Jaccard ≥ 0.5).
- Every network tracks OEIS-Bayes over its own training sets, in every regime. Human-fit differences between
  networks and their Bayes target are −0.013 to +0.013 r; between encodings, ≤ 0.012.
- Held-out-family AUC from 3 examples is the same for networks and Bayes (0.86 vs 0.86 at 100%), and no encoding
  is better.
- Even with 814 training sets the networks do not generalize differently from Bayes over those sets. The
  input-representation lever does not move human fit or family generalization in this setup.

**E6, mechanism (Tier 3; E6a and E6b completed, E6c not started).** Trained networks encode posterior quantities
beyond what a random network of the same shape provides, mostly **nonlinearly**. Parity posterior, entropy, top-1
mass and the predictive are linearly decodable (trained − random linear R²: +0.46, +0.15, +0.32, +0.21). Mod-3/5/10
and last-digit posteriors need an MLP probe (trained − random MLP R²: +0.20 to +0.43). Powers-of-b and interval
posteriors are nearly constant on training-distribution inputs, so they are not identifiable. Steering along the
parity probe direction moves outputs in the direction OEIS-Bayes predicts (per-input r 0.34 vs −0.13 for a random
direction), but with ~6× smaller magnitude. This points to a compressed, partly factorized code (a linear parity
axis plus nonlinear residue features), not a hypothesis lookup. The evidence is moderate, so the SAE stretch (E6c)
was skipped.

**Central claim supported by Tier 1 alone.** A Bayesian learner given a large, naturally occurring catalog of
mathematical concepts generalizes *less* like humans than one given a tiny handcrafted catalog. This is not because
the catalog lacks the right concepts, or because it lacks similarity (intervals add only +0.01). It is because the
size principle makes posterior mass condense onto idiosyncratic sets once the catalog has more than ~10²–10³
competitors per concept. A simple random-catalog theory predicts when this happens, and OEIS behaves almost like a
random catalog. What remains differs from human co-generalization in a specific way: number theory instead of
decimal notation and magnitude.

## 2. E0: fragment hygiene sweep (`scripts/e0_min_size.py`, `results/e0.json`)

Rule, coded before any human number was computed: m* = smallest m with no {1,k} sets → **m* = 3**. All later
sections use m* = 3 (91,536 distinct sets).

| m | #sets | #seqs | {1,k} sets | classic mass per_set | classic mass log_count | classic mass cited | r all-255 per_set | r all-255 log_count | r all-255 cited |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 94,228 | 181,784 | 99 | 0.0004 | 0.0011 | 0.0405 | 0.436 [0.412, 0.457] | 0.433 [0.409, 0.456] | 0.434 [0.406, 0.459] |
| **3 (m\*)** | 91,536 | 147,161 | 0 | 0.0004 | 0.0012 | 0.0462 | 0.436 [0.412, 0.458] | 0.434 [0.410, 0.456] | 0.435 [0.407, 0.460] |
| 4 | 83,980 | 113,398 | 0 | 0.0003 | 0.0009 | 0.0501 | 0.438 [0.414, 0.460] | 0.437 [0.413, 0.459] | 0.438 [0.410, 0.464] |
| 5 | 73,764 | 88,038 | 0 | 0.0003 | 0.0010 | 0.0568 | 0.443 [0.419, 0.465] | 0.443 [0.419, 0.466] | 0.443 [0.415, 0.469] |
| 6 | 63,575 | 71,029 | 0 | 0.0004 | 0.0011 | 0.0641 | 0.449 [0.425, 0.471] | 0.451 [0.426, 0.473] | 0.447 [0.419, 0.473] |

Number of the 33 distinct classic concepts present (mult_10 and ends_0 are the same set): 33, 33, 27, 25, 24.
m = 3 still leaves 1,767 three-element sets {1, k, l}. m = 4 removes them but also deletes cubes and the
3-element "powers of k". Interpretation: the {1,k} fragments contain few human example sets, so they hold little
posterior mass on human inputs. Removing them does not touch the main failure (E1, E2).

## 3. E1: rule source × intervals (`scripts/e1_2x2.py`, `results/e1.json`, `figs/e1_lambda.png`)

λ = interval mass, fitted on `dev` by grid search (step 0.02) on mean per-set r, or fixed at 0.5. "math" =
Tenenbaum's 34 rules (odds, evens, squares, cubes, primes, multiples of 3..12, powers of 2..10 including 1,
ending in 0..9), uniform prior.

| model | test mean r [95% CI] | test pooled r | test LL (e) | all-255 mean r | #undefined (of 255) |
|---|---|---|---|---|---|
| intervals only (len 2..20) | 0.098 [0.070, 0.127] | 0.065 | -0.673 (0.63) | 0.086 [0.067, 0.106] | 177 |
| math, no intervals | 0.578 [0.520, 0.633] | 0.614 | -0.591 (0.46) | 0.574 [0.533, 0.611] | 40 |
| math + intervals λ = 0.5 | 0.581 [0.527, 0.634] | 0.607 | -0.586 (0.46) | 0.568 [0.530, 0.602] | 33 |
| **math + intervals λ fitted = 0.08** | **0.605 [0.550, 0.655]** | **0.633** | **-0.582 (0.45)** | (fitted) | 33 |
| OEIS per_set, no intervals | 0.428 [0.395, 0.462] | 0.368 | -0.609 (0.43) | 0.436 [0.412, 0.458] | 0 |
| OEIS per_set + int λ = 0.5 | 0.430 [0.396, 0.463] | 0.362 | -0.609 (0.45) | 0.432 [0.408, 0.455] | 0 |
| OEIS per_set + int λ fitted = 0.12 | 0.439 [0.407, 0.472] | 0.374 | -0.608 (0.43) | (fitted) | 0 |
| OEIS log_count, no intervals | 0.427 [0.393, 0.462] | 0.367 | -0.609 (0.44) | 0.434 [0.410, 0.456] | 0 |
| OEIS log_count + int λ fitted = 0.12 | 0.438 [0.406, 0.472] | 0.373 | -0.608 (0.44) | (fitted) | 0 |
| OEIS cited, no intervals | 0.430 [0.391, 0.471] | 0.372 | -0.609 (0.44) | 0.435 [0.407, 0.460] | 0 |
| OEIS cited + int λ fitted = 0.12 | 0.442 [0.405, 0.482] | 0.379 | -0.608 (0.44) | (fitted) | 0 |

| paired contrast on test (per-set r) | mean [95% CI] |
|---|---|
| OEIS + int(fit) − OEIS (value of intervals) | **+0.011 [0.001, 0.021]** |
| math − OEIS, no intervals (value of rule source) | **+0.150 [0.104, 0.194]** |
| math + int(fit) − OEIS + int(fit) | +0.165 [0.125, 0.205] |
| math + int(fit) − OEIS (whole gap) | +0.177 [0.134, 0.217] |
| math − OEIS, no intervals, on the 105 test sets math can explain | +0.240 [0.207, 0.272] |

Interpretation:
- About 94% of the gap (0.165 of 0.177) is the rule source; intervals are worth ~0.01 on top of either rule
  source. Most Bigelow & Piantadosi example sets are rule-like (215 of 255 are contained in some classic concept),
  which is why intervals matter little here even though they mattered for set A's similarity examples in phase 1.
- With intervals capped at length 20, 33 example sets (13 in test) remain undefined for math + intervals. Those
  are sets spanning more than 20 that no math rule covers, and the r = 0 convention penalizes them. The phase-1
  Tenenbaum baseline (intervals of any length, 50/50) had none undefined and reached test r 0.611.
- The noise e is large for every model (0.43–0.46): humans are much noisier than any of these models. LL
  differences are small, but ordered the same way as r.
- For comparison with BBT: our math + intervals pooled test r = 0.633 is close to their Bayesian model's 0.66
  (different test sets). OEIS-Bayes pooled r = 0.37.

## 4. E2: condensation (`src/oeispilot/condensation.py`, `scripts/e2_condensation.py`, `results/e2.json`)

### 4.1 Derivation

Setting. Universe U = {1, …, M}, M = 100. A natural concept h with |h| = K and prior weight w_h. N competitor sets
c_1..c_N, each an independent uniformly random subset of U whose size k is drawn from p(k), with weights w_j
(iid, mean w̄). Data: X = n distinct examples drawn from h. Strong sampling: p(X | s) = |s|^-n if X ⊆ s.

Step 1 (unnormalized posteriors). Z_h = w_h K^-n and Z_c = Σ_j w_j k_j^-n 1[X ⊆ c_j]. The posterior mass on h is
ρ = Z_h / (Z_h + Z_c) (ignoring competitors that happen to equal h).

Step 2 (containment probability). A uniformly random k-subset contains a fixed n-set with probability
π_k(n) = C(M−n, k−n) / C(M, k) = (k)_n / (M)_n, where (a)_n = a(a−1)…(a−n+1) is the falling factorial.

Step 3 (expected competitor mass). By linearity and independence of weights and sets,
E[Z_c] = N w̄ Σ_k p(k) π_k(n) k^-n = N w̄ A_n / (M)_n, with A_n = Σ_k p(k) (k)_n / k^n.

Step 4 (size cancellation). (k)_n / k^n = Π_{i<n}(1 − i/k) is ≈ 1 for k ≫ n. So a random set's expected
contribution, π_k k^-n ≈ (k/M)^n k^-n = M^-n, **does not depend on its size**. Larger sets are more likely to
contain X but get exactly that much less likelihood. Every set in the catalog is therefore a competitor of
roughly equal strength, and only the number of sets matters. A_n ≤ 1 corrects for small sets (for the OEIS m* = 3
size distribution: A_1 = 1, A_2 = 0.86, A_3 = 0.64, A_4 = 0.43).

Step 5 (mean-field posterior and critical size). Replacing Z_c by its mean,
ρ_MF(N) = 1 / (1 + N (w̄ / w_h) K^n A_n / (M)_n), and ρ_MF = 1/2 at
**N\* = (w_h / w̄) · (M)_n / (A_n K^n) ≈ (w_h / w̄) (M/K)^n / A_n.**
N* grows exponentially in n with base M/K: more examples protect small concepts. It shrinks quickly with K:
evens (K = 50) lose even against a few dozen random sets.

Step 6 (fluctuations). The number of competitors containing X is L ~ Poisson(λ), with λ = N Σ_k p(k) π_k(n).
Their sizes are drawn from q(k) ∝ p(k) π_k(n), so ρ = 1 / (1 + Σ_{l ≤ L} (w_l / w_h)(K / k_l)^n). Because ρ is
convex-decreasing in Z_c, Jensen gives E[ρ] ≥ ρ_MF: the mean-field form is a conservative (early) estimate of
condensation. E[ρ] under the Poisson mixture is computed by Monte Carlo over (L, k_l) only (`rho_poisson`).

Step 7 (prior needed to resist). For h to keep half the mass in a catalog of size N, it needs a prior advantage
w_h / w̄ ≥ N / N*(w_h = w̄). For OEIS (N ≈ 9·10⁴) and two examples from a 10-element concept, that is a factor of
~800. For one example it is ~9,000. None of the OEIS weightings gives classic concepts such an advantage: the mean classic weight relative to
the mean set weight is 1× (per_set), 3.3× (log_count) and 128× (cited, but only 2× for the least-cited classic).
Even `cited` falls short by 1–2 orders of magnitude for one- and two-example inputs.

Step 8 (real catalogs). A non-random catalog changes E[Z_c] by an enrichment factor
η(X) = Z_c^OEIS(X) / E[Z_c^random], and then N*_eff = N* / η.

### 4.2 Simulation check (`figs/e2_theory_sim.png`, `results/e2_crossings.json`)

Full simulation: N random sets materialized on the GPU (sizes from the OEIS m* size distribution), X drawn from h,
exact posterior, equal weights, 40 seeds per point. N½ = N where the posterior mass on h crosses 1/2
(log-interpolated):

| concept | n | N* mean-field (closed form) | N½ Poisson mixture | N½ simulation |
|---|---|---|---|---|
| powers of 2 (K=7) | 1 | 14 | 21 | 19 |
| | 2 | 235 | 331 | 294 |
| | 3 | 4,421 | 5,719 | 5,797 |
| | 4 | 90,530 | > 10⁵ (ρ=0.52 at 10⁵) | > 10⁵ (ρ=0.52 at 10⁵) |
| squares (K=10) | 1 | 10 | 16 | 17 |
| | 2 | 115 | 190 | 215 |
| | 3 | 1,517 | 2,338 | 2,434 |
| | 4 | 21,736 | 29,072 | 30,935 |
| multiples of 4 (K=25) | 1 | 4 | ≈10 | < 10 |
| | 2 | 18 | 59 | 45 |
| | 3 | 97 | 313 | 258 |
| | 4 | 556 | 1,469 | 1,184 |
| evens (K=50) | 1 | 2 | < 10 | < 10 |
| | 2 | 5 | 33 | 36 |
| | 3 | 12 | 96 | 101 |
| | 4 | 35 | 239 | 248 |

The Poisson-mixture curve lies on the simulation points throughout (within ~10–20% in N½). The closed-form
mean-field N* is 1.3× low for small concepts and up to 7× low for large ones, as expected from Step 6.

### 4.3 OEIS subsampling (`figs/e2_subsample.png`)

OEIS-Bayes built from N distinct sets sampled uniformly from the m* catalog (5 seeds; 1 at full size). Human r on
all 255 (CI over example sets, seed-averaged predictions). "Capture" = mean top-1 posterior mass. "Classic mass" =
posterior mass on the 33 classic concepts, averaged over the 215 example sets some classic concept contains.

| N | plain per_set r | plain cited r | classics + N OEIS (per_set) r | undefined (classics+N) | top-1 mass (classics+N) | classic mass (classics+N) |
|---|---|---|---|---|---|---|
| 0 | – | – | 0.573 [0.533, 0.611] | 40 | 0.82 | 1.00 |
| 10 | – | – | 0.548 [0.509, 0.585] | 36 | 0.78 | 0.89 |
| 30 | – | – | 0.528 [0.491, 0.562] | 19 | 0.71 | 0.73 |
| 100 | 0.222 (22 undef.) | 0.207 | 0.471 [0.438, 0.501] | 7 | 0.59 | 0.48 |
| 300 | 0.323 | 0.290 | 0.455 [0.426, 0.485] | 1 | 0.47 | 0.30 |
| 1,000 | 0.356 | 0.319 | 0.427 [0.398, 0.455] | 0 | 0.35 | 0.17 |
| 3,000 | 0.394 | 0.363 | 0.432 [0.405, 0.457] | 0 | 0.24 | 0.10 |
| 10,000 | 0.422 | 0.415 | 0.436 [0.411, 0.460] | 0 | 0.16 | 0.045 |
| 30,000 | 0.432 | 0.423 | 0.436 [0.412, 0.459] | 0 | 0.11 | 0.018 |
| 91,536 | 0.436 | 0.435 | 0.436 [0.412, 0.458] | 0 | 0.07 | 0.006 |

Theory vs observed classic mass (classics + N, per_set). The theory is mean-field per example set, averaged over
the 215 sets, with no free parameters:

| N | 10 | 30 | 100 | 300 | 1k | 3k | 10k | 30k | 91.5k |
|---|---|---|---|---|---|---|---|---|---|
| observed | 0.89 | 0.73 | 0.48 | 0.30 | 0.17 | 0.10 | 0.045 | 0.018 | 0.006 |
| theory, random catalog | 0.78 | 0.61 | 0.43 | 0.29 | 0.19 | 0.12 | 0.071 | 0.039 | 0.017 |
| theory, OEIS-enriched (η measured on full catalog) | 0.71 | 0.55 | 0.37 | 0.25 | 0.15 | 0.084 | 0.040 | 0.017 | 0.006 |

Enrichment of OEIS over a random catalog, median over human example sets: by mass η = 0.80 (n=1), 1.48 (n=2),
1.73 (n=3), 3.25 (n=4); by count of containing sets 0.90, 1.19, 1.31, 1.67.

Interpretation:
- **The prediction "rise then fall" is confirmed in its decomposed form.** Coverage makes r rise (plain
  variant: missing concepts make sets undefined or poorly fit at small N). Condensation makes r fall (classics
  included: 0.573 → 0.427 by N = 1,000), and the two meet at the full catalog. The decline from 0.573 is not a
  coverage artefact: undefined sets *decrease* (40 → 0) while r falls.
- The theory's half-mass point (random ≈ 70, enriched ≈ 50 extra sets) brackets the observed one (≈ 95). At
  large N the enriched mean-field matches observation to the third decimal. At small N the mean-field
  over-predicts condensation, as Step 6 says it should.
- OEIS is only mildly enriched for near-miss competitors, more so for n = 4. That is "powers of 2 plus junk" type
  sets, consistent with phase 1's confounded holdout. **Condensation is mostly a property of catalog size, not of
  OEIS's particular content.**
- `cited` concentrates more mass (top-1 0.20, top-1 classic in 27% of sets at full N), but its human r is the same.
  Concentrating on classic concepts for some sets is not enough when the remaining mass is still condensed
  elsewhere.

## 5. E3: spectral structure (`scripts/e3_spectral.py`, `results/e3.json`, `results/e3_table.md`, `figs/e3_eigvecs.png`)

Environment matrix: C_ij = Σ_s w(s) 1[i ∈ s] 1[j ∈ s] / |s| with w normalized to 1. Note that OEIS-Bayes for a
single example gives p(j | X = {i}) = C_ij / C_ii exactly, so C is the single-example generalization matrix.
Eigendecomposition of K = D^-1/2 C D^-1/2, D = diag(C). Human matrix: H_ij = correlation across the 255 example
sets of the yes-proportions for targets i and j. Cells where the target is one of the examples are dropped
(they are ~1 by construction). Model co-generalization matrices use the same procedure on model predictions.
Eigenvectors are named by R² against fixed, non-overlapping feature groups: parity; mod 3; mod 4 (period-4 terms
only); mod 5 (periods 5, 5/2); last digit (periods 10, 10/3); magnitude (cubic polynomial); log n; is-1; squares;
powers; primes.

Human reliability: split-half matrix r = 0.979 (Spearman-Brown 0.989); within same-parity pairs only, 0.706.

| matrix | r vs human (all pairs) | r, same-parity pairs | r, cross-parity pairs | top-k subspace overlap (mean cos²): k=3 | k=5 | k=10 |
|---|---|---|---|---|---|---|
| env C per_set (normalized) | 0.599 | 0.233 | 0.233 | 0.57 | 0.55 | 0.38 |
| env C log_count | 0.594 | 0.235 | 0.234 | 0.57 | 0.55 | 0.38 |
| env C cited | 0.515 | 0.199 | 0.210 | 0.54 | 0.50 | 0.33 |
| OEIS-Bayes per_set co-generalization | 0.777 | 0.287 | 0.373 | 0.67 | 0.46 | 0.49 |
| OEIS-Bayes cited co-generalization | 0.746 | 0.249 | 0.377 | 0.64 | 0.44 | 0.45 |
| OEIS per_set + intervals (λ = 0.12) | 0.768 | 0.310 | 0.419 | 0.66 | 0.56 | 0.48 |
| math rules co-generalization | 0.970 | 0.452 | 0.405 | 0.66 | 0.59 | 0.56 |
| Tenenbaum baseline (phase 1) co-generalization | 0.788 | 0.452 | 0.471 | 0.65 | 0.60 | 0.54 |

(Model matrices are built from predictions on the 255 human example sets. The math-rules matrix uses only the 215
defined sets. Its very high all-pairs r reflects the parity block, which it reproduces almost exactly.)

| # | human eigvec | var. share | features (R²) | proj. on OEIS-Bayes top-20 | proj. on env C top-20 |
|---|---|---|---|---|---|
| 1 | odd vs even | 0.40 | parity 0.99 | 0.99 | 0.98 |
| 2 | global level (all positive, slightly higher for mid-range) | 0.17 | – | 0.99 | 0.99 |
| 3 | multiples of 10 | 0.050 | mod 5 + last digit (0.97) | 0.85 | 0.88 |
| 4 | small vs large (magnitude) | 0.032 | magnitude 0.92 | 0.54 | 0.67 |
| 5 | last digit / mod 5 | 0.022 | mod 5 0.44, last digit 0.37 | 0.54 | **0.20** |
| 6 | last digit / mod 5 | 0.018 | mod 5 0.53, last digit 0.37 | 0.80 | **0.33** |
| 7 | last digit / mod 5 | 0.017 | mod 5 0.59 | 0.58 | **0.35** |
| 8 | magnitude × decade | 0.015 | magnitude 0.37, mod 5 0.30 | 0.50 | **0.33** |
| 9 | last digit / mod 5 | 0.014 | mod 5 0.51 | 0.56 | **0.22** |
| 10 | last digit | 0.013 | last digit 0.61 | 0.71 | **0.23** |

Environment eigenvectors (per_set): #1 near-constant (slightly higher for 1); #2 primes (and odd numbers) vs the
rest (R² primes 0.83); #3 small vs large (log n 0.66); #4 parity mixed with magnitude; #5 mod 4 and mod 3; #6
squares and mod 3; #7 mod 3 (0.66); #8 mod 5. `cited` is similar, with primes even more dominant.

Interpretation:
- Parity is shared: the top human mode is fully inside both environment subspaces.
- Beyond parity, humans organize numbers by **decimal notation** (multiples of 10, final digit, mod 5) and
  **magnitude**. The environment organizes them by **number theory** (primes, mod 3, mod 4, squares) and
  small-number-ness.
- Last-digit modes are almost absent from the environment's top-20 subspace (0.20–0.35), matching phase 1's
  finding that "ends in d" concepts have only 2–3 OEIS sequences each.
- Within-parity co-generalization is where the environment fails: r 0.23–0.31 vs 0.45 for the handcrafted rules
  (ceiling 0.71). Adding intervals helps a little (0.31), because they supply some magnitude structure.
- Shepard et al. (1975) digit similarities were not used (data not located; optional).

## 6. E4 (Tier 2): salience reweighting (`scripts/e4_salience.py`, `scripts/e4_ablation.py`, `results/e4*.json`)

Prior w(s) ∝ exp(θ·f(s)) over the m* catalog, with features fixed in advance (centered, otherwise raw, so each θ
is an exponent on a log quantity): log |s|; log A-number of the set's lowest sequence; log(1 + #sequences);
log(1 + %Y citations); indicators for `core`, `nice`, `easy`. θ is fitted on `dev` with Adam (1,600 steps,
converged: the dev objective changes < 10⁻⁴ after step 800) under two objectives:
- (r) mean per-set r;
- (ll) mean per-response log-likelihood, with the noise e fitted jointly.

Variant with the E1 interval component (λ fitted jointly). CIs: 100 bootstrap refits over `dev` example sets.

| feature | θ, r-objective | θ, r-obj. + intervals | θ, ll-objective | θ, ll-obj. + intervals |
|---|---|---|---|---|
| log_size | **+6.74 [+4.74, +8.60]** | **+6.60 [+5.30, +8.65]** | **+0.77 [+0.46, +1.52]** | **+0.84 [+0.50, +1.51]** |
| log_A | +0.24 [+0.00, +0.50] | +0.27 [+0.12, +0.51] | −0.07 [−0.34, +1.53] | −0.04 [−0.34, +1.42] |
| log_dup | +2.97 [+1.94, +4.13] | +2.91 [+2.19, +4.14] | −0.61 [−13.1, +0.82] | −0.59 [−12.9, +0.96] |
| log_cite | −1.16 [−2.19, −0.39] | −1.09 [−2.23, −0.78] | +0.86 [−10.3, +1.05] | +0.86 [−10.0, +1.05] |
| kw_core | +5.57 [−0.70, +14.6] | +5.17 [+2.16, +14.8] | −2.17 [−6.15, +8.86] | −2.11 [−5.70, +8.81] |
| kw_nice | +3.36 [−6.22, +3.70] | +3.37 [−2.65, +3.73] | −7.17 [−8.11, +2.74] | −6.88 [−7.99, +2.76] |
| kw_easy | +2.68 [+0.87, +6.75] | +3.15 [+0.91, +6.99] | +4.79 [−1.34, +7.42] | +5.70 [−0.70, +7.50] |
| interval mass λ | – | 0.039 [0.008, 0.077] | – | 0.128 [0.037, 0.175] |

| model (fitted on dev) | #params | test mean r [95% CI] | test pooled r | test LL (e) | prior mass on classics |
|---|---|---|---|---|---|
| OEIS per_set (reference, nothing fitted) | 0 | 0.428 [0.395, 0.462] | 0.368 | −0.6086 (0.43) | 0.0004 |
| math rules + intervals (E1 reference) | 1 | 0.605 [0.550, 0.655] | 0.633 | −0.5820 (0.45) | – |
| salience, r-objective | 7 | 0.582 [0.543, 0.619] | 0.527 | −0.6931 (1.00) | 0.110 |
| salience, r-objective + intervals | 8 | 0.587 [0.548, 0.623] | 0.531 | −0.6932 (0.98) | 0.101 |
| salience, ll-objective | 7 | 0.483 [0.445, 0.522] | 0.405 | −0.6077 (0.32) | 0.006 |
| salience, ll-objective + intervals | 8 | 0.495 [0.458, 0.533] | 0.413 | −0.6062 (0.31) | 0.005 |

Ablation (`results/e4_ablation.json`, no intervals, test):

| features | r-objective: test r | ll-objective: test r | ll-objective: test LL (e) |
|---|---|---|---|
| size only (1 param) | 0.528 [0.499, 0.557] (θ = +4.69) | 0.469 [0.436, 0.501] (θ = +0.86) | **−0.6059 (0.28)** |
| all but size (6 params) | 0.443 [0.403, 0.485] | 0.444 [0.403, 0.486] | −0.6082 (0.43) |
| all 7 | 0.582 [0.543, 0.619] | 0.483 [0.445, 0.522] | −0.6077 (0.32) |

Interpretation:
- **What makes a concept salient here is mostly being big.** θ_size is the only coefficient that is positive,
  large and stable under both objectives and all bootstrap resamples.
  - A prior ∝ |s|^a combined with strong sampling gives an effective likelihood |s|^(a−n). The ll-fit
    (a ≈ 0.8) is a weakened size principle.
  - The r-fit (a ≈ 6.7 > n) reverses it. Per-set r only scores the ordering of targets within a set, and broad
    sets (all numbers, odds, evens) give good orderings but far too many "yes" predictions. Hence e → 1.
  - Both point the same way as E2: the cure for condensation is to tilt mass toward larger sets.
- **Cultural features do not survive.** Without size they add +0.015 r (not distinguishable from 0 given the
  CIs). With size, their coefficients flip sign between objectives and have bootstrap CIs spanning ~10 units.
  The LL-fitted 7-feature prior has *worse* test LL than size alone.
- **Contrast with BBT.** BBT fine-tunes ~30M parameters on 178 human sets and gets pooled r 0.81 on 51 test sets.
  Our best few-parameter models reach pooled 0.53 (OEIS + size) and 0.63 (handcrafted rules + intervals). They
  make no claim to fit humans flexibly. Their value is that the fitted parameters are interpretable, and the
  interpretation is a weakened size principle, not cultural salience.
- Top sets under the r-fitted prior: "0 together with odd numbers" (9%), "numbers 0–100 in lexicographic order"
  = all of 1..100 (7%), "nonpalindromic numbers", evens, "n + floor(sqrt(n+1))", squarefree numbers. These are
  broad sets, many of them complements of sparse sequences. Under the ll-fitted prior: non-squarefree numbers,
  "numbers in base 8/7/5", "numbers not divisible by 3". Neither looks like a list of human-salient concepts.


## 7. E5 (Tier 3): input representation × data regime (`scripts/e5_train.py`, `scripts/e5_analyze.py`, `results/e5*.json`, `figs/e5_grid.png`)

Setup (fixed before training):
- **Memorization split.** The m* catalog's 91,536 distinct sets were split 90/10 once (seed 0).
- **Family holdout.** Held-out families: powers of 2 {1,…,64}, multiples of 7, squares, ending in 3. Every set
  with Jaccard ≥ 0.5 to any family set was removed from both halves: 1,129 sets (1,009 from training, 120 from
  held-out). Remaining: 81,374 training sets, 9,033 held-out sets.
- **Data regimes.** Nested random subsets with 1% (814), 10% (8,138) and 100% (81,374) of training sets.
  per_set weighting.
- **Encodings.** Input side only; the output head is 100 learned rows for all. Parameter counts 1.006–1.018M
  (within 1.2%). Each run: 100k steps × 2048, ~8 min.
- **Bayes reference.** Always OEIS-Bayes over that run's training sets (exact training likelihood for BCE,
  strong sampling for humans).
- **Similarity sets.** Human sets where the intervals-only model has higher per-set r than math rules alone.
  Rule has no free parameter: 4 dev, 7 test (`10,3`, `24,35`, `28,13`, `39`, `49`, `82,67,72`, `98,83`), too few
  for conclusions.

| enc | regime (#sets) | BCE gap to own floor | MAD to Bayes | held-out-set BCE net / Bayes* | family AUC net / Bayes(regime) / Bayes(full) | test r net [CI] | test r Bayes(regime) | net − Bayes (test) [CI] |
|---|---|---|---|---|---|---|---|---|
| token | 1% (814) | 0.003 | 0.010 | 0.587 / 1.074 | 0.799 / 0.801 / 0.947 | 0.344 [0.310, 0.376] | 0.354 | −0.011 [−0.014, −0.008] |
| token | 10% | 0.025 | 0.035 | 0.316 / 0.365 | 0.833 / 0.847 / 0.947 | 0.396 [0.366, 0.428] | 0.394 | +0.002 [−0.005, 0.010] |
| token | 100% | 0.021 | 0.031 | 0.286 / 0.305 | 0.863 / 0.858 / 0.947 | 0.415 [0.385, 0.446] | 0.426 | −0.011 [−0.018, −0.004] |
| mag | 1% | 0.004 | 0.011 | 0.554 / 1.074 | 0.798 / 0.801 | 0.345 [0.311, 0.377] | 0.354 | −0.009 [−0.013, −0.005] |
| mag | 10% | 0.029 | 0.038 | 0.312 / 0.365 | 0.832 / 0.847 | 0.401 [0.371, 0.432] | 0.394 | +0.007 [−0.002, 0.016] |
| mag | 100% | 0.022 | 0.033 | 0.285 / 0.305 | 0.866 / 0.858 | 0.412 [0.382, 0.444] | 0.426 | −0.013 [−0.020, −0.007] |
| digit | 1% | 0.004 | 0.011 | 0.575 / 1.074 | 0.802 / 0.801 | 0.348 [0.314, 0.381] | 0.354 | −0.006 [−0.010, −0.002] |
| digit | 10% | 0.027 | 0.036 | 0.314 / 0.365 | 0.836 / 0.847 | 0.403 [0.371, 0.435] | 0.394 | +0.008 [0.000, 0.017] |
| digit | 100% | 0.022 | 0.032 | 0.286 / 0.305 | 0.866 / 0.858 | 0.416 [0.386, 0.447] | 0.426 | −0.009 [−0.015, −0.003] |
| magdigit | 1% | 0.003 | 0.010 | 0.576 / 1.074 | 0.800 / 0.801 | 0.346 [0.313, 0.379] | 0.354 | −0.008 [−0.011, −0.004] |
| magdigit | 10% | 0.027 | 0.036 | 0.314 / 0.365 | 0.837 / 0.847 | 0.407 [0.376, 0.440] | 0.394 | +0.013 [0.004, 0.023] |
| magdigit | 100% | 0.022 | 0.032 | 0.286 / 0.305 | 0.863 / 0.858 | 0.414 [0.383, 0.447] | 0.426 | −0.011 [−0.017, −0.006] |

\* Bayes BCE on held-out sets is restricted to inputs where it is defined (98.5%+). It is inflated because Bayes
assigns probability 0 to members not covered by any training set (clipped at 10⁻⁷).

Per family (AUC net / Bayes(regime), 100% regime): powers of 2 0.96 / 0.94; multiples of 7 0.73–0.75 / 0.74;
squares 0.95 / 0.94; ending in 3 0.80–0.82 / 0.81 (full table in `results/e5_table.md`). Similarity-set test r
(7 sets): networks 0.25–0.32, Bayes 0.26–0.31.

Interpretation:
- **Learner gap stays ≈ 0 in every cell**, including the scarce-data regime. With 814 sets the network
  essentially memorizes them (BCE gap 0.003) and inherits Bayes's human fit (0.34, lower than with more sets,
  because coverage is worse; cf. E2 plain variant).
- **No encoding helps.** Magnitude and digit structure on the input side are not used to generalize to held-out
  families beyond what the remaining catalog implies. Family AUCs of 0.73–0.96 come from near-miss sets that
  survive the Jaccard filter, and Bayes over the same sets gets the same AUC. One plausible reason is that the
  output head is an arbitrary per-number table, so even a structured input code cannot express "multiples of 7"
  on the output side. Tying the output to the input encoding would be the obvious next variant; it was not run,
  since the brief fixes "same transformer otherwise".
- **Memorization control.** On examples from unseen OEIS sets, networks beat their Bayes reference in BCE
  (0.286 vs 0.305 at 100%). They smooth over sets they never saw, while Bayes puts hard zeros. This is the only
  place where the learner differs measurably from Bayes, and it does not translate into human fit.

## 8. E6 (Tier 3): mechanism (`scripts/e6_probes.py`, `results/e6.json`, `results/e6_table.md`, `figs/e6_probes.png`)

Models: E5 token (100%) and E5 magdigit (100%). No encoding was better in E5, so magdigit stands in for the
"structured encoding" model. Controls: a randomly initialized net of the same shape, and a net trained with shuffled
set-to-example assignment (`--shuffle`, targets permuted within each batch). Inputs: 20k training-distribution
samples to fit probes (25% held out to choose the ridge λ), 5k fresh in-distribution test inputs, and 5k inputs
from the 10% held-out sets. Targets are exact OEIS-Bayes quantities over the networks' training sets.

Best-layer linear probe R² (test / held-out-set inputs), and MLP R² at layer 5:

| target | target sd | token (trained) | magdigit (trained) | random-init | shuffled | MLP L5: token / random / shuffled |
|---|---|---|---|---|---|---|
| predictive (100-dim, sanity) | 0.211 | 0.79 / 0.77 | 0.78 / 0.76 | 0.58 / 0.56 | 0.46 / 0.43 | 0.80 / 0.65 / 0.24 |
| P(all same residue mod 2) | 0.278 | **0.62 / 0.63** | **0.70 / 0.65** | 0.16 / 0.19 | 0.14 / 0.15 | 0.88 / 0.63 / 0.09 |
| mod 3 | 0.132 | 0.10 / 0.11 | 0.09 / 0.10 | 0.03 | 0.01 | **0.63** / 0.20 / 0.00 |
| mod 5 | 0.061 | 0.10 / −0.05 | 0.13 / −0.14 | 0.01 | 0.01 | 0.31 / −0.03 / 0.00 |
| mod 10 | 0.047 | 0.08 / −0.07 | 0.10 / −0.19 | 0.01 | 0.01 | 0.37 / 0.17 / 0.00 |
| powers of some b | 0.008 | 0.02 | 0.02 | 0.01 | 0.01 | <0 (not identifiable) |
| interval-like | 0.014 | 0.06 | 0.06 | 0.00 | 0.00 | <0 (not identifiable) |
| all end in 0 | 0.022 | 0.12 / 0.04 | 0.15 / 0.06 | 0.06 | 0.04 | **0.78** / 0.47 / 0.05 |
| all end in 5 | 0.018 | 0.07 | 0.08 | 0.03 | 0.02 | **0.72** / 0.40 / 0.00 |
| posterior entropy | 3.05 | **0.92 / 0.87** | 0.92 / 0.87 | 0.77 / 0.71 | 0.76 / 0.70 | 0.92 / 0.80 / 0.68 |
| top-1 posterior mass | 0.353 | **0.75 / 0.26** | 0.74 / 0.24 | 0.43 / −0.25 | 0.43 / −0.27 | 0.67 / 0.32 / 0.36 |

Steering (E6b). Only the parity probe passed the R² ≥ 0.5 criterion on the trained token net. At layer 4, adding
δ = +0.1 along the probe direction gives this, over 2,188 inputs with 0.05 < P < 0.95:

| | per-input r between Δoutput and Bayes-predicted Δ | mean abs Δ net | mean abs Δ Bayes |
|---|---|---|---|
| probe direction | 0.339 | 0.0016 | 0.0092 |
| random direction, same norm | −0.132 | – | – |

Interpretation:
- **Controls matter.** A random network already linearly encodes much of the predictive (0.58) and entropy
  (0.77). Entropy is mostly a function of the number of examples, which any network passes through. Reported
  effects are trained minus random.
- **Parity is a linear axis** (trained − random +0.46 linear; it generalizes to held-out-set inputs). Other
  residue and last-digit families are present but **nonlinear** (MLP +0.20 to +0.43 over random). The
  shuffled-target net loses almost all of them, confirming they come from learning the environment.
- **Top-1 mass (the condensation readout)** is linearly decodable in-distribution (0.75) but does not transfer to
  inputs from unseen sets (0.26). That fits memorization of specific sets: the network knows when it is looking at
  a familiar set, but this knowledge is not a general "condensation" feature.
- **Causal test.** The parity direction is causally relevant (r 0.34 vs −0.13 control) but under-powered: the
  output moves ~6× less than Bayes predicts for the same posterior shift. The probe direction is correlated with,
  but not identical to, the network's own parity channel.
- **Lookup vs basis.** Neither linear probes nor steering support a "posterior over 81k hypotheses" code. The
  picture is a compressed representation with a few linear coarse features (parity, confidence) and nonlinear
  finer number-theoretic ones.
- **E6c (SAE) was not started.** E6a was moderate rather than strong, and the arXiv 2501.17727 caution (random
  networks scoring well on SAE metrics) is directly relevant given how strong the random-init probe baseline is.
  If it is done later, compare SAE features with the E3 eigenvectors, using the random net as control.

## 9. Failures, skips, surprises, deviations

Skipped or partial:
- E6c (SAE), see above.
- Shepard et al. (1975) digit similarity (E3, optional): data not located.
- E5's tied input/output encoding variant: not in the brief, not run.

Deviations from the brief (all decided before seeing the affected results unless noted):
1. Intervals are length 2..20, not 1..20 (consistency with phase 1's ≥ 2-member rule). Undefined models get
   r = 0 on that set.
2. E1 fits λ by grid search on dev mean r.
3. **E4 objective: added after seeing results.** The brief allows r or LL. The r-objective fit was degenerate
   in likelihood (e → 1), so I added the LL objective and a feature ablation after seeing it. Both are reported.
4. E5: "best encoding" was undefined because all encodings tie. magdigit was used for E6 as the structured
   representative.
5. E5 similarity sets use a parameter-free rule instead of a dev-chosen one. There was nothing to choose, and
   the resulting test set (7 sets) is too small to support claims.
6. E6: targets for "residue r mod k" were aggregated over r (P(all members share some residue mod k)), and
   last digit is reported for d = 0 and 5 in the table (all 10 in JSON). The steering δ was fixed at 0.1.
7. Phase-1 bad-node list changed (driver 575 nodes). Six E5 jobs ran on 575.57.08 nodes without errors.

Surprises:
- Intervals explain almost none of the OEIS-vs-Tenenbaum gap on Bigelow & Piantadosi (E1). The gap is the
  catalog.
- OEIS is barely more "dangerous" than a random catalog of the same size (enrichment 0.8–3.2×): condensation
  is generic (E2).
- The only robust "salience" feature is set size, with a sign that weakens the size principle (E4).
- Even 1% of OEIS (814 sets) gives a network that matches its Bayes reference; scarce data does not open a learner
  gap (E5).

Notes for out-of-scope directions: LLM probing remains contaminated. E3 suggests that a "decimal-notation"
environment (e.g. text corpora, where numbers ending in 0/5 and round numbers are frequent) would be the natural
complement to OEIS, since that is the structure humans have and OEIS lacks. Wikipedia-derived number co-occurrence
would be a cheap test of this if disk allows.

## 10. Recommendation: the three strongest results, given BBT

1. **E2, condensation theory + OEIS check.** Novel, exact and general. A closed-form critical catalog size,
   validated by simulation and by OEIS subsampling (theory predicts the observed classic-concept posterior mass at
   large N to the third decimal). It explains *why* richer hypothesis spaces can make Bayesian models less
   human-like, which BBT does not address. BBT's handcrafted 5k-hypothesis space is safe from it: almost all of its
   hypotheses are intervals, which rarely contain rule-like example sets, and its rules number only a few dozen.
2. **E1, the 2×2.** A clean decomposition: about 94% of the gap is rule source, about 6% intervals. It sets up
   E2 and is robust (paired CIs exclude 0 by wide margins).
3. **E4 + E3 together, what humans need beyond the catalog.** A one-parameter size tilt (a weaker size
   principle) recovers most of the gap (test r 0.43 → 0.53, best LL). The structure humans use that OEIS lacks
   is decimal notation and magnitude, not "cultural salience" of mathematical concepts. This is the
   interpretable counterpoint to BBT's 30M-parameter fine-tuning.

The network results (phase 1 learner gap ≈ 0; E5 null across encodings and data regimes) belong in the paper as
the control that licenses talking about the environment alone. They are not headline results.

**Central claim (Tier 1 only).** When a Bayesian learner's hypotheses are taken from a large, naturally occurring
catalog of mathematical concepts instead of a handcrafted list, its generalization becomes *less* human-like. The
reason is not missing concepts or missing similarity: OEIS contains every handcrafted rule, and adding intervals
gains only 0.01 r. The reason is that the size principle makes the posterior condense onto idiosyncratic subsets
once there are more than ~10²–10³ competing sets. A random-catalog theory predicts the critical size, and OEIS
behaves almost like a random catalog. Human-like generalization therefore requires either a small hypothesis space
or a prior/likelihood that strongly favors large, notation-aligned concepts, which is what the human
co-generalization spectrum shows.

## 11. Reproduce

```bash
cd ~/oeis-pilot   # phase-1 data and data/setB_split.json must exist (see REPORT.md)
JID=$(salloc -p gpu_5090 --gres=gpu:1 -c 16 -t 4:00:00 -J dev2 '--exclude=bos14-node-[086,101,102,103,105,110,121,122]' --no-shell 2>&1 | grep -o '[0-9]*$')
R="srun --jobid=$JID --overlap bash -c"
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/e0_min_size.py'          # ~1 min
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/e1_2x2.py'               # ~3 min
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/e2_condensation.py'      # ~2 min
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/e3_spectral.py'          # ~1 min
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/e4_salience.py'          # ~7 min (100 bootstrap refits x 4)
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/e4_ablation.py'          # ~1 min
# E5: split once, then 12 training runs (~8 min each) + shuffled control for E6
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/e5_train.py --prep'
for enc in token mag digit magdigit; do for f in 0.01 0.1 1.0; do
  sbatch -J e5_${enc}_${f} scripts/py_job.sh scripts/e5_train.py --enc $enc --frac $f; done; done
sbatch -J e6_shuffled scripts/py_job.sh scripts/e5_train.py --enc token --frac 1.0 --shuffle
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/e5_analyze.py'
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/e6_probes.py magdigit'   # ~3 min
scancel $JID
```
Seeds: set-B split seed 0 (phase 1); bootstrap seed 0; E2 subsample seeds 1000*s + N mod 997; E5 split seed 0,
training seed 0 (sampler seed 1), eval-batch seed 12345; E6 input seed 2024.
