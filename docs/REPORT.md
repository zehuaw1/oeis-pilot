# OEIS number-game pilot: report

Date: 2026-11-01. Data snapshot: OEIS `stripped.gz` / `names.gz` of 2026-11-01, `oeis/oeisdata` shallow clone
of the same day, Bigelow & Piantadosi (2016) set B from Harvard Dataverse (doi:10.7910/DVN/A8ZWLF).
Everything ran on one RTX 5090 dev node plus 9 single-GPU Slurm jobs. All seeds = 0 (held-out batch seed 12345,
set-B split seed 0).

## 1. Bottom line

**(Q1) Classic concepts are lost.** After restricting to 1..100 and deduplicating, the environment has
94,228 distinct sets from 181,784 "complete" sequences. Its mass is dominated by tiny sets made of the first terms
of fast-growing sequences: 19% of sequences collapse to 2-element sets (mostly {1, k}), 52% to sets of size ≤ 4,
and 62% of sequences contain 1. All 34 classic math concepts together carry 0.04% (`per_set`) to 4% (`cited`) of
prior mass. Interval-like sets carry ~0.2–1.4%. Restriction to 1..100 does merge sequences into common sets
(odds = 15 sequences, powers of 2 = 174), but it merges the "{1,k}" junk far more (853 sequences → {1,11}).

**(Q2) The weighting matters less than the hypothesis space.** On 255 held-out-style set B example sets, all
OEIS weightings sit at mean per-set r ≈ 0.42–0.44 (`early_A` lower at 0.36). The Tenenbaum baseline gets 0.60,
and the human split-half ceiling is ≈ 0.70. `per_set` (uniform over distinct sets) and `log_count` are best and
were chosen for training, using only the set-B "select" half. The best variant on set A (8 sets only) is
`cited + 25% intervals` (pooled r 0.918 vs baseline 0.955). The main failure is not the weighting: the size
principle hands the posterior to idiosyncratic small OEIS sets that happen to contain the examples (e.g. `16,8,2,64`
→ A080095 = {2,8,16,64}; `25,4,36,81` → "squares with exactly one even digit"). And OEIS has almost no intervals,
so similarity-type sets (`16,23,19,20`) fail unless intervals are mixed in.

**(Q3) The networks approach but do not reach OEIS-Bayes, and are no closer to humans.** With 100k steps × 2048
samples, held-out BCE gaps to the Bayes floor are 0.032 / 0.019 / 0.016 (S / M / L, `per_set`). Mean absolute
difference to the exact OEIS-Bayes predictive on the human example sets is 0.032 / 0.020 / 0.017. Longer runs (4× for M, 2× for L, §5.3) close only ~10% of the remaining gap. On set B the networks match their OEIS-Bayes target
almost exactly (mean per-set r 0.424 vs 0.425 for M/L; no significant per-set difference on math-consistent or
non-math sets). So within this budget there is **no sign that capacity limits push the network toward humans**. On
set A the M/L nets score higher (pooled r 0.81 vs 0.75), but that comes almost entirely from one example set
(`16,23,19,20`: r 0.87 vs 0.62), and set A has only 8 sets. Model size helps fit to OEIS-Bayes (S → M is a large
step, M → L small) and does not systematically change human fit.

## 2. Step 1: restricted OEIS environment

| quantity | value |
|---|---|
| sequences parsed (`stripped.gz`) | 400,906 |
| dropped as `dead` (keyword) | 1,967 |
| complete (max listed term > 100 and nondecreasing, or `fini`+`full`) | 233,091 |
| incomplete | 165,848 |
| complete with < 2 members in 1..100 (dropped) | 51,307 |
| complete sequences kept | 181,784 |
| **distinct complete sets** (main environment) | **94,228** |
| distinct sets, complete + incomplete (variant `ALL`) | 177,652 (334,592 sequences) |

Keywords and `%Y` cross-references came from the `oeis/oeisdata` repo. Only `seq/` was checked out (1.6 GB) because
`/home` is 99% full; the b-files were skipped.

Set-size histogram (`figs/step1_sizes.png`): distinct complete sets by size: 2: 2,692; 3: 7,556; 4: 10,216;
5: 10,189; 6–10: 27,421; 11–20: 17,661; 21–50: 15,026; 51–100: 3,467. 85% of distinct sets come from exactly
one sequence.

Spot checks (all correct): A000040 primes (25 members), A000290 squares {1,4,…,100}, A000079 powers of 2
{1,2,4,8,16,32,64}, A005843 evens (50), A005408 odds (50), A000045 Fibonacci {1,2,3,5,8,13,21,34,55,89},
A000578 cubes {1,8,27,64}, A000217 triangular (13), A000142 factorials {1,2,6,24}, A008585 multiples of 3 (33),
A001358 semiprimes (34). **Truncation pitfall in action:** A000027 (positive integers) lists terms only up to 77,
so it is *incomplete* and absent from the main environment. A010051 (characteristic function of primes) is
non-monotone and correctly excluded.

## 3. Step 2: the distribution by hand

**Top 50 sets by duplicate count** (`results/step2_top50.md`): 39 of the top 50 are 2-element sets {1, k} (or
{2,16}), and the rest are 3-element sets like {1,2,6,24} (factorials, rank 6), {1,2,12}, {1,3,19}, {1,10,100}. These
are the first terms of fast-growing combinatorial sequences ("Number of 1-factorizations of K_{2n}", "Powers of 14",
"Stirling numbers S(n,5)"). No set a lay person would call a number concept appears in the top 50 except
factorials. This is an artefact of restricting to 1..100: any super-exponential sequence contributes {1, a(1)}.

**Classic concepts** (`results/step2_classic.md`, rank (normalized weight); `per_set` ties all present sets at
rank 1):

| concept | #seqs | per_sequence | log_count | early_A | keyword | cited |
|---|---|---|---|---|---|---|
| powers of 2 (incl. 1) | 174 | 51 | 51 | 28 | 25 | **3** |
| powers of 10 {1,10,100} | 182 | 47 | 47 | 616 | 23 | 42 |
| primes | 63 | 192 | 192 | 616 | 94 | **1** |
| squares | 32 | 425 | 425 | 284 | 255 | 9 |
| cubes | 28 | 507 | 507 | 616 | 528 | 35 |
| odds | 15 | 1005 | 1005 | 284 | 528 | 30 |
| evens | 6 | 2617 | 2617 | 616 | 2267 | 66 |
| multiples of 3 … 12 | 3–45 | 281–5119 | same | 284–616 | 229–4635 | 233–1801 |
| ends in d (d=1..9) | 2–3 | 5119–7371 | same | **0 weight** | 1501–2267 | 1301–7696 |
| total mass, 34 classic concepts | | 0.6% | 0.1% | 0.8% | 0.9% | 4.1% |

All 34 classic concepts are present as sets (powers of k with 1 included; the variants without 1 are also present
but rarer). `cited` is the only weighting that puts the textbook concepts at the top (primes #1, powers of 2 #3,
squares #9). "Ends in d" concepts barely exist in OEIS (2–3 sequences each, none with A ≤ 10000).

**Intervals.** Only 146 of the 4,950 possible intervals [a,b] (b > a) occur as complete sets, 105 of them of
length ≤ 20. Most are {1..k} or {k, k+1}. Interval mass: 0.7% (`per_sequence`), 0.15% (`per_set`), 1.4%
(`early_A`). Consequence: pure OEIS-Bayes cannot produce graded similarity around the examples. For
`60,52,57,55` it falls back to arbitrary sets that happen to cover the examples, e.g. A043084 = {1,6,51..60},
which gives a flat ~0.3 floor everywhere instead of a bump (`figs/step3_signature.png`).

**Judgment:** raw OEIS is usable as an *environment for rules*: every classic rule concept exists, and rule-like
example sets get the right top predictions. But as a *prior* it is badly mis-shaped. It is dominated by {1,k}
fragments and by thousands of idiosyncratic sets that win under the size principle. It has no similarity
component.

## 4. Step 3: weightings and OEIS-Bayes vs humans

Priors: the six weightings over the complete environment; each mixed with a uniform prior over intervals of
length 2..20 at 25/50/75% interval mass; the `ALL` (complete + incomplete) variant for three weightings; and the
Tenenbaum baseline (34 math concepts, 50%, uniform + all 4,950 intervals of length ≥ 2, 50%, uniform). `early_A`
= sequences with A-number ≤ 10000 only. `keyword` = sequences with `core`, `easy` or `nice`. `cited` = sum over
the set's sequences of the number of distinct non-dead entries whose `%Y` lines cite them. Likelihood = strong
sampling |s|^-n unless marked `[train-lik]` (see §5). Intervals of length 1 were excluded everywhere, to match the
"≥ 2 members" rule for OEIS sets; this was fixed before any evaluation.

No model was undefined on any set-A or set-B example set, except the reference-only rows (`tenenbaum_math_only`:
40 set-B sets undefined; `intervals_le20_only`: 177). The full table with all variants is
`results/step3_table.md`, and per-set set-A correlations are in `results/step3_setA_perset.md`.

| prior | A pooled r | A mean r | B mean r | B pooled r | B mean LL | B-heldout mean r |
|---|---|---|---|---|---|---|
| **Tenenbaum baseline** | **0.955** | **0.944** | **0.602** | 0.573 | -0.941 | **0.611** |
| per_sequence | 0.765 | 0.797 | 0.424 | | -0.780 | 0.420 |
| per_set | 0.769 | 0.792 | 0.436 | 0.394 | -0.731 | 0.428 |
| log_count | 0.771 | 0.796 | 0.433 | 0.391 | -0.745 | 0.426 |
| early_A | 0.638 | 0.733 | 0.359 | | -0.836 | 0.357 |
| keyword | 0.679 | 0.751 | 0.435 | | -0.773 | 0.433 |
| cited | 0.738 | 0.776 | 0.434 | | -0.778 | 0.430 |
| per_set + int50 | 0.885 | 0.844 | 0.432 | | -0.763 | 0.429 |
| cited + int25 | 0.918 | 0.917 | 0.443 | | -0.788 | 0.443 |
| cited + int50 | 0.905 | 0.861 | 0.433 | | -0.814 | 0.435 |
| ALL:per_set (incl. incomplete) | 0.783 | 0.791 | 0.426 | | -0.696 | 0.415 |
| *ref: constant 0.5* | | | – | – | -0.693 | |
| *ref: constant = human base rate 0.318* | | | – | – | -0.625 | |
| *ref: human split-half (Spearman-Brown)* | | | ≈0.70 | | | |
| *ref: human p(yes) itself (in-sample)* | | | 1 | 1 | -0.453 | |

Interpretation:
- **Set A** (8 sets, so weak evidence): pure OEIS-Bayes fits rule sets well (r 0.92–0.99) but fails on
  similarity sets (`16,23,19,20` r 0.66, `98,81,86,93` r 0.46). Mixing in intervals fixes those (→ 0.93–0.96) but
  hurts single-example sets (`[16]` r 0.84 → 0.53 at 50%). With one example, size-2 intervals like {16,17}
  dominate under the size principle.
- **Set B** (255 sets): all OEIS priors are far below the baseline on per-set r (0.42–0.44 vs 0.60; ceiling
  ~0.70), and mixing in intervals barely moves set B (+0.01). The held-out half agrees with the full set to
  within 0.01.
- **Log-likelihood is not informative here.** Every model is worse than a constant at the human base rate,
  because all of them are overconfident (clip at 0.01/0.99) and humans say "yes" to ~32% of targets. OEIS priors
  beat Tenenbaum on LL only because they are less sharp. I'd use per-set r (and a lapse-rate model if LL is
  wanted later), not raw LL, for decisions.
- The `ALL` variant (adding incomplete sets) changes little: per-set r −0.01, LL slightly better.

Selection for Step 4 (`results/step3_selection.json`): pure OEIS schemes ranked by mean LL on the set-B *select*
half → `per_set`, `log_count` (same top 2 by mean r). Mixes were not trained because the question is about the
OEIS environment itself.

Plots: `figs/step3_signature.png` (baseline, per_set, log_count, per_set+int50 on `16,8,2,64`, `23,16,19,20`,
`60,52,57,55`, `25,4,36,81`). For `16,8,2,64` OEIS-Bayes gives 2, 8, 16, 64 ≈ 1 but **4 and 32 only ≈ 0.35 and
0.26** (humans 0.92, 0.83). Most posterior mass goes to smaller sets that contain the four examples
(A080095 {2,8,16,64} alone takes 8%).

## 5. Step 4: networks

### 5.1 Setup
- Training data generated on the GPU on the fly: s ~ w(s), n = min(U{1..6}, |s|), n distinct uniform members,
  target = membership vector of s.
- Model (`src/oeispilot/model.py`): learned embeddings for 1..100, no positional encoding, CLS token,
  pre-LN transformer encoder (GELU, FF = 4d, no dropout), 100 independent sigmoids, BCE over all 100 outputs.
  Sizes: S d=64 L=2 (0.11M params); M d=128 L=5 (1.02M); L d=320 L=8 (9.93M).
- AdamW (lr 1e-3, wd 0.01, β2 0.98), 1k warmup, cosine to 10%, batch 2048, bf16 autocast, 100k steps
  (205M samples). Seeds 0.
- **Exact Bayes floor.** The network's loss minimizer is *not* strong sampling |s|^-n. The sampler draws
  distinct examples and caps n at |s|, so the exact likelihood is p(n|s)/(|s|)_n (falling factorial; p(n|s) =
  (7−n)/6 when |s| = n < 6, else 1/6). I implemented both (`likelihood="train"` vs `"strong"` in
  `oeispilot.bayes.predictive`). On the 20k-sample held-out batch the exact version scores BCE 0.2487 vs 0.2557
  for strong sampling (`per_set`), confirming it is the right target. "Bayes floor" and "MAD to Bayes" below use
  the exact version. On humans the two differ slightly (exact is ~0.01–0.02 worse in r).

### 5.2 Results (`results/step4_table.md`, `results/step4.json`)

| model | params | wall (min) | held-out BCE | Bayes floor | MAD to Bayes, held-out | MAD to Bayes, set-B examples | A pooled r | A mean r | B mean r | B LL | B-heldout r |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tenenbaum (ref) | | | | | | | 0.955 | 0.944 | 0.602 | -0.941 | 0.611 |
| per_set OEIS-Bayes [strong] | | | | | | | 0.769 | 0.792 | 0.436 | -0.731 | 0.428 |
| per_set OEIS-Bayes [exact/train] | | | | 0.2486 | 0 | 0 | 0.749 | 0.774 | 0.425 | -0.780 | 0.417 |
| per_set net S | 0.11M | 4.3 | 0.2804 | 0.2486 | 0.042 | 0.032 | 0.731 | 0.717 | 0.410 | -0.774 | 0.407 |
| per_set net M | 1.02M | 7.8 | 0.2671 | 0.2486 | 0.030 | 0.020 | 0.814 | 0.824 | 0.423 | -0.767 | 0.418 |
| per_set net L | 9.93M | 26.1 | 0.2645 | 0.2486 | 0.027 | 0.017 | 0.791 | 0.808 | 0.424 | -0.775 | 0.416 |
| log_count OEIS-Bayes [strong] | | | | | | | 0.771 | 0.796 | 0.433 | -0.745 | 0.426 |
| log_count OEIS-Bayes [exact/train] | | | | 0.2243 | 0 | 0 | 0.751 | 0.779 | 0.421 | -0.802 | 0.415 |
| log_count net S | 0.11M | 3.6 | 0.2522 | 0.2243 | 0.037 | 0.032 | 0.758 | 0.757 | 0.406 | -0.800 | 0.403 |
| log_count net M | 1.02M | 7.8 | 0.2411 | 0.2243 | 0.026 | 0.019 | 0.788 | 0.797 | 0.418 | -0.793 | 0.416 |
| log_count net L | 9.93M | 26.3 | 0.2388 | 0.2243 | 0.024 | 0.017 | 0.781 | 0.807 | 0.420 | -0.798 | 0.416 |

### 5.3 Longer training (`per_set`, same hyperparameters, longer cosine schedule)

| model | steps | wall (min) | held-out BCE | gap to floor | MAD to Bayes, held-out | MAD to Bayes, set-B examples | A pooled r | B mean r | B-heldout r |
|---|---|---|---|---|---|---|---|---|---|
| net M | 100k | 7.8 | 0.2671 | 0.0185 | 0.030 | 0.020 | 0.814 | 0.423 | 0.418 |
| net M-long | 400k | 30.9 | 0.2654 | 0.0168 | 0.027 | 0.017 | 0.803 | 0.423 | 0.416 |
| net L | 100k | 26.1 | 0.2645 | 0.0159 | 0.027 | 0.017 | 0.791 | 0.424 | 0.416 |
| net L-long | 200k | 52.5 | 0.2628 | 0.0142 | 0.025 | 0.015 | 0.763 | 0.424 | 0.416 |

4× more steps for M closes only ~10% of its gap, and 2× more for L closes ~11%. Convergence to OEIS-Bayes is slow,
roughly logarithmic in compute, at these sizes and this learning rate. Human fit on set B does not move at all, and
the set-B split test still shows no net-vs-Bayes difference (all p > 0.1). Set-A pooled r *drops* slightly as nets
get closer to Bayes, consistent with the set-A gain in §5.2 being a not-yet-converged artefact. The remaining gap is
plausibly memorization of tens of thousands of rare single-sequence sets, which a 1–10M-parameter net learns slowly.


- **Distance to OEIS-Bayes** shrinks with size (S → M large, M → L small) but no model reaches the floor in
  100k steps. Training curves (`figs/step4_curves.png`) are still sloping down, and train loss ≈ held-out loss,
  so this is under-training, not overfitting.
- **Human fit vs OEIS-Bayes.** Set B: networks ≈ their exact OEIS-Bayes target (0.418–0.424 vs 0.425 for
  `per_set`). Splitting set B into the 215 example sets that some classic math concept covers and the 40 it
  doesn't (`results/step4_split.json`): no network differs from Bayes on either group (Wilcoxon p > 0.25
  everywhere; the share of sets where the net is better is 0.45–0.55). Set A: M and L nets score higher than
  Bayes (pooled 0.79–0.81 vs 0.75). The gain is almost all from `16,23,19,20` (net M r 0.87, Bayes 0.62), where
  the networks put a broader bump on 10–30 (`figs/step4_signature.png`). One set out of 8, and it does not
  replicate on set B, so I would not claim a similarity bias from it.
- **Size:** human fit does not improve monotonically with size (M ≥ L on set A; tied on set B). S is worse on
  everything.

### 5.4 Held-out concept: powers of 2 (`results/step4_holdout.json`, `figs/step4_holdout_pow2.png`)

Rule: remove every set whose symmetric difference from {1,2,4,…,64} or {2,4,…,64} is ≤ 1. That removed 42 of
94,228 `per_set` sets. A net of size M was retrained (`per_set`, 100k steps, held-out BCE 0.2677 vs floor 0.2477)
and tested on `16,8,2,64`:

| p(y in C) | 4 | 32 | 1 | mean over non-powers-of-2 |
|---|---|---|---|---|
| humans (set A) | 0.92 | 0.83 | – | ~0.05–0.30 |
| OEIS-Bayes, full | 0.35 | 0.26 | 0.30 | 0.012 |
| OEIS-Bayes, powers of 2 removed | 0.23 | 0.18 | 0.26 | 0.013 |
| net M, full | 0.50 | 0.43 | 0.35 | 0.015 |
| net M, powers of 2 removed | 0.37 | 0.30 | 0.25 | 0.011 |

Removing the concept lowers 4 and 32 by about a third for both Bayes and the network, but both still rate them
~20–30× above non-members. That is because sets at distance ≥ 2 from powers of 2 remain, e.g.
{2,4,8,16,48,64} and {1,2,5,8,16,32,64}; the top remaining hypothesis is A080095 {2,8,16,64}. So OEIS-Bayes *can* still partly predict powers of 2 here, and this
rule does not isolate generalization. The network sits ~0.12–0.15 above its Bayes target on 4 and 32 in *both*
conditions, so it is not an effect of the holdout. A cleaner test would remove every set with ≥ 4 powers of 2 and
compare to a matched control concept.

## 6. Recommendation

1. **Environment:** complete sets, but **filter or reweight the {1,k}-style fragments**. For example, require
   ≥ 3 members, or drop sequences whose second listed term > 100 is reached within 3 terms. This should be fixed a
   priori (it is about the restriction artefact, not about human fit). The `ALL` variant adds noise without
   clear benefit.
2. **Weighting:** `per_set` or `log_count` for the main OEIS-Bayes / network comparison (best on the set-B select
   half, and they behave identically downstream). Keep `cited` as a secondary environment: it is the only scheme
   whose top sets look like human concepts (primes, powers of 2, Fibonacci, triangular, squares), and it is best on
   set A when mixed with intervals.
3. **Similarity is missing and must be added explicitly** (an interval component, or a magnitude-similarity
   environment) if the network is to be compared with humans on similarity sets. OEIS alone cannot supply it.
4. **Training:** the networks have not converged to the Bayes floor, and extra steps help only slowly (§5.3). Before
   reading the learner gap as an architecture effect, try a higher learning rate / larger batch for L, or report the
   gap as a function of compute. For the probing phase, M (1M) is
   the sweet spot: almost as close to Bayes as L at a third of the cost.
5. **Evaluation:** use set B per-set r with the split-half ceiling (≈ 0.70) as the main metric, and report LL
   only with a lapse/noise parameter fitted on the select half.

## 7. Failures, skips, surprises

- Nothing skipped: keywords and `%Y` cross-references were obtained from `oeis/oeisdata` (sparse checkout of
  `seq/` only, 1.6 GB + 383 MB git objects; the full checkout with b-files would not fit on the 99%-full `/home`).
  Set B was obtained (272,700 responses, 255 sets, 606 subjects).
- First clone attempt: a full checkout failed partway (disk); fixed with a sparse checkout.
- **Surprise 1:** the dominant OEIS "concepts" in 1..100 are {1, k} pairs from fast-growing sequences.
- **Surprise 2:** size-principle OEIS-Bayes is undermined by idiosyncratic small sets (A080095, "squares with
  exactly one even digit"), which lowers generalization to 4 and 32 for powers of 2.
- **Surprise 3:** the loss minimizer of the specified training process is not strong sampling (falling
  factorial + n-capping). It matters for the floor (0.007 BCE), less for human fit.
- **Surprise 4:** every model's set-B LL is worse than predicting the base rate. Raw LL rewards hedging.
- Correlation is lenient on rule sets: OEIS-Bayes gets r ≈ 0.97 on `16,8,2,64` while missing 4 and 32 badly. Set A
  correlations should not be read as "fits humans".
- Set B ratings include targets that are themselves examples (as in set A); nothing was excluded.

**Notes for the probing phase:** the CLS representation `z` is exposed via `model(tokens, return_hidden=True)`.
Posterior structure to probe for: posterior mass on (a) the exact OEIS set, (b) classic concepts, (c) set size.
These can be computed exactly per input with `oeispilot.bayes.predictive(..., return_logZ=True)`. The networks
systematically over-generalize relative to Bayes on near-miss members (4, 32 above), which may show up as
smoother, lower-rank posterior codes. Because 85% of sets are single-sequence and many are tiny, probes should be
weighted by prior mass or restricted to frequent sets.

## 8. Reproduce

```bash
cd ~/oeis-pilot
# data (raw/ holds untrusted downloads only)
mkdir -p raw/bigelow && (cd raw && curl -sSLO https://oeis.org/stripped.gz && curl -sSLO https://oeis.org/names.gz)
(cd raw && git clone --depth 1 --no-checkout https://github.com/oeis/oeisdata.git && cd oeisdata && git checkout HEAD -- seq)
curl -sSL -o raw/bigelow/numbergame_data.tab "https://dataverse.harvard.edu/api/access/datafile/2696204?format=original"
uv sync                                           # numpy, scipy, pandas, matplotlib, torch 2.11 (cu128)
# get a GPU node (bos14): salloc -p gpu_5090 --gres=gpu:1 -t 4:00:00 -J dev --no-shell; JID=...
R="srun --jobid=$JID --overlap bash -c"
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/step1_build_env.py'      # ~1 min (8 procs)
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/step2_inspect.py'
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/step3_bayes.py'          # ~20 s on GPU
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/step3_refs.py'
$R 'cd ~/oeis-pilot && for a in "--scheme per_set" "--scheme log_count" "--scheme per_set --holdout_pow2"; do .venv/bin/python scripts/step4_train.py $a --prep_only; done'
for sc in per_set log_count; do for sz in S M L; do sbatch -J ${sc}_${sz} scripts/train_job.sh --scheme $sc --size $sz --steps 100000; done; done
sbatch -J nopow2_M scripts/train_job.sh --scheme per_set --size M --steps 100000 --holdout_pow2
sbatch -J per_set_M_long scripts/train_job.sh --scheme per_set --size M --steps 400000 --max_minutes 58 --name per_set_M_long
sbatch -J per_set_L_long scripts/train_job.sh --scheme per_set --size L --steps 200000 --max_minutes 58 --name per_set_L_long
$R 'cd ~/oeis-pilot && .venv/bin/python scripts/step4_eval.py && .venv/bin/python scripts/step4_split_analysis.py'
.venv/bin/python scripts/diag_posterior.py per_set "16,8,2,64"           # top posterior hypotheses
```

Layout: `src/oeispilot/{env,bayes,human,metrics,model}.py` (importable package), `scripts/` (one script per
step), `data/` (built environment, caches, set-B split), `results/` (JSON + markdown tables), `figs/`, `runs/`
(per-run config.json, metrics.jsonl, model.pt, preds.npz), `logs/` (Slurm logs with hostnames).
