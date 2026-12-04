# Haiku as a number-game participant: is it Bayesian, and does it use a size principle?

Date: 2026-11-30/12-01. Model: `claude-haiku-5-5` only (pinned; served model recorded on every call — all
21,913 successful calls — 1,213 pilot + 20,700 main — were served by it). Human data: Bigelow & Piantadosi (2016), 600 participants.
Code: `scripts/e9_api/`. Raw calls: `data/e9_api/{pilot,main}.jsonl` (append-only). Results: `results/e9_*.json`.
Figure: `figs/e9_haiku.png`. Total API cost ≈ $5.

## Bottom line

1. **Haiku's judgments are not Bayesian under any prior, in either mode.** The exchange-rate test — which
   holds for every prior over every hypothesis space, with any sampling assumption that treats all members of
   a concept alike — rejects for quick answers (ratio 2.69, p = 0.005) and for deliberate answers (ratio 5.22,
   p = 0.005). Both survive every robustness check: simulated response slips cannot produce it, and it holds
   when extreme (near 0 / 100%) judgments are excluded.
2. **The violation has a recognisable shape: the example evokes the category it looks typical of.** Shown 5,
   Haiku picks "odd numbers" over "primes" 31 to 7; shown 89 it picks primes 45 to 4. Shown 1 it picks odds
   over squares 46 to 3; shown 81, squares 37 to 3. Bayes requires these odds to be identical whichever shared
   example is shown (rule-level test: Q/df 3.88 vs a Bayesian 95th percentile of 0.69, p = 0.005).
3. **Humans show the same specific violation.** Their overall test is underpowered (~10 responses per
   judgment) and does not reject, but the pre-specified "divides" direction — generalising from a factor to
   a multiple is easier than the reverse, beyond what any prior allows — is significant in humans
   (+0.111; participant-level bootstrap [0.024, 0.156]; 4 SD outside its Bayesian null) as in Haiku's quick
   mode (+0.357, 21 SD).
4. **Both Haiku and humans apply a size principle.** Excess narrowing beyond the no-size-principle prediction,
   after dropping answers that name nothing beyond the shown examples (see §4): humans 0.169 [0.139, 0.200],
   Haiku quick 0.138 [0.116, 0.161], Haiku thinking 0.100 [0.077, 0.123] (0 = none). For thinking mode the strength is measurable from exact rules: **β = 1.53 [1.04, 2.24]**
   (strong sampling = 1). Per-pair narrowing tracks humans for quick mode (r = 0.39 [0.11, 0.60]) but not for
   thinking mode (r = 0.07).
5. **Quick answering resembles people; thinking does not.** Quick mode matches human noise level
   (split-half reliability 0.655 vs humans 0.649) and fits humans better (r 0.579 vs 0.458 in the pilot);
   thinking makes Haiku nearly deterministic (reliability 0.97; 41% of judgments all-or-none) and its
   per-pair narrowing no longer tracks humans.

**What this means for the project.** The standard Bayesian account of the number game makes two claims that
can now be separated. The *size principle* survives: both people and the model narrow their generalisation
when an already-believed example is added, beyond what any prior can produce. The *fixed hypothesis space*
does not: which rules are entertained depends on the example shown, so no single prior describes the
behaviour. A Bayesian account can only be rescued by giving up uniform sampling — e.g. a learner who
believes examples are chosen to be typical of the concept (pedagogical sampling) — even though the task
told participants the examples were drawn at random.

## 1. Method

**Participants.** One API call = one participant: shown the examples (task wording follows the human
instructions), it answers for all 100 numbers in a fresh random order via structured output
(`{"yes": [...]}`). The API no longer accepts a temperature setting; every call samples at the model default.
- *quick*: thinking disabled, effort low.
- *thinking*: adaptive thinking, effort medium (reasoning is internal; only answers are returned).

**Methods pilot** (`pilot.py`, 16 sets). The list format beat a 30-item yes/no form (fit 0.579 vs 0.382 in
quick mode) and avoided a 50-per-minute schema-compilation limit. Quick-mode lists are ragged versions of a
rule (30% of answers recur exactly; 21% contain a duplicated number); thinking-mode answers are clean rules
(83% recur exactly).

**Main run** (`exp_main.py`): the 55 one-example sets of the human data (100 quick + 50 thinking participants
each), and the 83 further sets needed for the 111 nested pairs (X, X ∪ {y}) in the human data (same numbers).
20,700 calls; 2 rate-limit errors, both retried successfully.

**Validation before analysis.** Every test was run on simulated data before the real data:
| test | on simulated Bayesian data | power |
|---|---|---|
| exchange rate (`exch.py validate`) | ratio 1.00 / 1.02, p spread 0.02–0.85 | detects δ = 0.15 log-odds curl every time at n = 100 |
| rule-level exchange (`rules.py validate`) | 0/20 worlds p < 0.05 | — |
| generator boost | 0/20 worlds p < 0.05 | — |
| β from rule odds (`validate_beta.py`) | true 0 / 0.5 / 1 → 0.08 / 0.57 / 1.01 | small upward bias at low β |
| excess narrowing | true β = 0 → +0.0003 [−0.002, 0.003] | grows with β |
| excess narrowing + response bias (`validate_bias.py`) | ≤ +0.011 even at 30% omissions / 10% false yeses | — |

## 2. Exchange-rate test (`exch.py`, `exch_run.py`, `robust.py`, `robust_think.py`)

For one-example sets, Φ(x,y) = P(y in concept | shown x). Bayes forces L(x,y) = log Φ(x,y) − log Φ(y,x) to
equal a_y − a_x for some per-number weights a — whatever the prior. Statistic: weighted residual around the
best such fit; null: binomial simulations from the data's own closest Bayesian version (200 draws).

| | responses/judgment | statistic | Bayesian null | ratio | p |
|---|---|---|---|---|---|
| humans | 10 | 0.724 | 0.714 ± 0.021 | 1.02 | 0.30 |
| Haiku quick | 100 | 2.559 | 0.950 ± 0.034 | **2.69** | 0.005 |
| Haiku thinking | 50 | 3.574 | 0.685 ± 0.027 | **5.22** | 0.005 |

(0.005 is the smallest p reachable with 200 null draws.)

Robustness: Bayesian data plus response slips (false-yes rate up to 5%, omissions up to 20%) score
0.98–1.06. Restricting to pairs where both directions are ≥ 10% leaves Haiku quick at ratio 1.72
(p = 0.005); restricting thinking mode to pairs within [5, 95]%, [10, 90]%, [20, 80]% gives 4.73, 3.80,
1.46 (all p = 0.005).

**Where the inconsistency lives** (pre-specified features that no per-number weight can absorb; each
checked against its own Bayesian null):
| feature | humans | Haiku quick | Haiku thinking |
|---|---|---|---|
| order (upward vs downward) | −0.006 (z −0.5) | +0.108 (z 12) | −0.007 |
| **divides (factor → multiple)** | **+0.111 (z 4.0)** | **+0.357 (z 21)** | +0.001 |
| within-decade upward | −0.008 | −0.084 (z −5.5) | +0.042 |
| graded magnitude ratio | −0.020 (z −1.8) | −0.130 (z −19) | +0.003 |

These features explain only 13% of Haiku quick's inconsistency and none of thinking mode's; most of it lies
elsewhere (see §3).

## 3. Rule-level test (`rules.py`, `rule_examples.py`; thinking mode)

Thinking-mode answers are clean rules (192 distinct across 2,750 answers; most common: evens, odds, primes,
multiples of 3, multiples of 5, squares). Bayes: the odds between two rules cannot depend on which shared
example is shown. Observed heterogeneity Q/df = **3.88** on 151 df (63 rule pairs); Bayesian null mean 0.57,
95th percentile 0.69; p = 0.005. Largest cases:

| shown | odds : primes | | shown | odds : squares |
|---|---|---|---|---|
| 5 | 31 : 7 | | 1 | 46 : 3 |
| 23 | 7 : 43 | | 25 | 6 : 38 |
| 31 | 37 : 13 | | 81 | 3 : 37 |
| 89 | 4 : 45 | | | |

| shown | evens : multiples of 3 | | shown | odds : multiples of 5 |
|---|---|---|---|---|
| 6 | 39 : 5 | | 5 | 31 : 12 |
| 12 | 19 : 26 | | 55 | 1 : 44 |
| 30 | 7 : 24 | | 95 | 2 : 29 |
| 72 | 28 : 2 | | | |

"Generator boost" (is "multiples of a" favoured when shown a itself?): +0.31 log-odds
[−0.07, 0.75] over 27 rules; Bayesian null +0.07 (95th pct +0.18), p = 0.005 against that null, but the
bootstrap interval over rules includes 0 and the effect is concentrated in a = 2, 6, 8, 10, 12. Suggestive,
not established.

## 4. Size principle (`size.py`, `size_pairs.py`)

**(A) Excess narrowing, any prior.** Seeing X ∪ {y} instead of X, a learner without a size principle merely
discards rules lacking y — so their answers should match the X-participants who already said yes to y. Excess
= that prediction's breadth minus the observed breadth of the X ∪ {y} participants. Assumes each participant's
answers reflect one rule (supported by the pilot); simulated response bias inflates it by at most +0.011.

| | nested pairs | excess, all answers | **excess, refusals dropped** | refusal rate (one / two examples) |
|---|---|---|---|---|
| humans | 56 | 0.186 [0.157, 0.216] | **0.169** [0.139, 0.200] | 6% overall |
| Haiku quick | 106 | 0.177 [0.152, 0.202] | **0.138** [0.116, 0.161] | 40% / 7% |
| Haiku thinking | 90 | 0.100 [0.077, 0.123] | **0.100** [0.077, 0.123] | 1% / 0% |

*Correction (2026-12-01, `refusal_check.py`).* A "refusal" is an answer naming nothing beyond the shown
examples. Refusals in the X ∪ {y} group lower its observed breadth and inflate the excess, so the
refusals-dropped column is the one to use. Quick mode refuses often on one-example sets, so its earlier
0.177 was inflated. The exchange-rate test is immune by construction: a refusal rate that depends only
on the shown example rescales Φ(x, ·) and is absorbed by the per-number weights. With refusals dropped,
quick mode's ratio rises to 3.58 and thinking mode's is 5.25 (both p = 0.005).

Agreement across the 56 shared pairs: humans vs quick r = 0.39 [0.11, 0.60]; humans vs thinking r = 0.07
[−0.16, 0.30].

**(B) Strength β** (thinking mode only — needs exact recurring rules). For two rules both containing X ∪ {y},
the change in their log-odds from X to X ∪ {y} must equal −β·log(|h|/|h′|), with the prior cancelling.
**β = 1.53 [1.04, 2.24]** from 45 rule pairs in 34 nested pairs: at least as strong as strong sampling, and
possibly stronger (β > 1 is what a learner expecting deliberately informative examples would show). Not
measurable for quick mode (ragged rules) or humans (each person rated only ~30 numbers).

## 5. Caveats

- **The exchange-rate test rejects a specific class:** Bayes where the chance of seeing an example depends on
  the concept only through membership. It does not reject a Bayesian learner with example-specific sampling
  (e.g. "teachers pick typical examples"). Section 3's pattern is exactly what such a learner would show, so
  this is the natural next model to fit — but it contradicts the task's explicit "random examples" wording.
- **Humans:** the omnibus test is underpowered; the human claim rests on one pre-specified direction
  (divides), checked three ways (cell-level null z = 4.0, pair bootstrap [0.052, 0.167], participant
  bootstrap [0.024, 0.156]). It was one of four directions tested; it survives a Bonferroni correction.
- **One model.** All results are `claude-haiku-5-5` with this prompt; nothing here generalises to other models
  or to "LLMs".
- **Quick mode is sensitive to wording.** Under the base wording, 40% of one-example answers name only the
  example; small wording changes push this to 60–90% (`e10_wording_pilot.py`). Thinking mode is stable.
- **Excess narrowing magnitudes** depend on the hypothesis structure; the sign is robust, the human/Haiku
  equality of magnitudes is approximate.
- **Superseded numbers:** the 0.102 / 0.164 human narrowing in `BRIEF_RIGOR.md` came from a biased estimator
  and is withdrawn there.

## 6. Next steps (branch: incoherent) — step 2 done, see §7

1. **Fit the rescue model.** Bayes with typicality-weighted sampling, p(x|h) ∝ typicality(x, h): does one
   typicality function explain the rule-odds swings in §3 and restore the exchange-rate test? If yes, the claim
   becomes "people and Haiku are Bayesian about *typical* examples, not random ones".
2. **Sampling-instruction manipulation.** Tell Haiku the examples were chosen by a teacher vs drawn by a random
   number generator. A learner that honours the instruction should become exchange-rate consistent in the
   random condition. Cheap, and directly tests whether the violation is a belief about sampling.
3. **Example-driven hypothesis generation.** Ask Haiku (thinking) to list candidate rules before answering;
   test whether the candidate list itself depends on the example, which would locate the violation in
   hypothesis generation rather than in weighting.
4. **β for humans** would need new data (each person rating all numbers); out of scope for now.

## 7. Sampling-instruction manipulation (e10, thinking mode)

Pre-registered in `PREREG_SAMPLING.md` (with amendment 1: thinking mode only, because quick mode stops
generalising under the new wordings). Only the sentence on how examples were chosen differs:
*base* "picked these random examples"; *teacher* "the teacher chose these examples to help you figure out
the concept"; *random* "drew these examples with a random number generator, every number equally likely;
not chosen to be typical or helpful". Same 138 sets, K = 50, identical analysis (`e10_analyze.py`).
13,800 calls, 0 errors, all served by claude-haiku-5-5, ≈ $6.5. Results: `results/e10_sampling.json`.

| | teacher | base | random | Bayesian value |
|---|---|---|---|---|
| exchange ratio | **6.20** | 5.22 | **3.63** | 1 |
| rule-level Q/df (null 95th pct ≈ 0.7) | 4.79 | 3.88 | 2.71 | ≈ 0.6 |
| generator boost (log-odds) | +0.53 | +0.31 | +0.11 | 0 |
| distinct rules | 140 | 192 | 233 | — |
| β (thinking) | 1.24 [0.13, 2.95] | 1.53 [1.04, 2.24] | 0.91 [0.44, 1.64] | 1 = strong sampling |
| excess narrowing | 0.097 [0.072, 0.124] | 0.100 [0.077, 0.123] | 0.074 [0.050, 0.096] | — |
| answers naming only the example | 0.4% | 1% | 9.5% | — |
| fit to humans (r) | 0.550 | 0.604 | 0.548 | — |

All three exchange ratios have p = 0.005. Primary contrast, random − base: −1.59 (example-set bootstrap
[−2.21, −0.38]; participant bootstrap [−2.15, −1.03]). Teacher − base: +0.98 (set bootstrap [−0.26, +1.76];
participant [+0.29, +1.48]).

**Reading.** Neither pure account survives.
- *Haiku does take up the instruction*, in the direction a pedagogical-sampling Bayesian predicts. Every
  violation measure orders teacher > base > random, and β falls to 0.91 under random, close to the
  strong-sampling value of 1. Under teacher, rules narrow onto the cued category (140 distinct rules).
- *But a large violation remains when sampling is explicitly random.* The ratio is 3.63, not 1. The
  rule-level heterogeneity is about 4× its Bayesian null. Roughly 60% of the excess violation over base
  survives: (3.63 − 1)/(5.22 − 1) for the ratio, (2.71 − 0.6)/(3.88 − 0.6) for rule-level Q.
  A belief about sampling cannot produce this, because the instruction removes that belief.
- So the violation has two parts: an instruction-sensitive part, which behaves like a belief that examples
  are typical, and an instruction-insensitive part, where the example calls up categories whatever the
  learner is told.

Caveats: the β and narrowing differences between conditions are within their intervals and are not
claimed. Refusals under random (9.5%) do not affect the exchange test (see §4 correction). They may
slightly inflate random's excess narrowing.
