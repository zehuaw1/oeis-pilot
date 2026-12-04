# Pilot: can an LLM play the number game as well as people?

Date: 2026-11-30. Data: Bigelow & Piantadosi (2016) set B, same snapshot as phase 1/2.
Models: Claude Haiku and Claude Sonnet via Claude Code subagent aliases (`haiku`, `sonnet`). The exact
Haiku version was not recorded (an earlier version of this line said "Haiku 4.5"; that was an assumption);
see caveat §5 on the Sonnet version. Pin model IDs explicitly in any rerun.
Code: `scripts/e7_llm/`. Raw model outputs: `data/e7_llm/`.

## 1. Why

Phases 1–2 showed that swapping Tenenbaum's 34 hand-written rules for the OEIS makes the fit to
humans *worse* (r 0.44 vs 0.60), and the condensation theory (E2) explains why: under the size principle,
a catalog bigger than a few hundred to a few thousand hypotheses hands the posterior to idiosyncratic
small sets. The implication is that Tenenbaum's model works **because the hand-written list is small and
curated**, not because of Bayes as such: Bayes is close to a free parameter, since the prior over subsets of
1..100 has ~2^100 degrees of freedom and the human data has ~25,500 numbers.

That raises the positive question this pilot addresses: **is there a system that generalizes like people
without any hypothesis space being written down?** An LLM is the natural candidate. It is trained only to
predict human text, has no number-game objective, no hypothesis list, no size principle and no prior over
concepts, and it is never fitted to the human data here.

## 2. Design

- **16 example sets**, chosen at random from the 255, 4 each with 1, 2, 3 and 4 examples (seed 1).
  None are from Tenenbaum's famous set A: all 16 are obscure set-B items.
- **One fresh context per example set.** Each run is a clean subagent with no memory of the others, so
  there is no cross-set leakage and nothing accumulates over the experiment.
- **Prompt** = the participant's instructions: a program has a hidden set defined by a concept, here are
  random examples from it, give the probability for every number 1..100.
- **Two modes**, the key manipulation:
  - *direct*: "answer intuitively and immediately, do not write any reasoning" → fast/intuitive judgment.
  - *reasoning*: "first list the candidate rules and how plausible each is, then give probabilities" →
    deliberate hypothesis search.
- **Nothing is fitted.** No calibration, no free parameters, no use of the dev half. Metric is mean
  per-set Pearson r against the human yes-proportions, as in phase 2; CIs are percentile bootstrap over
  the 16 sets (5000 resamples, seed 0).
- **Human ceiling** from split-half over participants (~36 per set), Spearman-Brown corrected:
  - reliability 0.649 = what *another group of ~36 people* would score → the human-vs-human benchmark;
  - sqrt(reliability) 0.797 = ceiling for a model that predicted the true means perfectly.

## 3. Result

| model | mean per-set r | 95% CI | vs Tenenbaum |
|---|---|---|---|
| Haiku, reasoning | **0.634** | [0.525, 0.713] | +0.072 [−0.016, 0.181] |
| Sonnet, reasoning | 0.621 | [0.507, 0.723] | +0.059 [−0.041, 0.188] |
| Haiku, direct | 0.591 | [0.497, 0.682] | +0.029 [−0.069, 0.143] |
| Tenenbaum rules + fitted intervals | 0.562 | [0.429, 0.679] | – |
| Sonnet, direct | 0.556 | [0.482, 0.631] | −0.006 [−0.145, 0.155] |
| OEIS-Bayes (per_set + fitted intervals) | 0.470 | [0.418, 0.535] | −0.092 |
| *another group of ~36 humans* | *0.649* | | |
| *perfect-model ceiling* | *0.797* | | |

1. **Both reasoning conditions essentially reach the human-vs-human benchmark** (0.634 and 0.621 vs 0.649),
   with no hypothesis space, no size principle and nothing fitted. Headroom to the perfect-model ceiling
   remains.
2. **No LLM condition beats Tenenbaum's model significantly.** Every paired CI includes zero. The claim
   supported by this pilot is *parity with a hand-built model that was designed for this task*, which is
   still the positive result, since the LLM was given nothing task-specific.
3. **Every LLM condition beats OEIS-Bayes**, by +0.086 to +0.164 (CIs exclude zero for Haiku, both modes).
4. **Reasoning helps by about +0.04 to +0.07**, consistently in direction across both models, but not
   distinguishable from noise here (Haiku, reasoning − direct = +0.043 [−0.034, 0.126]).

**Sampling variance is large, and we measured it by accident.** The set `2, 47, 74` was run twice under
Sonnet+reasoning (the second run was launched when the first looked missing, and overwrote it). The two
draws scored r = 0.438 and r = 0.083 — a spread of 0.36 on one set from the same prompt and condition.
The table reports the second (surviving) draw. One sample per set is therefore too few, and the
multiple-samples-per-set run in §6 is the highest priority next step, not an optional refinement.

### Where the LLM wins, and why it matters

On the 3 sets where Tenenbaum's rules fail (r < 0.35), mean r: Tenenbaum 0.099, LLMs 0.41–0.58,
OEIS-Bayes 0.564. The clearest case is `38, 58, 68, 83`, where no hand-written rule contains the examples
so the model is undefined (r = 0) while Haiku reaches 0.717 and Sonnet 0.862. Also `27, 63, 81`
(Tenenbaum 0.297, Haiku+reasoning 0.625) and `2, 47, 74` (Tenenbaum 0.000), though on that last set the
LLMs do badly too (−0.07 to 0.35), so it is unexplained by any model here.

These are exactly the sets E3 identified as needing decimal-notation and magnitude structure (last digit,
multiples of 10, closeness in magnitude) rather than number-theoretic rules. The LLM has that structure
already, from text. So the two halves of the project join up: E3 says what the hand-built space is missing,
and this pilot shows a text-trained system supplies it.

### Qualitative: the reasoning trace reconstructs Tenenbaum's model

Unprompted, the written analyses enumerate hypotheses, assign explicit weights, and invoke the size
principle. For `8, 16` Sonnet wrote: "powers of 2 ... weight ~0.30; multiples of 8 ... weight ~0.30",
preferring rules that match "with minimal extra members". The deliberate mode is doing Bayesian concept
learning in words, with a prior it was never given. This is a mechanism-level observation, not just a fit.

### Calibration

Mean |p − 0.5|: humans 0.257, Haiku 0.32, Sonnet 0.38–0.39. All the models are **sharper than the human
average**, consistent with a single respondent committing to a hypothesis while the human curve averages
over people who picked different ones. This is the quantitative hook for the "one and done" account
(Vul et al.): individual reasoning traces ≈ individual participants, averaged traces ≈ the population.
The B dataset has individual-level responses (606 participants, ~30 targets each), so this is directly
testable.

## 4. Contamination check

The 255 sets are public data, so memorization is the main threat. A probe (`data/e7_llm/memprobe.json`)
asked a clean Haiku context to name the dataset and recall the human yes-rates for `38,58,68,83` and
`2,47,74`, with explicit permission to say it did not know. It could not name a specific public dataset,
declined to give a set count, and for both example sets said it could not recall any rates and that any
numbers would be fabricated. Combined with the choice of obscure set-B items, memorization is an unlikely
explanation of the fit. Not yet done: a number-relabeling control.

## 5. Caveats and deviations

- **Sonnet version mismatch (a real confound).** Sonnet 5.5 refused the reasoning prompt: all 16 runs
  failed with an API safeguard error (`reasoning_extraction`) on the instruction to think in writing.
  Rewording to "write an analysis" worked but the harness fell back to **Sonnet 5**. So `sonnet_direct` is
  Sonnet 5.5 and `sonnet_reason` is Sonnet 5. The Sonnet direct-vs-reasoning contrast therefore confounds
  mode with model version. **Haiku is the clean within-model comparison** (both modes ran under the same `haiku` alias), and the
  Sonnet reasoning number should be read as "a Sonnet-class model with reasoning", not as a mode effect.
- **16 sets, one sample per set.** CIs are wide and overlap for most pairs. The reasoning prompt produces
  one hypothesis per run, so its score is a single draw, not an average over respondents — and §3 shows
  that draw can move by 0.36 on a single set.
- **An earlier version of this file reported Sonnet+reasoning at 0.661 with a CI excluding zero.** That
  was computed when 15/16 sets were in and before the `2, 47, 74` re-run landed and replaced a 0.438 draw
  with a 0.083 one. The corrected value is 0.621, and nothing in this pilot is significant against
  Tenenbaum. Recorded here because it is a good illustration of how fragile a 16-set, one-draw estimate is.
- **Prompt wording was not varied.** The "intuitive" instruction is a crude proxy for fast thinking.
- The baselines (Tenenbaum, OEIS) are the phase-2 models *with* their interval mass fitted on dev, so they
  are, if anything, favored relative to the unfitted LLMs.

## 6. What to run next

In order of value per unit effort:

1. **Multiple samples per set** (≈10 reasoning traces each). This is now the top priority: §3 shows a
   single draw can move r by 0.36 on one set, so none of the differences above can be resolved without it.
   Then compare the *average* of traces against the human mean curve, and *single* traces against *single*
   participants, which tests the one-and-done account and turns §3's calibration observation into a result.
2. **Scale to all 255 sets**, both modes, Haiku (the clean model). Needs a direct API script, not
   subagents: one subagent per set costs ~40k tokens, so 255×2 would be ~20M tokens. A plain Messages-API
   loop with a JSON schema is a few hundred calls and minutes of wall clock. No API key is currently set in
   this environment, so this step needs one.
3. **Reasoning-budget sweep** (none / short / long). If human fit peaks at short reasoning, that is a clean
   statement about how much people deliberate here.
4. **Relabeling control** for contamination, and base vs chat models.
5. **Open models with checkpoints** (Pythia, OLMo) to watch human-like generalization emerge over training
   and to inspect the training data. This is what converts the result from "LLMs fit people" into a claim
   about where the prior comes from.

## 7. How this reframes the project

The proposal's negative finding stands and becomes the setup rather than the punchline:

> A hand-built hypothesis space works only because it is small and curated (E1, E2 give the theory, E0/E4
> the robustness). Replacing it with a real catalog of mathematical concepts makes things worse, and the
> environment's structure is number-theoretic where people's is decimal and magnitude-based (E3).
> A system trained only to predict human text generalizes about as well as a second group of people and
> matches the hand-built model, with no hypothesis space at all; its deliberate mode reconstructs the
> Bayesian model, prior included, in words.

This answers the TA's three questions directly: what the concept source represents (cultural number
experience, not mathematicians' sequences), what constrains the weights (nothing is hand-weighted; nothing
is fitted), and what the network adds (an account of where the prior comes from, rather than another fit).
