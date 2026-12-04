# Making the inference-only study rigorous

Date: 2026-11-30. Follows `REPORT_LLM_PILOT.md`. Everything here is designed for **inference only**: no
training, no new human experiments. Results marked **[established today]** were computed and validated in
this session; code in `scripts/e8_rigor/`.

---

## 1. Diagnosis: what is wrong with the current result

The pilot says "an LLM matches humans at r ≈ 0.63, about the level of human-human agreement". Three
problems make this weak, and they are the same three problems that make Bayesian cognitive modelling
contested in general.

**(a) It is a fit, and fits are cheap here.** A prior over subsets of 1..100 has ~2^100 degrees of
freedom; the human data has ~25,500 binary responses. Some prior fits almost perfectly. So "model X fits
humans at r = 0.6" carries little information about mechanism. Our own E2 theory already said the real
content of Tenenbaum's model is that the prior is *small and curated*, not that inference is Bayesian.

**(b) No parameter is shared across systems.** Humans, Tenenbaum's model, OEIS-Bayes and the LLM were
compared only by a correlation. Nothing was measured *about* each system that could agree or disagree.

**(c) No intervention.** Every number was observational. Nothing was manipulated, so nothing is causal.

The fix is to stop comparing fits and instead (i) test *framework-level* predictions that hold for every
prior, (ii) measure the *same parameter* in every system, (iii) *intervene* on the one thing inference-only
work can intervene on, which is the context.

---

## 2. Theory

### 2.1 A hypothesis-space-free test of the Bayesian framework **[established today]**

This is the centerpiece, and it directly answers "is Bayesian inference really the fundamental rule?"

Strong sampling says p(X|h) = |h|^{-n} for X ⊆ h. For one-example sets X = {x}, writing
C(S) = Σ_{h ⊇ S} p(h)|h|^{-1}, the membership judgment is forced to be

&nbsp;&nbsp;&nbsp;&nbsp;Φ(x,y) = P(y ∈ concept | example x) = C({x,y}) / C({x}).

C({x,y}) is **symmetric**, so it absorbs the entire symmetric part of log Φ. All the empirical content is
in the antisymmetric part:

&nbsp;&nbsp;&nbsp;&nbsp;**L(x,y) := log Φ(x,y) − log Φ(y,x) must equal a_y − a_x**, with a_x = log C({x}),

equivalently **L(x,y) + L(y,z) + L(z,x) = 0** for every triple: L must be curl-free, a discrete gradient.

*(Correction, added later the same day: the identity holds for any likelihood of the form
p(X|h) = f(h)·1[X ⊆ h], not only strong sampling — at n = 1 the factor f(h) merges into the prior. So this is
a test of "Bayes with any prior and any such sampling assumption", and it says nothing about the size
principle; that needs examples of different sizes, see S3.)*

Why this matters: the identity holds for **every prior over every hypothesis space**. There is no H to
choose, nothing to fit, no researcher degrees of freedom. Rejecting it does not reject *Tenenbaum's prior*;
it rejects *the entire framework of Bayesian concept learning under strong sampling*. That is the
falsifiable statement the project has been missing, and it is exactly the question you raised.

Verified:
- exact on a random prior over a random hypothesis space: max |L+L+L| = **3.3e-16**;
- to float32 precision on this project's own fitted models (`math`, `math_p_intfit`, `oeis_per_set`,
  `intervals_only`): max ≈ **1e-6**.

**Statistical test.** Weighted least squares of a against L (a linear hypothesis: 1485 pair observations,
54 free parameters, df = 1431), weights from the delta method on binomial counts, var(log p̂) = (1−p)/(np).
Calibration and power, both validated by simulation:

| responses per judgment | coherent model (should be ≈1.0) | injected incoherence δ=0.3 | δ=0.6 |
|---|---|---|---|
| 10 | 0.78 | 1.02 (p = 0.3, missed) | 1.76 (p = 3e-55) |
| 30 | 0.92 | 2.10 (p = 3e-108) | 5.14 |
| 100 | 1.02 | 5.51 | 16.6 |
| 300+ | 1.02 | 14.5 | 48.8 |

(δ is the magnitude of an injected cyclic, non-gradient log-odds field. Note that a *symmetric* similarity
model is automatically curl-free, so it is not a valid negative control — this cost me one wrong answer.)

**Applied to the existing human data.** 55 one-example sets → 2970 ordered pairs, 1284 usable (both
directions non-zero), **median only 10 responses per judgment** because each participant rated ~30 of 100
probes. Result: **RSS/df = 0.72**, versus 0.78 for a genuinely coherent model at the same sample size.

So: **human one-example judgments are consistent with strong-sampling Bayes under some prior.** The data
exclude incoherence above roughly δ ≈ 0.5 in log-odds and cannot exclude anything smaller. The existing
human data is **too thin to decide the question** — ~10 responses per judgment is an order of magnitude
short of what a decisive test needs.

**This is why the LLM is not just another model to fit.** A decisive test needs (i) hundreds of responses
per judgment, (ii) query pairs *chosen* to maximise predicted asymmetry, (iii) larger example sets, and
(iv) joint-membership queries ("are both y and z in the concept?"), which extend the test to higher-order
coherence conditions. All four are free from an LLM and unavailable from a published human dataset.
**The LLM is the instrument that makes the Bayesian framework falsifiable.** That reframing is a stronger
contribution than any correlation, and it is inference-only.

### 2.2 Identifiability: recovering the prior instead of guessing it

If the coherence tests pass, the implied prior is **identifiable**, and that solves problem (a) of §1.

Observables: Φ_n(X, A) = P(all of A ⊆ concept | examples X) = C_n(X∪A)/C_n(X), where
C_n(S) = Σ_{h⊇S} p(h)|h|^{-n} is the commonality function of q_n(h) = p(h)|h|^{-n}. Then:

- Fix a reference X₀ of size n; Φ_n(X₀, S\X₀) gives C_n on the up-set of X₀ up to one global constant.
- q_n is recovered by **Möbius inversion**: q_n(h) = Σ_{S⊇h} (−1)^{|S|−|h|} C_n(S); then p(h) = q_n(h)·|h|^n.
- Agreement of the p recovered at different n is an **over-identification test**, and if the likelihood is
  generalised to |h|^{−βn} it also identifies **β** (§2.3).
- **q_n(h) ≥ 0 is a constraint, not an assumption.** Asking whether any non-negative q_n reproduces the
  observed ratios is a **linear feasibility problem (an LP)**. Infeasibility falsifies "Bayes with some
  prior" directly; the minimal slack needed for feasibility is a continuous *degree of incoherence*,
  comparable across humans, LLM modes, and reference models (which must score 0).

**Practical design move: run this in a reduced universe.** Use numbers 1..12 and example sets of size ≤ 3.
Then there are 2^12 = 4096 hypotheses, Möbius inversion is exact, the LP is small, and the number of
queries is manageable. We lose direct comparability with the human data and gain exact identifiability —
the right trade for a theory-critical experiment. Then repeat coarsely on 1..100 over a pre-registered
hypothesis pool, reporting how much behaviour no non-negative prior over that pool can explain.

Note where the falsification power comes from: for a *single* example set, any joint membership
distribution is realisable by some random set, so single-set data can never falsify anything. The power
comes from requiring **one** prior to explain **many** example sets at once.

### 2.3 Condensation extended: the size-principle / hypothesis-space trade-off

E2 gives the critical catalog size N* under strong sampling (β = 1). Generalise the likelihood to
|h|^{−βn} and redo the derivation: competitor mass scales as K^{−βn}, so

&nbsp;&nbsp;&nbsp;&nbsp;N*(β) ≈ (w_h/w̄) · (M)_n / (A_n · |h|^{βn}),

which grows rapidly as β falls. This converts two separate phase-2 findings into one curve: **E2 said the
catalog must be small; E4 said humans need a weaker size principle. These are the same constraint.** A
system is viable if it sits below the N*(β) curve.

That makes the following *quantitative, falsifiable* prediction, which is the point: measure β (§3.3) and
the effective hypothesis-space size N_eff (from the recovered prior, e.g. exp of its entropy, or
participation ratio) **independently**, for humans and for each LLM mode, and check that each system lands
on the predicted curve. Nothing is fitted to the human generalisation data; both coordinates are measured
separately and the curve is predicted in advance.

---

## 3. Experiments

### Tier 1 — theory-critical

**S1. Coherence / falsification battery.** The §2.1 test on the LLM at 200+ samples per judgment, on query
pairs chosen to maximise predicted asymmetry, plus higher-order conditions via joint-membership queries,
plus the §2.2 LP in the 1..12 universe. Primary endpoint: does the LLM violate curl-freeness beyond noise?
Report the degree of incoherence for the LLM (both modes) and, as calibration, for exact Bayesian models
(must be 0) and for the thin human data (0.72, underpowered).
*Either answer is a result.* Coherent → the prior is identifiable, go to S2. Incoherent → Bayesian concept
learning is falsified for a system that nonetheless matches humans, and the *pattern* of violation
diagnoses the real mechanism.

**S2. Prior recovery and verbalisation faithfulness.** Recover the implied prior by Möbius inversion / NNLS
in the reduced universe. Then compare it with (i) Tenenbaum's prior, (ii) the OEIS prior, and (iii) **the
hypotheses the reasoning traces state out loud, with their stated weights.** (iii) is the sharp one: the
pilot found traces that volunteer "powers of 2 … weight ~0.30; multiples of 8 … weight ~0.30". If the
stated weights reproduce the behavioural probabilities, the model's verbal report is faithful and we have a
fully interpretable account of a system that matches humans. If not, the deliberate and intuitive processes
are different objects — also sharp, and relevant to dual-process accounts of the number game.

**S3. Size-principle strength β, measured not fitted.** **[feasibility established today]** Adding an
example the subject *already endorses* is informationally redundant under weak sampling (β = 0), so
generalisation should not change; under strong sampling the posterior is still tilted by |h|^{−1}, so it
must narrow. The narrowing therefore identifies β with no hypothesis space assumed.
The human data has the structure for this: 385 nested example-set pairs, 111 usable with |X⁺| = |X|+1.

*(Correction, added later the same day. The numbers first reported here — raw narrowing 0.102 [0.073, 0.129]
on 22 high-endorsement pairs, and 0.164 from a straight-line extrapolation to endorsement = 1 — are
**withdrawn**. The extrapolation estimator was later checked on simulated participants with no size principle
and returned −0.08 [−0.15, −0.04] instead of 0, i.e. it is biased; the raw narrowing does not condition on
endorsement exactly. Two further corrections: the narrowing *magnitude* does not give β without knowing the
prior — only its sign is prior-free; and β is identified by comparing rule-level odds before and after the
extra example, where the prior cancels. Both replacement estimators are implemented and validated in
`scripts/e9_api/size.py` / `validate_beta.py`; results in `REPORT_HAIKU.md`.)*

**S4. In-context condensation: a direct test of our own theory.** Put N candidate hypotheses (sampled from
OEIS) in the prompt and have the LLM do the number game using them; sweep N from 10 to ~3000 as context
allows. E2 predicts, quantitatively and in advance, where human fit collapses and how fast. This is the
experiment that makes the phase-2 theory *predictive* rather than descriptive, and it is pure inference.
It also separates two mechanisms: if the LLM resists condensation, it is weighting hypotheses by
plausibility rather than by size, which is a concrete claim about what people do that E4 only hinted at.

### Tier 2 — mechanism

**S5. Sampling-assumption manipulation.** Vary whether the examples were "chosen at random from the
concept", "chosen by a teacher to help you", or "ones you happened to encounter". Navarro et al. (2012)
report the human effect, so this is a *replication with a known answer*, not a new fit: the size principle
should apply under random sampling and weaken otherwise. Measure β (S3) under each framing. This is the
cleanest available causal intervention and needs no new human data.

**S6. Individual vs population.** Sample K ≈ 10–30 traces per example set and ask whether the *distribution*
over traces matches the *distribution* over the 606 individual participants, not merely the means: cluster
individual human response vectors into strategies, do the same for traces, compare proportions. The pilot's
calibration gap points here already (mean |p − 0.5|: humans 0.257, Haiku 0.32, Sonnet 0.38) — single runs
are sharper than the population average, as expected if one trace ≈ one participant committing to one
hypothesis. This tests the "one and done" account (Vul et al.) and turns an observation into a result.

**S7. Steering the prior by framing.** Reframe the generator ("a mathematician chose it", "a child", "these
are prices", "lottery numbers") and check the predictions move in pre-registered directions (number-
theoretic / decimal / round-number). Then fit the *mixture over framings* that best matches humans — a
low-dimensional, interpretable claim about what people assume they are being asked.

### Tier 3 — robustness and representation

**S8. Representation dissociation, doubling as contamination control.** Apply transformations that
dissociate the accounts E3 identified: x → x+1 (preserves magnitude relations, destroys last digits and
divisibility), x → 101−x (reverses order), scaling, base change. A magnitude account predicts invariance
to monotone rescaling; a decimal-notation account predicts breakage when last digits change. Pre-register
which transformations should and should not preserve behaviour. Any transformation also breaks memorisation
of the published data.

**S9. Ladders.** Reasoning-budget sweep (none / short / long), model scale, base vs chat.

---

## 4. Methodology requirements

**(a) Collect binary responses, not probability vectors.** Ask for yes/no membership decisions and sample K
"participants" per example set, then aggregate. This makes the LLM data *the same format as the human
data*, so one analysis pipeline, one noise ceiling, and individual-level comparison (S6) all become
possible. It also removes an artefact: the pilot asked for probabilities, so its sharpness comparison
partly measured how a model reports numbers rather than how it generalises.

**(b) API access is required; subagents are not an instrument.** No temperature or seed control, no version
pinning (Sonnet 5.5 refused the reasoning prompt and the harness silently fell back to Sonnet 5, which
confounded the pilot's Sonnet comparison), and ~40k tokens per single judgment. A plain Messages-API loop
is a few hundred calls. Note the Anthropic API does not expose token logprobs, which is a further reason to
use (a): K-sample frequencies rather than read-out probabilities.

**(c) Power. [established today]** Pooled SD of the per-set paired difference in r is **0.249**, so for
80% power at α = .05: Δr = 0.05 needs ~194 sets (255 available, just enough), Δr = 0.10 needs ~48,
Δr = 0.03 needs ~538 (**not achievable** with this dataset — do not plan to detect differences that small).
Within-set draw noise is large and essentially unmeasured: the one accidental duplicate gave r = 0.438 and
0.083 on the same set. **Run a 20-set × K=10 variance-components pilot first** and allocate sets vs draws
from the estimated components.

**(d) Metrics.** Keep mean per-set r for comparability with phase 2, but make the primary endpoint the
binomial log-likelihood of individual human responses under a one-parameter noise link fitted on dev
(already built in `evalh.py`), plus a noise-ceiling-normalised score. Report the reliability-based ceiling
in both conventions (0.649 human-vs-human, 0.797 perfect-model) since they differ a lot.

**(e) Pre-registration and run hygiene.** Write predicted directions and the primary endpoint before
running. Fixed run manifests with hashed prompts, append-only outputs, no overwrites, logged model version
/ temperature / seed. The pilot lost a draw to an overwrite and I briefly reported a significance that
disappeared when it landed; both are preventable by infrastructure rather than care.

**(f) Always run positive and negative controls through the identical pipeline.** Today a broken optimiser
produced "LR/df = 407, humans are not Bayesian", which was wrong, and a badly chosen negative control
(symmetric similarity, which is curl-free by construction) failed to catch a powerless test. Every
falsification claim needs a model that must pass and a model that must fail.

---

## 5. What is already established **[today]**

1. The coherence identity is exact and genuinely hypothesis-space-free (1e-16 on a random prior; 1e-6 on
   the project's own models). This is the falsifiable core the project lacked.
2. The test is correctly calibrated (→ 1.0 on coherent data) and its power is mapped: δ = 0.3 needs ~30
   responses per judgment, δ = 0.6 is detectable at 10.
3. **Human one-example judgments are consistent with Bayes under some prior (RSS/df = 0.72), but the
   existing data can only exclude gross incoherence.** The decisive version of the test requires designed,
   high-volume queries, i.e. a model you can interrogate — which is the argument for the LLM as instrument.
4. ~~Humans measurably apply a size principle: narrowing 0.102, extrapolating to 0.164.~~ **Withdrawn** —
   biased estimator (see the S3 correction). Replaced by validated estimators in `scripts/e9_api/size.py`.
5. Power numbers for every planned r comparison, and a warning that within-set draw variance dominates and
   must be measured before anything else.

## 6. Recommended order

1. Variance-components pilot (20 sets × K = 10), binary responses, via API. Fixes the design.
2. **S1** coherence battery on the LLM — the primary scientific endpoint.
3. **S3** β for all systems, and **S4** in-context condensation. These make phase-2 theory predictive.
4. **S2** prior recovery and verbalisation faithfulness.
5. S5–S7 if time allows; S8–S9 as robustness.

For a 9.66 final project, items 1–3 are a complete and genuinely rigorous story on their own, and they
reuse the phase-1/2 theory rather than discarding it.
