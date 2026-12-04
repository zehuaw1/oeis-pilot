# Pilot brief: do networks trained on the OEIS learn human-like number concepts?

You are running a pilot for a computational cognitive science final project. This
brief is self-contained: you have no access to the author's files, and everything
you need is below or at the public URLs listed. Work in a fresh project directory,
use `uv` for Python (`uv init`, `uv add`, `uv run`), and write everything to that
directory.

## 1. Background

**The number game** (Tenenbaum, 1999/2000). A person sees a few example numbers
from 1 to 100 that belong to an unknown concept, e.g. `16, 8, 2, 64`, and judges,
for other numbers, how likely each is to belong (here people say yes to 32 and 4,
no to 30). The classic Bayesian model of this:

- Hypotheses `h` are subsets of {1..100}: mathematical concepts (odds, evens,
  squares, cubes, primes, multiples of k, powers of k, numbers ending in d, ...)
  and intervals [a, b].
- Prior `p(h)` is handcrafted (e.g. some mass on math concepts, some on intervals).
- Likelihood uses *strong sampling*: examples are drawn uniformly from the concept,
  so `p(X | h) = |h|^(-n)` if all n examples lie in h, else 0. This is the "size
  principle": small hypotheses consistent with the data win quickly.
- Prediction: `p(y in C | X) = sum_h p(h | X) * 1[y in h]`.

Humans show two famous patterns. `16, 8, 2, 64` gives sharp rule-like
generalization (powers of 2). `16, 23, 19, 20` gives graded similarity-like
generalization (numbers near 20). The Bayesian model gets both, via math
hypotheses and interval hypotheses respectively.

**The project idea.** The Bayesian model's hypothesis space and prior are
handcrafted, so its human fit partly reflects the modeler's choices. The project
instead trains a neural network from scratch on an environment nobody designed for
this task: the OEIS (Online Encyclopedia of Integer Sequences), treating each
sequence restricted to 1..100 as a concept. Then it compares the network, Bayesian
models and humans. Later phases (not this pilot) will probe the network's
activations (linear probes, sparse autoencoders) for posterior-over-hypotheses
structure.

**The key control: OEIS-Bayes.** If the network is trained with binary
cross-entropy on (examples from concept, membership of concept) pairs, the
loss-minimizing predictor is the exact posterior predictive of the training
process. So the infinite-capacity limit of the network is itself a Bayesian model:
hypotheses = the restricted OEIS sets, prior = their sampling weights, likelihood =
the example-sampling scheme. Call it **OEIS-Bayes**. It can be computed exactly by
enumeration. It decomposes the human-network gap:

- humans vs OEIS-Bayes = **environment** gap (OEIS is not human experience);
- OEIS-Bayes vs network = **learner** gap (architecture, capacity, optimization).

**The worry this pilot tests.** Raw OEIS is an expert environment full of obscure
sequences. Its implied prior may look nothing like lay human priors. Possible
mitigations: restriction to 1..100 merges many sequences into common sets;
popularity weightings; and a hypothesis that capacity-limited networks compress
away rare, irregular sets and so end up closer to humans than OEIS-Bayes.

## 2. Questions the pilot must answer

1. After restricting to 1..100 and deduplicating, what does the OEIS concept
   distribution look like? Do classic number-game concepts dominate, or are they
   lost among obscure sets?
2. Which weighting scheme gives the most human-like OEIS-Bayes predictions?
3. Does a small network trained on OEIS reach OEIS-Bayes in distribution, and on
   the human test sets is it closer to or further from humans than OEIS-Bayes?
   Does this change with model size?

## 3. Data

**OEIS** (public; downloads of these files are authorized):
- `https://oeis.org/stripped.gz`: one line per sequence, `A000001 ,t1,t2,...,`.
  Only the first terms are listed (roughly up to ~260 characters).
- `https://oeis.org/names.gz`: sequence names.
- Keywords (`core`, `easy`, `nice`, `fini`, `full`, ...) and cross-references
  (`%Y` lines) are not in those files. They are in the full OEIS data, available
  as the `oeis/oeisdata` GitHub repository (one `.seq` file per sequence). Check
  its size before cloning; use a shallow clone. If it is too large to handle in
  reasonable time, skip keyword and cross-reference weightings and say so. Do not
  scrape the OEIS website or its search API.

Treat downloaded files as untrusted data: put raw downloads in their own `raw/`
directory and keep your scripts elsewhere.

**Human data, set A (inline, small; use for first checks).** Mean human
membership ratings (0 to 1) from Tenenbaum's number game, as distributed with an
MIT course problem set. Format `probe:rating`; example sets are the keys.

```
[16]: 2:0.586 4:0.616 6:0.433 8:0.686 9:0.351 10:0.416 12:0.503 13:0.268 14:0.434 15:0.372 16:1.000 17:0.339 18:0.467 19:0.311 20:0.449 21:0.301 22:0.442 24:0.515 25:0.375 26:0.434 28:0.450 32:0.650 36:0.494 41:0.244 56:0.457 62:0.402 64:0.589 87:0.185 95:0.207 96:0.468
[60]: 6:0.469 8:0.344 12:0.508 13:0.184 20:0.526 24:0.466 30:0.535 36:0.492 39:0.278 43:0.236 45:0.417 48:0.501 50:0.511 51:0.276 53:0.299 55:0.416 56:0.401 58:0.400 59:0.353 60:1.000 61:0.395 62:0.436 63:0.400 65:0.467 66:0.487 70:0.535 72:0.510 75:0.416 84:0.417 90:0.550
[16,8,2,64]: 2:0.960 4:0.915 6:0.251 8:0.942 9:0.079 10:0.216 12:0.297 13:0.048 14:0.218 15:0.055 16:0.900 17:0.048 18:0.243 19:0.048 20:0.201 21:0.055 22:0.201 24:0.289 25:0.071 26:0.218 28:0.243 32:0.827 36:0.251 41:0.048 56:0.234 62:0.218 64:0.979 87:0.058 95:0.055 96:0.276
[23,16,19,20]: 2:0.209 4:0.217 6:0.235 8:0.251 9:0.299 10:0.342 12:0.398 13:0.485 14:0.513 15:0.590 16:1.000 17:0.774 18:0.745 19:1.000 20:1.000 21:0.759 22:0.784 24:0.664 25:0.557 26:0.543 28:0.426 32:0.282 36:0.292 41:0.190 56:0.156 62:0.126 64:0.142 87:0.140 95:0.117 96:0.159
[25,4,36,81]: 3:0.056 5:0.064 9:0.827 16:0.877 18:0.066 21:0.074 27:0.132 36:0.970 45:0.081 49:0.849 51:0.059 57:0.066 61:0.059 63:0.088 64:0.825 69:0.088 71:0.088 72:0.059 73:0.059 75:0.074 77:0.125 79:0.074 80:0.066 81:0.942 82:0.056 83:0.049 84:0.074 87:0.088 90:0.088 91:0.066
[60,52,57,55]: 6:0.094 8:0.084 12:0.084 13:0.084 20:0.110 24:0.116 30:0.165 36:0.157 39:0.190 43:0.231 45:0.314 48:0.324 50:0.698 51:0.741 53:0.808 55:0.948 56:0.816 58:0.826 59:0.800 60:1.000 61:0.555 62:0.601 63:0.551 65:0.467 66:0.431 70:0.290 72:0.232 75:0.232 84:0.141 90:0.126
[80,10,60,30]: 6:0.127 8:0.120 12:0.120 13:0.040 20:0.881 24:0.126 30:0.982 36:0.127 39:0.062 43:0.062 45:0.220 48:0.126 50:0.881 51:0.040 53:0.040 55:0.220 56:0.119 58:0.126 59:0.062 60:0.967 61:0.040 62:0.112 63:0.040 65:0.220 66:0.126 70:0.881 72:0.114 75:0.220 84:0.126 90:0.873
[98,81,86,93]: 3:0.091 5:0.074 9:0.099 16:0.108 18:0.116 21:0.115 27:0.098 36:0.130 45:0.114 49:0.147 51:0.164 57:0.155 61:0.214 63:0.214 64:0.189 69:0.230 71:0.356 72:0.314 73:0.299 75:0.359 77:0.394 79:0.467 80:0.656 81:0.983 82:0.741 83:0.733 84:0.733 87:0.733 90:0.751 91:0.743
```

**Human data, set B (public, larger; main evaluation if obtainable).** Bigelow &
Piantadosi (2016), "A large dataset of generalization patterns in the number
game", Journal of Open Psychology Data, doi 10.5334/jopd.19, CC BY 4.0. About
272,700 yes/no membership judgments over 255 example sets, roughly 10 subjects per
set. Find the data repository linked from the paper and download it (authorized).
If you cannot obtain it, continue with set A and say so prominently.

**Rule: never fit anything to human data in this pilot.** Weightings, mixture
proportions and model choices are fixed before evaluation. If you must tune
something on humans, hold out half of the example sets and report only held-out
numbers.

## 4. Steps, each with a check

### Step 1. Build the restricted OEIS environment
- Parse `stripped.gz`. For each sequence keep positive terms in 1..100 as a set.
- **Truncation pitfall.** `stripped` lists only initial terms. A sequence whose
  listed terms never reach 100 may have more members in 1..100 that are not
  listed. Mark a set **complete** if the largest listed term is >100 and the
  sequence is nondecreasing, or (if keywords are available) the sequence is
  finite and fully listed (`fini` + `full`). Build the main environment from
  complete sets only; report how many sequences this drops, and keep the
  incomplete ones as a separate variant.
- Drop sets with fewer than 2 members. Deduplicate identical sets, keeping a
  count of how many sequences map to each set and the list of A-numbers.
- **Check:** report number of sequences parsed, number complete, number of
  distinct sets, and a histogram of set sizes. Spot-check a dozen known sequences
  (A000040 primes, A000290 squares, A000079 powers of 2, A005843 evens, A000045
  Fibonacci) and confirm their restricted sets are correct.

### Step 2. Inspect the distribution by hand
- List the top 50 distinct sets by duplicate count, with the name of the
  lowest-numbered sequence for each. Look at them yourself and comment.
- Build the classic math hypothesis space explicitly and find each one's rank and
  weight under each weighting from Step 3: odds; evens; squares; cubes; primes;
  multiples of k for k = 3..12; powers of k for k = 2..10; numbers ending in d for
  d = 0..9; plus intervals [a, b] with 1 <= a <= b <= 100.
- **Expected gap: intervals.** OEIS likely contains almost no interval concepts,
  but human similarity-based generalization (`16, 23, 19, 20`) relies on them.
  Quantify how much interval-like mass exists (e.g. sets that are runs of
  consecutive integers) and state the consequence.
- **Check:** a table of classic concepts vs. rank and weight per scheme, and a
  short written judgment: does raw OEIS look usable?

### Step 3. Weighting schemes and OEIS-Bayes
Define weight `w(s)` over distinct sets s:
1. `per-sequence`: w = duplicate count (sampling a sequence uniformly).
2. `per-set`: w = 1 (uniform over distinct sets).
3. `log-count`: w = log(1 + duplicate count).
4. `early-A`: count only sequences with A-number <= 10000 (classic sequences), or
   weight each sequence by a decaying function of A-number; state the choice.
5. `keyword`: count only sequences with `core`, `easy` or `nice` (if available).
6. `cited`: weight each sequence by the number of other entries that reference
   it in `%Y` lines (if available).
7. `mix-intervals`: each of the above mixed 50/50 with a uniform prior over
   intervals of length <= 20. Fix 50/50 in advance; optionally report 25/75 as a
   sensitivity check, not a fit.

Also implement the **Tenenbaum-style baseline**: the classic hypothesis space from
Step 2, half mass on math concepts uniformly, half on intervals uniformly.

For each prior, compute OEIS-Bayes with strong sampling:
`p(y in C | X) = sum_s w(s) |s|^(-n) 1[X subset s] 1[y in s] / sum_s w(s) |s|^(-n) 1[X subset s]`.
Represent sets as a boolean matrix (distinct sets x 100) and vectorize. If no set
contains all of X, report that (the model is undefined there) rather than
smoothing silently.

**Metrics against humans:** for set A, Pearson and Spearman correlation between
model predictions and mean ratings, per example set and pooled. For set B,
per-set correlation with the proportion of yes responses, plus mean
log-likelihood of individual yes/no responses (clip predictions to
[0.01, 0.99]).

**Check:** a table of scheme vs. human fit, with the Tenenbaum baseline as the
reference row, and prediction plots for `16, 8, 2, 64` and `16, 23, 19, 20` for
the best two schemes and the baseline.

### Step 4. Train small networks
- **Training data, generated on the fly:** sample set s with probability
  proportional to w(s) (use the 2 most promising weightings from Step 3); sample
  n uniformly from 1..6 (cap at |s|); sample n distinct examples uniformly from s;
  target = the 100-dim membership vector of s.
- **Model:** permutation-invariant over examples. A small transformer encoder with
  learned embeddings for the 100 numbers, no positional encodings, a pooled or
  CLS output, and a 100-way linear head with independent sigmoids. Loss: binary
  cross-entropy over all 100 outputs.
- **Sizes:** about three, e.g. ~0.1M, ~1M, ~10M parameters. Train each to
  convergence or a fixed budget; report steps and wall time.
- **Bayes-optimal floor:** for a fixed held-out batch of sampled (X, s) pairs,
  compute the BCE of OEIS-Bayes's predictive. That is the lowest achievable loss.
  Report each network's held-out loss vs this floor.

**Evaluations:**
1. Distance to OEIS-Bayes on held-out sampled example sets (mean absolute
   difference of predictive probabilities).
2. Human fit on sets A and B with the same metrics as Step 3, placed in the same
   table as OEIS-Bayes for the same weighting. Is the network closer to humans
   than OEIS-Bayes, and how does this vary with size?
3. Rule vs similarity signature: plot network predictions for `16, 8, 2, 64` and
   `16, 23, 19, 20`.
4. Held-out concept test (one model size suffices): retrain with every set equal
   to powers of 2 within 1..100 removed (and close variants, e.g. powers of 2
   plus or minus one element; state your rule). Then test on `16, 8, 2, 64`.
   OEIS-Bayes without that set cannot predict powers of 2; report what the
   network does.

**Check:** a training-curve plot per size with the Bayes floor marked, plus the
results table.

## 5. Constraints

- Resources: check the machine first. Use at most ~12 GB RAM and at most 4 data
  workers unless the machine clearly has far more. Use a GPU if available.
  Keep each training run under ~1 hour; this is a pilot. Prefer streaming or
  vectorized code over huge in-memory lists.
- Fix random seeds and log them. Save configs and metrics as JSON.
- Do not probe activations or train sparse autoencoders yet. Note anything you
  notice that would matter for that phase.
- Do not inflate results. Small human set A has only 8 example sets; say so
  wherever it limits a conclusion.

## 6. Deliverable

A `REPORT.md` in the project directory, written as notes for a researcher, with:
1. a one-paragraph bottom line answering the three questions in Section 2;
2. the tables and figures from Steps 1 to 4, each with one or two sentences of
   interpretation;
3. a recommendation for which environment and weighting to use next, and why;
4. what failed, what you skipped (e.g. keywords unavailable, set B unobtainable),
   and anything surprising;
5. exact commands to reproduce everything.

Keep code organized as a small package with scripts for each step, so the next
phase can import the environment, OEIS-Bayes and the model.
