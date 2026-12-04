"""Rule-level tests on thinking-mode answers (each answer = one clean rule h = yes-set u examples).

(1) Rule-level exchange test. Bayes, any prior, any sampling assumption f(h):
        P(h | x) / P(h' | x) = [p(h) f(h)] / [p(h') f(h')]     for every shown x in h n h'
    i.e. the odds between two rules cannot depend on WHICH shared example is shown. For each rule pair and the
    shown examples they share, measure heterogeneity of the log-odds across examples (Cochran's Q). Sum over
    pairs; calibrate against simulated Bayesian samplers with the SAME counts (parametric null).
(2) Generator boost. For 'multiples of a' rules (h = {a, 2a, ...} within 1..100): log-odds of the rule vs all
    other rules containing the shown x, when x == a (the generator) vs when x is another multiple of a.
    Under Bayes the odds of h against any FIXED competitor are the same for every x in both; a systematic
    boost at x == a is example-driven hypothesis generation.
"""
import itertools, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load

def multiples(a):
    return frozenset(range(a, 101, a))

def rule_counts(recs, mode="think"):
    by = defaultdict(Counter)
    for r in recs:
        if r["mode"] == mode and len(r["examples"]) == 1:
            x = r["examples"][0]
            by[x][frozenset(r["yes"]) | {x}] += 1
    return by

def exchange_Q(by, min_each=1, min_x=2):
    rules = Counter()
    for x, c in by.items():
        for h, n in c.items(): rules[h] += n
    common = [h for h, n in rules.items() if n >= 4]
    Q = 0.0; df = 0; npairs = 0
    for h, g in itertools.combinations(common, 2):
        shared = [x for x in by if x in h and x in g and by[x][h] >= min_each and by[x][g] >= min_each]
        if len(shared) < min_x:
            continue
        lo = np.array([np.log(by[x][h] + .5) - np.log(by[x][g] + .5) for x in shared])
        w = np.array([1 / (1 / (by[x][h] + .5) + 1 / (by[x][g] + .5)) for x in shared])
        m = np.sum(w * lo) / np.sum(w)
        Q += np.sum(w * (lo - m) ** 2); df += len(shared) - 1; npairs += 1
    return Q, df, npairs

def generator_boost(by):
    rows = []
    for a in range(2, 51):
        h = multiples(a)
        xs = [x for x in by if x in h and sum(by[x].values()) > 0]
        if a not in xs or len(xs) < 2:
            continue
        def lo(x):
            n = sum(by[x].values()); k = by[x][h]
            return np.log(k + .5) - np.log(n - k + .5)
        rows.append((a, lo(a), float(np.mean([lo(x) for x in xs if x != a])), len(xs) - 1))
    return rows

def fit_prior(by, iters=500):
    """Maximum-likelihood prior over the observed rules for the Bayesian model P(h|x) = p(h)1[x in h]/Z_x
    (any sampling factor f(h) is absorbed into p). Fixed-point (Zermelo) iteration."""
    rules = Counter()
    for c in by.values(): rules.update(c)
    H = list(rules); xs = list(by)
    cover = np.array([[x in h for x in xs] for h in H], float)
    nxh = np.array([[by[x][h] for x in xs] for h in H], float)
    Nx = nxh.sum(0)
    p = np.ones(len(H)) / len(H)
    for _ in range(iters):
        Z = p @ cover
        denom = cover @ np.where(Z > 0, Nx / np.maximum(Z, 1e-300), 0)
        p = np.where(denom > 0, nxh.sum(1) / np.maximum(denom, 1e-300), 0); p /= p.sum()
    return H, xs, cover, p, Nx


def bayes_null(by, B=200, seed=0):
    """Parametric bootstrap: Bayesian samplers with the ML prior and the same per-example counts.
    Returns null draws of (Q/df, generator boost)."""
    rng = np.random.default_rng(seed)
    H, xs, cover, p, Nx = fit_prior(by)
    out = []
    for _ in range(B):
        sim = {}
        for j, x in enumerate(xs):
            w = p * cover[:, j]
            sim[x] = Counter() if w.sum() == 0 or Nx[j] == 0 else Counter(H[i] for i in rng.choice(len(H), int(Nx[j]), p=w / w.sum()))
        Q, df, _ = exchange_Q(sim)
        gb = generator_boost(sim)
        out.append((Q / max(df, 1), np.mean([g - o for _, g, o, _ in gb]) if gb else np.nan))
    return np.array(out)


def main():
    recs, _ = load(ROOT / "data/e9_api/main.jsonl")
    by = rule_counts(recs)
    n = sum(sum(c.values()) for c in by.values())
    print(f"thinking-mode answers on one-example sets: {n} across {len(by)} examples; distinct rules {len(set().union(*[set(c) for c in by.values()]))}")
    Q, df, npairs = exchange_Q(by)
    nulls = bayes_null(by); null = nulls[:, 0]; gnull = nulls[:, 1]
    res = dict(Q_per_df=Q / max(df, 1), df=df, rule_pairs=npairs, null_mean=float(null.mean()),
               null_95=float(np.percentile(null, 95)), p=float((np.sum(null >= Q / max(df, 1)) + 1) / (len(null) + 1)))
    print(f"(1) rule-level exchange test: Q/df = {res['Q_per_df']:.2f} on {df} df from {npairs} rule pairs;"
          f" Bayesian null {res['null_mean']:.2f} (95th pct {res['null_95']:.2f}), p = {res['p']:.3f}")
    rows = generator_boost(by)
    if rows:
        d = np.array([r[1] - r[2] for r in rows])
        rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        res["generator_boost"] = dict(mean_logodds_boost=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                      n_rules=len(rows), detail=[(a, round(g, 2), round(o, 2), k) for a, g, o, k in rows])
        gn = gnull[~np.isnan(gnull)]
        res["generator_boost"]["null_mean"] = float(gn.mean()); res["generator_boost"]["null_95"] = float(np.percentile(gn, 95))
        res["generator_boost"]["p"] = float((np.sum(gn >= d.mean()) + 1) / (len(gn) + 1))
        print(f"(2) generator boost for 'multiples of a': log-odds when shown a minus when shown another multiple ="
              f" {d.mean():+.2f} [{np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}] over {len(rows)} rules;"
              f" Bayesian null {gn.mean():+.2f} (95th pct {np.percentile(gn,95):+.2f}), p = {res['generator_boost']['p']:.3f}")
        for a, g, o, k in rows: print(f"      a={a:3d}: shown a {g:+.2f}  vs shown other multiples {o:+.2f}  ({k} others)")
    top = Counter(); [top.update(c) for c in by.values()]
    print("most common rules:", [(sorted(h)[:6], len(h), c) for h, c in top.most_common(6)])
    (ROOT / "results/e9_rules.json").write_text(json.dumps(res, indent=1, default=str))

if __name__ == "__main__":
    if sys.argv[1:] == ["validate"]:
        # Bayesian samplers from a known prior: the test must NOT reject, and the generator boost must be ~0
      for seed in range(10, 30):
          rng = np.random.default_rng(seed)
          H = [multiples(a) for a in range(2, 21)] + [frozenset(range(1, 101, 2)), frozenset(range(2, 101, 2))]
          H += [frozenset(rng.choice(np.arange(1, 101), rng.integers(3, 30), replace=False).tolist()) for _ in range(40)]
          prior = rng.gamma(0.5, 1, len(H)); xs = sorted(rng.choice(np.arange(2, 101), 55, replace=False).tolist())
          by = {}
          for x in xs:
              w = np.array([prior[i] / len(h) if x in h else 0 for i, h in enumerate(H)])
              by[x] = Counter(H[i] for i in rng.choice(len(H), 50, p=w / w.sum()))
          Q, df, npairs = exchange_Q(by); nl = bayes_null(by, B=60)
          d = np.mean([g - o for _, g, o, _ in generator_boost(by)])
          print(f"VALIDATE seed {seed}: rule test Q/df={Q/df:.2f} null {nl[:,0].mean():.2f} p={(np.sum(nl[:,0] >= Q/df)+1)/61:.2f}"
                f" | generator boost {d:+.2f} null {np.nanmean(nl[:,1]):+.2f} p={(np.sum(nl[:,1] >= d)+1)/61:.2f}")
    else:
        main()
