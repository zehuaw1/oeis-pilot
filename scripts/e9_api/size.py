"""Size principle, two measurements (written before the data was seen).

(A) Excess narrowing beyond the no-size-principle counterfactual, any prior.  Under weak sampling, seeing
    X+ = X u {y} only removes rules that lack y, so the X+ posterior equals the X posterior conditioned on
    y in h. If each participant's answers reflect one rule, the X-participants who said yes to y are a sample
    from exactly that conditioned posterior. So: predicted breadth(X+) = mean breadth (probes outside X+) of
    those participants; excess = predicted - observed breadth of the X+-participants.  0 under weak sampling
    for every prior; > 0 under a size principle.  Assumption: answers reflect single rules (checked in the pilot).
    [An earlier estimator - OLS of raw narrowing on endorsement, extrapolated to endorsement = 1 - was dropped:
    validate_beta.py showed it returns -0.08 [-0.15, -0.04] on simulated beta = 0 data, i.e. it is biased.]

(B) Strength beta from rule-level odds (thinking mode, where answers are clean repeated rules).
    A participant's rule h = (yes-set) u (examples).  For two rules h, h' that both contain X+, Bayes with
    p(X|h) proportional to |h|^(-beta n) 1[X subset h] predicts, for ANY prior:
        log-odds(h:h' | X+) - log-odds(h:h' | X) = -beta * (log|h| - log|h'|)
    because the prior cancels in the before/after difference.  Pool (h, h') pairs that occur at least twice in
    both conditions; weighted least squares through the origin -> beta; bootstrap over nested pairs.
    Strong sampling: beta = 1.  Weak sampling: beta = 0.
"""
import itertools, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, human_curves, load


def curves(recs, mode):
    acc = {}
    for r in recs:
        if r["mode"] != mode or r["fmt"] != "list":
            continue
        k = tuple(r["examples"])
        y, a, hs = acc.setdefault(k, [np.zeros(100), np.zeros(100), []])
        for p in r["probes"]: a[p - 1] += 1
        for q in r["yes"]: y[q - 1] += 1
        hs.append(frozenset(r["yes"]) | frozenset(k))
    return {k: (v[0] / np.maximum(v[1], 1), v[1], v[2]) for k, v in acc.items()}


def narrowing_table(curve_of, pairs):
    rows = []
    for X, Xp in pairs:
        if X not in curve_of or Xp not in curve_of:
            continue
        y = (set(Xp) - set(X)).pop()
        cX, cXp = curve_of[X], curve_of[Xp]
        keep = np.ones(100, bool); keep[[v - 1 for v in Xp]] = False
        keep &= ~np.isnan(cX) & ~np.isnan(cXp)
        e = cX[y - 1]
        if np.isnan(e) or keep.sum() < 5:
            continue
        rows.append((X, Xp, float(e), float(np.mean(cX[keep]) - np.mean(cXp[keep]))))
    return rows


def at_full_endorsement(rows, B=5000, seed=0):
    e = np.array([r[2] for r in rows]); d = np.array([r[3] for r in rows])
    def fit(i):
        A = np.c_[np.ones(len(i)), e[i]]
        c, *_ = np.linalg.lstsq(A, d[i], rcond=None)
        return c[0] + c[1]
    rng = np.random.default_rng(seed)
    bs = [fit(rng.integers(0, len(e), len(e))) for _ in range(B)]
    return fit(np.arange(len(e))), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def excess_rows(parts_of, pairs, min_n=5):
    """parts_of[S] = list of (asked set, yes set) per participant. For each nested pair: the no-size-principle
    prediction for X+ is the mean breadth (outside X+) of the X-participants who said yes to y; compare with
    the observed mean breadth of the X+-participants. excess = predicted - observed (> 0 = size principle)."""
    out = []
    for X, Xp in pairs:
        if X not in parts_of or Xp not in parts_of:
            continue
        y = (set(Xp) - set(X)).pop()
        def br(asked, yes):
            q = [v for v in asked if v not in Xp]
            return np.mean([v in yes for v in q]) if q else np.nan
        pred = [br(a, s) for a, s in parts_of[X] if y in a and y in s]
        obs = [br(a, s) for a, s in parts_of[Xp]]
        pred = [v for v in pred if not np.isnan(v)]; obs = [v for v in obs if not np.isnan(v)]
        if len(pred) >= min_n and len(obs) >= min_n:
            out.append((X, Xp, float(np.mean(pred)), float(np.mean(obs))))
    return out


def beta_rows(curve_of, pairs, min_count=2):
    out = []
    for X, Xp in pairs:
        if X not in curve_of or Xp not in curve_of:
            continue
        y = (set(Xp) - set(X)).pop()
        cX = Counter(h for h in curve_of[X][2] if y in h)
        cXp = Counter(curve_of[Xp][2])
        common = [h for h in cX if cX[h] >= min_count and cXp.get(h, 0) >= min_count]
        for h, g in itertools.combinations(common, 2):
            if len(h) == len(g):
                continue
            a, b2, c, d = cXp[h] + .5, cXp[g] + .5, cX[h] + .5, cX[g] + .5
            dlo = (np.log(a) - np.log(b2)) - (np.log(c) - np.log(d))
            var = 1 / a + 1 / b2 + 1 / c + 1 / d
            out.append(((X, Xp), np.log(len(h)) - np.log(len(g)), dlo, 1 / var))
    return out


def beta_fit(rows, B=5000, seed=0):
    groups = sorted({r[0] for r in rows})
    def fit(gs):
        x = np.concatenate([[r[1] for r in rows if r[0] == g] for g in gs])
        d = np.concatenate([[r[2] for r in rows if r[0] == g] for g in gs])
        w = np.concatenate([[r[3] for r in rows if r[0] == g] for g in gs])
        return -np.sum(w * x * d) / np.sum(w * x * x)
    rng = np.random.default_rng(seed)
    bs = [fit([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]
    return fit(groups), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(groups), len(rows)


def boot(v, B=5000, seed=0):
    v = np.asarray(v, float); rng = np.random.default_rng(seed)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    H, _ = human_curves()
    sets = sorted(H)
    pairs = [(a, b) for a, b in itertools.permutations(sets, 2) if set(a) < set(b) and len(b) == len(a) + 1]
    recs, nerr = load(ROOT / "data/e9_api/main.jsonl")
    print(f"records {len(recs)} (logged errors {nerr}); nested pairs {len(pairs)}")
    _, dh = human_curves()
    res = {}
    hparts = {}
    for (k, pid), g in dh.groupby(["k", "id"]):
        hparts.setdefault(k, []).append((set(g.target), set(g.target[g.rating == 1])))
    mparts = {}
    for r in recs:
        mparts.setdefault((r["mode"], tuple(r["examples"])), []).append((set(r["probes"]), set(r["yes"])))
    for label, P in (("humans", hparts),
                     ("haiku direct", {k[1]: v for k, v in mparts.items() if k[0] == "direct"}),
                     ("haiku think", {k[1]: v for k, v in mparts.items() if k[0] == "think"})):
        rows = excess_rows(P, pairs)
        ex = np.array([r[2] - r[3] for r in rows])
        m, lo, hi = boot(ex) if len(ex) else (np.nan,) * 3
        res["excess_" + label] = dict(n_pairs=len(rows), excess=[m, lo, hi],
                                      pred_breadth=float(np.mean([r[2] for r in rows])) if rows else None,
                                      obs_breadth=float(np.mean([r[3] for r in rows])) if rows else None)
        print(f"(A) {label}: pairs={len(rows)}  excess narrowing beyond the no-size-principle prediction = "
              f"{m:.3f} [{lo:.3f}, {hi:.3f}]")
    cT = curves(recs, "think")
    br = beta_rows(cT, pairs)
    if br:
        b, lo, hi, ng, nr = beta_fit(br)
        res["beta_think"] = dict(beta=[b, lo, hi], n_nested_pairs=ng, n_rule_pairs=nr)
        print(f"\n(B) haiku think: beta = {b:.2f} [{lo:.2f}, {hi:.2f}]  from {nr} rule pairs in {ng} nested pairs"
              f"   (strong sampling 1, weak sampling 0)")
    else:
        print("\n(B) not enough recurring rule pairs for beta")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/e9_size.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
