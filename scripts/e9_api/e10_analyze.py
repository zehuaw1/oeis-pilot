"""e10 analysis: the e9 tests, unchanged, run per condition (base / teacher / random) and mode.
Pre-registered predictions: docs/PREREG_SAMPLING.md. Writes results/e10_sampling.json.
Primary contrast: exchange ratio random vs base per mode, paired bootstrap over the 55 example sets
(same resampled sets in both conditions). Secondary: participant-level bootstrap within sets.
"""
import itertools, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, human_curves, load
from exch import stat, test
import rules as R
import size as S

H, dh = human_curves()
xs = sorted(k[0] for k in H if len(k) == 1); M = len(xs); ix = {x: i for i, x in enumerate(xs)}
sets = sorted(H)
pairs = [(a, b) for a, b in itertools.permutations(sets, 2) if set(a) < set(b) and len(b) == len(a) + 1]
base, e0 = load(ROOT / "data/e9_api/main.jsonl")
new, e1 = load(ROOT / "data/e10_sampling/sampling.jsonl")
RECS = {"base": base, "teacher": [r for r in new if r.get("cond") == "teacher"],
        "random": [r for r in new if r.get("cond") == "random"]}
MODES = ("direct", "think")


def KN(recs, mode, boot_rng=None):
    """Per example: stack its participants; optional participant bootstrap within each example."""
    per = {}
    for r in recs:
        if r["mode"] == mode and len(r["examples"]) == 1 and r["examples"][0] in ix:
            per.setdefault(r["examples"][0], []).append(r)
    K = np.zeros((M, M)); N = np.zeros((M, M))
    for x, rs in per.items():
        if boot_rng is not None:
            rs = [rs[j] for j in boot_rng.integers(0, len(rs), len(rs))]
        i = ix[x]
        for r in rs:
            yes = set(r["yes"])
            for p in r["probes"]:
                if p in ix and p != x:
                    N[i, ix[p]] += 1; K[i, ix[p]] += p in yes
    return K, N


def sub(K, N, idx):
    """Example-set bootstrap: keep only the sampled examples (duplicates become separate nodes)."""
    return K[np.ix_(idx, idx)], N[np.ix_(idx, idx)]


def diagnose(K, N):
    _, a, (I, J, res, w, p) = stat(K, N, return_fit=True)
    x = np.array(xs)[I]; y = np.array(xs)[J]; sgn = np.sign(y - x)
    F = np.c_[sgn, (y % x == 0).astype(float) - (x % y == 0).astype(float),
              sgn * (x // 10 == y // 10), sgn * np.abs(np.log(y / x))]
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(F * sw[:, None], res * sw, rcond=None)
    return dict(zip(["order", "divides", "decade", "ratio"], map(float, coef)))


def human_fit(recs, mode):
    """Correlation of the model's yes-rate with humans over all (one-example set, probe) cells humans rated."""
    acc = {}
    for r in recs:
        if r["mode"] == mode and len(r["examples"]) == 1:
            y, n = acc.setdefault(r["examples"][0], [np.zeros(100), np.zeros(100)])
            for p in r["probes"]: n[p - 1] += 1
            for q in r["yes"]: y[q - 1] += 1
    m, h = [], []
    for x, (y, n) in acc.items():
        hh, hn = H[(x,)]
        ok = (hn > 0) & (n > 0); ok[x - 1] = False
        m += list(y[ok] / n[ok]); h += list(hh[ok])
    return float(np.corrcoef(m, h)[0, 1])


def main(B=200, BB=200):
    print(f"records: base {len(base)}, teacher {len(RECS['teacher'])}, random {len(RECS['random'])}; errors {e0}+{e1}")
    res = {}
    rng = np.random.default_rng(0)
    for mode in MODES:
        KNs = {c: KN(RECS[c], mode) for c in RECS}
        for c, (K, N) in KNs.items():
            if N.sum() == 0:
                continue
            t = test(K, N, B=B)
            n1 = [r for r in RECS[c] if r["mode"] == mode and len(r["examples"]) == 1]
            t.update(n_calls=len(n1), breadth=float(np.mean([len(r["yes"]) for r in n1])),
                     human_r=human_fit(RECS[c], mode), diagnostics=diagnose(K, N))
            res[f"{c}|{mode}|exchange"] = t
            print(f"[{mode:6s}] {c:7s} calls={t['n_calls']:5d} mean#yes={t['breadth']:5.1f} r_humans={t['human_r']:.3f}"
                  f"  exchange ratio {t['ratio']:.2f} (p={t['p']:.3f})  divides {t['diagnostics']['divides']:+.3f}"
                  f" order {t['diagnostics']['order']:+.3f}")
        # paired contrasts vs base: example-set bootstrap (primary) and participant bootstrap (secondary)
        if all(KNs[c][1].sum() > 0 for c in RECS):
            nm = {c: res[f"{c}|{mode}|exchange"]["null_mean"] for c in RECS}
            for c in ("random", "teacher"):
                d_set, d_par = [], []
                for _ in range(BB):
                    idx = rng.integers(0, M, M)
                    rc = stat(*sub(*KNs[c], idx)) / nm[c]; rb = stat(*sub(*KNs["base"], idx)) / nm["base"]
                    d_set.append(rc - rb)
                    d_par.append(stat(*KN(RECS[c], mode, rng)) / nm[c] - stat(*KN(RECS["base"], mode, rng)) / nm["base"])
                obs = res[f"{c}|{mode}|exchange"]["ratio"] - res[f"base|{mode}|exchange"]["ratio"]
                res[f"{c}-base|{mode}|ratio_diff"] = dict(diff=obs, ci_sets=list(np.percentile(d_set, [2.5, 97.5])),
                                                          ci_participants=list(np.percentile(d_par, [2.5, 97.5])))
                print(f"          ratio {c} - base = {obs:+.2f}  set-bootstrap CI [{np.percentile(d_set,2.5):+.2f},"
                      f" {np.percentile(d_set,97.5):+.2f}]  participant CI [{np.percentile(d_par,2.5):+.2f}, {np.percentile(d_par,97.5):+.2f}]")
    # rule level (think)
    for c, recs in RECS.items():
        by = R.rule_counts(recs)
        if not by:
            continue
        Q, df, npairs = R.exchange_Q(by); nl = R.bayes_null(by, B=B)
        gb = R.generator_boost(by); g = float(np.mean([a - b for _, a, b, _ in gb])) if gb else np.nan
        top = Counter(); [top.update(v) for v in by.values()]
        res[f"{c}|think|rules"] = dict(Q_per_df=Q / df, df=df, rule_pairs=npairs, null_mean=float(nl[:, 0].mean()),
                                       null_95=float(np.percentile(nl[:, 0], 95)),
                                       p=float((np.sum(nl[:, 0] >= Q / df) + 1) / (B + 1)), generator_boost=g,
                                       distinct_rules=len(top))
        print(f"[think ] {c:7s} rule-level Q/df {Q/df:.2f} (null 95th {np.percentile(nl[:,0],95):.2f}),"
              f" generator boost {g:+.2f}, distinct rules {len(top)}")
    # size principle
    for c, recs in RECS.items():
        for mode in MODES:
            P = {}
            for r in recs:
                if r["mode"] == mode:
                    P.setdefault(tuple(r["examples"]), []).append((set(r["probes"]), set(r["yes"])))
            rows = S.excess_rows(P, pairs)
            if rows:
                m, lo, hi = S.boot([a - b for _, _, a, b in rows])
                res[f"{c}|{mode}|excess"] = dict(n_pairs=len(rows), excess=[m, lo, hi])
                print(f"[{mode:6s}] {c:7s} excess narrowing {m:.3f} [{lo:.3f}, {hi:.3f}] ({len(rows)} pairs)")
        br = S.beta_rows(S.curves(recs, "think"), pairs)
        if len(br) >= 5:
            b, lo, hi, ng, nr = S.beta_fit(br)
            res[f"{c}|think|beta"] = dict(beta=[b, lo, hi], n_nested_pairs=ng, n_rule_pairs=nr)
            print(f"[think ] {c:7s} beta {b:.2f} [{lo:.2f}, {hi:.2f}] ({nr} rule pairs, {ng} nested pairs)")
    (ROOT / "results/e10_sampling.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
