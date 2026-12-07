"""Export everything the paper figures need into paper/figures/data/ as small CSVs.
paper/figures/make_figs.py then draws the figures from those CSVs alone (numpy, pandas, matplotlib).

Run:  uv run --no-project --with numpy --with pandas python scripts/e9_api/export_fig_data.py
Needs raw/bigelow/numbergame_data.tab (human data) and the Haiku response logs in data/.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT
from exch import stat, coherent_projection
import e10_analyze as A
import rules as R
import size as S

OUT = ROOT / "paper/figures/data"; OUT.mkdir(parents=True, exist_ok=True)
B_NULL, B_BOOT, N_SUB = 500, 1000, 100
rng = np.random.default_rng(0)
xs, ix, M = A.xs, A.ix, A.M


def human_KN():
    K = np.zeros((M, M)); N = np.zeros((M, M))
    for x in xs:
        h, n = A.H[(x,)]
        for y in xs:
            if y != x and n[y - 1] > 0:
                N[ix[x], ix[y]] = n[y - 1]; K[ix[x], ix[y]] = round(h[y - 1] * n[y - 1])
    return K, N


def null_draws(K, N, B):
    """Statistic on B datasets simulated from the nearest Bayesian (coherent) version of (K, N)."""
    Q = coherent_projection(K, N); ok = ~np.isnan(Q); out = []
    for _ in range(B):
        Ks = np.zeros_like(K); Ks[ok] = rng.binomial(N[ok].astype(int), Q[ok]); out.append(stat(Ks, N))
    return np.array(out)


# ---------------- per-cell counts (the input of the exchange-rate test)
KN = {"humans": human_KN(),
      "quick": A.KN(A.RECS["base"], "direct"), "thinking": A.KN(A.RECS["base"], "think"),
      "teacher": A.KN(A.RECS["teacher"], "think"), "random": A.KN(A.RECS["random"], "think")}
rows = []
for g, (K, N) in KN.items():
    for i, j in zip(*np.nonzero(N)):
        rows.append((g, xs[i], xs[j], int(K[i, j]), int(N[i, j])))
pd.DataFrame(rows, columns=["group", "example", "probe", "yes", "asked"]).to_csv(OUT / "cell_counts.csv", index=False)

# ---------------- exchange-rate test: observed ratio, Bayesian null draws, example-set bootstrap
summ, nulls, boots = [], [], []
for g, (K, N) in KN.items():
    obs = stat(K, N); nd = null_draws(K, N, B_NULL); nm = nd.mean()
    bs = []
    for _ in range(B_BOOT):
        idx = rng.integers(0, M, M); bs.append(stat(*A.sub(K, N, idx)) / nm)
    bs = np.array(bs)
    pos = N[N > 0]
    summ.append(dict(group=g, responses_per_cell=float(np.median(pos)), statistic=obs, null_mean=nm, null_sd=nd.std(),
                     ratio=obs / nm, p=(np.sum(nd >= obs) + 1) / (B_NULL + 1),
                     null_lo=np.percentile(nd / nm, 2.5), null_hi=np.percentile(nd / nm, 97.5),
                     boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5), kind="full data"))
    nulls += [(g, k, v) for k, v in enumerate(nd / nm)]
    boots += [(g, k, v) for k, v in enumerate(bs)]
    print(f"{g:9s} ratio {obs/nm:.2f}  null 95% [{summ[-1]['null_lo']:.2f}, {summ[-1]['null_hi']:.2f}]"
          f"  set-bootstrap 95% [{summ[-1]['boot_lo']:.2f}, {summ[-1]['boot_hi']:.2f}]  p {summ[-1]['p']:.3f}", flush=True)

# ---------------- power check: Haiku cut down to the human sample size, cell by cell
Kh, Nh = KN["humans"]
for g in ("quick", "thinking"):
    K, N = KN[g]; n = np.minimum(Nh, N).astype(int); keep = n > 0
    rs, ps, nulls_sub = [], [], []
    for s in range(N_SUB):
        Ks = np.zeros_like(K)
        Ks[keep] = rng.hypergeometric(K[keep].astype(int), (N - K)[keep].astype(int), n[keep])
        Ns = np.where(keep, n, 0).astype(float)
        obs = stat(Ks, Ns); nd = null_draws(Ks, Ns, 100)
        rs.append(obs / nd.mean()); ps.append((np.sum(nd >= obs) + 1) / 101); nulls_sub.append(nd / nd.mean())
    rs, ps = np.array(rs), np.array(ps)
    summ.append(dict(group=f"{g}_at_human_n", responses_per_cell=float(np.median(n[keep])), ratio=float(np.median(rs)),
                     p=float(np.median(ps)), sub_lo=np.percentile(rs, 2.5), sub_hi=np.percentile(rs, 97.5),
                     share_p_below_05=float(np.mean(ps < 0.05)), kind=f"{N_SUB} random subsamples",
                     null_lo=np.percentile(np.concatenate(nulls_sub), 2.5),
                     null_hi=np.percentile(np.concatenate(nulls_sub), 97.5)))
    boots += [(f"{g}_at_human_n", k, v) for k, v in enumerate(rs)]
    print(f"{g} at human n: ratio median {np.median(rs):.2f} [{np.percentile(rs,2.5):.2f}, {np.percentile(rs,97.5):.2f}],"
          f" significant (p<.05) in {np.mean(ps<.05):.0%} of subsamples", flush=True)
pd.DataFrame(summ).to_csv(OUT / "exchange_summary.csv", index=False)
pd.DataFrame(nulls, columns=["group", "draw", "ratio"]).to_csv(OUT / "exchange_null_draws.csv", index=False)
pd.DataFrame(boots, columns=["group", "draw", "ratio"]).to_csv(OUT / "exchange_bootstrap_draws.csv", index=False)

# ---------------- primes vs odd numbers, per shown odd prime
ODDS = frozenset(range(1, 101, 2))
PR = frozenset(p for p in range(2, 101) if all(p % q for q in range(2, int(p ** .5) + 1)))
rows = []
for c, lab in (("base", "original"), ("teacher", "teacher"), ("random", "random")):
    by = R.rule_counts(A.RECS[c])
    for x in sorted(by):
        if x in ODDS and x in PR:
            kp, ko, n = by[x][PR], by[x][ODDS], sum(by[x].values())
            rows.append((lab, x, kp, ko, n, np.log((kp + .5) / (ko + .5)), np.sqrt(1 / (kp + .5) + 1 / (ko + .5))))
pd.DataFrame(rows, columns=["condition", "shown", "n_primes", "n_odds", "n_answers", "log_odds", "se"]).to_csv(
    OUT / "prime_odds.csv", index=False)

# ---------------- excess narrowing (size principle), answers naming only the examples dropped
hp = {}
for (k, pid), g in A.dh.groupby(["k", "id"]):
    s = set(g.target[g.rating == 1])
    if s - set(k): hp.setdefault(k, []).append((set(g.target), s))
groups = {"humans": hp}
for m, lab in (("direct", "quick"), ("think", "thinking")):
    P = {}
    for r in A.RECS["base"]:
        if r["mode"] == m and set(r["yes"]) - set(r["examples"]):
            P.setdefault(tuple(r["examples"]), []).append((set(r["probes"]), set(r["yes"])))
    groups[lab] = P
rows, summ = [], []
for g, P in groups.items():
    er = S.excess_rows(P, A.pairs)
    rows += [(g, "_".join(map(str, X)), "_".join(map(str, Xp)), a, b, a - b) for X, Xp, a, b in er]
    m, lo, hi = S.boot([a - b for _, _, a, b in er]); summ.append((g, len(er), m, lo, hi))
pd.DataFrame(rows, columns=["group", "X", "X_plus", "predicted_breadth", "observed_breadth", "excess"]).to_csv(
    OUT / "excess_pairs.csv", index=False)
pd.DataFrame(summ, columns=["group", "n_pairs", "excess", "ci_lo", "ci_hi"]).to_csv(OUT / "excess_summary.csv", index=False)

# ---------------- rule-level test (thinking mode), from the e10 analysis
X = json.loads((ROOT / "results/e10_sampling.json").read_text())
pd.DataFrame([dict(condition=lab, **{k: X[f"{c}|think|rules"][k] for k in ("Q_per_df", "null_mean", "null_95", "p", "df")})
              for c, lab in (("teacher", "teacher"), ("base", "original"), ("random", "random"))]).to_csv(
    OUT / "rules_summary.csv", index=False)
print("wrote", sorted(p.name for p in OUT.iterdir()))
