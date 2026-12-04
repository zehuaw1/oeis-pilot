"""E3: spectral structure of the environment vs humans.

Environment: C_ij = sum_s w(s) 1[i in s] 1[j in s] / |s| (w normalized to sum 1). Note p_OEIS-Bayes(j | X={i})
= C_ij / C_ii exactly, so C is the single-example generalization matrix. We eigendecompose the symmetric
normalization K = D^-1/2 C D^-1/2, D = diag(C).
Human: Q[s, j] = yes-proportion for target j given example set s (255 x 100); cells where j is one of the examples
are set to NaN (trivially ~1). H_ij = Pearson correlation across example sets of Q[:, i] and Q[:, j]
(pairwise complete). Model counterparts H_model use the same procedure on model predictions for the same 255 sets.
Eigenvector naming: R^2 of each eigenvector regressed on fixed feature groups over 1..100.
Outputs results/e3.json, results/e3_table.md, figs/e3_eigvecs.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oeispilot.bayes import tenenbaum_baseline
from oeispilot.env import DATA, RAW, ROOT
from oeispilot.evalh import human_b
from oeispilot.phase2 import SCHEMES3, env_m, math_rules, oeis, predB, with_intervals

RES, FIG = ROOT / "results", ROOT / "figs"
M_STAR = json.loads((RES / "e0.json").read_text())["m_star"]
nums = np.arange(1, 101)


def feature_groups():
    # non-overlapping Fourier groups: parity (period 2), mod3, mod4 (period-4 terms only),
    # mod5 (periods 5, 5/2), last digit beyond parity/mod5 (periods 10, 10/3)
    four = lambda periods: np.stack([f(2 * np.pi * nums / P) for P in periods for f in (np.cos, np.sin)], 1)
    g = {"parity": np.cos(np.pi * nums)[:, None], "mod3": four([3]), "mod4": four([4]),
         "mod5": four([5, 5 / 2]), "lastdigit": four([10, 10 / 3])}
    z = (nums - 50.5) / 29
    g["magnitude"] = np.stack([z, z ** 2 - (z ** 2).mean(), z ** 3], 1)
    g["log_n"] = np.log(nums)[:, None]
    g["is_1"] = (nums == 1).astype(float)[:, None]
    sq = np.isin(nums, [k * k for k in range(1, 11)])
    pw = np.isin(nums, [2 ** k for k in range(7)] + [3 ** k for k in range(5)] + [5, 25, 7, 49, 10, 100])
    pr = np.array([n > 1 and all(n % d for d in range(2, int(n ** .5) + 1)) for n in nums])
    g["squares"] = sq.astype(float)[:, None]
    g["powers"] = pw.astype(float)[:, None]
    g["primes"] = pr.astype(float)[:, None]
    return g


FG = feature_groups()


def name_vec(v):
    out = {}
    for k, F in FG.items():
        A = np.column_stack([np.ones(100), F])
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        res = v - A @ coef
        out[k] = float(1 - res.var() / v.var())
    best = sorted(out.items(), key=lambda t: -t[1])[:2]
    return out, " + ".join(f"{k}({r:.2f})" for k, r in best)


def env_matrix(env, scheme):
    S, w = env.prior(scheme)
    w = w / w.sum()
    Sf = S.astype(float)
    C = (Sf * (w / Sf.sum(1))[:, None]).T @ Sf
    d = np.sqrt(np.diag(C))
    return C, C / d[:, None] / d[None]


def cogen(Q):
    df = pd.DataFrame(Q)
    return df.corr(min_periods=50).to_numpy()


def human_Q(rows=None):
    B, _, _ = human_b()
    Q = np.full((len(B), 100), np.nan)
    for i, d in enumerate(B):
        Q[i, d["probes"] - 1] = d["p_yes"]
        Q[i, np.array(d["examples"]) - 1] = np.nan
    return Q


def model_Q(P):
    B, _, _ = human_b()
    Q = P.copy()
    for i, d in enumerate(B):
        Q[i, np.array(d["examples"]) - 1] = np.nan
    return Q


def split_half_H(seed):
    d = pd.read_csv(RAW / "bigelow" / "numbergame_data.tab", usecols=["set", "id", "target", "rating"])
    B, _, _ = human_b()
    keys = [b["key"] for b in B]
    d["key"] = d.set.astype(str).str.replace(" ", "")
    rng = np.random.default_rng(seed)
    Qa = np.full((len(B), 100), np.nan); Qb = Qa.copy()
    for i, (k, g) in enumerate(d.groupby("key")):
        j = keys.index(k)
        ids = g.id.unique(); rng.shuffle(ids)
        h = g.id.isin(ids[: len(ids) // 2])
        a = g[h].groupby("target").rating.mean(); b = g[~h].groupby("target").rating.mean()
        Qa[j, a.index - 1] = a.values; Qb[j, b.index - 1] = b.values
        ex = np.array(B[j]["examples"]) - 1
        Qa[j, ex] = np.nan; Qb[j, ex] = np.nan
    return cogen(Qa), cogen(Qb)


def offdiag_r(A, B, same_parity=None):
    iu = np.triu_indices(100, 1)
    a, b = A[iu], B[iu]
    if same_parity is not None:
        sp = (iu[0] % 2) == (iu[1] % 2)
        keep = sp if same_parity else ~sp
        a, b = a[keep], b[keep]
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def top_eig(A, k=20):
    A = np.nan_to_num(A)
    A = (A + A.T) / 2
    w, V = np.linalg.eigh(A)
    o = np.argsort(-w)
    return w[o][:k], V[:, o][:, :k]


def subspace_overlap(U, V, k):
    s = np.linalg.svd(U[:, :k].T @ V[:, :k], compute_uv=False)
    return float(np.mean(s ** 2))  # mean squared cosine of principal angles


def main():
    env = env_m(M_STAR)
    H = cogen(human_Q())
    out = dict(m_star=M_STAR)
    # human reliability (split-half matrix correlation, 5 splits)
    rel = []
    for s in range(5):
        Ha, Hb = split_half_H(s)
        rel.append(offdiag_r(Ha, Hb))
    out["human_split_half_matrix_r"] = float(np.mean(rel))
    out["human_split_half_matrix_r_same_parity"] = float(np.mean([offdiag_r(*split_half_H(s), True) for s in range(3)]))
    out["human_split_half_matrix_r_spearman_brown"] = float(2 * np.mean(rel) / (1 + np.mean(rel)))

    mats = {}
    for sc in SCHEMES3:
        C, K = env_matrix(env, sc)
        mats[f"env C ({sc}, normalized)"] = K
        mats[f"OEIS-Bayes {sc}: co-generalization"] = cogen(model_Q(predB(oeis(env, sc))))
    mats["math rules: co-generalization"] = cogen(model_Q(predB(math_rules())))
    mats["Tenenbaum baseline (phase 1): co-generalization"] = cogen(model_Q(predB(tenenbaum_baseline())))
    mats["OEIS per_set + int(0.12, E1 dev-fit): co-generalization"] = cogen(model_Q(predB(with_intervals(oeis(env, "per_set"), 0.12))))
    wh, Vh = top_eig(H)
    comp = {}
    for name, A in mats.items():
        wa, Va = top_eig(A)
        comp[name] = dict(matrix_r_vs_human=offdiag_r(A, H), matrix_r_same_parity=offdiag_r(A, H, True),
                          matrix_r_diff_parity=offdiag_r(A, H, False),
                          subspace_overlap={k: subspace_overlap(Vh, Va, k) for k in [1, 2, 3, 5, 10]},
                          human_eig_proj_on_model_top20=[float(np.sum((Va.T @ Vh[:, i]) ** 2)) for i in range(10)])
        print(name, round(comp[name]["matrix_r_vs_human"], 3), {k: round(v, 2) for k, v in comp[name]["subspace_overlap"].items()}, flush=True)
    out["comparisons"] = comp
    # naming
    names = {}
    for label, A in [("human", H), ("env per_set", mats["env C (per_set, normalized)"]),
                     ("env cited", mats["env C (cited, normalized)"]),
                     ("OEIS-Bayes per_set cogen", mats["OEIS-Bayes per_set: co-generalization"])]:
        w, V = top_eig(A, 10)
        names[label] = [dict(eig=float(w[i]), frac=float(w[i] / np.trace(np.nan_to_num(A))), **dict(zip(["r2", "name"], name_vec(V[:, i])))) for i in range(10)]
    out["eigvec_names"] = names
    (RES / "e3.json").write_text(json.dumps(out, indent=1))

    lines = [f"Human split-half matrix r = {out['human_split_half_matrix_r']:.3f} (Spearman-Brown {out['human_split_half_matrix_r_spearman_brown']:.3f}); same-parity pairs only: {out['human_split_half_matrix_r_same_parity']:.3f}", "",
             "| matrix | off-diag r vs human | r, same-parity pairs | r, cross-parity pairs | overlap k=1 | k=3 | k=5 | k=10 |", "|---|---|---|---|---|---|---|---|"]
    for n, c in comp.items():
        o = c["subspace_overlap"]
        lines.append(f"| {n} | {c['matrix_r_vs_human']:.3f} | {c['matrix_r_same_parity']:.3f} | {c['matrix_r_diff_parity']:.3f} | {o[1]:.2f} | {o[3]:.2f} | {o[5]:.2f} | {o[10]:.2f} |")
    lines += ["", "| # | human eigvec (frac var) | best features (R^2) | proj. on OEIS-Bayes top-20 | proj. on env C top-20 | env per_set eigvec | env cited eigvec |", "|---|---|---|---|---|---|---|"]
    for i in range(10):
        lines.append(f"| {i+1} | {names['human'][i]['frac']:.3f} | {names['human'][i]['name']} | "
                     f"{comp['OEIS-Bayes per_set: co-generalization']['human_eig_proj_on_model_top20'][i]:.2f} | "
                     f"{comp['env C (per_set, normalized)']['human_eig_proj_on_model_top20'][i]:.2f} | "
                     f"{names['env per_set'][i]['name']} | {names['env cited'][i]['name']} |")
    (RES / "e3_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(10, 3, figsize=(13, 14), sharex=True)
    for c, (label, A) in enumerate([("human co-generalization", H), ("env C per_set (normalized)", mats["env C (per_set, normalized)"]),
                                    ("env C cited (normalized)", mats["env C (cited, normalized)"])]):
        w, V = top_eig(A, 10)
        for i in range(10):
            v = V[:, i] * np.sign(V[np.argmax(np.abs(V[:, i])), i])
            axes[i, c].bar(nums, v, width=1, color=["tab:blue", "tab:orange", "tab:green"][c])
            axes[i, c].set_ylabel(f"#{i+1}", fontsize=7)
            axes[i, c].tick_params(labelsize=6)
            axes[i, c].text(0.01, 0.8, name_vec(V[:, i])[1], transform=axes[i, c].transAxes, fontsize=6)
        axes[0, c].set_title(label, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "e3_eigvecs.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
