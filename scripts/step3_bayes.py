"""Step 3: OEIS-Bayes under each weighting vs humans (sets A and B), plus Tenenbaum baseline.

Set B example sets are split once (seed 0) into a "select" half (used only to pick which weightings
to train networks on) and a "heldout" half (reported). Nothing else is tuned.
Outputs results/step3.json, results/step3_table.md, figs/step3_*.png, data/setB_split.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from oeispilot.bayes import (Prior, classic_concepts, interval_prior, intervals, mix, oeis_prior,
                             predict_examples, tenenbaum_baseline)
from oeispilot.env import DATA, ROOT, load_env
from oeispilot.human import load_set_a, load_set_b
from oeispilot.metrics import fit_set_a, fit_set_b

RES, FIG = ROOT / "results", ROOT / "figs"
SCHEMES = ["per_sequence", "per_set", "log_count", "early_A", "keyword", "cited"]


def split_b(n, seed=0):
    p = DATA / "setB_split.json"
    if p.exists():
        return json.loads(p.read_text())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    sp = dict(seed=seed, select=sorted(perm[: n // 2].tolist()), heldout=sorted(perm[n // 2:].tolist()))
    p.write_text(json.dumps(sp))
    return sp


def build_priors():
    env, env_all = load_env("complete"), load_env("all")
    ints = interval_prior(20)
    math = np.stack(list(classic_concepts().values()))
    Si, _ = intervals(2, 100)
    P = {"tenenbaum": tenenbaum_baseline(),
         "tenenbaum_math_only": Prior(math, np.ones(len(math)), "math").normalized(),
         "intervals_le20_only": ints.normalized()}
    for sc in SCHEMES:
        p = oeis_prior(env, sc)
        P[sc] = p
        for f in (0.25, 0.5, 0.75):
            P[f"{sc}+int{int(f*100)}"] = mix(p, ints, f, f"{sc}+int{int(f*100)}")
    for sc in ["per_sequence", "per_set", "log_count"]:
        P[f"ALL:{sc}"] = oeis_prior(env_all, sc)
        P[f"ALL:{sc}+int50"] = mix(P[f"ALL:{sc}"], ints, 0.5, "")
    return P


def main():
    A, B = load_set_a(), load_set_b()
    sp = split_b(len(B))
    P = build_priors()
    exA, exB = [d["examples"] for d in A], [d["examples"] for d in B]
    rows, preds_A = {}, {}
    for name, prior in P.items():
        for lik in (["strong", "train"] if name in SCHEMES else ["strong"]):
            key = name if lik == "strong" else f"{name} [train-lik]"
            pa = predict_examples(prior, exA, likelihood=lik)
            pb = predict_examples(prior, exB, likelihood=lik)
            preds_A[key] = pa
            undefined_B = [B[i]["key"] for i in range(len(B)) if np.isnan(pb[i]).any()]
            rows[key] = dict(
                n_hyp=int(len(prior.S)), A=fit_set_a(pa, A), B_all=fit_set_b(pb, B),
                B_select=fit_set_b(pb, B, sp["select"]), B_heldout=fit_set_b(pb, B, sp["heldout"]),
                undefined_A=[A[i]["key"] for i in range(len(A)) if np.isnan(pa[i]).any()],
                undefined_B=undefined_B)
            np.save(DATA / f"pred_B_{key.replace(':', '_').replace(' ', '').replace('[', '_').replace(']', '')}.npy", pb)
            print(f"{key:32s} A.r={rows[key]['A']['pooled_r']:.3f} A.mean_r={rows[key]['A']['mean_r']:.3f} "
                  f"B.mean_r={rows[key]['B_all']['mean_r']:.3f} B.ll={rows[key]['B_all']['mean_ll']:.3f} "
                  f"undefB={len(undefined_B)}", flush=True)
    (RES / "step3.json").write_text(json.dumps(rows, indent=1))
    np.savez(DATA / "pred_A_step3.npz", **{k.replace(":", "_"): v for k, v in preds_A.items()})

    # selection of weightings to train on: pure OEIS schemes, by mean_ll on B select half
    sel = sorted(SCHEMES, key=lambda s: -rows[s]["B_select"]["mean_ll"])
    sel_r = sorted(SCHEMES, key=lambda s: -rows[s]["B_select"]["mean_r"])
    (RES / "step3_selection.json").write_text(json.dumps(
        dict(rule="pure OEIS schemes ranked by mean per-response log-lik on set-B select half",
             ranking_ll=sel, ranking_mean_r=sel_r, chosen=sel[:2]), indent=1))
    print("selection by B_select ll:", sel, " by mean_r:", sel_r)

    # table
    def f(x):
        return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
    lines = ["| prior | #hyp | A pooled r | A pooled rho | A mean r | A undef | B mean r | B pooled r | B mean LL | B undef | B-heldout mean r | B-heldout LL |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in rows.items():
        lines.append(f"| {k} | {r['n_hyp']} | {f(r['A']['pooled_r'])} | {f(r['A']['pooled_rho'])} | {f(r['A']['mean_r'])} | "
                     f"{len(r['undefined_A'])} | {f(r['B_all']['mean_r'])} | {f(r['B_all']['pooled_r'])} | "
                     f"{f(r['B_all']['mean_ll'])} | {len(r['undefined_B'])} | {f(r['B_heldout']['mean_r'])} | "
                     f"{f(r['B_heldout']['mean_ll'])} |")
    (RES / "step3_table.md").write_text("\n".join(lines) + "\n")

    # per-set table for set A
    keys = [d["key"] for d in A]
    lines = ["| prior | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for k, r in rows.items():
        lines.append(f"| {k} | " + " | ".join(f(r['A']['per_set'][kk]['r']) for kk in keys) + " |")
    (RES / "step3_setA_perset.md").write_text("\n".join(lines) + "\n")

    # plots: best two pure schemes (by B select ll) + mixes + baseline
    show = ["tenenbaum", sel[0], sel[1], f"{sel[0]}+int50"]
    plot_sets(A, preds_A, show, FIG / "step3_signature.png")


def plot_sets(A, preds, show, path, which=("[16,8,2,64]", "[23,16,19,20]", "[60,52,57,55]", "[25,4,36,81]")):
    fig, axes = plt.subplots(len(which), len(show), figsize=(3.3 * len(show), 2.0 * len(which)),
                             sharex=True, sharey=True, squeeze=False)
    x = np.arange(1, 101)
    for r, key in enumerate(which):
        i = [d["key"] for d in A].index(key)
        d = A[i]
        for c, name in enumerate(show):
            ax = axes[r, c]
            p = preds[name][i]
            ax.bar(x, np.nan_to_num(p), width=1.0, color="tab:blue", alpha=.6, label="model")
            ax.plot(d["probes"], d["ratings"], "o", ms=3, color="k", label="human")
            for e in d["examples"]:
                ax.axvline(e, color="tab:red", lw=.6, alpha=.6)
            if r == 0:
                ax.set_title(name, fontsize=9)
            if c == 0:
                ax.set_ylabel(key, fontsize=8)
            if np.isnan(p).any():
                ax.text(50, .5, "undefined", ha="center")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
