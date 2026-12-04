"""Step 4 evaluation: collect trained runs, compare to OEIS-Bayes and humans, make figures.

Outputs results/step4.json, results/step4_table.md, figs/step4_curves.png, figs/step4_signature.png,
figs/step4_holdout_pow2.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from oeispilot.bayes import oeis_prior_from, predict_examples, tenenbaum_baseline
from oeispilot.env import DATA, ROOT, load_env, mask_to_list
from oeispilot.human import load_set_a, load_set_b
from oeispilot.metrics import fit_set_a, fit_set_b

RES, FIG, RUNS = ROOT / "results", ROOT / "figs", ROOT / "runs"
SCHEMES, SIZES = ["per_set", "log_count"], ["S", "M", "L"]


def f(x):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def main():
    A, B = load_set_a(), load_set_b()
    split = json.loads((DATA / "setB_split.json").read_text())
    env = load_env("complete")
    exA, exB = [d["examples"] for d in A], [d["examples"] for d in B]
    rows, predsA = {}, {}

    def add(key, pa, pb, extra=None):
        predsA[key] = pa
        rows[key] = dict(A=fit_set_a(pa, A), B_all=fit_set_b(pb, B),
                         B_heldout=fit_set_b(pb, B, split["heldout"]), **(extra or {}))
        return pb

    tb = tenenbaum_baseline()
    add("tenenbaum (reference)", predict_examples(tb, exA), predict_examples(tb, exB))
    for sc in SCHEMES:
        prior, _ = oeis_prior_from(env, sc)
        bay = {}
        for lik in ("strong", "train"):
            pa, pb = predict_examples(prior, exA, likelihood=lik), predict_examples(prior, exB, likelihood=lik)
            bay[lik] = (pa, pb)
            add(f"{sc} | OEIS-Bayes [{lik}-lik]", pa, pb)
        runs = [(sz, f"{sc}_{sz}_s0") for sz in SIZES]
        if sc == "per_set":
            runs += [("M-long", "per_set_M_long"), ("L-long", "per_set_L_long")]
        for sz, rname in runs:
            run = RUNS / rname
            if not (run / "final.json").exists():
                print("missing", run); continue
            cfg = json.loads((run / "config.json").read_text())
            fin = json.loads((run / "final.json").read_text())
            p = np.load(run / "preds.npz")
            # distance to OEIS-Bayes on the human example sets (train-lik = network's target)
            mad_hA = float(np.nanmean(np.abs(p["A"] - bay["train"][0])))
            mad_hB = float(np.nanmean(np.abs(p["B"] - bay["train"][1])))
            add(f"{sc} | net {sz} ({cfg['n_params']/1e6:.2f}M)", p["A"], p["B"], dict(
                n_params=cfg["n_params"], steps=fin["steps_done"], wall_min=fin["wall_min"],
                heldout_bce=fin["heldout_bce"], bayes_floor=fin["bayes_floor"],
                mad_vs_bayes_heldout=fin["mad_vs_bayes_train"],
                mad_vs_bayes_humanA=mad_hA, mad_vs_bayes_humanB=mad_hB))
    (RES / "step4.json").write_text(json.dumps(rows, indent=1))

    lines = ["| model | params | steps | wall (min) | held-out BCE | Bayes floor | MAD to Bayes (held-out) | MAD to Bayes (set B examples) | A pooled r | A mean r | B mean r | B pooled r | B LL | B-heldout mean r |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in rows.items():
        g = lambda key, fmt="{:.4f}": fmt.format(r[key]) if key in r else ""
        lines.append(f"| {k} | {g('n_params', '{:,}')} | {g('steps', '{:,}')} | {g('wall_min', '{:.1f}')} | "
                     f"{g('heldout_bce')} | {g('bayes_floor')} | {g('mad_vs_bayes_heldout')} | {g('mad_vs_bayes_humanB')} | "
                     f"{f(r['A']['pooled_r'])} | {f(r['A']['mean_r'])} | {f(r['B_all']['mean_r'])} | "
                     f"{f(r['B_all']['pooled_r'])} | {f(r['B_all']['mean_ll'])} | {f(r['B_heldout']['mean_r'])} |")
    (RES / "step4_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    curves()
    signature(A, predsA)
    holdout(A, env)


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, sc in zip(axes, SCHEMES):
        floor = None
        runs = [(sz, f"{sc}_{sz}_s0", c) for sz, c in zip(SIZES, ["tab:green", "tab:orange", "tab:purple"])]
        if sc == "per_set":
            runs += [("M-long", "per_set_M_long", "tab:red"), ("L-long", "per_set_L_long", "tab:brown")]
        for sz, rname, c in runs:
            p = RUNS / rname / "metrics.jsonl"
            if not p.exists():
                continue
            m = [json.loads(l) for l in p.read_text().splitlines()]
            ax.plot([x["step"] for x in m], [x["heldout_bce"] for x in m], color=c, label=f"net {sz}")
            floor = m[0]["bayes_floor"]
        if floor:
            ax.axhline(floor, color="k", ls="--", label="OEIS-Bayes floor")
        ax.set(title=f"{sc}: held-out BCE", xlabel="step", ylabel="BCE (mean over 100 outputs)")
        ax.set_ylim(floor - 0.005 if floor else None, floor + 0.06 if floor else None)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "step4_curves.png", dpi=120); plt.close(fig)


def signature(A, predsA):
    keys = ["[16,8,2,64]", "[23,16,19,20]", "[60,52,57,55]", "[25,4,36,81]"]
    cols = [k for k in predsA if "per_set" in k and ("train-lik" in k or "net" in k) and "long" not in k]
    cols = ["tenenbaum (reference)"] + cols
    fig, axes = plt.subplots(len(keys), len(cols), figsize=(2.9 * len(cols), 1.9 * len(keys)),
                             sharex=True, sharey=True, squeeze=False)
    x = np.arange(1, 101)
    for r, key in enumerate(keys):
        i = [d["key"] for d in A].index(key); d = A[i]
        for c, name in enumerate(cols):
            ax = axes[r, c]
            ax.bar(x, np.nan_to_num(predsA[name][i]), width=1, color="tab:blue", alpha=.6)
            ax.plot(d["probes"], d["ratings"], "o", ms=2.5, color="k")
            for e in d["examples"]:
                ax.axvline(e, color="tab:red", lw=.5, alpha=.6)
            if r == 0:
                ax.set_title(name.replace(" | ", "\n"), fontsize=8)
            if c == 0:
                ax.set_ylabel(key, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "step4_signature.png", dpi=110); plt.close(fig)


def holdout(A, env):
    run = RUNS / "per_set_nopow2_M_s0"
    if not (run / "final.json").exists():
        print("holdout run missing"); return
    ex = [[16, 8, 2, 64]]
    full, _ = oeis_prior_from(env, "per_set")
    nop, removed = oeis_prior_from(env, "per_set", holdout_pow2=True)
    out = dict(removed_sets=removed,
               bayes_full=predict_examples(full, ex, likelihood="train")[0],
               bayes_nopow2=predict_examples(nop, ex, likelihood="train")[0],
               net_full_M=np.load(RUNS / "per_set_M_s0" / "preds.npz")["pow2_test"],
               net_nopow2_M=np.load(run / "preds.npz")["pow2_test"])
    d = A[[a["key"] for a in A].index("[16,8,2,64]")]
    focus = [1, 2, 4, 8, 16, 32, 64, 3, 6, 10, 12, 24, 48, 96, 128 % 100]
    summary = {k: {n: float(v[n - 1]) for n in [1, 2, 4, 8, 16, 32, 64, 6, 12, 24, 48, 96]}
               for k, v in out.items() if k != "removed_sets"}
    pw = [1, 4, 32]
    for k, v in out.items():
        if k != "removed_sets":
            other = np.delete(v, np.array([1, 2, 4, 8, 16, 32, 64]) - 1)
            summary[k]["mean_non_pow2"] = float(np.mean(other))
    res = dict(removed_sets=removed, summary=summary, rule="removed every set with symmetric "
               "difference <= 1 from {1,2,4,...,64} or {2,4,...,64}")
    (RES / "step4_holdout.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    fig, axes = plt.subplots(1, 4, figsize=(14, 2.8), sharey=True)
    x = np.arange(1, 101)
    for ax, k in zip(axes, ["bayes_full", "bayes_nopow2", "net_full_M", "net_nopow2_M"]):
        ax.bar(x, out[k], width=1, color="tab:blue", alpha=.6)
        ax.plot(d["probes"], d["ratings"], "o", ms=3, color="k")
        for e in [16, 8, 2, 64]:
            ax.axvline(e, color="tab:red", lw=.5)
        for e in [4, 32]:
            ax.axvline(e, color="tab:green", lw=.8, ls=":")
        ax.set_title(k)
    fig.suptitle("16, 8, 2, 64 (green dotted = 4, 32; black = humans)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "step4_holdout_pow2.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
