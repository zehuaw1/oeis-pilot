"""E5 analysis: encoding x data regime table.

Similarity sets (rule fixed in advance, no tuned threshold): human example sets where the intervals-only model
(E1) has higher per-set r than the math-rules-only model (undefined -> r = 0). Counted on dev and test; r reported
on test.
Outputs results/e5.json, results/e5_table.md, figs/e5_grid.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from oeispilot.env import DATA, ROOT
from oeispilot.evalh import boot_ci, fmt_ci, human_b, paired_diff, per_set_r

RES, FIG = ROOT / "results", ROOT / "figs"
ENCS, FRACS = ["token", "mag", "digit", "magdigit"], [0.01, 0.1, 1.0]


def main():
    B, dev, test = human_b()
    e1 = np.load(DATA / "e1_predsB.npz")
    r_int, _ = per_set_r(e1["intervals_only"], B); r_math, _ = per_set_r(e1["math"], B)
    sim = r_int > r_math
    sim_dev, sim_test = dev[sim[dev]], test[sim[test]]
    out = dict(similarity_rule="intervals-only r > math-only r", n_sim_dev=len(sim_dev), n_sim_test=len(sim_test),
               sim_test_keys=[B[i]["key"] for i in sim_test], rows={})
    for enc in ENCS:
        for f in FRACS:
            d = ROOT / "runs" / "e5" / f"{enc}_f{f}_s0"
            if not (d / "final.json").exists():
                print("missing", d.name); continue
            fin = json.loads((d / "final.json").read_text())
            p = np.load(d / "preds.npz")
            r, _ = per_set_r(p["B"], B); rb, und = per_set_r(p["B_bayes_regime"], B)
            out["rows"][f"{enc}|{f}"] = dict(
                enc=enc, frac=f, n_train_sets=fin["n_train_sets"], steps=fin["steps"], wall=fin["wall_min"],
                in_gap=fin["in_bce"] - fin["in_floor"], in_mad=fin["in_mad_vs_bayes"],
                ho_bce_net=fin["ho_bce_net_on_bayes_defined"], ho_bce_bayes=fin["ho_bce_bayes_on_defined"],
                ho_mad=fin["ho_mad_vs_bayes_on_defined"], ho_bayes_undef=fin["ho_bayes_undefined_frac"],
                fam_auc=fin["family_auc_mean"], families=fin["families"],
                test_r=boot_ci(r[test]), all_r=boot_ci(r), test_r_bayes=boot_ci(rb[test]),
                n_undef_bayes=int(und.sum()),
                net_minus_bayes_test=paired_diff(p["B"], p["B_bayes_regime"]),
                sim_test_r=float(r[sim_test].mean()), sim_test_r_bayes=float(rb[sim_test].mean()))
    (RES / "e5.json").write_text(json.dumps(out, indent=1))
    lines = [f"Similarity sets: {out['n_sim_dev']} dev, {out['n_sim_test']} test.", "",
             "| enc | frac (#sets) | in-dist BCE gap to floor | MAD to Bayes (in-dist) | held-out-set BCE net / Bayes | family AUC net / Bayes(regime) / Bayes(full) | test r net [CI] | test r Bayes(regime) | net − Bayes, test [CI] | similarity sets (test) r net / Bayes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in out["rows"].items():
        fa = r["fam_auc"]
        lines.append(f"| {r['enc']} | {r['frac']} ({r['n_train_sets']:,}) | {r['in_gap']:.4f} | {r['in_mad']:.3f} | "
                     f"{r['ho_bce_net']:.3f} / {r['ho_bce_bayes']:.3f} | {fa['net']:.3f} / {fa['bayes_regime']:.3f} / {fa['bayes_full']:.3f} | "
                     f"{fmt_ci(r['test_r'])} | {r['test_r_bayes'][0]:.3f} | {fmt_ci(r['net_minus_bayes_test'])} | "
                     f"{r['sim_test_r']:.3f} / {r['sim_test_r_bayes']:.3f} |")
    lines += ["", "| enc | frac | pow_2 AUC net / Bayes(regime) | mult_7 | squares | ends_3 |", "|---|---|---|---|---|---|"]
    for k, r in out["rows"].items():
        fm = r["families"]
        lines.append(f"| {r['enc']} | {r['frac']} | " + " | ".join(
            f"{fm[f]['net']:.3f} / {fm[f]['bayes_regime']:.3f}" for f in ["pow_2", "mult_7", "squares", "ends_3"]) + " |")
    (RES / "e5_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for enc, c in zip(ENCS, ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
        rows = [out["rows"].get(f"{enc}|{f}") for f in FRACS]
        xs = [f for f, r in zip(FRACS, rows) if r]; rows = [r for r in rows if r]
        axes[0].plot(xs, [r["fam_auc"]["net"] for r in rows], "o-", color=c, label=enc)
        axes[1].plot(xs, [r["test_r"][0] for r in rows], "o-", color=c, label=enc)
        axes[2].plot(xs, [r["sim_test_r"] for r in rows], "o-", color=c, label=enc)
    rows = [out["rows"].get(f"token|{f}") for f in FRACS]
    if all(rows):
        axes[0].plot(FRACS, [r["fam_auc"]["bayes_regime"] for r in rows], "k--", label="Bayes (regime sets)")
        axes[1].plot(FRACS, [r["test_r_bayes"][0] for r in rows], "k--", label="Bayes (regime sets)")
        axes[2].plot(FRACS, [r["sim_test_r_bayes"] for r in rows], "k--", label="Bayes (regime sets)")
    for ax, t in zip(axes, ["held-out family AUC (3 examples)", "human r (test)", "human r, similarity sets (test)"]):
        ax.set(xscale="log", xlabel="fraction of training sets", title=t); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "e5_grid.png", dpi=120)


if __name__ == "__main__":
    main()
