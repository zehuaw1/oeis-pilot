"""E1: rule source {Tenenbaum math rules, OEIS sets (m*)} x intervals {absent, present}.

Intervals: uniform over intervals of length 2..20 (length-1 intervals excluded, as in phase 1).
Interval mass lam: (a) fixed 0.5; (b) fitted on dev by grid search (step 0.02) maximizing dev mean per-set r.
Outputs results/e1.json, results/e1_table.md, figs/e1_lambda.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from oeispilot.env import DATA, ROOT
from oeispilot.evalh import boot_ci, evaluate, fmt_ci, human_b, paired_diff, per_set_r
from oeispilot.phase2 import SCHEMES3, env_m, interval20, math_rules, oeis, predB, with_intervals

RES, FIG = ROOT / "results", ROOT / "figs"
M_STAR = json.loads((RES / "e0.json").read_text())["m_star"]
GRID = np.round(np.arange(0, 1.0001, 0.02), 2)


def main():
    B, dev, test = human_b()
    env = env_m(M_STAR)
    sources = {"math": math_rules(), **{f"oeis_{sc}": oeis(env, sc) for sc in SCHEMES3}}
    rows, preds, curves = {}, {}, {}
    P_int = predB(interval20())
    preds["intervals_only"] = P_int
    rows["intervals_only"] = evaluate(P_int)
    for name, src in sources.items():
        P0 = predB(src)
        preds[f"{name}"] = P0
        rows[f"{name} | no intervals"] = evaluate(P0)
        P5 = predB(with_intervals(src, 0.5))
        preds[f"{name}+int0.5"] = P5
        rows[f"{name} | intervals lam=0.5"] = evaluate(P5)
        # dev fit of lam
        dev_r = []
        for lam in GRID:
            P = P0 if lam == 0 else (P_int if lam == 1 else predB(with_intervals(src, lam)))
            r, _ = per_set_r(P, B)
            dev_r.append((float(r[dev].mean()), float(r[test].mean())))
        curves[name] = dev_r
        best = float(GRID[int(np.argmax([d for d, _ in dev_r]))])
        Pf = P0 if best == 0 else predB(with_intervals(src, best))
        preds[f"{name}+intfit"] = Pf
        rows[f"{name} | intervals lam fitted={best:.2f}"] = dict(lam=best, **evaluate(Pf, fitted_on_dev=True))
        print(name, "lam*", best, flush=True)
    # key contrasts on test (paired, per-set r)
    sc = "oeis_per_set"
    contrasts = {
        "math+int(fit) - oeis_per_set (no int)": paired_diff(preds["math+intfit"], preds[sc]),
        "oeis_per_set+int(fit) - oeis_per_set": paired_diff(preds[f"{sc}+intfit"], preds[sc]),
        "math+int(fit) - oeis_per_set+int(fit)": paired_diff(preds["math+intfit"], preds[f"{sc}+intfit"]),
        "math (no int) - oeis_per_set (no int)": paired_diff(preds["math"], preds[sc]),
        "math+int0.5 - oeis_per_set+int0.5": paired_diff(preds["math+int0.5"], preds[f"{sc}+int0.5"]),
    }
    # restricted to sets where math-only is defined (math-only undefined -> r=0 by convention)
    _, und_math = per_set_r(preds["math"], B)
    defined_test = np.array([i for i in test if not und_math[i]])
    contrasts["math - oeis_per_set (no int), math-defined test sets only"] = paired_diff(
        preds["math"], preds[sc], defined_test)
    contrasts["n_test_sets_math_undefined"] = int(und_math[test].sum())
    out = dict(m_star=M_STAR, rows=rows, contrasts=contrasts, lam_curves=curves, grid=GRID.tolist())
    (RES / "e1.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(DATA / "e1_predsB.npz", **{k.replace("+", "_p_"): v for k, v in preds.items()})

    lines = ["| model | test mean r [95% CI] | test pooled r | test LL (noise e) | all-255 mean r | #undef (all) |",
             "|---|---|---|---|---|---|"]
    for k, r in rows.items():
        lines.append(f"| {k} | {fmt_ci(r['test_mean_r'])} | {r['test_pooled_r']:.3f} | "
                     f"{r['test_ll']:.4f} (e={r['noise_e']:.2f}) | "
                     f"{fmt_ci(r['all_mean_r']) if 'all_mean_r' in r else '(fitted)'} | {r['n_undefined']} |")
    lines += ["", "| paired contrast on test (per-set r) | mean [95% CI] |", "|---|---|"]
    for k, v in contrasts.items():
        lines.append(f"| {k} | {fmt_ci(v) if isinstance(v, tuple) else v} |")
    (RES / "e1_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for name, c in curves.items():
        ax.plot(GRID, [d for d, _ in c], label=f"{name} (dev)")
        ax.plot(GRID, [t for _, t in c], ls=":", color=ax.lines[-1].get_color())
    ax.set(xlabel="interval mass lambda", ylabel="mean per-set r", title="E1: interval mass (solid dev, dotted test)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "e1_lambda.png", dpi=120)


if __name__ == "__main__":
    main()
