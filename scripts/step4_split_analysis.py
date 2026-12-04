"""Set B breakdown: network vs its OEIS-Bayes target on 'math-consistent' example sets (some classic
math concept contains all examples) vs the rest (only intervals / similarity can explain them).
Outputs results/step4_split.json"""
import json
import numpy as np
from scipy.stats import wilcoxon
from oeispilot.env import DATA, ROOT
from oeispilot.human import load_set_b
from oeispilot.metrics import _corr
from scipy.stats import pearsonr

B = load_set_b()
s3 = json.loads((ROOT / "results/step3.json").read_text())
nonmath = set(s3["tenenbaum_math_only"]["undefined_B"])
groups = {"math_consistent": [i for i, d in enumerate(B) if d["key"] not in nonmath],
          "not_math_consistent": [i for i, d in enumerate(B) if d["key"] in nonmath]}
def per_set_r(P):
    return np.array([_corr(pearsonr, P[i][d["probes"] - 1], d["p_yes"]) for i, d in enumerate(B)])
out = {}
for sc in ["per_set", "log_count"]:
    rb = per_set_r(np.load(DATA / f"pred_B_{sc}_train-lik.npy"))
    rt = per_set_r(np.load(DATA / "pred_B_tenenbaum.npy"))
    runs = ["S_s0", "M_s0", "L_s0"] + (["M_long", "L_long"] if sc == "per_set" else [])
    for run in runs:
        p = ROOT / "runs" / f"{sc}_{run}" / "preds.npz"
        if not p.exists():
            continue
        rn = per_set_r(np.load(p)["B"])
        for g, idx in groups.items():
            idx = np.array(idx)
            diff = rn[idx] - rb[idx]
            ok = ~np.isnan(diff)
            out[f"{sc}_{run}|{g}"] = dict(n=int(ok.sum()), net_mean_r=float(np.nanmean(rn[idx])),
                bayes_mean_r=float(np.nanmean(rb[idx])), tenenbaum_mean_r=float(np.nanmean(rt[idx])),
                frac_net_better=float((diff[ok] > 0).mean()),
                wilcoxon_p=float(wilcoxon(diff[ok]).pvalue))
for k, v in out.items():
    print(f"{k:45s} n={v['n']:3d} net={v['net_mean_r']:.3f} bayes={v['bayes_mean_r']:.3f} "
          f"tenen={v['tenenbaum_mean_r']:.3f} net>bayes={v['frac_net_better']:.2f} p={v['wilcoxon_p']:.3g}")
(ROOT / "results/step4_split.json").write_text(json.dumps(out, indent=1))
