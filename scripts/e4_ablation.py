"""E4 ablation: which features carry the fit? Fit on dev (both objectives, no intervals), report test.
Feature subsets: size only; all but size; cultural only (A-number, dup, cite, keywords); all.
Outputs results/e4_ablation.json"""
import json, sys
import numpy as np
import torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import e4_salience as E
from oeispilot.bayes import Prior, examples_to_multihot, predict_examples
from oeispilot.evalh import evaluate, fmt_ci, human_b
from oeispilot.phase2 import env_m

B, dvi, tsi = human_b()
env = env_m(E.M_STAR); F = E.features(env); S = env.S
X = examples_to_multihot([d["examples"] for d in B])
Hm = np.zeros((len(B), 100)); mask = np.zeros((len(B), 100), bool); Y = np.zeros((len(B), 100)); Nt = np.zeros((len(B), 100))
for i, d in enumerate(B):
    Hm[i, d["probes"] - 1] = d["p_yes"]; mask[i, d["probes"] - 1] = True
    Y[i, d["probes"] - 1] = d["n_yes"]; Nt[i, d["probes"] - 1] = d["n_total"]
subsets = {"size only": [0], "all but size": [1, 2, 3, 4, 5, 6], "all 7": list(range(7))}
out = {}
for obj in ["r", "ll"]:
    for name, cols in subsets.items():
        torch.manual_seed(0)
        th, _, dv, _ = E.fit(S, F[:, cols], X, Hm, mask, dvi, False, obj, Y, Nt, steps=1600)
        w = np.exp((F[:, cols] - F[:, cols].mean(0)) @ th); w /= w.sum()
        ev = evaluate(predict_examples(Prior(S, w), [d["examples"] for d in B]), fitted_on_dev=True)
        out[f"{obj}|{name}"] = dict(theta=dict(zip([E.FEATS[c] for c in cols], th.tolist())), dev_obj=dv, eval=ev)
        print(f"{obj:2s} {name:13s} test r {fmt_ci(ev['test_mean_r'])} pooled {ev['test_pooled_r']:.3f} LL {ev['test_ll']:.4f} (e={ev['noise_e']:.2f}) theta {np.round(th,2)}", flush=True)
json.dump(out, open(E.RES / "e4_ablation.json", "w"), indent=1)
