"""Reference rows for set B metrics (not models): constant predictors, human split-half ceiling,
and the in-sample oracle LL (human p_yes as prediction). Outputs results/step3_refs.json"""
import json
import numpy as np
import pandas as pd
from oeispilot.env import RAW, ROOT
from oeispilot.human import load_set_b
from oeispilot.metrics import fit_set_b

B = load_set_b()
out = {}
const = lambda c: np.full((len(B), 100), c)
out["constant_0.5"] = fit_set_b(const(0.5), B)
base = sum(d["n_yes"].sum() for d in B) / sum(d["n_total"].sum() for d in B)
out["constant_human_base_rate"] = dict(base_rate=float(base), **fit_set_b(const(base), B))
oracle = np.zeros((len(B), 100))
for i, d in enumerate(B):
    oracle[i, d["probes"] - 1] = d["p_yes"]
out["oracle_human_p_yes_insample"] = fit_set_b(oracle, B)
# split-half reliability of per-set profiles (split subjects within each set), 20 random splits
d = pd.read_csv(RAW / "bigelow" / "numbergame_data.tab", usecols=["set", "id", "target", "rating"])
rng = np.random.default_rng(0)
rs = []
for rep in range(20):
    per = []
    for s, g in d.groupby("set"):
        ids = g.id.unique(); rng.shuffle(ids)
        h = g.id.isin(ids[: len(ids) // 2])
        a = g[h].groupby("target").rating.mean(); b = g[~h].groupby("target").rating.mean()
        j = a.index.intersection(b.index)
        if a[j].std() > 0 and b[j].std() > 0:
            per.append(np.corrcoef(a[j], b[j])[0, 1])
    r = np.nanmean(per); rs.append(r)
sh = float(np.mean(rs))
out["split_half_mean_r"] = sh
out["split_half_spearman_brown"] = 2 * sh / (1 + sh)
out["subjects_per_set_median"] = float(d.groupby("set").id.nunique().median())
(ROOT / "results" / "step3_refs.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
