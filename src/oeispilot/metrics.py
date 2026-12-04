"""Human-fit metrics. `preds` is (n_example_sets, 100) array of p(y in C), NaN rows = undefined."""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def _corr(f, a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(f(a, b)[0])


def fit_set_a(preds, data, idx=None):
    """Pearson/Spearman per example set and pooled over defined sets."""
    idx = range(len(data)) if idx is None else idx
    per, pm, ph = {}, [], []
    for i in idx:
        d = data[i]
        p = preds[i]
        if np.isnan(p).any():
            per[d["key"]] = dict(r=None, rho=None)
            continue
        m = p[d["probes"] - 1]
        per[d["key"]] = dict(r=_corr(pearsonr, m, d["ratings"]), rho=_corr(spearmanr, m, d["ratings"]))
        pm.append(m); ph.append(d["ratings"])
    pm, ph = np.concatenate(pm), np.concatenate(ph)
    return dict(pooled_r=_corr(pearsonr, pm, ph), pooled_rho=_corr(spearmanr, pm, ph),
                mean_r=float(np.nanmean([v["r"] for v in per.values() if v["r"] is not None])),
                n_defined=sum(v["r"] is not None for v in per.values()), n=len(per), per_set=per)


def fit_set_b(preds, data, idx=None, clip=(0.01, 0.99)):
    """Per-set Pearson with p(yes) (mean over sets), pooled Pearson, and mean log-likelihood of
    individual yes/no responses (predictions clipped)."""
    idx = list(range(len(data))) if idx is None else list(idx)
    rs, pm, ph, ll, nresp, undefined = [], [], [], 0.0, 0, 0
    for i in idx:
        d = data[i]
        p = preds[i]
        if np.isnan(p).any():
            undefined += 1
            continue
        m = p[d["probes"] - 1]
        rs.append(_corr(pearsonr, m, d["p_yes"]))
        pm.append(m); ph.append(d["p_yes"])
        mc = np.clip(m, *clip)
        ll += float((d["n_yes"] * np.log(mc) + (d["n_total"] - d["n_yes"]) * np.log(1 - mc)).sum())
        nresp += int(d["n_total"].sum())
    pm, ph = np.concatenate(pm), np.concatenate(ph)
    return dict(mean_r=float(np.nanmean(rs)), median_r=float(np.nanmedian(rs)),
                pooled_r=_corr(pearsonr, pm, ph), mean_ll=ll / nresp,
                n_defined=len(idx) - undefined, n=len(idx))
