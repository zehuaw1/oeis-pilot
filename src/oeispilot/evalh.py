"""Phase-2 human evaluation: per-set r with bootstrap CIs, dev/test split, noise-link log-likelihood.

Conventions (fixed before any phase-2 result):
- Split: phase-1 `data/setB_split.json` ("select" half = dev, "heldout" half = test).
- Per-set r: Pearson between model p(y in C) and human yes-proportion over the ~100 targets of a set.
  If the model is undefined on a set (no hypothesis contains X) or its prediction is constant, that set gets
  r = 0 (the r of a constant predictor) and is counted in `n_undefined`.
- Noise link: p' = (1-e) p + e/2, e fitted on dev by maximum likelihood of individual responses
  (undefined sets predict 0.5 everywhere). Reported LL = mean per-response log-likelihood on test.
- CIs: percentile bootstrap over example sets (2000 resamples, seed 0).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar

from .env import DATA
from .human import load_set_b


@lru_cache(None)
def human_b():
    B = load_set_b()
    sp = json.loads((DATA / "setB_split.json").read_text())
    return B, np.array(sp["select"]), np.array(sp["heldout"])


def per_set_r(preds: np.ndarray, B=None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (r array with 0 for undefined/constant, bool array undefined)."""
    B = B or human_b()[0]
    r = np.zeros(len(B)); und = np.zeros(len(B), bool)
    for i, d in enumerate(B):
        p = preds[i][d["probes"] - 1]
        if np.isnan(p).any() or p.std() < 1e-12:
            und[i] = True
            continue
        r[i] = np.corrcoef(p, d["p_yes"])[0, 1]
    return r, und


def boot_ci(x, n=2000, seed=0, stat=np.mean):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    bs = np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def pooled_r(preds, idx, B=None):
    B = B or human_b()[0]
    m, h = [], []
    for i in idx:
        p = preds[i][B[i]["probes"] - 1]
        m.append(np.nan_to_num(p, nan=0.5)); h.append(B[i]["p_yes"])
    return float(np.corrcoef(np.concatenate(m), np.concatenate(h))[0, 1])


def _ll_parts(preds, idx, B):
    ps, ys, ns = [], [], []
    for i in idx:
        p = np.nan_to_num(preds[i][B[i]["probes"] - 1], nan=0.5)
        ps.append(p); ys.append(B[i]["n_yes"]); ns.append(B[i]["n_total"])
    return np.concatenate(ps), np.concatenate(ys), np.concatenate(ns)


def ll_with_noise(preds, idx, e, B=None):
    B = B or human_b()[0]
    p, y, n = _ll_parts(preds, idx, B)
    q = np.clip((1 - e) * p + e / 2, 1e-12, 1 - 1e-12)
    return float((y * np.log(q) + (n - y) * np.log(1 - q)).sum() / n.sum())


def fit_noise(preds, idx, B=None):
    B = B or human_b()[0]
    p, y, n = _ll_parts(preds, idx, B)

    def nll(e):
        q = np.clip((1 - e) * p + e / 2, 1e-12, 1 - 1e-12)
        return -(y * np.log(q) + (n - y) * np.log(1 - q)).sum()
    return float(minimize_scalar(nll, bounds=(1e-6, 1.0), method="bounded").x)


def evaluate(preds: np.ndarray, fitted_on_dev=False) -> dict:
    """Headline numbers. If anything was fitted to humans, all-255 numbers are omitted."""
    B, dev, test = human_b()
    r, und = per_set_r(preds, B)
    e = fit_noise(preds, dev, B)
    out = dict(
        test_mean_r=boot_ci(r[test]), dev_mean_r=float(r[dev].mean()),
        test_pooled_r=pooled_r(preds, test, B), noise_e=e,
        test_ll=ll_with_noise(preds, test, e, B), n_undefined=int(und.sum()),
        n_undefined_test=int(und[test].sum()))
    if not fitted_on_dev:
        out["all_mean_r"] = boot_ci(r)
    return out


def paired_diff(preds_a, preds_b, idx=None):
    """Mean per-set r difference (a - b) with bootstrap CI over example sets."""
    B, dev, test = human_b()
    idx = test if idx is None else idx
    ra, _ = per_set_r(preds_a, B); rb, _ = per_set_r(preds_b, B)
    return boot_ci((ra - rb)[idx])


def fmt_ci(t, d=3):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"
