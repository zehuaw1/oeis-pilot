"""Shared loaders and metrics for the e9 API experiments."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def norm(s):
    return tuple(sorted({int(x) for x in str(s).replace(" ", "").split("_")}))


def human_curves():
    """{example-set tuple: (yes-rate array[100] with nan for unprobed, count array[100])} from Bigelow & Piantadosi."""
    d = pd.read_csv(ROOT / "raw/bigelow/numbergame_data.tab", usecols=["set", "target", "rating", "id"])
    d["k"] = d.set.map(norm)
    out = {}
    for k, g in d.groupby("k"):
        a = g.groupby("target").rating.agg(["sum", "count"])
        H = np.full(100, np.nan); N = np.zeros(100)
        H[a.index - 1] = a["sum"] / a["count"]; N[a.index - 1] = a["count"]
        out[k] = (H, N)
    return out, d


def load(path):
    """Successful records only, plus the count of logged errors."""
    ok, err = [], 0
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if "error" in r:
            err += 1
        else:
            ok.append(r)
    return ok, err


def model_counts(recs):
    """{(examples tuple, fmt, mode): (yes counts[100], asked counts[100], list of yes-sets)}"""
    acc = defaultdict(lambda: [np.zeros(100), np.zeros(100), []])
    for r in recs:
        key = (tuple(r["examples"]), r["fmt"], r["mode"])
        a = acc[key]
        for p in r["probes"]:
            a[1][p - 1] += 1
        for y in r["yes"]:
            if 1 <= y <= 100:
                a[0][y - 1] += 1
        a[2].append(tuple(r["yes"]))
    return dict(acc)


def corr_on(p, h, mask):
    m = mask & ~np.isnan(p) & ~np.isnan(h)
    if m.sum() < 3 or np.std(p[m]) == 0 or np.std(h[m]) == 0:
        return 0.0
    return float(np.corrcoef(p[m], h[m])[0, 1])


def boot_ci(v, n=5000, seed=0):
    v = np.asarray(v, float); rng = np.random.default_rng(seed)
    b = [np.mean(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(np.mean(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
