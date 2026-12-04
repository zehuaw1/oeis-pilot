"""Robustness of the thinking-mode violation (41% all-or-none judgments): restricted pairs, and the lapse
control, mirroring robust.py."""
import sys, io, contextlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
with contextlib.redirect_stdout(io.StringIO()):
    import exch_run as E
from exch import test, coherent_projection
rng = np.random.default_rng(11)
K, N = E.model_KN("think")
p = (K + .5) / (N + 1)
for thr in (0.05, 0.10, 0.20):
    keep = (p >= thr) & (p.T >= thr) & (p <= 1 - thr) & (p.T <= 1 - thr)
    t = test(np.where(keep, K, 0), np.where(keep, N, 0), B=200)
    print(f"pairs with both directions in [{thr:.2f}, {1-thr:.2f}]: {int(np.triu(keep,1).sum())} pairs  ratio {t['ratio']:.2f}  p = {t['p']:.3f}")
Q = coherent_projection(K, N); ok = ~np.isnan(Q)
for c, o in ((0.02, 0.0), (0.05, 0.2)):
    rs = []
    for s in range(3):
        Ks = np.zeros_like(N); Ks[ok] = rng.binomial(N[ok].astype(int), np.clip((1 - o) * Q[ok] + c, 0, 1))
        rs.append(test(Ks, N, B=60, seed=s)["ratio"])
    print(f"Bayesian + slips (c={c}, o={o}): ratio {np.mean(rs):.2f}")
