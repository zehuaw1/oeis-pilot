"""Robustness of the exchange-rate violation.

1. Lapse control. Response slips add noise that is not proportional to Phi: Phi_obs = (1-o)*Phi + c.
   Additive slips (c) can create apparent curl in a truly Bayesian system. Simulate from the COHERENT
   projection of Haiku's own data, add slips, run the identical test against the identical kind of null
   (projection refitted to the slipped data, as for real data). If plausible slip rates cannot produce
   ratio ~2.7, slips do not explain the result.
2. Restricted test: only pairs where both directions are well above the slip floor (both Phi >= 0.10).
3. Null calibration of the curl diagnostics: distribution of each coefficient on data simulated from the
   coherent projection (same counts). A real effect must fall outside it.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import exch_run as E                      # loads data, prints the main results once
from exch import stat, test, coherent_projection

rng = np.random.default_rng(7)


def sim_from(Q, N):
    K = np.zeros_like(N); ok = ~np.isnan(Q)
    K[ok] = rng.binomial(N[ok].astype(int), np.clip(Q[ok], 0, 1)); return K


print("\n================ robustness ================")
for label, (K, N) in (("haiku direct", E.model_KN("direct")), ("humans", E.human_KN())):
    p = (K + .5) / (N + 1); off = N > 0
    print(f"\n--- {label}: Phi quantiles (5/25/50/75/95%): {np.round(np.percentile(p[off], [5, 25, 50, 75, 95]), 3)}")
    Q = coherent_projection(K, N)
    if label == "haiku direct":
        # 1. lapse control
        print("  [1] Bayesian system + slips -> ratio (should be ~1 if slips cannot fake the effect)")
        for c in (0.0, 0.01, 0.02, 0.05):
            for o in (0.0, 0.2):
                Ql = (1 - o) * Q + c
                rs = [test(sim_from(Ql, N), N, B=60, seed=s)["ratio"] for s in range(3)]
                print(f"      commission c={c:.2f} omission o={o:.1f}: ratio {np.mean(rs):.2f}  (observed {test(K, N, B=60)['ratio']:.2f})")
        # 2. restricted test
        keep = (p >= 0.10) & (p.T >= 0.10)
        N2 = np.where(keep, N, 0); K2 = np.where(keep, K, 0)
        t2 = test(K2, N2, B=200)
        print(f"  [2] only pairs with both directions >= 0.10 ({int(np.triu(keep, 1).sum())} pairs):"
              f" ratio {t2['ratio']:.2f}, p = {t2['p']:.3f}")
    # 3. diagnostic null calibration
    obs, _, _ = E.diagnose(K, N)
    null = {k: [] for k in obs}
    for s in range(100):
        d, _, _ = E.diagnose(sim_from(Q, N), N)
        for k in d: null[k].append(d[k][0])
    print(f"  [3] curl diagnostics vs their null (coherent simulations, same counts):")
    for k in obs:
        nv = np.array(null[k]); z = (obs[k][0] - nv.mean()) / nv.std()
        print(f"      {k:8s} observed {obs[k][0]:+.3f}   null mean {nv.mean():+.3f} sd {nv.std():.3f}   z = {z:+.1f}"
              f"   share of null beyond observed: {np.mean(np.abs(nv - nv.mean()) >= abs(obs[k][0] - nv.mean())):.2f}")
