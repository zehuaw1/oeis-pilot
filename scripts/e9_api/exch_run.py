"""Exchange-rate test on Haiku (direct, think) and humans, + diagnostics of where any violation lives.

Diagnostics (pre-specified): regress the residual antisymmetric part res(x,y) = L(x,y) - (a_y - a_x) on
features that CANNOT be absorbed by a gradient, i.e. that carry curl:
  order    : sign(y - x)                        (generalizing upward vs downward)
  divides  : [x divides y] - [y divides x]      (example is a factor of the probe vs a multiple)
  decade   : sign(y - x) * [same decade]        (upward within a decade)
  ratio    : sign(y - x) * |log(y/x)|           (graded upward asymmetry)
Any feature of the form f(y) - f(x) (round-ness, magnitude, parity...) is a gradient and is already absorbed by a.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, human_curves, load
from exch import stat, test

H, dh = human_curves()
xs = sorted(k[0] for k in H if len(k) == 1); M = len(xs); ix = {x: i for i, x in enumerate(xs)}
recs, nerr = load(ROOT / "data/e9_api/main.jsonl")


def model_KN(mode):
    K = np.zeros((M, M)); N = np.zeros((M, M))
    for r in recs:
        if r["mode"] != mode or len(r["examples"]) != 1 or r["examples"][0] not in ix:
            continue
        i = ix[r["examples"][0]]; yes = set(r["yes"])
        for p in r["probes"]:
            if p in ix and p != r["examples"][0]:
                N[i, ix[p]] += 1; K[i, ix[p]] += p in yes
    return K, N


def human_KN():
    K = np.zeros((M, M)); N = np.zeros((M, M))
    for x in xs:
        h, n = H[(x,)]
        for y in xs:
            if y != x and n[y - 1] > 0:
                N[ix[x], ix[y]] = n[y - 1]; K[ix[x], ix[y]] = round(h[y - 1] * n[y - 1])
    return K, N


def diagnose(K, N):
    _, a, (I, J, res, w, p) = stat(K, N, return_fit=True)
    x = np.array(xs)[I]; y = np.array(xs)[J]
    sgn = np.sign(y - x)
    F = np.c_[sgn, (y % x == 0).astype(float) - (x % y == 0).astype(float),
              sgn * (x // 10 == y // 10), sgn * np.abs(np.log(y / x))]
    names = ["order", "divides", "decade", "ratio"]
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(F * sw[:, None], res * sw, rcond=None)
    rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        i = rng.integers(0, len(res), len(res))
        c, *_ = np.linalg.lstsq(F[i] * sw[i, None], res[i] * sw[i], rcond=None); bs.append(c)
    bs = np.array(bs)
    out = {n: [float(c), float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))]
           for j, (n, c) in enumerate(zip(names, coef))}
    explained = 1 - np.sum(w * (res - F @ coef) ** 2) / np.sum(w * res ** 2)
    return out, float(explained), a


results = {}
for label, (K, N) in (("haiku direct", model_KN("direct")), ("haiku think", model_KN("think")),
                      ("humans", human_KN())):
    if N.sum() == 0:
        print(f"{label}: no data yet"); continue
    t = test(K, N, B=200)
    diag, expl, a = diagnose(K, N)
    p = (K + .5) / (N + 1)
    t.update(responses_per_judgment=float(np.median(N[N > 0])),
             share_extreme=float(np.mean(((K == 0) | (K == N))[N > 0])), diagnostics=diag,
             diag_share_of_curl_explained=expl,
             weights={int(x): float(v) for x, v in zip(xs, a)})
    results[label] = t
    print(f"\n== {label}: responses/judgment={t['responses_per_judgment']:.0f}  all-or-none judgments={t['share_extreme']:.2f}")
    print(f"   statistic {t['obs']:.3f} vs coherent null {t['null_mean']:.3f}+-{t['null_sd']:.3f}"
          f"  -> ratio {t['ratio']:.2f}, p = {t['p']:.3f}")
    print("   curl diagnostics (coef [95% CI]):  " + "  ".join(f"{k}={v[0]:+.3f}[{v[1]:+.3f},{v[2]:+.3f}]" for k, v in diag.items())
          + f"   share of residual explained: {expl:.2f}")
    top = sorted(t["weights"].items(), key=lambda kv: -kv[1])
    print("   heaviest numbers (most 'central'):", [k for k, _ in top[:8]], " lightest:", [k for k, _ in top[-6:]])
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/e9_exchange.json").write_text(json.dumps(results, indent=1))
if "haiku direct" in results and "humans" in results:
    wa = np.array([results["haiku direct"]["weights"][x] for x in xs]); wh = np.array([results["humans"]["weights"][x] for x in xs])
    print(f"\ncorrelation of number weights, Haiku direct vs humans: r = {np.corrcoef(wa, wh)[0,1]:.3f}")
