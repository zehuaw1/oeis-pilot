"""Check e9 results against 'refusal' answers (yes-set contains nothing beyond the shown examples).
1. Refusal rate by mode and set size.
2. Exchange test with refusals dropped (theory: a refusal rate that depends on the example only rescales
   Phi(x, .) and is absorbed by the gradient, so the test should be unaffected).
3. Excess narrowing with refusals dropped on both sides (refusals among X+ participants lower observed
   breadth and can fake narrowing)."""
import itertools, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, human_curves, load
from exch import test
import size as S
import e10_analyze as A

recs, _ = load(ROOT / "data/e9_api/main.jsonl")
ref = lambda r: not (set(r["yes"]) - set(r["examples"]))
for mode in ("direct", "think"):
    for n in (1, 2, 3):
        rs = [r for r in recs if r["mode"] == mode and len(r["examples"]) == n]
        if rs: print(f"{mode:6s} |X|={n}: refusal rate {np.mean([ref(r) for r in rs]):.2f} (n={len(rs)})")
for mode in ("direct", "think"):
    keep = [r for r in recs if not ref(r)]
    t = test(*A.KN(keep, mode), B=200)
    print(f"[{mode}] exchange test, refusals dropped: ratio {t['ratio']:.2f} p={t['p']:.3f}")
    for label, rr in (("all answers", recs), ("refusals dropped", keep)):
        P = {}
        for r in rr:
            if r["mode"] == mode: P.setdefault(tuple(r["examples"]), []).append((set(r["probes"]), set(r["yes"])))
        rows = S.excess_rows(P, A.pairs)
        m, lo, hi = S.boot([a - b for _, _, a, b in rows])
        print(f"[{mode}] excess narrowing, {label}: {m:.3f} [{lo:.3f}, {hi:.3f}] ({len(rows)} pairs)")
# humans: same check
_, dh = human_curves()
hp = {}
for (k, pid), g in dh.groupby(["k", "id"]):
    hp.setdefault(k, []).append((set(g.target), set(g.target[g.rating == 1])))
for label, P in (("all", hp), ("participants with >=1 yes outside X dropped-none", {k: [(a, s) for a, s in v if s - set(k)] for k, v in hp.items()})):
    rows = S.excess_rows(P, A.pairs); m, lo, hi = S.boot([a - b for _, _, a, b in rows])
    print(f"[humans] excess, {label}: {m:.3f} [{lo:.3f}, {hi:.3f}] ({len(rows)} pairs)")
print("human refusal rate:", np.mean([not (s - set(k)) for k, v in hp.items() for a, s in v]).round(3))
