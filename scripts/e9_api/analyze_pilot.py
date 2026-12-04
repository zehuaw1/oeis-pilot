"""Methods pilot analysis: which format/mode gives clean, human-comparable data?"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, human_curves, load, model_counts, corr_on, boot_ci

H, _ = human_curves()
recs, nerr = load(ROOT / "data/e9_api/pilot.jsonl")
print(f"ok records {len(recs)}, logged errors {nerr}; models served: {Counter(r['model'] for r in recs)}")
C = model_counts(recs)
rng = np.random.default_rng(0)
for fmt in ("list", "form30"):
    for mode in ("direct", "think"):
        keys = [k for k in C if k[1] == fmt and k[2] == mode]
        rs, rel, clean, dup, exin, nresp = [], [], [], [], [], []
        for k in keys:
            ex = k[0]; h, _ = H[ex]
            yes, asked, sets = C[k]
            p = np.where(asked > 0, yes / np.maximum(asked, 1), np.nan)
            mask = np.ones(100, bool); mask[[e - 1 for e in ex]] = False
            rs.append(corr_on(p, h, mask))
            nresp.append(asked[mask].mean())
            # split-half reliability of the model curve over participants (Spearman-Brown)
            rr = [r for r in recs if tuple(r["examples"]) == ex and r["fmt"] == fmt and r["mode"] == mode]
            vals = []
            for _ in range(50):
                idx = rng.permutation(len(rr)); A, B = idx[: len(rr) // 2], idx[len(rr) // 2:]
                def curve(I):
                    y = np.zeros(100); a = np.zeros(100)
                    for i in I:
                        for q in rr[i]["probes"]: a[q - 1] += 1
                        for q in rr[i]["yes"]: y[q - 1] += 1
                    return np.where(a > 0, y / np.maximum(a, 1), np.nan)
                vals.append(corr_on(curve(A), curve(B), mask))
            v = np.mean(vals); rel.append(2 * v / (1 + v) if v > -1 else np.nan)
            if fmt == "list":
                cnt = Counter(sets)
                clean.append(sum(c for s, c in cnt.items() if c >= 2) / len(sets))   # share of yes-sets that recur
                exin.append(np.mean([all(e in s for e in ex) for s in sets]))
        dups = [r.get("dup", 0) for r in recs if r["fmt"] == fmt and r["mode"] == mode]
        m, lo, hi = boot_ci(rs)
        print(f"\n{fmt:6s} {mode:6s}  sets={len(keys)}  responses/number={np.mean(nresp):.1f}")
        print(f"   r with humans        {m:.3f} [{lo:.3f}, {hi:.3f}]")
        print(f"   model split-half rel {np.nanmean(rel):.3f}   (humans at ~10/number: 0.649)")
        if fmt == "list":
            print(f"   recurring yes-sets   {np.mean(clean):.2f}   examples included {np.mean(exin):.2f}   duplicate-entry calls {np.mean([d>0 for d in dups]):.2f}")
# what do 'participants' produce? show the top yes-sets for two sets
for ex in [(8, 16), (5, 15, 17, 21)]:
    for mode in ("direct", "think"):
        k = (ex, "list", mode)
        if k in C:
            cnt = Counter(C[k][2])
            top = ", ".join(f"{c}x{list(s)[:8]}{'...' if len(s)>8 else ''}(|{len(s)}|)" for s, c in cnt.most_common(3))
            print(f"\n{ex} {mode}: {top}")
