"""Most heterogeneous rule pairs: where the odds between two rules change most with the shown example."""
import itertools, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load
from rules import rule_counts
recs, _ = load(ROOT / "data/e9_api/main.jsonl"); by = rule_counts(recs)
NAMES = {frozenset(range(2, 101, 2)): "evens", frozenset(range(1, 101, 2)): "odds",
         frozenset([2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97]): "primes",
         frozenset(i*i for i in range(1, 11)): "squares"}
for a in range(3, 26): NAMES.setdefault(frozenset(range(a, 101, a)), f"mult-of-{a}")
nm = lambda h: NAMES.get(h, f"{sorted(h)[:5]}..(|{len(h)}|)")
tot = Counter(); [tot.update(c) for c in by.values()]
common = [h for h, n in tot.items() if n >= 4]
rows = []
for h, g in itertools.combinations(common, 2):
    sh = [x for x in by if x in h and x in g and by[x][h] >= 1 and by[x][g] >= 1]
    if len(sh) < 2: continue
    lo = np.array([np.log(by[x][h] + .5) - np.log(by[x][g] + .5) for x in sh])
    w = np.array([1 / (1 / (by[x][h] + .5) + 1 / (by[x][g] + .5)) for x in sh]); m = (w * lo).sum() / w.sum()
    rows.append(((w * (lo - m) ** 2).sum(), h, g, sh))
for q, h, g, sh in sorted(rows, key=lambda r: -r[0])[:6]:
    print(f"\n{nm(h)}  vs  {nm(g)}   (heterogeneity {q:.1f})")
    for x in sh: print(f"   shown {x:3d}: {by[x][h]:2d} chose {nm(h):12s} {by[x][g]:2d} chose {nm(g):12s}  (of {sum(by[x].values())})")
