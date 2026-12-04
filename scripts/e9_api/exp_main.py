"""Main Haiku run (list format), ordered so the exchange-rate data finishes first.
 1. exchange rates : the 55 one-example sets of the human data. direct K=100, think K=50.
 2. size principle : every nested pair (X, X+{y}) with |X+|=|X|+1 in the human data; sets not already
                     covered by phase 1. direct K=100, think K=50.
"""
import itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, human_curves
from harness import run_jobs

H, _ = human_curves()
sets = sorted(H)
singles = [s for s in sets if len(s) == 1]
nested = [(a, b) for a, b in itertools.permutations(sets, 2) if set(a) < set(b) and len(b) == len(a) + 1]
size_sets = sorted({s for p in nested for s in p} - set(singles))
print(f"singletons {len(singles)}, nested pairs {len(nested)}, extra sets for size principle {len(size_sets)}")

def jobs_for(group, setlist, K_direct=100, K_think=50):
    J = []
    for mode, K in (("direct", K_direct), ("think", K_think)):
        for rep in range(K):
            for s in setlist:            # interleave sets so a partial run is balanced
                J.append((f"{'_'.join(map(str, s))}|list|{mode}|{rep}", list(s), "list", mode))
    return J

jobs = jobs_for("exch", singles) + jobs_for("size", size_sets)
run_jobs(jobs, ROOT / "data/e9_api/main.jsonl", workers=int(sys.argv[1]) if len(sys.argv) > 1 else 16)
