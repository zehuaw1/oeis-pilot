"""e10: sampling-instruction manipulation. Same design as exp_main.py (55 one-example sets + 83 sets for the
nested pairs; direct K=100, think K=50), with the intro sentence about how examples were chosen changed:
  teacher : "The teacher chose these examples from the set to help you figure out the concept"
  random  : "drew these examples ... with a random number generator, every number equally likely; not chosen
             to be typical or helpful"
The original wording ("It picked these random examples") is the baseline = data/e9_api/main.jsonl.
Order: all one-example sets (both conditions, both modes) first, then the size-principle sets.
Predictions written before data: docs/PREREG_SAMPLING.md.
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

def jobs_for(setlist, K_direct=100, K_think=50):
    J = []
    for mode, K in (("think", K_think),):          # amendment 1: thinking mode only (see docs/PREREG_SAMPLING.md)
        for rep in range(K):
            for cond in ("teacher", "random"):
                for s in setlist:
                    J.append((f"{cond}:{'_'.join(map(str, s))}|list|{mode}|{rep}", list(s), "list", mode, cond))
    return J

jobs = jobs_for(singles) + jobs_for(size_sets)
run_jobs(jobs, ROOT / "data/e10_sampling/sampling.jsonl", workers=int(sys.argv[1]) if len(sys.argv) > 1 else 12)
