"""Does per-participant response bias fake 'excess narrowing'? Participants with NO size principle (beta=0)
sample a rule, then answer with personal omission/commission rates. Selection on 'said yes to y' picks
generous answerers -> predicted breadth inflated -> spurious positive excess. Quantify it."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from size import excess_rows, boot
import validate_beta as V          # reuses its hypothesis world (prints its own validation first)
rng = np.random.default_rng(5)
def noisy(hs, o_mean, c_mean):
    out = []
    for h in hs:
        o = rng.beta(2, 2 / o_mean - 2) if o_mean > 0 else 0.0
        c = rng.beta(2, 2 / c_mean - 2) if c_mean > 0 else 0.0
        yes = {v for v in range(1, 101) if (v in h and rng.random() > o) or (v not in h and rng.random() < c)}
        out.append((set(range(1, 101)), yes))
    return out
print("\nbeta = 0 (NO size principle) + personal response bias:")
for o_mean, c_mean in ((0.0, 0.0), (0.1, 0.02), (0.2, 0.05), (0.3, 0.1)):
    parts = {}
    for X, Xp in V.pairs:
        for S in (X, Xp):
            if S not in parts:
                hs, _ = V.sample(S, 0.0, 300); parts[S] = noisy(hs, o_mean, c_mean)
    rows = excess_rows(parts, V.pairs)
    m, lo, hi = boot([r[2] - r[3] for r in rows])
    print(f"   omission ~{o_mean:.2f}, commission ~{c_mean:.2f}:  spurious excess = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
