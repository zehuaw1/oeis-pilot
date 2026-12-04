"""Per-pair agreement of excess narrowing between humans and Haiku (same nested pairs)."""
import itertools, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, human_curves, load
from size import excess_rows
H, dh = human_curves(); sets = sorted(H)
pairs = [(a, b) for a, b in itertools.permutations(sets, 2) if set(a) < set(b) and len(b) == len(a) + 1]
recs, _ = load(ROOT / "data/e9_api/main.jsonl")
hp = {}
for (k, _), g in dh.groupby(["k", "id"]): hp.setdefault(k, []).append((set(g.target), set(g.target[g.rating == 1])))
mp = {}
for r in recs: mp.setdefault((r["mode"], tuple(r["examples"])), []).append((set(r["probes"]), set(r["yes"])))
h = {(r[0], r[1]): r[2] - r[3] for r in excess_rows(hp, pairs)}
for mode in ("direct", "think"):
    m = {(r[0], r[1]): r[2] - r[3] for r in excess_rows({k[1]: v for k, v in mp.items() if k[0] == mode}, pairs)}
    common = sorted(set(h) & set(m))
    a = np.array([h[k] for k in common]); b = np.array([m[k] for k in common])
    rng = np.random.default_rng(0); bs = []
    for _ in range(5000):
        i = rng.integers(0, len(a), len(a)); bs.append(np.corrcoef(a[i], b[i])[0, 1])
    print(f"humans vs haiku {mode}: {len(common)} shared pairs, r = {np.corrcoef(a, b)[0,1]:.2f} [{np.percentile(bs,2.5):.2f}, {np.percentile(bs,97.5):.2f}]")
