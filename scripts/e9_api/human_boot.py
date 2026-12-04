"""Participant-level bootstrap of the human 'divides' curl coefficient: resample whole participants
(keeping all their answers together), rebuild the 55x55 counts, re-run the identical diagnostic.
Captures any within-person dependence that the cell-level null ignores."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import exch_run as E
dh = E.dh; xs = E.xs; ix = E.ix; M = E.M
sub = dh[dh.k.map(len) == 1].copy(); sub["x"] = sub.k.map(lambda k: k[0])
sub = sub[sub.target.isin(xs) & (sub.target != sub.x)]
ids = sub.id.unique(); by = {i: g for i, g in sub.groupby("id")}
def KN(id_list):
    K = np.zeros((M, M)); N = np.zeros((M, M))
    for i in id_list:
        g = by[i]
        np.add.at(N, (g.x.map(ix).values, g.target.map(ix).values), 1)
        np.add.at(K, (g.x.map(ix).values, g.target.map(ix).values), g.rating.values)
    return K, N
K, N = KN(ids)
obs, _, _ = E.diagnose(K, N)
rng = np.random.default_rng(0); bs = {k: [] for k in obs}
for _ in range(300):
    d, _, _ = E.diagnose(*KN(rng.choice(ids, len(ids), replace=True)))
    for k in d: bs[k].append(d[k][0])
print(f"participants: {len(ids)}")
for k in obs:
    v = np.array(bs[k]); print(f"  {k:8s} {obs[k][0]:+.3f}   participant-bootstrap 95% CI [{np.percentile(v,2.5):+.3f}, {np.percentile(v,97.5):+.3f}]")
