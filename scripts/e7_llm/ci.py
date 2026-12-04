import json, numpy as np
t=json.load(open('/tmp/claude-107400005/-home-zehua-oeis-pilot/083ac385-1d68-40ae-a2cc-afd76eba13e5/scratchpad/scores.json')); keys=list(t['tenenbaum'])
A=lambda c:np.array([t[c][k] for k in keys])
rng=np.random.default_rng(0); n=len(keys)
def ci(v):
    b=[v[rng.integers(0,n,n)].mean() for _ in range(5000)]
    return f"{v.mean():.3f} [{np.percentile(b,2.5):.3f}, {np.percentile(b,97.5):.3f}]"
for c in t: print(f"{c:16s}", ci(A(c)))
print()
for c in [k for k in t if k not in ('tenenbaum','oeis')]:
    for b in ('tenenbaum','oeis'):
        print(f"{c} - {b:12s}", ci(A(c)-A(b)))
print('haiku_reason - haiku_direct', ci(A('haiku_reason')-A('haiku_direct')))
