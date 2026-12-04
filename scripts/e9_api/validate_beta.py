"""Positive control for size.py (B): simulated 'participants' each SAMPLE one rule from a Bayesian posterior
with known beta and a random prior; the estimator must recover beta. Also checks the any-prior narrowing (A)
goes to ~0 at beta=0."""
import sys, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from size import beta_rows, beta_fit, excess_rows, boot
rng = np.random.default_rng(0)
U = np.arange(1, 101)
# hypothesis space: random arithmetic-ish and random sets of varied size
H = []
for step in range(2, 13):
    for off in range(step): H.append(frozenset(range(off or step, 101, step)))
for _ in range(300):
    k = rng.integers(3, 40); H.append(frozenset(rng.choice(U, k, replace=False).tolist()))
H = list(set(H)); sz = np.array([len(h) for h in H], float)
prior = rng.gamma(0.5, 1, len(H))
mem = np.array([[v in h for v in U] for h in H])
def sample(X, beta, K):
    ok = np.all(mem[:, [x - 1 for x in X]], 1)
    w = prior * ok * sz ** (-beta * len(X)); w /= w.sum()
    idx = rng.choice(len(H), K, p=w)
    return [H[i] for i in idx], (w @ mem)
# nested pairs from members of common rules
pairs = []
for step in (2, 3, 4, 5, 6):
    base = list(range(step, 101, step))
    for _ in range(12):
        a, b = rng.choice(base, 2, replace=False); pairs.append(((int(a),), tuple(sorted((int(a), int(b))))))
for beta in (0.0, 0.5, 1.0):
    cur, hyp = {}, {}
    for X, Xp in pairs:
        for S in (X, Xp):
            if S not in cur:
                hs, c = sample(S, beta, 400); cur[S] = (c, None, hs)
    b, lo, hi, ng, nr = beta_fit(beta_rows(cur, pairs))
    parts = {S: [(set(range(1, 101)), set(h) - set(S)) for h in v[2]] for S, v in cur.items()}
    rows = excess_rows(parts, pairs)
    m, l2, h2 = boot([r[2] - r[3] for r in rows])
    print(f"true beta={beta:.1f}:  estimated beta={b:.2f} [{lo:.2f},{hi:.2f}] ({nr} rule pairs) | excess narrowing: {m:.4f} [{l2:.4f},{h2:.4f}]")
