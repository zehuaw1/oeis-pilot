"""Exchange-rate (curl) test of Bayesian generalization, with a parametric-bootstrap null.

For one-example sets, ANY prior over ANY hypothesis space, under ANY sampling assumption of the form
p(X|h) = f(h) 1[X subset h], gives  Phi(x,y) = C({x,y}) / C({x})  with C symmetric in its argument set, so
      L(x,y) := log Phi(x,y) - log Phi(y,x) = a_y - a_x        (a discrete gradient: curl-free)
Test statistic: weighted RSS/df of L around its best gradient fit. Continuity correction
p = (k+0.5)/(n+1) keeps 0% / 100% answers finite. Null: simulate binomial data from the COHERENT
PROJECTION of the observed data (same counts, same symmetric part, antisymmetric part replaced by the
fitted gradient), rerun the identical statistic, B times. p-value = share of null >= observed.

Run `python exch.py validate` to check calibration and power on synthetic data (no real data used).
"""
import sys
import numpy as np


def stat(K, N, return_fit=False):
    """K[i,j] yes-count for probe j given example i; N[i,j] number asked. Uses all i<j with N>0 both ways."""
    M = K.shape[0]
    I, J = np.where(np.triu((N > 0) & (N.T > 0), 1))
    p = (K + 0.5) / (N + 1.0)
    L = np.log(p[I, J]) - np.log(p[J, I])
    var = (1 - p[I, J]) / ((N[I, J] + 1) * p[I, J]) + (1 - p[J, I]) / ((N[J, I] + 1) * p[J, I])
    w = 1.0 / var
    A = np.zeros((len(I), M)); A[np.arange(len(I)), J] = 1; A[np.arange(len(I)), I] = -1
    A = A[:, 1:]
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(A * sw[:, None], L * sw, rcond=None)
    a = np.r_[0.0, coef]
    res = L - (a[J] - a[I])
    df = len(L) - (M - 1)
    out = float((w * res ** 2).sum() / df)
    if return_fit:
        return out, a, (I, J, res, w, p)
    return out


def coherent_projection(K, N):
    """Phi_coh(i,j) = exp(S_ij + (a_j - a_i)/2): keep the observed symmetric part S, replace the
    antisymmetric part by the fitted gradient; lower S where needed so both directions stay <= 1
    (S is a free per-pair parameter, so this keeps exact coherence)."""
    _, a, (I, J, _, _, p) = stat(K, N, return_fit=True)
    P = np.clip(p.copy(), 1e-4, 1 - 1e-4)
    S = 0.5 * (np.log(P[I, J]) + np.log(P[J, I]))
    d = a[J] - a[I]
    S = np.minimum(S, -np.abs(d) / 2 - 1e-6)
    Q = np.full_like(P, np.nan)
    Q[I, J] = np.exp(S + d / 2); Q[J, I] = np.exp(S - d / 2)
    return Q


def test(K, N, B=200, seed=0):
    rng = np.random.default_rng(seed)
    obs = stat(K, N)
    Q = coherent_projection(K, N)
    ok = ~np.isnan(Q)
    null = []
    for _ in range(B):
        Ks = np.zeros_like(K, dtype=float)
        Ks[ok] = rng.binomial(N[ok].astype(int), Q[ok])
        null.append(stat(Ks, N))
    null = np.array(null)
    return dict(obs=obs, null_mean=float(null.mean()), null_sd=float(null.std()),
                ratio=float(obs / null.mean()), p=float((np.sum(null >= obs) + 1) / (B + 1)))


def validate():
    """Synthetic checks: (1) coherent data -> p uniform-ish, ratio ~1; (2) injected curl -> detected.
    Mirrors the real design: 55 examples, every probe asked of every participant, n = 100."""
    rng = np.random.default_rng(1)
    M, n = 55, 100
    for trial, (hp, Hn) in enumerate(((0.10, 4000), (0.35, 3000))):
        S = rng.random((Hn, M)) < hp
        S[np.arange(Hn), rng.integers(0, M, Hn)] = True
        sz = S.sum(1) + rng.integers(0, 30, Hn)          # concept size incl. members outside the 55
        w = rng.gamma(0.3, 1.0, Hn); q = w / sz          # spiky prior, like a real one
        C = (S.T.astype(float) * q) @ S.astype(float)
        Phi = C / np.diag(C)[:, None]; np.fill_diagonal(Phi, 0)
        N = np.full((M, M), n, float); np.fill_diagonal(N, 0)
        print(f"world {trial}: share of Phi near 0 or 1: {np.mean((Phi < .02) | (Phi > .98)):.2f}")
        for delta in (0.0, 0.15, 0.3, 0.6):
            th = rng.permutation(M) * 2 * np.pi / M
            Z = delta * np.sin(th[None, :] - th[:, None])
            P = np.clip(Phi * np.exp(Z), 0, 1); np.fill_diagonal(P, 0)
            res = [test(rng.binomial(n, P).astype(float), N, B=100, seed=s) for s in range(4)]
            print(f"   injected curl delta={delta:4.2f}:  ratio obs/null = {np.mean([r['ratio'] for r in res]):5.2f}"
                  f"   p-values = {[round(r['p'], 3) for r in res]}")


if __name__ == "__main__":
    if sys.argv[1:] == ["validate"]:
        validate()
