"""E2 theory: posterior condensation onto random small sets under the size principle.

Random-catalog model. Universe U = {1..M}. A natural concept h (|h| = K, prior weight w_h) plus N competitor
sets, each an independent uniformly random k-subset of U with k ~ p(k), weight w (mean w_bar). Data X: n
distinct examples from h. Strong sampling.

  pi_k(n)  = P(random k-set contains X) = (k)_n / (M)_n                        (falling factorials)
  Z_h      = w_h K^-n
  E[Z_c]   = N w_bar sum_k p(k) pi_k(n) k^-n  =  N w_bar A_n / (M)_n,  A_n = sum_k p(k) (k)_n / k^n
  mean-field posterior on h:  rho_MF(N) = 1 / (1 + N (w_bar/w_h) K^n A_n / (M)_n)
  critical size:             N*      = (w_h / w_bar) (M)_n / (K^n A_n)   (rho_MF = 1/2)

The number of competitors containing X is L ~ Poisson(lam), lam = N sum_k p(k) pi_k(n), with sizes drawn from
q(k) ∝ p(k) pi_k(n). The Poisson-mixture posterior E[rho] = E[1 / (1 + sum_l (w_l/w_h)(K/k_l)^n)] accounts for
fluctuations (rho is concave in Z_c, so rho_MF underestimates E[rho] when lam is small).
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

M = 100


def log_ff(a, n):
    """log falling factorial (a)_n, -inf where a < n."""
    a = np.asarray(a, float)
    out = np.full(a.shape, -np.inf)
    ok = a >= n
    out[ok] = gammaln(a[ok] + 1) - gammaln(a[ok] - n + 1)
    return out


def pi_k(k, n):
    return np.exp(log_ff(k, n) - log_ff(np.array(M), n))


def A_n(p: np.ndarray, n: int) -> float:
    """p: size distribution indexed by k (p[k] = P(size k))."""
    k = np.arange(len(p))
    return float((p * np.exp(log_ff(k, n) - n * np.log(np.maximum(k, 1)))).sum())


def expected_competitor_mass(N, p, n):
    """E[Z_c] / w_bar."""
    k = np.arange(len(p))
    return np.asarray(N, float) * float((p * pi_k(k, n) * np.where(k > 0, k, 1.0) ** (-n)).sum())


def rho_mean_field(N, p, n, K, weight_ratio=1.0):
    """weight_ratio = w_h / w_bar."""
    return 1.0 / (1.0 + expected_competitor_mass(N, p, n) / (weight_ratio * K ** (-n)))


def n_critical(p, n, K, weight_ratio=1.0):
    return float(weight_ratio * K ** (-n) / expected_competitor_mass(1, p, n))


def rho_poisson(N, p, n, K, weight_ratio=1.0, draws=20000, seed=0):
    """Monte-Carlo over the reduced model (Poisson count of containing competitors, size-biased sizes)."""
    rng = np.random.default_rng(seed)
    k = np.arange(len(p))
    q = p * pi_k(k, n)
    lam_per = q.sum()
    q = q / lam_per
    out = []
    for NN in np.atleast_1d(N):
        L = rng.poisson(NN * lam_per, draws)
        tot = np.zeros(draws)
        maxL = L.max()
        if maxL > 0:
            ks = rng.choice(len(p), size=(draws, maxL), p=q)
            contrib = (K / ks) ** n / weight_ratio
            mask = np.arange(maxL)[None] < L[:, None]
            tot = (contrib * mask).sum(1)
        out.append(float(np.mean(1.0 / (1.0 + tot))))
    return np.array(out)


def simulate(N_list, p, n, h: np.ndarray, seeds=100, device="cuda", chunk=200_000):
    """Full simulation: materialize N random sets (sizes ~ p), sample X from h, exact posterior mass on h
    (equal weights). Returns array (len(N_list), seeds)."""
    import torch
    g = torch.Generator(device=device).manual_seed(0)
    pk = torch.as_tensor(p / p.sum(), dtype=torch.float32, device=device)
    hidx = torch.as_tensor(np.flatnonzero(h), device=device)
    K = len(hidx)
    res = np.zeros((len(N_list), seeds))
    for a, N in enumerate(N_list):
        for s in range(seeds):
            X = hidx[torch.randperm(K, generator=g, device=device)[:n]]
            tot = 0.0
            for c0 in range(0, N, chunk):
                c = min(chunk, N - c0)
                k = torch.multinomial(pk, c, replacement=True, generator=g)
                ranks = torch.rand(c, M, generator=g, device=device).argsort(1).argsort(1)
                S = ranks < k[:, None]
                cont = S[:, X].all(1)
                tot += float((k[cont].double() ** (-n)).sum())
            zh = K ** (-n)
            res[a, s] = zh / (zh + tot)
    return res
