"""Bayesian number-game models over explicit hypothesis sets (OEIS-Bayes, Tenenbaum baseline).

A `Prior` is a boolean matrix S (H x 100) plus nonnegative weights w (H,).
Two likelihoods:
  "strong": p(X|h) = |h|^-n                         (classic size principle, as in the brief)
  "train":  exact likelihood of the network's training sampler: n = min(u, |h|), u ~ U{1..6},
            then n distinct examples uniformly from h. p(X|h) = p(n|h) / (|h|)_n  (falling factorial,
            ordered). This is the predictor that minimizes the training BCE, i.e. the network's
            infinite-capacity limit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .env import N, Env

N_MAX = 6


@dataclass
class Prior:
    S: np.ndarray  # (H,100) bool
    w: np.ndarray  # (H,)
    name: str = ""

    def normalized(self):
        return Prior(self.S, self.w / self.w.sum(), self.name)


# ---------- hypothesis spaces ----------

def classic_concepts(powers_include_one=True) -> dict[str, np.ndarray]:
    nums = np.arange(1, N + 1)
    c = {}
    c["odds"] = nums % 2 == 1
    c["evens"] = nums % 2 == 0
    c["squares"] = np.isin(nums, [k * k for k in range(1, 11)])
    c["cubes"] = np.isin(nums, [k ** 3 for k in range(1, 5)])
    c["primes"] = np.array([n > 1 and all(n % d for d in range(2, int(n ** .5) + 1)) for n in nums])
    for k in range(3, 13):
        c[f"mult_{k}"] = nums % k == 0
    for k in range(2, 11):
        p = [k ** e for e in range(0 if powers_include_one else 1, 8) if k ** e <= N]
        c[f"pow_{k}"] = np.isin(nums, p)
    for d in range(10):
        c[f"ends_{d}"] = nums % 10 == d
    return c


def intervals(min_len=2, max_len=N) -> tuple[np.ndarray, list]:
    rows, labels = [], []
    for a in range(1, N + 1):
        for b in range(a + min_len - 1, min(N, a + max_len - 1) + 1):
            m = np.zeros(N, bool); m[a - 1:b] = True
            rows.append(m); labels.append((a, b))
    return np.stack(rows), labels


def oeis_prior(env: Env, scheme: str) -> Prior:
    S, w = env.prior(scheme)
    return Prior(S, w, scheme).normalized()


def mix(p: Prior, q: Prior, frac_q: float, name: str) -> Prior:
    p, q = p.normalized(), q.normalized()
    return Prior(np.concatenate([p.S, q.S]), np.concatenate([(1 - frac_q) * p.w, frac_q * q.w]), name)


def interval_prior(max_len=20) -> Prior:
    S, _ = intervals(2, max_len)
    return Prior(S, np.ones(len(S)), f"intervals<={max_len}")


def tenenbaum_baseline() -> Prior:
    math = np.stack(list(classic_concepts().values()))
    Si, _ = intervals(2, N)
    return mix(Prior(math, np.ones(len(math))), Prior(Si, np.ones(len(Si))), 0.5, "tenenbaum")


# ---------- inference ----------

def _loglik(sizes: torch.Tensor, n: torch.Tensor, likelihood: str) -> torch.Tensor:
    """sizes (H,), n (B,) -> (B,H) log p(X|h) assuming X subset h."""
    s = sizes[None, :].float()
    nn_ = n[:, None].float()
    if likelihood == "strong":
        return -nn_ * torch.log(s)
    if likelihood == "train":
        # log falling factorial (s)_n = lgamma(s+1) - lgamma(s-n+1)
        ff = torch.lgamma(s + 1) - torch.lgamma(torch.clamp(s - nn_ + 1, min=1.0))
        pn = torch.where((s == nn_) & (nn_ < N_MAX), (N_MAX + 1 - nn_) / N_MAX,
                         torch.full_like(s, 1.0 / N_MAX))
        pn = torch.where(s < nn_, torch.zeros_like(s), pn)
        return torch.log(pn) - ff
    raise ValueError(likelihood)


def examples_to_multihot(examples: list[list[int]]) -> np.ndarray:
    X = np.zeros((len(examples), N), np.float32)
    for i, ex in enumerate(examples):
        X[i, np.array(ex) - 1] = 1
    return X


@torch.no_grad()
def predictive(prior: Prior, X: np.ndarray | torch.Tensor, likelihood="strong",
               device=None, chunk=512, return_logZ=False):
    """X: (B,100) multi-hot of distinct examples. Returns (B,100) p(y in C | X), NaN rows where
    no hypothesis contains X (model undefined)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    S = torch.as_tensor(prior.S, dtype=torch.float32, device=device)
    logw = torch.log(torch.as_tensor(prior.w, dtype=torch.float64, device=device)).float()
    sizes = S.sum(1)
    X = torch.as_tensor(X, dtype=torch.float32, device=device)
    outs, logZs = [], []
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        n = x.sum(1)
        inside = (x @ S.T) >= n[:, None] - 0.5
        lp = logw[None] + _loglik(sizes, n, likelihood)
        lp = torch.where(inside, lp, torch.full_like(lp, -float("inf")))
        logZ = torch.logsumexp(lp, 1, keepdim=True)
        post = torch.exp(lp - logZ)
        pred = post @ S
        pred[~torch.isfinite(logZ[:, 0])] = float("nan")
        outs.append(pred.cpu()); logZs.append(logZ[:, 0].cpu())
    P = torch.cat(outs).numpy()
    return (P, torch.cat(logZs).numpy()) if return_logZ else P


def predict_examples(prior: Prior, examples: list[list[int]], **kw) -> np.ndarray:
    return predictive(prior, examples_to_multihot(examples), **kw)


# ---------- held-out concept (powers of 2) ----------

POW2_VARIANTS = [np.isin(np.arange(1, N + 1), p)
                 for p in ([1, 2, 4, 8, 16, 32, 64], [2, 4, 8, 16, 32, 64])]


def pow2_like(S: np.ndarray) -> np.ndarray:
    """Rule for the held-out concept test: sets within symmetric difference <= 1 of the powers of 2
    in 1..100 (with or without 1)."""
    return np.any([(S ^ p).sum(1) <= 1 for p in POW2_VARIANTS], axis=0)


def oeis_prior_from(env: Env, scheme: str, holdout_pow2=False) -> tuple[Prior, list]:
    S, w = env.prior(scheme)
    removed = []
    if holdout_pow2:
        drop = pow2_like(S)
        removed = [(np.flatnonzero(s) + 1).tolist() for s in S[drop]]
        S, w = S[~drop], w[~drop]
    return Prior(S, w / w.sum(), scheme + ("_nopow2" if holdout_pow2 else "")), removed
