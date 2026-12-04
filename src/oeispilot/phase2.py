"""Phase-2 shared helpers: environment variants, standard priors, prediction on human set B."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .bayes import Prior, classic_concepts, intervals, mix, predict_examples
from .env import load_env
from .evalh import human_b

SCHEMES3 = ["per_set", "log_count", "cited"]


@lru_cache(None)
def env_m(m: int = 3):
    """Complete environment restricted to sets with >= m members (sets are already distinct, so this is the
    same as rebuilding with min size m; all weights are per-set quantities and unchanged)."""
    env = load_env("complete")
    return env.subset(env.sizes >= m, name=f"complete_m{m}")


def classic_matrix():
    c = classic_concepts()
    return np.stack(list(c.values())), list(c)


def is_classic(S: np.ndarray) -> np.ndarray:
    """Bool per row of S: equals one of the 34 classic math concepts."""
    C, _ = classic_matrix()
    keys = {np.packbits(r).tobytes() for r in C}
    return np.array([np.packbits(r).tobytes() in keys for r in S])


def oeis(env, scheme) -> Prior:
    S, w = env.prior(scheme)
    return Prior(S, w / w.sum(), scheme)


def math_rules() -> Prior:
    C, _ = classic_matrix()
    return Prior(C, np.ones(len(C)) / len(C), "math")


def interval20(min_len=2) -> Prior:
    S, _ = intervals(min_len, 20)
    return Prior(S, np.ones(len(S)) / len(S), "int20")


def with_intervals(p: Prior, lam: float) -> Prior:
    """lam = mass on the interval component."""
    return mix(p, interval20(), lam, f"{p.name}+int{lam:.2f}")


def predB(prior: Prior, likelihood="strong") -> np.ndarray:
    B = human_b()[0]
    return predict_examples(prior, [d["examples"] for d in B], likelihood=likelihood)
