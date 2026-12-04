"""Restricted OEIS environment: each sequence -> its set of terms in 1..100.

Sets are stored as a boolean matrix `S` (n_sets x 100), column j <-> number j+1.
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw"
DATA = ROOT / "data"
N = 100

KEYWORDS = ["core", "easy", "nice", "fini", "full", "dead", "dumb", "base", "cons",
            "tabl", "tabf", "word", "hard", "more", "nonn", "sign", "frac", "obsc", "less"]


def parse_stripped(path=RAW / "stripped.gz"):
    """Yield (anum:int, terms:list[int])."""
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.startswith("A"):
                continue
            a, _, rest = line.partition(" ")
            terms = [int(t) for t in rest.strip().strip(",").split(",") if t.strip()]
            yield int(a[1:]), terms


def parse_names(path=RAW / "names.gz"):
    names = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("A"):
                a, _, name = line.partition(" ")
                names[int(a[1:])] = name.strip()
    return names


_ANUM = re.compile(r"A(\d{6})")


def parse_seq_file(path):
    """Return (anum, keywords list, set of referenced A-numbers in %Y lines)."""
    anum, kws, refs = None, [], set()
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("%K "):
                parts = line.split(None, 2)
                anum = int(parts[1][1:])
                if len(parts) > 2:
                    kws = parts[2].strip().split(",")
            elif line.startswith("%Y "):
                refs.update(int(m) for m in _ANUM.findall(line[10:]))
            elif anum is None and line.startswith("%I "):
                anum = int(line.split()[1][1:])
    if anum is not None:
        refs.discard(anum)
    return anum, kws, refs


def set_to_mask(terms) -> np.ndarray:
    m = np.zeros(N, dtype=bool)
    for t in terms:
        if 1 <= t <= N:
            m[t - 1] = True
    return m


def mask_to_list(m) -> list[int]:
    return [int(i) + 1 for i in np.flatnonzero(m)]


@dataclass
class Env:
    """Distinct restricted sets plus per-set weights.

    S: (D,100) bool. weights: dict name -> (D,) float. members: list of A-number lists.
    """
    S: np.ndarray
    weights: dict
    members: list
    name: str = "complete"

    @property
    def sizes(self):
        return self.S.sum(1)

    def subset(self, keep: np.ndarray, name=None) -> "Env":
        return Env(self.S[keep], {k: v[keep] for k, v in self.weights.items()},
                   [m for m, k in zip(self.members, keep) if k], name or self.name)

    def prior(self, scheme: str):
        """Return (S, w) restricted to sets with positive weight."""
        w = self.weights[scheme]
        keep = w > 0
        return self.S[keep], w[keep]


def load_env(name="complete") -> Env:
    z = np.load(DATA / f"env_{name}.npz")
    members = json.loads((DATA / f"env_{name}_members.json").read_text())
    weights = {k[2:]: z[k] for k in z.files if k.startswith("w_")}
    return Env(z["S"], weights, members, name)


def save_env(env: Env):
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / f"env_{env.name}.npz", S=env.S,
                        **{f"w_{k}": v for k, v in env.weights.items()})
    (DATA / f"env_{env.name}_members.json").write_text(json.dumps(env.members))


def load_names():
    p = DATA / "names.json"
    return {int(k): v for k, v in json.loads(p.read_text()).items()}
