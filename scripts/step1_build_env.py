"""Step 1: build the restricted, deduplicated OEIS environment.

Run on a worker (parses ~400k .seq files):  uv run python scripts/step1_build_env.py
Outputs data/meta.npz, data/names.json, data/env_{complete,all}.npz, results/step1.json
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from oeispilot.env import (DATA, KEYWORDS, RAW, ROOT, Env, mask_to_list, parse_names,
                           parse_seq_file, parse_stripped, save_env, set_to_mask)

RES = ROOT / "results"


def build_meta(workers=8):
    out = DATA / "meta.npz"
    if out.exists():
        z = np.load(out)
        return dict(zip(z["anum"], z["kw"])), dict(zip(z["cited_anum"], z["cited"]))
    files = sorted((RAW / "oeisdata" / "seq").rglob("*.seq"))
    print(f"parsing {len(files)} .seq files", flush=True)
    with Pool(workers) as p:
        rows = p.map(parse_seq_file, files, chunksize=500)
    kw_bits = {k: 1 << i for i, k in enumerate(KEYWORDS)}
    kw, refs_by = {}, {}
    for anum, kws, refs in rows:
        if anum is None:
            continue
        kw[anum] = sum(kw_bits.get(k, 0) for k in set(kws))
        refs_by[anum] = refs
    dead = kw_bits["dead"]
    cited = defaultdict(int)
    for a, refs in refs_by.items():
        if kw[a] & dead:
            continue
        for r in refs:
            cited[r] += 1
    np.savez_compressed(out, anum=np.array(list(kw)), kw=np.array(list(kw.values())),
                        cited_anum=np.array(list(cited)), cited=np.array(list(cited.values())))
    return kw, dict(cited)


def has(bits, *names):
    return any(bits & (1 << KEYWORDS.index(n)) for n in names)


def main():
    DATA.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    kw, cited = build_meta()
    names = parse_names()
    (DATA / "names.json").write_text(json.dumps(names))

    stats = defaultdict(int)
    # key: set bytes -> accumulators
    groups = {"complete": {}, "incomplete": {}}
    for anum, terms in parse_stripped():
        stats["parsed"] += 1
        bits = kw.get(anum, 0)
        if has(bits, "dead"):
            stats["dead_dropped"] += 1
            continue
        if not terms:
            stats["no_terms"] += 1
            continue
        mask = set_to_mask(terms)
        nondecr = all(a <= b for a, b in zip(terms, terms[1:]))
        complete = (max(terms) > 100 and nondecr) or (has(bits, "fini") and has(bits, "full"))
        stats["complete" if complete else "incomplete"] += 1
        if mask.sum() < 2:
            stats["lt2_" + ("complete" if complete else "incomplete")] += 1
            continue
        g = groups["complete" if complete else "incomplete"]
        key = np.packbits(mask).tobytes()
        if key not in g:
            g[key] = [mask, []]
        g[key][1].append(anum)

    def make_env(keys_groups, name):
        merged = {}
        for g in keys_groups:
            for k, (m, mem) in g.items():
                merged.setdefault(k, [m, []])[1].extend(mem)
        S = np.stack([v[0] for v in merged.values()])
        members = [sorted(v[1]) for v in merged.values()]
        cnt = np.array([len(m) for m in members], float)
        w = {
            "per_sequence": cnt,
            "per_set": np.ones(len(cnt)),
            "log_count": np.log1p(cnt),
            "early_A": np.array([sum(a <= 10000 for a in m) for m in members], float),
            "keyword": np.array([sum(has(kw.get(a, 0), "core", "easy", "nice") for a in m)
                                 for m in members], float),
            "cited": np.array([sum(cited.get(a, 0) for a in m) for m in members], float),
        }
        # order sets by per-sequence count (desc) for readability
        o = np.argsort(-cnt, kind="stable")
        env = Env(S[o], {k: v[o] for k, v in w.items()}, [members[i] for i in o], name)
        save_env(env)
        return env

    env = make_env([groups["complete"]], "complete")
    env_all = make_env([groups["complete"], groups["incomplete"]], "all")

    sizes = env.sizes
    hist = np.bincount(sizes, minlength=101).tolist()
    stats.update(distinct_complete=len(env.S), distinct_all=len(env_all.S),
                 seqs_in_complete_env=int(env.weights["per_sequence"].sum()),
                 seqs_in_all_env=int(env_all.weights["per_sequence"].sum()),
                 n_meta=len(kw))
    stats["size_hist_complete"] = hist
    stats["size_hist_all"] = np.bincount(env_all.sizes, minlength=101).tolist()
    stats["nonzero_sets"] = {k: int((v > 0).sum()) for k, v in env.weights.items()}

    # spot checks
    lookup = {}
    for i, mem in enumerate(env_all.members):
        for a in mem:
            lookup[a] = i
    in_complete = {a for m in env.members for a in m}
    checks = {}
    for a in [40, 290, 79, 5843, 5408, 45, 578, 217, 27, 2378, 8585, 961, 142, 1358, 10051]:
        i = lookup.get(a)
        checks[f"A{a:06d}"] = dict(name=names.get(a, "")[:70],
                                   set=mask_to_list(env_all.S[i]) if i is not None else None,
                                   complete=a in in_complete)
    stats["spot_checks"] = checks
    (RES / "step1.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("size_hist")}, indent=1))


if __name__ == "__main__":
    main()
