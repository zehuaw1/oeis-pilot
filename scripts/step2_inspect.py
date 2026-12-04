"""Step 2: inspect the restricted OEIS distribution by hand.

Outputs results/step2.json, results/step2_top50.md, results/step2_classic.md, figs/step1_sizes.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from oeispilot.bayes import classic_concepts
from oeispilot.env import ROOT, load_env, load_names, mask_to_list

RES, FIG = ROOT / "results", ROOT / "figs"
SCHEMES = ["per_sequence", "per_set", "log_count", "early_A", "keyword", "cited"]


def short(m, k=14):
    l = mask_to_list(m)
    return ",".join(map(str, l[:k])) + (f",...(n={len(l)})" if len(l) > k else "")


def ranks(w):
    """Competition rank (1 = largest weight); zero weight -> None."""
    order = np.sort(w)[::-1]
    r = np.searchsorted(-order, -w, side="left") + 1
    return np.where(w > 0, r, -1)


def main():
    env, env_all = load_env("complete"), load_env("all")
    names = load_names()
    FIG.mkdir(exist_ok=True)

    # size histogram
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for e, lab in [(env, "complete"), (env_all, "complete+incomplete")]:
        ax[0].hist(e.sizes, bins=np.arange(2, 102), histtype="step", label=lab)
        ax[1].hist(e.sizes, bins=np.arange(2, 102), weights=e.weights["per_sequence"],
                   histtype="step", label=lab)
    ax[0].set(title="distinct sets by size", xlabel="|s| in 1..100", yscale="log")
    ax[1].set(title="sequences by set size", xlabel="|s|", yscale="log")
    ax[0].legend(); fig.tight_layout(); fig.savefig(FIG / "step1_sizes.png", dpi=120)

    # top 50
    cnt = env.weights["per_sequence"]
    lines = ["| rank | #seqs | size | set | lowest A-number: name |", "|---|---|---|---|---|"]
    for i in np.argsort(-cnt, kind="stable")[:50]:
        a = env.members[i][0]
        lines.append(f"| {len(lines)-1} | {int(cnt[i])} | {int(env.sizes[i])} | {short(env.S[i])} | "
                     f"A{a:06d}: {names.get(a, '')[:80]} |")
    (RES / "step2_top50.md").write_text("\n".join(lines) + "\n")

    # top 15 per scheme (for comparing schemes)
    tops = {}
    for sc in SCHEMES:
        w = env.weights[sc]
        tops[sc] = [dict(set=short(env.S[i], 10), w=float(w[i] / w.sum()),
                         name=names.get(env.members[i][0], "")[:50])
                    for i in np.argsort(-w, kind="stable")[:15]]

    # classic concepts: rank/weight per scheme
    key = {np.packbits(m).tobytes(): i for i, m in enumerate(env.S)}
    R = {sc: ranks(env.weights[sc]) for sc in SCHEMES}
    classic = {}
    for incl in (True, False):
        for nm, m in classic_concepts(powers_include_one=incl).items():
            if not incl and not nm.startswith("pow_"):
                continue
            nm2 = nm if incl else nm + "_no1"
            i = key.get(np.packbits(m).tobytes())
            row = dict(size=int(m.sum()), present=i is not None)
            if i is not None:
                row["n_seqs"] = int(cnt[i])
                for sc in SCHEMES:
                    w = env.weights[sc]
                    row[sc] = dict(rank=int(R[sc][i]) if R[sc][i] > 0 else None,
                                   weight=float(w[i] / w.sum()))
            classic[nm2] = row
    hdr = "| concept | size | #seqs | " + " | ".join(SCHEMES) + " |"
    lines = [hdr, "|" + "---|" * (3 + len(SCHEMES))]
    for nm, row in classic.items():
        if not row["present"]:
            lines.append(f"| {nm} | {row['size']} | absent |" + " - |" * len(SCHEMES)); continue
        cells = [f"{row[sc]['rank']} ({row[sc]['weight']:.1e})" if row[sc]["rank"] else "0 wt"
                 for sc in SCHEMES]
        lines.append(f"| {nm} | {row['size']} | {row['n_seqs']} | " + " | ".join(cells) + " |")
    total_classic = {sc: float(sum(row[sc]["weight"] for nm, row in classic.items()
                                   if row["present"] and not nm.endswith("_no1"))) for sc in SCHEMES}
    lines.append("| **total mass of present classic math concepts** | | | " +
                 " | ".join(f"{total_classic[sc]:.3f}" for sc in SCHEMES) + " |")
    (RES / "step2_classic.md").write_text("\n".join(lines) + "\n")

    # interval-like mass
    S = env.S
    lo = S.argmax(1); hi = 99 - S[:, ::-1].argmax(1)
    span = hi - lo + 1
    contiguous = span == env.sizes
    dense = (env.sizes >= 3) & (env.sizes / span >= 0.8)
    interval_mass = {}
    for sc in SCHEMES:
        w = env.weights[sc]; w = w / w.sum()
        interval_mass[sc] = dict(contiguous=float(w[contiguous].sum()),
                                 contiguous_len_le20=float(w[contiguous & (env.sizes <= 20)].sum()),
                                 dense80=float(w[dense].sum()))
    n_int_possible = 100 * 99 // 2
    contig_sets = [(mask_to_list(S[i])[0], mask_to_list(S[i])[-1], int(cnt[i]))
                   for i in np.flatnonzero(contiguous)]
    contig_sets.sort(key=lambda t: -t[2])
    out = dict(interval_mass=interval_mass, n_contiguous_sets=int(contiguous.sum()),
               n_possible_intervals_len_ge2=n_int_possible, top_contiguous=contig_sets[:30],
               n_contiguous_len_le20=int((contiguous & (env.sizes <= 20)).sum()),
               classic=classic, total_classic_mass=total_classic, tops=tops)
    (RES / "step2.json").write_text(json.dumps(out, indent=1))
    print(open(RES / "step2_classic.md").read())
    print(json.dumps({k: out[k] for k in ["interval_mass", "n_contiguous_sets",
                      "n_contiguous_len_le20", "top_contiguous"]}))
    for sc in SCHEMES:
        print("\n##", sc)
        for t in tops[sc][:15]:
            print(f"  {t['w']:.4f}  {t['set'][:45]:45s} {t['name']}")


if __name__ == "__main__":
    main()
