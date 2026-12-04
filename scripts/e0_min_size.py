"""E0: fragment hygiene sweep over minimum in-range set size m in {2..6}.

Selection rule, fixed before computing any human number: m* = smallest m such that no set of the form {1, k}
remains (i.e. every 2-element fragment is gone). Outputs results/e0.json, results/e0_table.md
"""
import json

import numpy as np

from oeispilot.env import ROOT
from oeispilot.evalh import evaluate, fmt_ci
from oeispilot.phase2 import SCHEMES3, env_m, is_classic, oeis, predB

RES = ROOT / "results"


def main():
    rows = {}
    m_star = None
    for m in [2, 3, 4, 5, 6]:
        env = env_m(m)
        S = env.S
        one_k = int(((S.sum(1) == 2) & S[:, 0]).sum())
        if m_star is None and one_k == 0:
            m_star = m
        cl = is_classic(S)
        row = dict(n_sets=int(len(S)), n_seqs=int(env.weights["per_sequence"].sum()), n_1k_sets=one_k,
                   n_classic_present=int(cl.sum()),
                   n_1_k_l_sets=int(((S.sum(1) == 3) & S[:, 0]).sum()))
        for sc in SCHEMES3:
            w = env.weights[sc]
            row[f"classic_mass_{sc}"] = float(w[cl].sum() / w.sum())
            row[sc] = evaluate(predB(oeis(env, sc)))
        rows[m] = row
        print(m, {k: v for k, v in row.items() if k not in SCHEMES3},
              {sc: fmt_ci(row[sc]["all_mean_r"]) for sc in SCHEMES3}, flush=True)
    out = dict(rule="m* = smallest m with no {1,k} sets", m_star=m_star, rows=rows)
    (RES / "e0.json").write_text(json.dumps(out, indent=1))
    lines = ["| m | #sets | #seqs | {1,k} sets | " + " | ".join(f"classic mass {s}" for s in SCHEMES3) + " | " +
             " | ".join(f"r all-255 {s}" for s in SCHEMES3) + " |", "|" + "---|" * 10]
    for m, r in rows.items():
        lines.append(f"| {m}{' (m*)' if m == m_star else ''} | {r['n_sets']:,} | {r['n_seqs']:,} | {r['n_1k_sets']} | " +
                     " | ".join(f"{r[f'classic_mass_{s}']:.4f}" for s in SCHEMES3) + " | " +
                     " | ".join(fmt_ci(r[s]["all_mean_r"]) for s in SCHEMES3) + " |")
    (RES / "e0_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
