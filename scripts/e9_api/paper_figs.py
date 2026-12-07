"""SUPERSEDED by paper/figures/make_figs.py (data exported by export_fig_data.py). Kept for reference; it overwrites paper/fig1, fig2.
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load, human_curves
import rules as R, size as S, e10_analyze as A

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "font.family": "serif"})
GRAY, BLUE, ORANGE, AQUA, VIOLET = "#52514e", "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
E = json.loads((ROOT / "results/e9_exchange.json").read_text())
X = json.loads((ROOT / "results/e10_sampling.json").read_text())
ODDS = frozenset(range(1, 101, 2))
PR = frozenset(p for p in range(2, 101) if all(p % q for q in range(2, int(p ** .5) + 1)))

def bars(ax, vals, cols, labels, ptxt=None, ref=1, reflab="Bayesian value"):
    ax.bar(range(len(vals)), vals, color=cols, width=0.62, edgecolor="white", linewidth=1.5)
    ax.axhline(ref, ls="--", c=GRAY, lw=1)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels)
    for i, v in enumerate(vals):
        ax.text(i, v + .08, f"{v:.2f}" + (f"\n{ptxt[i]}" if ptxt else ""), ha="center", va="bottom", fontsize=7.5)

def prime_odds(recs):
    by = R.rule_counts(recs)
    xs = [x for x in sorted(by) if x in ODDS and x in PR]
    return xs, [np.log((by[x][PR] + .5) / (by[x][ODDS] + .5)) for x in xs]

base, _ = load(ROOT / "data/e9_api/main.jsonl")

# ---------- Figure 1
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1.5, 1]))
labs = ["humans", "haiku direct", "haiku think"]
bars(ax[0], [E[l]["ratio"] for l in labs], [GRAY, BLUE, ORANGE], ["humans", "Haiku\nquick", "Haiku\nthinking"],
     [f"p={E[l]['p']:.3f}" for l in labs])
ax[0].set_ylim(0, 6.6); ax[0].set_ylabel("inconsistency / Bayesian noise"); ax[0].set_title("A  Exchange-rate test")
xs, lo = prime_odds(base)
ax[1].plot(range(len(xs)), lo, "o-", c=ORANGE, lw=1.5, ms=4)
ax[1].axhline(np.mean(lo), ls="--", c=GRAY, lw=1)
ax[1].text(0, 2.35, "dashed: Bayes (any prior) = flat", ha="left", va="top", fontsize=7, color=GRAY)
ax[1].set_xticks(range(len(xs))); ax[1].set_xticklabels(xs, fontsize=6.5); ax[1].set_ylim(-1.7, 2.7)
ax[1].set_xlabel("example shown (all odd primes)"); ax[1].set_ylabel("log odds, primes : odd numbers")
ax[1].set_title("B  Rule odds vary with the example")
# excess narrowing, refusals dropped
_, dh = human_curves(); hp = {}
for (k, pid), g in dh.groupby(["k", "id"]):
    s = set(g.target[g.rating == 1])
    if s - set(k): hp.setdefault(k, []).append((set(g.target), s))
vals = []
for P in (hp,) + tuple({tuple(r["examples"]): None for r in []} for _ in ()):
    pass
def excess(P):
    rows = S.excess_rows(P, A.pairs); return S.boot([a - b for _, _, a, b in rows])
mp = {}
for r in base:
    if set(r["yes"]) - set(r["examples"]):
        mp.setdefault((r["mode"], tuple(r["examples"])), []).append((set(r["probes"]), set(r["yes"])))
ex = [excess(hp)] + [excess({k[1]: v for k, v in mp.items() if k[0] == m}) for m in ("direct", "think")]
for i, (m, l, h) in enumerate(ex):
    ax[2].bar(i, m, color=[GRAY, BLUE, ORANGE][i], width=0.62, edgecolor="white", linewidth=1.5)
    ax[2].errorbar(i, m, yerr=[[m - l], [h - m]], c="#0b0b0b", capsize=3, lw=1)
    ax[2].text(i, h + .005, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)
ax[2].axhline(0, c=GRAY, lw=1); ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["humans", "Haiku\nquick", "Haiku\nthinking"])
ax[2].set_ylim(0, .23); ax[2].set_ylabel("excess narrowing"); ax[2].set_title("C  Size principle")
fig.tight_layout(w_pad=1.2); fig.savefig(ROOT / "paper/fig1.pdf"); fig.savefig(ROOT / "paper/fig1.png", dpi=200)
print("excess (refusals dropped):", [tuple(round(v, 3) for v in e) for e in ex])

# ---------- Figure 2
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
C = ["teacher", "base", "random"]; CC = [AQUA, ORANGE, VIOLET]; CL = ["teacher", "original", "explicit\nrandom"]
bars(ax[0], [X[f"{c}|think|exchange"]["ratio"] for c in C], CC, CL)
ax[0].set_ylim(0, 7.4); ax[0].set_ylabel("inconsistency / Bayesian noise"); ax[0].set_title("A  Exchange-rate test")
q = [X[f"{c}|think|rules"] for c in C]
bars(ax[1], [v["Q_per_df"] for v in q], CC, CL, ref=np.mean([v["null_95"] for v in q]), reflab="Bayes 95th pct")
ax[1].set_ylim(0, 5.6); ax[1].set_ylabel("rule-odds heterogeneity (Q/df)"); ax[1].set_title("B  Rule-level test")
new, _ = load(ROOT / "data/e10_sampling/sampling.jsonl")
sets = {"base": base, "teacher": [r for r in new if r.get("cond") == "teacher"], "random": [r for r in new if r.get("cond") == "random"]}
for c, col, lab, mk in zip(C, CC, ["teacher", "original", "explicit random"], ["s", "o", "^"]):
    xs, lo = prime_odds(sets[c])
    ax[2].plot(range(len(xs)), lo, marker=mk, c=col, lw=1.3, ms=4, label=lab)
ax[2].set_xticks(range(len(xs))); ax[2].set_xticklabels(xs, fontsize=7)
ax[2].set_xlabel("example shown (all odd primes)"); ax[2].set_ylabel("log odds, primes : odd numbers")
ax[2].set_ylim(-2, 6.3); ax[2].legend(fontsize=7, frameon=False, loc="upper left", ncol=3, handlelength=1.5, columnspacing=1); ax[2].set_title("C  Swings shrink but persist")
fig.tight_layout(w_pad=1.2); fig.savefig(ROOT / "paper/fig2.pdf"); fig.savefig(ROOT / "paper/fig2.png", dpi=200)
print("saved paper/fig1, fig2")
for c in C:
    xs, lo = prime_odds(sets[c]); print(c, "SD of primes:odds log-odds across shown primes", round(float(np.std(lo)), 2), "mean", round(float(np.mean(lo)), 2))
