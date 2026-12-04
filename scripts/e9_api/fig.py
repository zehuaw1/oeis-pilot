import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load
from rules import rule_counts
E = json.loads((ROOT / "results/e9_exchange.json").read_text())
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
labs = ["humans", "haiku direct", "haiku think"]; cols = ["#555", "#1f77b4", "#d62728"]
ax[0].bar(range(3), [E[l]["ratio"] for l in labs], color=cols)
ax[0].axhline(1, ls="--", c="k", lw=1); ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["humans\n(~10/judgment)", "Haiku direct", "Haiku thinking"])
ax[0].set_ylabel("inconsistency / Bayesian-noise level"); ax[0].set_title("A. Exchange-rate test (1 = consistent with Bayes)")
for i, l in enumerate(labs): ax[0].text(i, E[l]["ratio"] + .1, f"p={E[l]['p']:.3f}", ha="center")
d = [E[l]["diagnostics"]["divides"] for l in labs]
ax[1].errorbar(range(3), [v[0] for v in d], yerr=[[v[0]-v[1] for v in d], [v[2]-v[0] for v in d]], fmt="o", capsize=5, c="k")
ax[1].axhline(0, ls="--", c="k", lw=1); ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["humans", "Haiku direct", "Haiku thinking"])
ax[1].set_ylabel("extra log-odds, factor → multiple"); ax[1].set_title("B. 'Divides' asymmetry (Bayes: 0)")
recs, _ = load(ROOT / "data/e9_api/main.jsonl"); by = rule_counts(recs)
odds = frozenset(range(1, 101, 2)); pr = frozenset([2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97])
xs = [x for x in sorted(by) if x in odds and x in pr and by[x][odds] + by[x][pr] > 0]
lo = [np.log((by[x][pr] + .5) / (by[x][odds] + .5)) for x in xs]
ax[2].plot(range(len(xs)), lo, "o-", c="#d62728"); ax[2].set_xticks(range(len(xs))); ax[2].set_xticklabels(xs)
ax[2].axhline(np.mean(lo), ls="--", c="k", lw=1, label="Bayes: must be one flat line (any prior)")
ax[2].set_xlabel("example shown (all are odd primes)"); ax[2].set_ylabel("log odds  primes : odds")
ax[2].set_title("C. Rule odds depend on the example (Haiku thinking)"); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(ROOT / "figs/e9_haiku.png", dpi=120); print("saved figs/e9_haiku.png")
