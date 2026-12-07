"""Draw the paper's two figures from the CSVs in figures/data/ (written by e9_api/export_fig_data.py).

Run from paper/:  uv run --no-project --with numpy --with pandas --with scipy --with matplotlib python figures/make_figs.py
Writes fig1.pdf/.png and fig2.pdf/.png next to main.tex, and prints every number the captions quote.

What each uncertainty display is:
  exchange-rate ratio   point = observed ratio; bar = 95% bootstrap over the 55 shown examples (variability, not
                        the test); gray band = 2.5-97.5% of the ratio in 500 data sets simulated from the nearest
                        Bayesian learner (the test: point vs band). Hollow = Haiku cut to the human n per cell;
                        its bar is the middle 95% of 100 subsamples (not a CI), its band the pooled subsample nulls.
  rule odds             point = log((primes+.5)/(odds+.5)); bar = 95% Jeffreys interval for primes/(primes+odds),
                        on the logit scale (finite at 0 or 50); flat-line test = likelihood-ratio G test of
                        homogeneity on the 2 x k table of counts (valid: by IIA the conditional odds are constant).
  rule-level Q/df       no interval computed; gray bar runs to the 95th percentile of 200 simulated learners.
  excess narrowing      dots = nested pairs; marker = mean; bar = 95% cluster bootstrap over the smaller set X
                        (pairs that share X are resampled together).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np
import pandas as pd
from scipy.stats import beta as Beta, chi2

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE.parent
SHOW_HUMAN_N = True          # show Haiku subsampled to the human number of responses per cell
B_CLUSTER = 5000

# Palette validated with the dataviz validator (light surface, all pairs): blue, orange, aqua, violet.
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#dadada"
COL = {"humans": "#4d4d4d", "quick": "#257de0", "thinking": "#f47230",
       "teacher": "#00b894", "original": "#f47230", "random": "#6a4ce2"}
MRK = {"humans": "o", "quick": "s", "thinking": "D", "teacher": "s", "original": "D", "random": "^"}
LAB = {"humans": "People", "quick": "Quick", "thinking": "Thinking",
       "teacher": "Teacher", "original": "Original", "random": "Random"}
NCELL = {"humans": "10", "quick": "100", "thinking": "50"}

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 6, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 7.5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

ex = pd.read_csv(DATA / "exchange_summary.csv").set_index("group")
po = pd.read_csv(DATA / "prime_odds.csv")
ep = pd.read_csv(DATA / "excess_pairs.csv")
rs = pd.read_csv(DATA / "rules_summary.csv").set_index("condition")


# ------------------------------------------------------------------ statistics
def jeffreys_logit(k, n):
    """95% Jeffreys interval for a binomial proportion, mapped to log odds."""
    lo, hi = Beta.ppf(0.025, k + 0.5, n - k + 0.5), Beta.ppf(0.975, k + 0.5, n - k + 0.5)
    return np.log(lo / (1 - lo)), np.log(hi / (1 - hi))


def g_test(d):
    """Likelihood-ratio test that primes:odds is the same for every shown example (2 x k table)."""
    obs = np.c_[d.n_primes.values, d.n_odds.values].astype(float)
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 2 * np.where(obs > 0, obs * np.log(obs / exp), 0.0).sum()
    df = len(d) - 1
    return g, df, chi2.sf(g, df)


def flat_line(d):
    """Pooled log odds: the single level a Bayesian learner would show for every example."""
    return float(np.log((d.n_primes.sum() + 0.5) / (d.n_odds.sum() + 0.5)))


def cluster_boot(g):
    """Mean excess narrowing with a 95% bootstrap that resamples smaller sets X (all their pairs together)."""
    rng = np.random.default_rng(0)
    clusters = [c.excess.values for _, c in g.groupby("X")]
    sums = np.array([c.sum() for c in clusters]); ns = np.array([len(c) for c in clusters])
    b = []
    for _ in range(B_CLUSTER):
        i = rng.integers(0, len(clusters), len(clusters))
        b.append(sums[i].sum() / ns[i].sum())
    return g.excess.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(g), len(clusters)


# ------------------------------------------------------------------ drawing helpers
def point(ax, x, y, lo, hi, g, hollow=False, ms=5.0):
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=COL[g], elinewidth=1.2, capsize=0, zorder=4)
    ax.plot(x, y, MRK[g], ms=ms, mfc="white" if hollow else COL[g], mec=COL[g], mew=1.1, zorder=5)


def log_ratio_axis(ax, top=8):
    ax.set_yscale("log"); ax.set_ylim(0.78, top)
    ticks = [t for t in (1, 1.5, 2, 3, 4, 6, 8) if t <= top]
    ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=3)
    ax.set_ylabel("exchange-rate ratio (log scale)")


def band(ax, x, lo, hi, w=0.3):
    ax.fill_between([x - w, x + w], lo, hi, color=BAND, lw=0, zorder=2)


def ncell(ax, x, txt):
    ax.text(x, 0.81, txt, ha="center", va="center", fontsize=6.5, color=MUTED)


def bayes_tag(ax, x):
    ax.text(x, 1.04, "Bayes", ha="right", va="bottom", fontsize=6.5, color=MUTED)


def rule_odds_panel(ax, conds, dodge=0.0):
    shown = sorted(po.shown.unique())
    for k, c in enumerate(conds):
        d = po[po.condition == c].set_index("shown").loc[shown]
        x = np.arange(len(shown)) + (k - (len(conds) - 1) / 2) * dodge
        lo, hi = jeffreys_logit(d.n_primes.values, (d.n_primes + d.n_odds).values)
        ax.errorbar(x, d.log_odds, yerr=[d.log_odds - lo, hi - d.log_odds], fmt="none",
                    ecolor=COL[c], elinewidth=0.9, zorder=3)
        ax.plot(x, d.log_odds, "-", color=COL[c], lw=0.6, alpha=0.35, zorder=2)
        ax.plot(x, d.log_odds, MRK[c], ms=4.0, mfc=COL[c], mec="white", mew=0.5, zorder=4)
    ax.set_xticks(range(len(shown))); ax.set_xticklabels(shown, fontsize=6.5)
    ax.set_xlim(-0.6, len(shown) - 0.4)
    ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    ax.set_xlabel("shown example (odd primes among the 55 one-example sets)")
    ax.set_ylabel("log odds, primes : odd numbers")


def top_legend(fig, items):
    hs = [Line2D([], [], ls="none", marker=MRK[g], ms=5, mfc=COL[g], mec=COL[g], label=l) for g, l in items]
    hs.append(Patch(facecolor=BAND, edgecolor="none", label="Bayesian range (95%)"))
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=len(hs),
               handletextpad=0.4, columnspacing=1.6, handlelength=1.2)


# =============================== Figure 1
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.45, 1.6, 1.0], wspace=0.36))

ax = axs[0]
log_ratio_axis(ax)
full = ["humans", "quick", "thinking"]
for i, g in enumerate(full):
    band(ax, i, ex.loc[g, "null_lo"], ex.loc[g, "null_hi"])
    point(ax, i, ex.loc[g, "ratio"], ex.loc[g, "boot_lo"], ex.loc[g, "boot_hi"], g)
    ncell(ax, i, NCELL[g])
xs = [0, 1, 2]
if SHOW_HUMAN_N:
    ax.axvline(2.6, color=GRID, lw=0.8, zorder=0)
    for j, g in enumerate(("quick", "thinking")):
        x = 3.2 + j; r = ex.loc[f"{g}_at_human_n"]
        band(ax, x, r["null_lo"], r["null_hi"])
        point(ax, x, r["ratio"], r["sub_lo"], r["sub_hi"], g, hollow=True, ms=4.0)
        ncell(ax, x, "10")
        xs.append(x)
    ax.set_xticks([1, 3.7]); ax.set_xticklabels(["all data", "Haiku cut to\nhuman size"], fontsize=7, linespacing=1.0)
else:
    ax.set_xticks([1]); ax.set_xticklabels(["all data"], fontsize=7)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.55, xs[-1] + 0.55)
bayes_tag(ax, xs[-1] + 0.5)
ax.set_title("A   Exchange-rate test")

ax = axs[1]
rule_odds_panel(ax, ["original"])
d = po[po.condition == "original"]
g1, df1, p1 = g_test(d)
ax.axhline(flat_line(d), color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.text(0.02, 0.98, f"dashed: one flat level (Bayes allows any)\nequal odds rejected, $p$ < .001",
        transform=ax.transAxes, ha="left", va="top", fontsize=7, color=MUTED)
ax.set_title("B   Rule odds: primes vs. odd numbers")

ax = axs[2]
rng = np.random.default_rng(1)
exs = {}
for i, g in enumerate(full):
    sub = ep[ep.group == g]
    ax.scatter(i + rng.uniform(-0.22, 0.22, len(sub)), sub.excess, s=3.5, color=COL[g], alpha=0.3, lw=0, zorder=2)
    m, lo, hi, npair, nclu = exs[g] = cluster_boot(sub)
    point(ax, i, m, lo, hi, g, ms=4.5)
ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.set_xticks(range(3)); ax.set_xticklabels([LAB[g] for g in full], fontsize=6.8)
ax.set_xlim(-0.55, 2.6)
ymin, ymax = ep[ep.group.isin(full)].excess.min(), ep[ep.group.isin(full)].excess.max()
ax.set_ylim(ymin - 0.03, ymax + 0.03)
ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
ax.set_ylabel("excess narrowing (share of numbers)")
ax.set_title("C   Size principle")

top_legend(fig, (("humans", "People"), ("quick", "Haiku, quick mode"), ("thinking", "Haiku, thinking mode")))
fig.savefig(OUT / "fig1.pdf"); fig.savefig(OUT / "fig1.png", dpi=300)

print(f"fig1B: G({df1}) = {g1:.1f}, p = {p1:.1e}")
for g, (m, lo, hi, npair, nclu) in exs.items():
    print(f"fig1C: {g:8s} excess {m:.3f} [{lo:.3f}, {hi:.3f}]  ({npair} pairs, {nclu} smaller sets)")

# =============================== Figure 2
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[0.9, 0.9, 1.6], wspace=0.42))
conds = ["teacher", "original", "random"]
exm = ex.rename(index={"thinking": "original"})

ax = axs[0]
log_ratio_axis(ax)
for i, c in enumerate(conds):
    band(ax, i, exm.loc[c, "null_lo"], exm.loc[c, "null_hi"])
    point(ax, i, exm.loc[c, "ratio"], exm.loc[c, "boot_lo"], exm.loc[c, "boot_hi"], c)
ax.set_xticks(range(3)); ax.set_xticklabels([LAB[c] for c in conds], fontsize=7)
ax.set_xlim(-0.55, 2.55)
bayes_tag(ax, 2.5)
ax.set_title("A   Exchange-rate test")

ax = axs[1]
for i, c in enumerate(conds):
    ax.fill_between([i - 0.3, i + 0.3], 0, rs.loc[c, "null_95"], color=BAND, lw=0, zorder=2)
    ax.plot(i, rs.loc[c, "Q_per_df"], MRK[c], ms=5.0, mfc=COL[c], mec=COL[c], zorder=4)
ax.set_xticks(range(3)); ax.set_xticklabels([LAB[c] for c in conds], fontsize=7); ax.set_xlim(-0.55, 2.55)
ax.set_ylim(0, 5.5); ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
ax.set_ylabel(r"rule-odds heterogeneity ($Q$/df)")
ax.set_title("B   Rule-odds test")

ax = axs[2]
cconds = ["original", "random"]   # teacher omitted here for legibility; it is in panels A and B
rule_odds_panel(ax, cconds, dodge=0.22)
lims = [jeffreys_logit(d.n_primes.values, (d.n_primes + d.n_odds).values)
        for d in (po[po.condition == c] for c in cconds)]
TOP = 7.0   # one zero-count cell (teacher, shown 23: 50 primes, 0 odds) has an upper bound near 11; clip it
ax.set_ylim(min(l.min() for l, _ in lims) - 0.3, min(TOP, max(h.max() for _, h in lims) + 0.3))
for k, c in enumerate(cconds):
    d = po[po.condition == c].sort_values("shown").reset_index(drop=True)
    for i, (k1, n1) in enumerate(zip(d.n_primes, d.n_odds)):
        if jeffreys_logit(k1, k1 + n1)[1] > TOP:
            x = i + (k - 0.5) * 0.22
            ax.annotate(f"{k1}:{n1}", xy=(x, TOP), xytext=(x + 0.45, TOP - 0.6), fontsize=6.5, color=MUTED,
                        ha="left", va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
ax.set_title("C   Rule odds: primes vs. odd numbers")

top_legend(fig, (("teacher", "Teacher wording"), ("original", "Original wording"),
                 ("random", "Explicit-random wording")))
fig.savefig(OUT / "fig2.pdf"); fig.savefig(OUT / "fig2.png", dpi=300)

for c in conds:
    d = po[po.condition == c]; g, df, p = g_test(d)
    print(f"fig2C: {c:8s} SD of log odds {d.log_odds.std(ddof=0):.2f}, G({df}) = {g:.1f}, p = {p:.1e},"
          f" zero-count cells {int(((d.n_primes == 0) | (d.n_odds == 0)).sum())}")
print("wrote fig1, fig2")
