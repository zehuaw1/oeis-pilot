"""E2: condensation. (A) theory vs simulation, (B) OEIS subsampling vs human fit and capture,
(C) theory vs observed posterior mass on classic concepts.

Outputs results/e2.json, figs/e2_theory_sim.png, figs/e2_subsample.png, figs/e2_theory_vs_oeis.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from oeispilot import condensation as cd
from oeispilot.bayes import Prior, classic_concepts, examples_to_multihot, predictive
from oeispilot.env import ROOT
from oeispilot.evalh import boot_ci, human_b, per_set_r
from oeispilot.phase2 import classic_matrix, env_m, is_classic

RES, FIG = ROOT / "results", ROOT / "figs"
M_STAR = json.loads((RES / "e0.json").read_text())["m_star"]
dev = "cuda"


@torch.no_grad()
def post_stats(S, w, X, classic_mask):
    """Per example set: top-1 posterior mass, whether top-1 is classic, total classic mass, entropy."""
    St = torch.as_tensor(S, dtype=torch.float32, device=dev)
    lw = torch.log(torch.as_tensor(w, dtype=torch.float32, device=dev))
    cm = torch.as_tensor(classic_mask, device=dev)
    Xt = torch.as_tensor(X, device=dev)
    n = Xt.sum(1)
    inside = (Xt @ St.T) >= n[:, None] - 0.5
    lp = lw[None] - n[:, None] * torch.log(St.sum(1))[None]
    lp = torch.where(inside, lp, torch.full_like(lp, -float("inf")))
    lz = torch.logsumexp(lp, 1, keepdim=True)
    post = torch.exp(lp - lz).nan_to_num(0.0)
    top, arg = post.max(1)
    ent = -(post * torch.log(post.clamp_min(1e-30))).sum(1)
    defined = torch.isfinite(lz[:, 0])
    pred = (post @ St)
    pred[~defined] = float("nan")
    return dict(pred=pred.cpu().numpy(), top1=top.cpu().numpy(), top1_classic=cm[arg].cpu().numpy() & defined.cpu().numpy(),
                classic_mass=(post * cm[None]).sum(1).cpu().numpy(), entropy=ent.cpu().numpy(),
                defined=defined.cpu().numpy())


def part_a(p):
    c = classic_concepts()
    concepts = {"pow_2 (K=7)": c["pow_2"], "squares (K=10)": c["squares"], "mult_4 (K=25)": c["mult_4"],
                "evens (K=50)": c["evens"]}
    Ns = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
    out = {}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    for ax, (name, h) in zip(axes, concepts.items()):
        K = int(h.sum())
        for n, col in zip([1, 2, 3, 4], ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
            sim = cd.simulate(Ns, p, n, h, seeds=40)
            mf = cd.rho_mean_field(np.array(Ns), p, n, K)
            po = cd.rho_poisson(Ns, p, n, K)
            ncrit = cd.n_critical(p, n, K)
            out[f"{name}|n={n}"] = dict(N=Ns, sim_mean=sim.mean(1).tolist(), sim_sem=(sim.std(1) / np.sqrt(sim.shape[1])).tolist(),
                                        mean_field=mf.tolist(), poisson=po.tolist(), N_crit_mean_field=ncrit)
            ax.errorbar(Ns, sim.mean(1), yerr=sim.std(1) / np.sqrt(sim.shape[1]), fmt="o", ms=3, color=col, label=f"n={n} sim")
            Nf = np.logspace(1, 5, 100)
            ax.plot(Nf, cd.rho_mean_field(Nf, p, n, K), color=col, lw=1, label=f"n={n} mean-field")
            ax.plot(Ns, po, ls="--", color=col, lw=1)
            print(name, n, "N*", round(ncrit, 1), "sim", np.round(sim.mean(1), 3), flush=True)
        ax.set(xscale="log", title=name, xlabel="N random competitor sets")
    axes[0].set_ylabel("posterior mass on true concept")
    axes[0].legend(fontsize=6)
    fig.suptitle("E2(A): random catalog (sizes ~ OEIS m*), equal weights; dots = simulation (40 seeds), "
                 "solid = mean-field, dashed = Poisson mixture", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "e2_theory_sim.png", dpi=120); plt.close(fig)
    return out


def part_b(env, p):
    B, dvi, tsi = human_b()
    X = examples_to_multihot([d["examples"] for d in B])
    D = len(env.S)
    C, _ = classic_matrix()
    Cu = np.unique(C, axis=0)
    cl_env = is_classic(env.S)
    Ns = [100, 300, 1000, 3000, 10000, 30000, D]
    from oeispilot.phase2 import math_rules
    cons = ~np.isnan(predictive(math_rules(), X)).any(1)   # human sets some classic concept contains
    res = {}
    for variant in ["plain", "classic_included"]:
        for scheme in ["per_set", "cited"]:
            if variant == "classic_included" and scheme == "cited":
                continue
            w_all = env.weights[scheme]
            for N in (([0, 10, 30] + Ns) if variant == "classic_included" else Ns):
                seeds = 1 if N in (0, D) else 5
                acc = []
                if N == 0 and variant == "plain":
                    continue
                for s in range(seeds):
                    rng = np.random.default_rng(1000 * s + N % 997)
                    idx = np.sort(rng.choice(D, N, replace=False)) if N < D else np.arange(D)
                    S, w = env.S[idx], w_all[idx].astype(float)
                    keep = w > 0
                    S, w = S[keep], w[keep]
                    cm = cl_env[idx][keep]
                    if variant == "classic_included":
                        S = S[~cm]; w = w[~cm]
                        S = np.concatenate([S, Cu]); w = np.concatenate([w, np.ones(len(Cu))])
                        cm = np.concatenate([np.zeros(len(S) - len(Cu), bool), np.ones(len(Cu), bool)])
                    st = post_stats(S, w / w.sum(), X, cm)
                    r, und = per_set_r(st["pred"], B)
                    acc.append(dict(r_all=float(r.mean()), n_undef=int(und.sum()),
                                    top1=float(st["top1"][st["defined"]].mean()),
                                    top1_classic=float(st["top1_classic"].mean()),
                                    classic_mass=float(st["classic_mass"].mean()),
                                    classic_mass_cons=float(st["classic_mass"][cons].mean()),
                                    entropy=float(st["entropy"][st["defined"]].mean()),
                                    r_vec=r))
                key = f"{variant}|{scheme}|{N}"
                rs = np.mean([a["r_vec"] for a in acc], 0)
                res[key] = dict(variant=variant, scheme=scheme, N=N, seeds=seeds,
                                r_all=boot_ci(rs), r_seed_sd=float(np.std([a["r_all"] for a in acc])),
                                **{k: float(np.mean([a[k] for a in acc])) for k in ["n_undef", "top1", "top1_classic", "classic_mass", "classic_mass_cons", "entropy"]})
                print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[key].items() if k not in ("r_all",)},
                      "r", np.round(res[key]["r_all"], 3), flush=True)
    return res, Ns


def part_c(env, p):
    """Theory vs observed classic mass when classic concepts are forced in (per_set weights = 1)."""
    B, _, _ = human_b()
    C, _ = classic_matrix()
    Cu = np.unique(C, axis=0)
    cl_env = is_classic(env.S)
    Sc = env.S[~cl_env]
    D = len(Sc)
    k_obs = Sc.sum(1)
    rows = []
    for d in B:
        x = np.zeros(100, bool); x[np.array(d["examples"]) - 1] = True
        n = int(x.sum())
        Zcl = sum(float(h.sum()) ** (-n) for h in Cu if x[h == 0].sum() == 0 and h[x].all())
        if Zcl == 0:
            continue
        cont = Sc[:, x].all(1)
        Zobs = float((k_obs[cont].astype(float) ** (-n)).sum())          # full non-classic catalog
        Zrand = float(cd.expected_competitor_mass(D, p, n))
        rows.append(dict(key=d["key"], n=n, Z_classic=Zcl, Z_obs_full=Zobs, Z_rand_full=Zrand,
                         enrichment=Zobs / Zrand, n_containing=int(cont.sum()),
                         n_containing_random=float(D * (p * cd.pi_k(np.arange(len(p)), n)).sum())))
    return rows


def main():
    env = env_m(M_STAR)
    p = np.bincount(env.sizes, minlength=101).astype(float); p /= p.sum()
    out = {"m_star": M_STAR}
    out["A_theory_vs_sim"] = part_a(p)
    res, Ns = part_b(env, p)
    out["B_subsample"] = res
    rows = part_c(env, p)
    out["C_rows"] = rows
    enr = np.array([r["enrichment"] for r in rows])
    by_n = {}
    for n in [1, 2, 3, 4]:
        e = np.array([r["enrichment"] for r in rows if r["n"] == n])
        cnt = np.array([r["n_containing"] / r["n_containing_random"] for r in rows if r["n"] == n])
        by_n[n] = dict(n_sets=len(e), median_enrichment_mass=float(np.median(e)) if len(e) else None,
                       median_enrichment_count=float(np.median(cnt)) if len(cnt) else None)
    out["C_enrichment_by_n"] = by_n
    # predicted classic mass vs N: random model (mean-field) and enrichment-corrected (expected subsample)
    D = int(sum(1 for _ in range(len(env.S))) - is_classic(env.S).sum())
    Nf = np.array([10, 30] + Ns, float)
    pred_rand = [float(np.mean([r["Z_classic"] / (r["Z_classic"] + (N / D) * r["Z_rand_full"]) for r in rows])) for N in Nf]
    pred_obs = [float(np.mean([r["Z_classic"] / (r["Z_classic"] + (N / D) * r["Z_obs_full"]) for r in rows])) for N in Nf]
    # observed classic mass restricted to the same (classic-consistent) human sets
    out["C_pred_classic_mass_random"] = pred_rand
    out["C_pred_classic_mass_enriched"] = pred_obs
    (RES / "e2.json").write_text(json.dumps(out, indent=1, default=float))
    print("enrichment by n", by_n)

    # figures for B and C
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for key, lab, c in [("plain|per_set", "OEIS subsample, per_set", "tab:blue"),
                        ("plain|cited", "OEIS subsample, cited", "tab:green"),
                        ("classic_included|per_set", "classics + N OEIS, per_set", "tab:red")]:
        NN = [N for N in [0, 10, 30] + Ns if f"{key}|{N}" in res and N > 0]
        r = [res[f"{key}|{N}"] for N in NN]
        axes[0].errorbar(NN, [x["r_all"][0] for x in r], yerr=[[x["r_all"][0] - x["r_all"][1] for x in r],
                         [x["r_all"][2] - x["r_all"][0] for x in r]], label=lab, color=c, marker="o", ms=3)
        axes[1].plot(NN, [x["top1"] for x in r], marker="o", ms=3, color=c, label=lab + " top-1 mass")
        axes[1].plot(NN, [x["top1_classic"] for x in r], marker="x", ls=":", color=c, label=lab + " top-1 is classic")
        axes[2].plot(NN, [x["classic_mass_cons"] for x in r], marker="o", ms=3, color=c, label=lab + " (observed)")
    axes[2].plot(Nf, pred_rand, "k--", label="theory: random catalog (classic-consistent sets)")
    axes[2].plot(Nf, pred_obs, "k:", label="theory: OEIS-enriched competitors")
    axes[0].axhline(json.loads((RES / "e1.json").read_text())["rows"]["math | no intervals"]["all_mean_r"][0], color="gray", ls="--", lw=.8, label="math rules only")
    for ax, t in zip(axes, ["human r (all 255; undefined sets r=0)", "capture", "posterior mass on classic concepts (215 classic-consistent sets)"]):
        ax.set(xscale="log", xlabel="N distinct OEIS sets in catalog", title=t)
        ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "e2_subsample.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
