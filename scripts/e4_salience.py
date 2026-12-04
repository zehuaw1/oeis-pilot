"""E4: salience reweighting w(s) ∝ exp(theta . f(s)) over the m* OEIS catalog, theta fitted on dev.

Features (fixed in advance; centered, otherwise raw so each theta is an exponent on a log quantity):
  log_size      log |s ∩ 1..100|
  log_A         log A-number of the lowest-numbered sequence in the set
  log_dup       log(1 + number of sequences mapping to the set)
  log_cite      log(1 + total %Y citations of the set's sequences)
  kw_core, kw_nice, kw_easy   1 if any sequence of the set has the keyword
Objective: maximize mean per-set r on dev (differentiable). Variant: + interval component (len 2..20) with mass
lam = sigmoid(eta) fitted jointly. CIs: 100 bootstrap refits over dev example sets.
Outputs results/e4.json, results/e4_table.md, data/set_features_m3.npz
"""
import json

import numpy as np
import torch

from oeispilot.bayes import Prior, examples_to_multihot, mix, predict_examples
from oeispilot.env import DATA, KEYWORDS, ROOT, load_names
from oeispilot.evalh import evaluate, fmt_ci, human_b
from oeispilot.phase2 import env_m, interval20, is_classic

RES = ROOT / "results"
M_STAR = json.loads((RES / "e0.json").read_text())["m_star"]
FEATS = ["log_size", "log_A", "log_dup", "log_cite", "kw_core", "kw_nice", "kw_easy"]
dev_ = "cuda"


def features(env):
    p = DATA / f"set_features_m{M_STAR}.npz"
    if p.exists():
        return np.load(p)["F"]
    z = np.load(DATA / "meta.npz")
    kw = dict(zip(z["anum"].tolist(), z["kw"].tolist()))
    bit = {k: 1 << KEYWORDS.index(k) for k in ["core", "nice", "easy"]}
    F = np.zeros((len(env.S), len(FEATS)))
    F[:, 0] = np.log(env.sizes)
    F[:, 1] = np.log([m[0] for m in env.members])
    F[:, 2] = np.log1p(env.weights["per_sequence"])
    F[:, 3] = np.log1p(env.weights["cited"])
    for j, k in enumerate(["core", "nice", "easy"]):
        F[:, 4 + j] = [any(kw.get(a, 0) & bit[k] for a in m) for m in env.members]
    np.savez_compressed(p, F=F)
    return F


class Model(torch.nn.Module):
    def __init__(self, S, F, X, with_int):
        super().__init__()
        self.S = torch.as_tensor(S, dtype=torch.float32, device=dev_)
        self.F = torch.as_tensor(F - F.mean(0), dtype=torch.float32, device=dev_)
        self.theta = torch.nn.Parameter(torch.zeros(F.shape[1], device=dev_))
        self.with_int = with_int
        self.eta = torch.nn.Parameter(torch.tensor(-2.0, device=dev_))
        Si = interval20().S
        self.Si = torch.as_tensor(Si, dtype=torch.float32, device=dev_)
        X = torch.as_tensor(X, device=dev_)
        n = X.sum(1, keepdim=True)
        # precompute masked log-likelihood terms (B, H)
        ins = (X @ self.S.T) >= n - 0.5
        self.ll = torch.where(ins, -n * torch.log(self.S.sum(1))[None], torch.full_like(ins, -float("inf"), dtype=torch.float32))
        insi = (X @ self.Si.T) >= n - 0.5
        self.lli = torch.where(insi, -n * torch.log(self.Si.sum(1))[None], torch.full_like(insi, -float("inf"), dtype=torch.float32))

    def forward(self):
        lw = torch.log_softmax(self.F @ self.theta, 0)
        lp = lw[None] + self.ll
        if self.with_int:
            lam = torch.sigmoid(self.eta)
            lpi = -np.log(len(self.Si)) + self.lli
            lp = torch.cat([torch.log1p(-lam) + lp, torch.log(lam) + lpi], 1)
            S = torch.cat([self.S, self.Si])
        else:
            S = self.S
        post = torch.softmax(lp, 1)
        return post @ S


def per_set_r_torch(P, H, mask):
    Pm = torch.where(mask, P, torch.zeros_like(P)); cnt = mask.sum(1, keepdim=True)
    mp = Pm.sum(1, keepdim=True) / cnt; mh = H.sum(1, keepdim=True) / cnt
    dp = torch.where(mask, P - mp, torch.zeros_like(P)); dh = torch.where(mask, H - mh, torch.zeros_like(H))
    return (dp * dh).sum(1) / (dp.pow(2).sum(1).sqrt() * dh.pow(2).sum(1).sqrt() + 1e-9)


def fit(S, F, X, Hm, mask, idx, with_int, objective, Y=None, Nt=None, steps=800, lr=0.05, trace=None):
    """objective 'r': maximize mean per-set r. 'll': maximize mean per-response log-likelihood with the noise link
    p' = (1-e)p + e/2, e = sigmoid(nu) fitted jointly. Returns theta, lam, final objective, e."""
    m = Model(S, F, X[idx], with_int)
    nu = torch.nn.Parameter(torch.tensor(-1.0, device=dev_))
    Ht = torch.as_tensor(Hm[idx], dtype=torch.float32, device=dev_)
    Mt = torch.as_tensor(mask[idx], device=dev_)
    Yt = torch.as_tensor(Y[idx], dtype=torch.float32, device=dev_) if Y is not None else None
    Ntt = torch.as_tensor(Nt[idx], dtype=torch.float32, device=dev_) if Nt is not None else None
    opt = torch.optim.Adam(list(m.parameters()) + [nu], lr=lr)
    for step in range(steps):
        P = m()
        if objective == "r":
            obj = per_set_r_torch(P, Ht, Mt).mean()
        else:
            e = torch.sigmoid(nu)
            q = ((1 - e) * P + e / 2).clamp(1e-6, 1 - 1e-6)
            obj = (Yt * torch.log(q) + (Ntt - Yt) * torch.log(1 - q)).sum() / Ntt.sum()
        opt.zero_grad(); (-obj).backward(); opt.step()
        if trace is not None and step in (199, 399, 799, 1599):
            trace[step + 1] = float(obj.item())
    return (m.theta.detach().cpu().numpy(), float(torch.sigmoid(m.eta).item()), float(obj.item()),
            float(torch.sigmoid(nu).item()))


def main():
    B, dvi, tsi = human_b()
    env = env_m(M_STAR)
    F = features(env)
    S = env.S
    X = examples_to_multihot([d["examples"] for d in B])
    Hm = np.zeros((len(B), 100)); mask = np.zeros((len(B), 100), bool)
    Y = np.zeros((len(B), 100)); Nt = np.zeros((len(B), 100))
    for i, d in enumerate(B):
        Hm[i, d["probes"] - 1] = d["p_yes"]; mask[i, d["probes"] - 1] = True
        Y[i, d["probes"] - 1] = d["n_yes"]; Nt[i, d["probes"] - 1] = d["n_total"]
    out = {"features": FEATS, "feature_sd": F.std(0).tolist(), "m_star": M_STAR}
    names = load_names()
    for objective, with_int in [("r", False), ("r", True), ("ll", False), ("ll", True)]:
        tag = f"{objective}|" + ("with_intervals" if with_int else "no_intervals")
        torch.manual_seed(0)
        trace = {}
        theta, lam, dev_r, e_fit = fit(S, F, X, Hm, mask, dvi, with_int, objective, Y, Nt, steps=1600, trace=trace)
        print(tag, "convergence (dev objective at steps)", trace, flush=True)
        boots = []
        rng = np.random.default_rng(0)
        for b in range(100):
            idx = rng.choice(dvi, len(dvi), replace=True)
            th, lm, _, _ = fit(S, F, X, Hm, mask, idx, with_int, objective, Y, Nt, steps=1600)
            boots.append(np.append(th, lm))
        boots = np.array(boots)
        w = np.exp((F - F.mean(0)) @ theta); w /= w.sum()
        prior = Prior(S, w, f"salience_{tag}")
        if with_int:
            prior = mix(prior, interval20(), lam, prior.name)
        P = predict_examples(prior, [d["examples"] for d in B])
        ev = evaluate(P, fitted_on_dev=True)
        cl = is_classic(S)
        top = np.argsort(-w)[:25]
        out[tag] = dict(theta=theta.tolist(), lam=lam if with_int else None, dev_objective=dev_r, convergence=trace,
                        e_fit_jointly=e_fit if objective == "ll" else None,
                        theta_ci=[[float(np.percentile(boots[:, j], 2.5)), float(np.percentile(boots[:, j], 97.5))] for j in range(len(FEATS))],
                        lam_ci=[float(np.percentile(boots[:, -1], 2.5)), float(np.percentile(boots[:, -1], 97.5))] if with_int else None,
                        eval=ev, classic_mass=float(w[cl].sum()),
                        top_sets=[dict(w=float(w[i]), set=[int(v) + 1 for v in np.flatnonzero(S[i])][:12], size=int(S[i].sum()),
                                       name=names.get(env.members[i][0], "")[:60]) for i in top])
        np.save(DATA / f"e4_predB_{tag}.npy", P)
        print(tag, "theta", np.round(theta, 3), "lam", round(lam, 3), "test r", fmt_ci(ev["test_mean_r"]),
              "pooled", round(ev["test_pooled_r"], 3), "LL", round(ev["test_ll"], 4), "classic mass", round(w[cl].sum(), 4), flush=True)
    (RES / "e4.json").write_text(json.dumps(out, indent=1))
    tags = [t for t in out if "|" in t]
    lines = ["| feature | " + " | ".join(f"theta {t} [95% CI]" for t in tags) + " |", "|---|" + "---|" * len(tags)]
    for j, f in enumerate(FEATS):
        lines.append(f"| {f} | " + " | ".join(f"{out[t]['theta'][j]:+.2f} [{out[t]['theta_ci'][j][0]:+.2f}, {out[t]['theta_ci'][j][1]:+.2f}]" for t in tags) + " |")
    lines.append("| interval mass lam | " + " | ".join(f"{out[t]['lam']:.3f} [{out[t]['lam_ci'][0]:.3f}, {out[t]['lam_ci'][1]:.3f}]" if out[t]["lam"] is not None else "–" for t in tags) + " |")
    lines += ["", "| model | test mean r [CI] | test pooled r | test LL (e) | prior mass on classic concepts |", "|---|---|---|---|---|"]
    for tag in tags:
        e = out[tag]["eval"]
        lines.append(f"| salience, {tag} | {fmt_ci(e['test_mean_r'])} | {e['test_pooled_r']:.3f} | {e['test_ll']:.4f} ({e['noise_e']:.2f}) | {out[tag]['classic_mass']:.4f} |")
    (RES / "e4_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for tag in tags:
        print("##", tag)
        for t in out[tag]["top_sets"][:12]:
            print(f"  {t['w']:.4f} |{t['size']:3d}| {str(t['set'])[:50]:50s} {t['name']}")


if __name__ == "__main__":
    main()
