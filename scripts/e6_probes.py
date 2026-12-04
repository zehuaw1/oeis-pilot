"""E6a/b: probes of the CLS residual stream for OEIS-Bayes posterior quantities, and steering.

Models (all d=128, L=5): E5 token f1.0 ('trained'), E5 <best enc> f1.0, a randomly initialized net of the same shape,
and the shuffled-target net (E5 --shuffle). Bayes = exact train-likelihood OEIS-Bayes over the nets' training sets
(E5 regime 1.0, 81,374 sets).
Inputs: 20k samples from the training distribution (probe fit, 25% of which are used to choose ridge lambda),
5k fresh samples (in-distribution test), 5k samples from the 10% held-out sets (held-out-set test).
Targets (computed exactly from the posterior over the training sets):
  predictive (100-dim); res_k = P(all members share one residue mod k), k = 2..10; powers = P(set ⊆ {b^j} for some
  b in 2..10); interval = P(set is a run of consecutive integers); lastdig_d = P(all members end in d), d = 0..9;
  entropy and top-1 mass of the posterior.
Probes: ridge (lambda from {1e-3..1e3} on a validation split) and a 1-hidden-layer MLP (256 units). Metric: R² on the
test inputs. Layer 0 = CLS embedding (constant by construction), layers 1..5 = after each block.
E6b: for family targets with linear R² >= 0.5 on the trained net, steer at the best layer by delta = +0.1 along
w/|w|^2 and compare the change in output probabilities with the OEIS-Bayes change from moving delta posterior mass into
the family, delta * (E[s | F, X] - E[s | not F, X]); inputs with 0.05 < P(F|X) < 0.95. Agreement = mean per-input
Pearson r between the two 100-dim change vectors; control = random direction of equal norm.
Outputs results/e6.json, results/e6_table.md, figs/e6_probes.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from oeispilot.env import DATA, ROOT
from oeispilot.model import NumberGameNetEnc, Sampler, predict, tokens_to_multihot, PAD, CLS
from oeispilot.phase2 import env_m

RES, FIG = ROOT / "results", ROOT / "figs"
dev = "cuda"
torch.manual_seed(0)


def family_matrix(S):
    nums = np.arange(1, 101)
    cols, names = [], []
    for k in range(2, 11):
        same = np.zeros(len(S), bool)
        for r in range(k):
            same |= ~(S & (nums % k != r)[None]).any(1)
        cols.append(same); names.append(f"res_{k}")
    pw = np.zeros(len(S), bool)
    for b in range(2, 11):
        P = np.isin(nums, [b ** j for j in range(8)])
        pw |= ~(S & ~P[None]).any(1)
    cols.append(pw); names.append("powers")
    lo = S.argmax(1); hi = 99 - S[:, ::-1].argmax(1)
    cols.append((hi - lo + 1) == S.sum(1)); names.append("interval")
    for d in range(10):
        cols.append(~(S & (nums % 10 != d)[None]).any(1)); names.append(f"lastdig_{d}")
    return np.stack(cols, 1).astype(np.float32), names


@torch.no_grad()
def bayes_targets(S_t, logw, G_t, X, chunk=500):
    n = X.sum(1)
    sizes = S_t.sum(1)
    out = {"pred": [], "fam": [], "entropy": [], "top1": [], "EF": [], "EnF": []}
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]; nn_ = n[i:i + chunk][:, None]
        inside = (x @ S_t.T) >= nn_ - 0.5
        ff = torch.lgamma(sizes[None] + 1) - torch.lgamma(torch.clamp(sizes[None] - nn_ + 1, min=1.0))
        pn = torch.where((sizes[None] == nn_) & (nn_ < 6), (7 - nn_) / 6, torch.full_like(ff, 1 / 6))
        lp = torch.where(inside, logw[None] + torch.log(pn) - ff, torch.full_like(ff, -float("inf")))
        post = torch.softmax(lp, 1)
        out["pred"].append(post @ S_t)
        fam = post @ G_t
        out["fam"].append(fam)
        out["entropy"].append(-(post * torch.log(post.clamp_min(1e-30))).sum(1))
        out["top1"].append(post.max(1).values)
        # conditional predictives for steering comparison (per family): E[s|F,X], E[s|notF,X]
        out["EF"].append(torch.einsum("bh,hf,hn->bfn", post, G_t, S_t) / fam.clamp_min(1e-12)[..., None])
        out["EnF"].append(torch.einsum("bh,hf,hn->bfn", post, 1 - G_t, S_t) / (1 - fam).clamp_min(1e-12)[..., None])
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def residuals(model, tokens, chunk=4096):
    """CLS residual after embedding (layer 0) and after each block -> (L+1, B, d)."""
    model.eval()
    outs = []
    for i in range(0, len(tokens), chunk):
        t = tokens[i:i + chunk]
        x = torch.cat([torch.full((len(t), 1), CLS, device=t.device, dtype=t.dtype), t], 1)
        pad = x == PAD
        h = model.emb(x)
        hs = [h[:, 0]]
        for layer in model.enc.layers:
            h = layer(h, src_key_padding_mask=pad)
            hs.append(h[:, 0])
        outs.append(torch.stack(hs))
    return torch.cat(outs, 1)


@torch.no_grad()
def forward_steer(model, tokens, layer, vec):
    x = torch.cat([torch.full((len(tokens), 1), CLS, device=tokens.device, dtype=tokens.dtype), tokens], 1)
    pad = x == PAD
    h = model.emb(x)
    if layer == 0:
        h[:, 0] += vec
    for i, lyr in enumerate(model.enc.layers):
        h = lyr(h, src_key_padding_mask=pad)
        if i + 1 == layer:
            h[:, 0] += vec
    return torch.sigmoid(model.head(model.norm(h[:, 0])).float())


def r2(pred, y):
    ss = ((y - pred) ** 2).sum(0); st = ((y - y.mean(0)) ** 2).sum(0)
    return torch.where(st > 1e-10, 1 - ss / st, torch.full_like(st, float("nan")))


def ridge_fit(Hf, Yf, Hv, Yv):
    best = None
    mu = Hf.mean(0); sd = Hf.std(0) + 1e-6
    A = (Hf - mu) / sd; Av = (Hv - mu) / sd
    A1 = torch.cat([A, torch.ones(len(A), 1, device=dev)], 1); Av1 = torch.cat([Av, torch.ones(len(Av), 1, device=dev)], 1)
    for lam in [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]:
        W = torch.linalg.solve(A1.T @ A1 + lam * torch.eye(A1.shape[1], device=dev), A1.T @ Yf)
        sc = torch.nanmean(r2(Av1 @ W, Yv)).item()
        if best is None or sc > best[0]:
            best = (sc, lam, W)
    W = best[2]
    return lambda H: torch.cat([(H - mu) / sd, torch.ones(len(H), 1, device=dev)], 1) @ W, W, mu, sd


def mlp_fit(Hf, Yf, steps=1500):
    mu = Hf.mean(0); sd = Hf.std(0) + 1e-6
    ym, ys = Yf.mean(0), Yf.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(Hf.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, Yf.shape[1])).to(dev)
    opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4)
    A = (Hf - mu) / sd; T = (Yf - ym) / ys
    for _ in range(steps):
        idx = torch.randint(0, len(A), (2048,), device=dev)
        loss = ((net(A[idx]) - T[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda H: net((H - mu) / sd).detach() * ys + ym


def main():
    best_enc = sys.argv[1] if len(sys.argv) > 1 else "magdigit"
    env = env_m(3)
    sp = np.load(DATA / "e5_split.npz")
    S_tr = env.S[np.sort(sp["train_order"])]
    S_ho = env.S[sp["heldout"]]
    G, gnames = family_matrix(S_tr)
    S_t = torch.as_tensor(S_tr, dtype=torch.float32, device=dev)
    G_t = torch.as_tensor(G, device=dev)
    logw = torch.full((len(S_tr),), -np.log(len(S_tr)), device=dev)
    g = torch.Generator(device=dev).manual_seed(2024)
    tok_fit, _, _ = Sampler(S_tr, np.ones(len(S_tr)), dev).sample(20000, g)
    tok_te, _, _ = Sampler(S_tr, np.ones(len(S_tr)), dev).sample(5000, g)
    tok_ho, _, _ = Sampler(S_ho, np.ones(len(S_ho)), dev).sample(5000, g)
    T = {k: bayes_targets(S_t, logw, G_t, tokens_to_multihot(t)) for k, t in [("fit", tok_fit), ("te", tok_te), ("ho", tok_ho)]}
    groups = {"predictive (100)": lambda d: d["pred"],
              **{gn: (lambda j: (lambda d: d["fam"][:, j:j + 1]))(j) for j, gn in enumerate(gnames)},
              "entropy": lambda d: d["entropy"][:, None], "top1": lambda d: d["top1"][:, None]}
    tstats = {gn: dict(mean=float(f(T["te"]).mean()), sd=float(f(T["te"]).std())) for gn, f in groups.items()}

    def load(name):
        m = NumberGameNetEnc(128, 5, 4, name.split("_f")[0] if name != "random" else "token").to(dev)
        if name != "random":
            m.load_state_dict(torch.load(ROOT / "runs" / "e5" / name / "model.pt", map_location=dev))
        return m.eval()
    models = {"token": "token_f1.0_s0", f"{best_enc}": f"{best_enc}_f1.0_s0", "random-init": "random",
              "shuffled": "token_f1.0_s0_shuffled"}
    # sanity: manual forward == model forward
    m0 = load("token_f1.0_s0")
    ref = predict(m0, tok_te[:256]); man = forward_steer(m0, tok_te[:256], 3, torch.zeros(128, device=dev))
    assert torch.allclose(ref, man, atol=1e-3), (ref - man).abs().max()

    res = {"targets": tstats, "probes": {}}
    for mname, path in models.items():
        if path != "random" and not (ROOT / "runs" / "e5" / path / "model.pt").exists():
            print("missing", path); continue
        m = load(path)
        R = {k: residuals(m, t) for k, t in [("fit", tok_fit), ("te", tok_te), ("ho", tok_ho)]}
        nf = int(0.75 * R["fit"].shape[1])
        res["probes"][mname] = {}
        for L in range(R["fit"].shape[0]):
            row = {}
            for gn, f in groups.items():
                Yf = f(T["fit"]); Yte = f(T["te"]); Yho = f(T["ho"])
                pr, W, mu, sd = ridge_fit(R["fit"][L][:nf], Yf[:nf], R["fit"][L][nf:], Yf[nf:])
                lin_te = torch.nanmean(r2(pr(R["te"][L]), Yte)).item()
                lin_ho = torch.nanmean(r2(pr(R["ho"][L]), Yho)).item()
                row[gn] = dict(linear_te=lin_te, linear_ho=lin_ho)
                if L in (0, 3, 5) or gn == "predictive (100)":
                    pm = mlp_fit(R["fit"][L], Yf)
                    row[gn]["mlp_te"] = torch.nanmean(r2(pm(R["te"][L]), Yte)).item()
            res["probes"][mname][L] = row
            print(mname, L, {k: round(v["linear_te"], 2) for k, v in row.items() if k in ("predictive (100)", "res_2", "res_3", "res_5", "powers", "interval", "lastdig_0", "entropy", "top1")}, flush=True)

    # E6b steering on the trained token net
    m = load("token_f1.0_s0")
    R = {k: residuals(m, t) for k, t in [("fit", tok_fit), ("te", tok_te)]}
    nf = int(0.75 * R["fit"].shape[1])
    steer = {}
    base = predict(m, tok_te)
    for j, gn in enumerate(gnames):
        lins = {L: res["probes"]["token"][L][gn]["linear_te"] for L in range(1, 6)}
        Lb = max(lins, key=lambda L: lins[L])
        if lins[Lb] < 0.5:
            continue
        Yf = T["fit"]["fam"][:, j:j + 1]
        pr, W, mu, sd = ridge_fit(R["fit"][Lb][:nf], Yf[:nf], R["fit"][Lb][nf:], Yf[nf:])
        w = (W[:-1, 0] / sd)                     # d(P_hat)/dh in raw residual units
        delta = 0.1
        vec = delta * w / (w @ w)
        PF = T["te"]["fam"][:, j]
        sel = (PF > 0.05) & (PF < 0.95)
        if sel.sum() < 30:
            continue
        dn = forward_steer(m, tok_te[sel], Lb, vec) - base[sel]
        db = delta * (T["te"]["EF"][sel, j] - T["te"]["EnF"][sel, j])
        rv = torch.randn_like(vec); rv = rv / rv.norm() * vec.norm()
        dr = forward_steer(m, tok_te[sel], Lb, rv) - base[sel]

        def rowcorr(a, b):
            a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
            return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)
        steer[gn] = dict(layer=Lb, probe_r2=lins[Lb], n_inputs=int(sel.sum()),
                         agreement=float(rowcorr(dn, db).mean()), control_random=float(rowcorr(dr, db).mean()),
                         mean_abs_change_net=float(dn.abs().mean()), mean_abs_change_bayes=float(db.abs().mean()))
        print("steer", gn, steer[gn], flush=True)
    res["steering"] = steer
    (RES / "e6.json").write_text(json.dumps(res, indent=1))

    # table + figure
    keys = ["predictive (100)", "res_2", "res_3", "res_5", "res_10", "powers", "interval", "lastdig_0", "lastdig_5", "entropy", "top1"]
    lines = ["| target | target sd | " + " | ".join(f"{m} best-layer lin R² (te / held-out sets)" for m in res["probes"]) + " | token MLP R² (layer 5) |",
             "|---|---|" + "---|" * len(res["probes"]) + "---|"]
    for k in keys:
        cells = []
        for mname, P in res["probes"].items():
            Lb = max(range(1, 6), key=lambda L: P[L][k]["linear_te"])
            cells.append(f"{P[Lb][k]['linear_te']:.2f} / {P[Lb][k]['linear_ho']:.2f} (L{Lb})")
        lines.append(f"| {k} | {tstats[k]['sd']:.3f} | " + " | ".join(cells) + f" | {res['probes']['token'][5][k].get('mlp_te', float('nan')):.2f} |")
    lines += ["", "| family | layer | probe R² | #inputs | steering agreement (r) | random-direction control | mean abs Δ net | mean abs Δ Bayes |", "|---|---|---|---|---|---|---|---|"]
    for k, v in steer.items():
        lines.append(f"| {k} | {v['layer']} | {v['probe_r2']:.2f} | {v['n_inputs']} | {v['agreement']:.3f} | {v['control_random']:.3f} | {v['mean_abs_change_net']:.4f} | {v['mean_abs_change_bayes']:.4f} |")
    (RES / "e6_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    fig, axes = plt.subplots(1, len(keys), figsize=(2.2 * len(keys), 2.6), sharey=True)
    for ax, k in zip(axes, keys):
        for mname, P in res["probes"].items():
            ax.plot(range(6), [P[L][k]["linear_te"] for L in range(6)], "o-", ms=3, label=mname)
        ax.set_title(k, fontsize=8); ax.set_xlabel("layer", fontsize=7); ax.set_ylim(-0.1, 1.0)
    axes[0].set_ylabel("linear probe R² (test)"); axes[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "e6_probes.png", dpi=110)


if __name__ == "__main__":
    main()
