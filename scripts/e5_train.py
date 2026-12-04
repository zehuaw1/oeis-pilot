"""E5: input representation x data regime, with a strict family holdout and a 90/10 set split.

--prep builds data/e5_split.npz once (seed 0):
  * 90/10 split of the m* catalog's distinct sets into train / held-out sets.
  * Families held out: powers of 2 {1,2,4,..,64}, multiples of 7, squares, numbers ending in 3. Every set (train or
    held-out) with Jaccard >= 0.5 to any family set is removed.
  * Nested data regimes: a random order of the remaining train sets; frac f uses the first ceil(f * n) sets.
Training: per_set weighting (uniform over the regime's sets), phase-1 sampler, 1M-param model (d=128, L=5),
  100k steps x 2048, AdamW 1e-3, cosine. Output head = 100 learned rows for all encodings.
Evaluation (written to runs/e5/<name>/final.json + preds.npz):
  * in-distribution held-out batch: BCE vs Bayes floor (exact train-lik Bayes over the regime's sets), MAD.
  * held-out-SET batch (examples from the 10% held-out sets): BCE vs truth for network and for Bayes(regime sets);
    Bayes undefined -> excluded from the Bayes BCE, count reported.
  * held-out families: 200 draws of 3 examples per family; AUC of membership among non-example numbers, for the
    network, Bayes(regime sets) and Bayes(full catalog).
  * predictions on the 255 human example sets.
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from oeispilot.bayes import Prior, classic_concepts, predictive
from oeispilot.env import DATA, ROOT
from oeispilot.evalh import human_b
from oeispilot.model import (NumberGameNetEnc, Sampler, bce, n_params, predict, tokens_from_examples,
                             tokens_to_multihot)
from oeispilot.phase2 import env_m

FAMILIES = ["pow_2", "mult_7", "squares", "ends_3"]
FRACS = [0.01, 0.1, 1.0]
SPLIT = DATA / "e5_split.npz"


def family_sets():
    c = classic_concepts()
    return {f: c[f] for f in FAMILIES}


def prep():
    env = env_m(3)
    S = env.S
    D = len(S)
    rng = np.random.default_rng(0)
    perm = rng.permutation(D)
    n_test = D // 10
    held, train = np.sort(perm[:n_test]), perm[n_test:]
    fam = family_sets()
    inter = np.stack([(S & f).sum(1) for f in fam.values()], 1)
    union = np.stack([(S | f).sum(1) for f in fam.values()], 1)
    jac = (inter / union).max(1)
    drop = jac >= 0.5
    train_kept = train[~drop[train]]          # random order preserved -> nested regimes
    held_kept = held[~drop[held]]
    np.savez(SPLIT, train_order=train_kept, heldout=held_kept, family_dropped=np.flatnonzero(drop))
    info = dict(n_sets=D, n_train_before=len(train), n_heldout_before=len(held), n_family_dropped=int(drop.sum()),
                n_family_dropped_train=int(drop[train].sum()), n_family_dropped_heldout=int(drop[held].sum()),
                n_train=len(train_kept), n_heldout=len(held_kept),
                regime_sizes={str(f): int(math.ceil(f * len(train_kept))) for f in FRACS})
    (ROOT / "results" / "e5_split.json").write_text(json.dumps(info, indent=1))
    print(info)


def auc(scores, labels):
    r = rankdata(scores)
    npos = labels.sum(); nneg = len(labels) - npos
    return float((r[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--enc", default="token")
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=55)
    ap.add_argument("--shuffle", action="store_true", help="E6 control: targets from a random other example's set")
    args = ap.parse_args()
    if args.prep:
        prep(); return
    dev = "cuda"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    name = f"{args.enc}_f{args.frac}_s{args.seed}" + ("_shuffled" if args.shuffle else "")
    out = ROOT / "runs" / "e5" / name
    out.mkdir(parents=True, exist_ok=True)
    env = env_m(3)
    sp = np.load(SPLIT)
    order = sp["train_order"]
    idx = np.sort(order[: int(math.ceil(args.frac * len(order)))])
    S = env.S[idx]
    prior = Prior(S, np.ones(len(S)) / len(S), f"regime{args.frac}")
    S_held = env.S[sp["heldout"]]
    model = NumberGameNetEnc(128, 5, 4, args.enc).to(dev)
    cfg = dict(vars(args), name=name, n_params=n_params(model), n_train_sets=len(S), host=__import__("socket").gethostname())
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg), flush=True)

    # fixed eval batches
    g = torch.Generator(device=dev).manual_seed(12345)
    tok_in, y_in, _ = Sampler(S, np.ones(len(S)), dev).sample(10000, g)
    bay_in = torch.as_tensor(predictive(prior, tokens_to_multihot(tok_in), likelihood="train", device=dev), device=dev)
    tok_ho, y_ho, _ = Sampler(S_held, np.ones(len(S_held)), dev).sample(10000, g)
    bay_ho = torch.as_tensor(predictive(prior, tokens_to_multihot(tok_ho), likelihood="train", device=dev), device=dev)
    floor = bce(bay_in, y_in)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 1000) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    sampler = Sampler(S, np.ones(len(S)), dev)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    log = open(out / "metrics.jsonl", "w")
    t0 = time.time()
    model.train()
    step = 0
    for step in range(1, args.steps + 1):
        tok, y, _ = sampler.sample(args.batch, gen)
        if args.shuffle:
            y = y[torch.randperm(len(y), device=dev, generator=gen)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tok)
        loss = F.binary_cross_entropy_with_logits(logits.float(), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 5000 == 0:
            p = predict(model, tok_in)
            r = dict(step=step, min=(time.time() - t0) / 60, train_loss=loss.item(), in_bce=bce(p, y_in), floor=floor,
                     heldout_set_bce=bce(predict(model, tok_ho), y_ho))
            log.write(json.dumps(r) + "\n"); log.flush(); print(json.dumps(r), flush=True)
            model.train()
        if (time.time() - t0) / 60 > args.max_minutes:
            break

    # final evaluation
    p_in = predict(model, tok_in); p_ho = predict(model, tok_ho)
    ok = ~torch.isnan(bay_ho).any(1)
    fin = dict(steps=step, wall_min=(time.time() - t0) / 60, n_params=cfg["n_params"], n_train_sets=len(S),
               in_bce=bce(p_in, y_in), in_floor=floor, in_mad_vs_bayes=(p_in - bay_in).abs().mean().item(),
               ho_bce_net=bce(p_ho, y_ho), ho_bce_net_on_bayes_defined=bce(p_ho[ok], y_ho[ok]),
               ho_bce_bayes_on_defined=bce(bay_ho[ok], y_ho[ok]), ho_bayes_undefined_frac=float((~ok).float().mean()),
               ho_mad_vs_bayes_on_defined=(p_ho[ok] - bay_ho[ok]).abs().mean().item())
    # held-out families
    full = Prior(env.S, np.ones(len(env.S)) / len(env.S))
    rng = np.random.default_rng(7)
    fam_res = {}
    for fname, fm in family_sets().items():
        members = np.flatnonzero(fm) + 1
        exs = [sorted(rng.choice(members, 3, replace=False).tolist()) for _ in range(200)]
        pn = predict(model, tokens_from_examples(exs, dev)).cpu().numpy()
        from oeispilot.bayes import examples_to_multihot
        Xh = examples_to_multihot(exs)
        pb = predictive(prior, Xh, likelihood="train", device=dev)
        pf = predictive(full, Xh, likelihood="train", device=dev)
        a = {"net": [], "bayes_regime": [], "bayes_full": []}
        und = 0
        for i, ex in enumerate(exs):
            keep = np.ones(100, bool); keep[np.array(ex) - 1] = False
            lab = fm[keep]
            a["net"].append(auc(pn[i][keep], lab))
            if np.isnan(pb[i]).any():
                und += 1; a["bayes_regime"].append(0.5)
            else:
                a["bayes_regime"].append(auc(pb[i][keep] + 1e-12 * rng.random(keep.sum()), lab))
            a["bayes_full"].append(auc(pf[i][keep], lab))
        fam_res[fname] = {k: float(np.mean(v)) for k, v in a.items()}
        fam_res[fname]["bayes_regime_undefined"] = und
    fin["families"] = fam_res
    fin["family_auc_mean"] = {k: float(np.mean([fam_res[f][k] for f in FAMILIES])) for k in ["net", "bayes_regime", "bayes_full"]}
    B, _, _ = human_b()
    pB = predict(model, tokens_from_examples([d["examples"] for d in B], dev)).cpu().numpy()
    pB_bayes = predictive(prior, __import__("oeispilot.bayes", fromlist=["x"]).examples_to_multihot([d["examples"] for d in B]), likelihood="strong", device=dev)
    np.savez(out / "preds.npz", B=pB, B_bayes_regime=pB_bayes)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "final.json").write_text(json.dumps(fin, indent=1))
    print(json.dumps(fin, indent=1))


if __name__ == "__main__":
    main()
