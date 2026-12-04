"""Step 4: train a NumberGameNet on samples from an OEIS weighting.

usage: python scripts/step4_train.py --scheme per_set --size M [--holdout_pow2] [--steps 40000]
Writes runs/<name>/{config.json, metrics.jsonl, model.pt, final.json, preds.npz}
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from oeispilot.bayes import oeis_prior_from, predictive
from oeispilot.env import DATA, ROOT, load_env
from oeispilot.human import load_set_a, load_set_b
from oeispilot.model import (SIZES, NumberGameNet, Sampler, bce, n_params, predict,
                             tokens_from_examples, tokens_to_multihot)

def get_prior(scheme, holdout_pow2=False):
    return oeis_prior_from(load_env("complete"), scheme, holdout_pow2)


def heldout_batch(prior, tag, device, n=20000, seed=12345):
    """Fixed in-distribution held-out batch with exact OEIS-Bayes predictions (cached)."""
    path = DATA / f"heldout_{tag}.pt"
    if path.exists():
        return torch.load(path, map_location=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    tok, y, idx = Sampler(prior.S, prior.w, device).sample(n, gen)
    X = tokens_to_multihot(tok)
    pb_train = torch.as_tensor(predictive(prior, X, likelihood="train", device=device), device=device)
    pb_strong = torch.as_tensor(predictive(prior, X, likelihood="strong", device=device), device=device)
    d = dict(tokens=tok, y=y, set_idx=idx, bayes_train=pb_train, bayes_strong=pb_strong)
    torch.save(d, path)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="per_set")
    ap.add_argument("--size", default="M", choices=list(SIZES))
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout_pow2", action="store_true")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--max_minutes", type=float, default=55)
    ap.add_argument("--name", default=None)
    ap.add_argument("--prep_only", action="store_true", help="only build the held-out cache")
    args = ap.parse_args()
    tag = args.scheme + ("_nopow2" if args.holdout_pow2 else "")
    name = args.name or f"{tag}_{args.size}_s{args.seed}"
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    prior, removed = get_prior(args.scheme, args.holdout_pow2)
    H = heldout_batch(prior, tag, dev)
    floor = bce(H["bayes_train"], H["y"])
    if args.prep_only:
        print(f"{tag}: cached, bayes floor {floor:.5f}"); return

    d, L, h = SIZES[args.size]
    model = NumberGameNet(d, L, h).to(dev)
    cfg = dict(vars(args), name=name, n_params=n_params(model), d_model=d, layers=L, heads=h,
               n_sets=int(len(prior.S)), bayes_floor_bce=floor, removed_sets=removed,
               host=__import__("socket").gethostname())
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps({k: v for k, v in cfg.items() if k != "removed_sets"}), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    sampler = Sampler(prior.S, prior.w, dev)
    log = open(out / "metrics.jsonl", "w")
    t0, run_loss = time.time(), 0.0

    def evaluate(step):
        p = predict(model, H["tokens"])
        r = dict(step=step, time_min=(time.time() - t0) / 60, train_loss=run_loss,
                 heldout_bce=bce(p, H["y"]), bayes_floor=floor,
                 mad_vs_bayes_train=(p - H["bayes_train"]).abs().mean().item(),
                 mad_vs_bayes_strong=(p - H["bayes_strong"]).abs().mean().item())
        log.write(json.dumps(r) + "\n"); log.flush()
        print(json.dumps(r), flush=True)
        model.train()
        return r

    step = 0
    model.train()
    for step in range(1, args.steps + 1):
        tok, y, _ = sampler.sample(args.batch, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tok)
        loss = F.binary_cross_entropy_with_logits(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run_loss = 0.98 * run_loss + 0.02 * loss.item() if step > 1 else loss.item()
        if step % args.eval_every == 0:
            evaluate(step)
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time budget reached", flush=True)
            break
    final = evaluate(step)
    final.update(steps_done=step, wall_min=(time.time() - t0) / 60)
    torch.save(model.state_dict(), out / "model.pt")

    # human example sets
    A, B = load_set_a(), load_set_b()
    pa = predict(model, tokens_from_examples([x["examples"] for x in A], dev)).cpu().numpy()
    pb = predict(model, tokens_from_examples([x["examples"] for x in B], dev)).cpu().numpy()
    extra = {"pow2_test": [16, 8, 2, 64]}
    pe = predict(model, tokens_from_examples(list(extra.values()), dev)).cpu().numpy()
    np.savez(out / "preds.npz", A=pa, B=pb, pow2_test=pe[0])
    (out / "final.json").write_text(json.dumps(final, indent=1))


if __name__ == "__main__":
    main()
