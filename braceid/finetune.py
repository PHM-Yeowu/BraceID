"""python -m braceid.finetune --structure ubc --seed 0 [--accum 2]

Fine-tuning of the pretrained model (config.FINETUNE) on simulations of one monitored structure (python -m
braceid.simulate finetuning): batches of 16 drawn without replacement from the training part, learning rates 1e-4
(LoRA), 3e-4 (new layers) and 1e-3 (skip connection), a warm-up of 50 steps and a cosine decay. The loss is
-ln p(d) - w_c ln p(c | d), and in half of the samples the change in the modes is masked in all tokens except in the
damage indicators (braceid.model.GenerativeModel.masked). The first tenth of the samples is used for validation; every
250 steps its loss is computed in the same way, and the weights of the lowest go to
results/<structure>-s<seed>/weights.pt. --accum splits a batch into micro-batches, the same update in less memory (the
paper used 2 for the frame and 4 for the tower)."""
import argparse
import json
import math
import os
import pickle
import time

import numpy as np
import torch

from braceid import config
from braceid.indicators import N_IND
from braceid.model import build, fill, param_groups, trained
from braceid.train import step, val_nll

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--structure", required=True, help="ubc or lumo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=config.FINETUNE["n"], help="the first n samples")
    ap.add_argument("--steps", type=int, default=config.FINETUNE["steps"])
    ap.add_argument("--every", type=int, default=config.FINETUNE["every"])
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--name", default=None, help="results/<name> (default <structure>-s<seed>)")
    args = ap.parse_args()
    cfg = config.FINETUNE
    with open(f"{config.DERIVED}/finetuning/{args.structure}.pkl", "rb") as f:
        feats = pickle.load(f)[:args.n]
    hold = len(feats) // 10
    train, val = feats[hold:], feats[:hold]
    out = f"{config.RESULTS}/{args.name or f'{args.structure}-s{args.seed}'}"
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)
    model = fill(build(N_IND).cuda(), f"{config.RESULTS}/{cfg['init']}/weights.pt")
    groups = param_groups(model, cfg["lr_lora"], cfg["lr_other"], cfg["lr_skip"])
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg["warm"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    rng = np.random.default_rng(args.seed)
    loss_args = dict(w=cfg["w_c"], p_mask=cfg["p_mask"])
    best, best_step, t0 = val_nll(model, val, **loss_args), 0, time.time()
    log = [{"step": 0, "val": best}]
    print("{} step 0 validation loss {:.5f}".format(out, best), flush=True)
    torch.save(trained(model), f"{out}/weights.pt")
    for k in range(1, args.steps + 1):
        fb = [train[j] for j in rng.choice(len(train), cfg["batch"], replace=False)]
        loss = step(model, opt, sched, fb, args.accum, cfg["eps"], **loss_args)
        if k % args.every == 0 or k == args.steps:
            v = val_nll(model, val, **loss_args)
            log.append({"step": k, "loss": loss, "val": v, "sec": time.time() - t0})
            print("{} step {}/{} loss {:.5f} validation loss {:.5f} ({:.0f}s)".format(
                out, k, args.steps, loss, v, time.time() - t0), flush=True)
            if v < best:
                best, best_step = v, k
                torch.save(trained(model), f"{out}/weights.pt")
    with open(f"{out}/train.json", "w") as f:
        json.dump({"cfg": cfg, "args": vars(args), "n_train": len(train), "best": best, "best_step": best_step,
                   "log": log}, f, indent=0)
