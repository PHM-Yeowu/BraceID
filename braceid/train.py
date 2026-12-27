"""python -m braceid.train --name parent-e1 [--n 3000000]

One epoch of the pretraining on the population (config.PRETRAIN): teacher forcing on the (d, c) token of every member
with a fraction eps of the previous tokens moved to a neighboring bin, batches of 32 in four micro-batches of similar
length. The shards are read sixteen at a time, in an order and with a shuffle drawn from the seed, so a stopped run
resumes from results/<name>/resume.pt. Six times per epoch the NLL of the first 1,000 validation samples is computed,
and the weights of the lowest go to results/<name>/weights.pt."""
import argparse
import glob
import json
import math
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

from braceid import config, frames
from braceid.model import build, fill, param_groups, trained


def nll(logits, target, w=1.0):
    """-ln p(d) - w ln p(c | d) of the bins (d, c) of every member; w = 1: the cross-entropy of the tokens."""
    lp = F.log_softmax(logits.float(), -1).view(-1, frames.N_D, frames.N_C)
    pd = torch.logsumexp(lp, -1)
    n, i, j = torch.arange(len(target), device=target.device), target // frames.N_C, target % frames.N_C
    return -pd[n, i] + w * (pd[n, i] - lp[n, i, j])


def val_nll(model, feats, batch=32, w=1.0, p_mask=0.0):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(feats), batch):
            fb = feats[i:i + batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.logits(fb, p_mask=p_mask)
            out += [float(nll(lg, torch.as_tensor(f["target"][f["order"]], device=lg.device), w).mean())
                    for f, lg in zip(fb, logits)]
    model.train()
    return float(np.mean(out))


def step(model, opt, sched, fb, accum, eps, w=1.0, p_mask=0.0):
    """One update on the batch fb, in `accum` micro-batches: the loss summed over all members of the batch and divided
    by their number (the same update in less memory)."""
    total = sum(len(f["order"]) for f in fb)
    opt.zero_grad(set_to_none=True)
    loss = 0.0
    m = math.ceil(len(fb) / accum)
    for k in range(0, len(fb), m):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.logits(fb[k:k + m], eps, p_mask)
        tgt = torch.cat([torch.as_tensor(f["target"][f["order"]]) for f in fb[k:k + m]]).cuda()
        part = nll(torch.cat(logits), tgt, w).sum() / total
        part.backward()
        loss += part.item()
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
    opt.step()
    sched.step()
    return loss


def shards(split):
    return sorted(int(os.path.basename(p)[:-4]) for p in glob.glob(f"{config.DERIVED}/population/{split}/*.pkl"))


def stream(ks, batch, seed, start=(0, 0), group=16):
    """Batches of one epoch over the training shards ks, read `group` at a time. The shard order and the shuffle inside
    each group are drawn from (seed, 0) and (seed, 0, group), and every batch comes with its position (group, batch)."""
    ks = np.random.default_rng([seed, 0]).permutation(ks)
    for g in range(start[0], math.ceil(len(ks) / group)):
        part = []
        for k in ks[g * group:(g + 1) * group]:
            with open(f"{config.DERIVED}/population/train/{k:05d}.pkl", "rb") as f:
                part += pickle.load(f)
        perm = np.random.default_rng([seed, 0, g]).permutation(len(part))
        for i in range(start[1] if g == start[0] else 0, math.ceil(len(part) / batch)):
            yield (g, i + 1), [part[j] for j in perm[i * batch:(i + 1) * batch]]


def pretrain(name, n=None):
    cfg = config.PRETRAIN[name]
    out = f"{config.RESULTS}/{name}"
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    ks = shards("train")
    ks = ks[:math.ceil(n / 1000)] if n else ks
    val = []
    for k in shards("val"):
        with open(f"{config.DERIVED}/population/val/{k:05d}.pkl", "rb") as f:
            val += pickle.load(f)
    val = val[:cfg["n_val"]]
    model = build().cuda()
    if cfg["init"]:
        fill(model, f"{config.RESULTS}/{cfg['init']}/weights.pt")
    opt = torch.optim.AdamW(param_groups(model, cfg["lr_lora"], cfg["lr_other"]), betas=(0.9, 0.95), weight_decay=0.0)
    steps = math.ceil(1000 * len(ks) / cfg["batch"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg["warm"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    every = max(1, steps // cfg["checks"])
    k, best, start, log, t0 = 0, float("inf"), (0, 0), [], time.time()
    if os.path.exists(f"{out}/resume.pt"):                  # resume a stopped run
        r = torch.load(f"{out}/resume.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(r["model"], strict=False)
        opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"])
        k, best, start, log = r["step"], r["best"], tuple(r["pos"]), r["log"]

    def check(pos):
        nonlocal best
        v = val_nll(model, val)
        log.append({"step": k, "val": v, "sec": time.time() - t0})
        print("{} step {}/{} val NLL {:.4f}".format(name, k, steps, v), flush=True)
        if v < best:
            best = v
            torch.save(trained(model), f"{out}/weights.pt")
        torch.save({"model": trained(model), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": k,
                    "best": best, "pos": list(pos or (0, 0)), "log": log}, f"{out}/resume.pt")

    model.train()
    for pos, fb in stream(ks, cfg["batch"], cfg["seed"], start):
        # micro-batches of similar length (less padding); the update is the same
        fb = sorted(fb, key=lambda f: 2 * len(f["mem"]) + len(f["shapes"]))
        loss = step(model, opt, sched, fb, cfg["accum"], cfg["eps"])
        k += 1
        if k % 50 == 0:
            log.append({"step": k, "loss": loss, "sec": time.time() - t0})
            print("{} step {}/{} loss {:.4f} ({:.0f}s)".format(name, k, steps, loss, time.time() - t0), flush=True)
        if k % every == 0 or k == steps:
            check(pos)
    if k % every and k < steps:                             # a shard can hold fewer than 1,000 samples
        check(None)
    with open(f"{out}/train.json", "w") as f:
        json.dump({"cfg": cfg, "shards": len(ks), "steps": k, "best": best, "log": log}, f, indent=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="parent-e1 or parent-e2")
    ap.add_argument("--n", type=int, default=None, help="the first n training samples only (a quick test)")
    args = ap.parse_args()
    pretrain(args.name, args.n)
