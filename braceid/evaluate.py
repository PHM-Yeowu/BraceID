"""python -m braceid.evaluate [--ubc ubc-s0 ubc-s1 ubc-s2] [--lumo lumo-s0 lumo-s1 lumo-s2] [--out scores]

Damage probabilities and scores of the adapted generators on every set of tests for which all generators of a structure
have candidates (python -m braceid.sample). The candidates of the generators are pooled.

The damage probability p of a brace is the share of the candidates with d < 0.8, and that of a group of braces (a story
face of the frame, a level of the tower) the share in which at least one of its braces has d < 0.8. A removed brace with
p >= 0.5 is found, and an intact brace with p >= 0.5 is wrong. A test is exact when its n braces of highest probability
are its n removed braces, with ties broken at random (the expected share is counted). AP is the average precision over
all braces of all tests of a set. Written to results/<out>.json, and the probabilities to results/<out>.npz (<set>:
tests x braces, <set>/removed: the removed braces)."""
import argparse
import json
import os
import pickle
from math import comb

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from braceid import config, frames, real

THR = 0.8
SETS = {"ubc": ("ubc", "ubc-mirror"), "lumo": ("lumo-one", "lumo-three", "lumo-six", "lumo-cases", "lumo-healthy")}


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def exact(p, y):
    # probability that a random order of the ties puts the n removed braces first
    lo, hi = p[y].min(), p[~y].max()
    if lo != hi:
        return float(lo > hi)
    return 1.0 / comb(int((p == lo).sum()), int((p[y] == lo).sum()))


def counts(p, y):
    return dict(found=int((p[y] >= 0.5).sum()), removed=int(y.sum()), wrong=int((p[~y] >= 0.5).sum()),
                intact=int((~y).sum()))


def groups(structure, frame, braces):
    level = np.array([frames.story_of(frame, e) for e in braces])
    if structure == "lumo":
        return level
    face = np.unique([frame["members"][e]["face"] for e in braces], return_inverse=True)[1]
    return 10 * level + face


def grouped(damaged, group):
    # damage of the groups from the damage of the braces, the last axis
    return np.stack([damaged[..., group == g].any(-1) for g in np.unique(group)], -1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ubc", nargs="+", default=["ubc-s0", "ubc-s1", "ubc-s2"])
    ap.add_argument("--lumo", nargs="+", default=["lumo-s0", "lumo-s1", "lumo-s2"])
    ap.add_argument("--out", default="scores")
    args = ap.parse_args()
    res, arrays = {}, {}
    for structure, names in (("ubc", args.ubc), ("lumo", args.lumo)):
        todo = [t for t in SETS[structure]
                if all(os.path.exists(f"{config.RESULTS}/{name}/{t}.pkl") for name in names)]
        if not todo:
            continue
        fr = real.ubc_frame() if structure == "ubc" else real.lumo_frame()[0]
        braces = np.array([e for e, m in enumerate(fr["members"]) if m["type"] == "brace"])
        group = groups(structure, fr, braces)
        for test in todo:
            T = load(f"{config.DERIVED}/tests/{test}.pkl")
            draws = [load(f"{config.RESULTS}/{name}/{test}.pkl") for name in names]
            keep = [k for k, t in enumerate(T) if t.get("config", 0) <= 6]      # not configuration 7, without braces
            damaged = [frames.from_bin(np.concatenate([d[k] for d in draws]))[0][:, braces] < THR for k in keep]
            p = arrays[test] = np.array([d.mean(0) for d in damaged])
            y = arrays[f"{test}/removed"] = np.array([np.isin(braces, T[k]["removed"]) for k in keep])
            q, z = np.array([grouped(d, group).mean(0) for d in damaged]), grouped(y, group)
            r = res[test] = dict(tests=len(p), **counts(p, y), groups=counts(q, z))
            line = "{}: {} tests, found {}/{}, wrong {}/{}".format(
                test, r["tests"], r["found"], r["removed"], r["wrong"], r["intact"])
            if y.any():
                r.update(exact=float(sum(exact(a, b) for a, b in zip(p, y))),
                         auroc=float(roc_auc_score(y.ravel(), p.ravel())),
                         ap=float(average_precision_score(y.ravel(), p.ravel())))
                line += ", exact {:.1f}, AUROC {:.3f}, AP {:.3f}; {} found {}/{}, wrong {}/{}".format(
                    r["exact"], r["auroc"], r["ap"], "story faces" if structure == "ubc" else "levels",
                    *r["groups"].values())
            print(line, flush=True)
    with open(f"{config.RESULTS}/{args.out}.json", "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(f"{config.RESULTS}/{args.out}.npz", **arrays)
