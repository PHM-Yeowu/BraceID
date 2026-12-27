"""python -m braceid.sample --name lumo-s0 --tests lumo-one lumo-three [--seeds 0] [--K 64] [--batch 64]

Samples of the damage scenario for the tests of a structure (the sets of braceid.real): K samples per test in batches of
`batch` sequences, the copies of a test in one batch, for every seed of --seeds. Writes results/<name>/<set>.pkl, one
array of member bins (samples, members) per test; frames.from_bin turns the bins into the pairs (d, c). The samples
depend on the seeds, the batches, the GPU and the number of BLAS threads. scripts/test.sh uses the settings of the
paper: five seeds for the frame and one for the tower."""
import argparse
import os
import pickle
import warnings

import numpy as np
import torch

from braceid import config, features
from braceid.model import load


def draw(model, feats, K, batch):
    out = []
    per = max(1, batch // K)
    for i in range(0, len(feats), per):
        fb = feats[i:i + per]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bins = model.sample([f for f in fb for _ in range(K)])
        out += [np.stack(bins[j * K:(j + 1) * K]).astype(np.int16) for j in range(len(fb))]
    return out


def tokens(name):
    with open(f"{config.DERIVED}/tests/{name}.pkl", "rb") as f:
        T = pickle.load(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [features.featurize(t) for t in T]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="the fine-tuned model, results/<name>/weights.pt")
    ap.add_argument("--tests", nargs="+", required=True, help="sets of tests, DERIVED/tests/<set>.pkl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    model = load(f"{config.RESULTS}/{args.name}/weights.pt")
    for name in args.tests:
        feats, draws = tokens(name), []
        for seed in args.seeds:
            torch.manual_seed(seed)
            draws.append(draw(model, feats, args.K, args.batch))
        out = [np.concatenate(d) for d in zip(*draws)]
        path = f"{config.RESULTS}/{args.name}/{name}.pkl"
        with open(path + ".tmp", "wb") as f:
            pickle.dump(out, f, protocol=5)
        os.replace(path + ".tmp", path)
        print("{}: {} tests, {} samples each".format(path, len(out), len(out[0])), flush=True)
