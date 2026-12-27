"""Training samples: a nominal model, the identified modes of a healthy and a current record of the actual structure,
and the pair (d, c) of every member, its stiffness ratio and its stiffness correction factor.

The healthy record is taken on the actual structure (stiffness correction factors c, actual masses and floors), the
current record on the actual structure with the stiffness ratios d. Both use the same sensors and excitation kind with
independent records. Sample i is drawn from the stream np.random.default_rng([offset + i, 11]); a failed draw is drawn
again from the same stream, and the samples that fail five times are left out.

  population  frames of the pretraining population (lab and building frames, everything drawn)
  finetuning  the nominal model and sensors of a monitored structure with random modeling and sensor errors: the
              modeling errors of frames.widen, environmental variability, sensor errors of a size drawn per record,
              ambient forces of a wider range of colors, intermittent disturbances, harmonic components screened by the
              kurtosis test as in the measured ambient records, the two sets of modes of modal_id.kept, and one to three
              braces removed in 40 % of the samples

  python -m braceid.simulate population --split train [--n 3000000] [--procs 12]
  python -m braceid.simulate finetuning --structure ubc [--n 30000] [--procs 12]

Writes the tokens (braceid.features) to DERIVED/population/<split>/<shard>.pkl (1,000 samples per shard) or to
DERIVED/finetuning/<structure>.pkl."""
import argparse
import os
import pickle
import time
import warnings
from functools import partial
from multiprocessing import Pool

import numpy as np

from braceid import config, features, fem, frames, modal_id, real
from braceid.fem import NDF

EXCITATIONS = ("hammer", "shaker", "ambient")
OFFSETS = {"train": 1_000_000_000, "val": 1_100_000_000, "ubc": 2_000_000_000, "lumo": 2_700_000_000}
EOV, LOSS = 0.05, 0.4                                    # environmental variability, fraction with removed braces


def sensors(rng, frame):
    """Sensor layout of a population frame: as in the UBC test (one direction at the middle of two opposite faces, the
    other at the floor center) for 60 % of the lab frames, else biaxial sensors at corners or faces of some floors."""
    stories = max(frame["story_of_node"].values())
    if frame.get("family") == "lab" and rng.random() < 0.6:
        levels = range(1, stories + 1) if rng.random() < 0.7 else sorted(
            rng.choice(np.arange(1, stories + 1), size=int(rng.integers(1, stories + 1)), replace=False))
        layout, d = "faces", int(rng.integers(2))
    else:
        kind = rng.choice(["all", "half", "random"], p=[0.4, 0.3, 0.3])
        if kind == "all":
            levels = np.arange(1, stories + 1)
        elif kind == "half":
            levels = np.arange(stories, 0, -2)[::-1]
        else:
            levels = np.sort(rng.choice(np.arange(1, stories + 1), size=int(rng.integers(1, stories + 1)),
                                        replace=False))
        layout = rng.choice(["corners", "faces"], p=[0.6, 0.4])
        both, d = rng.random() < 0.7, int(rng.integers(2))
    nodes, dirs = [], []
    for k in levels:
        fl = [int(n) for n, s in frame["story_of_node"].items() if s == k]
        xy = frame["nodes"][fl][:, :2]
        if layout == "corners":
            for n in [fl[int(np.argmin(xy.sum(1)))]] + ([fl[int(np.argmax(xy.sum(1)))]] if both else []):
                nodes += [n, n]
                dirs += [0, 1]
            continue
        lo, hi, mid = xy.min(0), xy.max(0), xy.mean(0)
        for edge in (lo[1 - d], hi[1 - d]):
            on = np.flatnonzero(np.abs(xy[:, 1 - d] - edge) < 1e-6)
            nodes.append(fl[on[np.argmin(np.abs(xy[on, d] - mid[d]))]])
            dirs.append(d)
        nodes.append(fl[int(np.argmin(((xy - mid) ** 2).sum(1)))])
        dirs.append(1 - d)
    nodes, dirs = np.array(nodes), np.array(dirs)
    return nodes, dirs, NDF * nodes + dirs


def sensor_errors(rng, n):
    # direction within 3 degrees, plan position within 5 cm, sensitivity within 5 %, times a size u of the record
    u = rng.uniform(0.0, 1.0)
    rot, off, gain = np.deg2rad(rng.uniform(-3, 3, n)), rng.uniform(-0.05, 0.05, (n, 2)), rng.uniform(0.95, 1.05, n)
    return u * rot, u * off, 1.0 + u * (gain - 1.0)


def measure(rng, frame, theta, zeta0, sens, kind, band, finetune=False, sens_err=None):
    """Identified modes of one test of the actual structure under one excitation kind: the CSD of its modes, a Welch
    draw with sensor noise, and the FDD. With finetune, the sensor errors (drawn here or given by sens_err), the
    intermittent disturbances, the screening of the harmonic components, the second mode at a peak of two closely spaced
    modes, and the two sets of modal_id.kept (low, high)."""
    nodes, dirs, dof = sens
    K, M = fem.assemble(frame, theta)
    free = fem.free_dofs(frame, K)
    lam, phi = fem.modes(K, M, free, min(len(free), 60))
    freqs = np.sqrt(np.maximum(lam, 1e-12)) / (2 * np.pi)
    zetas = zeta0 * rng.uniform(0.7, 1.4, len(freqs))
    pos = -np.ones(K.shape[0], dtype=int)
    pos[free] = np.arange(len(free))
    phi_s = phi[pos[dof]]
    if finetune:
        # each sensor turned in plan, moved in plan (with the rotation of the joint about the vertical axis) and scaled
        get = lambda q: phi[pos[q]] if pos[q] >= 0 else np.zeros(phi.shape[1])
        rot, off, gain = sensor_errors(rng, len(dof)) if sens_err is None else sens_err
        rows = []
        for c, (n, d) in enumerate(zip(nodes, dirs)):
            ux = get(NDF * n) - get(NDF * n + 5) * off[c, 1]
            uy = get(NDF * n + 1) + get(NDF * n + 5) * off[c, 0]
            u, v = (ux, uy) if d == 0 else (uy, -ux)
            rows.append(gain[c] * (np.cos(rot[c]) * u + np.sin(rot[c]) * v))
        phi_s = np.array(rows)
    story = np.array([frame["story_of_node"][str(n)] for n in range(len(frame["nodes"]))])
    floors = np.flatnonzero(story > 0)
    fmin, fmax = band
    # slender towers: a finer grid (a 10 min record), wind along the height and less machinery
    tower = frame.get("family") == "tower2"
    df = max(fmax / (8000 if tower else 3000), fmin * rng.uniform(0.004, 0.02))
    f = np.arange(df, fmax * 1.05, df)
    if kind == "hammer":
        # impacts at one or two joints, one record in x and one in y; the modes of the two records are merged
        hit = rng.choice(floors, size=min(2, len(floors)), replace=False)
        spectra = []
        for c in (0, 1):
            b = phi[[pos[NDF * n + c] for n in hit]].T
            G = modal_id.modal_csd(f, freqs, zetas, phi_s, b, np.ones((len(f), b.shape[1])))
            n_d = int(np.exp(rng.uniform(np.log(16), np.log(96))))
            spectra.append(modal_id.welch_draw(G, n_d, rng.uniform(10.0, 40.0), rng))
        if finetune:
            lists = modal_id.kept([modal_id.peaks(f, G, fmin, fmax, close=True) for G in spectra])
            return [modal_id.as_measurement(m, nodes, dirs, dof) for m in lists]
        low = modal_id.union([modal_id.fdd(f, G, fmin, fmax) for G in spectra])[:modal_id.N_LOW]
        return modal_id.as_measurement(low, nodes, dirs, dof)
    if kind == "shaker":
        # one shaker at a roof joint, force at an angle in plan, band-limited random
        top = np.flatnonzero(story == story.max())
        n = rng.choice(top)
        a = rng.uniform(0, np.pi / 2)
        b = (np.cos(a) * phi[pos[NDF * n]] + np.sin(a) * phi[pos[NDF * n + 1]])[:, None]
        s_in = (f < fmax * rng.uniform(0.7, 1.05)).astype(float)[:, None]
    else:
        # ambient: independent random forces at all floor joints and a ground motion, coloured spectra
        idx = [pos[NDF * n + c] for n in floors for c in (0, 1)]
        w = rng.lognormal(0, 0.5, len(idx))
        Mf = M[np.ix_(free, free)]
        base = np.stack([phi.T @ Mf @ fem.influence(frame, free, c) for c in (0, 1)], 1)
        b = np.concatenate([phi[idx].T * w[None], base * rng.uniform(*((0.0, 0.3) if tower else (0.5, 3.0)))], 1)
        # the forces fall with f^-alpha above f0. Largest alpha: 5/3 of the wind spectrum of EN 1991-1-4 plus one for
        # each of its size reduction functions, of the height and of the width
        alpha, f0 = rng.uniform(0.0, 11.0 / 3.0 if finetune else 1.5), rng.uniform(0.5, 2.0) * fmin
        s_in = np.repeat(((1 + (f / f0) ** 2) ** (-alpha / 2))[:, None], b.shape[1], 1)
    G = modal_id.modal_csd(f, freqs, zetas, phi_s, b, s_in)
    tones = []
    if kind == "ambient" and rng.random() < (0.2 if tower else 0.5):
        # machinery harmonics: forced response to a sine at a random joint, about one bin wide
        level = np.median(np.real(np.einsum("fcc->f", G[(f >= fmin) & (f <= fmax)])))
        for _ in range(int(rng.integers(1, 4))):
            ft = rng.uniform(fmin, fmax)
            bt = phi[pos[NDF * rng.choice(floors) + int(rng.integers(2))]][:, None]
            Gt = modal_id.modal_csd(np.array([ft]), freqs, zetas, phi_s, bt, np.ones((1, 1)))[0]
            Gt *= 10 ** rng.uniform(0.0, 2.5) * level / max(np.real(np.trace(Gt)), 1e-300)
            w = np.clip(1 - np.abs(f - ft) / (2 * df), 0, None) ** 2
            # a sine with r times the power of a Gaussian response in its band (1.5 bins either side) has kurtosis
            # (1.5 r^2 + 6 r + 3) / (r + 1)^2, below 2 for r > 2 + 6^0.5: the screening finds it
            near = np.abs(f - ft) <= 1.5 * df
            tone = np.sum(w[near]) * np.real(np.trace(Gt))
            if finetune and tone > 4.449 * np.sum(np.real(np.einsum("fcc->f", G[near]))):
                tones.append(ft)
            G = G + w[:, None, None] * Gt[None]
    if kind == "ambient" and finetune and rng.random() < 0.5:
        # intermittent narrowband sources (machinery switched on and off, footsteps), 2-6 bins wide, not screened
        level = np.median(np.real(np.einsum("fcc->f", G[(f >= fmin) & (f <= fmax)])))
        for _ in range(int(rng.integers(1, 4))):
            fb, width = rng.uniform(fmin, fmax), rng.uniform(2.0, 6.0) * df
            bt = phi[pos[NDF * rng.choice(floors) + int(rng.integers(2))]][:, None]
            Gb = modal_id.modal_csd(np.array([fb]), freqs, zetas, phi_s, bt, np.ones((1, 1)))[0]
            Gb *= 10 ** rng.uniform(0.0, 2.0) * level / max(np.real(np.trace(Gb)), 1e-300)
            G = G + (np.clip(1 - np.abs(f - fb) / width, 0, None) ** 2)[:, None, None] * Gb[None]
    n_d = int(np.exp(rng.uniform(np.log(16), np.log(96))))
    G = modal_id.welch_draw(G, n_d, rng.uniform(10.0, 40.0), rng)
    if finetune:
        lists = modal_id.kept([modal_id.peaks(f, G, fmin, fmax, exclude=tones, close=True)])
        return [modal_id.as_measurement(m, nodes, dirs, dof) for m in lists]
    return modal_id.as_measurement(modal_id.fdd(f, G, fmin, fmax), nodes, dirs, dof)


def sample(rng, family=None, frame=None, sens=None, exc=None, finetune=False, remount=True):
    """One training sample. family, frame, sens and exc are drawn unless given; remount: the sensors are taken off and
    put back between the two records (their errors drawn for each record) or they stay (one draw for both)."""
    family = family or ("lab" if rng.random() < 0.5 else "building")
    if frame is None:
        frame = (frames.lab_frame if family == "lab" else frames.building_frame)(rng)
    frames.assign_faces(frame)
    c, true, zeta0 = frames.actual(rng, frame, finetune)
    d = frames.damage(rng, frame, LOSS if finetune else 0.0)
    band = modal_id.nominal_band(frame)
    sens = sensors(rng, frame) if sens is None else sens
    exc = rng.choice(EXCITATIONS, p=[0.35, 0.3, 0.35]) if exc is None else exc
    err = sensor_errors(rng, len(sens[2])) if finetune and not remount else None
    healthy = measure(rng, true, c, zeta0, sens, exc, band, finetune, err)
    # environmental variability: a global stiffness factor of the current record, log standard deviation up to EOV
    g = np.exp(rng.normal(0.0, rng.uniform(0.0, EOV))) if finetune else 1.0
    current = measure(rng, true, c * d * g, zeta0, sens, exc, band, finetune, err)
    s = dict(frame=frame, d=d.astype(np.float32), c=c.astype(np.float32), family=frame.get("family", family),
             excitation=str(exc))
    if finetune:
        return dict(s, meas=current[0], meas_h=healthy[0], high=current[1], high_h=healthy[1])
    return dict(s, meas=current, meas_h=healthy)


def training_sample(split, i):
    rng = np.random.default_rng([OFFSETS[split] + i, 11])
    for _ in range(5):
        # a failed eigensolution or Cholesky factorization draws the sample again from the same stream
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if split == "ubc":
                    fr = real.ubc_frame()
                    s = sample(rng, frame=fr, sens=real.ubc_sensors(fr), exc=EXCITATIONS[i % 3], finetune=True)
                elif split == "lumo":
                    fr, sens = real.lumo_frame()
                    s = sample(rng, family="tower2", frame=fr, sens=sens, exc="ambient", finetune=True, remount=False)
                else:
                    s = sample(rng)
                return features.featurize(s)
        except (np.linalg.LinAlgError, ValueError):
            continue
    return None


def shard(args):
    split, k = args
    path = f"{config.DERIVED}/population/{split}/{k:05d}.pkl"
    if os.path.exists(path):
        return
    out = [f for f in (training_sample(split, 1000 * k + i) for i in range(1000)) if f is not None]
    with open(path + ".tmp", "wb") as f:
        pickle.dump(out, f, protocol=5)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["population", "finetuning"])
    ap.add_argument("--split", default="train", help="population: train or val")
    ap.add_argument("--structure", default="ubc", help="finetuning: ubc or lumo")
    ap.add_argument("--n", type=int, default=None, help="samples (default 3,000,000 train, 1,000 val, 30,000 "
                    "finetuning)")
    ap.add_argument("--first", type=int, default=0, help="population: first shard (another machine takes the rest)")
    ap.add_argument("--procs", type=int, default=12)
    args = ap.parse_args()
    t0 = time.time()
    if args.kind == "population":
        n = args.n or {"train": 3_000_000, "val": 1000}[args.split]
        os.makedirs(f"{config.DERIVED}/population/{args.split}", exist_ok=True)
        jobs = [(args.split, k) for k in range(args.first, -(-n // 1000))]
        with Pool(args.procs) as pool:
            for c, _ in enumerate(pool.imap_unordered(shard, jobs)):
                print("{} shard {}/{} ({:.0f}s)".format(args.split, c + 1, len(jobs), time.time() - t0), flush=True)
    else:
        path = f"{config.DERIVED}/finetuning/{args.structure}.pkl"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        jobs = range(args.n or config.FINETUNE["n"])
        with Pool(args.procs) as pool:
            feats = [f for f in pool.map(partial(training_sample, args.structure), jobs, chunksize=16) if f is not None]
        with open(path + ".tmp", "wb") as f:
            pickle.dump(feats, f, protocol=5)
        os.replace(path + ".tmp", path)
        print("{}: {} samples ({:.0f}s)".format(path, len(feats), time.time() - t0), flush=True)
