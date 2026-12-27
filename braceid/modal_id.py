"""Operational modal identification shared by the simulated and the measured records.

Simulated records: the cross-spectral density (CSD) of the sensors follows from the modes, the modal damping and the
input spectra, and its Welch estimate is drawn from the complex Wishart distribution of an average over n_d segments
with sensor noise. Measured records: the Welch CSD. Both go through the same frequency domain decomposition (FDD):
peaks of the first singular value within a band set by the lateral modes of the nominal model, shapes from the
singular vectors.

Two sets of modes are kept for a monitored structure, with one peak per mode shape in each (kept):
  low   first set, the ten lowest peaks above one thousandth of the largest one, for the mode and mode shape tokens
  high  second set, the twelve peaks that stand highest above their surroundings, for the damage indicators
The pretraining population keeps the ten lowest peaks and merges only those within 2 % in frequency (fdd)."""
import numpy as np
import scipy.signal as sg
from scipy.optimize import linear_sum_assignment
from scipy.stats import kurtosis

from braceid import fem

N_LOW, N_HIGH = 10, 12
LEVEL = np.log(1e-3)                                     # lowest ln s1 of a peak below the largest one (low, fdd)
HEIGHT = 1.0                                             # least ln s1 of a peak above its surroundings (high)
MAC_MAX, WIDTH = 0.9, 0.25                               # same shape: MAC above MAC_MAX, |ln f ratio| below WIDTH


def modal_csd(f, freqs, zetas, phi_s, b_in, s_in):
    """Acceleration CSD (nf, n_ch, n_ch) for independent inputs. f: (nf,) Hz; freqs, zetas: (m,); phi_s: (n_ch, m)
    mass-normalized shapes at the sensors; b_in: (m, n_in) modal participation of each input; s_in: (nf, n_in) input
    PSD."""
    w, wn = 2 * np.pi * f[:, None], 2 * np.pi * freqs[None, :]
    h = -(w**2) / (wn**2 - w**2 + 2j * zetas[None, :] * wn * w)  # (nf, m) acceleration per unit modal force
    if np.allclose(s_in, s_in[:, :1]):
        # inputs with one spectral shape s(f): G = s (Phi H) B B^T (Phi H)^H, with B B^T factored once
        lam, V = np.linalg.eigh(b_in @ b_in.T)
        keep = lam > 1e-12 * max(lam.max(), 1e-300)
        y = (phi_s[None] * h[:, None, :]) @ (V[:, keep] * np.sqrt(lam[keep]))  # (nf, n_ch, rank)
        return s_in[:, 0, None, None] * (y @ y.conj().transpose(0, 2, 1))
    y = np.einsum("cm,fm,mi->fci", phi_s, h, b_in)  # (nf, n_ch, n_in)
    return np.einsum("fci,fi,fdi->fcd", y, s_in, y.conj())


def welch_draw(G, n_d, snr_db, rng):
    """Welch estimate of G from n_d segments, with white sensor noise at snr_db below the signal of each channel."""
    nf, n = G.shape[:2]
    level = np.median(np.real(np.einsum("fcc->fc", G)), 0)
    G = G + np.eye(n)[None] * (level * 10 ** (-snr_db / 10))[None, :, None]
    L = np.linalg.cholesky(G + 1e-12 * np.abs(G).max() * np.eye(n)[None])
    z = (rng.standard_normal((nf, n, n_d)) + 1j * rng.standard_normal((nf, n, n_d))) / np.sqrt(2)
    x = L @ z
    return x @ x.conj().transpose(0, 2, 1) / n_d


def record_csd(y, fs, nperseg, fmax=np.inf):
    """Welch CSD of measured records y (n_ch, n_samples), Hann window and half overlap, up to fmax."""
    w = sg.get_window("hann", nperseg)
    f = np.fft.rfftfreq(nperseg, 1 / fs)
    m, step = min(np.searchsorted(f, fmax) + 8, len(f) - 1), nperseg // 2
    n_d = (y.shape[1] - step) // step
    G = np.zeros((m, len(y), len(y)), dtype=complex)
    for k in range(n_d):
        x = y[:, k * step:k * step + nperseg]
        X = np.fft.rfft((x - x.mean(1, keepdims=True)) * w, axis=1)[:, :m].T
        G += X.conj()[:, :, None] * X[:, None, :]
    G *= 2 / (fs * (w ** 2).sum() * n_d)
    G[0] /= 2
    return f[:m], G


def peak_kurtosis(y, fs, df, modes, envelope=False):
    """Kurtosis of the records band-passed to each peak (plus or minus 1.5 bins), averaged over the channels with the
    shape as weights. A random structural response is near Gaussian (3), a harmonic gives 1.5. envelope: the fast form
    1.5 E a^4 / (E a^2)^2 with the envelope a of the narrow band, from the Fourier lines near the peak only."""
    n, out = y.shape[1], []
    Y = np.fft.rfft(y, axis=1) if envelope else None
    for m in modes:
        lo, hi = max(m["f"] - 1.5 * df, 0.1), m["f"] + 1.5 * df
        sos = sg.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        if envelope:
            k = np.arange(max(int((lo - 12 * df) * n / fs), 1), int((hi + 12 * df) * n / fs) + 1)
            h = np.abs(sg.sosfreqz(sos, k * fs / n, fs=fs)[1]) ** 2         # the filter forward and backward
            a2 = np.abs(np.fft.ifft(Y[:, k] * h, 8 * len(k), axis=1)) ** 2
            trim = int(np.ceil(5 * fs / n * a2.shape[1]))
            a2 = a2[:, trim:-trim]
            kurt = 1.5 * (a2 ** 2).mean(1) / a2.mean(1) ** 2
        else:
            trim = int(5 * fs)
            kurt = kurtosis(sg.sosfiltfilt(sos, y, axis=1)[:, trim:-trim], axis=1, fisher=False)
        w = np.abs(m["phi"]) / np.abs(m["phi"]).sum()
        out.append(float(w @ kurt))
    return np.array(out)


def real_shape(u):
    # the complex vector rotated to its best real approximation; MPC = phase collinearity (1 = real mode)
    a = 0.5 * np.angle(np.sum(u * u))
    v = u * np.exp(-1j * a)
    re, im = np.real(v), np.imag(v)
    sxx, syy, sxy = re @ re, im @ im, re @ im
    lam = np.linalg.eigvalsh(np.array([[sxx, sxy], [sxy, syy]]))
    mpc = ((lam[1] - lam[0]) / max(lam[1] + lam[0], 1e-30)) ** 2
    return re / re[np.abs(re).argmax()], float(mpc)


def peaks(f, G, fmin, fmax, prominence=0.8, min_sep=2.5, exclude=(), close=False):
    """All peaks of the first singular value s1 in [fmin, fmax] with s1 / s2 >= min_sep. With close, a peak where s1
    and s2 are alike but both dominate s3 holds two closely spaced modes, and both vectors are kept. Peaks within two
    bins of a frequency in exclude (harmonic components) are dropped. Returns a list of dict(f, phi, s1, sep, mpc,
    level, height); level: ln s1 below the largest value in the band, height: ln s1 above its median within 25 % of
    the frequency."""
    ev, vec = np.linalg.eigh(G)  # Hermitian: singular values = eigenvalues
    s1, s2 = ev[:, -1].clip(min=1e-300), ev[:, -2].clip(min=1e-300)
    s3 = ev[:, -3].clip(min=1e-300) if G.shape[-1] > 2 else np.full(len(f), 1e-300)
    band = np.flatnonzero((f >= fmin) & (f <= fmax))
    if len(band) < 5:
        return []
    ls, lf = np.log(s1[band]), np.log(np.maximum(f[band], 1e-12))
    pk, _ = sg.find_peaks(ls, prominence=prominence)
    if len(exclude) and len(pk):
        pk = pk[np.min(np.abs(f[band[pk], None] - np.asarray(exclude)[None]), 1) > 2 * (f[1] - f[0])]
    modes = []
    for i in pk:
        k = band[i]
        stands = dict(level=float(ls[i] - ls.max()), height=float(ls[i] - np.median(ls[np.abs(lf - lf[i]) < WIDTH])))
        # sub-bin peak frequency from a parabola through the log singular values
        if 0 < k < len(f) - 1:
            a, b, c = np.log(s1[k - 1]), np.log(s1[k]), np.log(s1[k + 1])
            den = a - 2 * b + c
            dk = 0.5 * (a - c) / den if den < 0 else 0.0
            fk = f[k] + np.clip(dk, -0.5, 0.5) * (f[1] - f[0])
        else:
            fk = f[k]
        sep = float(s1[k] / s2[k])
        if sep < min_sep:
            if close and s2[k] / s3[k] >= min_sep:
                for r in (1, 2):
                    phi, mpc = real_shape(vec[k, :, -r])
                    if mpc > 0.7:
                        modes.append(dict(f=float(fk) * (1 + 1e-6 * (r - 1)), phi=phi, s1=float(ev[k, -r]),
                                          sep=float(ev[k, -r] / s3[k]), mpc=mpc, **stands))
            continue
        phi, mpc = real_shape(vec[k, :, -1])
        modes.append(dict(f=float(fk), phi=phi, s1=float(s1[k]), sep=sep, mpc=mpc, **stands))
    return modes


def alike(a, b):
    # two peaks with the same shape at the sensors
    return (a["phi"] @ b["phi"]) ** 2 > MAC_MAX * (a["phi"] @ a["phi"]) * (b["phi"] @ b["phi"])


def fdd(f, G, fmin, fmax):
    """Modes of a record of the pretraining population: the ten lowest peaks, those of one mode (within 2 % in
    frequency, same shape) merged."""
    out = []
    for m in sorted((m for m in peaks(f, G, fmin, fmax) if m["level"] > LEVEL), key=lambda d: d["f"]):
        if out and abs(m["f"] / out[-1]["f"] - 1) < 0.02 and alike(m, out[-1]):
            if m["s1"] > out[-1]["s1"]:
                out[-1] = m
            continue
        out.append(m)
    return out[:N_LOW]


def one_per_shape(modes):
    # from the strongest to the weakest, a peak with the shape of a kept one near its frequency is left out: the
    # Welch estimate of a short record has peaks on the skirts of a resonance
    out = []
    for m in sorted(modes, key=lambda d: -d["s1"]):
        if not any(alike(p, m) and abs(np.log(m["f"] / p["f"])) < WIDTH for p in out):
            out.append(m)
    return sorted(out, key=lambda d: d["f"])


def highest(modes):
    out = sorted((m for m in modes if m["height"] >= HEIGHT), key=lambda m: -m["height"])[:N_HIGH]
    return sorted(out, key=lambda m: m["f"])


def union(setups):
    """Modes of several records of one test (hammer impacts in x and in y): one entry per mode, from the record where
    the first singular value dominates most."""
    out = []
    for m in sorted([m for s in setups for m in s], key=lambda d: d["f"]):
        for k, p in enumerate(out):
            if abs(m["f"] / p["f"] - 1) < 0.02 and alike(m, p):
                if m["sep"] > p["sep"]:
                    out[k] = m
                break
        else:
            out.append(m)
    return sorted(out, key=lambda d: d["f"])


def kept(setups):
    """The lists low and high of one test from the peaks of its records."""
    low = [one_per_shape([m for m in p if m["level"] > LEVEL])[:N_LOW] for p in setups]
    return union(low)[:N_LOW], highest(union([highest(one_per_shape(p)) for p in setups]))


def as_measurement(modes, nodes, dirs, dofs):
    """Identified modes with their sensors; shapes divided by their entry of largest magnitude."""
    if not modes:
        z = np.zeros(0)
        return dict(sensor_nodes=nodes, sensor_dirs=dirs, sensor_dofs=dofs, f=z, phi=np.zeros((len(dofs), 0)), s1=z,
                    sep=z, mpc=z)
    return dict(sensor_nodes=nodes, sensor_dirs=dirs, sensor_dofs=dofs, f=np.array([m["f"] for m in modes]),
                phi=np.stack([m["phi"] for m in modes], 1), s1=np.array([m["s1"] for m in modes]),
                sep=np.array([m["sep"] for m in modes]), mpc=np.array([m["mpc"] for m in modes]))


def mac(a, b):
    return (a.T @ b) ** 2 / np.outer((a * a).sum(0), (b * b).sum(0)).clip(min=1e-30)


def match(fa, pa, fb, pb, wf, mac_min):
    # one-to-one assignment minimizing -MAC + wf |log fa / fb|: each mode of a to a mode of b, or -1
    out = -np.ones(len(fa), dtype=int)
    if len(fa) == 0 or len(fb) == 0:
        return out, np.zeros(len(fa))
    m = mac(pa, pb)
    cost = -m + wf * np.abs(np.log(fa[:, None] / fb[None]))
    r, c = linear_sum_assignment(cost)
    q = np.zeros(len(fa))
    for i, j in zip(r, c):
        if m[i, j] >= mac_min:
            out[i], q[i] = j, m[i, j]
    return out, q


def lateral_modes(frame, m):
    # lowest m modes of the nominal model with a fraction of the effective mass of at least 5e-3 in x or in y
    K, M = fem.assemble(frame)
    free = fem.free_dofs(frame, K)
    lam, phi = fem.modes(K, M, free, min(len(free), 6 * m + 20))
    Mf = M[np.ix_(free, free)]
    ratio = np.max([(phi.T @ Mf @ r) ** 2 / (r @ Mf @ r) for r in (fem.influence(frame, free, d) for d in (0, 1))], 0)
    keep = np.flatnonzero(ratio > 5e-3)[:m]
    return np.sqrt(lam[keep]) / (2 * np.pi)


def nominal_band(frame):
    # identification band from the nominal model: 0.3 times the first to 1.3 times the tenth lateral frequency
    f = lateral_modes(frame, 10)
    return 0.3 * f[0], 1.3 * f[-1]
