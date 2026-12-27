"""Signatures of the members from the healthy modes as they were measured: how far is the measured change from the one
that the removal of a single member would cause in these modes?

  1. every healthy mode of the record is written in the design modes: least squares over the sensors with a prior on
     each coefficient, the mixing that a stiffness deviation of relative size EPS can cause,
     EPS sqrt(l_h l_j) / |l_h - l_j|
  2. the modes without the member follow from a small eigenproblem in these modes: the measured eigenvalues on the
     diagonal less the stiffness of the member, with the design modes above ABOVE times the band edge as a static
     residual
  3. the changes of the frequencies and of the shapes are compared with the measured ones, the frequencies up to a
     common shift (temperature)

One eigensolution of the design model is needed, and nothing is fitted to a record."""
import numpy as np

from braceid import fem, modal_id

N_SIG = 4                                                # columns per member
EPS, SENSOR = 0.05, 0.05                                 # mixing; error of a shape at a sensor, share of a design shape
LOSS, ABOVE = 0.98, 3.0                                  # stiffness lost by a removal; highest dynamic mode, band edges
RESIDUAL, LEAST = 0.3, 3                                 # largest part of a shape outside the design modes; modes kept
FLOOR_F, FLOOR_S, SHARE = 0.003, 0.02, 0.1               # tolerance of a change: a floor and a share of its size
SHIFT, CAP, WEIGHT = 0.02, 25.0, 2.0                     # common shift of ln f; largest term; weight of the shapes


def unit(a):
    return a / np.linalg.norm(a, axis=0)


class Design:
    """Eigensolution of the design model. lam, S: eigenvalues and shapes at the sensors of the low modes. For member e
    with the stiffness B B^T, Z[e] = Phi^T B in the low modes and kap[e] = LOSS (I - LOSS R)^-1, where R is the static
    residual of the high modes in B."""

    def __init__(self, fr, dofs):
        K, M = fem.assemble(fr)
        free = fem.free_dofs(fr, K)
        lam, phi = fem.modes(K, M, free, len(free))
        lam = np.maximum(lam, 1e-9)
        full = np.zeros((K.shape[0], len(lam)))
        full[free] = phi
        n = self.n = int(np.searchsorted(np.sqrt(lam) / (2 * np.pi), ABOVE * modal_id.design_band(fr)[1]))
        self.lam, self.S = lam[:n], full[dofs][:, :n]
        ne = len(fr["members"])
        self.Z, self.kap = np.zeros((ne, n, 6)), np.zeros((ne, 6, 6))
        for e in range(ne):
            w, u = np.linalg.eigh(fem.element(fr, e)[0])
            on = w > 1e-8 * w[-1]
            v = full[fem.dofs(fr, e)].T @ (u[:, on] * np.sqrt(w[on]))
            r = v.shape[1]
            self.Z[e, :, :r] = v[:n]
            self.kap[e, :r, :r] = LOSS * np.linalg.inv(np.eye(r) - LOSS * (v[n:] / lam[n:, None]).T @ v[n:])


_DESIGN = {}


def design(fr, dofs):
    # one eigensolution per structure and process
    if fr["name"] not in _DESIGN:
        _DESIGN[fr["name"]] = Design(fr, dofs)
    return _DESIGN[fr["name"]]


def expansion(D, f, P):
    """Orthonormal coefficients of the measured shapes P in the design modes, completed to a basis (n, n) with the
    measured modes first; the eigenvalues that belong to it; the scale of the design stiffness to the record."""
    lh = (2 * np.pi * f) ** 2
    q = modal_id.mac(P, D.S) - 2 * np.abs(np.log(f[:, None] / (np.sqrt(D.lam) / (2 * np.pi))[None]))
    g = float(np.median(lh / D.lam[q.argmax(1)]))
    lam = g * D.lam
    G = D.S.T @ D.S / (SENSOR * np.median(np.linalg.norm(D.S, axis=0))) ** 2
    Q = []
    for a, p in zip(lh, P.T):
        s = np.minimum(EPS * np.sqrt(a * lam) / np.maximum(np.abs(a - lam), 1e-9 * a), 1.0)
        c = np.linalg.solve(G + np.diag(1 / s ** 2), D.S.T @ p)
        Q.append(c / np.linalg.norm(c))
    u, _, vt = np.linalg.svd(np.array(Q).T, full_matrices=False)
    Q = u @ vt                                           # the closest orthonormal set
    C = np.linalg.svd(Q.T)[2][len(f):].T                 # the rest of the space, the design modes diagonalized in it
    w, y = np.linalg.eigh(C.T @ (lam[:, None] * C))
    return np.concatenate([Q, C @ y], 1), np.r_[lh, w], g


def reference(D, m):
    """The healthy modes that serve as the reference, with their expansion: of several with one shape the strongest, and
    only modes that the design modes can represent. While the part of a shape outside its expansion exceeds RESIDUAL,
    the worst mode is dropped and the others are expanded again."""
    f, P, s = m["f"], unit(m["phi"]), m["s1"]
    same = (modal_id.mac(P, P) > 0.9) & (np.abs(np.log(f[:, None] / f[None])) < 0.2)
    keep = ~(same & (s[None] > s[:, None])).any(1)
    f, P = f[keep][:D.n], P[:, keep][:, :D.n]
    while True:
        T, lam, g = expansion(D, f, P)
        S = D.S @ T[:, :len(f)]
        left = np.linalg.norm(P - S * ((S * P).sum(0) / (S * S).sum(0)), axis=0)
        if len(f) <= LEAST or left.max() <= RESIDUAL:
            return f, P, T, lam, g
        k = np.arange(len(f)) != left.argmax()
        f, P = f[k], P[:, k]


def columns(s):
    """(members, N_SIG) columns for the member tokens: ln(1 + distance) of the frequencies, of the shapes and of both,
    each above its smallest value of all members, and the smallest value of both. Zeros without a pair of modes."""
    D, now, ref = design(s["frame"], s["high"]["sensor_dofs"]), s["high"], s["high_h"]
    zeros, each = np.zeros((len(D.Z), N_SIG)), np.arange(len(D.Z))
    if not len(now["f"]) or not len(ref["f"]):
        return zeros
    fh, Ph, T, lam, g = reference(D, ref)
    fc, Pc = now["f"], unit(now["phi"])
    pairs = [(i, j) for i, j in enumerate(modal_id.match(fc, Pc, fh, Ph, 0.5, 0.5)[0]) if j >= 0]
    if not pairs:
        return zeros
    S, m = D.S @ T, len(fh)
    S[:, :m] = Ph * (S[:, :m] * Ph).sum(0)               # the measured shapes in the scale of their expansion
    Z = np.einsum("nk,enr->ekr", T, D.Z) * np.sqrt(g)
    w, Y = np.linalg.eigh(np.diag(lam)[None] - np.einsum("ear,ers,ebs->eab", Z, D.kap, Z))
    f1 = np.sqrt(np.maximum(w, 1e-9)) / (2 * np.pi)
    r, wt, shape = [], [], 0.0
    for i, j in pairs:
        # the mode without the member that carries on the healthy mode j, and its changes
        k = (Y[:, j] ** 2 - 0.5 * np.abs(np.log(f1 / fh[j]))).argmax(1)
        df = np.log(f1[each, k] / fh[j])
        h = Ph[:, j]
        aligned = lambda a: a * np.where(h @ a >= 0, 1, -1)
        dp = aligned(unit(S @ Y[each, :, k].T)) - h[:, None]
        r.append(np.log(fc[i] / fh[j]) - df)
        wt.append(1 / (FLOOR_F + SHARE * np.abs(df)) ** 2)
        off = ((aligned(Pc[:, i]) - h)[:, None] - dp) ** 2
        shape = shape + np.minimum(off.sum(0) / (FLOOR_S + SHARE * np.linalg.norm(dp, axis=0)) ** 2, CAP)
    r, wt = np.array(r), np.array(wt)
    shift = (wt * r).sum(0) / (wt.sum(0) + 1 / SHIFT ** 2)
    freq = np.minimum(wt * (r - shift) ** 2, CAP).sum(0) + (shift / SHIFT) ** 2
    a, b, c = np.log1p(freq), np.log1p(shape), np.log1p(freq + WEIGHT * shape)
    return np.stack([a - a.min(), b - b.min(), c - c.min(), np.full(len(c), c.min())], 1)
