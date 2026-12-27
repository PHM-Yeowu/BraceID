import numpy as np
import scipy.linalg as sla

NDF = 6                                                  # (ux, uy, uz, rx, ry, rz) per node, z up


def axes(ex):
    # local y in the plane of the member and the global z axis (global x for vertical members)
    ref = np.array([1.0, 0.0, 0.0]) if abs(ex[2]) > 0.999 else np.array([0.0, 0.0, 1.0])
    ey = ref - (ref @ ex) * ex
    ey /= np.linalg.norm(ey)
    return np.stack([ex, ey, np.cross(ex, ey)])


def rotation(R):
    T = np.zeros((12, 12))
    for k in range(4):
        T[3 * k:3 * k + 3, 3 * k:3 * k + 3] = R
    return T


def local_matrices(mem, L):
    """Euler-Bernoulli beam with torsion: stiffness and consistent mass in the local axes."""
    E, G = mem["E"], mem.get("G", mem["E"] / 2.6)
    A, Iy, Iz, J, rho = mem["A"], mem["Iy"], mem["Iz"], mem["J"], mem["rho"]
    k = np.zeros((12, 12))
    k[np.ix_([0, 6], [0, 6])] = E * A / L * np.array([[1, -1], [-1, 1]])
    k[np.ix_([3, 9], [3, 9])] = G * J / L * np.array([[1, -1], [-1, 1]])
    # bending in the local x-y plane (v, rz) and the x-z plane (w, ry); ry = -dw/dx
    bz = E * Iz / L**3 * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L**2, -6 * L, 2 * L**2],
                                    [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L**2, -6 * L, 4 * L**2]])
    by = E * Iy / L**3 * np.array([[12, -6 * L, -12, -6 * L], [-6 * L, 4 * L**2, 6 * L, 2 * L**2],
                                    [-12, 6 * L, 12, 6 * L], [-6 * L, 2 * L**2, 6 * L, 4 * L**2]])
    k[np.ix_([1, 5, 7, 11], [1, 5, 7, 11])] = bz
    k[np.ix_([2, 4, 8, 10], [2, 4, 8, 10])] = by

    mt = rho * A * L
    m = np.zeros((12, 12))
    m[np.ix_([0, 6], [0, 6])] = mt / 6 * np.array([[2, 1], [1, 2]])
    if not mem.get("release_torsion", False):
        m[np.ix_([3, 9], [3, 9])] = rho * (Iy + Iz) * L / 6 * np.array([[2, 1], [1, 2]])
    mz = mt / 420 * np.array([[156, 22 * L, 54, -13 * L], [22 * L, 4 * L**2, 13 * L, -3 * L**2],
                              [54, 13 * L, 156, -22 * L], [-13 * L, -3 * L**2, -22 * L, 4 * L**2]])
    my = mt / 420 * np.array([[156, -22 * L, 54, 13 * L], [-22 * L, 4 * L**2, -13 * L, -3 * L**2],
                              [54, -13 * L, 156, 22 * L], [13 * L, -3 * L**2, 22 * L, 4 * L**2]])
    m[np.ix_([1, 5, 7, 11], [1, 5, 7, 11])] = mz
    m[np.ix_([2, 4, 8, 10], [2, 4, 8, 10])] = my
    return k, m


def condense(k, m, mem):
    # release = (i, j): both bending rotations of that end; release_torsion frees the torsion at end j
    r = [d for flag, ds in zip(mem.get("release", (0, 0)), ((4, 5), (10, 11))) if flag for d in ds]
    if mem.get("release_torsion", False):
        r.append(9)
    if not r:
        return k, m
    o = [d for d in range(12) if d not in r]
    S = np.zeros((12, 12))
    S[o, o] = 1.0
    S[np.ix_(r, o)] = -np.linalg.lstsq(k[np.ix_(r, r)], k[np.ix_(r, o)], rcond=None)[0]
    return S.T @ k @ S, S.T @ m @ S


def semi_rigid(k, m, mem, L):
    """fix = (i, j): fixity of both bending rotations at each end (1 rigid, 0 pinned), a rotational spring of
    stiffness 3 E I / L fix / (1 - fix) between the member end and its node. The member end rotations are condensed
    out (statically for the mass) and the node rotations take their places."""
    s, ks = [], []
    for g, ds in zip(mem.get("fix", (1.0, 1.0)), ((4, 5), (10, 11))):
        if g >= 1.0:
            continue
        for d, inertia in zip(ds, (mem["Iy"], mem["Iz"])):
            s.append(d)
            ks.append(3 * mem["E"] * inertia / L * g / max(1.0 - g, 1e-9))
    if not s:
        return k, m
    n = len(s)
    Ka, Ma = np.zeros((12 + n, 12 + n)), np.zeros((12 + n, 12 + n))
    Ka[:12, :12], Ma[:12, :12] = k, m
    for a, (d, kv) in enumerate(zip(s, ks)):
        Ka[np.ix_([d, 12 + a], [d, 12 + a])] += kv * np.array([[1, -1], [-1, 1]])
    keep = [d for d in range(12) if d not in s] + list(range(12, 12 + n))
    T = np.zeros((12 + n, 12))
    T[keep, np.arange(12)] = 1.0
    T[s] = -np.linalg.solve(Ka[np.ix_(s, s)], Ka[np.ix_(s, keep)])
    P = np.zeros((12, 12))
    P[[d for d in range(12) if d not in s] + s, np.arange(12)] = 1.0
    return P @ (T.T @ Ka @ T) @ P.T, P @ (T.T @ Ma @ T) @ P.T


_ELEMENTS = {}


def element(frame, e, key="members"):
    # global stiffness and mass of a member; they depend only on the member data and its end coordinates, so they are
    # kept (read-only) for the many assemblies of one frame
    mem = frame[key][e]
    xi, xj = np.asarray(frame["nodes"][mem["i"]], float), np.asarray(frame["nodes"][mem["j"]], float)
    tag = (repr(sorted(mem.items())), xi.tobytes(), xj.tobytes())
    if tag in _ELEMENTS:
        return _ELEMENTS[tag]
    L = np.linalg.norm(xj - xi)
    k, m = local_matrices(mem, L)
    if "fix" in mem:
        k, m = semi_rigid(k, m, mem, L)
    k, m = condense(k, m, mem)
    T = rotation(axes((xj - xi) / L))
    out = (T.T @ k @ T, T.T @ m @ T)
    for a in out:
        a.setflags(write=False)
    if len(_ELEMENTS) > 50000:
        _ELEMENTS.clear()
    _ELEMENTS[tag] = out
    return out


def dofs(frame, e, key="members"):
    mem = frame[key][e]
    return np.r_[NDF * mem["i"] + np.arange(NDF), NDF * mem["j"] + np.arange(NDF)]


def assemble(frame, theta=None):
    """K = sum theta_e K_e plus the floor diagonals and the support springs, and M with the joint masses."""
    n, ne = NDF * len(frame["nodes"]), len(frame["members"])
    theta = np.ones(ne) if theta is None else np.asarray(theta, float)
    els = [element(frame, e) for e in range(ne)]
    d = np.stack([dofs(frame, e) for e in range(ne)])
    at = (np.repeat(d, 12, axis=1) * n + np.tile(d, (1, 12))).ravel()
    K = np.bincount(at, (theta[:, None, None] * np.stack([x[0] for x in els])).ravel(), n * n).reshape(n, n)
    M = np.bincount(at, np.stack([x[1] for x in els]).ravel(), n * n).reshape(n, n)
    # floor diagonals: in-plane stiffness of the floors that the member factors do not scale
    S = np.zeros((n, n))
    for e in range(len(frame.get("slabs", []))):
        ke, _ = element(frame, e, key="slabs")
        q = dofs(frame, e, key="slabs")
        S[np.ix_(q, q)] += ke
    K += S
    for node, springs in frame.get("support_springs", {}).items():
        for c, kv in enumerate(springs):
            K[NDF * int(node) + c, NDF * int(node) + c] += kv
    for node, mass in frame.get("nodal_mass", {}).items():
        for c in range(3):
            M[NDF * int(node) + c, NDF * int(node) + c] += mass
    # rigid floors lumped at a few joints: horizontal mass there, vertical mass spread over the floor joints
    for node, mass in frame.get("nodal_mass_h", {}).items():
        for c in range(2):
            M[NDF * int(node) + c, NDF * int(node) + c] += mass
    for node, mass in frame.get("nodal_mass_v", {}).items():
        M[NDF * int(node) + 2, NDF * int(node) + 2] += mass
    # floor plates turning with the joints: rotary inertia about the two horizontal axes
    for node, inertia in frame.get("nodal_inertia_r", {}).items():
        for c in (3, 4):
            M[NDF * int(node) + c, NDF * int(node) + c] += inertia
    return K, M


def free_dofs(frame, K):
    fixed = np.zeros(K.shape[0], dtype=bool)
    for node, flags in frame.get("supports", {}).items():
        fixed[NDF * int(node) + np.arange(NDF)] = np.asarray(flags, dtype=bool)
    # rotations of nodes reached only by released ends carry no stiffness
    fixed |= np.abs(np.diag(K)) < 1e-12 * np.abs(np.diag(K)).max()
    return np.flatnonzero(~fixed)


def modes(K, M, free, n_modes):
    Kf, Mf = K[np.ix_(free, free)], M[np.ix_(free, free)]
    return sla.eigh(Kf, Mf, subset_by_index=(0, min(n_modes, len(free)) - 1))


def influence(frame, free, direction=0):
    r = np.zeros(NDF * len(frame["nodes"]))
    r[direction::NDF] = 1.0
    return r[free]
