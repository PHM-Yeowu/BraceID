"""Space frames of the pretraining population, the deviations of the actual structure from its nominal model, and the
damage scenarios.

A frame is a dict: nodes (n, 3) with z up, members (dicts with the end nodes i and j, type column / beam / brace, E, G,
rho, A, Iy, Iz, J, end releases and, for braces, the face), slabs (stiff floor diagonals that the factors do not
scale), supports, joint masses (nodal_mass in x, y and z; nodal_mass_h horizontal and nodal_mass_v vertical for floors
lumped at a few joints) and story_of_node."""
import numpy as np

# output bins: stiffness ratio d (removal = 0.02) and stiffness correction factor c, one joint token per member
D_BINS = np.r_[0.02, np.arange(0.10, 1.0001, 0.05)]
C_BINS = np.arange(0.60, 1.6001, 0.05)
N_D, N_C = len(D_BINS), len(C_BINS)
N_BINS = N_D * N_C
TYPES = {"column": 0, "beam": 1, "brace": 2}

# nominal sections of the IASC-ASCE test frame (B100x9 columns, S75x11 beams, L25x25x3 braces)
COL = dict(A=1.133e-3, Iz=1.97e-6, Iy=0.664e-6, J=1.3e-8, cy=0.050, cz=0.050)
BEAM = dict(A=1.430e-3, Iz=1.22e-6, Iy=0.249e-6, J=3.0e-8, cy=0.038, cz=0.032)
BRACE = dict(A=0.141e-3, Iz=0.0, Iy=0.0, J=0.0, cy=0.0125, cz=0.0125)
STEEL = dict(E=2.0e11, G=7.7e10, rho=7850.0)
CONCRETE = dict(E=3.0e10, G=1.25e10, rho=2400.0)


def to_bin(d, c):
    i = np.abs(np.asarray(d)[..., None] - D_BINS).argmin(-1)
    j = np.abs(np.asarray(c)[..., None] - C_BINS).argmin(-1)
    return i * N_C + j


def from_bin(b):
    b = np.asarray(b)
    return D_BINS[b // N_C], C_BINS[b % N_C]


def story_of(frame, e):
    m = frame["members"][e]
    return max(frame["story_of_node"][str(m["i"])], frame["story_of_node"][str(m["j"])])


def scaled(sec, lam):
    # geometric scaling of a section by lam: areas lam^2, inertias lam^4, depths lam
    return dict(A=sec["A"] * lam**2, Iz=sec["Iz"] * lam**4, Iy=sec["Iy"] * lam**4, J=sec["J"] * lam**4,
                cy=sec["cy"] * lam, cz=sec["cz"] * lam)


def slab_members(nodes, floors, xs, ys, nid, E, A):
    # two diagonals per floor bay with a large axial stiffness: an approximately rigid floor in its plane
    out = []
    for s in floors:
        for a in range(len(xs) - 1):
            for b in range(len(ys) - 1):
                for i, j in ((nid(s, a, b), nid(s, a + 1, b + 1)), (nid(s, a + 1, b), nid(s, a, b + 1))):
                    out.append(dict(i=int(i), j=int(j), type="slab", E=E, G=E / 2.6, A=A, Iy=0.0, Iz=0.0, J=0.0,
                                    cy=0.0, cz=0.0, rho=0.0, release=[1, 1], release_torsion=True))
    return out


def lab_frame(rng):
    """Small braced steel frames around the IASC-ASCE test frame: random geometry, sections, bracing patterns and
    floor masses."""
    stories = int(rng.integers(2, 7))
    bx, by = int(rng.choice([1, 2, 2, 3])), int(rng.choice([1, 2, 2, 3]))
    L, h = rng.uniform(0.9, 1.6), rng.uniform(0.7, 1.2)
    wx, wy = L * rng.uniform(0.9, 1.1, bx), L * rng.uniform(0.9, 1.1, by)
    hs = np.full(stories, h)
    hs[0] *= rng.uniform(1.0, 1.2)
    xs, ys, zs = np.r_[0.0, np.cumsum(wx)], np.r_[0.0, np.cumsum(wy)], np.r_[0.0, np.cumsum(hs)]
    nid = lambda s, a, b: s * (bx + 1) * (by + 1) + b * (bx + 1) + a
    nodes = np.array([[x, y, z] for z in zs for y in ys for x in xs])
    lev = np.repeat(np.arange(stories + 1), (bx + 1) * (by + 1))
    E = 2.0e11
    col = scaled(COL, rng.uniform(0.8, 1.25))
    if rng.random() < 0.5:  # strong axis of the columns along y instead of x
        col = dict(col, Iz=col["Iy"], Iy=col["Iz"])
    beam, brace = scaled(BEAM, rng.uniform(0.8, 1.25)), scaled(BRACE, rng.uniform(0.7, 1.4))
    members = []

    def add(i, j, kind, sec, brace_end=False):
        members.append(dict(i=int(i), j=int(j), type=kind, E=E, G=E / 2.6, rho=7800.0,
                            release=[1, 1] if brace_end else [0, 0], release_torsion=brace_end, **sec))

    for s in range(stories):
        for b in range(by + 1):
            for a in range(bx + 1):
                add(nid(s, a, b), nid(s + 1, a, b), "column", col)
        for b in range(by + 1):
            for a in range(bx):
                add(nid(s + 1, a, b), nid(s + 1, a + 1, b), "beam", beam)
        for a in range(bx + 1):
            for b in range(by):
                add(nid(s + 1, a, b), nid(s + 1, a, b + 1), "beam", beam)
    # braces: one diagonal (or an X) in the braced bays of the four outer faces, the same bays in every story
    every = rng.random() < 0.6
    x_brace = rng.random() < 0.15
    faces = [("y", 0, bx), ("y", by, bx), ("x", 0, by), ("x", bx, by)]
    for d, line, nb in faces:
        for bay in range(nb):
            if not every and rng.random() > 0.7:
                continue
            flip = rng.random() < 0.5
            for s in range(stories):
                p = (lambda k, q: nid(k, q, line)) if d == "y" else (lambda k, q: nid(k, line, q))
                ends = [(p(s, bay), p(s + 1, bay + 1)), (p(s, bay + 1), p(s + 1, bay))]
                for i, j in (ends if x_brace else [ends[int(flip)]]):
                    add(i, j, "brace", brace, brace_end=True)
                    members[-1]["face"] = ("S" if line == 0 else "N") if d == "x" else ("E" if line == 0 else "W")
    # floor masses: horizontal mass shared by the interior and the perimeter joints, vertical mass spread evenly
    m_bay = rng.uniform(700.0, 1300.0)
    w_perim = rng.uniform(0.3, 0.8)
    horiz, vert = {}, {}
    for s in range(1, stories + 1):
        fl = np.flatnonzero(lev == s)
        mf = m_bay * bx * by * (rng.uniform(0.7, 1.0) if s == stories else 1.0)
        xy = nodes[fl][:, :2]
        perim = (np.abs(xy[:, 0] - xs[0]) < 1e-9) | (np.abs(xy[:, 0] - xs[-1]) < 1e-9) | \
                (np.abs(xy[:, 1] - ys[0]) < 1e-9) | (np.abs(xy[:, 1] - ys[-1]) < 1e-9)
        parts = np.where(perim, w_perim / perim.sum(), (1 - w_perim) / max((~perim).sum(), 1)) if (~perim).any() \
            else np.full(len(fl), 1.0 / len(fl))
        for n, w in zip(fl, parts):
            horiz[str(int(n))] = mf * w
            vert[str(int(n))] = mf / len(fl)
    E_ref = max(m["E"] * m["A"] for m in members)
    slabs = slab_members(nodes, range(1, stories + 1), xs, ys, nid, 1.0, 100.0 * E_ref)
    return dict(name=f"lab_s{stories}_b{bx}x{by}", family="lab", nodes=nodes,
                supports={str(int(n)): [1] * 6 for n in np.flatnonzero(lev == 0)}, members=members, slabs=slabs,
                nodal_mass={}, nodal_mass_h=horiz, nodal_mass_v=vert,
                story_of_node={str(n): int(lev[n]) for n in range(len(nodes))})


def i_beam(d, bf, tf, tw):
    # strong axis vertical: Iz (bending in the local x-y plane, y up) is the strong inertia
    A = 2 * bf * tf + (d - 2 * tf) * tw
    Iz = (bf * d**3 - (bf - tw) * (d - 2 * tf) ** 3) / 12
    Iy = (2 * tf * bf**3 + (d - 2 * tf) * tw**3) / 12
    J = (2 * bf * tf**3 + (d - tf) * tw**3) / 3
    return dict(A=A, Iy=Iy, Iz=Iz, J=J, cy=d / 2, cz=bf / 2)


def box(b, t):
    A = b**2 - (b - 2 * t) ** 2
    I = (b**4 - (b - 2 * t) ** 4) / 12
    return dict(A=A, Iy=I, Iz=I, J=(b - t) ** 3 * t, cy=b / 2, cz=b / 2)


def rect(b, h):
    # width b (local z), depth h (local y)
    a, c = max(b, h), min(b, h)
    beta = (1 / 3 - 0.21 * c / a * (1 - c**4 / (12 * a**4)))
    return dict(A=b * h, Iy=h * b**3 / 12, Iz=b * h**3 / 12, J=beta * a * c**3, cy=h / 2, cz=b / 2)


def building_frame(rng):
    """Multi-story steel or concrete moment frames, braces in one bay of each outer face of the steel ones."""
    stories, bx, by = int(rng.integers(1, 6)), int(rng.integers(1, 4)), int(rng.integers(1, 3))
    mat_name = "steel" if rng.random() < 0.7 else "concrete"
    mat = STEEL if mat_name == "steel" else CONCRETE
    h = rng.uniform(3.0, 5.0, stories)
    h[0] *= rng.uniform(1.0, 1.3)
    wx, wy = rng.uniform(4.0, 10.0, bx), rng.uniform(4.0, 10.0, by)
    xs, ys, zs = np.r_[0.0, np.cumsum(wx)], np.r_[0.0, np.cumsum(wy)], np.r_[0.0, np.cumsum(h)]
    nid = lambda s, a, b: s * (bx + 1) * (by + 1) + b * (bx + 1) + a
    nodes = np.array([[x, y, z] for z in zs for y in ys for x in xs])
    pinned = rng.random() < 0.25
    supports = {str(nid(0, a, b)): [1, 1, 1, 0, 0, 0] if pinned else [1] * 6
                for a in range(bx + 1) for b in range(by + 1)}
    story_of_node = {str(nid(s, a, b)): s for s in range(stories + 1) for a in range(bx + 1) for b in range(by + 1)}
    members = []

    def add(i, j, kind, sec, release=(0, 0), torsion=False):
        members.append(dict(i=int(i), j=int(j), type=kind, E=mat["E"], G=mat["G"], rho=mat["rho"],
                            release=list(release), release_torsion=torsion, **sec))

    def column(n_above):
        if mat_name == "concrete":
            h = rng.uniform(0.35, 0.5) + 0.03 * n_above
            return rect(h, h)
        return box(rng.uniform(0.25, 0.35) + 0.02 * n_above, rng.uniform(0.012, 0.025))

    def beam(span):
        if mat_name == "concrete":
            return rect(rng.uniform(0.3, 0.45), rng.uniform(1 / 14, 1 / 10) * span)
        d = rng.uniform(1 / 24, 1 / 16) * span
        return i_beam(d, rng.uniform(0.35, 0.5) * d, rng.uniform(0.01, 0.022), rng.uniform(0.006, 0.012))

    for s in range(stories):
        col = [column(stories - s) for _ in range(2)]
        for b in range(by + 1):
            for a in range(bx + 1):
                edge = a in (0, bx) or b in (0, by)
                add(nid(s, a, b), nid(s + 1, a, b), "column", col[int(edge)])
        for b in range(by + 1):
            for a in range(bx):
                add(nid(s + 1, a, b), nid(s + 1, a + 1, b), "beam", beam(wx[a]))
        for a in range(bx + 1):
            for b in range(by):
                add(nid(s + 1, a, b), nid(s + 1, a, b + 1), "beam", beam(wy[b]))
    if mat_name == "steel":
        kind = rng.choice(["none", "x", "single"], p=[0.4, 0.35, 0.25])
        if kind != "none":
            sec = box(rng.uniform(0.12, 0.25), rng.uniform(0.006, 0.012))
            # one braced bay on each outer face, the same bay in every story
            faces = [("x", b, int(rng.integers(bx))) for b in (0, by)] + \
                    [("y", a, int(rng.integers(by))) for a in (0, bx)]
            for s in range(stories):
                for d, line, bay in faces:
                    p = (lambda k, q: nid(k, q, line)) if d == "x" else (lambda k, q: nid(k, line, q))
                    add(p(s, bay), p(s + 1, bay + 1), "brace", sec, (1, 1), True)
                    if kind == "x":
                        add(p(s, bay + 1), p(s + 1, bay), "brace", sec, (1, 1), True)
    q = rng.uniform(300.0, 900.0) if mat_name == "steel" else rng.uniform(600.0, 1200.0)  # kg per m^2 of floor
    nodal_mass = {}
    tx = lambda a: 0.5 * ((wx[a - 1] if a > 0 else 0.0) + (wx[a] if a < bx else 0.0))
    ty = lambda b: 0.5 * ((wy[b - 1] if b > 0 else 0.0) + (wy[b] if b < by else 0.0))
    for s in range(1, stories + 1):
        for a in range(bx + 1):
            for b in range(by + 1):
                nodal_mass[str(nid(s, a, b))] = q * tx(a) * ty(b) * (0.6 if s == stories else 1.0)
    for node in rng.choice(list(nodal_mass), size=int(rng.integers(0, 3)), replace=False):
        nodal_mass[node] += rng.uniform(5e3, 5e4)  # equipment
    E_ref = max(m["E"] * m["A"] for m in members)
    slabs = slab_members(nodes, range(1, stories + 1), xs, ys, nid, 1.0, 100.0 * E_ref)
    return dict(name=f"building_s{stories}_b{bx}x{by}_{mat_name}", family="building", nodes=nodes,
                supports=supports, members=members, slabs=slabs, nodal_mass=nodal_mass, story_of_node=story_of_node)


def assign_faces(frame):
    # face of every brace from its end coordinates: E/W = lines of constant y, S/N = lines of constant x
    xy = np.asarray(frame["nodes"])[:, :2]
    lo, hi = xy.min(0), xy.max(0)
    for m in frame["members"]:
        if m["type"] != "brace" or "face" in m:
            continue
        a, b = xy[m["i"]], xy[m["j"]]
        if abs(a[1] - b[1]) < 1e-9:
            m["face"] = "E" if abs(a[1] - lo[1]) < 1e-9 else ("W" if abs(a[1] - hi[1]) < 1e-9 else "I")
        else:
            m["face"] = "S" if abs(a[0] - lo[0]) < 1e-9 else ("N" if abs(a[0] - hi[0]) < 1e-9 else "I")
    return frame


def actual(rng, frame, finetune=False):
    """The actual structure: stiffness correction factors c (story, member type and member scatter), story masses, floor
    stiffness and modal damping, and with finetune the further modeling errors of the fine-tuning (widen)."""
    stories = max(frame["story_of_node"].values())
    s_story = rng.uniform(0.8, 1.3, stories + 1)
    s_type = {t: rng.uniform(0.8, 1.3) for t in ("column", "beam", "brace")}
    c = np.array([s_story[story_of(frame, e)] * s_type[m["type"]] * np.exp(rng.normal(0, 0.05))
                  for e, m in enumerate(frame["members"])])
    c = np.clip(c, C_BINS[0], C_BINS[-1])
    mass = rng.uniform(0.9, 1.1, stories + 1)
    scale = lambda dct: {n: v * mass[frame["story_of_node"][n]] for n, v in dct.items()}
    true = dict(frame, nodal_mass=scale(frame.get("nodal_mass", {})), nodal_mass_h=scale(frame.get("nodal_mass_h", {})),
                nodal_mass_v=scale(frame.get("nodal_mass_v", {})))
    s_slab = 10 ** rng.uniform(-1.5, 0.0)
    true["slabs"] = [dict(s, A=s["A"] * s_slab) for s in frame.get("slabs", [])]
    # bolted steel lattice towers are lightly damped
    lo, hi = (0.002, 0.02) if frame.get("family") == "tower2" else (0.005, 0.05)
    zeta0 = 10 ** rng.uniform(np.log10(lo), np.log10(hi))
    if finetune:
        c, true = widen(rng, frame, c, true)
    return c, true, zeta0


def widen(rng, frame, c, true):
    """Modeling errors of the fine-tuning samples, drawn in this order: brace factors, semi-rigid beam ends, flexible
    supports, eccentric floor masses, floor inertia, and the contribution of the braces to the lateral stiffness (frame
    members, all braces, the braces of each face)."""
    # bolt slip and initial sag: a stiffness factor per brace, part of the correction factor c
    c = c * np.array([rng.uniform(0.5, 1.2) if m["type"] == "brace" else 1.0 for m in frame["members"]])
    c = np.clip(c, C_BINS[0], C_BINS[-1])
    # semi-rigid connections: fixity of the bending rotations at both ends of every beam
    true["members"] = [dict(m, fix=(rng.uniform(0.05, 1.0), rng.uniform(0.05, 1.0)))
                       if m["type"] == "beam" and not any(m.get("release", (0, 0))) else m
                       for m in true["members"]]
    # flexible supports: rotational springs about the horizontal axes, kappa times 4 E I / h of the member above,
    # kappa log-uniform in 0.3-30 for the structure with a spread of 30 % between supports
    kappa = 10 ** rng.uniform(np.log10(0.3), np.log10(30.0))
    sup, springs = {}, {}
    for n, flags in true["supports"].items():
        above = [m for m in true["members"] if n in (str(m["i"]), str(m["j"])) and m["type"] != "brace"]
        if not above:
            sup[n] = flags
            continue
        m = above[0]
        h = np.linalg.norm(np.asarray(frame["nodes"][m["j"]]) - np.asarray(frame["nodes"][m["i"]]))
        k = kappa * np.exp(rng.normal(0, 0.3)) * 4 * m["E"] * 0.5 * (m["Iy"] + m["Iz"]) / h
        sup[n] = [flags[0], flags[1], flags[2], 0, 0, flags[5]]
        springs[n] = [0.0, 0.0, 0.0, k, k, 0.0]
    true["supports"], true["support_springs"] = sup, springs
    for key in ("nodal_mass_h", "nodal_mass"):
        if true.get(key):
            true[key] = eccentric(rng, frame, true[key])
    true = floor_inertia(rng, frame, true)
    f = rng.uniform(0.6, 1.0)
    c = c * np.array([1.0 if m["type"] == "brace" else f for m in frame["members"]])
    b = rng.uniform(1.0, 1.6)
    c = c * np.array([b if m["type"] == "brace" else 1.0 for m in frame["members"]])
    fb = {face: rng.uniform(0.7, 1.4) for face in sorted({m.get("face") for m in frame["members"]} - {None})}
    c = c * np.array([fb.get(m.get("face"), 1.0) if m["type"] == "brace" else 1.0 for m in frame["members"]])
    return np.clip(c, C_BINS[0], C_BINS[-1]), true


def eccentric(rng, frame, masses, limit=0.05):
    # horizontal masses of every level reweighted linearly in plan so that their centre moves by up to limit times the
    # plan size in x and y, total kept
    out = dict(masses)
    xy = np.asarray(frame["nodes"])[:, :2]
    for s in sorted({frame["story_of_node"][n] for n in masses}):
        lev = [n for n in masses if frame["story_of_node"][n] == s and masses[n] > 0]
        if len(lev) < 2:
            continue
        m = np.array([masses[n] for n in lev])
        p = xy[[int(n) for n in lev]]
        c = (m[:, None] * p).sum(0) / m.sum()
        size = np.ptp(xy[[int(n) for n, lv in frame["story_of_node"].items() if lv == s]], axis=0)
        w = np.ones(len(lev))
        for a in (0, 1):
            var = float(m @ (p[:, a] - c[a]) ** 2)
            if var > 0:
                w += rng.uniform(-limit, limit) * size[a] * m.sum() / var * (p[:, a] - c[a])
        w = np.clip(w, 0.2, None)
        w *= m.sum() / float(m @ w)
        for n, x in zip(lev, w):
            out[n] = masses[n] * x
    return out


def floor_inertia(rng, frame, true):
    """Plan distribution of the floor mass (rotary inertia about the vertical axis) and rotary inertia of the floor
    plates about the horizontal axes at the floor joints (local modes of the floors)."""
    h = dict(true.get("nodal_mass_h", {}))
    rot = rng.uniform(0.6, 1.2)
    stories = max(frame["story_of_node"].values())
    for s in range(1, stories + 1):
        lev = [n for n in h if frame["story_of_node"][n] == s]
        if len(lev) < 2:
            continue
        cen = max(lev, key=h.get)
        tot = sum(h[n] for n in lev)
        edge = sum(h[n] for n in lev if n != cen)
        k = min(rot, 0.95 * tot / edge)
        for n in lev:
            if n != cen:
                h[n] *= k
        h[cen] = tot - k * edge
    # plates turning with the joints: J = m r^2 at every floor joint, m = floor mass per joint
    r = rng.uniform(0.0, 0.35)
    jr = {}
    for s in range(1, stories + 1):
        joints = [n for n, lv in frame["story_of_node"].items() if lv == s]
        m = sum(v for n, v in h.items() if frame["story_of_node"][n] == s) / len(joints)
        for n in joints:
            jr[n] = m * (r * rng.uniform(0.5, 1.5)) ** 2
    return dict(true, nodal_mass_h=h, nodal_inertia_r=jr)


def damage(rng, frame, loss=0.0):
    """Stiffness ratios d (1 undamaged, 0.02 removed); columns and beams keep at least 0.2. With probability loss one to
    three braces are removed anywhere, otherwise a damage scenario is drawn from six kinds."""
    ne = len(frame["members"])
    d = np.ones(ne)
    braces = [e for e, m in enumerate(frame["members"]) if m["type"] == "brace"]
    if loss > 0 and braces and rng.random() < loss:
        d[rng.choice(braces, size=min(int(rng.integers(1, 4)), len(braces)), replace=False)] = 0.02
        return d
    kinds = ["none", "sparse", "braces", "multi", "global", "mixed"]
    p = np.array([0.08, 0.27, 0.35, 0.12, 0.06, 0.12]) if braces else np.array([0.1, 0.45, 0.0, 0.2, 0.1, 0.15])
    kind = rng.choice(kinds, p=p / p.sum())
    if kind in ("sparse", "mixed"):
        hit = rng.choice(ne, size=min(int(rng.integers(1, 6)), ne), replace=False)
        d[hit] = rng.uniform(0.2, 0.9, len(hit))
    if kind == "multi":
        hit = rng.choice(ne, size=min(int(rng.integers(5, 13)), ne), replace=False)
        d[hit] = rng.uniform(0.2, 0.9, len(hit))
    if kind == "global":
        d[:] = rng.uniform(0.85, 1.0)
    if kind in ("braces", "mixed") and braces:
        # a random pattern: a set of faces x stories x bays, braces removed or partly damaged
        faces = sorted({frame["members"][e].get("face", "") for e in braces})
        stories = sorted({story_of(frame, e) for e in braces})
        pick_f = set(rng.choice(faces, size=int(rng.integers(1, len(faces) + 1)), replace=False))
        # slender towers: one to three levels
        top = min(3, len(stories)) if frame.get("family") == "tower2" else len(stories)
        pick_s = set(rng.choice(stories, size=int(rng.integers(1, top + 1)), replace=False))
        frac = rng.choice([1.0, 0.5, 0.3])
        removal = rng.random() < 0.7
        for e in braces:
            if frame["members"][e].get("face", "") in pick_f and story_of(frame, e) in pick_s and rng.random() < frac:
                d[e] = 0.02 if removal else rng.uniform(0.2, 0.8)
        if rng.random() < 0.03:  # all braces removed (a braced frame turned into a moment frame)
            d[braces] = 0.02
    floor = np.array([0.02 if m["type"] == "brace" else 0.2 for m in frame["members"]])
    return np.maximum(d, floor)
