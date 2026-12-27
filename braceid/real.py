"""The two monitored structures: design models, sensors, removed braces, and the tests made of their records.

  IASC-ASCE Phase II frame (UBC 2002 tests): the space frame of the benchmark model (cal_model.m of DesignSafe
      PRJ-6393) with the floor masses of the tests, twelve accelerometers, configuration 1 (healthy) and 2-7 under
      hammer, shaker and ambient excitation
  LUMO lattice tower: the Abaqus model of the healthy tower merged into one member per joint-to-joint segment, 18
      accelerometers, records of ten minutes

  python -m braceid.real [--sets ubc lumo-one ...] [--procs 6]

A test holds the design model, the removed braces and the identified modes of a current and of a healthy state, in the
two lists of modal_id.kept (meas and meas_h: low, high and high_h). Several records of a state enter as their mean
cross-spectrum. The sets of tests are written to DERIVED/tests/<set>.pkl:

  ubc           configurations 2-7 against configuration 1 under the three excitations
  ubc-mirror    the same records reflected about the plane of symmetry of the frame normal to x
  lumo-one      one record of the tower with one brace removed, against six healthy records
  lumo-three    three such records, against six healthy records
  lumo-six      six such records, against six healthy records
  lumo-healthy  one healthy record against six earlier healthy records
  lumo-cases    the example records of the six damage cases (one brace or the three braces of a level removed): each of
                the five damaged records and all five together, against the five healthy records

The healthy records of a test are those nearest in temperature to its current records (lumo_tests)."""
import argparse
import copy
import glob
import json
import os
import pickle
import warnings
from multiprocessing import Pool

import h5py
import numpy as np
import scipy.io as sio
import scipy.signal as sg

from braceid import config, frames, modal_id
from braceid.fem import NDF

# UBC frame: bay width and story height [m], floor masses of the tests [kg], sections (B100x9, S75x11, L25x25x3)
L, H = 1.25, 0.9
UBC_MASS = {1: 4078.0, 2: 4078.0, 3: 4078.0, 4: 3078.0}
SECTIONS = {"column": dict(A=1.133e-3, Iz=1.97e-6, Iy=0.664e-6, J=1.3e-8, cy=0.050, cz=0.050),
            "beam": dict(A=1.430e-3, Iz=1.22e-6, Iy=0.249e-6, J=3.0e-8, cy=0.038, cz=0.032),
            "brace": dict(A=0.141e-3, Iz=0.0, Iy=0.0, J=0.0, cy=0.0125, cz=0.0125)}
# mean squared distance of the four floor plates from the floor center [m^2] (exp_setup.pdf of the tests)
PLATE_R2 = float(np.mean([(x - 1.25) ** 2 + (y - 1.25) ** 2 for x, y in
                          ((0.680, 0.663), (0.677, 2.08), (1.92, 0.827), (1.95, 1.93))]))
UBC_CONFIGS = range(1, 8)
UBC_FILES = {"hammer": ("Hammer/shm{:02d}h1.mat", "Hammer/shm{:02d}h2.mat"),
             "shaker": ("Shaker/Random/shm{:02d}s.mat",), "ambient": ("Ambient/shm{:02d}a.mat",)}
# channels (0-based) of floors 1-4: N/S at the west end, E/W at the center, N/S at the east end
UBC_CHANNELS = [(3, 4, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14)]
# the east-end N/S channels of the hammer and ambient records have the opposite sign of the shaker records: their
# first N/S translation is anti-phase between the two faces and the torsion in phase
UBC_FLIP = {"hammer": [2, 5, 8, 11], "ambient": [2, 5, 8, 11], "shaker": []}
# distance of the E/W accelerometers of floors 1-4 from the floor centers along x [m] (exp_setup.pdf), configurations
# 1-5 and from 6 on
UBC_OFFSET = ((-0.25, -0.23, -0.21, -0.26), (-0.24, -0.24, -0.22, -0.19))

LUMO_CASES = [f"dam{lev}_{kind}" for lev in (3, 4, 6) for kind in ("010", "111")]
LUMO_SETS = {"lumo-one": 1, "lumo-three": 3, "lumo-six": 6}     # current records of a test
N_HEALTHY, N_LAST = 6, 33                                # healthy records of a test; tests without damage per case
LUMO_CHANNELS = [f"accel{k:02d}{d}" for k in range(1, 10) for d in "xy"]
LUMO_FACES = ("12", "23", "31")
# mid-height of the removable braces of the damage levels DAM1-6 [m] (LUMO readme, Fig. 1)
DAM_Z = {1: 8.3, 2: 7.1, 3: 4.9, 4: 3.7, 5: 1.9, 6: 0.7}


def parse_cal_model(path):
    # nodes and elements of the benchmark model, read as text from the function getNEP of cal_model.m
    text = open(path, encoding="latin-1").read()
    body = text[text.index("function [node,elem,prop,L,H]=getNEP"):]
    block = lambda name: body[body.index(name) + len(name): body.index("];", body.index(name))].strip().splitlines()
    value = lambda c: np.prod([{"L": L, "H": H}.get(t) or float(t) for t in c.split("*")]) if c != "0" else 0.0
    nodes = np.array([[value(c) for c in line.split()[:3]] for line in block("node=[")])
    elems = [[int(v) for v in line.split()] for line in block("elem=[") if line.strip()]
    return nodes, elems


def ubc_frame():
    nodes, elems = parse_cal_model(f"{config.DATA}/ubc/cal_model.m")
    lev = np.round(nodes[:, 2] / H).astype(int)
    members = []
    for number, (a, b, *_) in enumerate(elems, start=1):
        r = (number - 1) % 29  # per story: 9 columns, 12 beams, 8 braces
        kind = "column" if r < 9 else ("beam" if r < 21 else "brace")
        m = dict(i=a - 1, j=b - 1, type=kind, E=2.0e11, G=2.0e11 / 2.6, rho=7800.0,
                 release=[1, 1] if kind == "brace" else [0, 0], release_torsion=kind == "brace", **SECTIONS[kind])
        if kind == "brace":
            # E / W: y = 0 / 2L, S / N: x = 0 / 2L
            pa, pb = nodes[a - 1], nodes[b - 1]
            m["face"] = ("E" if pa[1] < 1e-9 else "W") if abs(pa[1] - pb[1]) < 1e-9 else ("S" if pa[0] < 1e-9 else "N")
        members.append(m)
    # the rigid floor carries translations only: its rotary inertia (four plates of about 150 x 60 cm) is given by
    # splitting the horizontal mass between the center node and the four edge midpoints at distance L
    w = (PLATE_R2 + (1.5**2 + 0.6**2) / 12) / (4 * L**2)
    at = lambda s, x, y: int(np.flatnonzero((np.abs(nodes[:, 0] - x) < 1e-9) & (np.abs(nodes[:, 1] - y) < 1e-9)
                                           & (lev == s))[0])
    horiz, vert = {}, {}
    for s in range(1, 5):
        horiz[str(at(s, L, L))] = UBC_MASS[s] * (1 - 4 * w)
        for x, y in ((0, L), (2 * L, L), (L, 0), (L, 2 * L)):
            horiz[str(at(s, x, y))] = UBC_MASS[s] * w
        floor = np.flatnonzero(lev == s)
        for k in floor:
            vert[str(int(k))] = UBC_MASS[s] / len(floor)
    xs, ys = np.unique(np.round(nodes[:, 0], 9)), np.unique(np.round(nodes[:, 1], 9))
    nid = lambda s, a, b: at(s, xs[a], ys[b])
    E_ref = max(m["E"] * m["A"] for m in members)
    return dict(name="ubc", family="lab", nodes=nodes, members=members,
                slabs=frames.slab_members(nodes, range(1, 5), xs, ys, nid, 1.0, 100.0 * E_ref),
                nodal_mass={}, nodal_mass_h=horiz, nodal_mass_v=vert,
                supports={str(n): [1] * 6 for n in np.flatnonzero(lev == 0)},
                story_of_node={str(n): int(lev[n]) for n in range(len(nodes))})


def ubc_sensors(frame):
    # floors 1-4: N/S (x) at the middle of the west face, E/W (y) at the center, N/S at the middle of the east face
    nodes = frame["nodes"]
    lev = np.array([frame["story_of_node"][str(n)] for n in range(len(nodes))])
    at = lambda s, x, y: int(np.flatnonzero((np.abs(nodes[:, 0] - x) < 1e-9) & (np.abs(nodes[:, 1] - y) < 1e-9)
                                           & (lev == s))[0])
    n = np.array([at(s, L, y) for s in range(1, 5) for y in (2 * L, L, 0.0)])
    d = np.array([0, 1, 0] * 4)
    return n, d, NDF * n + d


def ubc_removed(frame, cfg):
    """Braces removed in a configuration: 2 the east face, 3-5 the south bay of the east face in every story, in
    stories 1 and 4 and in story 1, 6 both braces of story 2 of the north face, 7 all braces."""
    out = []
    for e, m in enumerate(frame["members"]):
        if m["type"] != "brace":
            continue
        s = frames.story_of(frame, e)
        se = m["face"] == "E" and max(frame["nodes"][m["i"]][0], frame["nodes"][m["j"]][0]) <= L + 1e-9
        if (cfg == 2 and m["face"] == "E") or (cfg == 3 and se) or (cfg == 4 and se and s in (1, 4)) \
                or (cfg == 5 and se and s == 1) or (cfg == 6 and m["face"] == "N" and s == 2) or cfg == 7:
            out.append(e)
    return out


def ubc_record(path, kind):
    m = sio.loadmat(path)
    d, fs = m["dasy"][0, 0], float(m["fsdasy"][0, 0])
    y = np.stack([np.asarray(d[f"DA{c + 1:02d}"]).ravel() for fl in UBC_CHANNELS for c in fl])
    y = y - y.mean(1, keepdims=True)
    y[UBC_FLIP[kind]] *= -1
    # one-sample sensor faults (hammer 4 h2, hammer 5 h1, ambient 8): far above the 99.9 % level of their channel
    a = np.abs(y)
    bad = a > 100.0 * np.quantile(a, 0.999, axis=1, keepdims=True)
    y[bad] = 0.5 * (np.roll(y, 1, 1) + np.roll(y, -1, 1))[bad]
    return y, fs


def centered(m, cfg):
    """The modes of the frame with the E/W channels moved to the floor centers. A floor moves as a rigid plate, so the
    motion of the center is that of the sensor less its distance times the rotation of the floor, which the two N/S
    channels of the floor give."""
    P = m["phi"].copy()
    for s, dx in enumerate(UBC_OFFSET[cfg > 5]):
        west, center, east = 3 * s, 3 * s + 1, 3 * s + 2
        P[center] -= dx * (P[east] - P[west]) / (2 * L)
    return dict(m, phi=P)


def mirror(frame, axis=0):
    """Members and sensor signs of the frame reflected about its middle plane normal to an axis: the member at the
    reflected place of every member, and -1 for the sensors along the axis."""
    X = np.asarray(frame["nodes"])
    Y = X.copy()
    Y[:, axis] = X[:, axis].min() + X[:, axis].max() - X[:, axis]
    node = [int(np.argmin(np.linalg.norm(X - y, axis=1))) for y in Y]
    at = {frozenset((m["i"], m["j"])): e for e, m in enumerate(frame["members"])}
    member = [at[frozenset((node[m["i"]], node[m["j"]]))] for m in frame["members"]]
    return np.array(member), np.where(ubc_sensors(frame)[1] == axis, -1.0, 1.0)


def state_peaks(records, nperseg, band, ambient):
    """Peaks of the mean cross-spectrum of the records [(y, fs), ...] of one state. Under ambient excitation, those
    with a median kurtosis below 2 over the records are harmonics of machinery and are taken out."""
    G = 0.0
    for y, fs in records:
        f, g = modal_id.record_csd(y, fs, nperseg, band[1])
        G = G + g / len(records)
    pk = modal_id.peaks(f, G, *band, close=True)
    if ambient:
        # the fast form of the kurtosis finds the candidates, and the filtered records decide
        test = lambda modes, fast: np.median(
            [modal_id.peak_kurtosis(y, fs, f[1] - f[0], modes, fast) for y, fs in records], 0)
        near = [m for m, k in zip(pk, test(pk, True)) if k < 2.5]
        tones = [m["f"] for m, k in zip(near, test(near, False)) if k < 2.0]
        pk = modal_id.peaks(f, G, *band, exclude=tones, close=True)
    return pk


def ubc_tests():
    fr = ubc_frame()
    sens, band = ubc_sensors(fr), modal_id.design_band(fr)
    out = []
    for kind in UBC_FILES:
        modes = {}
        for cfg in UBC_CONFIGS:
            records = [ubc_record(f"{config.DATA}/ubc/{name.format(cfg)}", kind) for name in UBC_FILES[kind]]
            # one set of peaks per record (hammer: impacts in x and in y), merged in modal_id.kept
            lists = modal_id.kept([state_peaks([r], 16384 if r[1] > 500 else 4096, band, kind == "ambient")
                                   for r in records])
            modes[cfg] = [centered(modal_id.as_measurement(m, *sens), cfg) for m in lists]
        out += [dict(frame=fr, family="lab", excitation=kind, config=c, removed=ubc_removed(fr, c), meas=modes[c][0],
                     high=modes[c][1], meas_h=modes[1][0], high_h=modes[1][1]) for c in UBC_CONFIGS[1:]]
    return out


def mirrored(tests):
    member, sign = mirror(tests[0]["frame"])
    turn = lambda m: dict(m, phi=m["phi"] * sign[:, None])
    return [dict(t, removed=[int(member[e]) for e in t["removed"]],
                 **{k: turn(t[k]) for k in ("meas", "meas_h", "high", "high_h")}) for t in tests]


def abaqus(path):
    """Parts, nodes, B31 elements, sections, masses, instances, ties and boundary conditions of an Abaqus input."""
    blocks = []
    for line in open(path, encoding="latin-1"):
        line = line.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            head = [c.strip() for c in line[1:].split(",")]
            opt = {}
            for c in head[1:]:
                k, _, v = c.partition("=")
                opt[k.strip().lower()] = v.strip()
            blocks.append((head[0].lower(), opt, []))
        else:
            blocks[-1][2].append([c.strip() for c in line.split(",") if c.strip()])
    m = dict(nodes={}, b31={}, pset={}, aset={}, section={}, pmass={}, amass={}, inst={}, surf={}, tie=[], bc=[])
    part = False
    for kw, opt, rows in blocks:
        if kw in ("part", "end part"):
            part = kw == "part"
        elif kw == "node" and part:
            for r in rows:
                m["nodes"][int(r[0])] = np.array([float(v) for v in r[1:4]])
        elif kw == "element" and opt["type"].lower() == "b31":
            for r in rows:
                m["b31"][int(r[0])] = (int(r[1]), int(r[2]))
        elif kw == "element" and opt["type"].lower() == "mass":
            # part: node number; assembly: "instance.node"
            m["pmass" if part else "amass"][opt["elset"]] = [[r[1]] for r in rows]
        elif kw == "mass":
            for r in (m["pmass"] if part else m["amass"])[opt["elset"]]:
                r.append(float(rows[0][0]))
        elif kw in ("nset", "elset"):
            ids = [int(v) for r in rows for v in r]
            if "generate" in opt:
                ids = list(range(ids[0], ids[1] + 1, ids[2]))
            if part:
                m["pset"][(kw, opt[kw])] = ids
            else:
                m["aset"][(kw, opt[kw])] = (opt.get("instance"), ids)
        elif kw == "beam section":
            m["section"][opt["elset"]] = (opt["section"].upper(), [float(v) for v in rows[0]])
        elif kw == "instance":
            m["inst"][opt["name"]] = (np.array([float(v) for v in rows[0]]) if rows else np.zeros(3),
                                      [float(v) for v in rows[1]] if len(rows) > 1 else None)
        elif kw == "surface":
            m["surf"][opt["name"]] = rows[0][0]
        elif kw == "tie":
            m["tie"] += [tuple(r[:2]) for r in rows]
        elif kw == "density":
            m["rho"] = float(rows[0][0])
        elif kw == "elastic":
            m["E"], m["nu"] = float(rows[0][0]), float(rows[0][1])
        elif kw == "boundary":
            m["bc"] += [(r[0], int(r[1]), int(r[2]) if len(r) > 2 else int(r[1])) for r in rows]
    return m


def place(X, t, rot):
    # *Instance: translation first, then rotation by rot[6] degrees about the axis through a = rot[:3], b = rot[3:6]
    X = X + t
    if rot is None:
        return X
    a, b, th = np.array(rot[:3]), np.array(rot[3:6]), np.radians(rot[6])
    k = (b - a) / np.linalg.norm(b - a)
    v = X - a
    return a + v * np.cos(th) + np.cross(k, v) * np.sin(th) + (v @ k)[:, None] * k * (1 - np.cos(th))


def mesh(path):
    """All B31 elements of the three tower segments on merged nodes (the tied flange joints coincide)."""
    from scipy.spatial import cKDTree
    m = abaqus(path)
    ids = sorted(m["nodes"])
    X0 = np.array([m["nodes"][k] for k in ids])
    inst = list(m["inst"])
    key = [(s, k) for s in inst for k in ids]
    xyz = np.concatenate([place(X0, *m["inst"][s]) for s in inst])
    parent = np.arange(len(xyz))

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for a, b in sorted(cKDTree(xyz).query_pairs(1e-6)):
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    root = np.array([find(a) for a in range(len(xyz))])
    tied = set()
    for slave, master in m["tie"]:
        ns, nm = (m["aset"][("nset", m["surf"][s])] for s in (slave, master))
        for p in ns[1]:
            q = [b for b in nm[1] if np.linalg.norm(xyz[key.index((ns[0], p))] - xyz[key.index((nm[0], b))]) < 1e-6]
            tied.add(frozenset((key.index((ns[0], p)), key.index((nm[0], q[0])))))
    assert tied == {frozenset((a, int(root[a]))) for a in range(len(root)) if root[a] != a}, \
        "coincident nodes differ from the tie pairs of the model"
    _, node = np.unique(root, return_inverse=True)
    at = {k: int(node[n]) for n, k in enumerate(key)}
    xyz = np.array([xyz[root == r][0] for r in np.unique(root)])
    sec = {}
    for es, (kind, dims) in m["section"].items():
        for e in m["pset"][("elset", es)]:
            sec[e] = (kind, tuple(dims))
    elems = [(s, e, at[s, a], at[s, b], sec[e]) for s in inst for e, (a, b) in sorted(m["b31"].items())]
    mass = np.zeros(len(xyz))
    for rows in m["pmass"].values():
        for nd, kg in rows:
            for s in inst:
                mass[at[s, int(nd)]] += kg
    for rows in m["amass"].values():
        for nd, kg in rows:
            s, k = nd.rsplit(".", 1)
            mass[at[s, int(k)]] += kg
    fixed = {}
    for name, d0, d1 in m["bc"]:
        s, nodes = m["aset"][("nset", name)]
        for k in nodes:
            f = fixed.setdefault(at[s, k], [0] * 6)
            for d in range(d0 - 1, d1):
                f[d] = 1
    ml = {int(name[2:]): at[s, k[0]] for (kw, name), (s, k) in m["aset"].items()
          if kw == "nset" and name.startswith("ML")}
    return dict(xyz=xyz, elems=elems, mass=mass, fixed=fixed, ml=ml, inst=inst, E=m["E"], nu=m["nu"], rho=m["rho"])


def chains(g):
    # B31 element chains between joints (degree other than 2, masses, supports, sensors)
    deg = np.bincount(np.array([[a, b] for _, _, a, b, _ in g["elems"]]).ravel(), minlength=len(g["xyz"]))
    joint = (deg != 2) | (g["mass"] > 0)
    joint[list(g["fixed"]) + list(g["ml"].values())] = True
    adj = {}
    for k, (_, _, a, b, _) in enumerate(g["elems"]):
        adj.setdefault(a, []).append((b, k))
        adj.setdefault(b, []).append((a, k))
    seen, out = set(), []
    for s in np.flatnonzero(joint):
        for nb, k in adj[s]:
            if k in seen:
                continue
            path, ks = [s, nb], [k]
            seen.add(k)
            while not joint[path[-1]]:
                (nxt, k2), = [(n2, k2) for n2, k2 in adj[path[-1]] if k2 not in seen]
                seen.add(k2)
                ks.append(k2)
                path.append(nxt)
            out.append((path, ks))
    return out, np.flatnonzero(joint)


def tower(path):
    """The LUMO tower as a frame: legs (PIPE 30 x 3 mm) = columns, horizontals = beams and diagonals = braces (CIRC
    10 mm), rigid joints as in the Abaqus model, the Abaqus point masses as joint masses. Nodes are ordered by height
    and leg, members by height, type and leg or face; the story of a node is the number of horizontal levels at or
    below it. Also the sensor nodes of ML1-ML9 and the removable brace of every DAM level and face."""
    g = mesh(path)
    xyz, E, rho = g["xyz"], g["E"], g["rho"]
    G = E / (2 * (1 + g["nu"]))
    ch, joint = chains(g)
    # legs: plan positions of the vertical members; leg 1 carries the sensors, leg 2 at +y, leg 3 at -y
    vert = [p for p, ks in ch if abs(xyz[p[0], 2] - xyz[p[-1], 2]) > 1e-6 and
            np.linalg.norm(xyz[p[0], :2] - xyz[p[-1], :2]) < 1e-6]
    plan = np.unique(np.round([xyz[p[0], :2] for p in vert], 6), axis=0) + 0.0
    one = int(np.argmin(np.linalg.norm(plan - xyz[g["ml"][1], :2], axis=1)))
    rest = sorted(set(range(len(plan))) - {one}, key=lambda k: -plan[k, 1])
    plan = plan[[one] + rest]
    leg_of = lambda n: int(np.argmin(np.linalg.norm(plan - xyz[n, :2], axis=1))) + 1
    order = sorted(joint, key=lambda n: (round(xyz[n, 2], 6), leg_of(n)))
    new = {int(n): k for k, n in enumerate(order)}
    nodes = np.round(xyz[order], 9) + 0.0  # rotation round-off (1e-17) and -0.0
    members = []
    for p, ks in ch:
        (kind, dims), = {g["elems"][k][4] for k in ks}
        a, b = xyz[p[0]], xyz[p[-1]]
        i, j = sorted((new[int(p[0])], new[int(p[-1])]), key=lambda n: (round(nodes[n, 2], 6), leg_of(order[n])))
        typ = "column" if kind == "PIPE" else ("beam" if abs(a[2] - b[2]) < 1e-6 else "brace")
        # Abaqus PIPE (outer radius, wall) and CIRC (radius); circular, so Iy = Iz and J = 2 I
        r, ri = dims[0], dims[0] - dims[1] if kind == "PIPE" else 0.0
        I = np.pi / 4 * (r**4 - ri**4)
        mem = dict(i=i, j=j, type=typ, E=E, G=G, rho=rho, release=[0, 0], release_torsion=False,
                   A=np.pi * (r**2 - ri**2), Iz=I, Iy=I, J=2 * I, cy=r, cz=r)
        if typ == "column":
            mem["leg"] = leg_of(order[i])
        else:
            pair = {leg_of(order[i]), leg_of(order[j])}
            mem["face"] = next(f for f in LUMO_FACES if {int(f[0]), int(f[1])} == pair)
        members.append(mem)
    rank = {"column": 0, "beam": 1, "brace": 2}
    low = lambda m: round(min(nodes[m["i"], 2], nodes[m["j"], 2]), 6)
    members = sorted(members, key=lambda m: (low(m), rank[m["type"]], str(m.get("leg", m.get("face")))))
    for m in members:
        m.pop("leg", None)
    levels = np.unique(np.round([nodes[m[k], 2] for m in members if m["type"] == "beam" for k in "ij"], 6))
    story = {str(n): int(np.sum(levels <= nodes[n, 2] + 1e-6)) for n in range(len(nodes))}
    frame = dict(name="lumo", family="tower2", nodes=nodes, members=members, slabs=[],
                 nodal_mass={str(new[int(n)]): float(g["mass"][n]) for n in np.flatnonzero(g["mass"] > 0)},
                 nodal_mass_h={}, nodal_mass_v={}, supports={str(new[n]): f for n, f in g["fixed"].items()},
                 story_of_node=story)
    sens = np.array([new[g["ml"][k]] for k in range(1, 10) for _ in "xy"])
    dam = {}
    for k, z in DAM_Z.items():
        hit = [e for e, m in enumerate(members) if m["type"] == "brace" and
               abs(0.5 * (nodes[m["i"], 2] + nodes[m["j"], 2]) - z) < 0.1]
        dam[k] = {f: next(e for e in hit if members[e]["face"] == f) for f in LUMO_FACES}
    return frame, sens, dam


_TOWER = {}


def lumo_frame():
    """The LUMO frame and its sensors (nodes, directions, dofs): x and y at ML1-ML9 on leg 1."""
    if not _TOWER:
        _TOWER["frame"], sens, _TOWER["dam"] = tower(f"{config.DATA}/lumo/lumo_fem_healthy.inp")
        _TOWER["sens"] = (sens, np.array([0, 1] * 9), NDF * sens + np.array([0, 1] * 9))
    return copy.deepcopy(_TOWER["frame"]), _TOWER["sens"]


def lumo_removed(case):
    # dam<level>_<faces 12, 23, 31>: "111" all three braces of the level, "010" the brace between legs 2 and 3
    lumo_frame()
    lev, kind = int(case[3]), case.split("_")[1]
    return [_TOWER["dam"][lev][f] for f, on in zip(LUMO_FACES, kind) if on == "1"]


def lumo_record(path):
    # accelerations (18, n) [m/s^2] and sampling rate; the example records are MATLAB 5 files, the others MATLAB 7.3
    if h5py.is_hdf5(path):
        with h5py.File(path) as f:
            D = f["Dat"]
            names = ["".join(map(chr, np.ravel(f[r][()]))) for r in np.ravel(D["ChannelNames"][()])]
            y, fs = D["Data"][()], float(np.ravel(D["Fs"][()])[0])
    else:
        D = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["Dat"]
        names, y, fs = [str(c) for c in D.ChannelNames], np.asarray(D.Data).T, float(D.Fs)
    y = np.asarray(y[[names.index(c) for c in LUMO_CHANNELS]], float) * 9.81
    return y - y.mean(1, keepdims=True), fs


def identify_lumo(paths):
    # the records of one state decimated to above four times the band edge
    band, records = modal_id.design_band(lumo_frame()[0]), []
    for p in paths:
        y, fs = lumo_record(p)
        q = int(fs // (4 * band[1]))
        records.append((sg.decimate(y, q, ftype="fir", zero_phase=True, axis=1), fs / q))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return modal_id.kept([state_peaks(records, 32768, band, True)])


def lumo_tests(name):
    """The tests of a set as (case, current records, healthy records). lumo_records.json holds the records of the three
    cases with one brace removed and their median temperatures. The current records are taken in time order without
    overlap, and each brings its share of the healthy records of the case, the nearest in temperature that the test
    does not have yet. For lumo-healthy, the last healthy records of a case are the current ones."""
    if name == "lumo-cases":
        files = lambda c, state: sorted(glob.glob(f"{config.DATA}/lumo/{c}/*{state}*/*.mat"))
        return [(c, cur, files(c, "Healthy")) for c in LUMO_CASES
                for cur in [[p] for p in files(c, "DAM")] + [files(c, "DAM")]]
    with open(f"{os.path.dirname(__file__)}/lumo_records.json") as f:
        cases = json.load(f)
    n, out = LUMO_SETS.get(name, 1), []
    for case, r in cases.items():
        healthy, current = r["healthy"], r["damaged"]
        if name == "lumo-healthy":
            last = sorted(healthy)[-N_LAST:]
            healthy, current = {h: T for h, T in healthy.items() if h not in last}, {h: healthy[h] for h in last}
        names = sorted(current)
        for j in range(0, len(names) - n + 1, n):
            left, ref = dict(healthy), []
            for c in names[j:j + n]:
                for h in sorted(left, key=lambda h: abs(left[h] - current[c]))[:N_HEALTHY // n]:
                    ref.append(h)
                    del left[h]
            out.append((case, *([f"{config.DATA}/lumo/records/{k}.mat" for k in ks]
                                for ks in (names[j:j + n], sorted(ref)))))
    return out


def lumo_problems(name, procs):
    fr, sens = lumo_frame()
    tests = lumo_tests(name)
    states = list(dict.fromkeys(tuple(paths) for t in tests for paths in t[1:]))
    with Pool(procs) as pool:
        lists = pool.map(identify_lumo, states, chunksize=1)
    modes = {s: [modal_id.as_measurement(m, *sens) for m in low_high] for s, low_high in zip(states, lists)}
    out = []
    for case, current, healthy in tests:
        c, h = modes[tuple(current)], modes[tuple(healthy)]
        out.append(dict(frame=fr, family="tower2", excitation="ambient", case=case, records=len(current),
                        removed=[] if name == "lumo-healthy" else lumo_removed(case), meas=c[0], high=c[1],
                        meas_h=h[0], high_h=h[1]))
    return out


SETS = ("ubc", "ubc-mirror", "lumo-cases", *LUMO_SETS, "lumo-healthy")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=SETS, choices=SETS)
    ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(f"{config.DERIVED}/tests", exist_ok=True)
    for name in args.sets:
        if name.startswith("ubc"):
            T = ubc_tests()
            T = mirrored(T) if name == "ubc-mirror" else T
        else:
            T = lumo_problems(name, args.procs)
        with open(f"{config.DERIVED}/tests/{name}.pkl", "wb") as f:
            pickle.dump(T, f, protocol=5)
        n = [np.mean([len(t[k]["f"]) for t in T]) for k in ("meas", "meas_h", "high", "high_h")]
        print("{}: {} tests, modes per state: low {:.1f} current and {:.1f} healthy, high {:.1f} and {:.1f}".format(
            name, len(T), *n), flush=True)
