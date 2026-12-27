"""Tokens of a training sample or of a test: the text prompt, one mode token per identified mode, one mode shape token
per current mode and sensor, and one member token per member of the nominal model.

Pairing: healthy modes to the lateral nominal modes (MAC and frequency), current modes to healthy modes (weaker
frequency term, since damage moves the frequencies). Entries of the member tokens from one eigensolution of the nominal
model: the fraction eta_ie of the modal strain energy of mode i in member e gives the frequency sensitivity
d log f_i / d log theta_e = eta_ie / 2, which is fitted to the measured changes in the log frequencies from the healthy
to the current state (damage) and from the nominal model to the healthy state (stiffness correction); the modal
expansion d phi_i / d theta_e = sum_j phi_j (phi_j^T K_e phi_i) / (lambda_i - lambda_j) is compared with the measured
change in the mode shapes. The samples and tests of a monitored structure also hold the second set of modes
(braceid.modal_id.kept), and their member tokens end with the damage indicators (braceid.indicators)."""
import numpy as np

from braceid import fem, frames, indicators
from braceid.modal_id import match

DIMS = (35, 12, 12)                                      # sizes: member (without damage indicators), mode shape, mode


def aligned(a, b):
    # b with the sign that agrees with a
    return b * (1.0 if a @ b >= 0 else -1.0)


def order(frame):
    # generation order: bottom story first, then columns, beams, braces, each by y then x
    keys = []
    for e, m in enumerate(frame["members"]):
        c = 0.5 * (frame["nodes"][m["i"]] + frame["nodes"][m["j"]])
        keys.append((frames.story_of(frame, e), frames.TYPES[m["type"]], round(c[1], 6), round(c[0], 6), e))
    return np.array([k[-1] for k in sorted(keys)])


def member_props(fr):
    nodes = np.asarray(fr["nodes"])
    H, W, Dp = nodes[:, 2].max(), max(nodes[:, 0].max(), 1e-9), max(nodes[:, 1].max(), 1e-9)
    xs, ys = np.unique(np.round(nodes[:, 0], 6)), np.unique(np.round(nodes[:, 1], 6))
    mem = fr["members"]
    col = np.array([m["type"] == "column" for m in mem])
    prop = lambda k: np.array([m["E"] * m[k] if k != "J" else m.get("G", m["E"] / 2.6) * m["J"] for m in mem])
    EIz, EIy, EA, GJ = prop("Iz"), prop("Iy"), prop("A"), prop("J")
    rA = np.array([m["rho"] * m["A"] for m in mem])
    ref = lambda a: np.median(a[col]) if col.any() else np.median(a)
    nm = fr.get("nodal_mass") or fr.get("nodal_mass_h", {})
    sup = fr["supports"]
    m_ref = np.median(list(nm.values())) if nm else 1.0
    lg = lambda a, e: np.log(max(a[e], 1e-30) / max(ref(a), 1e-30))
    F, story, bay, typ = [], [], [], []
    for e, m in enumerate(mem):
        p0, p1 = nodes[m["i"]], nodes[m["j"]]
        L = np.linalg.norm(p1 - p0)
        d = (p1 - p0) / L
        F.append([p0[0] / W, p0[1] / Dp, p0[2] / H, p1[0] / W, p1[1] / Dp, p1[2] / H, L / H, *d,
                  lg(EIz, e), lg(EIy, e), lg(EA, e), lg(GJ, e), lg(rA, e), m["release"][0], m["release"][1],
                  float(str(m["i"]) in sup), float(str(m["j"]) in sup),
                  np.log1p(nm.get(str(m["i"]), 0.0) / m_ref), np.log1p(nm.get(str(m["j"]), 0.0) / m_ref),
                  float(m["E"] > 1e11)])
        story.append(frames.story_of(fr, e))
        c = 0.5 * (p0 + p1)
        bay.append(int(np.searchsorted(xs, c[0] - 1e-6)) + 8 * int(np.searchsorted(ys, c[1] - 1e-6)))
        typ.append(frames.TYPES[m["type"]])
    return np.array(F), np.array(story), np.array(bay), np.array(typ), (W, Dp, H)


def nominal_modes(fr, n=30):
    # lowest n modes of the nominal model and their largest fraction of the effective mass in x or y
    K, M = fem.assemble(fr)
    free = fem.free_dofs(fr, K)
    lam, phi = fem.modes(K, M, free, min(n, len(free)))
    Mf = M[np.ix_(free, free)]
    ratio = np.max([(phi.T @ Mf @ r) ** 2 / (r @ Mf @ r) for r in (fem.influence(fr, free, c) for c in (0, 1))], 0)
    pos = -np.ones(K.shape[0], dtype=int)
    pos[free] = np.arange(len(free))
    return lam, phi, ratio, pos


def featurize(s):
    """Tokens of the training sample or test s."""
    fr, mc, mh = s["frame"], s["meas"], s["meas_h"]
    F, story, bay, typ, (W, Dp, H) = member_props(fr)
    lam, phi, ratio, pos = nominal_modes(fr)
    fn = np.sqrt(np.maximum(lam, 1e-12)) / (2 * np.pi)
    lat = np.flatnonzero(ratio > 5e-3)[:12]
    rows = pos[mc["sensor_dofs"]]
    ps = phi[rows]
    fc, pc, fh, ph = mc["f"], mc["phi"], mh["f"], mh["phi"]
    # healthy -> lateral nominal modes, current -> healthy
    hn, q_hn = match(fh, ph, fn[lat], ps[:, lat], 2.0, 0.3)
    hn = np.where(hn >= 0, lat[np.maximum(hn, 0)], -1)
    ch, q_ch = match(fc, pc, fh, ph, 0.5, 0.5)
    # code-type estimate of the first frequency, so that frequencies are scaled without the nominal model
    f_ref = 1.0 / (0.0724 * H**0.8) if fr["members"][0]["E"] > 1e11 else 1.0 / (0.0466 * H**0.9)
    lf = lambda f: np.log(f / f_ref)

    # members: sensitivities and fits from one eigensolution of the nominal model
    ne, nd = len(fr["members"]), len(lam)
    full = np.zeros((len(pos), nd))
    full[pos >= 0] = phi[pos[pos >= 0]]
    eta = np.zeros((ne, nd))
    P = np.zeros((ne, nd, nd))
    for e in range(ne):
        ke, _ = fem.element(fr, e)
        u = full[fem.dofs(fr, e)]
        P[e] = u.T @ ke @ u
        eta[e] = np.diag(P[e]) / np.maximum(lam, 1e-12)
    fit = np.zeros((ne, 5))
    d_dmg, d_cor, S_dmg, S_cor, shape_num, shape_w = [], [], [], [], np.zeros(ne), 0.0
    for i in range(len(fc)):
        h = ch[i]
        if h < 0 or hn[h] < 0:
            continue
        j = hn[h]
        d_dmg.append(np.log(fc[i] / fh[h]))
        S_dmg.append(0.5 * eta[:, j])
        # shape change, current minus healthy, all on the scale of the measured shapes (divided by the entry of
        # largest magnitude, sign included) and with the scale direction projected out
        top = ps[np.abs(ps[:, j]).argmax(), j]
        ref = ps[:, j] / top
        hh = aligned(ref, ph[:, h])
        a = aligned(hh, pc[:, i])
        r = a - hh
        r = r - (r @ ref) / max(ref @ ref, 1e-30) * ref
        if np.linalg.norm(r) > 1e-6:
            gap = lam[j] - lam
            gap[j] = np.inf
            coef = P[:, :, j] / gap[None, :]  # (ne, nd): d phi_j / d theta_e in modal coordinates
            v = (coef @ ps.T) / top  # (ne, n_sensors)
            v = v - (v @ ref)[:, None] / max(ref @ ref, 1e-30) * ref[None]
            nv = np.linalg.norm(v, axis=1)
            # damage lowers theta, so the shape moves along -v
            shape_num += np.linalg.norm(r) * (-(v @ r) / np.maximum(nv * np.linalg.norm(r), 1e-30))
            shape_w += np.linalg.norm(r)
    for h in range(len(fh)):
        if hn[h] >= 0:
            d_cor.append(np.log(fh[h] / fn[hn[h]]))
            S_cor.append(0.5 * eta[:, hn[h]])
    for k, (dv, Sv) in enumerate(((d_dmg, S_dmg), (d_cor, S_cor))):
        if dv:
            dv, Sv = np.array(dv), np.array(Sv).T  # (ne, n)
            num = Sv @ dv
            den = (Sv**2).sum(1)
            # least-squares fit of the changes with member e alone: fraction explained and factor
            fit[:, 2 * k] = num**2 / np.maximum(den * (dv @ dv), 1e-30)
            fit[:, 2 * k + 1] = np.clip(num / np.maximum(den, 1e-12), -3, 1)
    fit[:, 4] = shape_num / max(shape_w, 1e-30)
    mse = np.zeros((ne, 8))
    for i in range(min(8, len(fc))):
        h = ch[i]
        if h >= 0 and hn[h] >= 0:
            mse[:, i] = eta[:, hn[h]]
    F = np.concatenate([F, np.log1p(mse * ne), fit] + ([indicators.columns(s)] if "high" in s else []), 1)

    # modes: current and healthy tokens
    s1max = np.log(max(np.r_[mc["s1"], mh["s1"]].max(), 1e-300)) if len(fc) + len(fh) else 0.0
    modes = []
    for i in range(len(fc)):
        h = ch[i]
        has_h = h >= 0
        sh = np.log(fc[i] / fh[h]) if has_h else 0.0
        has_n = has_h and hn[h] >= 0
        modes.append([0.0, lf(fc[i]), 10 * sh, float(has_h), q_ch[i], 10 * np.log(fh[h] / fn[hn[h]]) if has_n else 0.0,
                      float(has_n), q_hn[h] if has_n else 0.0, (np.log(mc["s1"][i]) - s1max) / 10,
                      np.log(mc["sep"][i]) / 5, mc["mpc"][i], i / 10])
    back = -np.ones(len(fh), dtype=int)
    for i, h in enumerate(ch):
        if h >= 0:
            back[h] = i
    for h in range(len(fh)):
        has_c, has_n = back[h] >= 0, hn[h] >= 0
        modes.append([1.0, lf(fh[h]), -10 * np.log(fc[back[h]] / fh[h]) if has_c else 0.0, float(has_c),
                      q_ch[back[h]] if has_c else 0.0, 10 * np.log(fh[h] / fn[hn[h]]) if has_n else 0.0, float(has_n),
                      q_hn[h] if has_n else 0.0, (np.log(mh["s1"][h]) - s1max) / 10, np.log(mh["sep"][h]) / 5,
                      mh["mpc"][h], h / 10])
    # mode shape tokens: one per current mode and sensor, with the paired healthy and nominal mode shapes
    nodes = np.asarray(fr["nodes"])
    shapes, s_mode, s_story = [], [], []
    for i in range(len(fc)):
        h = ch[i]
        j = hn[h] if h >= 0 else -1
        a_h = aligned(pc[:, i], ph[:, h]) if h >= 0 else np.zeros(len(rows))
        a_n = aligned(pc[:, i], ps[:, j] / ps[np.abs(ps[:, j]).argmax(), j]) if j >= 0 else np.zeros(len(rows))
        sh = np.log(fc[i] / fh[h]) if h >= 0 else 0.0
        for k, (node, dr) in enumerate(zip(mc["sensor_nodes"], mc["sensor_dirs"])):
            x, y, z = nodes[node]
            shapes.append([x / W, y / Dp, z / H, float(dr == 0), float(dr == 1), pc[k, i], a_h[k], a_n[k],
                           10 * (pc[k, i] - a_h[k]), 10 * (a_h[k] - a_n[k]), 10 * sh, i / 10])
            s_mode.append(min(i, 7))
            s_story.append(fr["story_of_node"][str(int(node))])
    if not modes:
        modes = [[0.0] * 12]
    if not shapes:
        shapes, s_mode, s_story = [[0.0] * 12], [0], [0]
    stories = max(fr["story_of_node"].values())
    xs, ys = np.unique(np.round(nodes[:, 0], 6)), np.unique(np.round(nodes[:, 1], 6))
    mat = "steel" if fr["members"][0]["E"] > 1e11 else "concrete"
    # the released weights were trained with this wording
    prompt = (f"3D {s['family']} frame, {stories} stories, {len(xs) - 1} by {len(ys) - 1} bays, "
              f"{ne} members, {mat}, {len(set(mc['sensor_nodes'].tolist()))} sensor locations, "
              f"{s['excitation']} excitation, {len(fc)} current and {len(fh)} healthy modes. "
              f"Member damage and calibration:")
    target = frames.to_bin(s["d"], s["c"]) if "d" in s else np.zeros(ne, dtype=int)
    return dict(prompt=prompt, mem=F.astype(np.float32), mem_story=story, mem_bay=bay, mem_type=typ,
                modes=np.array(modes, np.float32), shapes=np.array(shapes, np.float32), shape_mode=np.array(s_mode),
                shape_story=np.array(s_story), order=order(fr), target=target)
