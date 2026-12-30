"""
The wreck of Antikythera: the site at some 50 m under the cliffs, and (mode(True)) a big Roman merchantman of the 1st century BC as she may have looked. Used by Q2616711_antikythera_wreck.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Nobody knows her lines: the ship is a reconstruction after ancient pictures and other wrecks of her time (about 40 x 11 m, shell-first planking, two steering oars, a broad square sail and a small sail ahead).
The site after the published descriptions: a slope under fallen boulders, two spreads of amphorae, a stretch of planks and frames uncovered by the archaeologists, marble figures worn by the sea, lead anchor
parts. What was found there over 125 years is shown together; the figures are free versions, not copies of the real ones; the layout is approximate.
"""
import math

import numpy as np

from hullkit import _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, tear
from yardkit import keep
from woodkit import Wooden, Copies, timber, spar, bent, crow, rope, shrouds, sail, relief, quat, P2
from sailwarkit import Heap, World

L, B, WL, MD = 40.0, 11.4, 3.7, 5.4
C_NEW = dict(hull=(0.5, 0.33, 0.17), low=(0.16, 0.145, 0.13), upper=(0.5, 0.16, 0.1), wale=(0.36, 0.22, 0.11), deck=(0.63, 0.5, 0.33), rib=(0.42, 0.3, 0.18), rail=(0.46, 0.31, 0.17), trim=(0.85, 0.72, 0.42), spar=(0.6, 0.45, 0.27), rope=(0.42, 0.35, 0.24), cloth=(0.88, 0.82, 0.68),
             iron=(0.3, 0.3, 0.32), black=(0.07, 0.065, 0.06), white=(0.86, 0.83, 0.75), blue=(0.14, 0.27, 0.45), clay=(0.66, 0.42, 0.27), marble=(0.84, 0.82, 0.77), bronze=(0.6, 0.42, 0.2), tile=(0.62, 0.3, 0.18), gold=(0.85, 0.65, 0.2))
C_OLD = dict(hull=(0.23, 0.175, 0.115), low=(0.32, 0.25, 0.17), upper=(0.33, 0.25, 0.17), wale=(0.3, 0.23, 0.15), deck=(0.38, 0.31, 0.21), rib=(0.25, 0.19, 0.12), rail=(0.36, 0.29, 0.19), trim=(0.38, 0.31, 0.21), spar=(0.36, 0.29, 0.2), rope=(0.28, 0.24, 0.17), cloth=(0.45, 0.41, 0.33),
             iron=(0.43, 0.42, 0.4), black=(0.2, 0.17, 0.13), white=(0.6, 0.57, 0.5), blue=(0.35, 0.3, 0.21), clay=(0.55, 0.4, 0.29), marble=(0.66, 0.63, 0.56), bronze=(0.25, 0.33, 0.26), tile=(0.5, 0.33, 0.24), gold=(0.42, 0.35, 0.22))
for c in (C_NEW, C_OLD): c["in"] = c["rib"]
Y = Wooden(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: 7.4 * np.clip(1 - np.asarray(y, float) / 9.6, 0, 1) ** 1.5, post=lambda y: 8.4 * np.clip(1 - np.asarray(y, float) / 10.0, 0, 1) ** 1.5, sheer=(2.0, 3.0), bow=(13.0, 12.0, 0.95, 0.72), bowy=(1.0, 6.0), stern=(13.0, 11.0, 0.03, 0.06, 0.95, 0.62), sterny=(1.0, 6.5),
           bilge=3.0, full=(1.7, 3.0), tumble=(4.6, 8.0, 0.1), rise=(0.86, 1.0, 0.5), strake=0.34, wales=((3.95, 4.3), (4.98, 5.3)), wale=0.16)
C, zd, dist = Y.C, Y.zd, Y.dist
UPD = lambda d: float(Y.deck_at(d)); Y.top = lambda d: UPD(d) + 0.95


def livery(d, y):
    r = Y.r_of(d, y); k = np.where((r < WL - 0.1)[:, None], C["low"], np.where((r > 5.66)[:, None], C["upper"], C["hull"])); w = np.zeros(len(r), bool)
    for a, b in Y.wales: w |= (r > a) & (r < b)
    k = np.where(w[:, None], C["wale"], k); return np.where(((r > 5.36) & (r < 5.64))[:, None], C["trim"], k) if Y.NEW else k


Y.livery = livery


# ── Figures: soft bodies out of capsules (surface nets), worn by the sea ─────
def body(parts, cell, k=0.05, wear=0.0, seed=1, col=(0.8, 0.78, 0.72), folds=None):
    """parts: [(a, b, ra, rb)] capsules melted together; folds: (from height, to height, how deep) of a hanging cloth."""
    pts = np.array([q for a, b, *_ in parts for q in (a, b)], float); rm = max(max(p[2:]) for p in parts); lo, hi = pts.min(0) - rm - 3 * cell, pts.max(0) + rm + 3 * cell; n = np.ceil((hi - lo) / cell).astype(int) + 1
    G = np.stack(np.meshgrid(*[lo[i] + cell * np.arange(n[i]) for i in range(3)], indexing="ij"), -1); D = None
    for a, b, ra, rb in parts:
        a, b = np.array(a, float), np.array(b, float); u = b - a; t = np.clip(((G - a) @ u) / max(u @ u, 1e-9), 0, 1); d = np.linalg.norm(G - a - t[..., None] * u, axis=-1) - (ra + (rb - ra) * t)
        if D is None: D = d
        else: h = np.clip(0.5 + 0.5 * (D - d) / k, 0, 1); D = D * (1 - h) + d * h - k * h * (1 - h)
    if wear or folds:
        g = G.reshape(-1, 3); near = np.abs(D.ravel()) < 4 * cell; e = np.zeros(len(g)); q = g[near]
        if wear: e[near] += wear * ((fbm(q, 5.0, seed, 3) - 0.42) * 1.6 + np.clip(fbm(q, 1.6, seed + 4, 2) - 0.55, 0, 1) * 2)
        if folds: a, b, z = folds; an = np.arctan2(q[:, 2], q[:, 0]); e[near] += z * np.sin(an * 11 + 2.2 * np.sin(q[:, 1] * 2.2)) * sstep(b, b - 0.2, q[:, 1]) * sstep(a - 0.1, a + 0.1, q[:, 1])
        D = D + e.reshape(D.shape)
    s = D < 0; c = np.zeros(np.array(s.shape) - 1); p = np.zeros(c.shape + (3,)); O = [(i, j, l) for i in (0, 1) for j in (0, 1) for l in (0, 1)]; cut = lambda A, o: A[o[0]:A.shape[0] - 1 + o[0], o[1]:A.shape[1] - 1 + o[1], o[2]:A.shape[2] - 1 + o[2]]
    for o in O:
        for ax in range(3):
            if o[ax]: continue
            q = tuple(v + (i == ax) for i, v in enumerate(o)); da, db = cut(D, o), cut(D, q); x = (da < 0) != (db < 0); t = np.where(x, da / np.where(x, da - db, 1), 0); w = np.array(o, float) + np.eye(3)[ax] * t[..., None]; p += w * x[..., None]; c += x
    on = c > 0; idx = -np.ones(c.shape, int); idx[on] = np.arange(on.sum()); v = lo + cell * (np.argwhere(on) + p[on] / c[on][:, None]); F = []
    for ax in range(3):
        a1, a2 = (ax + 1) % 3, (ax + 2) % 3; sl = [slice(None)] * 3; sl[ax] = slice(0, -1); s2 = list(sl); s2[ax] = slice(1, None); x = s[tuple(sl)] != s[tuple(s2)]; e = np.argwhere(x); e = e[(e[:, a1] > 0) & (e[:, a2] > 0) & (e[:, a1] < c.shape[a1]) & (e[:, a2] < c.shape[a2])]; u1, u2 = np.eye(3, dtype=int)[a1], np.eye(3, dtype=int)[a2]; g = lambda q: idx[q[:, 0], q[:, 1], q[:, 2]]
        A, B_, C_, D_ = g(e - u1 - u2), g(e - u2), g(e), g(e - u1); ins = s[e[:, 0], e[:, 1], e[:, 2]]; q1, q2 = np.stack([A, B_, C_], 1), np.stack([A, C_, D_], 1); F += [np.where(ins[:, None], q1, q1[:, ::-1]), np.where(ins[:, None], q2, q2[:, ::-1])]
    m = Mesh(v, np.vstack(F), col); m.c = np.clip(m.c * (0.8 + 0.36 * fbm(m.v, 2.6, seed, 3))[:, None], 0, 1); return m


BASE = [((-0.42, 0.06, -0.3), (0.42, 0.06, -0.3), 0.1, 0.1), ((-0.42, 0.06, 0.0), (0.42, 0.06, 0.0), 0.1, 0.1), ((-0.42, 0.06, 0.3), (0.42, 0.06, 0.3), 0.1, 0.1)]
LEGS = [((0.13, 0.2, 0.02), (0.13, 0.6, -0.02), 0.075, 0.09), ((0.13, 0.6, -0.02), (0.11, 1.05, 0), 0.095, 0.13), ((0.13, 0.2, 0.0), (0.15, 0.17, 0.22), 0.07, 0.055), ((-0.16, 0.2, -0.1), (-0.17, 0.6, 0.06), 0.075, 0.09), ((-0.17, 0.6, 0.06), (-0.12, 1.05, 0), 0.095, 0.13), ((-0.16, 0.2, -0.12), (-0.18, 0.17, 0.1), 0.07, 0.055)]
TRUNK = [((-0.09, 1.1, 0), (0.09, 1.12, 0), 0.15, 0.15), ((0, 1.15, 0), (0.0, 1.34, 0.02), 0.155, 0.16), ((-0.1, 1.5, 0.03), (0.1, 1.5, 0.03), 0.165, 0.165), ((-0.22, 1.6, 0.0), (0.22, 1.6, 0.0), 0.09, 0.09), ((0, 1.6, 0), (0, 1.76, 0.02), 0.075, 0.065)]
HEAD = [((0, 1.9, 0.03), (0, 1.96, 0.0), 0.1, 0.12), ((0, 1.86, 0.08), (0, 1.84, 0.09), 0.055, 0.05)]
WRAP = [((-0.05, 0.95, 0), (-0.04, 0.35, 0), 0.24, 0.3), ((0.14, 1.12, 0), (-0.2, 0.98, 0.1), 0.17, 0.15)]


def figure(kind, cell, wear, col, seed=1):
    """standing: a man in a cloak round the hips; robed: a woman in a long robe; torso; feet: what is left on a base; horse; head; arm."""
    arm = [((0.25, 1.58, 0), (0.42, 1.3, 0.02), 0.07, 0.06), ((0.42, 1.3, 0.02), (0.46, 1.14, 0.24), 0.055, 0.045)]; arm2 = [((-0.25, 1.58, 0), (-0.36, 1.28, -0.04), 0.07, 0.06), ((-0.36, 1.28, -0.04), (-0.4, 1.02, 0.04), 0.055, 0.045)]
    if kind == "standing": return body(BASE + LEGS + TRUNK + WRAP + arm + arm2 + HEAD, cell, 0.05, wear, seed, col, (0.4, 1.1, 0.018))
    if kind == "robed": return body(BASE + TRUNK + HEAD + arm2 + [((0, 1.2, 0), (0, 0.2, 0), 0.2, 0.33), ((0.24, 1.55, 0), (0.1, 1.25, 0.2), 0.09, 0.08), ((-0.2, 1.5, 0.05), (0.2, 1.05, 0.08), 0.14, 0.14)], cell, 0.05, wear, seed, col, (0.1, 1.5, 0.02))
    if kind == "torso": return body(LEGS[1:2] + LEGS[4:5] + TRUNK[:4] + WRAP[1:] + [((0.25, 1.58, 0), (0.36, 1.42, 0.02), 0.07, 0.06), ((-0.12, 1.05, 0), (-0.05, 0.72, 0.02), 0.19, 0.16)], cell, 0.05, wear, seed, col, (0.6, 1.1, 0.02))
    if kind == "feet": return body(BASE + LEGS[2:3] + LEGS[5:] + [((0.13, 0.2, 0.02), (0.13, 0.52, -0.02), 0.075, 0.085)], cell, 0.04, wear, seed, col)
    if kind == "arm": return body(arm + [((0.46, 1.14, 0.24), (0.47, 1.12, 0.36), 0.045, 0.04)], cell, 0.04, wear, seed, col)
    if kind == "head": return body(HEAD + [((0, 1.72, 0), (0, 1.86, 0.02), 0.085, 0.07), ((-0.05, 1.8, 0.1), (0.05, 1.8, 0.1), 0.045, 0.045), ((0, 1.89, 0.13), (0, 1.93, 0.115), 0.018, 0.014), ((-0.06, 1.98, 0.05), (0.06, 1.98, 0.05), 0.075, 0.075)], cell, 0.03, wear, seed, col)
    return body([((0, 1.35, -0.55), (0, 1.38, 0.5), 0.33, 0.31), ((0, 1.5, 0.6), (0, 2.1, 1.0), 0.24, 0.14), ((0, 2.12, 1.0), (0, 1.8, 1.32), 0.14, 0.085)] + [((s * 0.17, 1.2, z), (s * 0.18, 0.72, z + 0.05), 0.13, 0.08) for s in (-1, 1) for z in (-0.65, 0.55)], cell, 0.08, wear, seed, col)


def amphora(kind, col, seg=10):
    """0: slim and pointed (as those of Kos and Chios); 1: broad-bellied. It stands on its toe along +y."""
    p = [(0.0, 0.0), (0.03, 0.0), (0.045, 0.06), (0.12, 0.3), (0.165, 0.58), (0.16, 0.72), (0.06, 0.82), (0.05, 1.02), (0.066, 1.03), (0.066, 1.07), (0.045, 1.07), (0.04, 0.95), (0.0, 0.93)] if not kind else [(0.0, 0.0), (0.05, 0.0), (0.06, 0.05), (0.18, 0.2), (0.23, 0.42), (0.21, 0.58), (0.08, 0.68), (0.06, 0.82), (0.08, 0.83), (0.08, 0.87), (0.055, 0.87), (0.05, 0.75), (0.0, 0.72)]
    h, w, y, n = (1.0, 0.13, 0.74, 0.05) if not kind else (0.8, 0.17, 0.6, 0.06); m = keep([lathe(p, col, seg=seg)] + [tube([(s * n, h, 0), (s * w, h - 0.02, 0), (s * (w + 0.015), y + 0.08, 0), (s * w, y, 0)], 0.018, col, seg=4) for s in (-1, 1)]); m.c = np.clip(m.c * (0.75 + 0.45 * fbm(m.v, 4.0, 3 + kind, 2))[:, None], 0, 1); return m


# ── As she may have looked ───────────────────────────────────────────────────
def hull():
    P = Y.sides(0, L, step=1.0); wd = C["rib"]; r = np.random.default_rng(3)
    P += [timber([(0, float(y), zd(float(Y.stem(y)) - 0.12)) for y in np.linspace(0.0, 9.0, 16)], 0.36, 0.5, C["wale"], up=(0, 0, 1)), timber([(0, -0.15, zd(d)) for d in np.linspace(6.6, L - 7.6, 5)], 0.4, 0.45, C["low"]), timber([(0, float(y), zd(L - float(Y.post(y)) + 0.12)) for y in np.linspace(0.0, 9.6, 16)], 0.36, 0.5, C["wale"], up=(0, 0, 1))]
    # the swan's neck of the stern, the volute of the stem
    a = np.linspace(0, 1, 13); P.append(timber(np.c_[0 * a, 9.5 + 3.3 * np.sin(a * 2.35), zd(L + 0.1) - 1.5 * np.sin(a * 1.5) + 3.1 * np.clip(a - 0.45, 0, 1) ** 1.35 * 1.6], 0.3 - 0.14 * a, 0.5 - 0.27 * a, C["gold"], up=(0, 0, 1))); tip = np.array([0, 9.5 + 3.3 * math.sin(2.35), zd(L + 0.1) - 1.5 * math.sin(1.5) + 3.1 * 0.55 ** 1.35 * 1.6]); P.append(lathe([(0, -0.02), (0.14, 0.06), (0.17, 0.24), (0.07, 0.6), (0, 0.78)], C["gold"], seg=9).R(2.0, 0, 0).T(*(tip - (0, 0.02, 0.1))))
    P += [timber(np.c_[0 * a, 8.9 + 1.5 * a, zd(-0.05) + 1.1 * a ** 2], 0.34, 0.5 - 0.2 * a, C["wale"], up=(0, 0, 1))]
    P += [Y.planks(0.7, L - 0.7, UPD, step=1.2)] + Y.cap(0, L, 0.3, 0.12, C["rail"]) + Y.line(0.8, L - 0.6, 5.98, 0.08, 0.1, C["trim"], 0.02)
    for d in np.arange(5.0, L - 4, 3.4):                              # the through-beams
        for e in (-1, 1): y = float(Y.y_at(d, 4.62)); P.append(box(0.62, 0.26, 0.28, wd).T(e * (Y.W(d, y) + 0.1), y - 0.13, zd(d)))
    for e in (-1, 1):                                                 # an eye on either bow
        p = [Y.follow(d, d + 0.01, 5.95, e, 0.13, 2)[0] for d in (2.7, 3.5)]; a = math.atan2(p[1][0] - p[0][0], p[1][2] - p[0][2]); c = (p[0] + p[1]) / 2
        for q, (rx, ry, col) in enumerate(((0.55, 0.27, C["white"]), (0.24, 0.22, C["blue"]), (0.11, 0.11, C["black"]))): P.append(lathe([(0, 0.03 + 0.02 * q), (1, 0.02 + 0.02 * q), (1, -0.1)], col, seg=16).S(rx, 1, ry).R(0, 0, -P2 * e).R(0, P2 * 0, 0).R(P2 * 0, 0, 0) if False else Mesh((lambda m: np.c_[e * m.v[:, 1], m.v[:, 2] * ry, m.v[:, 0] * rx])(lathe([(0, 0.05 + 0.02 * q), (1, 0.035 + 0.02 * q), (1, -0.1)], col, seg=16)), lathe([(0, 0.05), (1, 0.035), (1, -0.1)], col, seg=16).f[:, ::-1] if e < 0 else lathe([(0, 0.05), (1, 0.035), (1, -0.1)], col, seg=16).f, col).R(0, a, 0).T(*c))
    # the house aft with its tiled roof, the steering oars, the hatch
    y0, h = UPD(31.6), 2.15; zc = zd(32.0); P += [refine(box(4.4, h, 4.6, C["white"]), 1.5).T(0, y0 - 0.05, zc)] + [box(4.46, 0.35, 4.66, C["upper"]).T(0, y0, zc)] + [box(0.9, 1.7, 0.1, C["blue"]).T(0, y0 + 0.1, zc + 2.3)] + [box(0.1, 0.5, 0.6, C["black"]).T(e * 2.2, y0 + 1.1, zc + z) for e in (-1, 1) for z in (-1, 1)]
    roof = Mesh([(-2.6, h, 2.7), (2.6, h, 2.7), (2.6, h, -2.7), (-2.6, h, -2.7), (0, h + 1.0, 2.7), (0, h + 1.0, -2.7)], [(0, 1, 4), (2, 3, 5), (1, 2, 5), (1, 5, 4), (3, 0, 4), (3, 4, 5), (0, 3, 2), (0, 2, 1)], C["tile"]).T(0, y0, zc); P.append(refine(roof, 1.4)); P += [timber([(e * u * 2.6, y0 + h + 1.0 * (1 - u) + 0.05, zc - 2.7), (e * u * 2.6, y0 + h + 1.0 * (1 - u) + 0.05, zc + 2.7)], 0.1, 0.1, np.array(C["tile"]) * 0.75) for e in (-1, 1) for u in (0.02, 0.25, 0.5, 0.75, 1.0)]
    for e in (-1, 1): d = 35.0; x = Y.W(d, UPD(d)) + 0.45; P += [spar((e * (x - 0.5), UPD(d) + 2.6, zd(d - 1.4)), (e * (x + 0.15), 1.9, zd(d + 2.6)), 0.13, 0.12, C["spar"], 9), timber([(e * (x + 0.02), 4.2, zd(d + 1.05)), (e * (x + 0.12), 1.0, zd(d + 3.15))], 0.12, [1.0, 1.35], C["hull"], up=(0, 0.5, 1)), box(0.9, 0.35, 0.6, wd).T(e * (x - 0.2), UPD(d) - 0.1, zd(d)), spar((e * (x - 0.45), UPD(d) + 2.5, zd(d - 1.35)), (e * 0.7, UPD(d) + 1.6, zd(d - 1.2)), 0.05, 0.05, C["spar"], 6)]
    m = 21.6; P += [box(3.2, 0.4, 3.4, wd).T(0, UPD(m) - 0.05, zd(m)), refine(box(3.0, 0.1, 3.2, C["deck"]), 1.2).T(0, UPD(m) + 0.33, zd(m))]
    for e in (-1, 1): P += [timber([(e * 1.5, UPD(4) + 0.6, zd(3.4)), (e * (Y.W(3.4, 7) + 0.7), UPD(4) + 0.95, zd(2.8))], 0.2, 0.2, wd)]
    return P


def rig():
    S, R, V = [], [], []; sp, rc, cl = C["spar"], C["rope"], C["cloth"]; d = 17.4; y = UPD(d); top = y + 18.6; p = lambda h: np.array([0, y + h, zd(d + 0.01 * h)]); S += [spar(p(-0.1), p(18.6), 0.42, 0.24, sp, 13, 8), crow(0.8, C["rib"], 0.14).T(*p(16.4))]
    br = 0.22; ux = np.array([math.cos(br), 0, -math.sin(br)]); q = p(14.4) + (0, 0, 0.6); w = 10.2; S.append(spar(q - ux * w, q + ux * w, 0.28, 0.1, sp, 9, 11, mid=True)); foot = np.array([0, y + 3.2, zd(d) + 1.5]); f = [foot - ux * 8.4, foot + ux * 8.4]; n = 19
    v = sail([q + ux * 9.6 - (0, 0.2, -0.15), q - ux * 9.6 - (0, 0.2, -0.15), f[0], f[1]], cl, 2.3, n, side=-1, seed=8); V.append(v)
    for u in np.linspace(-0.9, 0.9, 9):                               # the brails that gather the sail
        b = [q + ux * 9.6 * u - (0, 0.1, -0.2)] + [(q + ux * 9.6 * u) * (1 - t) + (foot + ux * 8.4 * u) * t + np.array([0, 0, 2.32 * math.sin(math.pi * (0.5 + 0.5 * u)) ** 0.8 * math.sin(math.pi * (0.08 + 0.84 * t)) + 0.14]) for t in (0.2, 0.4, 0.6, 0.8, 0.98)]; R += [tube(b, 0.028, rc, seg=3), rope([q + ux * 9.6 * u, (0.35 * u, y + 1.2, zd(d + 9))], rc, 0.018, 0.5)] if abs(u) < 0.95 else []
    R += [tube([(q + ux * 9.6 * u) * (1 - t) + (foot + ux * 8.4 * u) * t + np.array([0, 0, 2.32 * max(math.sin(math.pi * (0.5 + 0.5 * u)), 0) ** 0.8 * math.sin(math.pi * (0.08 + 0.84 * t)) + 0.12]) for u in np.linspace(-0.97, 0.97, 15)], 0.028, rc, seg=3) for t in (0.25, 0.5, 0.75)]
    V.append(sail([p(18.2) + (0, 0, 0.45), q + ux * 9.4 + (0, 0.2, 0.2), q - ux * 9.4 + (0, 0.2, 0.2)], (0.8, 0.3, 0.2), 0.5, 11, side=-1, seed=9))
    for e in (-1, 1): R += [rope([p(17.4), Y.follow(d + a, d + a + 0.01, 5.9, e, 0.05, 2)[0]], rc, 0.04) for a in (-0.4, 0.8, 2.0, 3.2, 4.4)] + [rope([q + ux * e * w * 0.98, (e * 2.0, UPD(30.5) + 1.0, zd(30))], rc, 0.03, 0.8), rope([f[0] if e < 0 else f[1], (e * (Y.W(26, 6) - 0.2), UPD(26) + 1.0, zd(26))], rc, 0.04)] + [rope([q + ux * e * w * t, p(18.1)], rc, 0.025) for t in (0.35, 0.65, 0.93)]
    a = np.array([0, UPD(5.2) - 0.1, zd(5.2)]); b = a + (0, 6.6, 7.0); S.append(spar(a, b, 0.26, 0.14, sp, 10)); c = a + (b - a) * 0.88 - (0, 0.3, -0.75); S.append(spar(c - (3.2, 0, 0), c + (3.2, 0, 0), 0.12, 0.06, sp, 8, 9, mid=True)); V.append(sail([c + (3.0, -0.12, 0.1), c - (3.0, 0.12, -0.1), c + (-2.7, -3.7, -0.4), c + (2.7, -3.7, -0.4)], cl, 0.7, 10, side=-1, seed=10)); R += [rope([p(17.8), b - (b - a) * 0.03], rc, 0.045), rope([p(17.8), (0, UPD(0.5) + 1.2, zd(0.6))], rc, 0.045), rope([p(17.4), (0, UPD(38.6) + 1.0, zd(38.4))], rc, 0.04)]
    return S, R, V


def cargo_on_deck(Q, r):
    """Amphorae in rows, and some of the figures lashed on deck: the finds, shown where one can see them."""
    P = []; y = UPD(24)
    for i in range(7):
        for j in range(5):
            for s in (-1, 1): Q.put(f"amphora{(i // 4) % 2}", 11.0 + 0.44 * i, s * (1.5 + 0.44 * j), UPD(11 + 0.44 * i) - 0.02, r.uniform(0, 6), r.normal(0, 0.03), r.normal(0, 0.03))
    for i in range(4):
        for j in range(4):
            for s in (-1, 1): Q.put("amphora1", 24.8 + 0.52 * i, s * (1.4 + 0.52 * j), UPD(25) + 0.0, r.uniform(0, 6))
    return P


def sail_(K):
    Y.mode(True); r = np.random.default_rng(60); Q = Copies(L, lambda v: v, _q(0.0, 0))
    for i in range(2): Q.add(f"amphora{i}", amphora(i, C["clay"], 9), "wood")
    P = hull() + cargo_on_deck(Q, r); S, R, V = rig(); m = keep(P); F = [figure("standing", 0.055, 0, C["marble"], 1).T(-1.2, UPD(21) + 0.42, zd(21.2)), figure("robed", 0.055, 0, C["marble"], 2).T(1.1, UPD(21) + 0.42, zd(20.8)), figure("standing", 0.055, 0, C["bronze"], 3).R(0, 0.5, 0).T(0.0, UPD(21) + 0.42, zd(22.4)), figure("horse", 0.075, 0, C["marble"], 4).T(0, UPD(26) - 0.72, zd(28.2))]
    F += [box(1.0, 0.1, 2.0, C["rib"]).T(0, UPD(28) - 0.02, zd(28.2))]
    print("sailing", len(m.f), "figures", sum(len(f.f) for f in F)); return [("main", m, "wood"), ("figures", keep(F), "rope"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], Q.list("fit_")


# ── The site ─────────────────────────────────────────────────────────────────
LAY = World(L); ROCK = (0.46, 0.43, 0.38)


def ground(x, z):
    """The rocky foot of the cliff, to port: height over the flat sand."""
    x, z = np.asarray(x, float), np.asarray(z, float); p = np.stack([x, 0 * x, z], -1).reshape(-1, 3); a = fbm(p, 0.09, 71, 4).reshape(x.shape) - 0.5; b = np.abs(fbm(p, 0.28, 72, 4).reshape(x.shape) - 0.5); e = np.clip(1 - np.abs(z + 1) / (31 + 9 * a), 0, 1) ** 0.6; u = np.clip((x - 8.5 - 9 * a - 0.06 * np.abs(z)) / 14.0, 0, 1); back = np.clip((41 + 12 * a - x) / 13, 0, 1)
    h = (u ** 1.15 * 10.5 + 3.2 * a * np.clip(3 * u, 0, 1)) * e * sstep(0, 1, back) + np.clip(u * 5, 0, 1) * e * back * (1.2 - 3.4 * b); st = 1.3; k = np.floor(h / st); f = h / st - k; return np.where(h > 0.1, (k + sstep(0.35, 0.85, f)) * st * 0.7 + 0.3 * h + (1.5 * np.abs(fbm(p, 0.42, 73, 3).reshape(x.shape) - 0.5) * 2 - 0.35) * np.clip(h, 0, 1.6), h) - 0.25


def boulder(r, seed, sub=2):
    from abyss import blob
    b = blob(r, ROCK, seed, sub=sub, amp=0.42); g = np.random.default_rng(seed)
    for _ in range(9): n = g.normal(size=3); n /= np.linalg.norm(n); t = r * g.uniform(0.62, 0.85); q = b.v @ n; b.v -= np.outer(np.clip(q - t, 0, None), n) * 0.9          # flat faces of a broken block
    b.v[:, 1] *= 0.8; b.c = np.clip(b.c * (0.7 + 0.6 * fbm(b.v, 1.1, seed, 3))[:, None], 0, 1); return b


def timbers():
    """The stretch of hull uncovered: planks edge to edge with their tenons, the frames across, a wale and the keel."""
    P = []; r = np.random.default_rng(12); f = lambda x: 0.12 + 0.052 * (x + 3.4) ** 2 * 0.55
    for i, x in enumerate(np.arange(-3.2, 2.3, 0.4)):
        a, b = -4.6 - r.uniform(0, 1.6) + 0.35 * abs(i - 6), 4.4 + r.uniform(0, 1.8) - 0.3 * abs(i - 7); z = np.linspace(a, b, 8); P.append(timber(np.c_[np.full(8, x) + 0.012 * z ** 2 * 0.2, f(x) + 0.02 * np.sin(z + i), z], 0.385, 0.1, np.array(C["hull"]) * r.uniform(0.8, 1.15), up=(-0.06 * (x + 3.4), 1, 0)))
        P += [box(0.05, 0.03, 0.09, C["trim"]).T(x + s * 0.15 + 0.0024 * q * q, f(x + s * 0.15) + 0.045, q) for q in np.arange(a + 0.4, b - 0.3, 0.9) for s in (-1, 1)] if i % 2 else []
    for i, z in enumerate(np.arange(-3.9, 4.2, 0.62)): a, b = -3.0 - 0.3 * r.random(), r.uniform(0.2, 2.0) if i % 4 else 1.0; x = np.linspace(a, b, 7); P.append(timber(np.c_[x, f(x) + 0.13, z + 0.03 * np.sin(x * 3)], 0.19, 0.17, C["rib"]))
    P.append(timber([(-3.6, 0.2, -5.6), (-3.55, 0.22, 0), (-3.6, 0.2, 5.0)], 0.34, 0.42, C["rib"])); P.append(timber([(-2.4, 0.46, -3.4), (-2.3, 0.48, 3.2)], 0.3, 0.13, C["hull"])); return P


def wreck():
    Y.mode(False); r = np.random.default_rng(65); S = Copies(L, lambda v: v, _q(0.0, 0))
    for i in range(2):
        m = amphora(i, C["clay"], 11); m.v = m.v[:, [1, 0, 2]] * [1, -1, 1] - [0.5 - 0.08 * i, 0, 0]; S.add(f"amphora{i}", m, "artefact"); k = tear(refine(m, 0.2), lambda p, i=i: p[:, 0] - 0.08 + 0.25 * i + 1.0 * (fbm(p, 4.0, 5 + i, 2) - 0.5), thick=0.02, crumbs=0.0); S.add(f"broken{i}", k, "artefact")
    m = lathe([(0.0, 0), (0.05, 0), (0.05, 0.02), (0.15, 0.06), (0.19, 0.12), (0.18, 0.12), (0.13, 0.07), (0, 0.03)], (0.52, 0.27, 0.17), seg=14); S.add("bowl", m, "artefact"); a = np.linspace(-0.5, 0.5, 5); S.add("sherd", timber(np.c_[a * 0.21, 0.02 + 0.045 * (1 - 4 * a * a), 0 * a], 0.13 + 0.07 * a, 0.018, C["clay"]), "artefact")
    S.add("nail", tube([(-0.12, 0.015, 0), (0.05, 0.015, 0), (0.12, 0.03, 0.02)], 0.014, C["bronze"], seg=5), "artefact")
    for i in range(3): S.add(f"rock{i}", boulder(0.5, 300 + i, 1), "rock")
    S.add("plank0", bent(1.9, 0.3, 0.09, 0.05, C["hull"], 5, 5))
    # the foot of the cliff
    x, z = np.arange(5.0, 46, 0.62), np.arange(-42, 40.1, 0.62); X, Z = np.meshgrid(x, z, indexing="ij"); H_ = ground(X, Z); n = len(z); i, j = np.meshgrid(np.arange(len(x) - 1), np.arange(n - 1), indexing="ij"); q = (i * n + j).ravel(); f = np.vstack([np.stack([q, q + 1, q + n], 1), np.stack([q + 1, q + n + 1, q + n], 1)]); V = np.stack([X.ravel(), H_.ravel(), Z.ravel()], 1); jit = fbm(V, 0.9, 77, 2) - 0.5; V[:, 0] += 2.2 * jit; V[:, 2] += 1.6 * (fbm(V, 0.8, 79, 2) - 0.5); f = f[(V[f][:, :, 1] > -0.22).any(1)]; cliff = Mesh(V, f, ROCK); cliff.c = np.clip(cliff.c * (0.65 + 0.7 * fbm(V, 0.5, 78, 4))[:, None], 0, 1)
    G = Heap(-32, 46, -44, 42, 0.08); G.under(cliff); tim = keep(timbers()).T(-1.2, 0.0, 3.0); G.under(tim)
    B_ = []; spots = [(5.2, -5.5, 1.75), (7.6, -2.4, 1.5), (4.4, -9.2, 1.35), (9.2, 4.6, 1.9), (7.0, 9.4, 1.2), (-9.6, 17.5, 1.0), (11.5, -9.5, 1.6), (10.0, 13.0, 1.5), (3.2, 17.0, 0.9), (14.0, 0.6, 1.5), (-9.5, -14.5, 1.1), (15.5, 9.0, 1.3), (2.0, -17.5, 1.3), (12.0, -17.0, 1.7)]
    for k, (x, z, a) in enumerate(spots): b = boulder(a, 400 + k); b.R(0, k * 1.3, 0); y = G.h[G.ij(np.array([x]), np.array([z]))][0]; b.T(x, max(y, 0) - b.v[:, 1].min() - 0.35 * a, z); B_.append(b)
    rocks = keep(B_); G.under(rocks)
    # the figures that lay on the bottom
    F = []; put = lambda m, rx, rz, ry, x, z, sink: (lambda q: F.append(q.T(x, float(G.h[G.ij(np.array([x]), np.array([z]))][0]) - q.v[:, 1].min() - sink, z)))(m.R(rx, 0, rz).R(0, ry, 0)); M = C["marble"]
    put(figure("standing", 0.05, 0.035, M, 11).T(0, -1, 0).S(1.25, 1.25, 1.25), -P2 + 0.3, 0.2, 0.7, 0.2, -4.6, -0.06); put(figure("torso", 0.045, 0.03, M, 12).T(0, -1, 0).S(1.3, 1.3, 1.3), 0.3, 0.2, 2.2, 2.0, -7.2, 0.2); put(figure("robed", 0.05, 0.04, M, 13).T(0, -1, 0).S(1.2, 1.2, 1.2), -1.0, -0.2, -0.6, -9.8, 4.4, 0.25); put(figure("feet", 0.04, 0.012, M, 14), 0.08, -0.06, 0.5, 2.9, -0.9, -0.12); put(figure("horse", 0.065, 0.05, M, 15).T(0, -1.3, 0).S(1.15, 1.15, 1.15), -0.25, 0.5, 0.9, -2.0, -10.6, 0.25)
    put(figure("head", 0.026, 0.008, M, 16).T(0, -1.9, 0).S(1.4, 1.4, 1.4), -0.5, 0.5, 0.4, 2.3, -2.9, -0.1); put(figure("arm", 0.03, 0.01, M, 17).T(-0.4, -1.3, 0), 0.4, 1.0, 1.4, 1.9, -4.6, -0.1); put(figure("arm", 0.03, 0.006, C["bronze"], 18).T(-0.4, -1.3, 0), 0.4, 1.0, 3.0, -0.6, -7.2, -0.1); put(figure("feet", 0.04, 0.016, C["bronze"], 19), 0.2, 0.3, 2.0, -3.4, -8.6, -0.08)
    fig = keep(F); G.under(fig)
    # lead stocks and collars of the anchors, a mortar, big jars
    O = []; W_ = lambda m, x, z, sink=0.03: O.append(m.T(x, float(G.h[G.ij(np.array([x]), np.array([z]))][0]) - m.v[:, 1].min() - sink, z)); Pb = C["iron"]
    for x, z, a, ln in ((-7.5, 16.5, 0.5, 2.3), (-3.0, 20.5, 1.9, 2.0), (0.5, 22.0, 0.2, 1.7), (-11.0, 9.5, 2.5, 1.9)): W_(keep([timber([(-ln / 2, 0.1, 0), (-0.2, 0.12, 0), (0.2, 0.12, 0), (ln / 2, 0.1, 0)], [0.13, 0.24, 0.24, 0.13], [0.13, 0.24, 0.24, 0.13], Pb)]).R(0, a, 0.03), x, z)
    for x, z, a in ((-5.2, 18.4, 0.3), (-1.4, 18.9, 1.4)): W_(keep([box(0.62, 0.14, 0.09, Pb).T(0, 0, s * 0.16) for s in (-1, 1)] + [box(0.09, 0.14, 0.4, Pb).T(q, 0, 0) for q in (-0.3, -0.08, 0.08, 0.3)]).R(0, a, 0), x, z)
    W_(lathe([(0, 0), (0.2, 0), (0.24, 0.05), (0.33, 0.2), (0.38, 0.24), (0.36, 0.27), (0.3, 0.25), (0.2, 0.09), (0, 0.07)], M, seg=18).R(0.25, 0, 0.1), 0.8, -3.6)
    for x, z, t in ((-6.6, -6.4, 0.5), (-2.0, -9.2, 1.4), (-9.0, 1.0, 1.3)): p = tear(refine(lathe([(0, 0), (0.16, 0), (0.42, 0.35), (0.5, 0.75), (0.4, 1.1), (0.26, 1.2), (0.33, 1.27), (0.3, 1.27), (0.2, 1.2), (0.35, 1.08), (0.45, 0.75), (0.37, 0.36), (0, 0.06)], C["clay"], seg=18), 0.3), lambda q, t=t: q[:, 1] - 0.9 - 0.7 * (fbm(q, 2.2, int(t * 9), 2) - 0.4), thick=0.0); W_(p.R(t, 0, 0.2), x, z, 0.12)
    oth = keep(O); G.under(oth)
    # two spreads of amphorae, sherds, bowls, nails, stones
    def heap(n, cx, cz, sx, sz, kinds, p, s=(0.9, 1.1), **k):
        k.setdefault("sink", 0.07)
        for _ in range(n):
            for _ in range(8):
                x, z = cx + r.normal(0, sx), cz + r.normal(0, sz)
                if kinds[0] != "rock0" and (any(math.hypot(x - a, z - b) < c + 0.35 for a, b, c in spots) or any(math.hypot(x - f.v[:, 0].mean(), z - f.v[:, 2].mean()) < 1.0 for f in F)): continue
                if G.drop(S, r.choice(kinds, p=p), x, z, r.uniform(0, 6.28), r.uniform(*s), **k): break
    J = ["amphora0", "amphora1", "broken0", "broken1"]; heap(150, -6.6, -4.2, 1.9, 2.9, J, [0.5, 0.1, 0.3, 0.1]); heap(96, -5.8, 13.6, 1.8, 2.2, J, [0.12, 0.46, 0.12, 0.3]); heap(70, -3, 1, 6.5, 11, J, [0.3, 0.15, 0.35, 0.2]); heap(420, -4.2, 2, 4.2, 9, ["sherd"], [1], (0.6, 1.4), steep=1.0, sink=0.03); heap(30, -4, -3, 3.4, 5, ["bowl"], [1], (0.6, 1.1), steep=0.9, sink=0.05); heap(46, -1.2, 3, 2.4, 4.5, ["nail"], [1], steep=1.0, sink=0.0)
    heap(120, 6.5, 0, 3.6, 12, ["rock0", "rock1", "rock2"], [0.34, 0.33, 0.33], (0.3, 1.3), steep=1.2, sink=0.08); heap(60, -8, 2, 7, 14, ["rock0", "rock1", "rock2"], [0.34, 0.33, 0.33], (0.15, 0.6), steep=1.2, sink=0.05); heap(14, -1.5, 3.5, 3.4, 5.0, ["plank0"], [1], (0.5, 1.0))
    print("lift", 0.0); print("cliff", len(cliff.f), "rocks", len(rocks.f), "figures", len(fig.f), "timbers", len(tim.f))
    return [("hull_section", tim)], [("statues", fig, "artefact"), ("finds", oth, "artefact"), ("boulders", rocks, "rock"), ("cliff_foot", cliff, "rock")], (), S.list("loose_")
