"""
carrierkit — what aircraft carriers have in common: the flight deck with its lift wells, the walls of the hangars, galleries and gun tubs along the edge,
pillars, islands, funnels (upright, slab-sided, or turned down over the side), the guns and the aeroplanes of 1942 (needs numpy).

    Y = Carrier(…same arguments as Warship / Yard…)
    Y.fit(HD=…, FD=…, ends=(d0, d1), port=…, stbd=…, side=…, hang=(a, b), lifts=[(a, b, x0, x1)], fy=…)
    Y.flight(…) Y.sheet(…) Y.across(…) Y.gallery(…) Y.tub(…) Y.posts(…) Y.hangar(…) Y.tower(…)   lists of meshes
    warbird(kind)  gun(C, kind)  slab_funnel(…)  downtake(…)  strokes(…)

Coordinates as in tools/yardkit.py. Grew out of the Oriskany (model_sources/Q562053_ship.py); first used for the Yorktown (model_sources/Q311245_ship.py).
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.
"""
from __future__ import annotations

import math

import numpy as np

from geomkit import mindist
from hullkit import Things, corrode, bar
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from warkit import Warship, rifle, shell, lamp, rangefinder, P2, DARK
from wreckkit import refine, tear, wall, compact
from yardkit import keep, Yard


def marks(q, c): return np.array([a + (b - a) * k / max(1, math.ceil((b - a) / c)) for a, b in zip(q[:-1], q[1:]) for k in range(max(1, math.ceil((b - a) / c)))] + [q[-1]])


def flip(m): return Mesh(m.v, m.f[:, ::-1], m.c)


def plate(p, t, col):
    """A flat piece of any outline (its corners in order), t thick."""
    p = np.array(p, float); n = sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1)); n = n / np.linalg.norm(n); m = len(p)
    return Mesh(np.r_[p - n * t / 2, p + n * t / 2], [(0, i + 1, i) for i in range(1, m - 1)] + [(m, m + i, m + i + 1) for i in range(1, m - 1)] + [q for i in range(m) for j in [(i + 1) % m] for q in ((i, j, m + j), (i, m + j, m + i))], col)


def leaf(p, t, col):
    """A thin tail surface: sharp round its outline (corners in order), t thick over its middle."""
    p = np.array(p, float); n = np.cross(p[1] - p[0], p[-1] - p[0]); n = n / np.linalg.norm(n); m = len(p); q = p.mean(0) + (p - p.mean(0)) * 0.72; f = []
    for i in range(m): j = (i + 1) % m; f += [(i, j, m + j), (i, m + j, m + i), (j, i, 2 * m + i), (j, 2 * m + i, 2 * m + j)]
    for i in range(1, m - 1): f += [(m, m + i, m + i + 1), (2 * m, 2 * m + i + 1, 2 * m + i)]
    return Mesh(np.r_[p, q + n * t / 2, q - n * t / 2], f, col)


GLY = {"0": ".3,0,0,.3 0,.3,0,.7 0,.7,.3,1 .3,1,.7,1 .7,1,1,.7 1,.7,1,.3 1,.3,.7,0 .7,0,.3,0", "2": "0,.8,.3,1 .3,1,.7,1 .7,1,1,.75 1,.75,0,0 0,0,1,0", "3": "0,.9,.3,1 .3,1,.7,1 .7,1,1,.75 1,.75,.7,.53 .7,.53,.3,.53 .7,.53,1,.27 1,.27,.7,0 .7,0,.3,0 .3,0,0,.1", "5": "1,1,0,1 0,1,0,.55 0,.55,.7,.55 .7,.55,1,.3 1,.3,.7,0 .7,0,0,.05", "8": ".3,.52,0,.75 0,.75,.3,1 .3,1,.7,1 .7,1,1,.75 1,.75,.7,.52 .7,.52,.3,.52 .3,.52,0,.27 0,.27,.3,0 .3,0,.7,0 .7,0,1,.27 1,.27,.7,.52",
       "X": "0,0,1,1 0,1,1,0",
       "a": "0,.92,1,.92 1,.92,.58,.5 .5,.74,.5,.4 .5,.4,.12,0", "k": "0,.7,1,.7 1,.7,.86,.04 .86,.04,.64,.12 .5,1,.45,.5 .45,.5,.05,0"}           # a, k: the katakana A and KA


def strokes(text, o, ux, uy, h, col, w=0.16, t=0.05, wide=0.62):
    """Painted signs on a flat face: o = lower left corner, ux and uy its directions."""
    o, ux, uy = (np.asarray(q, float) for q in (o, ux, uy)); n = np.cross(ux, uy); P = []; u = 0.0
    for c in text:
        for q in (GLY.get(c) or Yard.GL[c]).split():
            a = [float(e) for e in q.split(",")]; p, e = (o + ux * (u + a[i] * wide * h) + uy * a[i + 1] * h for i in (0, 2)); s = (e - p) / np.linalg.norm(e - p); b = np.cross(n, s) * w * h / 2; p, e = p - s * w * h / 2, e + s * w * h / 2; v = [q + n * z for z in (0.0, t) for q in (p - b, e - b, e + b, p + b)]
            P.append(refine(Mesh(v, [(4, 5, 6), (4, 6, 7)] + [f for i in range(4) for j in [(i + 1) % 4] for f in ((i, j, 4 + j), (i, 4 + j, 4 + i))], col), 3))
        u += (wide + 0.3) * h
    return P


# ── Guns ─────────────────────────────────────────────────────────────────────
def gun(C, kind):
    """The guns of carriers that tools/warkit.py lacks, trained to +z, foot on y = 0."""
    g, s, k = C["grey"], C["sup"], C["black"]; P = []
    if kind in ("us538", "us525"):                                                  # 5-inch single, open mount
        ln, e = (4.9, 0.25) if kind == "us538" else (3.3, 0.35)
        P = [lathe([(1.55, 0), (1.55, 0.16), (1.15, 0.26), (1.05, 0.7)], g, seg=16), refine(box(0.32, 1.5, 1.7, s), 1.2).T(0.62, 0.6, -0.1), refine(box(0.32, 1.5, 1.7, s), 1.2).T(-0.62, 0.6, -0.1), rifle(C, ln, 0.064, 0.22, e, seg=9).T(0, 1.75, 0.2), refine(box(0.62, 0.62, 1.7, g), 1).R(-e, 0, 0).T(0, 1.5, -0.7)]
        P += [box(0.5, 0.07, 0.5, k).T(q * 1.15, 0.75, -0.5) for q in (-1, 1)] + [tube([(q * 0.7, 0.7, -0.4), (q * 1.15, 0.75, -0.5), (q * 1.15, 1.3, -0.75)], 0.05, k, seg=4) for q in (-1, 1)] + [cyl(0.2, 0.2, 0.06, k, seg=8).R(0, 0, P2).T(q * 0.8, 1.5, 0.2) for q in (-1, 1)]
    elif kind == "q11":                                                             # quadruple 1.1-inch
        P = [lathe([(1.35, 0), (1.35, 0.14), (0.9, 0.24), (0.8, 0.7)], g, seg=14), refine(box(1.9, 0.5, 1.8, g), 1.2).T(0, 0.6, -0.3)] + [rifle(C, 1.9, 0.014, 0.075, 0.5, seg=6).T(x, 1.5, 0.0) for x in (-0.48, -0.16, 0.16, 0.48)] + [box(0.18, 0.42, 0.7, k).R(-0.5, 0, 0).T(x, 1.2, -0.4) for x in (-0.48, -0.16, 0.16, 0.48)] + [box(0.12, 0.9, 1.0, s).T(e * 0.8, 0.8, -0.1) for e in (-1, 1)] + [box(0.4, 0.07, 0.4, k).T(e * 1.15, 0.75, -0.5) for e in (-1, 1)] + [tube([(e * 0.85, 0.9, -0.4), (e * 1.15, 0.79, -0.5)], 0.05, k, seg=4) for e in (-1, 1)]
    elif kind == "o20":                                                             # 20 mm on its pedestal, with the shield
        P = [lathe([(0.42, 0), (0.42, 0.06), (0.15, 0.2), (0.12, 1.1)], g, seg=8), rifle(C, 1.55, 0.012, 0.05, 0.6, seg=6).T(0, 1.35, 0.05), plate([(-0.5, 0.95, 0.3), (0.5, 0.95, 0.3), (0.42, 1.8, 0.2), (-0.42, 1.8, 0.2)], 0.04, s), box(0.12, 0.2, 0.75, k).R(-0.6, 0, 0).T(0, 1.1, -0.25), cyl(0.16, 0.16, 0.2, k, seg=9).T(0, 1.5, 0.0), tube([(-0.25, 0.95, -0.75), (-0.05, 1.1, -0.45), (0.25, 0.95, -0.75)], 0.03, k, seg=4)]
    elif kind == "d25":                                                             # twin 25 mm Type 96
        P = [lathe([(0.8, 0), (0.8, 0.1), (0.42, 0.22), (0.36, 0.75)], g, seg=11), box(1.15, 0.28, 1.0, g).T(0, 0.7, -0.05)] + [rifle(C, 1.75, 0.016, 0.055, 0.45, seg=6).T(x, 1.25, 0.1) for x in (-0.2, 0.2)] + [box(0.1, 0.34, 0.18, k).T(x, 1.35, 0.0) for x in (-0.2, 0.2)] + [box(0.13, 0.6, 0.8, s).T(e * 0.5, 0.75, 0.0) for e in (-1, 1)] + [box(0.35, 0.06, 0.35, k).T(e * 0.78, 0.68, -0.45) for e in (-1, 1)] + [tube([(e * 0.5, 0.8, -0.3), (e * 0.78, 0.72, -0.45)], 0.04, k, seg=4) for e in (-1, 1)]
    elif kind == "case20":                                                          # the 20 cm gun in its casemate drum
        P = [lathe([(2.0, 0), (2.0, 2.3), (1.85, 2.6), (1.2, 2.85), (0, 2.95)], s, seg=22), rifle(C, 9.0, 0.1, 0.36, 0.04, seg=12).T(0, 1.35, 1.2), lathe([(0.62, -0.2), (0.6, 0.4), (0.4, 0.9)], k, seg=12, axis="z").T(0, 1.35, 1.75)]
    elif kind == "us5tw":                                                           # twin 5-inch/38 in its closed house
        P = [lathe([(2.1, 0), (2.1, 0.12), (1.9, 0.2)], g, seg=20), shell([(1.5, 2.2), (2.25, 1.5), (2.35, -1.9), (2.0, -2.4)], [(1.4, 3.0, 1.5), (2.0, 3.05, 1.0), (2.1, 3.05, -1.8), (1.8, 3.0, -2.2)], 0.15, s, cell=1.5)] + [rifle(C, 4.7, 0.064, 0.21, e, seg=9).T(x, 1.75, 1.75) for x, e in ((-0.95, 0.35), (0.95, 0.35))] + [lathe([(0.34, -0.2), (0.32, 0.3), (0.22, 0.6)], k, seg=9, axis="z").R(-0.35, 0, 0).T(x, 1.75, 1.75) for x in (-0.95, 0.95)]
        P += [refine(box(0.75, 0.5, 0.8, s), 1).T(1.2, 2.95, -0.3), lathe([(0.5, 0), (0.5, 0.25), (0.3, 0.42), (0, 0.45)], s, seg=10).T(-1.1, 3.0, -0.4)] + [box(0.06, 1.5, 0.8, k).T(q * 2.3, 0.6, -0.9) for q in (-1, 1)]
    elif kind == "q40":                                                             # quadruple 40 mm Bofors
        P = [lathe([(1.75, 0), (1.75, 0.14), (1.2, 0.26), (1.05, 0.65)], g, seg=16), refine(box(3.0, 0.14, 2.6, g), 1.5).T(0, 0.62, -0.4), refine(box(2.3, 0.9, 1.5, g), 1.2).T(0, 0.76, -0.2)] + [rifle(C, 2.5, 0.02, 0.085, 0.45, seg=6).T(x, 1.6, 0.35) for x in (-0.95, -0.7, 0.7, 0.95)] + [lathe([(0.05, 2.35), (0.13, 2.62), (0.11, 2.62), (0.04, 2.38)], k, seg=7, axis="z").R(-0.45, 0, 0).T(x, 1.6, 0.35) for x in (-0.95, -0.7, 0.7, 0.95)]
        P += [refine(box(0.7, 0.75, 1.1, k), 1).R(-0.3, 0, 0).T(x, 1.2, -0.35) for x in (-0.82, 0.82)] + [plate([(e * 0.35, 0.8, 0.95), (e * 1.7, 0.8, 0.95), (e * 1.7, 1.9, 0.7), (e * 0.35, 1.9, 0.7)], 0.05, s) for e in (-1, 1)] + [box(0.45, 0.07, 0.45, k).T(e * 1.65, 1.1, -0.5) for e in (-1, 1)] + [tube([(e * 1.2, 0.8, -0.4), (e * 1.65, 1.12, -0.5)], 0.05, k, seg=4) for e in (-1, 1)]
    elif kind == "dir":                                                             # a director or range-finder tub
        P = [lathe([(0.9, 0), (0.9, 0.9), (1.35, 1.0), (1.35, 2.3), (1.1, 2.6), (0, 2.7)], s, seg=14), refine(cyl(0.24, 0.24, 4.2, s, seg=8), 2).R(0, 0, P2).T(2.1, 1.75, 0)]
    return keep(P)


# ── Aeroplanes ───────────────────────────────────────────────────────────────
BIRDS = {  # length, span, fuselage half width, height of its axis, cowl radius, wing: root, tip chord, height, dihedral; canopy from, to (fraction from the nose), fixed gear
    "sbd": (10.1, 12.65, 0.62, 1.75, 0.68, 2.9, 1.5, -0.5, 0.09, 0.24, 0.6, 0), "tbd": (10.7, 15.2, 0.68, 1.9, 0.66, 3.2, 1.8, -0.5, 0.08, 0.2, 0.62, 0), "f4f": (8.8, 11.6, 0.66, 1.7, 0.66, 2.7, 1.7, 0.05, 0.05, 0.32, 0.5, 0),
    "zero": (9.05, 12.0, 0.52, 1.7, 0.56, 2.6, 1.2, -0.4, 0.09, 0.28, 0.52, 0), "val": (10.2, 14.4, 0.6, 1.8, 0.62, 3.0, 1.2, -0.5, 0.1, 0.24, 0.6, 1), "kate": (10.3, 15.5, 0.6, 1.8, 0.6, 3.2, 1.3, -0.5, 0.09, 0.22, 0.64, 0),
    "sb2c": (11.2, 15.2, 0.7, 1.95, 0.74, 3.3, 1.8, -0.35, 0.05, 0.26, 0.66, 0), "tbm": (12.2, 16.5, 0.85, 2.1, 0.78, 3.5, 1.9, -0.1, 0.08, 0.22, 0.62, 0), "f6f": (10.2, 13.05, 0.74, 1.85, 0.74, 3.2, 1.9, -0.45, 0.09, 0.32, 0.5, 0)}


def star(r, top=True):
    """The insignia of 1942: a white star on a blue disc, flat, facing up."""
    pts = [(r * (0.94 if k % 2 == 0 else 0.37) * math.sin(k * math.pi / 5), 0.012, r * (0.94 if k % 2 == 0 else 0.37) * math.cos(k * math.pi / 5)) for k in range(10)]
    return merge([cyl(r, r, 0.006, (0.14, 0.2, 0.42), seg=18), Mesh([(0, 0.014, 0)] + pts, [(0, k + 1, (k + 1) % 10 + 1) for k in range(10)], (0.92, 0.92, 0.9))])


def warbird(kind, up, low, dark=(0.1, 0.1, 0.11), glass=(0.16, 0.2, 0.22), fold=False, mark=None, lost=(), prop=True, cowl=None):
    """A carrier aeroplane of 1942 standing on its wheels, nose to +z, its middle over the origin. fold: wings folded; mark: 'us' or 'jp';
    lost: any of 'port', 'stbd' (wings), 'engine', 'tail', 'gear', 'glass'. Drawn from its published dimensions, without unit markings."""
    ln, sp, w, y, rc, cr, ct, wy, di, c0, c1, fixed = BIRDS[kind]; h = ln / 2; P = []; rib = tuple(q * 0.8 for q in up)
    z = lambda t: h - 0.55 - t * (ln - 0.55)
    n = 14; T_ = [0.02, 0.1, 0.2, 0.34, 0.5, 0.66, 0.82, 0.93, 1.0]; HW = [w * q for q in (0.98, 1.0, 1.0, 0.98, 0.84, 0.62, 0.36, 0.2, 0.06)]; HH = [w * q for q in (1.02, 1.12, 1.18, 1.16, 1.02, 0.8, 0.52, 0.34, 0.16)]; CY = [0, 0, 0, 0, 0.05, 0.12, 0.2, 0.24, 0.26]
    if kind == "f4f": HH = [q * 1.18 for q in HH]
    v, c = [], []
    for t, a, b, e in zip(T_, HW, HH, CY):
        for k in range(n): q = 2 * math.pi * k / n; v.append((a * math.sin(q), y + e + b * math.cos(q), z(t))); c.append(up if math.cos(q) > -0.35 else low)
    f = [q for i in range(len(T_) - 1) for k in range(n) for j in [(k + 1) % n] for q in ((i * n + k, (i + 1) * n + j, i * n + j), (i * n + k, (i + 1) * n + k, (i + 1) * n + j))]; m = Mesh(v, f); m.c = np.array(c, float)
    if np.cross(m.v[m.f[0, 1]] - m.v[m.f[0, 0]], m.v[m.f[0, 2]] - m.v[m.f[0, 0]])[1] < 0: m = flip(m)
    P.append(m)
    if "engine" not in lost:
        P += [lathe([(rc * 1.0, -1.0), (rc * 1.07, -0.6), (rc * 1.04, 0.05), (rc * 0.93, 0.2), (rc * 0.84, 0.12), (rc * 0.8, -0.25)], cowl or up, seg=18, axis="z").T(0, y, h - 0.45), lathe([(rc * 0.82, -0.3), (0.0, -0.28)], dark, seg=14, axis="z").T(0, y, h - 0.45), lathe([(0, 0.52), (0.12, 0.42), (0.2, 0.1), (0.24, -0.25)], dark, seg=10, axis="z").T(0, y, h - 0.4)]
        P += [lathe([(0.09, 0.3), (0.13, 0.3), (0.13, rc * 0.76), (0.05, rc * 0.78)], (0.3, 0.3, 0.3), seg=6).R(0, 0, q).T(0, y, h - 0.62) for q in np.linspace(0, 2 * math.pi, 10)[:-1]]
        if prop: P += [plate([(-0.06, 0.1, 0.0), (0.09, 0.1, 0.06), (0.14, 0.8, 0.05), (0.08, 1.5, 0.02), (-0.04, 1.55, 0), (-0.1, 0.8, -0.03)], 0.045, dark).R(0, 0, q).T(0, y, h - 0.12) for q in (0.35, 0.35 + 2.094, 0.35 + 4.189)]
    # the greenhouse: glass and its frames
    a, b = z(c0), z(c1); top = lambda s: 0.62 * w * math.sin(math.pi * min(1, max(0, 0.12 + 0.8 * s))) ** 0.5 + w * 1.06; st = np.linspace(0, 1, 7); G = [[(0.62 * w * e, y + w * 0.92, a + (b - a) * s), (0.5 * w * e, y + top(s) * 0.94, a + (b - a) * s), (0.0, y + top(s), a + (b - a) * s)] for s in st for e in (1, -1)]
    if "glass" not in lost:
        q = np.array([[*g[0:3], G[2 * i + 1][1], G[2 * i + 1][0]] for i, g in enumerate(G[::2])]).reshape(-1, 3); f = [t for i in range(6) for j in range(4) for k in [5 * i + j] for t in ((k, k + 1, k + 5), (k + 1, k + 6, k + 5))]; m = Mesh(q, f, glass); ok = np.cross(q[1] - q[0], q[5] - q[0])[0] > 0; P.append(m if ok else flip(m))
        P += [plate([(-0.5 * w, y + top(0) * 0.94, a), (0.5 * w, y + top(0) * 0.94, a), (0.55 * w, y + w * 0.7, a + 0.55), (-0.55 * w, y + w * 0.7, a + 0.55)], 0.03, glass)]
    for i in range(7): P.append(tube([G[2 * i][0], G[2 * i][1], G[2 * i][2], G[2 * i + 1][1], G[2 * i + 1][0]], 0.028, up if "glass" not in lost else dark, seg=4))
    P += [tube([(G[2 * i + e][1]) for i in range(7)], 0.028, up if "glass" not in lost else dark, seg=4) for e in (0, 1)]
    # wings, tail
    zr = h - (2.4 if kind != "f4f" else 2.1); x_ = lambda s: s * sp / 2; le = lambda s: zr - (0.55 if kind != "tbd" else 0.3) * s; ch = lambda s: cr + (ct - cr) * s; yy = lambda s: y + wy + di * max(0.0, x_(s) - 1.6)
    def wing(s0, s1, e, seg=4):
        V, F = [], []; S_ = np.linspace(s0, s1, seg + 1); tip = s1 > 0.99
        for s in S_:
            c = ch(s) * (0.55 if tip and s == S_[-1] else 1); th = 0.14 * ch(s) * (0.55 if tip and s == S_[-1] else 1); u = le(s) - (0.2 * ch(s) if tip and s == S_[-1] else 0)
            for q, t in ((0, 0), (0.08, 0.36), (0.3, 0.56), (0.65, 0.34), (1, 0.03), (1, -0.03), (0.5, -0.36), (0.12, -0.32)): V.append((e * x_(s), yy(s) + t * th, u - q * c))
        k8 = 8
        for i in range(seg):
            for k in range(k8): j = (k + 1) % k8; F += [(i * k8 + k, (i + 1) * k8 + j, i * k8 + j), (i * k8 + k, (i + 1) * k8 + k, (i + 1) * k8 + j)]
        for o in (0, seg * k8): F += [(o, o + k, o + k + 1) for k in range(1, 7)] + [(o, o + k + 1, o + k) for k in range(1, 7)]
        m = Mesh(V, F, up); q = m.v[m.f]; nn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); mid = q.mean(1); want = np.where(mid[:, 1] > np.interp(np.abs(mid[:, 0]), [x_(s) for s in S_], [yy(s) for s in S_]), 1, -1); bad = nn[:, 1] * want < 0; bad[-24:] = False; m.f[bad] = m.f[bad][:, ::-1]
        lo = np.isin(np.arange(len(m.v)) % 8, (5, 6, 7)); m.c = np.where(lo[:, None], low, up).astype(float)
        out = [m] + [bar((e * x_(s), yy(s) + 0.05 * ch(s), le(s) - 0.74 * ch(s)), (e * x_(min(1, s + (s1 - s0) * 0.48)), yy(min(1, s + (s1 - s0) * 0.48)) + 0.04 * ch(s), le(s) - 0.74 * ch(min(1, s + (s1 - s0) * 0.48))), 0.02, 0.05, rib, 1) for s in ([s0 + 0.04, s0 + (s1 - s0) * 0.52] if s1 > 0.9 else [])]
        if mark and s1 > 0.9:                                                       # the insignia, laid on the curve of the wing
            r = ch(0.68) * (0.36 if mark == "jp" else 0.4); d = refine(star(r) if mark == "us" else cyl(r, r, 0.008, (0.62, 0.1, 0.08), seg=18), 0.35).T(e * x_(0.68), 0, le(0.68) - 0.4 * ch(0.68)); u = np.abs(d.v[:, 0]) / (sp / 2); c = cr + (ct - cr) * u; q_ = np.clip((zr - (0.55 if kind != "tbd" else 0.3) * u - d.v[:, 2]) / c, 0, 1)
            d.v[:, 1] += np.interp(np.abs(d.v[:, 0]), [x_(k) for k in S_], [yy(k) for k in S_]) + np.interp(q_, [0, 0.08, 0.3, 0.65, 1], [0, 0.36, 0.56, 0.34, 0.03]) * 0.14 * c + 0.014; out.append(d)
        return keep(out)
    fs = {"tbd": 0.5, "f4f": 0.3, "kate": 0.55, "sb2c": 0.45, "tbm": 0.36, "f6f": 0.36}.get(kind, 0.99)
    for e, nme in ((1, "port"), (-1, "stbd")):
        if nme in lost: P.append(wing(0.0, 0.22, e, 1)); continue
        if not fold or fs > 0.9: P.append(wing(0.0, 1.0, e, 5)); continue
        P.append(wing(0.0, fs, e, 2)); m = wing(fs, 1.0, e, 3); px, py, pz = e * x_(fs), yy(fs), le(fs) - 0.4 * ch(fs)
        if kind in ("f4f", "tbm", "f6f"): m = m.T(-px, -py, -pz).R(0, 0, -e * 0.0).R(-P2, 0, 0).R(0, e * (math.pi / 2 - 0.12), 0).T(px + e * 0.1, py + 0.15, pz + 0.2)          # folded back against the sides
        else: m = m.T(-px, -py, -pz).R(0, 0, e * 2.0).T(px, py + 0.1, pz)                                                                                  # folded up over the back
        P.append(m)
    if "tail" not in lost:
        zt = -h + 1.75; ts = sp * 0.34; P += [leaf([(e * u * ts / 2, y + 0.33 + 0.03 * u, zt - w_) for u, w_ in ((0.04, 0), (0.78, 0.36), (0.92, 0.48), (1.0, 0.7), (1.0, 0.95), (0.92, 1.17), (0.75, 1.3), (0.04, 1.42))], 0.1, up) for e in (-1, 1)] + [leaf([(0, y + a_, zt + b_) for a_, b_ in ((0.24, 0.8), (0.62, 0.3), (1.42, -0.42), (1.66, -0.62), (1.76, -0.88), (1.72, -1.2), (1.5, -1.5), (0.9, -1.66), (0.08, -1.66))], 0.11, up)]
    if "gear" not in lost:
        gx = (1.45 if kind != "f4f" else 0.85); r = 0.4
        for e in (-1, 1): P += [cyl(r, r, 0.2, dark, seg=11).R(0, 0, P2).T(e * gx + 0.1, r, zr - 0.35), tube([(e * gx, r, zr - 0.35), (e * gx * (0.98 if kind != "f4f" else 0.6), y + wy + 0.05, zr - 0.7)], 0.09 if not fixed else 0.2, low, seg=5)] + ([refine(lathe([(0, 0.6), (0.24, 0.4), (0.27, 0), (0, -0.8)], up, seg=8, axis="z"), 2).T(e * gx, r + 0.15, zr - 0.35)] if fixed else [])
        P += [cyl(0.16, 0.16, 0.12, dark, seg=8).R(0, 0, P2).T(0.06, 0.16, -h + 1.2), tube([(0, 0.18, -h + 1.2), (0, y - 0.05, -h + 1.0)], 0.05, low, seg=4)]
    m = keep(P)
    if "gear" not in lost:                                                          # tail down
        a = math.atan2(y - 0.75, ln * 0.72); m.R(-a, 0, 0); m.T(0, -m.v[:, 1].min(), 0)
    return m


def aged(m, seed, dull=0.7):
    """An aeroplane long under water: its paint dulled in patches, silt on what looks up."""
    n = fbm(m.v + seed, 0.7, seed, 3)[:, None]; m.c = np.clip(m.c * (dull * (0.62 + 0.76 * n)), 0, 1); k = np.clip((fbm(m.v - seed, 0.5, seed + 3, 3) - 0.42) * 2.4, 0, 0.7)[:, None]; m.c = m.c * (1 - k) + np.array([0.42, 0.38, 0.3]) * k; return m


# ── Funnels ──────────────────────────────────────────────────────────────────
def oval(hw, ln, n=8):
    """A stadium: two straight sides and round ends, hw half wide (x), ln long (z), round its middle."""
    a = np.linspace(-P2, P2, n + 1); r = min(hw, ln / 2); q = ln / 2 - r; f = [(hw * math.cos(t), q + r * math.sin(t)) for t in a[a >= 0]]; s = [(x, z) for x, z in f]; full = s + [(-x, z) for x, z in s[::-1][1:]]; return full + [(-x, -z) for x, z in full]


def slab_funnel(Y, d, x, y0, h, hw, ln, seed, rake=0.0, cap=None, rot=0.06, uptakes=3):
    """An upright funnel with flat sides, round ends; open on top, with the mouths of its uptakes."""
    C = Y.C; O = oval(hw, ln); n = len(O); ys = marks([0.0, h - 1.2, h - 0.25, h] if h > 3 else [0.0, h], 2.4); v = [(x + p * (1.03 if q > h - 1.25 else 1), y0 + q, Y.zd(d) + e * (1.01 if q > h - 1.25 else 1) - rake * q / h) for q in ys for p, e in O]; f = [t for i in range(len(ys) - 1) for j in range(n) for a, b in [(i * n + j, i * n + (j + 1) % n)] for t in ((a, b, a + n), (b, b + n, a + n))]
    m = Mesh(v, f, C["fun"]); q = m.v[m.f]; m = flip(m) if ((np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * (q.mean(1) - [x, y0, Y.zd(d)])).sum(1) < 0).mean() > 0.5 else m; m = refine(m, 3.2)
    if cap and Y.NEW: m.c = np.where((m.v[:, 1] > y0 + h - cap)[:, None], C["black"], m.c)
    P = [Y.Z(m, rot, seed, cell=3.2, fine=1.3)]; w = ln / uptakes
    for i in range(uptakes): P.append(refine(lathe([(1, 0), (1, 1)], C["black"], seg=16), 5).S(hw * 0.86, 1.6 if Y.NEW else h * 0.8, w * 0.42).T(x, y0 + h - (1.75 if Y.NEW else h * 0.82), Y.zd(d) - rake + ln / 2 - w * (i + 0.5)))
    P += [refine(plate([(x - hw * 0.98, y0 + h - 1.3, Y.zd(d) + e * ln / 2 * 0.86 - rake) for e in (-1,)] + [(x + hw * 0.98, y0 + h - 1.3, Y.zd(d) - ln / 2 * 0.86 - rake), (x + hw * 0.98, y0 + h - 1.3, Y.zd(d) + ln / 2 * 0.86 - rake), (x - hw * 0.98, y0 + h - 1.3, Y.zd(d) + ln / 2 * 0.86 - rake)], 0.1, C["black"]), 4)] if Y.NEW else []
    P += [tube([(x + e * (hw + 0.05), y0 + h * q, Y.zd(d) + z) for z in np.linspace(-ln / 2 + hw, ln / 2 - hw, 4)], 0.06, C["grey"], seg=4) for e in (-1, 1) for q in (0.45, 0.85)]
    return P


def downtake(Y, d, path, th, ln, seed, s=-1, rot=0.05, gap=1.5):
    """A funnel turned down over the side: path [(x, y)] of its middle line, th thick, ln long (along the ship)."""
    C = Y.C; O = oval(th / 2, ln, 6); n = len(O); p = np.array(path, float); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; nn = np.c_[-t[:, 1], t[:, 0]]; v = [(s * (q[0] + e[0] * a), q[1] + e[1] * a, Y.zd(d) + z) for q, e in zip(p, nn) for a, z in O]
    f = [k for i in range(len(p) - 1) for j in range(n) for a, b in [(i * n + j, i * n + (j + 1) % n)] for k in ((a, b, a + n), (b, b + n, a + n))]; m = Mesh(v, f, C["fun"]); q = m.v[m.f]; cen = np.array([[s * a, b, Y.zd(d)] for a, b in p]); near = cen[np.linalg.norm(q.mean(1)[:, None, :2] - cen[None, :, :2], axis=2).argmin(1)]; near[:, 2] = q.mean(1)[:, 2] * 0.5 + Y.zd(d) * 0.5
    if ((np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * (q.mean(1) - near)).sum(1) < 0).mean() > 0.5: m = flip(m)
    P = [Y.Z(refine(m, 3.4), rot, seed, cell=3.0, fine=1.3)]
    for i in range(1, len(p) - 1, 2): P.append(tube([(s * (p[i, 0] + nn[i, 0] * a * 1.03), p[i, 1] + nn[i, 1] * a * 1.03, Y.zd(d) + z * 1.01) for a, z in O + O[:1]], 0.1, C["grey"], seg=4))
    e = p[-2]; g = nn[-2]; w = [(s * (e[0] + g[0] * a * 0.98), e[1] + g[1] * a * 0.98, Y.zd(d) + z * 0.98) for a, z in O]; P.append(Mesh([(s * e[0], e[1], Y.zd(d))] + w, [t_ for j in range(n) for t_ in ((0, 1 + j, 1 + (j + 1) % n), (0, 1 + (j + 1) % n, 1 + j))], C["black"]))
    return P


# ── The ship ─────────────────────────────────────────────────────────────────
class Carrier(Warship):
    clear = ()                                                                      # stretches of the hangar's walls left bare: [(side, d0, d1)]
    lost = None                                                                     # field over the points of the ship: > 0 where the upperworks are gone (the wreck)

    def fit(self, HD, FD, ends, port, stbd, side, hang, lifts=(), fy=None, gd=None):
        """HD, FD: hangar and flight deck; ends of the flight deck; port, stbd: half widths of it at d; side(d): half width of the hangar's walls; hang: its ends; lifts: [(d0, d1, x0, x1)]; gd: height of the galleries."""
        self.HD, self.FD, self.ends, self.wide, self.wall_, self.hang, self.lifts = HD, FD, ends, {1: port, -1: stbd}, side, hang, list(lifts); self.fy = fy or (lambda d: FD); self.GD = gd or FD - 2.9; return self

    def lose(self, P):
        """What the wreck no longer has: each piece cut along the field self.lost."""
        if self.NEW or self.lost is None: return P
        out = []
        for m in P:
            if m is None or not len(m.f): continue
            g = self.lost(m.v)[m.f]; lo, hi = g.min(1), g.max(1)
            if lo.min() > 0: continue
            if hi.max() <= 0: out.append(m); continue
            near = (hi > -0.8) & (lo < 1.2); q = [Mesh(m.v, m.f[(hi <= 0) & ~near], m.c)]
            if near.any(): q.append(tear(refine(compact(Mesh(m.v, m.f[near], m.c)), 1.3, lambda p: np.abs(self.lost(p)) < 0.7), self.lost, thick=0.04, crumbs=0.3))
            q = [compact(k) for k in q if len(k.f)]
            if q: out.append(merge(q))
        return out

    # ── flight deck ──────────────────────────────────────────────────────────
    def flight(self, wounds=(), seed=31, pits=(), girders=5.0, over=None, rim=0.34, shut=True, rot=0.03):
        """The deck, its rim, girders below, brackets under what overhangs, the lifts (up when she sails). wounds [(d, x, radius)]; pits: indexes of the lifts lying below in their wells."""
        new = self.NEW; C, zd, FD, fy = self.C, self.zd, self.FD, self.fy; k = C["iron"]; a, b = self.ends; P = []; L_ = self.lifts
        ds = marks(sorted({a, a + 1.4, a + 3, b - 3, b - 1.4, b} | {q for h in L_ for q in h[:2]}), 3.3); base = [x for x in np.linspace(-16.5, 16.5, 11) if all(abs(x - q) > 1.0 for h in L_ for q in h[2:])]; xs = np.array(sorted(set(base) | {q for h in L_ for q in h[2:]} | {-99.0, 99.0}))
        n = len(xs); v = [(float(np.clip(x, -self.wide[-1](d), self.wide[1](d))), fy(d), zd(d)) for d in ds for x in xs]; f = []
        for i in range(len(ds) - 1):
            for j in range(n - 1):
                dm = (ds[i] + ds[i + 1]) / 2
                if any(h[0] < dm < h[1] and h[2] - 0.01 <= max(xs[j], -40) and xs[j + 1] <= h[3] + 0.01 for h in L_): continue
                q = i * n + j; f += [(q, q + 1, q + n), (q + 1, q + n + 1, q + n)]
        m = Mesh(v, f, C["deck"]); q = m.v[m.f]; m = compact(Mesh(m.v, m.f[np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 1e-4], m.c))
        if not new: m = corrode(m, rot, seed, cell=3.6, fine=1.3, cut=(lambda p: np.maximum.reduce([q - np.hypot(p[:, 0] - x, p[:, 2] - zd(d)) + 0.9 * q * (fbm(p, 0.4, 53, 3) - 0.5) for d, x, q in wounds])) if wounds else None)
        P.append(m); P.append(Mesh(m.v - [0, 0.09, 0], m.f[:, ::-1], k))
        for s in (1, -1): P.append(refine(tube([(s * (self.wide[s](d) - 0.05), fy(d) - rim, zd(d)) for d in ds], rim, k, seg=6), 3.4))
        for d in (a, b): P.append(refine(box(self.wide[1](d) + self.wide[-1](d), rim * 1.6, 0.25, k), 3).T((self.wide[1](d) - self.wide[-1](d)) / 2, fy(d) - rim * 1.7, zd(d)))
        for d in np.arange(a + 3, b - 2, girders if not new else girders * 5):
            lo, hi = -self.wide[-1](d) + 0.4, self.wide[1](d) - 0.4; g = [(h[2], h[3]) for h in L_ if h[0] - 0.4 < d < h[1] + 0.4]; hs = [(lo, g[0][0]), (g[0][1], hi)] if g else [(lo, hi)]; P += [refine(box(q - p, 0.95, 0.22, k), 3.4).T((p + q) / 2, fy(d) - 1.05, zd(d)) for p, q in hs if q - p > 0.5]
        if not new:
            for x in (-9.5, -3.2, 3.2, 9.5):
                cu = sorted([a + 3, b - 3] + [q for h in L_ if h[2] < x < h[3] for q in h[:2]]); P += [refine(box(0.2, 0.5, v_ - u, k), 3.6).T(x, FD - 0.55, zd((u + v_) / 2)) for u, v_ in zip(cu[::2], cu[1::2])]
        for i, (u, w, x0, x1) in enumerate(L_):
            if new: P += [refine(box(x1 - x0 - 0.12, 0.3, w - u - 0.12, C["deck"]), 4).T((x0 + x1) / 2, FD - 0.31, zd((u + w) / 2))] + [bar((x0 if e < 0 else x1, FD + 0.02, zd(u)), (x0 if e < 0 else x1, FD + 0.02, zd(w)), 0.05, 0.12, C["black"], 3) for e in (-1, 1)] + [bar((x0, FD + 0.02, zd(q)), (x1, FD + 0.02, zd(q)), 0.05, 0.12, C["black"], 3) for q in (u, w)]
            elif i in pits: P += self.lift_down(u, w, x0, x1, self.HD + 0.05, 0.0, seed + i)
        return P

    def lift_down(self, u, w, x0, x1, y, tilt, seed):
        k = self.C["iron"]; m = [refine(box(x1 - x0 - 0.5, 0.18, w - u - 0.5, self.C["deck"]), 2.8).T(0, 0.5, 0)] + [refine(box(0.25, 0.5, w - u - 0.6, k), 3).T(x, 0, 0) for x in np.linspace(-(x1 - x0) * 0.42, (x1 - x0) * 0.42, 4)]; return [corrode(q, 0.05, seed + i, cell=2.6, fine=1.2).R(tilt, 0, 0).T((x0 + x1) / 2, y, self.zd((u + w) / 2)) if i == 0 else q.R(tilt, 0, 0).T((x0 + x1) / 2, y, self.zd((u + w) / 2)) for i, q in enumerate(m)]

    def brackets(self, a, b, step=6.0, least=1.3):
        """Under what overhangs the walls of the hangar."""
        P = []; k = self.C["iron"]; zd, FD = self.zd, self.FD
        for d in np.arange(a, b, step):
            for s in (1, -1):
                h, o = self.wall_(d), self.wide[s](d) - 0.5
                if o - h > least: P += [bar((s * (h - 0.05), FD - 0.5 - min(4.6, (o - h) * 0.8), zd(d)), (s * o, FD - 0.6, zd(d)), 0.34, 0.24, k, 3)]
        return P

    def posts(self, ds, xs, y0, y1=None, w=0.55, brace=True, step=2.6):
        """The pillars that carry the ends of the flight deck: at each d, at ±x, from the deck y0(d); braced lengthwise."""
        P = []; k = self.C["iron"]; g = y0 if callable(y0) else (lambda d: y0); top = lambda d: (self.fy(d) if y1 is None else y1) - 0.55
        for d in ds:
            for s in (-1, 1):
                for x in (xs(d) if callable(xs) else xs): P.append(refine(box(w, top(d) - g(d) + 0.05, w, k), step).T(s * x, g(d) - 0.03, self.zd(d)))
        for d0, d1 in zip(ds[:-1], ds[1:]):
            for s in (-1, 1):
                x0, x1 = (max(xs(q) if callable(xs) else xs) for q in (d0, d1))
                if brace: P += [bar((s * x0, g(d0) + 0.2, self.zd(d0)), (s * x1, top(d1) - 0.2, self.zd(d1)), 0.24, 0.2, k, 3), bar((s * x0, top(d0) - 0.2, self.zd(d0)), (s * x1, g(d1) + 0.2, self.zd(d1)), 0.24, 0.2, k, 3)]
        return P

    # ── walls ────────────────────────────────────────────────────────────────
    def sheet(self, s, a, b, y0, y1, holes, x, col, seed, rot=0.04, cell=3.2, double=False):
        """A wall along the ship on the side s, x(d) wide, with openings [(d0, d1, y0, y1)]; y0, y1 numbers."""
        zd = self.zd; xx = x if callable(x) else (lambda d: x); ds = marks(sorted({a, b} | {q for h in holes for q in h[:2] if a < q < b}), cell); ys = marks(sorted({y0, y1} | {q for h in holes for q in h[2:] if y0 < q < y1}), 2.4); n = len(ys); v = [(s * xx(d), y, zd(d)) for d in ds for y in ys]; f = []
        for i in range(len(ds) - 1):
            for j in range(n - 1):
                dm, ym = (ds[i] + ds[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
                if any(h[0] < dm < h[1] and h[2] < ym < h[3] for h in holes): continue
                q = i * n + j; f += [(q, q + n, q + 1), (q + 1, q + n, q + n + 1)]
        if not f: return None
        f = np.array(f); m = Mesh(v, f if s > 0 else f[:, ::-1], col); return m if self.NEW else corrode(m, rot, seed, cell=3.6, fine=1.4)

    def across(self, d, y0, y1, hw, holes, col, seed, fwd=True, rot=0.04, x=0.0):
        """A wall across the ship, facing forward or aft, with openings [(x0, x1, y0, y1)] (doors are left shut on the ship as she sailed when they are narrow)."""
        H = [h for h in holes if not (self.NEW and h[1] - h[0] < 1.2)]; xs = marks(sorted({-hw, hw} | {q for e in H for q in e[:2] if abs(q) < hw}), 3.2); ys = marks(sorted({y0, y1} | {q for e in H for q in e[2:] if y0 < q < y1}), 2.4); n = len(xs)
        f = np.array([t for i in range(len(ys) - 1) for j in range(n - 1) if not any(a < (xs[j] + xs[j + 1]) / 2 < b and u < (ys[i] + ys[i + 1]) / 2 < w for a, b, u, w in H) for q in [i * n + j] for t in ((q, q + 1, q + n), (q + 1, q + n + 1, q + n))]); m = Mesh([(x + p, y, self.zd(d)) for y in ys for p in xs], f if fwd else f[:, ::-1], col)
        return m if self.NEW else corrode(m, rot, seed, cell=3.4, fine=1.4)

    def shutters(self, bays, y0, y1, x, down=lambda d: 0.0, s=(1, -1)):
        """Rolled shutters over the openings of a wall [(d0, d1)] per side; down(d): how much of the height is let down."""
        P = []; k = self.C["iron"]
        for e in s:
            for p, q in bays[e]:
                P += [refine(box(0.42, y1 - y0, 0.34, k), 2.6).T(e * (x(d) - 0.1), y0, self.zd(d)) for d in (p, q)] + [refine(cyl(0.36, 0.36, q - p, k, seg=9), 3.2).R(P2, 0, 0).T(e * (x((p + q) / 2) - 0.62), y1 - 0.42, self.zd(q))]; h = (y1 - y0) * down(p * e)
                if h > 0.3: P.append(self.sheet(e, p, q, y1 - h, y1, [], lambda d: x(d) - 0.22, k, 50 + int(p), 0.1))
                P += self.rail([(e * (x(d) - 0.25), y0, self.zd(d)) for d in np.linspace(p + 0.3, q - 0.3, 4)], 60 + p, 0.45, post=2.4)
        return P

    # ── galleries ────────────────────────────────────────────────────────────
    def gallery(self, s, a, b, x, y, w, shield=1.1, petals=0, col=None, step=4.0, rail=False, foot=None):
        """A platform along the side: from the half width x(d), w wide, at the height y; with a parapet, straight or in as many petals (the tubs of the light guns). Returns meshes; the middles of the petals with self.petal()."""
        P = []; k = col or self.C["iron"]; zd = self.zd; xx = x if callable(x) else (lambda d: x); n = max(2, int((b - a) / (1.0 if petals else step))) + 1; ds = np.linspace(a, b, n); pw = (b - a) / max(1, petals)
        wd = lambda d: w * (0.45 + 0.55 * math.sqrt(max(0.0, 1 - (2 * (((d - a) / pw) % 1.0) - 1) ** 2))) if petals else w
        o = [xx(d) + wd(d if d < b else d - 1e-6) for d in ds]; v = [(s * q, yy, zd(d)) for d, e in zip(ds, o) for q, yy in ((xx(d) - 0.1, y), (e, y), (e, y + shield), (e - 0.05, y + shield), (e - 0.05, y + 0.02), (xx(d) - 0.1, y - 0.12), (e, y - 0.12))]
        f = np.array([t for i in range(n - 1) for p, q in ((0, 1), (1, 2), (2, 3), (3, 4), (6, 5), (1, 6)) if shield or p in (0, 6, 1) and q != 2 for a_, b_ in [(7 * i + p, 7 * i + q)] for t in ((a_, b_, a_ + 7), (b_, b_ + 7, a_ + 7))]); m = Mesh(v, f, k); q = m.v[m.f]; nr = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); kind = np.tile(np.repeat(np.arange(6 if shield else 3), 2), n - 1)
        up = np.array([[0, 1, 0], [s, 0, 0], [0, 1, 0], [-s, 0, 0], [0, -1, 0], [s, 0, 0]] if shield else [[0, 1, 0], [0, -1, 0], [s, 0, 0]], float)[kind]; bad = (nr * up).sum(1) < 0; m.f[bad] = m.f[bad][:, ::-1]; P.append(self.Z(m, 0.05, 700 + int(a) + s, cell=2.6, fine=1.2))
        for d in np.arange(a + 0.4, b, step): P.append(bar((s * ((foot(d) if foot else xx(d)) - 0.05), y - min(2.6, 0.5 + w * 0.7), zd(d)), (s * (xx(d) + w * 0.8), y - 0.1, zd(d)), 0.22, 0.16, k, 2))
        for d in (a, b): P.append(refine(plate([(s * (xx(d) - 0.1), y, zd(d)), (s * (xx(d) + wd(d + (1e-6 if d == a else -1e-6))), y, zd(d)), (s * (xx(d) + wd(d + (1e-6 if d == a else -1e-6))), y + max(shield, 0.2), zd(d)), (s * (xx(d) - 0.1), y + max(shield, 0.2), zd(d))], 0.06, k), 2.4)) if shield else None
        if rail or not shield: P += self.rail([(s * (e - 0.08), y, zd(d)) for d, e in zip(ds, o)][:: max(1, len(ds) // 12)], 130 + a + s, 0.35, post=2.4)
        return P

    def petal(self, a, b, petals, x, w): return [(a + (b - a) * (i + 0.5) / petals, (x(a + (b - a) * (i + 0.5) / petals) if callable(x) else x) + w * 0.45) for i in range(petals)]

    def tub(self, d, s, x, y, r, inner, shield=1.1, col=None, arc=2.0):
        """A round gun platform at (d, x), carried from the wall at `inner`."""
        k = col or self.C["iron"]; zd = self.zd(d); P = [refine(cyl(r, r * 0.96, 0.26, k, seg=20), 2.4).T(s * x, y - 0.24, zd), refine(box(abs(x - inner) + 0.3, 0.2, r * 1.7, k), 2.6).T(s * (x + inner) / 2, y - 0.23, zd)]
        t = np.linspace(-arc, arc, 13); v = [(s * (x + q * math.cos(a)), yy, zd + q * math.sin(a)) for a in t for q, yy in ((r - 0.03, y - 0.1), (r - 0.03, y + shield), (r - 0.09, y + shield), (r - 0.09, y - 0.1))]; f = np.array([w for i in range(12) for p in range(3) for c in [4 * i + p] for w in ((c, c + 1, c + 4), (c + 1, c + 5, c + 4))]); m = Mesh(v, f, k); q = m.v[m.f]; c = q.mean(1) - [s * x, 0, zd]; c[:, 1] = 0; nr = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); g = np.tile(np.repeat([1, 0, -1], 2), 12); w_ = np.where(g == 0, nr[:, 1], (nr * c).sum(1) * np.where(g == 0, 1, g)); m.f[w_ < 0] = m.f[w_ < 0][:, ::-1]
        if shield: P.append(self.Z(m, 0.05, 760 + int(d) + s, cell=2.0, fine=1.0))
        else: P += self.rail([(s * (x + r * math.cos(a)), y, zd + r * math.sin(a)) for a in t[::2]], 90 + d, 0.3, post=2.0)
        return P + [bar((s * (inner - 0.05), y - 0.6 - (x - inner + r) * 0.6, zd + e), (s * (x + r * 0.55), y - 0.2, zd + e * 0.6), 0.26, 0.2, k, 3) for e in (-r * 0.6, r * 0.6)]

    # ── inside ───────────────────────────────────────────────────────────────
    def hangar(self, r, y0, y1, a, b, fires=(), bays=None, seed=200, galleries=None, wells=(), junk=60, x=None, gear=True, deckhead=True):
        """The inside of one hangar: fire bulkheads [(d, half width of the opening)], hose reels and lockers along the walls, pipes, cables, silt, what was left lying; galleries: height of the ones hung along its sides.
        wells: [(d0, d1, x0, x1)] openings of its floor."""
        P = []; C = self.C; g, k, n = C["grey"], C["black"], C["in"]; w = x or self.wall_; zd = self.zd; inwell = lambda d, x_, q=1.5: any(h[0] - q < d < h[1] + q and h[2] - q < x_ < h[3] + q for h in wells)
        for i, (d, o) in enumerate(fires):
            h = w(d); P += [self.across(d, y0, y1, h, [(-o, o, y0, y1 - 0.8 if o > 2 else y0 + 2.2), (-h + 1.0, -h + 2.0, y0 + 0.1, y0 + 2.1), (h - 2.0, h - 1.0, y0 + 0.1, y0 + 2.1)], C["iron"], seed + i, i % 2 == 0)] + [refine(box(0.26, y1 - y0 - 0.8, 0.45, k), 2.6).T(e * o, y0, zd(d)) for e in (-1, 1) if o > 2]
        cut = [a, *[q[0] for q in fires], b]
        for s in (-1, 1):
            if galleries:
                q = w((a + b) / 2) - 4.0; gd = galleries
                for u, v in zip(cut[:-1], cut[1:]):
                    ds = np.arange(u + 1, v, 5.0); fl = self.sheet_floor(s, u + 0.2, v - 0.2, gd, q, lambda d: w(d) - 0.05, C["iron"], seed + 20 + int(u) + s); P += [fl] + [bar((s * q, gd - 0.06, zd(d)), (s * w(d), gd - 0.06, zd(d)), 0.26, 0.14, k, 2) for d in ds] + [refine(box(0.2, 0.4, v - u - 0.4, k), 3.6).T(s * q, gd - 0.38, zd((u + v) / 2))]
                    P += [self.sheet(s, u + 0.2, v - 0.2, gd, y1 - 0.95, [(d, d + 0.95, gd + 0.05, y1 - 1.0) for d in np.arange(u + 4, v - 2, 9.0)], lambda d: q, n, seed + 30 + int(u) + s, 0.06)] + [box(0.16, y1 - gd - 0.1, 0.16, k).T(s * q, gd - 0.02, zd(d)) for d in ds[::2]]
            P += self.tubes(a, b, lambda d: (galleries or y1 - 0.4), (s * (w(a) - 3.5), s * (w(a) - 2.2)), 0.12) + self.cables(r, int((b - a) / 7), a, b, lambda d: w(d) - 1.5, lambda d: (galleries or y1) - 0.5, (0.5, 2.4))
            for d in np.arange(a + 5, b - 3, 11.0):
                if bays and any(p - 1.6 < d < q + 1.6 or p - 1.6 < d + 2.2 < q + 1.6 for p, q in bays[s]): continue
                if any(abs(d - q[0]) < 3.5 for q in fires) or any(e == s and u - 3 < d < v + 0.6 for e, u, v in self.clear): continue
                P += [lathe([(0.16, -0.16), (0.55, -0.2), (0.55, -0.14), (0.2, -0.1), (0.2, 0.1), (0.55, 0.14), (0.55, 0.2), (0.16, 0.16)], g, seg=12).R(0, 0, P2).T(s * (w(d) - 0.4), y0 + 1.4, zd(d)), refine(box(0.6, 1.5, 1.7, g), 1.4).T(s * (min(w(d + 1.4), w(d + 3)) - 0.45), y0, zd(d + 2.2))]
        P.append(self.drift(a + 0.3, b - 0.3, y0 + 0.02, lambda d: w(d) - 0.25, seed + 50, 0.24, [(h[0] - 0.3, h[1] + 0.3, max(abs(h[2]), abs(h[3])) + 0.3) for h in wells], step=3.2))
        for _ in range(int(junk)):
            d, x_ = r.uniform(a + 2, b - 2), r.uniform(-1, 1) * (w((a + b) / 2) - 1.5); q = r.random()
            if inwell(d, x_, 2.2): continue
            P.append((refine(box(r.uniform(0.8, 3.6), 0.09, r.uniform(0.3, 1.2), (g, n, k)[r.integers(3)]), 1.8) if q < 0.7 else refine(tube([(0, 0, -r.uniform(1, 3)), (0, 0.05, 0), (r.uniform(-0.5, 0.5), 0, r.uniform(1, 3))], 0.09, g, seg=6), 1.8)).R(r.normal(0, 0.06), r.uniform(0, 6), r.normal(0, 0.06)).T(x_, y0 + r.uniform(0.12, 0.25), zd(d)))
        return [m for m in P if m is not None]

    def sheet_floor(self, s, a, b, y, x0, x1, col, seed, rot=0.05):
        ds = marks([a, b], 3.4); v = [(s * q, y, self.zd(d)) for d in ds for q in (x0, (x0 + x1(d)) / 2, x1(d))]; f = np.array([t for i in range(len(ds) - 1) for j in (0, 1) for q in [3 * i + j] for t in ((q, q + 1, q + 3), (q + 1, q + 4, q + 3))]); m = Mesh(v, f if s > 0 else f[:, ::-1], col); return self.Z(m, rot, seed, cell=3.6, fine=1.5)

    # ── islands ──────────────────────────────────────────────────────────────
    def tower(self, T, levels, x0, seed=60, ladders=True, wings=1.0, inside=True, r=None, stair=None):
        """The storeys of an island, its middle line at x0: levels [(a, b, half width, y0, y1, windows, windows ahead)], each with its deck, rails, ladder. On the wreck also partitions, silt, cables."""
        P, Q = [], []; C = self.C; g = C["grey"]; t = Things(self.L, T.lay, T.turn, T.outside); zd = self.zd
        for i, (a, b, x, y0, y1, w, fw) in enumerate(levels):
            P += self.house(t, a, b, x, y0 - 0.04, y1, w, doors=tuple(np.arange(a + 3.4, b - 1.5, 8.0)), fwin=fw, bdoors=(0.0,) if x > 1.2 else (), rot=0.05, seed=seed + 9 * i)
            up = levels[i + 1][:3] if i + 1 < len(levels) else None; hole = ((b - 3.4, b - 2.0, 0.5, 1.7),) if not self.NEW and x > 1.8 and up and up[1] > b - 1.8 else (); P.append(self.Z(self.floor(a - wings, b + wings * 0.8, y1, lambda d, x=x: x + wings, hole, C["iron"], step=2.6), 0.04, seed + 6 + i)); P.append(Mesh(P[-1].v - [0, 0.09, 0], P[-1].f[:, ::-1], C["sup"]))
            for e in (-1, 1): P += self.rail([(e * (x + wings - 0.1), y1, zd(d)) for d in np.linspace(a - wings + 0.1, b + wings * 0.8 - 0.1, 5)], seed + 31 + 3 * i + e, 0.35, post=2.2) + [bar((e * x, y1 - 0.9, zd(d)), (e * (x + wings), y1 - 0.05, zd(d)), 0.13, 0.1, g, 2) for d in np.arange(a + 1.5, b, 4.4)]
            P += self.rail([(q, y1, zd(a - wings + 0.1)) for q in (-x - wings + 0.1, 0, x + wings - 0.1)], seed + 41 + i, 0.3, post=2.2)
            if ladders: P += self.ladder((x + 0.5, y0, zd(b - 1.6)), (x + 0.5, y1, zd(b - 2.8)), 0.5)
            if inside and not self.NEW and r is not None and b - a > 4:
                for j, d in enumerate(np.arange(a + 4.4, b - 2.2, 4.6)): Q.append(corrode(wall((-x, zd(d)), (x, zd(d)), y0, y1 - 0.12, [(x + (0.7 if j % 2 else -0.6) * min(1, x / 2.4), 1.05, 0.9, 2.0)], C["in"], 1.9), 0.05, seed + 300 + j + 7 * i, cell=3.0, fine=1.3))
                Q += self.beams(a + 0.3, b, lambda d, y=y1: y - 0.04, 2.6, 0.18, x=lambda d, x=x: x, n=2) + self.cables(r, 5, a + 0.4, b - 0.4, x - 0.3, lambda d, y=y1: y - 0.2, (0.3, 1.0)) + self.tubes(a + 0.3, b - 0.3, lambda d, y=y1: y + 0.1, (x * 0.6, -x * 0.6), 0.06) + [self.drift(a + 0.1, b - 0.1, y0 + 0.02, lambda d, x=x: x - 0.05, seed + 320 + i, 0.14, [(levels[i - 1][1] - 3.8, levels[i - 1][1] - 1.7, 2.0)] if i else (), step=2.4)]
                for d in np.arange(a + 1.6, b - 1.6, 4.6): Q.append(refine(box(0.8, 1.2, 0.7, g), 1.2).T((-1) ** int(d) * (x - 0.45), y0, zd(d)))
        for m in P + Q: m.v = m.v + [x0, 0, 0] if m is not None else None
        for q, E in t.I.items(): T.I.setdefault(q, []).extend([(e[0] + x0, *e[1:]) for e in E])
        return P, Q

    # ── copies ───────────────────────────────────────────────────────────────
    def seated(self, Q, meshes, near=0.3):
        """On the wreck a gun or an aeroplane keeps its place only where there is still something under its foot (built coordinates)."""
        m = keep(meshes); t = m.v[m.f]; lo, hi = t.min(1) - near, t.max(1) + near
        for k, E in Q.I.items():
            def on(e):
                p = np.array(e[:3], float); i = ((lo < p) & (hi > p)).all(1); return bool(i.any()) and mindist(p[None], t[i]) < near
            K = [e for e in E if on(e)]; print("seated", k, len(E), "->", len(K)); Q.I[k] = [(e[0], e[1] - 0.07, *e[2:]) for e in K]             # (a hand lower: the deck gives here and there)
        for k in [k for k, E in Q.I.items() if not E]: Q.I.pop(k)
        return Q


# ── A British biplane ────────────────────────────────────────────────────────
def roundel(r): return merge([cyl(r, r, 0.006, (0.12, 0.17, 0.36), seg=18), cyl(r * 0.5, r * 0.5, 0.012, (0.5, 0.12, 0.1), seg=14)])


def swordfish(up=(0.33, 0.36, 0.33), low=(0.6, 0.62, 0.6), fold=False, lost=(), torpedo=False):
    """A Fairey Swordfish standing on its wheels, nose to +z, its middle over the origin, drawn from its published dimensions. lost: any of 'port', 'stbd', 'engine', 'gear', 'cloth' (only the frame of the wings is left)."""
    ln, sp, y = 10.9, 13.9, 2.15; h = ln / 2; dark = (0.1, 0.1, 0.11); g = (0.3, 0.3, 0.3); P = []; z = lambda t: h - 0.7 - t * (ln - 0.9); n = 12
    T_, HW, HH, CY = [0.0, 0.12, 0.26, 0.42, 0.6, 0.8, 1.0], [0.55, 0.56, 0.55, 0.52, 0.4, 0.24, 0.07], [0.58, 0.72, 0.84, 0.86, 0.66, 0.42, 0.22], [0, 0.06, 0.12, 0.12, 0.16, 0.24, 0.3]; v, c = [], []
    for t, a, b, e in zip(T_, HW, HH, CY):
        for k in range(n): q = 2 * math.pi * k / n; s_, c_ = math.sin(q), math.cos(q); v.append((a * math.copysign(abs(s_) ** 0.7, s_), y + e + b * math.copysign(abs(c_) ** 0.7, c_), z(t))); c.append(up if c_ > -0.3 else low)
    f = [q for i in range(len(T_) - 1) for k in range(n) for j in [(k + 1) % n] for q in ((i * n + k, (i + 1) * n + j, i * n + j), (i * n + k, (i + 1) * n + k, (i + 1) * n + j))]; m = Mesh(v, f); m.c = np.array(c, float); q = m.v[m.f]; m = flip(m) if np.cross(q[0, 1] - q[0, 0], q[0, 2] - q[0, 0])[1] < 0 else m; P.append(m)
    P += [lathe([(0.36, -0.03), (0.4, 0.02), (0.4, 0.1), (0.33, 0.1), (0.3, 0.0)], dark, seg=12).S(1.05, 1, q).T(0, y + 0.92, z_) for z_, q in ((z(0.3), 1.0), (z(0.43), 1.9))]           # the cockpits
    if "engine" not in lost:
        P += [lathe([(0.62, -0.5), (0.7, -0.35), (0.7, 0.05), (0.6, 0.12), (0.56, -0.2)], up, seg=16, axis="z").T(0, y, h - 0.4), lathe([(0.56, -0.25), (0, -0.23)], dark, seg=12, axis="z").T(0, y, h - 0.4), lathe([(0, 0.42), (0.11, 0.34), (0.16, 0.05), (0.2, -0.3)], dark, seg=9, axis="z").T(0, y, h - 0.3)] + [lathe([(0.08, 0.2), (0.11, 0.2), (0.11, 0.53)], g, seg=6).R(0, 0, a).T(0, y, h - 0.5) for a in np.linspace(0, 2 * math.pi, 10)[:-1]]
        P += [plate([(-0.06, 0.1, 0), (0.09, 0.1, 0.05), (0.13, 0.8, 0.04), (0.07, 1.62, 0.02), (-0.05, 1.65, 0), (-0.1, 0.8, -0.03)], 0.045, dark).R(0, 0, a).T(0, y, h - 0.06) for a in (0.5, 2.594, 4.689)]
    ch, hx, zu, zl = 1.9, 1.75, z(0.18), z(0.18) - 0.35; bare = "cloth" in lost
    def panel(e, x0, x1, yy, zz, out):
        S_ = np.linspace(x0, x1, 4 if out else 2); O = ((0, 0), (0.1, 0.075), (0.35, 0.095), (1, 0.01), (1, -0.01), (0.35, -0.05), (0.08, -0.05)); k7 = len(O); V, F = [], []; hs = max(abs(S_[-1]), 0.1)
        for x in S_:
            tp = 0.72 if out and x == S_[-1] else 1.0; V += [(e * x, yy + 0.045 * max(0, x - 1.7) + t * ch * tp, zz - (0.28 * ch * (1 - tp)) - q * ch * tp) for q, t in O]
        for i in range(len(S_) - 1): F += [w for k in range(k7) for j in [(k + 1) % k7] for w in ((i * k7 + k, (i + 1) * k7 + j, i * k7 + j), (i * k7 + k, (i + 1) * k7 + k, (i + 1) * k7 + j))]
        for o in (0, (len(S_) - 1) * k7): F += [w for k in range(1, k7 - 1) for w in ((o, o + k, o + k + 1), (o, o + k + 1, o + k))]
        m = Mesh(V, F, up); q = m.v[m.f]; nn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); mid = q.mean(1); bad = nn[:, 1] * np.where(mid[:, 1] > yy + 0.045 * np.maximum(0, np.abs(mid[:, 0]) - 1.7) + 0.02 * ch, 1, -1) < 0; bad[-4 * (k7 - 2):] = False; m.f[bad] = m.f[bad][:, ::-1]; m.c = np.where(np.isin(np.arange(len(m.v)) % k7, (4, 5, 6))[:, None], low, up).astype(float); R = [m]
        if bare: at = lambda x, q: (e * x, yy + 0.045 * max(0, x - 1.7), zz - q * ch); R = [tube([at(x0, q), at(x1, q)], 0.05, g, seg=5) for q in (0.02, 0.15, 0.62)] + [bar(at(x, 0.0), at(x, 1.0), 0.03, 0.12, g, 1) for x in np.arange(x0, x1 + 0.01, 0.55)]
        return R
    yu, yl = y + 1.72, y - 0.62
    P += [q for e in (1, -1) for q in panel(e, 0.0, hx, yu, zu, False)]
    for e in (1, -1): P += [tube([(e * 0.5, y + 0.75, zu - q), (e * 0.75, yu, zu - q)], 0.035, g, seg=5) for q in (0.35, 1.2)] + [q for q in panel(e, 0.45, hx, yl, zl, False)]
    for e, nme in ((1, "port"), (-1, "stbd")):
        if nme in lost: continue
        O = panel(e, hx, sp / 2, yu, zu, True) + panel(e, hx, sp / 2 - 0.3, yl, zl, True) + [tube([(e * x, yl + 0.045 * (x - 1.7) + 0.05, zl - q), (e * x, yu + 0.045 * (x - 1.7), zu - q)], 0.04, g, seg=5) for x in (hx + 0.25, 5.3) for q in (0.3, 1.25)] + [tube([(e * a, yl + 0.1, zl - 0.7), (e * b, yu + 0.1, zu - 0.7)], 0.014, dark, seg=3) for a, b in ((hx + 0.25, 5.3), (5.3, hx + 0.25))]
        if not bare: r = 0.62; O.append(roundel(r).T(e * 5.4, yu + 0.045 * 3.7 + 0.2, zu - 0.75))
        O = keep(O)
        if fold: zr = zu - 1.25; x, zz = np.abs(O.v[:, 0]) - hx, O.v[:, 2] - zr; O.v[:, 0], O.v[:, 2] = e * (hx + 0.1 + zz * 0.98 + x * 0.05), zr - x
        P.append(O)
    P += [m_ for e in (1, -1) for m_ in [plate([(0, y + 0.55, z(0.86)), (e * 2.1, y + 0.55, z(0.9)), (e * 2.2, y + 0.55, z(1.0)), (0, y + 0.55, z(1.02))], 0.07, up)]] + [plate([(0, y + 0.5, z(0.86)), (0, y + 1.75, z(0.93)), (0, y + 1.8, z(1.01)), (0, y + 0.3, z(1.04))], 0.07, up)]
    if "gear" not in lost:
        for e in (1, -1): P += [lathe([(0, -0.1), (0.42, -0.1), (0.46, 0), (0.42, 0.1), (0, 0.1)], dark, seg=14).R(0, 0, math.pi / 2).T(e * 1.25, 0.46, z(0.17))] + [tube([(e * 0.5, y - 0.45, z(q)), (e * 1.12, 0.5, z(0.17))], 0.055, g, seg=5) for q in (0.1, 0.32)]
    if torpedo: P.append(lathe([(0, 2.6), (0.17, 2.5), (0.225, 2.2), (0.225, -2.2), (0.09, -2.7), (0, -2.7)], g, seg=12, axis="z").T(0, y - 1.05, z(0.3)))
    m = keep(P); m.R(-0.16, 0, 0); m.v[:, 1] -= m.v[:, 1].min(); return m
