"""
The Giannis D, whole (NEW = True) or in the three pieces of her wreck, with what is inside her stern.
Used by Q20181784_giannis_d.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Shape and heights follow photographs of the ship at sea (about 1980): forecastle with a mast, two long hatches with a
thick mast and its house between them, a goalpost in front of the bridge, everything else aft. Ship coordinates as in
tools/hullkit.py: d = metres from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Ship, Things, corrode, bar, on_side, q_side, qmul, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall, refine, torn_plate, bent_frame, railing

L, B, WL = 99.5, 16.0, 6.4
MD, PP, BT, NV, RF = 8.3, 10.9, 13.5, 16.1, 18.7                   # main deck, poop and forecastle, boat deck, bridge, its roof
FCL, POOP, FRONT, BLK = 13.0, 76.5, 79.0, 76.5                       # end of the forecastle, start of the poop, front of the house, engine-room bulkhead
HATCH = [(17.5, 43.0), (53.5, 73.5)]; HW = 4.6
NEW = False

C_NEW = dict(hull=(0.62, 0.63, 0.6), low=(0.34, 0.1, 0.08), deck=(0.32, 0.22, 0.17), sup=(0.9, 0.89, 0.85), buff=(0.78, 0.6, 0.38), black=(0.05, 0.05, 0.06), grey=(0.5, 0.52, 0.52), wood=(0.55, 0.42, 0.27), fun=(0.08, 0.13, 0.28))
C_OLD = dict(hull=(0.44, 0.4, 0.34), low=(0.32, 0.17, 0.12), deck=(0.38, 0.32, 0.25), sup=(0.56, 0.52, 0.44), buff=(0.5, 0.41, 0.29), black=(0.13, 0.12, 0.11), grey=(0.36, 0.33, 0.29), wood=(0.36, 0.28, 0.19), fun=(0.2, 0.21, 0.24))
C = dict(C_OLD)


def mode(new):
    global NEW
    NEW = new; C.clear(); C.update(C_NEW if new else C_OLD)


def Z(m, rot, seed, **k): return m if NEW else corrode(m, rot, seed, **k)
def F(m, s=1.3): return m if NEW else refine(m, s)


# ── Lines ────────────────────────────────────────────────────────────────────
def stem(y): return 5.2 * np.clip(1 - np.asarray(y, float) / 12.4, 0, 1) ** 1.15
def yb_of(d): u = np.clip((np.asarray(d, float) - 84) / 13, 0, 1); return 6.0 * u * u * (3 - 2 * u)


def half(d, y=None):
    d = np.asarray(d, float); y = np.asarray(MD if y is None else y, float); k = sstep(2.5, 11.5, y)
    u = np.clip((d - stem(y)) / (25 - 10 * k), 0, 1); w = np.sin(u * math.pi / 2) ** (1.0 - 0.4 * k)
    t = np.clip((d - 74) / 25.5, 0, 1); lowf = 1 - sstep(4.5, 9.5, y); w = w * (1 - t ** 2.2 * (0.36 + 0.5 * lowf))
    yb = yb_of(d); q = np.clip((y - yb) / np.maximum(5.0 - 0.4 * yb, 1.8), 0, 1); mid = np.clip(d / 20, 0, 1) * (1 - 0.7 * sstep(72, 92, d))
    return np.maximum(B / 2 * w * (1 - (1 - q) ** (1.7 + 7 * mid ** 2)), 0.002)


ROWS = [0, 1.2, 2.5, 3.9, 5.3, 6.7, 8.2, 9.6, 10.9, 12.4]
S = Ship(L, half, lambda d: MD + 0 * np.asarray(d, float), ROWS, 6.4); S.keel = yb_of
zd, dist = S.zd, S.dist
W = lambda d, y: float(half(d, y))


def fore(d): return PP + 1.1 * float(np.clip(1 - d / FCL, 0, 1)) ** 1.4
def md_at(d): return MD + 0.6 * float(np.clip(1 - (d - 5) / 30, 0, 1)) ** 2
def top_of(d): return fore(d) + (0.95 if d < 7 else 0.05) if d < FCL else PP + 0.05 if d > POOP else md_at(d) + 1.05


def livery(d, y): return np.where((np.asarray(y) < WL - 0.2)[:, None], C["low"], C["hull"])


def side(x, a, b, s): return ((x, zd(b)), (x, zd(a))) if s > 0 else ((x, zd(a)), (x, zd(b)))


def rail(pts, seed, gap=0.35, h=1.0):
    if not NEW: return [railing(pts, seed, C["grey"], h=h, gap=gap, post=1.6)]
    p = np.asarray(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(2, int(s[-1] / 1.6) + 1)
    q = np.stack([np.interp(np.linspace(0, s[-1], n), s, p[:, k]) for k in range(3)], 1)
    return [tube([a - [0, 0.03, 0], a + [0, h, 0]], 0.03, C["sup"], seg=4) for a in q] + [tube(p + [0, h * k, 0], 0.024, C["sup"], seg=4) for k in (0.5, 1.0)]


def ladder(a, b, w=0.5, col=None):
    """Two stringers and the rungs, from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float); col = col or C["grey"]; t = (b - a) / np.linalg.norm(b - a); s = np.cross(t, [0, 0, 1.0]); s = np.array([0, 0, 1.0]) if np.linalg.norm(s) > 0.2 else np.array([1.0, 0, 0])
    n = int(np.linalg.norm(b - a) / 0.42); s = s * w / 2
    return [tube([a - s, b - s], 0.035, col, seg=4), tube([a + s, b + s], 0.035, col, seg=4)] + [tube([a + (b - a) * (k + 0.5) / n - s, a + (b - a) * (k + 0.5) / n + s], 0.022, col, seg=3) for k in range(n)]


def grating(w, d, col=None):
    col = col or C["grey"]; n = max(3, int(w / 0.17))
    return merge([box(0.035, 0.05, d, col).T(x, 0, 0) for x in np.linspace(-w / 2, w / 2, n)] + [box(w, 0.06, 0.05, col).T(0, -0.02, z) for z in (-d / 2, 0, d / 2)])


# ── Masts ────────────────────────────────────────────────────────────────────
def head(y, r, x=0.0, d=0.0):
    """The top of a thick mast: a collar and the horns of the topping lifts."""
    return [F(box(2.6, 0.5, 1.5, C["black"])).T(x, y - 0.6, zd(d))] + [tube([(x + e, y - 0.4, zd(d) + f), (x + e * 1.1, y + 0.9, zd(d) + f * 1.2)], 0.1, C["black"], seg=5) for e in (-0.9, 0.9) for f in (-0.45, 0.45)]


def mast(d, y0, y1, r):
    return [F(lathe([(r, 0), (r * 0.95, (y1 - y0) * 0.6), (r * 0.72, y1 - y0)], C["buff"], seg=14), 1.8).T(0, y0, zd(d))] + head(y1, r, 0, d) + ladder((0, y0 + 0.4, zd(d) + r + 0.12), (0, y1 - 0.8, zd(d) + r * 0.75 + 0.14), 0.42)


def boom(a, b, r=0.17):
    a, b = np.asarray(a, float), np.asarray(b, float); m = (a + b) / 2; return F(tube([a, m, b], r, C["buff"], seg=7), 2.2)


def goalpost(d, y0, y1, w):
    P = [F(lathe([(0.52, 0), (0.48, (y1 - y0) * 0.7), (0.4, y1 - y0)], C["buff"], seg=12), 1.8).T(s * w, y0, zd(d)) for s in (-1, 1)]
    P += [F(box(2 * w + 1.0, 0.7, 0.75, C["buff"])).T(0, y1 - 0.75, zd(d)), F(box(2 * w, 0.4, 0.4, C["buff"])).T(0, y1 - 5.2, zd(d))]
    for s in (-1, 1): P += [tube([(s * w + e, y1 - 0.1, zd(d)), (s * w + e * 1.2, y1 + 0.8, zd(d))], 0.1, C["black"], seg=5) for e in (-0.35, 0.35)]
    return P + ladder((w, y0 + 0.3, zd(d) - 0.62), (w, y1 - 1.0, zd(d) - 0.54), 0.42)


def funnel():
    """Oval, raked a little, with its D."""
    t = np.linspace(0, 2 * math.pi, 33)[:-1]; ys = [0, 1.4, 2.8, 4.2, 5.4, 5.42, 6.6, 7.0]; n = len(t); v, c = [], []
    for y in ys:
        for a in t: v.append((1.45 * math.sin(a), y, 2.15 * math.cos(a) - 0.07 * y)); c.append(C["black"] if y > 5.41 else C["fun"])
    f = [w for i in range(len(ys) - 1) for j in range(n) for q, r in [(i * n + j, i * n + (j + 1) % n)] for w in ((q, r, q + n), (r, r + n, q + n))]
    m = Mesh(v, f); m.c = np.array(c, float); P = [Z(m, 0.09, 71, cell=1.3, fine=0.7, where=lambda p: sstep(1.5, 6, p[:, 1]))]
    x = lambda z, y: 1.45 * math.sqrt(max(0.02, 1 - ((z + 0.07 * y) / 2.15) ** 2)) + 0.05; w = (0.92, 0.91, 0.87) if NEW else (0.86, 0.84, 0.76)
    a = np.linspace(-math.pi / 2, math.pi / 2, 11); D = [(-0.62, 1.7), (-0.62, 4.3)] + [(-0.05 + 0.95 * math.cos(q), 3.0 + 1.3 * math.sin(q)) for q in a[::-1]] + [(-0.62, 1.7), (-0.62, 2.0)]
    for s in (-1, 1): P.append(tube([(s * x(-s * z, y), y, -s * z) for z, y in D], 0.21, w, seg=6))
    P += [cyl(0.32, 0.32, 1.2, C["black"], seg=9).T(0, 6.6, z) for z in (-1.1, 0.1)] + [cyl(1.36, 1.36, 0.05, C["black"], seg=20, sx=1.0).T(0, 6.5, -0.5)]
    return P


# ── The pieces ───────────────────────────────────────────────────────────────
def bow(T, d1):
    """Stem to d1. The forecastle deck is whole; the hold behind lies open."""
    jag = lambda p: dist(p) - d1 + 2.2 * (fbm(p, 0.35, 5, 3) - 0.5) * 2
    cut = (lambda p, s: np.minimum(stem(p[:, 1]) - dist(p), 0.6)) if NEW else (lambda p, s: np.maximum(np.minimum(stem(p[:, 1]) - dist(p), 0.6), jag(p)))
    P = []
    if not NEW:
        P += S.shell(0.02, d1 + 3, top_of, livery, 0.1, 21, cut=cut, cell=2.4)
        P += S.frames(5, d1 - 1.5, lambda d: float(yb_of(d)) + 0.6, lambda d: md_at(d) - 0.1, 0.9, C["black"], 0.3)
    P.append(Z(S.floor(0.6, FCL, fore, lambda d: W(d, fore(d)) - 0.05, [], C["deck"]), 0.05, 31, fine=1.2))
    e = FCL if NEW else d1
    P.append(Z(S.cross(FCL, md_at(FCL), PP, [(-3.6, -2.7, MD + 0.4, PP - 0.4)] if not NEW else [], C["hull"]), 0.05, 32))
    if not NEW:
        P.append(corrode(S.floor(6, d1 - 0.8, md_at, lambda d: W(d, md_at(d)) - 0.05, [(HATCH[0][0], 60, HW)], C["deck"]), 0.1, 33, fine=1.1)); P.append(corrode(S.cross(HATCH[0][0] - 2.5, 0.4, MD, [], C["low"]), 0.06, 34))
        P.append(corrode(S.floor(HATCH[0][0] - 2.5, d1 - 0.8, 1.2, lambda d: W(d, 1.3) - 0.05, [], C["low"]), 0.08, 35))
        P += [bar((-W(d, MD) + 0.1, md_at(d) - 0.04, zd(d)), (W(d, MD) - 0.1, md_at(d) - 0.04, zd(d)), 0.35, 0.14, C["black"], 4) for d in np.arange(7.5, HATCH[0][0], 1.8)]
    P += [F(m) for m in coaming(HATCH[0][0], (HATCH[0][1] if NEW else d1 - 1.2))]
    P += mast(FCL - 0.6, md_at(FCL) if not NEW else PP - 0.2, 30.0, 0.72)
    if NEW: P += [boom((s * 0.55, PP + 0.8, zd(FCL)), (s * 2.6, 13.2, zd(33.0))) for s in (-1, 1)]
    else: P += [boom((0.55, PP + 0.8, zd(FCL)), (2.0, 21.0, zd(21.0))), boom((-0.55, PP + 0.8, zd(FCL)), (2.2, 15.0, zd(24.5)))]
    P += [tube([(s * 1.1, 29.4, zd(FCL)), (s * (W(4, 11) - 0.2), fore(4), zd(4.0))], 0.035, C["black"], seg=3) for s in ((-1, 1) if NEW else (1,))]
    for s in (-1, 1):
        T.put("winch", 14.9, s * 2.7, md_at(15), math.pi / 2); T.put("winch", 8.0, s * 1.9, fore(8), 0.0 if s > 0 else math.pi)
        for d in (3.6, 10.8): T.put("bitts", d, s * (W(d, 11) - 0.75), fore(d))
        T.put("vent", 11.2, s * 1.9, fore(11)); x = W(6.6, 9.0)
        P += [F(box(0.4, 1.8, 0.3, C["black"]), 1.0).T(s * (x + 0.12), 8.0, zd(6.6)), F(box(0.45, 0.4, 1.7, C["black"]), 1.0).T(s * (x + 0.03), 7.7, zd(6.6)), cyl(0.36, 0.36, 0.3, C["black"], seg=12).R(0, 0, math.pi / 2).T(s * (x + 0.12) , 9.8, zd(6.6))]
        P += rail([(s * (W(d, fore(d)) - 0.1), fore(d), zd(d)) for d in np.linspace(7.2, FCL, 5)], 50 + s) + rail([(0, fore(FCL), zd(FCL - 0.05)), (s * (W(FCL, PP) - 0.1), PP, zd(FCL - 0.05))], 54 + s)
        pts = [(s * 1.9, fore(8) + 0.35, zd(7.4)), (s * 1.7, fore(5), zd(6.0)), (s * 1.5, fore(4.6) + 0.1, zd(4.6))]; P.append(tube(pts, 0.09, C["black"], seg=5))
    P.append(tube([(0, fore(1), zd(1.0)), (0, fore(1) + 4.2, zd(1.0))], 0.07, C["sup"], seg=6))
    return P


def coaming(a, b):
    P = [box(0.12, 1.25, b - a, C["grey"]).T(s * HW, MD, zd((a + b) / 2)) for s in (-1, 1)] + [box(2 * HW, 1.25, 0.12, C["grey"]).T(0, MD, zd(a))]
    P += [box(0.35, 1.0, 0.08, C["grey"]).T(s * (HW + 0.2), MD, zd(d)) for s in (-1, 1) for d in np.arange(a + 1.5, b, 3.0)]
    if NEW: P += [box(2 * HW, 1.25, 0.12, C["grey"]).T(0, MD, zd(b))] + [box(2 * HW + 0.3, 0.22, 2.9, (0.36, 0.34, 0.27)).T(0, MD + 1.25, zd(d)) for d in np.arange(a + 1.5, b - 0.5, 3.0)]
    return P


def screw():
    import Q25173_wreck as TI
    m = TI.screw(1.95, 4, 1); m.c[:] = (0.62, 0.46, 0.2) if NEW else (0.36, 0.33, 0.24); return m


def stern(T, r, d0):
    """From d0 aft: the last of hold 2, the engine room, the poop with its three storeys, funnel, goalpost, screw and rudder."""
    jag = lambda p: d0 - dist(p) + 1.0 * (fbm(p, 0.4, 6, 3) - 0.5) * 2
    P = []
    if not NEW:
        P += S.shell(d0 - 2, L - 0.02, top_of, livery, 0.07, 41, cut=lambda p, s: jag(p), cell=2.4)
        P += S.frames(d0 + 1.5, POOP - 0.5, lambda d: 1.6, lambda d: MD + 0.9, 0.85, C["black"], 0.3)
        P.append(corrode(S.floor(d0 + 1.2, BLK, 1.2, lambda d: W(d, 1.3) - 0.05, [], C["low"]), 0.08, 42)); P.append(corrode(S.floor(d0 + 1.4, POOP, MD, lambda d: W(d, MD) - 0.05, [(d0, HATCH[1][1], HW)], C["deck"]), 0.09, 43, fine=1.1))
        P += [F(m) for m in [box(0.12, 1.25, 3.0, C["grey"]).T(s * HW, MD, zd(HATCH[1][1] - 1.5)) for s in (-1, 1)] + [box(2 * HW, 1.25, 0.12, C["grey"]).T(0, MD, zd(HATCH[1][1]))]]
    P.append(Z(S.cross(L - 0.03, 6.05, PP + 0.05, [], C["hull"]), 0.04, 44))
    P.append(Z(S.cross(POOP, MD, PP, [(-6.2, -5.3, MD + 0.25, MD + 2.1), (5.3, 6.2, MD + 0.25, MD + 2.1)] if not NEW else [], C["sup"], cell=1.0), 0.05, 45))
    CAS = (82.0, 92.0, 2.7); SK = (89.8, 91.6, 1.35); ST = (81.0, 83.6, -5.0, -3.7)                       # engine casing, skylight, stairwell
    P.append(Z(S.floor(POOP, L - 0.05, PP, lambda d: W(d, PP) - 0.04, [] if NEW else [CAS, ST], C["deck"]), 0.04, 46, fine=1.2))
    # the houses: walls with their windows and doors
    lev = [(PP, BT, 6.3, FRONT, 94.0), (BT, NV, 5.6, FRONT, 92.0), (NV, RF, 5.2, FRONT, 85.4)]
    for k, (y0, y1, x, a, b) in enumerate(lev):
        ln = b - a
        for s in (-1, 1):
            al = lambda d: (b - d) if s > 0 else (d - a)                                                   # along the wall
            wins = [d for d in np.arange(a + 1.3, b - 0.8, 2.2)] if k < 2 else [a + 1.0, a + 2.5]; door = (a + 9.2 if k < 2 else a + 4.4)
            wins = [d for d in wins if abs(d - door) > 1.0]; H = [(al(d), 1.5, 0.62 if k < 2 else 1.1, 0.72 if k < 2 else 0.9) for d in wins]
            P.append(Z(wall(*side(s * x, a, b, s), y0, y1, [] if NEW else H + [(al(door), 1.08, 0.85, 1.95)], C["sup"], 1.3), 0.05, 60 + 3 * k + s))
            if NEW:
                for d in wins: T.put("window", d, s * (x + 0.02), y0 + 1.5 - (0.36 if k < 2 else 0.45), s * math.pi / 2, s=(0.78 if k < 2 else 1.4, 0.65 if k < 2 else 0.8, 1.0))
                T.put("door", door + 0.43 * s, s * (x + 0.02), y0 + 0.04, s * math.pi / 2)
            elif (k + s) % 3 == 0: T.put("door", door + 0.45, s * (x + 0.05), y0 + 0.05, s * (math.pi / 2 - 1.9))
        fw = [(u, 1.5, 0.62, 0.72) for u in np.arange(1.2, 2 * x - 0.5, 1.9)] if k < 2 else [(u, 1.62, 0.92, 0.9) for u in np.linspace(0.75, 2 * x - 0.75, 9)]
        P.append(Z(wall((-x, zd(a)), (x, zd(a)), y0, y1, [] if NEW else fw, C["sup"], 1.3), 0.03, 70 + k))
        if NEW: [T.put("window", a - 0.02, -x + u, y0 + v - h / 2, 0.0, s=(w / 0.8, h / 1.1, 1.0)) for u, v, w, h in fw]
        P.append(Z(wall((x, zd(b)), (-x, zd(b)), y0, y1, [] if NEW else [(x - 3.4, 1.08, 0.85, 1.95), (x + 3.4, 1.5, 0.7, 0.7)], C["sup"], 1.3), 0.05, 74 + k))
        if NEW: T.put("door", b + 0.02, 3.8, y0 + 0.04, math.pi)
    hb = lambda d: min(W(d, PP) - 0.25, 7.3)
    P.append(Z(S.floor(FRONT - 0.3, 95.5, BT, hb, [] if NEW else [CAS, ST], C["deck"]), 0.05, 47, fine=1.2)); P.append(Z(S.floor(FRONT - 0.3, 93.0, NV, lambda d: 7.6 if d < 82.5 else 6.0, [] if NEW else [SK, (81.0, 83.6, -4.9, -3.7)], C["deck"]), 0.05, 48, fine=1.2))
    P.append(Z(S.floor(FRONT - 0.5, 85.8, RF, lambda d: 5.5, [], C["sup"]), 0.06, 49, fine=1.1))
    if not NEW:                                                                                             # deck edges: thickness and beams
        for y, b, w in ((PP, 98, 7.2), (BT, 93.5, 6.2), (NV, 91.5, 5.5), (RF, 85, 5.1)): P += [bar((-min(w, W(d, PP) - 0.2), y - 0.04, zd(d)), (min(w, W(d, PP) - 0.2), y - 0.04, zd(d)), 0.18, 0.1, C["black"], 4) for d in np.arange(FRONT + 0.7, b, 1.7) if not (CAS[0] < d < CAS[1])]
    for s in (-1, 1):
        P += [F(box(0.1, BT - PP, 0.14, C["sup"])).T(s * (hb(d) - 0.08), PP, zd(d)) for d in np.arange(80.0, 95.4, 3.0)] + [F(box(0.1, NV - BT, 0.14, C["sup"])).T(s * 7.4, BT, zd(d)) for d in (79.3, 82.2)]
        P += rail([(s * (hb(d) - 0.05), BT, zd(d)) for d in np.linspace(FRONT, 95.4, 6)], 80 + s) + rail([(s * 5.9, NV, zd(d)) for d in (82.7, 92.8)], 82 + s) + rail([(s * (W(d, PP) - 0.1), PP, zd(d)) for d in np.linspace(POOP + 0.2, L - 0.3, 9)], 84 + s, 0.25)
        P += [F(box(0.06, 1.05, 3.6, C["sup"])).T(s * 7.55, NV, zd(80.6)), F(box(2.3, 1.05, 0.06, C["sup"])).T(s * 6.4, NV, zd(FRONT - 0.25))] + rail([(s * 5.4, RF, zd(FRONT)), (s * 5.4, RF, zd(85.6))], 86 + s) + ladder((s * 6.7, PP, zd(92.4)), (s * 6.7, BT, zd(94.6)), 0.7) + ladder((s * 6.3, BT, zd(86.2)), (s * 6.3, NV, zd(88.0)), 0.7)
        for d in (88.6, 92.6): P.append(F(tube([(s * 6.6, BT, zd(d)), (s * 6.7, BT + 1.6, zd(d)), (s * 7.0, BT + 2.4, zd(d)), (s * (8.5 if NEW else 8.0), BT + 2.6, zd(d))], 0.11, C["sup"], seg=6), 1.5))
        if NEW: T.put("boat", 90.6, s * 7.9, BT + 1.3, s=(0.9, 0.9, 0.78)); P += [tube([(s * 8.1, BT + 2.55, zd(d)), (s * 7.95, BT + 1.6, zd(d - 0.6 * np.sign(d - 90.6)))], 0.03, C["black"], seg=3) for d in (88.6, 92.6)]
        T.put("winch", 78.0, s * 4.4, PP, math.pi / 2); T.put("winch", 96.6, s * 2.0, PP, 0.0 if s > 0 else math.pi)
        for d in (95.6, 98.4): T.put("bitts", d, s * (W(d, PP) - 0.7), PP)
        for d in (86.6, 91.0): T.put("vent", d, s * 4.4, NV)
    P += rail([(-W(L, PP) + 0.2, PP, zd(L - 0.15)), (W(L, PP) - 0.2, PP, zd(L - 0.15))], 88, 0.2)
    P += goalpost(76.0, MD, 27.0 if NEW else 23.0, 3.9)
    if NEW: P += [boom((s * 3.9, MD + 2.8, zd(75.3)), (s * 2.6, 12.6, zd(55.5))) for s in (-1, 1)]
    else: P += [boom((3.9, MD + 2.8, zd(75.3)), (14.0, 10.6, zd(66.5))), boom((-3.9, 22.0, zd(75.6)), (4.6, 9.8, zd(74.9)))]
    P += [m.T(0, NV, zd(87.4)) for m in funnel()]
    # skylight: a low house with its lids open
    P += [F(box(0.08, 0.8, SK[1] - SK[0], C["sup"])).T(s * SK[2], NV, zd((SK[0] + SK[1]) / 2)) for s in (-1, 1)] + [F(box(2 * SK[2], 0.8, 0.08, C["sup"])).T(0, NV, zd(d)) for d in SK[:2]] + [box(0.1, 0.1, SK[1] - SK[0], C["sup"]).T(0, NV + 0.72, zd((SK[0] + SK[1]) / 2)), box(2 * SK[2], 0.1, 0.1, C["sup"]).T(0, NV + 0.72, zd((SK[0] + SK[1]) / 2))]
    if NEW: P.append(box(2 * SK[2] + 0.1, 0.06, SK[1] - SK[0] + 0.1, C["black"]).T(0, NV + 0.8, zd((SK[0] + SK[1]) / 2)))
    # radar mast on the bridge, a light mast right aft
    P += [F(lathe([(0.3, 0), (0.2, 6.5), (0.12, 9.5 if NEW else 7.0)], C["buff"], seg=9), 1.6).T(0, RF, zd(84.2)), F(box(3.2, 0.14, 0.2, C["buff"])).T(0, RF + 5.2, zd(84.2)), F(box(2.2, 0.22, 0.2, C["sup"])).T(0, RF + 3.6, zd(83.8))] + [tube([(s * 1.4, RF, zd(85.3)), (0, RF + 5.0, zd(84.3))], 0.07, C["buff"], seg=5) for s in (-1, 1)]
    P += [F(lathe([(0.17, 0), (0.1, 8.0 if NEW else 5.0)], C["buff"], seg=7), 1.6).T(0, PP, zd(97.6))]
    # screw, shaft, rudder, its post
    P += [screw().T(0, 2.45, zd(93.6)), cyl(0.28, 0.5, 5.0, C["low"], seg=12).R(math.pi / 2, 0, 0).T(0, 2.45, zd(93.4)), F(box(0.4, 4.3, 2.3, C["low"])).T(0, 0.5, zd(96.2)), cyl(0.2, 0.2, 2.4, C["low"], seg=8).T(0, 4.6, zd(95.6)), F(box(0.45, 0.35, 5.5, C["low"])).T(0, 0.1, zd(94.6))]
    sk = box(0.7, 3.6, 7.0, C["low"]); k = (sk.v[:, 2] < 0) & (sk.v[:, 1] < 1); sk.v[k, 1] += 2.2; P.append(F(sk).T(0, 0.15, zd(88.6)))
    return P


# ── Inside the stern ─────────────────────────────────────────────────────────
def low(m, d, x, y, spin=0.0): return on_side(m, x, y, zd(d), spin)


def inside(T, r):
    P = []; hw = lambda y: (lambda d: W(d, y) - 0.12); black, grey, sup = C["black"], C["grey"], C["sup"]; CA0, CA1, CX = 82.0, 92.0, 2.7
    # engine room: bulkheads, tank top, main deck above it; a hole in the forward bulkhead, low to port, is the way in from the hold
    P.append(corrode(S.cross(BLK, 0.6, MD, [(2.4, 5.0, 4.0, 6.2), (-1.0, 0.4, 1.3, 3.0)], C["low"]), 0.05, 91)); P.append(corrode(S.cross(93.2, 5.0, MD, [], C["low"]), 0.03, 92)); P.append(S.floor(BLK, 92.5, 1.3, lambda d: max(0.4, W(d, 1.4 if d < 85 else 2.2) - 0.1), [], black))
    P.append(corrode(S.floor(BLK, 98.6, MD, hw(MD), [(CA0, CA1, CX), (81.0, 83.6, -5.0, -3.7)], C["deck"]), 0.03, 93)); P += S.frames(BLK + 0.8, 98, lambda d: max(1.5, float(yb_of(d)) + 0.5), lambda d: MD - 0.1, 0.9, black, 0.24) + S.frames(BLK + 0.8, 98, lambda d: MD + 0.05, lambda d: PP - 0.1, 0.9, black, 0.16)
    P += [bar((-W(d, MD) + 0.2, MD - 0.04, zd(d)), (W(d, MD) - 0.2, MD - 0.04, zd(d)), 0.32, 0.14, black, 4) for d in np.r_[np.arange(77.4, CA0, 1.5), 92.6]]
    T.put("engine", 85.2, 0.0, 1.32, 0.0, s=(0.86, 0.92, 0.86)); T.put("genset", 80.6, 5.0, 4.62, 0.0, s=0.85); T.put("genset", 80.6, -5.0, 4.62, 0.0, s=0.85); T.put("console", 77.5, -2.2, 4.62, 0.0, s=1.2); T.put("console", 77.5, 0.4, 4.62, 0.0, s=1.2)
    # the platforms round the engine, at two heights, and their ladders and rails
    for y, x0 in ((4.6, 2.5), (6.6, 2.7)):
        for s in (-1, 1):
            for a in np.arange(78.2, 91.0, 2.5):
                w = W(a + 1.2, y) - x0 - 0.35
                if w > 0.8 and not (s > 0 and y > 5 and 82 < a < 87): P.append(grating(w, 2.45, grey).T(s * (x0 + w / 2), y - 0.02, zd(a + 1.2))); P.append(bar((s * x0, y - 0.05, zd(a)), (s * (x0 + w + 0.3), y - 0.05, zd(a)), 0.2, 0.1, black, 2))
            P += rail([(s * x0, y, zd(78.4)), (s * x0, y, zd(90.6))], 100 + s + int(y), 0.3) + ladder((s * (x0 + 0.5), y - 2.0 if y > 5 else 1.35, zd(79.6)), (s * (x0 + 0.5), y, zd(81.2)), 0.6)
    P.append(grating(4.4, 1.5, grey).T(0, 4.58, zd(78.3))); P += ladder((-1.9, 6.6, zd(90.0)), (-1.9, MD + 2.4, zd(91.4)), 0.6)
    for k in range(9): P.append(low(grating(r.uniform(0.9, 1.4), r.uniform(1.6, 2.5), grey).R(r.normal(0, 0.25), 0, r.normal(0, 0.3)), r.uniform(79.5, 88), W(84, 3.4) - 0.55 - 0.16 * (k % 3), r.uniform(2.8, 4.2), r.uniform(0, 6.28)))
    for y, x, rad in ((7.6, 5.6, 0.14), (7.75, 4.9, 0.09), (7.6, -5.4, 0.14), (3.4, -5.6, 0.1), (7.7, -4.2, 0.08), (7.4, 6.2, 0.07)):
        xx = lambda d: math.copysign(min(abs(x), W(d, y) - 0.45), x); P.append(tube([(xx(d), y, zd(d)) for d in np.linspace(77.2, 91.0, 6)], rad, grey, seg=6)); P += [tube([(xx(d), y, zd(d)), (xx(d) * 0.97, y - 1.6, zd(d)), (xx(d) * 0.75, y - 2.2, zd(d + 0.4))], rad * 0.8, grey, seg=5) for d in (79.5, 86.8)] + [cyl(rad * 1.9, rad * 1.9, 0.07, black, seg=8).R(math.pi / 2, 0, 0).T(xx(d), y, zd(d)) for d in np.linspace(77.2, 91.0, 6)[1:-1]]
    for d, x in ((90.4, 3.1), (90.4, -3.1), (79.0, 6.3)): x = math.copysign(min(abs(x), W(d, 4.6) - 1.0), x); P.append(F(cyl(0.5, 0.5, 1.7, grey, seg=12)).T(x, 4.58, zd(d)))
    P += [F(box(0.8, 0.9, 2.6, grey), 1.2).T(-4.2, 4.6, zd(86.0)), cyl(0.3, 0.3, 0.7, black, seg=10).R(math.pi / 2, 0, 0).T(-4.2, 5.7, zd(87.0))]                              # the workshop's lathe
    # the casing over the engine, up to the skylight
    for y0, y1, dd in ((MD, PP, 80.4), (PP, BT, 0), (BT, NV, 0)):
        for s in (-1, 1): al = lambda d: (CA1 - d) if s > 0 else (d - CA0); P.append(corrode(wall(*side(s * CX, CA0, CA1, s), y0, y1, [(al(90.4 if y0 > MD else 84.0), 1.05, 0.9, 1.9)] if s > 0 or y0 == PP else [], sup, 1.5), 0.04, 110 + s + int(y0)))
        P += [corrode(wall((-CX, zd(CA0)), (CX, zd(CA0)), y0, y1, [], sup, 1.5), 0.03, 116 + int(y0)), corrode(wall((CX, zd(CA1)), (-CX, zd(CA1)), y0, y1, [], sup, 1.5), 0.03, 119 + int(y0))]
    # cabins: cross walls with doors, port and starboard, on the main deck and the poop; a corridor beside the casing
    for y0, y1, w in ((MD, PP, lambda d: W(d, MD + 0.4) - 0.14), (PP, BT, lambda d: 6.25)):
        for s in (-1, 1):
            c = 4.1
            for k, d in enumerate(np.arange(84.6, 93.0, 2.8)): P.append(corrode(wall((c, zd(d)) if s > 0 else (-w(d), zd(d)), (w(d), zd(d)) if s > 0 else (-c, zd(d)), y0, y1, [], sup, 1.4), 0.05, 130 + k + 7 * s + int(y0)))
            al = lambda d: (93.0 - d) if s > 0 else (d - 84.6); P.append(corrode(wall(*side(s * c, 84.6, 93.0, s), y0, y1, [(al(d), 1.05, 0.8, 1.95) for d in (85.6, 88.4, 91.2)], sup, 1.4), 0.05, 150 + s + int(y0)))
            for d in (86.0, 88.8): T.put("bed", d + 0.4, s * (w(d + 0.4) - (0.95 if y0 == MD else 0.62)), y0 + 0.03, 0.0, s=0.95)
            T.put("liner_basin", 91.0, s * (w(92.4) - 0.6), y0 + 0.03, 0.0); T.put("toilet", 92.0, s * (w(92.6) - 0.75), y0 + 0.03, 0.0)
            T.put("lamp:i", 80.4, s * 3.2, y1 - 0.05)
    P += [corrode(wall((-6.25, zd(83.8)), (-2.75, zd(83.8)), PP, BT, [(2.8, 1.05, 0.8, 1.95)], sup, 1.4), 0.04, 161)]
    for x in (1.2, 4.4): T.put("table", 80.8, x, PP + 0.04, 0.0, s=1.3); T.put("seat", 81.9, x, PP + 0.04, math.pi); T.put("seat", 79.8, x, PP + 0.04, 0.0)
    for x in (4.9,): [T.put("bed", d, x, BT + 0.04, 0.0) for d in (80.6, 88.0)]
    T.put("table", 80.8, -1.0, BT + 0.04, 0.0, s=1.3)
    P += ladder((-4.4, MD, zd(83.4)), (-4.4, PP, zd(81.4)), 0.9) + ladder((-4.4, PP, zd(83.4)), (-4.4, BT, zd(81.4)), 0.9) + ladder((-4.3, BT, zd(83.4)), (-4.3, NV, zd(81.4)), 0.9)
    # the bridge: a large open room; the post of the wheel, a chart table, cables down from the ceiling
    P += [cyl(0.13, 0.13, 1.15, grey, seg=9).T(0.0, NV, zd(81.2)), cyl(0.3, 0.3, 0.06, grey, seg=12).T(0.0, NV, zd(81.2)), tube([(0, NV + 1.12, zd(81.2)), (0, NV + 1.35, zd(81.0)), (0, NV + 1.7, zd(81.05))], 0.08, black, seg=6)]
    T.put("console", 80.0, 2.6, NV + 0.02, math.pi); T.put("console", 80.0, -2.6, NV + 0.02, math.pi); P += [F(box(2.2, 0.95, 1.0, sup), 1.0).T(3.6, NV, zd(84.6)), F(box(0.12, RF - NV, 0.12, grey)).T(-1.2, NV, zd(82.6)), corrode(wall((1.4, zd(84.0)), (1.4, zd(85.4)), NV, RF, [], sup, 1.3), 0.05, 163)]
    for k in range(34):                                                                                     # cables hang plumb: the ship leans, they do not
        d, x, yy = [(r.uniform(79.5, 85), r.uniform(-4.5, 4.5), RF - 0.1), (r.uniform(78, 92), r.choice([-1, 1]) * r.uniform(3.0, 4.0), PP - 0.12), (r.uniform(78, 81.5), r.uniform(-5, 5), MD - 0.35)][k % 3]; q = r.uniform(0.5, 1.7); e = r.normal(0, 0.12, 2)
        P.append(tube([(x, yy + 0.06, zd(d)), (x + 0.3 * q, yy - 0.42 * q, zd(d) + e[0]), (x + 0.68 * q, yy - 0.74 * q, zd(d) + e[1])], r.uniform(0.01, 0.02), black, seg=4))
    # what has slid down to port, and the silt in that corner
    for y0, y1, w, a, b, n in ((MD, PP, lambda d, y=0: W(d, MD + 1) - 0.2, 78, 97, 16), (PP, BT, lambda d, y=0: 6.2, 79.5, 93.5, 12), (NV, RF, lambda d, y=0: 5.12, 79.4, 85.2, 7), (1.4, 5.0, lambda d, y=0: W(d, 3.2) - 0.35, 78, 90, 16)):
        P.append(wedge(a, b, y0 + 0.03, w, 150 + int(y0), 1.0 if y0 > 2 else 1.5))
        for _ in range(n): P.append(low(box(r.uniform(0.5, 1.9), 0.035, r.uniform(0.1, 0.7), (C["wood"], sup, grey)[r.integers(3)]).R(r.normal(0, 0.1), 0, r.normal(0, 0.1) - 0.6), r.uniform(a + 1, b - 1), w((a + b) / 2) - r.uniform(0.35, 1.0), y0 + r.uniform(0.35, 0.8), r.uniform(0, 6.28)))
    return P


def wedge(a, b, y0, w, seed, deep):
    """Silt filling the corner between a deck and the port wall, level once she leans."""
    ds = np.linspace(a, b, max(3, int((b - a) / 0.9) + 1)); U = np.linspace(0, 1, 6); v = []
    for d in ds:
        k = deep * (0.55 + 0.9 * float(fbm(np.array([[d, 0, 0]]), 0.45, seed, 2)[0])) * min(1, 0.35 + min(d - a, b - d) / 1.5)
        for u in U: v.append((w(d) - k * 1.25 * (1 - u), y0 + k * 1.1 * u + 0.07 * math.sin(7 * u + d), zd(d)))
    n = len(U); return Mesh(v, [t for i in range(len(ds) - 1) for j in range(n - 1) for q in [i * n + j] for t in ((q, q + n, q + 1), (q + 1, q + n, q + n + 1))], (0.46, 0.4, 0.31))


# ── Amidships ────────────────────────────────────────────────────────────────
def midships(T, r, a, b):
    """The middle, fallen open: her bottom with the tank top, the sides laid out on the sand, the thick mast and its house over them."""
    P = []; g = lambda p, s: np.maximum(np.maximum(a - dist(p), dist(p) - b) + 3.0 * (fbm(p, 0.25, 7 + s, 3) - 0.5) * 2, 0.0 - 1e-3 + 0 * p[:, 1] - 0.5)
    keep = S.shell(a - 3, b + 3, lambda d: MD + 1.0, livery, 0.2, 61, cut=lambda p, s: g(p, s), cell=2.6)
    for s, m in zip((-1, 1), keep):
        y = m.v[:, 1]; lowm = m.copy(); f = m.f[y[m.f].min(1) < 1.6]; lowm.f = f; P.append(lowm)                 # the bilge stays
        m.f = m.f[y[m.f].min(1) >= 1.3]; q = 1.32 if s > 0 else 1.18; x, yy = np.abs(m.v[:, 0]) - 7.8, m.v[:, 1] - 1.4; dz = 0.5 * (fbm(m.v, 0.12, 63, 2) - 0.5)
        m.v[:, 0] = s * (8.4 + x * math.cos(q) + yy * math.sin(q) + (1.2 if s > 0 else 0.5)); m.v[:, 1] = 0.55 - x * math.sin(q) * 0.6 + yy * math.cos(q) + dz; P.append(m)
        fr = [Mesh(np.array([(s * (9.6 + t), 0.75 + 0.18 * t, zd(d) + 0.0) for t in (0, 3, 6.4)] + [(s * (9.6 + t), 1.05 + 0.18 * t, zd(d)) for t in (0, 3, 6.4)]), [(0, 1, 3), (1, 4, 3), (1, 2, 4), (2, 5, 4)], C["black"]) for d in np.arange(a + 1.5, b - 1, 0.95) if r.random() < 0.7]; P += fr
    P.append(corrode(S.floor(a + 1, b - 1, 1.25, lambda d: 7.3, [], C["low"], step=2.0), 0.32, 64, fine=1.0, cell=2.0))
    P += [bar((-7.0, 1.2, zd(d)), (7.0, 1.2, zd(d)), 1.0, 0.1, C["black"], 4) for d in np.arange(a + 2, b - 1, 2.6)]
    def lay(ms, d, x, y, roll, yaw, piv):
        m = merge([q for q in ms if len(q.f)]); m.T(0, -piv[1], -zd(piv[0])).R(0, 0, roll).R(0, yaw, 0).T(x, y, zd(d)); return m
    H = [F(q) for q in [box(5.0, 2.6, 3.6, C["sup"]).T(0, MD, zd(48.2))]]
    P.append(lay(mast(48.2, MD, 27.5, 0.95), 49.0, 3.0, 1.9, -1.5, 0.35, (48.2, MD))); P.append(lay(H, 47.0, -1.0, 2.7, -0.7, 0.2, (48.2, MD)))
    for k, (d, x, w) in enumerate(((36, -3.0, 0.2), (60, 2.5, -0.3), (42, 9.0, 1.2))):
        P.append(lay([F(box(0.12, 1.25, 9.0, C["grey"])).T(HW, 0, 0), F(box(0.12, 1.25, 7.0, C["grey"])).T(-HW, 0, 1.0), F(box(2 * HW, 1.25, 0.12, C["grey"])).T(0, 0, -4.4)], d, x, 1.5 + 0.2 * k, (-0.12, 0.16, -0.1)[k], w, (L / 2, 0)))
    for k in range(5): d, x, w = r.uniform(a, b), r.uniform(-6, 14), r.uniform(-0.9, 0.9); ln = r.uniform(6, 13); P.append(boom((x - ln / 2 * math.sin(w), 1.4, zd(d) - ln / 2 * math.cos(w)), (x + ln / 2 * math.sin(w), 1.0 + r.uniform(0, 1.0), zd(d) + ln / 2 * math.cos(w)), 0.16))
    for k in range(30): P.append(F(torn_plate(r.uniform(1.2, 4.2), r.uniform(1.0, 2.8), (C["hull"], C["deck"], C["grey"])[k % 3], 160 + k, r.uniform(0.2, 0.9), 2), 1.4).R(r.uniform(-0.3, 0.3), r.uniform(0, 6.28), r.uniform(-0.3, 0.3)).T(r.normal(4, 7.5), 0.9, zd(r.uniform(a - 4, b + 5))))
    for k in range(22): P.append(bent_frame(r.uniform(2, 6), r.uniform(-1.2, 1.2), C["black"], 200 + k).R(r.uniform(-0.3, 0.3), r.uniform(0, 6.28), 0).T(r.normal(4, 7), 0.5, zd(r.uniform(a - 3, b + 5))))
    for d, x, y, w in ((45.5, 6.6, 1.3, 0.4), (51.5, 8.2, 1.3, 1.3)): T.put("winch", d, x, y, w, rz=-0.15)
    return P


def timber(r):
    P = []
    for k in range(230):
        d = r.uniform(24, 76); x = r.normal(5, 7.5); w = r.normal(0.3, 0.5) if k % 3 else r.uniform(0, 6.28); ln = r.uniform(2.5, 5.2)
        P.append(box(r.uniform(0.14, 0.24), 0.06, ln, np.array(C["wood"]) * r.uniform(0.75, 1.25)).R(r.normal(0, 0.03), w, 0).T(x, 0.0, zd(d)))
    return P


# ── Laying the wreck on the sand ─────────────────────────────────────────────
class Lay:
    """How one piece lies: rolled to port by `roll`, turned by `yaw` about its middle, moved."""

    def __init__(self, roll, yaw, d, seed): self.roll, self.yaw, self.d, self.seed, self.lift, self.to = roll, yaw, d, seed, 0.0, (0.0, 0.0)

    def __call__(self, v):
        v = np.asarray(v, float).copy(); o = v.copy()
        for c in (0, 1, 2): v[:, c] += (fbm(o, 0.12, self.seed + c, 2) - 0.5) * 2 * 0.08
        s, c = math.sin(self.roll), math.cos(self.roll); x, y, z = v[:, 0].copy(), v[:, 1].copy(), v[:, 2] - zd(self.d); x, y = x * c + y * s, -x * s + y * c
        q, p = math.cos(self.yaw), math.sin(self.yaw); return np.stack([x * q + z * p + self.to[0], y + self.lift, -x * p + z * q + zd(self.d) + self.to[1]], 1)

    @property
    def turn(self): return qmul(_q(self.yaw, 1), _q(-self.roll, 2))


OUT = ("winch", "bitts", "vent", "door", "window", "boat")


def keep(P): return merge([p for p in P if p is not None and len(p.f)])


def wreck():
    mode(False); r = np.random.default_rng(1983)
    lb, ls, lm = Lay(math.radians(86), 0.1, 13, 300), Lay(math.radians(46), -0.05, 85, 320), Lay(0.0, 0.0, 48, 340)
    Tb, Ts, Tm = Things(L, lb, lb.turn, OUT), Things(L, ls, ls.turn, OUT), Things(L, lm, lm.turn, OUT)
    b = keep(bow(Tb, 27.0)); s = keep(stern(Ts, r, 69.5)); i = keep(inside(Ts, r)); m = keep(midships(Tm, r, 30, 65))
    for q, lay, dep in ((b, lb, 0.6), (s, ls, 0.9)):
        hull = q.v[(q.v[:, 1] < MD) & (np.abs(q.v[:, 0]) < 8.2)]; lay.lift = -np.percentile(lay(hull)[:, 1], 0.7) - dep
    lb.to, ls.to = (-7.0, 4.0), (-5.0, -5.0)
    b.v, s.v, i.v = lb(b.v), ls(s.v), ls(i.v); tim = keep(timber(r))
    for n, q in (("bow", b), ("stern", s), ("inside", i), ("mid", m)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    print("lift", round(lb.lift, 2), round(ls.lift, 2)); return b, s, i, m, tim, (Tb, Ts, Tm)


def things(K, TT):
    import cargokit as CK
    from scenekit import instances
    sh = {k: CK.tie(K.part(k)) for k in ("engine", "genset", "winch")}; by = {}
    for T in TT:
        for n, part, inst in T.out(K, sh): by.setdefault(n, [part, []])[1].append(inst)
    return [(n if j == 0 else f"{n}_{j}", part, q) for n, (part, I) in by.items() for j, q in enumerate(I)]


def sail(K):
    mode(True); r = np.random.default_rng(1980); T = Things(L, lambda v: v, _q(0.0, 0), OUT)
    sh = S.shell(0.02, L - 0.02, top_of, livery, 0.0, 21, cut=lambda p, s: np.minimum(stem(p[:, 1]) - dist(p), 0.6), cell=3.0)
    for m in sh: m.c = livery(dist(m.v), m.v[:, 1])
    P = sh + bow(T, 27) + stern(T, r, 69.5)
    P.append(S.floor(FCL, POOP, md_at, lambda d: W(d, md_at(d)) - 0.04, [], C["deck"])); P += coaming(*HATCH[1])
    P += [box(6.4, 2.6, 4.4, C["sup"]).T(0, MD, zd(48.2)), box(7.2, 0.12, 5.2, C["deck"]).T(0, MD + 2.6, zd(48.2))] + mast(48.2, MD + 2.6, 29.0, 0.95) + [boom((s * 1.3, MD + 3.6, zd(48.2 + e)), (s * 2.6, 13.0 if e < 0 else 12.4, zd(48.2 + 17 * np.sign(e)))) for s in (-1, 1) for e in (-1.0, 1.0)]
    for s in (-1, 1):
        for e in (-1.4, 1.4): T.put("winch", 48.2 + e * 2.6, s * 2.6, MD, math.pi / 2)
        P += [F(box(0.5, 4.6, 0.5, C["buff"])).T(s * 4.2, MD, zd(48.2)), tube([(s * 1.1, 28.4, zd(48.2)), (s * 7.4, MD + 1, zd(48.2))], 0.035, C["black"], seg=3)]
        for d in np.r_[np.arange(79.5, 96, 2.0)]: x, q, _ = S.port_at(d, MD + 1.5, s); P.append(cyl(0.22, 0.22, 0.05, C["black"], seg=12).R(math.pi / 2, 0, 0).R(0, s * math.pi / 2, 0).T(x, MD + 1.5, zd(d)))
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1)
    from Q2603065_wreck import tint
    from scenekit import instances
    sh = {"boat": tint(K, K.part("boat"), (0.95, 0.42, 0.12))}
    fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K, sh)]
    print("sailing", len(m.f)); return m, fit
