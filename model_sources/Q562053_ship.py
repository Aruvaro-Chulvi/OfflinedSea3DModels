"""
The USS Oriskany (CV-34): whole (mode(True)) as in her last cruises of the 1970s, or as the wreck, the artificial reef off Pensacola. Used by Q562053_uss_oriskany.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Plan and profile after overhead and side photographs of 1973-1976 and of her sinking in 2006, not drawings: the enclosed bow, the angled deck, the forward lift on the centreline, the
one at the starboard edge abaft the island, the hangar with its side openings. The wreck upright, sunk some metres into the sand, after the depths published. The openings of the hangar,
the levels of the island, the damage and everything inside are a reconstruction.
Ship coordinates as in tools/hullkit.py: d from the bow, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, wall
from yardkit import keep, Lay
from warkit import Warship, steel_doors, rifle, lamp, rangefinder, P2, DARK

L, B, WL, HD, FD, GD = 268.0, 30.9, 9.3, 16.0, 25.2, 22.3               # hangar deck, flight deck, gallery deck
ST, AFTW = 256.5, 245.0                                                 # the end of the hull; the end of the hangar
LIFT, EDGE, ANG = (58.0, 75.5, 7.4), (172.0, 190.0, 15.0), (110.0, 262.0)
IX, I0, I1 = -13.1, 121.0, 152.0                                        # the island: its middle line, its ends
C_NEW = dict(hull=(0.5, 0.52, 0.53), low=(0.36, 0.12, 0.09), boot=(0.1, 0.1, 0.11), deck=(0.23, 0.24, 0.25), iron=(0.4, 0.42, 0.43), sup=(0.55, 0.57, 0.58), black=(0.08, 0.08, 0.09), grey=(0.42, 0.44, 0.45), wood=(0.45, 0.33, 0.2), fun=(0.54, 0.56, 0.57), brass=(0.62, 0.48, 0.2),
             bag=(0.2, 0.2, 0.2), glass=(0.1, 0.12, 0.14), shell=(0.5, 0.45, 0.25), white=(0.85, 0.85, 0.82), jet=(0.68, 0.7, 0.71), jet2=(0.82, 0.83, 0.82))
C_NEW["in"] = (0.75, 0.76, 0.7); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.45, 0.42, 0.36), low=(0.43, 0.32, 0.25), boot=(0.29, 0.26, 0.23), deck=(0.45, 0.38, 0.3), iron=(0.41, 0.36, 0.3), sup=(0.5, 0.48, 0.42), black=(0.31, 0.27, 0.22), grey=(0.43, 0.41, 0.35), wood=(0.36, 0.29, 0.2), fun=(0.48, 0.46, 0.4), brass=(0.5, 0.42, 0.24),
             bag=(0.3, 0.27, 0.22), glass=(0.16, 0.17, 0.17), shell=(0.44, 0.38, 0.24), white=(0.58, 0.57, 0.51), jet=(0.5, 0.5, 0.46), jet2=(0.5, 0.5, 0.46))
C_OLD["in"] = (0.54, 0.53, 0.45); C_OLD["buff"] = C_OLD["sup"]


class Carrier(Warship):
    def guts(self, T, r, sp, a, b, lie=0, seed=100): return super().guts(T, r, SPEC, a, min(b, 251.0), lie, seed) + hangar(T, r) + island_in(T, r)


Y = Carrier(L, B, HD, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4, 9.3, 16, 26], [19.0, 14.0, 11.5, 8.0, 3.4, 0.0]), rise=(0.80, 0.955, 9.0), sheer=(0.0, 0.0), ent=(104, 82), entp=(1.1, 0.8), enty=(2.5, 16.0),
            run=(0.6, 2.0, 0.30, 0.40), runy=(4.0, 10.5), bilge=(3.8, 1.6), full=(1.8, 8.0), rows=[0, 1.6, 3.4, 5.2, 7.0, 8.8, 10.6, 12.4, 14.2, 16.4], plate=8.0)
_h = Y._half; Y.half = lambda d, y=None: np.maximum(np.asarray(_h(d, y)) * np.sqrt(np.clip(1 - np.clip((np.asarray(d, float) - (ST - 11)) / 11, 0, 1) ** 2, 0, 1)), 0.002)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
UP = lambda d: HD
Y.top = lambda d: HD + 0.05
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.4)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.6)[:, None], C["boot"], C["hull"]))
port = lambda d: float(np.interp(d, [0, 3, 40, 108, 111.5, 122, 240, 262, 268], [11.6, 12.6, 15.2, 15.6, 24.5, 26.6, 16.0, 13.6, 13.2]))
stbd = lambda d: float(np.interp(d, [0, 3, 40, 200, 262, 268], [11.6, 12.6, 15.2, 15.6, 13.6, 13.2]))
fy = lambda d: FD - 1.1 * float(np.clip((3.5 - d) / 3.5, 0, 1)) ** 2 - 1.6 * float(np.clip((d - 263.5) / 4.5, 0, 1)) ** 2
side = lambda d: W(d, HD) - 0.1                                          # the wall of the hangar
BAYS = {1: [(47, 57), (80, 91), (111, 128), (150, 162), (196, 208), (224, 236)], -1: [(44, 54), (82, 92), (104, 116), (173, 189), (206, 217), (228, 238)]}
SPEC = dict(top=lambda d: HD, bottom=1.6, decks=[(12.9, 9, 250), (9.9, 10, 246), (6.9, 18, 86), (6.9, 180, 238), (1.6, 24, 236)], bulks=[(d, 0.6, HD, [12.9, 9.9, 6.9, 1.6]) for d in (16, 30, 46, 62, 78, 192, 208, 224, 240)] + [(d, 0.6, HD, [12.9, 9.9, 1.6]) for d in (90, 106, 122, 138, 154, 176)],
            longs=[(92, 176, 9.6, 1.7, 9.8)], cabins=[(18, 88, 4.6, 12.9), (178, 238, 4.6, 12.9), (32, 88, 4.6, 9.9)], mess=[(90, 176, 12.9, 2.0, 13.5), (18, 88, 12.9, 5.0, 13.5), (178, 238, 12.9, 5.0, 13.0), (32, 88, 9.9, 5.0, 12.5)],
            boilers=[(d, x, 6.0, 6.4, 6.2) for d in (98, 114, 146) for x in (-4.4, 4.4)], turbines=[(130, x, 6.0, 5.6, 10.0) for x in (-4.8, 4.8)] + [(165, x, 6.0, 5.6, 10.0) for x in (-4.8, 4.8)], shafts=[(171, 228, 4.4, 3.2), (171, 228, -4.4, 3.2)], rounds=[(d, s * 5.0, 6.9, 8, 5, 0.3, 1.5) for d in (54, 70) for s in (-1, 1)])
OPEN = ((36.0, 13.6, 1.4, 1.3, 1), (66.0, 11.4, 1.3, 1.2, 1), (98.0, 11.4, 1.5, 1.3, 1), (134.0, 14.4, 1.3, 1.1, 1), (168.0, 11.4, 1.4, 1.3, 1), (214.0, 11.6, 1.4, 1.2, 1), (40.0, 11.4, 1.3, 1.2, -1), (76.0, 14.4, 1.3, 1.1, -1), (110.0, 11.4, 1.5, 1.3, -1), (150.0, 11.4, 1.4, 1.3, -1), (182.0, 14.4, 1.3, 1.1, -1), (222.0, 11.4, 1.4, 1.2, -1))


def cut(p, s):
    """Openings cut in her sides, and where charges went off."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.4, 41, 3) - 0.5
    return np.max([np.minimum(u - np.abs(d - a), v - np.abs(y - b)) for a, b, u, v, e in OPEN if e == s] + [(1 - ((d - a) / 2.6) ** 2 - ((y - 5.0) / 1.7) ** 2 + 1.3 * n) * 2 for a in ((102, 158, 200) if s > 0 else (88, 142, 176))], 0)


marks = lambda q, c: np.array([a + (b - a) * k / max(1, math.ceil((b - a) / c)) for a, b in zip(q[:-1], q[1:]) for k in range(max(1, math.ceil((b - a) / c)))] + [q[-1]])


def sheet(s, a, b, y0, y1, holes, x, col, seed, rot=0.04, x1=None):
    """A wall along the ship on the side s, x(d) wide, with openings [(d0, d1, y0, y1)]."""
    ds = marks(sorted({a, b} | {q for h in holes for q in h[:2] if a < q < b}), 3.2); ys = marks(sorted({y0, y1} | {q for h in holes for q in h[2:] if y0 < q < y1}), 2.4); n = len(ys); v = [(s * x(d), y, zd(d)) for d in ds for y in ys]; f = []
    for i in range(len(ds) - 1):
        for j in range(n - 1):
            dm, ym = (ds[i] + ds[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if any(h[0] < dm < h[1] and h[2] < ym < h[3] for h in holes): continue
            q = i * n + j; f += [(q, q + n, q + 1), (q + 1, q + n, q + n + 1)]
    f = np.array(f); m = Mesh(v, f if s > 0 else f[:, ::-1], col); return m if Y.NEW else corrode(m, rot, seed, cell=3.4, fine=1.4)


def flight(r):
    """The flight deck with its lift well, its edge, girders and brackets."""
    P = []; new = Y.NEW; g, k = C["grey"], C["iron"]; ds = marks(sorted({0.0, 3.5, LIFT[0], LIFT[1], 108.0, 111.5, 122.0, EDGE[0], EDGE[1], 263.5, 266.0, 268.0}), 3.2); xs = lambda d: np.unique(np.r_[-stbd(d), np.linspace(-14, -7.4, 3) if stbd(d) > 14 else (-9.6, -7.4), -3.7, 0, 3.7, 7.4])
    cols = [-1.0, -0.82, None, -LIFT[2], 0.0, LIFT[2], None, 0.82, 1.0]; v = []
    for d in ds: p, q = port(d), stbd(d); X = [-q, -q + 1.8, -(q + LIFT[2]) / 2, -LIFT[2], 0.0, LIFT[2], (p + LIFT[2]) / 2, p - 1.8, p]; v += [(x, fy(d), zd(d)) for x in X]
    n = 9; f = [t for i in range(len(ds) - 1) for j in range(n - 1) if not (LIFT[0] < (ds[i] + ds[i + 1]) / 2 < LIFT[1] and j in (3, 4)) for q in [i * n + j] for t in ((q, q + 1, q + n), (q + 1, q + n + 1, q + n))]; m = Mesh(v, f, C["deck"])
    WN = ((22, 6, 1.3), (50, -9, 1.6), (96, 5, 1.9), (128, 14, 1.8), (164, -2, 2.2), (206, 8, 1.7), (236, -5, 2.0))
    P.append(m if new else corrode(m, 0.035, 31, cell=3.4, fine=1.2, cut=lambda p: np.maximum.reduce([q - np.hypot(p[:, 0] - x, p[:, 2] - zd(d)) + 2.0 * (fbm(p, 0.4, 53, 3) - 0.5) for d, x, q in WN])))
    for s, e in ((1, port), (-1, stbd)): P += [refine(tube([(s * (e(d) - 0.05), fy(d) - 0.35, zd(d)) for d in ds], 0.36, k, seg=6), 3.2)]
    P += [refine(box(2 * port(0), 0.8, 0.3, k), 2.5).T(0, fy(0) - 0.75, zd(0.1)), refine(box(2 * port(268), 0.8, 0.3, k), 2.5).T(0, fy(268) - 0.75, zd(267.9))]
    for d in np.arange(30.0, 262.0, 5.0 if not new else 24.0):
        h = side(min(d, AFTW)); hs = [(-h, -LIFT[2]), (LIFT[2], h)] if LIFT[0] - 0.5 < d < LIFT[1] + 0.5 else [(-h, h)]
        P += [refine(box(q - p, 1.1, 0.24, k), 3.0).T((p + q) / 2, FD - 1.15, zd(d)) for p, q in hs]
    for d in np.arange(32.0, 262.0, 6.0):                                       # brackets under what overhangs
        for s, e in ((1, port), (-1, stbd)):
            h = side(min(d, AFTW)); o = e(d) - 0.5
            if o - h > 1.4: P += [bar((s * (h - 0.05), FD - 0.4 - min(5.2, (o - h) * 0.75), zd(d)), (s * o, FD - 0.5, zd(d)), 0.4, 0.26, k, 3), bar((s * h, FD - 0.45, zd(d)), (s * o, FD - 0.45, zd(d)), 0.5, 0.2, k, 3)]
    if not new:
        for x in (-10.5, -3.6, 3.6, 10.5): P += [refine(box(0.2, 0.5, b - a, k), 3.4).T(x, FD - 0.52, zd((a + b) / 2)) for a, b in ((30, 57), (76, 160), (160, 246))]
    a, b, w = EDGE; P += [refine(box(w, 0.9, b - a - 0.5, C["deck"]), 3.0).T(-15.75 - w / 2, FD - 0.92, zd((a + b) / 2))] + [refine(box(0.6, 7.6, 0.8, k), 2.4).T(-15.75, FD - 8.4, zd(d)) for d in (a + 1.5, b - 1.5)] + [bar((-15.7, FD - 5.0, zd(d)), (-15.7 - w * 0.85, FD - 0.8, zd(d)), 0.5, 0.35, k, 4) for d in (a + 2.5, (a + b) / 2, b - 2.5)]
    for s, e in ((1, port), (-1, stbd)):                                         # catwalks under the edge
        for a, b in (((6, 54), (62, 106), (126, 166), (172, 214), (220, 258)) if s > 0 else ((6, 50), (56, 118), (122, 168), (194, 226), (230, 258))):
            q = np.linspace(a, b, max(4, int((b - a) / 5))); w = 1.5; v = [(s * (e(d) - 0.1 + o), fy(d) - 1.5, zd(d)) for d in q for o in (0, w)]; m = len(q); t = np.array([z for i in range(m - 1) for z in ((2 * i, 2 * i + 2, 2 * i + 1), (2 * i + 1, 2 * i + 2, 2 * i + 3))]); mm = Mesh(v, t if s < 0 else t[:, ::-1], k); P += [mm, Mesh(mm.v - [0, 0.1, 0], mm.f[:, ::-1], k)]
            P += [bar((s * (e(d) - 0.1), fy(d) - 1.55, zd(d)), (s * (e(d) + w), fy(d) - 1.55, zd(d)), 0.16, 0.12, k, 2) for d in q] + [box(0.12, 1.4, 0.12, k).T(s * (e(d) - 0.05), fy(d) - 1.6, zd(d)) for d in q] + Y.rail([(s * (e(d) + w - 0.08), fy(d) - 1.45, zd(d)) for d in q], 130 + a + s, 0.35, post=2.4)
    return P


def prow():
    """The plating of the enclosed bow, from the hull at the hangar deck up to the straight fore edge of the flight deck."""
    E = 30.0; u = np.linspace(-1, 1, 49); ds = Y.stem(HD) + (E - Y.stem(HD)) * np.abs(u) ** 1.6; lo = np.stack([np.sign(u) * np.array([W(d, HD) for d in ds]), np.full(49, HD), zd(ds)], 1); per = E - 1.0 + 11.4; t = np.abs(u) * per; up = np.stack([np.sign(u) * np.where(t < 11.4, t, [port(1.0 + max(0, q - 11.4)) - 0.5 for q in t]), np.full(49, FD - 0.7), zd(np.where(t < 11.4, 1.0, 1.0 + t - 11.4))], 1)
    R = np.linspace(0, 1, 6); v = np.concatenate([lo + (up - lo) * np.array([q ** 1.25, q, q ** 1.1]) for q in R]); f = [w for i in range(5) for j in range(48) for q in [i * 49 + j] for w in ((q, q + 49, q + 1), (q + 1, q + 49, q + 50))]
    m = Mesh(v, f, C["hull"]); c = np.cross(m.v[m.f[:, 1]] - m.v[m.f[:, 0]], m.v[m.f[:, 2]] - m.v[m.f[:, 0]]).sum(0); m = m if c[2] > 0 else Mesh(m.v, m.f[:, ::-1], C["hull"])
    if Y.NEW: return [m]
    return [corrode(m, 0.04, 29, cell=3.0, fine=1.2, cut=lambda p: 1.5 - np.hypot(p[:, 0] - 6.5, (p[:, 1] - 20.5) * 1.2) + 0.8 * (fbm(p, 0.5, 9, 2) - 0.5) - 9 * (p[:, 2] < zd(14)))]


def island(T, r):
    """The island: five levels, the stack built into it, the mast, directors and radars."""
    new = Y.NEW; P = []; g, s, k = C["grey"], C["sup"], C["black"]; t = Things(L, T.lay, T.turn, T.outside); w = (0.55, 0.6, 1.6, 2.9); LV = ((I0, I1, 3.1, FD, 28.0), (123.0, 150.5, 3.3, 28.0, 30.7), (124.5, 146.0, 3.1, 30.7, 33.4), (126.0, 140.5, 2.9, 33.4, 36.2))
    for i, (a, b, x, y0, y1) in enumerate(LV):
        P += Y.house(t, a, b, x, y0 - 0.05, y1, w if i < 3 else (0.95, 0.9, 1.65, 1.4), doors=tuple(np.arange(a + 4, b - 2, 9.0)), fwin=(0.95, 0.9, 1.65, 1.4) if i > 1 else w, bdoors=(0.0,), rot=0.05, seed=60 + 9 * i, round_=i < 2) + [Z(Y.floor(a - 1.2, b + 0.9, y1, lambda d, x=x: x + 1.2, () if new or i > 2 else ((140.5, 142.5, 0.6, 2.4),), C["iron"], step=2.4), 0.04, 66 + i)]
        for e in (-1, 1): P += Y.rail([(e * (x + 1.1), y1, zd(d)) for d in np.linspace(a - 1.0, b + 0.7, 7)], 91 + 3 * i + e, 0.35, post=2.2) + [bar((e * x, y1 - 1.2, zd(d)), (e * (x + 1.1), y1 - 0.04, zd(d)), 0.14, 0.1, g, 2) for d in np.arange(a + 1.5, b, 4.2)] + Y.ladder((e * (x + 0.6), y0, zd(b - 4.5)), (e * (x + 0.6), y1, zd(b - 2.9)), 0.6)
    P += Y.funnel(147.0, 30.65, 2.5, 4.3, 8.4, 0.8, bands=((6.9, 8.4, k),) if new else (), rot=0.08, seed=80) + [refine(box(5.4, 3.0, 5.0, s), 2.0).T(0, 30.6, zd(143.6))]
    P += [refine(cyl(1.6, 1.9, 2.4, s, seg=18), 1.5).T(0, 36.15, zd(131.0)), rangefinder(C, 1.7, 1.8, 2.4, 0.4).T(0, 38.5, zd(131.0))] + [lamp(C, 0.45).T(e * 3.4, 36.2, zd(127.6)) for e in (-1, 1)]
    top = 54.0 if new else 42.5; P += Y.mast(138.0, 36.15, top, 0.55, tree=(10.0, 3.8) if new else None, rungs=new, seg=10) + [tube([(e * 2.3, 36.1, zd(140.0)), (e * 0.3, 42.4 if not new else 46.0, zd(138.3))], 0.24, s, seg=7) for e in (-1, 1)] + [refine(cyl(2.4, 2.4, 0.2, g, seg=18), 1.8).T(0, 41.0, zd(138.0))]
    if new:
        P += [lathe([(0, 0), (1.2, 0.12), (2.0, 0.45), (2.4, 0.8)], g, seg=20, axis="z").R(-0.3, 0.7, 0).T(0, 43.2, zd(136.4)), refine(box(7.6, 2.6, 0.16, k), 1.6).R(0, 0.3, 0).T(0, 41.8, zd(147.0)), refine(cyl(0.35, 0.35, 3.0, g, seg=8), 1.6).T(0, 39.0, zd(147.0)), refine(box(4.6, 1.5, 0.16, k), 1.4).R(0, -0.6, 0).T(0, 50.6, zd(138.0)), refine(cyl(1.6, 1.6, 0.18, g, seg=14), 1.6).T(0, 50.2, zd(138.0)), tube([(0, 53.9, zd(138)), (0, 57.0, zd(138))], 0.08, g, seg=5)] + strokes("34", (-3.35, 28.4, zd(140.0)), (0, 0, 1), (0, 1, 0), 2.0, C["white"])
    for m in P:
        if m is not None: m.v = m.v + [IX, 0, 0]
    for q, E in t.I.items(): T.I.setdefault(q, []).extend([(e[0] + IX, *e[1:]) for e in E])
    return P


GLY = {"3": "0,1,.75,1 .75,1,1,.8 1,.8,.75,.52 .3,.52,.75,.52 .75,.48,1,.25 1,.25,.75,0 .75,0,0,0", "4": ".75,0,.75,1 .75,1,0,.35 0,.35,1,.35"}


def strokes(text, o, ux, uy, h, col, w=0.16):
    """Painted figures on a flat face: o = lower left corner, ux and uy its directions."""
    o, ux, uy = (np.asarray(q, float) for q in (o, ux, uy)); n = np.cross(ux, uy); P = []; u = 0.0
    for c in text:
        for q in GLY[c].split():
            a = [float(e) for e in q.split(",")]; p, e = (o + ux * (u + a[i] * 0.62 * h) + uy * a[i + 1] * h for i in (0, 2)); t = (e - p) / np.linalg.norm(e - p); b = np.cross(n, t) * w * h / 2; p, e = p - t * w * h / 2, e + t * w * h / 2; v = [q + n * z for z in (0.0, 0.06) for q in (p - b, e - b, e + b, p + b)]; P.append(refine(Mesh(v, [(4, 5, 6), (4, 6, 7), (0, 2, 1), (0, 3, 2)] + [t for i in range(4) for j in [(i + 1) % 4] for t in ((i, j, 4 + j), (i, 4 + j, 4 + i))], col), 3))
        u += 0.92 * h
    return P


def hull(T, r, a, b, cut=None):
    new = Y.NEW; P = Y.hull(a, min(b, ST - 0.05), 0.05, 21, cut=cut, cell=3.6); g, k = C["grey"], C["black"]
    P.append(Y.plating(3.6, ST - 0.3, UP, rot=0.03, seed=33, col=C["iron"], wounds=() if new else ((92, 5, 1.8), (150, -7, 2.2), (210, 4, 1.7)))); P += [] if new else Y.beams(8, ST - 3, UP, 3.0, 0.34, n=3)
    P += prow() + flight(r)
    for s in (-1, 1):
        H = [(p, q, HD + 0.35, GD - 0.1) for p, q in BAYS[s]]; D = [(d, d + 0.95, HD + 0.1, HD + 2.1) for d in (34.0, 70.0, 97.0, 140.0, 166.0, 220.0, 241.0)]
        P.append(sheet(s, 30.0, AFTW, HD, FD - 0.5, H + ([] if new else D), side, C["hull"], 40 + s))
        for p, q in BAYS[s]:                                                     # frames of the openings; the rolled shutters, some let down
            P += [refine(box(0.5, GD - HD, 0.4, C["iron"]), 2.4).T(s * (side(d) - 0.1), HD, zd(d)) for d in (p, q)] + [refine(cyl(0.45, 0.45, q - p, C["iron"], seg=10), 3).R(P2, 0, 0).T(s * (side((p + q) / 2) - 0.75), GD - 0.55, zd(q))]
            if (new and q - p < 14 and p % 3) or (not new and p in (80, 206)): h = GD - HD - 0.4 if new else 2.6; P.append(sheet(s, p, q, GD - h, GD, [], lambda d: side(d) - 0.25, C["iron"], 50 + p, 0.12))
            P += Y.rail([(s * (side(d) - 0.3), HD, zd(d)) for d in np.linspace(p + 0.4, q - 0.4, 4)], 60 + p, 0.5, post=2.2)
        P += [refine(box(0.4, FD - HD - 0.6, 0.4, C["iron"]), 2.4).T(s * (W(d, HD) - 0.8), HD - 0.03, zd(d)) for d in (246.5, 250.5)]
        P += Y.rail(Y.edge(AFTW + 1, ST - 1.4, UP, s, 0.2, n=8), 70 + s, 0.35, post=2.0)
        for d in (247.4, 253.0): T.put("bitts", d, s * (W(d, HD) - 1.2), HD, 0.0)
        T.put("anchor", 14.0, s * (W(14.0, 13.0) + 0.3), 11.4, 0.0, s=1.5)
        for y, p, q, e in ((14.4, 20, 250, 4.6), (11.4, 22, 246, 5.2)): Y.row(T, p, q, y, e, sc=0.95, skip=lambda d, s: near(d, s))
        for d in (96.0, 214.0) if s > 0 else (64.0, 218.0):                       # platforms of the guns taken off in the 1950s
            P += [refine(cyl(3.6, 3.4, 0.35, C["iron"], seg=22), 2.2).T(s * (side(d) + 2.6), 19.2, zd(d))] + [bar((s * (side(d) - 0.05), 16.6, zd(d + e)), (s * (side(d) + 4.6), 19.2, zd(d + e * 0.4)), 0.3, 0.24, C["iron"], 3) for e in (-2.6, 2.6)] + Y.rail([(s * (side(d) + 2.6 + 3.4 * math.cos(q)), 19.55, zd(d) + 3.4 * math.sin(q)) for q in np.linspace(-1.9, 1.9, 9)], 80 + d + s, 0.3, post=2.0)
            if new: P.append(keep([cyl(1.4, 1.5, 0.9, g, seg=14), refine(box(2.6, 1.9, 2.6, C["sup"]), 1.6).T(0, 0.7, -0.2), rifle(C, 5.0, 0.064, 0.2, 0.05, seg=9).T(0, 1.7, 1.0)]).R(0, 0 if d < 150 else math.pi, 0).T(s * (side(d) + 2.6), 19.5, zd(d)))
    P.append(sheet_back())
    P += Y.bilge_keels(84, 176) + Y.twin(239.0, 4.4, 3.2, 2.3, 4) + Y.twin(222.0, 8.6, 3.0, 2.3, 4) + Y.rudder(246.0, 1.8, 8.6, 5.4, t=0.4)
    P += island(T, r)
    if not new: P += [refine(box(2 * LIFT[2] - 0.5, 0.7, LIFT[1] - LIFT[0] - 0.5, C["iron"]), 3).T(0, HD - 0.05, zd((LIFT[0] + LIFT[1]) / 2))]      # the lift down in the hangar
    else: P += [refine(box(2 * LIFT[2] + 0.1, 0.5, LIFT[1] - LIFT[0] + 0.1, C["deck"]), 6).T(0, FD - 0.5, zd((LIFT[0] + LIFT[1]) / 2))]
    return P


near = lambda d, s: False


def sheet_back():
    """The after bulkhead of the hangar, with its great door to the fantail."""
    h = side(AFTW); dr = [(-3.4, 3.4, HD + 0.1, HD + 4.4), (-10.6, -9.5, HD + 0.1, HD + 2.1), (9.5, 10.6, HD + 0.1, HD + 2.1)]; xs = marks(sorted({-h, h} | {q for e in dr for q in e[:2]}), 3.0); ys = marks(sorted({HD, FD - 0.5} | {q for e in dr for q in e[2:]}), 2.4); n = len(xs); f = [t for i in range(len(ys) - 1) for j in range(n - 1) if Y.NEW or not any(a < (xs[j] + xs[j + 1]) / 2 < b and u < (ys[i] + ys[i + 1]) / 2 < w for a, b, u, w in dr) for q in [i * n + j] for t in ((q, q + n, q + 1), (q + 1, q + n, q + n + 1))]
    m = Mesh([(x, y, zd(AFTW)) for y in ys for x in xs], f, C["hull"]); return m if Y.NEW else corrode(m, 0.04, 46, cell=3.4, fine=1.4)


# ── Inside ───────────────────────────────────────────────────────────────────
def hangar(T, r):
    """The hangar: fire bulkheads with their doors open, the gallery deck hung along its sides, tracks, pipes, what was left lying."""
    P = []; g, k, n = C["grey"], C["black"], C["in"]
    for d, o in ((101.0, 8.5), (170.5, 7.0), (31.0, 1.0)):
        h = side(d); dr = [(-o, o, HD, GD - 0.3 if o > 2 else HD + 2.2), (-h + 1.2, -h + 2.2, HD + 0.1, HD + 2.1), (h - 2.2, h - 1.2, HD + 0.1, HD + 2.1)]; m = Y.cross(d, HD, FD - 0.6, dr, C["iron"], hw=h, cell=2.6); P.append(corrode(m, 0.04, 200 + int(d), cell=3.6, fine=1.5)); P += [refine(box(0.3, GD - HD - 0.3, 0.5, k), 2.4).T(e * o, HD, zd(d)) for e in (-1, 1)] if o > 2 else []
    for s in (-1, 1):
        for a, b in ((31.4, 100.6), (101.4, 170.0), (171.0, AFTW - 0.4)):
            q = 9.4; ds = np.arange(a, b, 4.0); fl = Y.floor(a, b, GD, lambda d: side(d) - 0.05, ((a - 1, b + 1, -q, 40) if s < 0 else (a - 1, b + 1, -40, q),), C["iron"], step=3.4); P.append(corrode(fl, 0.05, 210 + int(a) + s, cell=3.6, fine=1.5)); P += [bar((s * q, GD - 0.06, zd(d)), (s * side(d), GD - 0.06, zd(d)), 0.3, 0.14, k, 2) for d in ds] + [refine(box(0.2, 0.45, b - a, k), 3.4).T(s * q, GD - 0.42, zd((a + b) / 2))]
            P.append(sheet(s, a, b, GD, FD - 1.1, [(d, d + 0.95, GD + 0.05, GD + 1.6) for d in np.arange(a + 4, b - 2, 9.0)], lambda d: q, n, 220 + int(a) + s, 0.06)); P += [box(0.16, FD - GD, 0.16, k).T(s * q, GD - 0.02, zd(d)) for d in ds[::2]]
            P += Y.tubes(a, b, lambda d: GD, (s * 11.0, s * 12.4), 0.12) + Y.cables(r, 14, a, b, lambda d: 12.5, lambda d: GD - 0.3, (0.5, 2.4))
        for d in np.arange(38, 240, 13.0):                                       # hose reels and lockers along the walls
            if any(p - 1.5 < d < q + 1.5 for p, q in BAYS[s]): continue
            P += [lathe([(0.16, -0.16), (0.55, -0.2), (0.55, -0.14), (0.2, -0.1), (0.2, 0.1), (0.55, 0.14), (0.55, 0.2), (0.16, 0.16)], g, seg=14).R(0, 0, P2).T(s * (side(d) - 0.45), HD + 1.4, zd(d)), refine(box(0.6, 1.5, 1.7, g), 1.3).T(s * (side(d) - 0.5), HD, zd(d + 2.2))]
    P += [refine(box(0.3, 0.3, 66.0, k), 3.4).T(x, FD - 1.42, zd(d)) for x in (-4.6, 4.6) for d in (136.0, 208.0)] + [Y.drift(32, AFTW - 0.5, HD + 0.02, lambda d: side(d) - 0.3, 260, 0.26, [(LIFT[0] - 0.4, LIFT[1] + 0.4, 7.6)], step=3.0)]
    for _ in range(120):
        d, x = r.uniform(34, 243), r.uniform(-12, 12); q = r.random()
        if LIFT[0] - 3 < d < LIFT[1] + 3 and abs(x) < 9: continue
        P.append((refine(box(r.uniform(0.8, 3.6), 0.09, r.uniform(0.3, 1.2), (g, n, k)[r.integers(3)]), 1.6) if q < 0.7 else refine(tube([(0, 0, -r.uniform(1, 3)), (0, 0.05, 0), (r.uniform(-0.5, 0.5), 0, r.uniform(1, 3))], 0.09, g, seg=6), 1.6)).R(r.normal(0, 0.06), r.uniform(0, 6), r.normal(0, 0.06)).T(x, HD + r.uniform(0.12, 0.25), zd(d)))
    for d, x in ((108.0, -9.0), (131.0, 9.5), (184.0, 8.0), (226.0, -9.6)): P += [refine(box(1.8, 1.0, 3.2, g), 1.6).R(0, 0.4 * x, 0).T(x, HD + 0.02, zd(d)), refine(box(1.4, 0.6, 1.2, k), 1.4).R(0, 0.4 * x, 0).T(x, HD + 1.0, zd(d))]
    # the forecastle deck within the bow: capstans, cables, bitts
    for s in (-1, 1): T.put("capstan", 19.0, s * 2.6, HD, 0.0, s=1.3); T.put("bitts", 24.0, s * 7.4, HD, 0.0, s=1.1); P.append(refine(tube([(s * 2.6, HD + 0.6, zd(18.0)), (s * 2.4, HD + 0.16, zd(14.0)), (s * 2.6, HD + 0.16, zd(9.6))], 0.18, k, seg=7), 1.6))
    return P


def island_in(T, r):
    P = []; n, g, k = C["in"], C["grey"], C["black"]
    for a, b, x, y in ((I0 + 0.4, I1 - 0.4, 3.0, FD), (123.4, 150.2, 3.2, 28.0), (125.0, 145.6, 3.0, 30.7)):
        for i, d in enumerate(np.arange(a + 4.2, b - 1, 5.2)): P.append(corrode(wall((-x, zd(d)), (x, zd(d)), y, y + 2.6, [(x + (0.7 if i % 2 else -0.6), 1.05, 0.9, 2.0)], n, 1.8), 0.05, 300 + i + int(y), cell=3.0, fine=1.3).T(IX, 0, 0))
        P += [m.T(IX, 0, 0) for m in Y.beams(a, b, lambda d, y=y: y + 2.7, 2.6, 0.18, x=lambda d, x=x: x, n=2) + Y.cables(r, 9, a, b, x - 0.4, lambda d, y=y: y + 2.5) + Y.tubes(a, b, lambda d, y=y: y + 2.75, (1.5, -1.5), 0.07) + [Y.drift(a, b, y + 0.02, lambda d, x=x: x - 0.1, 320 + int(y), 0.14, [(140.0, 143.0, 3.0)] if y > FD else (), step=2.4)]]
        for d in np.arange(a + 1.6, b - 2, 10.4): P.append(refine(box(1.0, 1.2, 0.7, g), 1.2).T(IX - x + 0.7, y, zd(d)))
    y = 33.42; T.put("liner_telegraph", 128.0, IX + 1.3, y, math.pi)
    P += [cyl(0.28, 0.34, 1.0, g, seg=12).T(IX, y, zd(128.4)), refine(box(1.3, 1.1, 0.7, g), 1).T(IX - 1.8, y, zd(127.4)), refine(box(1.7, 0.95, 1.1, C["wood"]), 1.1).T(IX - 1.4, y, zd(136.6)), cyl(0.2, 0.26, 1.2, g, seg=10).T(IX + 2.0, y, zd(132.0)), refine(box(0.6, 0.6, 0.6, k), 0.9).T(IX + 2.0, y + 1.2, zd(132.0))]
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "door", "window", "porthole")
LAY = Lay(L, math.radians(1.2), 0.0, L / 2, 300, trim=0.004, warp=0.12)


def wreck():
    global near
    Y.mode(False); r = np.random.default_rng(2006); near = lambda d, s: bool(cut(np.array([[s * W(d, 12), y, zd(d)] for y in (11.4, 14.4)]), s).max() > -1.0); T = Things(L, LAY, LAY.turn, OUT)
    h, i = Y.section(T, r, hull, dict(slim=0.05), 0.0, L, 0, cut, ()); LAY.rest(h.v[h.v[:, 1] < 6], 4.0, 1.0); h.v, i.v = LAY(h.v), LAY(i.v); print("lift", round(LAY.lift, 2))
    g = keep(Y.scraps(r, 18, 20, 250, (25, 6), 700, 0.35, (1.2, 4.2), ("hull", "deck", "grey"), 0.7) + Y.scraps(r, 16, 20, 250, (-27, 6), 740, 0.35, (1.2, 4.0), ("sup", "hull", "deck"), 0.7))
    out = [("hull_section", h), ("interior", i), ("debris_field", g, "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], (T,)


# ── In service ───────────────────────────────────────────────────────────────
def jet(kind, fold=True):
    """A carrier jet standing on its wheels, nose to +z, its middle over the origin: 0 an attack aeroplane with a high wing, 1 a small delta. Outlines only, no markings."""
    c, u, k = C["jet"], C["jet2"], C["black"]; ln, sp = ((13.6, 11.8), (11.6, 8.4))[kind]; y = (1.75, 1.95)[kind]; h = ln / 2; P = [refine(lathe([(0.05, -h), (0.5, -h * 0.94), (0.72, -h * 0.4), (0.8, h * 0.2), (0.72, h * 0.62), (0.45, h * 0.85), (0.0, h)], c, seg=12, axis="z"), 2.4).S(0.9, 1.12, 1).T(0, y, 0), lathe([(0, -1.4), (0.36, -0.9), (0.42, 0.1), (0.3, 0.9), (0, 1.3)], C["glass"], seg=8, axis="z").T(0, y + 0.72, h * 0.5)]
    def slab(p, t=0.13, col=u): p = np.array(p, float); n = np.cross(p[1] - p[0], p[2] - p[0]); n /= np.linalg.norm(n); m = len(p); return Mesh(np.r_[p - n * t / 2, p + n * t / 2], [(0, i + 1, i) for i in range(1, m - 1)] + [(m, m + i, m + i + 1) for i in range(1, m - 1)] + [q for i in range(m) for j in [(i + 1) % m] for q in ((i, j, m + j), (i, m + j, m + i))], col)
    wy, z0, cr, ct, sw = ((y + 0.6, 2.4, 4.4, 1.6, 3.0), (y - 0.5, 1.8, 5.0, 1.2, 3.4))[kind]; f = 0.62 if fold and kind == 0 else 1.0
    for e in (-1, 1):
        A = lambda q: (e * sp / 2 * q, wy, z0 - sw * q); Bk = lambda q: (e * sp / 2 * q, wy, z0 - cr - (sw + ct - cr) * q); P.append(slab([A(0.05), A(f), Bk(f), Bk(0.05)]))
        if f < 1: P.append(slab([A(f), (e * sp / 2 * f, wy + sp / 2 * (1 - f), z0 - sw), (e * sp / 2 * f, wy + sp / 2 * (1 - f), z0 - sw - ct), Bk(f)]))
        P += [slab([(e * 0.4, y + 0.35, -h * 0.62), (e * 2.6, y + 0.35, -h * 0.86), (e * 2.6, y + 0.35, -h * 1.0), (e * 0.4, y + 0.35, -h * 0.95)]), cyl(0.36, 0.36, 0.24, k, seg=10).R(0, 0, P2).T(e * 1.35 + 0.12, 0.36, -0.6), tube([(e * 1.35, 0.36, -0.6), (e * 0.7, y - 0.3, -0.4)], 0.09, c, seg=5)]
    P += [slab([(0, y + 0.5, -h * 0.5), (0, y + 3.0, -h * 0.86), (0, y + 3.0, -h * 1.02), (0, y + 0.5, -h * 0.96)]), cyl(0.26, 0.26, 0.2, k, seg=9).R(0, 0, P2).T(0.1, 0.26, h * 0.55), tube([(0, 0.26, h * 0.55), (0, y - 0.3, h * 0.5)], 0.08, c, seg=5)]
    return keep(P)


def sail(K):
    Y.mode(True); r = np.random.default_rng(1974); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L); P = Y.waterline(Y.waterline(P[:2], WL - 0.4), WL + 0.6) + P[2:]; w, k = C["white"], C["black"]; y = FD + 0.03
    line = lambda a, b, q=0.4, c=w: bar((a[1], y, zd(a[0])), (b[1], y, zd(b[0])), 0.06, q, c, 6)
    P += [line((264, -4.6), (128, 15.6)), line((264, 9.8), (136, 24.0), 0.3), line((264, -14.0 + 1.6), (156, 0.0), 0.3)] + [line((d, x), (d - 6, x + 0.89), 0.5) for d, x in ((258 - 14 * i, 2.8 + 2.08 * i) for i in range(9))]        # the angled deck
    P += [line((8, x), (70, x * 0.9), 0.5, k) for x in (-7.2, 7.2)] + [line((q, -10.5), (q - 3.2, 12.0), 0.14, k) for q in (224, 230, 236, 242)] + strokes("34", (8.9, y, zd(22.0)), (-0.68, 0, 0), (0, 0, 1), 16.5, w, 0.15)
    J = [jet(0), jet(1)]
    spots = [(208 + 10.5 * i, 2.4, 2.7, i % 3 == 1) for i in range(5)] + [(196 + 9.4 * i, -10.2 + 0.2 * i, 2.5, i % 3 == 0) for i in range(6)] + [(136 + 10 * i, 21.0 - 0.8 * i, -2.4, i % 2) for i in range(8)] + [(180.5, -23.0, 0.4, 0)]
    for d, x, a, q in spots: P.append(J[int(q)].copy().R(0, a, 0).T(x, y, zd(d)))
    P += [refine(box(1.6, 1.0, 3.0, (0.7, 0.55, 0.12)), 2).T(-7.8, y, zd(d)) for d in (116.0, 157.0)] + steel_doors(T, C)
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
