"""
The Bismarck, whole (mode(True)) as she sailed in May 1941, or as the wreck, upright. Used by Q150857_bismarck.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Layout after published general plans and photographs, and the reports of the expeditions of 1989, 2001 and 2002: upright, sunk in the mud to about her waterline, the
bow lowest; the stern gone at frame 10.5; the four barbettes open; the forward and after conning towers, the 15 cm turrets and most of the flak in place; the upper bridge,
the funnel and the masts gone; shell holes in the deck and the upperworks, the plating burst along the foot of the armour belt. The rooms, their doors and the passages
through the barbettes are a reasonable reconstruction. A war grave: nothing of her crew is shown.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, grid, fbm, sstep, crumple
from wreckkit import wall, torn_plate, bent_frame, refine
from yardkit import Lay, keep, screw, lattice
from warkit import Warship, steel_doors, parted, inside_of, shots, turret, stalk, mount, rangefinder, dome, lamp, catapult, crane, floatplane, shell, P2, DARK

L, B, WL, SH = 250.5, 36.0, 9.3, 15.0
BA, MI, PL = 12.35, 9.65, 6.9                                                              # battery, middle and platform decks
S1, S2, S3, S4 = 17.7, 20.4, 23.1, 25.8                                                   # roofs of the levels of the superstructure
ANTON, BRUNO, CAESAR, DORA = 54.5, 72.7, 182.7, 200.9; BARB = ((ANTON, 1.1), (BRUNO, 4.2), (CAESAR, 4.2), (DORA, 1.1)); RB = 5.35
CT, TOW, FUN, CAT, MAST, AFT = 81.0, 93.0, 116.5, 134.0, 142.0, 158.0; BREAK = 236.5
SEC = ((86.0, 13.0, 0, False), (105.0, 14.2, 0, True), (165.0, 13.4, math.pi, False)); FLAK = ((112, 12.0), (124, 12.0), (147, 11.4), (156, 11.4)); LIGHT = ((97, 8.0, S1), (129, 11.6, S1), (169, 6.6, S1), (108, 5.6, S2))
G = (0.56, 0.58, 0.59)
C_NEW = dict(hull=(0.5, 0.52, 0.53), low=(0.36, 0.12, 0.09), boot=(0.13, 0.13, 0.14), deck=(0.6, 0.5, 0.36), iron=(0.36, 0.38, 0.4), sup=(0.6, 0.62, 0.63), black=(0.08, 0.08, 0.09), grey=(0.42, 0.44, 0.46), wood=(0.45, 0.32, 0.19), fun=(0.6, 0.62, 0.63), brass=(0.62, 0.48, 0.2), bag=(0.2, 0.2, 0.2),
             glass=(0.1, 0.12, 0.14), plane=(0.29, 0.34, 0.29), plane2=(0.5, 0.52, 0.5), shell=(0.5, 0.45, 0.25), silver=(0.74, 0.75, 0.76), white=(0.85, 0.85, 0.82))
C_NEW["in"] = (0.75, 0.75, 0.7); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.40, 0.39, 0.35), low=(0.38, 0.29, 0.23), boot=(0.27, 0.24, 0.21), deck=(0.43, 0.37, 0.28), iron=(0.37, 0.34, 0.3), sup=(0.50, 0.50, 0.45), black=(0.3, 0.25, 0.2), grey=(0.42, 0.39, 0.34), wood=(0.34, 0.27, 0.19), fun=(0.46, 0.44, 0.39), brass=(0.5, 0.42, 0.24), bag=(0.3, 0.27, 0.22),
             glass=(0.16, 0.17, 0.17), plane=(0.35, 0.37, 0.32), plane2=(0.45, 0.45, 0.41), shell=(0.44, 0.38, 0.24), silver=(0.52, 0.51, 0.47), white=(0.52, 0.51, 0.46))
C_OLD["in"] = (0.5, 0.48, 0.41); C_OLD["buff"] = C_OLD["sup"]
Y = Warship(L, B, SH, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4, 9.3, 21], [15.0, 9.5, 6.8, 4.2, 0.0]), rise=(0.885, 1.0, 8.0), sheer=(5.5, 0.8), ent=(112, 98), entp=(1.1, 0.84), enty=(2.5, 17.0),
            run=(0.70, 2.1, 0.40, 0.42), runy=(4.0, 11.0), bilge=(4.4, 1.8), full=(1.8, 8.0), end=9.0, rows=[0, 1.6, 3.4, 5.2, 7.0, 8.8, 10.6, 12.4, 14.2, 16.0, 18.2, 20.8], plate=8.6)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(Y.deck_at(d)) - SH
up = lambda y, k=1.0: (lambda d: y + k * sh(d))
Y.top = lambda d: SH + sh(d) + 0.05
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.2)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.6)[:, None], C["boot"], C["hull"]))
UP, BAT, MID = up(SH), up(BA, 0.85), up(MI, 0.6)
RINGS = [(d, 0.0, RB - 0.1) for d, _ in BARB]
TIERS = ((78, 100, 10.0, 0), (100, 162, 13.4, 0), (162, 174, 8.5, 0), (81, 99, 7.4, 1), (103, 128, 6.8, 1), (150, 168, 6.0, 1), (84, 97, 5.6, 2), (153, 165, 4.0, 2), (87, 96, 4.6, 3))
YS = (SH, S1, S2, S3, S4)


def main_turret(el=0.0, rf=True, splay=None):
    return turret(C, [(3.4, 6.3), (5.3, 4.6), (5.85, 1.0), (5.6, -5.4), (4.3, -7.9)], [(3.1, 2.2, 5.6), (4.7, 2.9, 3.9), (5.1, 3.45, 0.8), (4.9, 3.5, -5.2), (3.9, 3.4, -7.6)], (-1.62, 1.62), 15.2, 0.19, 0.6, 1.55, el, rf=(2.35, -5.2, 6.4, 0.62) if rf else None, hoods=((3.9, 2.2), (-3.9, 2.2)), cup=(0.0, -3.2), splay=splay)


def sec_turret(el=0.05, rf=False):
    return turret(C, [(1.7, 3.0), (2.7, 2.0), (3.0, -0.4), (2.2, -3.8)], [(1.5, 1.7, 2.5), (2.3, 2.2, 1.4), (2.55, 2.4, -0.4), (1.9, 2.4, -3.6)], (-0.85, 0.85), 6.6, 0.075, 0.29, 1.15, el, rf=(1.75, -2.5, 3.6, 0.36) if rf else None, hoods=((0.0, 0.6),))


def hull(T, r, a, b):
    new = Y.NEW; P = []
    gash = [(70, 11, 1), (118, 15, 1), (160, 9, 1), (90, 13, -1), (140, 17, -1), (196, 7, -1)]; H = ((96, 12.6, 1, 1.0), (104, 11.4, 1, 0.7), (112, 13.6, 1, 0.9), (121, 12.0, 1, 1.4), (133, 11.0, 1, 0.8), (146, 13.0, 1, 1.0), (60, 14.4, 1, 0.8), (114, 12.4, -1, 1.5))
    def cut(p, s):
        d, y = dist(p), p[:, 1]; n = fbm(p, 0.4, 31, 3) - 0.5; o = [z * (1 + 0.8 * n) + 0.0 - np.hypot(d - q, y - e) for q, e, k, z in H if k == s] + [0.75 * (1 - ((d - q) / w) ** 2) + 1.4 * n - np.abs(y - 7.7 - 0.5 * np.sin(d * 0.21)) for q, w, k in gash if k == s]; return np.maximum.reduce(o)
    P += Y.hull(a, b, 0.1, 21, cut=None if new else cut, cell=3.4)
    bel = Y.belt(45, 207, 7.6, 12.35, 0.16) + Y.belt(45, 207, 12.45, 14.85, 0.1, 7.2); P += bel if new else [corrode(m, 0, 60 + i, cell=2.4, fine=0.9, cut=lambda p, m=m: cut(p, 1 if m.v[0, 0] > 0 else -1)) if len(m.f) > 300 else m for i, m in enumerate(bel)]
    P.append(Y.plating(0.6, b, UP, rings=RINGS, rot=0.04, seed=31, wounds=((133.0, 14.6, 3.0), (24.0, -3.6, 1.7), (61.5, 6.5, 1.5), (176.5, -9.5, 1.8), (213.0, 3.4, 2.4), (222.0, -5.5, 1.5))))
    for d, h in BARB:
        y0 = UP(d); P += Y.barbette(d, RB, y0, y0 + h, 4.6, open_=not new, seed=int(d), doors=((0.0, BAT(d) + 0.05, 2.0, 2.1), (math.pi, BAT(d) + 0.05, 2.0, 2.1), (P2, MID(d) + 0.05, 1.8, 2.1), (-P2, BAT(d) + 0.05, 1.8, 2.1), (math.pi, MID(d) + 0.05, 2.0, 2.1)))
    for y, u, v, e in ((up(13.6, 0.85), 11, 44, 2.3), (up(11.1, 0.6), 16, 43, 2.6), (up(13.4, 0.8), 209, 244, 2.3), (up(11.0, 0.8), 210, 240, 2.6)): Y.row(T, u, min(v, b - 1), y, e, sc=0.85, skip=lambda d, s: not new and d > 208)
    # forecastle: breakwater, cables, capstans, bitts, hatches; anchors in the hawse
    for s in (-1, 1):
        m = [refine(box(13.6, 1.3, 0.09, C["sup"]), 1.4).R(0, s * 0.42, 0).T(s * 6.0, UP(40.6) - 0.25, zd(40.6))] + [bar((s * 6.0 + e * math.cos(0.42), UP(41) + 1.0, zd(40.7) - s * e * math.sin(0.42) - 0.0), (s * 6.0 + e * math.cos(0.42), UP(41) - 0.1, zd(41.7) - s * e * math.sin(0.42)), 0.1, 0.1, C["grey"]) for e in np.linspace(-5.5, 5.5, 6)]; P += m
        T.put("anchor", 7.0, s * (W(7.0, 16.8) + 0.3), 14.6, 0.0, s=1.25); T.put("capstan", 20.5, s * 3.1, UP(20.5), 0.0, s=1.35); T.put("capstan", 27.5, s * 2.6, UP(27.5), 0.0, s=1.0); T.put("capstan", 226.0, s * 3.4, UP(226), 0.0, s=1.1)
        q = [(s * 3.1, UP(20) + 0.5, zd(19.6)), (s * 2.9, UP(14) + 0.12, zd(14)), (s * (W(8.4, 20) - 1.0), UP(8.6) + 0.14, zd(8.6))] if new or s > 0 else [(s * 3.1, UP(20) + 0.5, zd(20.5)), (s * 3.4, UP(22) + 0.12, zd(22)), (s * 3.6, UP(23.4) - 0.1, zd(23.6)), (s * 3.7, UP(24) - 2.6, zd(24.2))]; P.append(refine(tube(q, 0.17, C["black"], seg=7), 1.6))
        for d in (6.0, 13.5, 33.0, 50.0, 188.0, 212.0, 231.0): T.put("bitts", d, s * (W(d, UP(d)) - 1.3), UP(d), 0.0, s=1.1)
        for d, x in ((35.0, 4.6), (46.0, 8.2), (190.5, 8.5), (211.0, 6.0), (219.5, 2.2)): P += [refine(box(1.5, 0.55, 1.9, C["grey"]), 1.2).T(s * x, UP(d) - 0.03, zd(d)), box(1.6, 0.1, 2.0, C["black"]).T(s * x, UP(d) + 0.52, zd(d))]
        for a0, b0 in ((3, 44), (44, 100), (100, 176), (176, b - 3)): P += Y.rail(Y.edge(a0, b0, UP, s, 0.25, n=max(6, int((b0 - a0) / 5))), 36 + s + a0, 0.45, post=2.0)
    P += Y.bilge_keels(82, 172)
    for x, d, sd in ((0.0, 231.5, 1), (7.4, 220.0, 2), (-7.4, 220.0, 3)):
        y = 3.3; P += [F(tube([(x, y, zd(d + 1.2)), (x, y, zd(d - 9)), (x * 0.92, y + 0.5, zd(d - 22))], 0.42, C["low"], seg=10), 2.4), screw(2.35, 3, C["brass"]).T(x, y, zd(d)), F(box(0.3, 4.4, 1.3, C["low"]), 1.6).R(0, 0, -math.copysign(0.25, x) if x else 0).T(x * 0.93, y, zd(d - 1.9))]
    if new:
        for s in (-1, 1): P += [m.T(s * 2.8, 0, 0) for m in Y.rudder(239.5, 1.6, 8.2, 5.2, t=0.35)]
    return P


def tower(new):
    """The forward tower mast: a drum with its platforms, the admiral's bridge, the foretop."""
    P = []; g, s = C["grey"], C["sup"]; top = 35.4 if new else 28.0; z = zd(TOW); f = lambda p: p[:, 1] - 26.4 - 3.2 * (fbm(p, 0.3, 71, 3) - 0.45)
    P.append(Z(refine(cyl(2.7, 2.5, top - S2, s, seg=22, caps=False).T(0, S2, z), 1.6), 0.08, 70, cut=None if new else f, cell=1.8, fine=0.8))
    if not new: return P
    for y, q in ((28.4, 3.6), (31.0, 4.3), (35.4, 3.9)): P += [cyl(q, q, 0.16, s, seg=24).T(0, y, z)] + Y.rail([(q * math.sin(t), y + 0.14, z + q * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 17)], 1) + [bar((2.5 * math.sin(t), y - 1.5, z + 2.5 * math.cos(t)), (q * 0.95 * math.sin(t), y, z + q * 0.95 * math.cos(t)), 0.12, 0.08, g) for t in np.linspace(0, 2 * math.pi, 9)[:-1]]
    P += [refine(box(9.4, 2.3, 5.4, s), 1.6).T(0, S4 + 0.1, z + 0.6), rangefinder(C, 2.3, 2.3, 5.4, 0.45, (4.0, 2.0)).T(0, 35.5, z)] + [box(0.85, 0.75, 0.06, C["glass"]).T(x, S4 + 1.2, z + 3.31) for x in np.linspace(-4.1, 4.1, 9)] + [m.T(e * 3.4, 31.15, z) for e in (-1, 1) for m in (lamp(C, 0.6),)]
    P += Y.mast(TOW + 0.4, 37.5, 52.0, 0.3, tree=(8.0, 4.4)) + [tube([(e * 6.5, 29.4, z - 1.5), (e * 2.6, 29.6, z - 1.0)], 0.12, g, seg=6) for e in (-1, 1)]
    return P


def upper(T, r):
    new = Y.NEW; P = []; g, s = C["grey"], C["sup"]; win = (0.5, 0.5, 1.55, 2.6)
    Y.hits = None if new else np.vstack([shots(np.random.default_rng(527), 95, (79, 173), (15.6, 22.5), 14.5, (0.35, 1.9)), [(100.5, 9.2, 16.4, 1.5), (161.5, -10.2, 16.4, 1.6), (82.0, -9.0, 16.3, 1.4), (173.5, 5.0, 16.3, 1.4), (126, 13.4, 16.2, 1.6), (112, -13.4, 16.2, 1.5)]])
    st = lambda seed, h: (lambda p: p[:, 1] - S2 - h - 2.4 * np.clip(fbm(p, 0.22, seed, 3) - 0.42, 0, 1) * 3)
    for i, (a, b, x, k) in enumerate(TIERS):
        y0, y1 = YS[k], YS[k + 1]
        if not new and k == 3: continue
        q = Y.house(T, a, b, x, y0 - (0.0 if k else 0.04), y1, win, doors=tuple(np.arange(a + 3.0, b - 1.5, 9.5)), bdoors=(0.0,) if k else (-3.0, 3.0), rot=0.06, seed=60 + 7 * i, round_=True, fwin=(0.95, 0.8, 1.6, 1.4) if k >= 2 else win, front=not (k == 0 and a in (100,)) or True)
        P += [corrode(m, 0.12, 80 + i + j, cut=st(130 + i + j, 0.6), fine=1.0) for j, m in enumerate(q)] if not new and k == 2 else q
        hl = [] if new else [(FUN - 5.2, FUN + 5.2, 3.6)] if a == 103 else []
        if new or k < 2: P.append(Z(Y.floor(a - 0.35, b + 0.35, y1, lambda d, x=x: x + 0.35, hl, C["deck"] if k == 0 else C["iron"], step=2.8), 0.07, 90 + i, cell=2.2, fine=1.0)); P += Y.rail([(x + 0.2, y1, zd(a)), (x + 0.2, y1, zd(b))], 91 + i, 0.5, post=1.9) + Y.rail([(-x - 0.2, y1, zd(a)), (-x - 0.2, y1, zd(b))], 92 + i, 0.5, post=1.9)
        if k == 0: P += Y.beams(a + 1, b, y1, 2.4, 0.2, x=lambda d, x=x: x)
    if not new:
        for a, b, x in ((101, 161, 5.2), (79, 99, 4.2)):
            for e in (-1, 1): P.append(Y.partition(a, b, x, SH + (sh(a) if a < 90 else 0) * 0, S1 - SH, np.arange(a + 4, b, 7.0), e, 150 + a + e))
        for i in range(20): d = r.uniform(80, 100) if i % 3 else r.uniform(150, 168); P.append(corrode(refine(box(r.uniform(2, 5), 0.09, r.uniform(2, 5.5), s if i % 2 else C["iron"]), 1.1), 0.2, 700 + i, cell=1.5).R(r.normal(0, 0.16), r.uniform(-0.6, 0.6), r.normal(0, 0.2)).T(r.uniform(-5, 5), S2 + r.uniform(0.3, 1.1), zd(d)))
        P += Y.cables(r, 30, 80, 172, lambda d: 8, S1 - 0.1)
    # forward conning tower, after control post
    for d, y0, y1, rx, rz in ((CT, S1, 24.0, 4.0, 3.5), (AFT, S2, S3 + 0.4, 3.0, 2.7)):
        n = 22; P.append(refine(lathe([(1, 0), (1, y1 - y0 - 0.2), (0.93, y1 - y0), (0, y1 - y0 + 0.02)], C["sup"], seg=n), 1.4).S(rx, 1, rz).T(0, y0, zd(d))); P += [box(0.55, 0.22, 0.12, DARK).R(0, t, 0).T(rx * 1.0 * math.sin(t), y1 - 0.85, zd(d) + rz * 1.0 * math.cos(t)) for t in np.linspace(-1.9, 1.9, 11)]
        P.append(rangefinder(C, 2.1, 1.9, 3.6 if d == AFT else 4.6, 0.42, (3.6, 1.8) if new else None, broken=not new and d == CT).R(0, 0 if new else 0.5 if d == CT else -0.4, 0).T(0, y1, zd(d))) if new or d == CT else P.append(lathe([(1.9, 0), (1.6, 0.0), (1.6, -0.4)], g, seg=20).T(0, y1 + 0.42, zd(d)))
    P += tower(new) + [dome(C, 1.45).T(e * 4.6, S2, zd(98.0)) for e in (-1, 1)] + [dome(C, 1.45).T(0, S1, zd(171.2)), dome(C, 1.45).T(0, S1 + 3.9, zd(147.0))]
    # funnel
    if new:
        P += Y.funnel(FUN, S2, 3.4, 5.0, 13.3, 0.0, bands=((11.9, 13.3, C["silver"]),), pipe=True)
        P += [cyl(1, 1, 0.16, s, seg=26).S(5.6, 1, 6.6).T(0, 27.0, zd(FUN))] + Y.rail([(5.5 * math.sin(t), 27.1, zd(FUN) + 6.5 * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 17)], 1) + [lamp(C, 0.72).R(0, e * P2, 0).T(e * 4.7, 27.15, zd(FUN + k)) for e in (-1, 1) for k in (-2.6, 2.6)] + [bar((e * 3.2, 24.6, zd(FUN + k)), (e * 5.2, 27.0, zd(FUN + k)), 0.14, 0.09, g) for e in (-1, 1) for k in (-3, 0, 3)]
    else:
        P.append(corrode(refine(cyl(1, 1, 3.4, s, seg=30, caps=False).S(3.4, 1, 5.0), 1.4).T(0, S2 - 0.05, zd(FUN)), 0.12, 240, cell=1.4, fine=0.7, cut=lambda p: p[:, 1] - S2 - 1.0 - 3.0 * np.clip(fbm(p, 0.4, 241, 3) - 0.4, 0, 1) * 2.4)); P += [corrode(refine(cyl(1, 1, SH - MI + 5.2, C["low"], seg=26, caps=False).S(3.3, 1, 4.9), 2.0).T(0, MI, zd(FUN)), 0.06, 242, cell=2.2)]
    # hangars: one each side of the funnel, open aft to the catapult; the double one under the mainmast, open forward
    def hangar(a, b, x0, x1, y, h, open_a, seed):
        c = (x0 + x1) / 2; Q = [Z(wall((x0, zd(a)), (x0, zd(b)), y, y + h, [], s, 1.6), 0.07, seed), Z(wall((x1, zd(b)), (x1, zd(a)), y, y + h, [], s, 1.6), 0.07, seed + 1), Z(refine(box(x1 - x0 + 0.3, 0.09, b - a + 0.3, C["iron"]), 1.6).T(c, y + h, zd((a + b) / 2)), 0.14 if seed != 250 else 0.3, seed + 2, cell=1.6)]
        Q.append(Z(wall(*(((x1, zd(b)), (x0, zd(b))) if open_a else ((x0, zd(a)), (x1, zd(a)))), y, y + h, [], s, 1.6), 0.07, seed + 3)); d = a if open_a else b; Q += [box(0.2, h, 0.25, g).T(x, y, zd(d)) for x in (x0, x1)] + [box(x1 - x0, 0.25, 0.25, g).T(c, y + h - 0.25, zd(d))] + [box(x1 - x0, 0.2, 0.12, g).T(c, y + h - 0.2, zd(q)) for q in np.arange(a + 1.6, b, 2.4)]
        if new: Q += [refine(box((x1 - x0) / 5 - 0.03, h - 0.3, 0.1, s), 1.3).T(x0 + (x1 - x0) * (k + 0.5) / 5, y, zd(d) + 0.0) for k in range(5)]
        return Q
    P += hangar(107.5, 121.5, 7.4, 12.2, S1, 3.7, False, 250) + hangar(107.5, 121.5, -12.2, -7.4, S1, 3.7, False, 260) + hangar(140.0, 151.0, -6.4, 6.4, S1, 3.9, True, 270)
    m = catapult(C, 31.0).R(0, P2, 0)
    if not new: crumple(m, 0.55, 0.14, 17, sstep(4, 16, np.abs(m.v[:, 0])))
    P.append(m.T(0, S1, zd(CAT)))
    for e in (-1, 1):
        if new or e < 0: P.append(crane(C, 5.4, 12.5, 0.42 if new else -0.24).R(0, 0 if new else 0.25, 0).T(e * 9.2, S1, zd(127.0)))
        for d, x, y in LIGHT: P.append(mount(C, "twin37", 0.3 if new else r.uniform(-0.1, 0.9)).R(0, e * 0.7 if new else r.uniform(-1.5, 1.5), 0).T(e * x, y, zd(d)))
        for d, x in FLAK: P.append(mount(C, "twin105", 0.3 if new else r.uniform(-0.05, 0.85)).R(0, 0 if new else -e * r.uniform(0.5, 1.4), 0).T(e * x, S1 + 0.02, zd(d)))
        for d, x, yaw, rf in SEC: y = max(UP(d), SH); P += [refine(cyl(2.9, 2.9, 0.75, s, seg=24), 1.6).T(e * x, y - 0.05, zd(d)), sec_turret(0.05 if new else r.uniform(-0.04, 0.3), rf).R(0, yaw + (0 if new else r.uniform(-0.45, 0.45)), 0).T(e * x, y + 0.7, zd(d))]
        for d, x, y in ((89, 5.0, S3), (152, 4.6, S2), (104, 5.4, S2)): P.append(mount(C, "m20", 0.5).R(0, e * 0.8, 0).T(e * x, y, zd(d))) if new else None
        if new: [T.put("boat", d, e * 4.6, S2 + 0.55, 0.0, s=0.95) for d in (123.5,)] + [T.put("boat", d, e * 3.4, S1 + 4.4, 0.0, s=0.9) for d in (145.0,)]
    if new:
        P += Y.mast(MAST, S1 + 3.9, 44.0, 0.42, tree=(17.0, 5.2)) + [tube([(e * 3.4, S1 + 3.9, zd(MAST + 3)), (0, 34.0, zd(MAST))], 0.16, g, seg=6) for e in (-1, 1)] + [floatplane(C, 12.4, 11.0).R(0, P2, 0).T(5.0, S1 + 2.45, zd(CAT))] + [tube([(0, 43.5, zd(MAST)), (0, 46.0, zd((MAST + TOW) / 2)), (0, 51.0, zd(TOW))], 0.03, C["black"], seg=4)]
    else: P.append(Y._pole([(0, S1 + 3.8 + k * 0.6, zd(MAST)) for k in range(5)], np.linspace(0.44, 0.4, 5), C["sup"], 12))
    Y.hits = None
    return P


def inside(T, r):
    P = []; k, g, lo, n = C["black"], C["grey"], C["low"], C["in"]; fw = lambda d: W(d, BAT(d)) - 0.05
    unc = ((FUN - 5.2, FUN + 5.2, 3.3),)
    P.append(Y.plating(6, 240, BAT, holes=unc, rings=RINGS, rot=0.06, seed=121, col=C["iron"], wounds=((133, 13.0, 2.0), (104, 11, 1.6), (150, -9, 2.2), (60.5, 8.5, 1.5), (213, 3.0, 1.8)))); P.append(Y.plating(8, 239, MID, rings=RINGS, holes=unc, rot=0.05, seed=122, col=C["iron"], wounds=((131, 11, 2.2), (92, -10, 1.8), (170, 8, 2.0))))
    P.append(Y.plating(190, 239, PL, rings=RINGS, rot=0.08, seed=123, col=C["iron"])); P += Y.beams(4, 239, UP, 1.9, 0.26, holes=[(d - RB, d + RB, RB) for d, _ in BARB] + list(unc)) + Y.beams(7, 239, BAT, 2.2, 0.24, holes=[(d - RB, d + RB, RB) for d, _ in BARB] + list(unc)) + Y.beams(192, 239, MID, 2.4, 0.24, holes=[(DORA - RB, DORA + RB, RB)])
    P += S.frames(4, 238, lambda d: max(MID(d) - 2.2, float(Y.keel(d)) + 1.2), lambda d: UP(d) - 0.05, 1.7, k, 0.26)
    for i, d in enumerate((13.0, 27.0, 44.5, 63.5, 80.0, 95.0, 109.0, 124.5, 139.0, 154.0, 172.0, 191.8, 209.5, 224.0)):
        b, m = BAT(d), MID(d); q = W(d, b) * 0.62; w = r.uniform(0.7, 1.1); D = [(-w, w, b + 0.12, b + 2.15), (q - 0.6, q + 0.6, b + 0.12, b + 2.1), (-q - 0.6, -q + 0.6, b + 0.12, b + 2.1), (-0.9, 0.9, m + 0.12, m + 2.1)] if q > 4 else [(-w, w, b + 0.12, b + 2.15), (-0.7, 0.7, m + 0.12, m + 2.1)]
        P += Y.bulk(d, max(MI - 5.0, float(Y.keel(d)) + 0.6), UP(d) - 0.04, D, 130 + i, lo)
    for a, b in ((14, 26.6), (28, 44), (81, 94.6), (96, 108.6), (125, 138.6), (140, 153.6), (155, 171.6), (210, 223.6)):
        for s in (-1, 1): x = min(5.6, W(a, BA) - 3.0); y0 = BAT((a + b) / 2); P.append(Y.partition(a, b, x, y0, UP((a + b) / 2) - y0 + 0.1, np.arange(a + 2.4, b, 4.2), s, 160 + a + s))
        P += Y.mess(r, a, b, BAT, min(5.9, W(a, BA) - 2.7), 16.5) + Y.mess(r, a, b, MID, 2.0, 15.0, step=3.8, p=0.55)
    for d, x, *_ in SEC:                                                                     # the trunks of the 15 cm turrets
        for s in (-1, 1): P.append(corrode(refine(cyl(2.3, 2.2, SH - MI + 1, lo, seg=20, caps=False), 1.8).T(s * (x - 0.3), MI - 0.6, zd(d)), 0.08, 180 + int(d) + s, cell=2.0))
    P += Y.tubes(8, 236, UP, (4.2, -4.2, 6.6, -6.8, 9.5, -9.8)) + Y.tubes(20, 236, BAT, (3.4, -3.6, 8.0, -8.0)) + Y.cables(r, 90, 12, 234, lambda d: 0.8 * W(d, BA), lambda d: UP(d) - 0.25) + Y.cables(r, 50, 30, 234, lambda d: 0.7 * W(d, MI), lambda d: BAT(d) - 0.25)
    for d in np.arange(16, 232, 6.5): [T.put("lamp", d, s * 2.6, UP(d) - 0.32, 0.0) for s in (-1, 1) if r.random() < 0.6 and all(abs(d - q) > RB + 1 for q, _ in BARB) and not 110 < d < 123]
    for a, b, y in ((8, 48, BAT), (62, 66.5, BAT), (80, 109, BAT), (125, 176, BAT), (208, 236, BAT), (10, 48, MID), (80, 109, MID), (125, 176, MID), (192, 236, MID)): P.append(Y.drift(a, b, y, lambda d, y=y: W(d, float(y(d)) + 0.5) - 0.15, 240 + int(a), 0.3))
    for i in range(80): d = r.uniform(12, 232); y = (BAT, MID)[i % 2]; P.append(box(r.uniform(0.5, 2.4), 0.09, r.uniform(0.2, 0.8), (C["wood"], g, n)[r.integers(3)]).R(r.normal(0, 0.1), r.uniform(0, 6), r.normal(0, 0.12)).T(r.uniform(-0.75, 0.75) * W(d, y(d) + 0.4), y(d) + r.uniform(0.12, 0.3), zd(d))) if all(abs(d - q) > RB + 2 for q, _ in BARB) and not 109 < d < 124 else None
    for d, _ in BARB:                                                                         # in the open shafts: silt and what fell in
        P += [torn_plate(r.uniform(1.5, 3.5), r.uniform(1.2, 2.5), lo, 300 + int(d) + i, r.uniform(0.3, 1.0), 2).R(r.normal(0, 0.5), r.uniform(0, 6), r.normal(0, 0.5)).T(r.uniform(-3, 3), 7.6 + 0.03 * (118 - d) + r.uniform(0.2, 1.2), zd(d + r.uniform(-3, 3))) for i in range(5)] + [tube([(q, UP(d) + 0.4, zd(d) + e), (q * 0.9 + r.normal(0, 0.3), MI + 2, zd(d) + e), (q * 0.6, MI - r.uniform(0.5, 2), zd(d) + e * 0.7)], r.uniform(0.06, 0.16), k, seg=5) for q, e in ((4.6, 0.8), (-4.4, 1.6), (-4.5, -1.4))]
    return P + Y.web(r, BREAK, 1, 4.5, UP(BREAK), 34, 500) + Y.shaft(196, 214, 0.0, 3.2)


# ── On the seabed ────────────────────────────────────────────────────────────
SINK, TRIM = 7.4, 0.031
LAY = Lay(L, 0.012, 0.0, 118, 300, trim=-TRIM, warp=0.12); LAY.lift = -SINK
MUD = (0.55, 0.52, 0.45); TPOS = {"anton": (74.0, 32.0, 0.6), "bruno": (-78.0, -34.0, 2.1), "caesar": (48.0, -236.0, 4.0), "dora": (-44.0, -385.0, 5.2)}


def mud_h(X, Z_):
    """The mud ploughed up along the hull and the avalanche heaped over the bow."""
    d = L / 2 - Z_; hw = np.asarray(Y.half(np.clip(d, 0.5, L - 1), 12.0)); side = (1.6 + 3.2 * sstep(120, 10, d)) * np.exp(-((np.abs(X) - hw - 3.0) / 4.5) ** 2) * sstep(-6, 2, d) * sstep(BREAK + 6, BREAK - 4, d); front = 8.4 * np.exp(-(X / 15) ** 2) * np.exp(-((d + 7) / 11) ** 2)
    p = np.stack([X.ravel(), 0 * X.ravel(), Z_.ravel()], 1); return np.maximum(side, front) + (0.5 * fbm(p, 0.12, 5).reshape(X.shape) - 0.25) * sstep(0.3, 1.5, np.maximum(side, front)) - 0.6


Z0, Z1 = L / 2 - BREAK - 10, L / 2 - BREAK - 560


def track_h(X, Z_):
    """The scar she left sliding down the slope: its lower 550 m."""
    far = sstep(Z0, Z1, Z_); p = np.stack([X.ravel(), 0 * X.ravel(), Z_.ravel()], 1); pz = p * [0, 0, 1]; sh_ = X.shape; n = lambda f, s: fbm(pz, f, s).reshape(sh_); xc = X - (n(0.006, 3) - 0.5) * 50 * far; nn = np.where(xc < 0, n(0.02, 21), n(0.02, 22))
    wd = 21 + 10 * (np.where(xc < 0, n(0.008, 23), n(0.008, 24)) - 0.5) + 6 * far; h = (2.8 - 1.6 * far) * (0.25 + 1.1 * sstep(0.35, 0.7, nn)); rid = np.maximum(h * np.exp(-((np.abs(xc) - wd) / (4.5 + 3 * far + 3 * (nn - 0.5))) ** 2), sstep(0.6, 0.78, fbm(p, 0.035, 25).reshape(sh_)) * sstep(18, 10, np.abs(xc)))
    rid = rid * sstep(Z1 - 10, Z1 + 90, Z_) * sstep(Z0 + 12, Z0 - 6, Z_); return rid + (fbm(p, 0.09, 4).reshape(sh_) - 0.5) * sstep(0.3, 1.2, rid) - 0.6


def muds():
    out = []
    for m in (grid(-48, 48, L / 2 - BREAK - 14, L / 2 + 40, 40, 110, mud_h, MUD), grid(-75, 75, Z1, Z0 + 12, 44, 130, track_h, MUD)): m.f = m.f[m.v[m.f][:, :, 1].max(1) > 0.15]; out.append(m)
    return out


def fallen(r):
    """The four turrets upside down with what came out with them; Caesar without one of its guns, which lies by it."""
    out = {}
    for i, (n, (x, z, yaw)) in enumerate(TPOS.items()):
        m = merge([main_turret(rf=n != "anton", splay=(0.12, None) if n == "caesar" else (r.uniform(0, 0.2), r.uniform(0, 0.2))), stalk(C, 5.0, r.uniform(6.5, 9.0), 80 + i)]); crumple(m, 0.18, 0.3, 80 + i); m.R(0, 0, math.pi).R(r.uniform(-0.12, 0.12), yaw, r.uniform(-0.1, 0.1)).T(x, 2.3, z); out[n] = m
    x, z, _ = TPOS["caesar"]; from_ = turret; from warkit import rifle
    out["caesar"] = merge([out["caesar"], rifle(C, 17.0, 0.19, 0.6).R(0.02, 2.3, 0).T(x + 12, 0.25, z + 9)]); return out


def seabed(T, r):
    P = []; g, s, k = C["grey"], C["sup"], C["black"]
    m = merge([refine(cyl(2.6, 2.6, 7.5, s, seg=20, caps=False), 1.5), cyl(4.3, 4.3, 0.16, s, seg=22).T(0, 2.6, 0), cyl(3.9, 3.9, 0.16, s, seg=22).T(0, 7.4, 0), rangefinder(C, 2.3, 2.2, 5.4, 0.45).T(0, 7.5, 0), Y._pole([(0, 9.7 + q, 0) for q in np.linspace(0, 11, 5)], np.linspace(0.3, 0.16, 5), s, 9)]); crumple(m, 0.4, 0.3, 601); P.append(m.R(0, 0, P2 - 0.2).R(0, 0.7, 0).T(-50, 2.4, 58))       # the foretop
    m = keep(Y.funnel(L / 2, 0, 3.4, 5.0, 12.5, 0, bands=((11.0, 12.5, C["silver"]),), rot=0.2, seed=330, seg=30, pipe=False)).R(P2, 0, 0); m.v[:, 1] *= 0.42; crumple(m, 0.9, 0.22, 602); P.append(m.R(0, 1.9, 0).T(56, 1.3, -14))
    P.append(refine(tube([(-34, 0.4, -82), (-28, 0.9, -74), (-20, 0.35, -66)], 0.4, s, seg=10), 1.6)); P += [refine(tube([(-30.2, 0.5, -70.6), (-24.6, 0.5, -76.0)], 0.12, s, seg=6), 1.6)]
    P += [rangefinder(C, 2.1, 1.9, 4.2, 0.42).R(0.3, 0.9, 1.45).T(33, 1.7, -150), crane(C, 5.4, 12.5, 0.3).R(P2 * 0.92, 0.5, 0.2).T(36, 0.9, 14), dome(C).R(1.9, 0.4, 0).T(-44, 0.9, 12), lamp(C).R(1.3, 2, 0).T(-39, 0.6, 26), lamp(C).R(1.5, 4, 0).T(47, 0.6, 40), mount(C, "twin105").R(1.5, 1, 0).T(-60, 1.2, -96), mount(C, "twin37").R(1.4, 3, 0).T(41, 0.6, -62), mount(C, "twin37").R(2.6, 0, 0.3).T(-33, 0.9, 84)]
    P += Y.scraps(r, 46, 0, 236, (34, 12), 360, 0.3, (1.4, 5.0), ("sup", "hull", "iron"), 0.6) + Y.scraps(r, 46, 0, 236, (-34, 12), 460, 0.3, (1.4, 5.0), ("sup", "hull", "deck"), 0.6) + Y.scraps(r, 26, 240, 740, (0, 34), 560, 0.3, (1.2, 4.0), ("sup", "iron", "hull"), 0.6)
    for i in range(16): a = r.uniform(0, 6.28); x, z = r.choice([-1, 1]) * r.uniform(24, 60), r.uniform(-110, 120); P.append(refine(tube([(x, 0.2, z), (x + 2 * math.cos(a), r.uniform(0.2, 0.9), z + 2 * math.sin(a)), (x + 5 * math.cos(a + 0.3), 0.15, z + 5 * math.sin(a + 0.3))], r.uniform(0.08, 0.22), k, seg=6), 1.6))
    for i in range(7): x, z = r.choice([-1, 1]) * r.uniform(24, 46), r.uniform(-90, 110); P.append(refine(box(r.uniform(2.6, 4.5), 0.32, r.uniform(2.4, 5.0), C["iron"]), 1.6).R(r.normal(0, 0.12), r.uniform(0, 6), r.normal(0, 0.15)).T(x, 0.0, z))
    return P


OUT = ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole")


def wreck():
    Y.mode(False); r = np.random.default_rng(1941); T, Tg = Things(L, LAY, LAY.turn, OUT), Things(L, lambda v: v, _q(0.0, 0), OUT)
    cut = lambda P: parted(keep(P), L, [(BREAK, 1)], 1.6); h, u, i = cut(hull(T, r, 0.02, 241)), keep(upper(T, r)), cut(inside(T, r)); inside_of(T, L, 0, BREAK - 2); g = keep(seabed(Tg, r))
    for m in (h, u, i): m.v = LAY(m.v)
    for n, q in (("hull", h), ("upper", u), ("inside", i), ("sand", g)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return h, u, i, g, fallen(r), muds(), (T, Tg)


# ── In May 1941 ──────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1940); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L - 0.02); n = 2; P = Y.waterline(Y.waterline(P[:n], WL - 0.2), WL + 0.6) + P[n:] + upper(T, r)
    for d, h in BARB: P.append(main_turret(0.02).R(0, 0 if d < 120 else math.pi, 0).T(0, UP(d) + h, zd(d)))
    P += [tube([(0, UP(1.6), zd(1.6)), (0, UP(1.6) + 5.5, zd(1.2))], 0.06, C["grey"], seg=5), tube([(0, UP(248), zd(248)), (0, UP(248) + 7, zd(249.4))], 0.07, C["grey"], seg=5)]
    P += steel_doors(T, C); m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
