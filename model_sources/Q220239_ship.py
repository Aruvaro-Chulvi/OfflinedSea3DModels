"""
HMS Hood: whole (mode(True)) as she sailed in May 1941, or in the pieces of her wreck. Used by Q220239_hood.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Hull and upperworks after photographs and published general plans, not drawings. The wreck after the published accounts of the expeditions of 2001 and 2013: the middle upside down in its
impact crater, its starboard side missing down to the inner wall of the fuel tanks, plates curling outward; the bow on its port side; the stern rising at an angle from
the seabed, the rudder locked 20 degrees to port; the conning tower upside down far off; two debris fields. Every place, heading and size is approximate and the inside is a
reconstruction. A war grave: nothing of her crew is shown.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, grid, fbm, sstep, crumple
from wreckkit import torn_plate, bent_frame, refine
from yardkit import keep, screw
from warkit import thin, Warship, Site, steel_doors, turret, stalk, mount, rangefinder, lamp, shell, P2, DARK

L, B, WL, SH = 262.3, 30.4, 9.8, 17.6
TA, TB, TX, TY, RB = 52.0, 70.0, 196.0, 214.0, 4.75; BARB = ((TA, 1.2), (TB, 4.6), (TX, 5.2), (TY, 1.5)); STEP = 181.0
A1, A2, A3, A4 = 20.4, 23.0, 25.6, 28.2
CT, FORE, F1, F2, MAIN, AFT = 83.0, 95.0, 113.0, 133.5, 150.0, 160.0
C_NEW = dict(hull=(0.42, 0.45, 0.47), low=(0.36, 0.13, 0.1), boot=(0.12, 0.12, 0.13), deck=(0.6, 0.5, 0.35), iron=(0.34, 0.36, 0.37), sup=(0.45, 0.48, 0.5), black=(0.08, 0.08, 0.09), grey=(0.37, 0.39, 0.41), wood=(0.45, 0.32, 0.19), fun=(0.45, 0.48, 0.5), brass=(0.62, 0.48, 0.2),
             bag=(0.2, 0.2, 0.21), glass=(0.1, 0.12, 0.14), plane=(0.3, 0.33, 0.3), plane2=(0.5, 0.52, 0.5), shell=(0.5, 0.45, 0.25), white=(0.85, 0.85, 0.82))
C_NEW["in"] = (0.8, 0.8, 0.76); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.4, 0.38, 0.33), low=(0.4, 0.3, 0.23), boot=(0.27, 0.24, 0.21), deck=(0.43, 0.37, 0.28), iron=(0.37, 0.34, 0.3), sup=(0.46, 0.45, 0.4), black=(0.3, 0.25, 0.2), grey=(0.41, 0.38, 0.33), wood=(0.34, 0.27, 0.19), fun=(0.43, 0.41, 0.36), brass=(0.5, 0.42, 0.24),
             bag=(0.3, 0.27, 0.22), glass=(0.16, 0.17, 0.17), plane=(0.35, 0.37, 0.32), plane2=(0.45, 0.45, 0.41), shell=(0.44, 0.38, 0.24), white=(0.52, 0.51, 0.46))
C_OLD["in"] = (0.5, 0.48, 0.41); C_OLD["buff"] = C_OLD["sup"]
Y = Warship(L, B, SH, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.2, 3.5, 9.8, 21], [13.0, 8.0, 5.6, 3.4, 0.0]), rise=(0.87, 1.0, 8.6), sheer=(2.6, 0.5), ent=(122, 104), entp=(1.15, 0.88), enty=(2.5, 18.0),
            run=(0.68, 2.1, 0.42, 0.42), runy=(4.0, 11.5), bilge=(3.6, 1.8), full=(1.8, 8.0), end=9.0, rows=[0, 1.6, 3.4, 5.2, 7.0, 8.8, 10.6, 12.6, 14.6, 16.4, 18.6, 21.0], plate=8.4)
_deck = type(Y).deck_at
Y.deck_at = lambda d: _deck(Y, d) - 2.6 * sstep(STEP - 0.45, STEP - 0.4, np.asarray(d, float)); Y.deck = Y.deck_at
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(_deck(Y, d)) - SH
up = lambda y, k=1.0: (lambda d: y + k * sh(d))
UP = lambda d: float(Y.deck_at(d)); Y.top = lambda d: UP(d) + 0.05
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.3)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.5)[:, None], C["boot"], C["hull"]))
UD, MD_, LD, PF = up(14.95, 0.9), up(12.3, 0.6), up(9.7, 0.3), lambda d: 6.9
SPEC = dict(top=UP, bottom=1.4, decks=[(UD, 5, 180.6), (MD_, 7, 252), (LD, 10, 248), (PF, 14, 104), (PF, 178, 240), (1.4, 20, 226)], rings=[(d, 0.0, RB - 0.4) for d, _ in BARB],
            bulks=[(d, 0.6, UP, [UD, MD_, LD, PF, 1.4]) for d in (12, 24, 36, 45, 61, 80, 92, 104)] + [(d, 0.6, UP, [UD, MD_, LD, 1.4]) for d in (116, 128, 140, 152, 165, 178)] + [(d, 0.6, UP, [MD_, LD, PF, 1.4]) for d in (188, 205, 222, 238)],
            longs=[(60, 206, 12.2, 1.5, 12.2), (80, 104, 6.0, 1.5, 9.6), (140, 178, 0, 1.5, 9.6)],
            cabins=[(37, 45, 3.2, UD), (81, 178, 5.4, UD), (13, 44, 2.6, MD_), (81, 178, 6.0, MD_), (223, 237, 3.4, MD_), (189, 191, 4.0, MD_)], mess=[(12, 44, UD, 2.6, 13), (62, 178, UD, 5.8, 14.4), (62, 178, MD_, 6.4, 12), (223, 245, MD_, 3.8, 11)],
            boilers=[(d, x, 4.6, 5.8, 5.0) for d in (107, 112.6, 119, 124.6, 131, 136.6) for x in (-8.4, -2.8, 2.8, 8.4)], turbines=[(146, x, 5.4, 5.2, 9.0) for x in (-5.8, 5.8)] + [(158.5, x, 5.4, 5.2, 9.0) for x in (-5.8, 5.8)],
            rounds=[(d, s * 8.0, y, 5, 6, 0.381, 1.5) for d in (52, 70, 196, 214) for s in (-1, 1) for y in (PF,)], shafts=[(163, 205, s * 8.5, 3.0) for s in (-1, 1)] + [(166, 224, s * 3.4, 2.9) for s in (-1, 1)])


def main_turret(el=0.0, rf=True, splay=None, ups=False):
    m = turret(C, [(3.5, 5.6), (4.5, 4.2), (4.95, -0.6), (4.5, -6.8), (3.2, -8.4)], [(3.4, 2.7, 5.3), (4.3, 2.95, 4.0), (4.7, 3.1, -0.6), (4.3, 3.1, -6.6), (3.0, 3.1, -8.1)], (-1.22, 1.22), 16.0, 0.19, 0.62, 1.55, el, rf=(2.1, -6.2, 4.8, 0.55) if rf else None, hoods=((2.6, 3.0), (-2.6, 3.0), (0.0, 3.4)), cup=(0.0, -4.4), splay=splay)
    return merge([m, launcher().T(0, 3.05, -1.0)]) if ups else m


def launcher():
    """An "unrotated projectile" rocket mount: twenty tubes in a box behind a splinter screen."""
    g, s = C["grey"], C["sup"]; return merge([cyl(1.5, 1.5, 0.12, g, seg=14), box(1.2, 0.8, 0.8, g).T(0, 0.1, -0.3)] + [refine(cyl(0.11, 0.11, 1.7, s, seg=6), 2).R(P2 - 0.6, 0, 0).T(-1.0 + 0.5 * i, 0.9 + 0.32 * j, -0.6) for i in range(5) for j in range(4)])


def quad(): return keep([lathe([(0.6, 0), (0.6, 0.1), (0.25, 0.25), (0.22, 0.8)], C["grey"], seg=10), box(1.0, 0.6, 0.6, C["grey"]).T(0, 0.75, -0.1), box(1.3, 0.6, 0.05, C["sup"]).T(0, 0.8, 0.35)] + [tube([(0.2 * e, 0.95 + 0.2 * j, 0.1), (0.2 * e, 1.2 + 0.2 * j, 1.35)], 0.035, C["black"], seg=5) for e in (-1, 1) for j in range(2)])


def bulge(a, b):
    """The anti-torpedo bulge between the end barbettes."""
    P = []; T_ = np.linspace(a, b, max(4, int((b - a) / 5) + 1)); Q = np.linspace(0, math.pi, 7)
    for s in (-1, 1):
        v = []
        for d in T_:
            k = min(1.0, max(0.0, min((d - 50) / 14, (214 - d) / 14))) ** 0.6
            for q in Q: y = 5.6 - 4.4 * math.cos(q); v.append((s * (W(d, y) + 0.03 + 1.25 * k * math.sin(q)), y, zd(d)))
        n = len(Q); f = []
        for i in range(len(T_) - 1):
            for j in range(n - 1): k0, k1, k2, k3 = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1; f += [(k0, k2, k1), (k1, k2, k3)] if s > 0 else [(k0, k1, k2), (k1, k3, k2)]
        P.append(Mesh(v, f, C["low"]))
    return P


def hull(T, r, a, b, anchors=(-1, 1), screws=((-1, 1), (-1, 1)), cut=None, helm=0.0, sides=(-1, 1)):
    new = Y.NEW; P = Y.hull(a, b, 0.12, 21, cut=cut, cell=3.4); i = lambda d, m=0.0: a + m < d < b - m
    for y0, y1, th, j, u, v in ((7.4, 10.4, 0.2, 5.6, 48, 208), (10.45, 12.5, 0.15, 6.4, 48, 206), (12.55, 14.9, 0.1, 7.0, 48, 178)):
        if a < v - 6 and b > u + 6:
            for m in Y.belt(max(u, a), min(v, b), y0, y1, th, j):
                s = 1 if m.v[0, 0] > 0 else -1; P.append(corrode(m, 0.03, 60, cell=2.8, fine=1.0, cut=lambda p, s=s: cut(p, s)) if cut and len(m.f) > 200 else m) if s in sides or not cut else None
    if a < 200 and b > 60:
        for m, s in zip(bulge(max(50, a), min(214, b)), (-1, 1)): P.append(corrode(refine(m, 3.4), 0.05, 66 + s, cell=3.2, fine=1.2, cut=lambda p, s=s: cut(p, s)) if cut else m)
    rings = [(d, 0.0, RB - 0.1) for d, _ in BARB]
    for u, v, f in ((0.6, STEP - 0.4, up(SH)), (STEP - 0.4, L - 0.5, UP)):
        u, v = max(u, a), min(v, b)
        if v - u > 3: P.append(Y.plating(u, v, f, rings=rings, rot=0.06, seed=31, col=C["deck"])); P += Y.beams(u + 1, v - 1, f, 2.0, 0.28, holes=[(d - RB, d + RB, RB) for d, _ in BARB], n=3) if not new else []
    if i(STEP, 2): P.append(Z(S.cross(STEP - 0.4, SH - 2.6, SH, [], C["sup"]), 0.05, 33))
    for d, h in BARB:
        if i(d, -3): P += Y.barbette(d, RB, UP(d), UP(d) + h, 1.6, open_=not new, seed=int(d), seg=40, doors=[(t, y(d) + 0.05, 2.0, 2.1) for y in (UD, MD_, LD, PF) for t in (0.0, math.pi, P2)])
    for y, u, v, e in ((up(16.3), 8, 60, 2.6), (up(13.6, 0.8), 10, 60, 2.6), (up(16.3), 60, 178, 3.2), (up(11.2, 0.6), 14, 46, 2.8), (lambda d: 13.6, 184, 252, 2.7), (lambda d: 11.2, 208, 246, 2.8)): Y.row(T, max(u, a + 1), min(v, b - 1), y, e, sc=0.85, skip=(lambda d, s: cut(np.array([[s * W(d, 15), 15.0, zd(d)]]), s)[0] > -1.4) if cut else None)
    for s in (-1, 1):
        if i(9, 1):
            for d in ((12.0, 18.5) if s < 0 else (12.0,)): T.put("anchor", d, s * (W(d, 15.4) + 0.3), 13.6, 0.0, s=1.3) if s in anchors else None
            for d, x, z in ((25.0, 2.6, 1.35), (31.5, 0.0, 1.2)): T.put("capstan", d, s * x, UP(d), 0.0, s=z) if x or s > 0 else None
            P.append(refine(tube([(s * 2.6, UP(24) + 0.5, zd(24)), (s * 3.2, UP(18) + 0.14, zd(18)), (s * (W(12.6, 19) - 0.8), UP(12.6) + 0.14, zd(12.6))], 0.18, C["black"], seg=7), 1.6))
        if i(41, 3): P += [refine(box(11.5, 1.2, 0.1, C["sup"]), 1.5).R(0, s * 0.45, 0).T(s * 5.0, UP(41) - 0.2, zd(41) - 2.0)] + [bar((s * 5.0 + e, UP(41) + 0.8, zd(43) - s * e * 0.483), (s * 5.0 + e, UP(41) - 0.15, zd(44) - s * e * 0.483), 0.1, 0.1, C["grey"]) for e in np.linspace(-4.6, 4.6, 5)]
        for d in (8.0, 16.0, 36.0, 60.0, 188.0, 206.0, 228.0, 246.0): T.put("bitts", d, s * (W(d, UP(d) - 0.2) - 1.4), UP(d), 0.0, s=1.1) if i(d, 1) else None
        for d, x in ((36.0, 3.6), (44.5, 6.0), (62.0, 7.0), (186.0, 5.0), (205.0, 6.5), (226.0, 3.0), (236.0, 2.4)): P += [refine(box(1.5, 0.55, 1.9, C["grey"]), 1.2).T(s * x, UP(d) - 0.03, zd(d)), box(1.6, 0.1, 2.0, C["black"]).T(s * x, UP(d) + 0.52, zd(d))] if i(d, 2) else []
        for a0, b0 in ((3, 50), (50, 112), (112, 180), (183, 257)):
            u, v = max(a0, a + 0.5), min(b0, b - 1)
            if v - u > 6: P += Y.rail(Y.edge(u, v, UP, s, 0.25, n=max(5, int((v - u) / 5))), 36 + s + a0, 0.5, post=2.1)
    if a < 170 and b > 100 and b - a > 60: P += Y.bilge_keels(max(90, a + 1), min(180, b - 1))
    if b > 250:
        P += Y.twin(228.0, 8.5, 3.5, 2.25, 3, sides=screws[0]) if a < 226 else []; P += Y.twin(240.5, 3.4, 3.1, 2.25, 3, sides=screws[1]); m = keep(Y.rudder(251.0, 1.2, 8.4, 6.4, t=0.4)); z = m.v[:, 2].max(); P.append(m.T(0, 0, -z).R(0, helm, 0).T(0, 0, z))
        P += [bar((0, UP(258), zd(259)), (0, UP(258) + 7, zd(261.6)), 0.1, 0.1, C["grey"])] if new else []
    return P


def con_tower(new=True):
    """The armoured conning tower with its turning hood, foot at y = 0."""
    s = C["sup"]; q = lambda k, y: [(2.2 * k, y, 3.7 * k), (3.7 * k, y, 2.0 * k), (3.9 * k, y, -1.8 * k), (2.4 * k, y, -4.0 * k)]
    P = [shell([(x, z) for x, _, z in q(1.0, 0)], q(1.0, 8.4), 0.0, s), shell([(x, z) for x, _, z in q(1.12, 0)], q(1.1, 2.3), 0.0, s).T(0, 6.4, 0)] + [box(0.7, 0.2, 0.1, DARK).R(0, t, 0).T(4.0 * math.sin(t), 7.9, 3.9 * math.cos(t)) for t in np.linspace(-1.2, 1.2, 7)]
    return keep(P + [rangefinder(C, 2.6, 2.2, 4.6, 0.52).T(0, 8.7, 0), cyl(1.1, 1.0, 1.4, s, seg=14).T(0, 10.8, 0)])


def spotting_top(new=True):
    """The control top on the foremast: foot of its floor at y = 0."""
    s, g = C["sup"], C["grey"]; q = lambda k, y: [(1.6 * k, y, 3.6 * k), (3.3 * k, y, 2.2 * k), (3.3 * k, y, -2.2 * k), (1.6 * k, y, -3.4 * k)]
    return keep([shell([(x, z) for x, _, z in q(0.72, 0)], q(1.25, 1.9), 0.0, s), shell([(x, z) for x, _, z in q(1.25, 0)], q(1.25, 1.1), 0.0, s).T(0, 1.9, 0), shell([(x, z) for x, _, z in q(0.85, 0)], q(0.8, 2.3), 0.0, s).T(0, 3.0, 0), rangefinder(C, 1.7, 1.6, 2.6, 0.36).T(0, 5.3, 0)] + [box(0.9, 0.7, 0.06, C["glass"]).R(0, t, 0).T(2.75 * math.sin(t) * 1.02, 4.0, 3.1 * math.cos(t)) for t in (-0.4, 0, 0.4)])


def upper(T, r):
    P = []; g, s = C["grey"], C["sup"]; w = (0.5, 0.5, 1.6, 2.9)
    for i, (a, b, x, y0, y1) in enumerate(((76, 174, 10.8, SH, A1), (79, 103, 7.8, A1, A2), (104, 122, 6.6, A1, A2), (126, 142, 6.0, A1, A2), (154, 170, 5.6, A1, A2), (87, 102, 6.4, A2, A3), (156, 165, 3.8, A2, A3), (88, 101, 5.6, A3, A4), (89, 99, 4.8, A4, 30.8))):
        P += Y.house(T, a, b, x, y0 - 0.04, y1, w, doors=tuple(np.arange(a + 3.5, b - 2, 11.0)), bdoors=(0.0,), rot=0, seed=60 + i, round_=True, fwin=(0.95, 0.8, 1.6, 1.4) if y0 >= A3 else w) + [Y.floor(a - 0.4, b + 0.4, y1, lambda d, x=x: x + 0.4, (), C["deck"] if i == 0 else C["iron"], step=3.0)]
        for e in (-1, 1): P += Y.rail([(e * (x + 0.25), y1, zd(a)), (e * (x + 0.25), y1, zd(b))], 91 + i + e, post=2.4)
    P += [con_tower().T(0, A1 - 0.05, zd(CT)), spotting_top().T(0, 42.6, zd(FORE + 0.8)), refine(box(12.4, 0.16, 5.0, g), 2).T(0, 30.8, zd(FORE)), refine(shell([(1.8, 2.4), (2.4, 0), (1.8, -2.2)], [(1.6, 3.0, 2.2), (2.2, 3.0, 0), (1.6, 3.0, -2.0)], 0.0, s), 2).T(0, 37.4, zd(FORE)), refine(shell([(2.2, 3.0), (3.0, 0), (2.2, -2.6)], [(2.2, 2.6, 3.0), (3.0, 2.6, 0), (2.2, 2.6, -2.6)], 0.0, s), 2).T(0, 33.4, zd(FORE))]
    P += [tube([(0, 23.0, zd(FORE)), (0, 36.0, zd(FORE)), (0, 43.0, zd(FORE + 0.4))], 0.62, s, seg=12)] + [tube([(e * 4.4, 23.0, zd(FORE + 8.0)), (0, 41.8, zd(FORE + 1.0))], 0.42, s, seg=9) for e in (-1, 1)] + [tube([(0, 49.0, zd(FORE + 1.6)), (0, 60.0, zd(FORE + 2.4))], 0.16, s, seg=7), tube([(-6.0, 52.0, zd(FORE + 1.9)), (6.0, 52.0, zd(FORE + 1.9))], 0.09, g, seg=5)]
    P += Y.funnel(F1, A1, 3.1, 4.3, 14.6, 0.0) + Y.funnel(F2, A1, 3.1, 4.3, 14.6, 0.0) + [cyl(1, 1, 0.2, C["black"], seg=26).S(3.25, 1, 4.45).T(0, A1 + 14.35, zd(d)) for d in (F1, F2)]
    P += Y.mast(MAIN, A1, 58.0, 0.55, tree=(20.0, 6.0)) + [tube([(e * 4.2, A1, zd(MAIN + 7)), (0, 40.0, zd(MAIN + 0.4))], 0.4, s, seg=9) for e in (-1, 1)] + [refine(shell([(1.6, 1.8), (2.2, 0), (1.6, -1.8)], [(1.6, 2.4, 1.8), (2.2, 2.4, 0), (1.6, 2.4, -1.8)], 0.0, s), 2).T(0, 39.4, zd(MAIN)), rangefinder(C, 2.3, 2.0, 4.6, 0.45).T(0, A3, zd(AFT))]
    P += [refine(tube([(0, 30.4, zd(MAIN - 1)), (0, 25.5, zd(MAIN - 20))], 0.26, s, seg=8), 3), tube([(0, 57.6, zd(MAIN)), (0, 59.0, zd((MAIN + FORE) / 2)), (0, 59.4, zd(FORE + 2.4))], 0.03, C["black"], seg=4), tube([(0, 30.3, zd(MAIN - 1)), (0, 25.6, zd(MAIN - 20))], 0.03, C["black"], seg=4)]
    t, q = mount(C, "twin4", 0.4), mount(C, "pompom", 0.4)
    for e in (-1, 1):
        for d, x in ((119.0, 12.0), (139.0, 12.0), (157.0, 11.6)): P += [refine(cyl(2.3, 2.3, A1 - SH + 0.02, s, seg=18), 2).T(e * x, SH - 0.02, zd(d)), t.copy().R(0, e * P2 * 0.8, 0).T(e * x, A1, zd(d))]
        P += [refine(cyl(2.4, 2.4, 1.4, s, seg=18), 2).T(e * 8.0, A1 - 0.02, zd(109.0)), q.copy().R(0, e * 0.9, 0).T(e * 8.0, A1 + 1.36, zd(109.0))] + [launcher().R(0, e * P2, 0).T(e * 8.6, A1, zd(d)) for d in (103.0, 146.0)] + [quad().R(0, e * 0.9, 0).T(e * x, y, zd(d)) for d, x, y in ((86.0, 6.6, A2), (168.0, 4.2, A2))]
        P += [lamp(C, 0.8).R(0, e * P2, 0).T(e * 2.6, A1 + 9.6, zd(123.2 + k)) for k in (-1.4, 1.4)] + [refine(box(0.7, 2.2, 0.7, g), 2).T(e * 9.0, SH, zd(d)) for d in (76, 176)]
        for d, x, y in ((124.0, 8.4, A1 + 0.5), (131.0, 8.8, A1 + 0.5), (128.0, 4.2, A2 + 0.5), (138.0, 4.0, A2 + 0.5), (149.0, 7.8, A1 + 0.5)): T.put("boat", d, e * x, y, 0.0, s=1.0)
        for d in (163.5, 167.5): P += [box(0.06, 1.5, 1.4, C["black"]).T(e * (W(d, 14) + 0.02), 13.0, zd(d))]                                # the ports of the torpedo tubes
    P += [refine(box(7.4, 0.18, 6.6, g), 2).T(0, A1 + 9.4, zd(123.2)), refine(cyl(1.4, 1.2, 9.5, s, seg=14), 2).T(0, A1, zd(123.2)), refine(cyl(2.4, 2.4, 1.2, s, seg=18), 2).T(0, A2 - 0.02, zd(153.0)), t.copy().R(0, math.pi, 0).T(0, A1, zd(172.0)), q.copy().R(0, math.pi, 0).T(0, A2, zd(168.0))]
    for (d, h), yaw in zip(BARB, (0, 0, math.pi, math.pi)): P.append(main_turret(0.03, d not in (TA, TY) or True, ups=d == TB).R(0, yaw, 0).T(0, UP(d) + h, zd(d)))
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole")
G_ = Site(0.0); BOW, M0, M1, STERN = 44.0, 47.0, 178.0, 233.0
BOWL = G_.lay(L, math.radians(82), 24.0, 70, 330, 520, 500, trim=0.03, warp=0.2)
MIDL = G_.lay(L, math.pi + 0.07, 113.0, 200, 0, 0, 520, trim=0.012, warp=0.22)
STL = G_.lay(L, 0.16, 246.0, 250, 420, 430, 540, trim=-0.62, warp=0.2)
LAY = MIDL


def bow_cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.3, 41, 3) - 0.5; return 2.2 * n - 1.0 - np.abs(y - 11.5) * 0.5 - 2 * sstep(20, 12, d) if s < 0 else 4.0 * n - 1.6


def mid_cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.2, 43, 3) - 0.5
    return np.minimum((y - 3.4) * 0.8, 0.5 * np.minimum(d - 60, 168 - d)) + 6.0 * n if s < 0 else 3.0 * n - 1.35 + 1.2 * sstep(66, 50, d)


def stern_cut(p, s): return 3.0 * (fbm(p, 0.3, 47, 3) - 0.5) - 1.2


def lost(p):
    """What went with the starboard side of the middle: all outside the inner wall of the tanks."""
    return (p[:, 0] < -12.1) & (mid_cut(p * [1, 1, 1], -1) > 0.4)


def curls(r):
    """The plates curling outward along the edge of what is missing."""
    P = []
    for i, d in enumerate(np.arange(62, 167, 4.2)):
        h = r.uniform(2.5, 6.0); m = refine(torn_plate(r.uniform(3.2, 5.6), h, C["low"], 900 + i, r.uniform(0.9, 1.6), 3), 1.5); y = 3.0 + r.uniform(-0.6, 1.0); P.append(m.R(P2 - r.uniform(0.3, 1.1), 0, 0).R(0, -P2, 0).T(-W(d, y) - 0.4 - h * 0.25, y + 0.6, zd(d)))
        if i % 2: P.append(bent_frame(r.uniform(4, 8), r.uniform(-1.5, 1.5), C["black"], 960 + i, 0.3).R(r.normal(0, 0.5), r.uniform(0, 6), r.normal(0, 0.5)).T(-W(d, 5) + 0.3, r.uniform(3, 9), zd(d)))
    return P


def muds():
    f = lambda X, Q: 3.0 * np.exp(-((np.hypot(X, Q) - 84) / 17) ** 2) * (0.7 + 0.6 * fbm(np.stack([X.ravel(), 0 * X.ravel(), Q.ravel()], 1), 0.04, 5).reshape(X.shape)) - 0.6
    m = grid(-122, 122, -122, 122, 64, 64, f, (0.55, 0.52, 0.45)); m.f = m.f[m.v[m.f][:, :, 1].max(1) > 0.12]; return [m]


def fallen(seed, el, depth, sink):
    m = merge([main_turret(splay=el), stalk(C, 4.4, depth, seed)]); crumple(m, 0.25, 0.16, seed); return m.R(0, 0, math.pi).R(0.06, 0, -0.08).T(0, 3.1 - sink, 0)


def wreck():
    Y.mode(False); SPEC["slim"] = 0.06; r = np.random.default_rng(1941); T = [Things(L, l, l.turn, OUT) for l in (BOWL, MIDL, STL)]; out = []
    for n, l, t, (a, b, lie, cut, ends), k, sink in (("bow", BOWL, T[0], (0.0, BOW, 2, bow_cut, [(BOW, 1)]), {}, 3.4), ("midships", MIDL, T[1], (M0, M1, 1, mid_cut, [(M0, -1), (M1, 1)]), dict(gone=lost, sides=(1,)), 3.6), ("stern", STL, T[2], (STERN, L, 0, stern_cut, [(STERN, -1)]), dict(helm=math.radians(20)), 4.0)):
        h, i = Y.section(t, r, hull, SPEC, a, b, lie, cut, ends, **k)
        if n == "midships": i = merge([i, keep(curls(r))])
        l.rest(h.v, sink, 0.5); h.v, i.v = l(h.v), l(i.v); out += [(n + "_section", h), (n + "_inside", i)]
    print("lift", [round(float(l.lift), 2) for l in (BOWL, MIDL, STL)])
    ct = con_tower(False); crumple(ct, 0.3, 0.3, 33); top = spotting_top(False); crumple(top, 0.6, 0.4, 34); f = [keep(Y.funnel(L / 2, 0, 3.1, 4.3, 11.0 + i, 0, rot=0.3, seed=330 + i, pipe=False)) for i in (0, 1)]
    for i, m in enumerate(f): m.v[:, 0] *= 0.5; crumple(m, 0.8, 0.2, 811 + i)
    big = [G_.put(ct.R(0, 0, math.pi).R(0.2, 0, 0.1).T(0, 9.6, 0), -260, 340, 30), G_.put(top.R(0, 0, 1.3).T(0, 2.4, 0), -215, 300, 120), G_.put(f[0].R(P2 - 0.1, 0, 0).T(0, 1.8, 0), -200, 260, 40), G_.put(f[1].R(P2 - 0.1, 0, 0).T(0, 1.8, 0), -285, 385, 160), G_.put(rangefinder(C, 2.3, 2.0, 4.6, 0.45).R(0.3, 0, 0.5).T(0, 0.9, 0), 350, 440, 60),
           G_.put(Y._pole([(0, 0.5, q) for q in np.linspace(0, 24, 7)], np.linspace(0.6, 0.3, 7), C["sup"], 9), -170, 330, 70), G_.put(screw(2.25, 3, C["brass"]).R(1.2, 0, 0).T(0, 1.2, 0), 395, 445, 40), G_.put(screw(2.25, 3, C["brass"]).R(0.7, 0, 0.3).T(0, 1.5, 0), 452, 472, 200)]
    big += [G_.put(Y.mound(r, q, 700 + 60 * i, [], "twin4", "pompom", (4.6, 5.8, 5.0), 36), e, n, 0) for i, (e, n, q) in enumerate(((385, 480, 14), (445, 400, 11), (-240, 325, 12)))]
    spot = lambda: next((e, n) for e, n in iter(lambda: spot_(), None) if np.hypot(e, n) > 30); from Q215010_ship import cloud
    spot_ = cloud(r, [(3, 370, 460, 60, 45), (2, -240, 330, 60, 45), (1, 330, 520, 25, 20), (1.5, 0, 0, 75, 70), (1, 150, 250, 130, 110)]); lit = keep(Y.litter(G_, r, spot, 170, 1000, 90, "twin4", "pompom", (0.21, 0.75)))
    out += [("main_turrets", merge([G_.put(fallen(51, (0.1, 0.14), 7.5, 1.0), -60, 60, 160), G_.put(fallen(52, (0.05, 0.2), 6.5, 1.3), 55, -70, 40)])), ("debris_field", keep(big), "loose"), ("litter", lit, "loose")]
    for n, q, *_ in out: print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return thin(out, 0.05), T


# ── In May 1941 ──────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1940); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L - 0.02); P = Y.waterline(Y.waterline(P[:2], WL - 0.3), WL + 0.5) + P[2:] + upper(T, r)
    P += [tube([(0, UP(1.4), zd(1.4)), (0, UP(1.4) + 6, zd(1.2))], 0.07, C["grey"], seg=5)] + steel_doors(T, C)
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
