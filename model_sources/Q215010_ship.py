"""
The battleships Yamato and Musashi: whole (mode(True)) or in the pieces of their wrecks. Used by Q215010_yamato.py and Q1127368_ship.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Hull and upperworks after photographs and published general plans, not drawings. The wreck of the Yamato after the published surveys (1985, 1999 and the city of Kure's of 2016): the bow
section fallen on its starboard side, broken between the barbettes of turrets No. 1 and No. 2; the after part capsized, its midships shattered and hanging on to the
stern by a strip of the bottom, a hole in the bottom where boilers and shafts show; the three main turrets upside down apart. The inside (decks, bulkheads, boilers, turbines, shell
rooms) follows the general arrangement of the class in a simple way: a reconstruction. A war grave: nothing of her crew is shown.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep, crumple
from wreckkit import wall, torn_plate, bent_frame, refine, tear
from yardkit import keep, screw, lattice
from warkit import thin, Warship, Site, steel_doors, parted, inside_of, turret, stalk, mount, rangefinder, lamp, catapult, crane, floatplane, shell, rifle, boiler, P2, DARK

L, B, WL, SH = 263.0, 38.9, 10.4, 18.9
T1, T2, T3, RB = 77.0, 97.5, 200.0, 7.1; S1D, S2D = 114.0, 183.0; STEP = 208.0
A1, A2, A3 = 21.6, 24.3, 27.0                                                              # roofs of the levels of the superstructure
TOW, FUN, MAST, AFT = 128.0, 151.0, 160.0, 173.0
C_NEW = dict(hull=(0.32, 0.34, 0.35), low=(0.36, 0.13, 0.09), deck=(0.6, 0.5, 0.35), iron=(0.28, 0.3, 0.31), sup=(0.35, 0.37, 0.38), black=(0.08, 0.08, 0.09), grey=(0.29, 0.31, 0.32), wood=(0.45, 0.32, 0.19), fun=(0.35, 0.37, 0.38), brass=(0.62, 0.48, 0.2), bag=(0.62, 0.6, 0.54),
             glass=(0.1, 0.12, 0.14), plane=(0.2, 0.28, 0.2), plane2=(0.5, 0.52, 0.5), shell=(0.5, 0.45, 0.25), gold=(0.86, 0.66, 0.22), white=(0.85, 0.85, 0.82))
C_NEW["in"] = (0.7, 0.7, 0.66); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.42, 0.39, 0.33), low=(0.42, 0.31, 0.24), deck=(0.43, 0.37, 0.28), iron=(0.37, 0.34, 0.3), sup=(0.45, 0.43, 0.37), black=(0.3, 0.25, 0.2), grey=(0.41, 0.37, 0.32), wood=(0.34, 0.27, 0.19), fun=(0.42, 0.39, 0.33), brass=(0.52, 0.43, 0.24), bag=(0.36, 0.33, 0.27),
             glass=(0.16, 0.17, 0.17), plane=(0.33, 0.35, 0.3), plane2=(0.45, 0.45, 0.41), shell=(0.44, 0.38, 0.24), gold=(0.47, 0.38, 0.23), white=(0.5, 0.48, 0.42))
C_OLD["in"] = (0.48, 0.45, 0.38); C_OLD["buff"] = C_OLD["sup"]
Y = Warship(L, B, SH, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 4, 7, 10.4, 24.6], [13.0, 11.5, 9.0, 6.6, 0.0]), rise=(0.83, 0.99, 10.0), sheer=(5.6, 0.0), ent=(122, 104), entp=(1.25, 0.95), enty=(3.0, 20.0),
            run=(0.63, 2.1, 0.55, 0.3), runy=(4.0, 12.5), bilge=(4.6, 1.8), full=(1.9, 8.0), end=10.0, rows=[0, 1.8, 3.8, 5.8, 7.8, 9.8, 11.8, 13.8, 15.8, 17.8, 20.2, 23.6], plate=8.8)
_deck = type(Y).deck_at
Y.deck_at = lambda d: _deck(Y, d) - 2.7 * sstep(STEP - 0.55, STEP - 0.5, np.asarray(d, float)); Y.deck = Y.deck_at
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(_deck(Y, d)) - SH
up = lambda y, k=1.0: (lambda d: y + k * sh(d))
UP = lambda d: float(Y.deck_at(d)); Y.top = lambda d: UP(d) + 0.05
MD_, LD, PL, HO = up(16.2, 0.9), up(13.4, 0.6), up(10.4, 0.25), lambda d: 7.2
BARB = ((T1, 1.2), (T2, 5.0), (T3, 1.2))
SPEC = dict(top=UP, bottom=1.5, decks=[(MD_, 5, 253), (LD, 8, 250), (PL, 12, 246), (HO, 16, 116), (HO, 178, 236), (1.5, 20, 222)], rings=[(d, 0.0, RB - 0.45) for d, _ in BARB],
            bulks=[(d, 0.6, UP, [MD_, LD, PL, HO, 1.5]) for d in (14, 26, 40, 54, 66, 87.4, 108)] + [(d, 0.6, UP, [MD_, LD, PL, 1.5]) for d in (117, 128, 139, 150, 164, 178)] + [(d, 0.6, UP, [MD_, LD, PL, HO, 1.5]) for d in (190, 210, 224, 238)],
            longs=[(66, 212, 15.6, 1.6, 13.3), (117, 178, 0, 1.6, 10.3), (117, 178, 8.2, 1.6, 10.3), (66, 108, 9.0, 1.6, 10.3), (190, 210, 8.5, 1.6, 10.3)],
            cabins=[(27, 53, 3.5, MD_), (110, 188, 6.0, MD_), (211, 237, 4.0, MD_), (27, 65, 3.5, LD), (110, 188, 6.5, LD), (211, 237, 4.0, LD)], mess=[(15, 65, MD_, 3.8, 14), (88, 189, MD_, 6.5, 17), (212, 240, MD_, 4.3, 14), (28, 65, LD, 3.8, 14), (110, 188, LD, 7.0, 15.4)],
            boilers=[(d, x, 5.6, 6.6, 6.6) for d in (122.6, 133.6, 144.6) for x in (-12.0, -4.2, 4.2, 12.0)], turbines=[(157, x, 6.0, 5.6, 9.5) for x in (-12.0, -4.2, 4.2, 12.0)],
            rounds=[(d, s * 11.5, y, 5, 7, 0.46, 1.95) for d in (77, 97.5, 200) for s in (-1, 1) for y in (HO, 1.5)], shafts=[(163, 205, s * 10.4, 3.4) for s in (-1, 1)] + [(163, 222, s * 4.6, 3.2) for s in (-1, 1)])


def main_turret(el=0.0, splay=None):
    return turret(C, [(4.6, 9.0), (6.7, 6.2), (7.25, 0.5), (6.7, -7.6), (4.6, -11.2)], [(4.2, 3.9, 6.2), (6.0, 4.5, 4.2), (6.5, 5.35, 0.2), (6.1, 5.45, -7.4), (4.2, 5.4, -10.9)], (-3.05, 0.0, 3.05), 17.4, 0.23, 0.78, 2.35, el, rf=(3.7, -8.2, 8.0, 0.82), hoods=((4.6, 2.4), (-4.6, 2.4), (0.0, 2.9)), cup=(0.0, -4.0), splay=splay)


def sec_turret(el=0.05, splay=None):
    return turret(C, [(2.7, 4.7), (4.0, 3.0), (4.25, -2.8), (3.0, -6.0)], [(2.4, 2.4, 3.6), (3.5, 2.9, 2.2), (3.7, 3.3, -2.6), (2.7, 3.3, -5.8)], (-1.55, 0.0, 1.55), 7.6, 0.078, 0.33, 1.6, el, rf=(2.2, -4.2, 4.6, 0.5), hoods=((2.4, 1.0), (-2.4, 1.0)), splay=splay)


def crest():
    """The chrysanthemum on the stem."""
    P = [lathe([(0.0, 0.0), (0.72, 0.0), (0.72, 0.1), (0, 0.12)], C["gold"], seg=24, axis="z")] + [refine(lathe([(0, 0.18), (0.075, 0.24), (0.1, 0.5), (0.085, 0.66), (0, 0.74)], C["gold"], seg=7), 1).T(0, 0, 0.1).R(0, 0, 2 * math.pi * k / 16) for k in range(16)]
    return merge(P + [lathe([(0.17, 0.05), (0.15, 0.2), (0, 0.24)], C["gold"], seg=12, axis="z")])


def hull(T, r, a, b, anchors=(-1, 1), screws=((-1, 1), (-1, 1)), cut=None, wounds=()):
    new = Y.NEW; P = Y.hull(a, b, 0.14, 21, cut=cut, cell=3.4); i = lambda d, m=0.0: a + m < d < b - m
    for m in Y.belt(max(68, a), min(212, b), 7.6, 13.3, 0.18, 6.4) if a < 200 and b > 76 else []:
        s = 1 if m.v[0, 0] > 0 else -1; P.append(corrode(m, 0.03, 60, cell=2.6, fine=1.0, cut=lambda p, s=s: cut(p, s)) if cut and len(m.f) > 300 else m)
    rings = [(d, 0.0, RB - 0.1) for d, _ in BARB]
    for u, v, c in ((0.6, STEP - 0.5, "deck"), (STEP - 0.5, L - 0.5, "iron")):
        u, v = max(u, a), min(v, b)
        if v - u > 3: P.append(Y.plating(u, v, UP if c == "iron" else up(SH), rings=rings, rot=0.06, seed=31, col=C[c], wounds=wounds)); P += Y.beams(u + 1, v - 1, UP if c == "iron" else up(SH), 2.0, 0.28, holes=[(d - RB, d + RB, RB) for d, _ in BARB], n=3) if not new else []
    if i(STEP, 2): P.append(Z(S.cross(STEP - 0.5, SH - 2.7, SH, [], C["sup"]), 0.05, 33))
    for d, h in BARB:
        if i(d, -4): P += Y.barbette(d, RB, UP(d), UP(d) + h, 1.6, open_=not new, seed=int(d), seg=48, doors=[(t, y(d) + 0.05, 2.2, 2.1) for y in (MD_, LD, PL, HO) for t in (0.0, math.pi, P2)])
    for y, u, v, e in ((up(17.6), 9, 64, 2.6), (up(15.0, 0.8), 14, 66, 2.8), (lambda d: 14.6, 214, 252, 2.8), (lambda d: 12.2, 216, 246, 3.0), (up(17.5), 100, 206, 3.2)): Y.row(T, max(u, a + 1), min(v, b - 1), y, e, sc=0.85, skip=(lambda d, s: cut(np.array([[s * W(d, 15), 15.0, zd(d)]]), s)[0] > -1.2) if cut else None)
    for s in (-1, 1):
        if i(8, 1):
            if s in anchors: T.put("anchor", 9.5, s * (W(9.5, 19.6) + 0.35), 16.9, 0.0, s=1.5)
            for d, x, z in ((21.0, 3.2, 1.5), (29.0, 2.6, 1.0)): T.put("capstan", d, s * x, UP(d), 0.0, s=z)
            P.append(refine(tube([(s * 3.2, UP(20) + 0.5, zd(20)), (s * 4.2, UP(15) + 0.14, zd(15)), (s * (W(9.6, 23) - 1.0), UP(9.6) + 0.15, zd(9.6))], 0.2, C["black"], seg=7), 1.6))
        if i(56, 3): P += [refine(box(15.0, 1.6, 0.1, C["sup"]), 1.5).R(0, s * 0.5, 0).T(s * 6.8, UP(56) - 0.2, zd(56) - 3.4)] + [bar((s * 6.8 + e, UP(56) + 1.1, zd(59.5) - s * e * 0.546), (s * 6.8 + e, UP(56) - 0.15, zd(60.6) - s * e * 0.546), 0.1, 0.1, C["grey"]) for e in np.linspace(-5.6, 5.6, 6)]
        for d in (6.0, 14.0, 30.0, 44.0, 90.0, 194.0, 214.0, 243.0): T.put("bitts", d, s * (W(d, UP(d) - 0.2) - 1.6), UP(d), 0.0, s=1.2) if i(d, 1) else None
        for d, x in ((36.0, 4.2), (48.0, 6.5), (62.0, 4.0), (214.0, 4.0)): P += [refine(box(1.6, 0.55, 2.0, C["grey"]), 1.2).T(s * x, UP(d) - 0.03, zd(d)), box(1.7, 0.1, 2.1, C["black"]).T(s * x, UP(d) + 0.52, zd(d))] if i(d, 2) else []
        for a0, b0 in ((3, 50), (50, 104), (104, 207), (210, 258)):
            u, v = max(a0, a + 0.5), min(b0, b - 1)
            if v - u > 6: P += Y.rail(Y.edge(u, v, UP, s, 0.25, n=max(5, int((v - u) / 5))), 36 + s + a0, 0.5, post=2.1)
    if b - a > 60 and a < 170 and b > 100: P += Y.bilge_keels(max(88, a + 1), min(182, b - 1))
    if i(12, 1): P.append(refine(lathe([(0, -10.5), (2.0, -8.0), (2.9, -4.0), (3.1, -0.5), (2.7, 2.4), (1.7, 4.4), (0.6, 5.3), (0, 5.5)], C["low"], seg=20, axis="z"), 1.8).S(0.86, 1.08, 1).T(0, 3.55, zd(11.2))); P.append(crest().R(-0.4, 0, 0).T(0, UP(0.7) - 1.7, zd(0.62)))
    if b > 252:
        P += Y.twin(232.0, 10.4, 3.7, 2.5, 3, sides=screws[0]) + Y.twin(246.0, 4.6, 3.3, 2.5, 3, sides=screws[1]) + Y.rudder(252.6, 1.6, 10.2, 6.0, t=0.4) + Y.rudder(236.0, 1.4, 6.4, 4.0, t=0.35) + [refine(box(0.7, 4.4, 17.0, C["low"]), 2).T(0, 1.0, zd(226))]
        for s in (-1, 1): P += [refine(box(0.35, 0.1, 40, C["grey"]), 3).T(s * x, UP(230) + 0.02, zd(231)) for x in (3.0, 4.3)]
    return P


def tower(new=True):
    """The tower bridge from its foot (y = 0): the tapering octagon, its galleries, the bridges, the 15 m rangefinder, the radars, the mast."""
    s, g = C["sup"], C["grey"]; q = lambda k, y: [(1.9 * k, y, 4.9 * k), (3.9 * k, y, 3.0 * k), (4.0 * k, y, -3.2 * k), (2.4 * k, y, -5.2 * k)]; P = []
    for y0, y1, k0, k1 in ((0, 6.5, 1.25, 1.08), (6.5, 13.0, 1.08, 0.92), (13.0, 17.5, 0.92, 0.82)): P.append(shell([(x, z) for x, _, z in q(k0, 0)], q(k1, y1 - y0), 0.0, s).T(0, y0, 0))
    for y, k in ((3.2, 1.45), (6.4, 1.38), (9.6, 1.3), (12.8, 1.35), (17.4, 1.15)):
        P.append(shell([(x, z) for x, _, z in q(k, 0)], q(k, 0.14), 0.0, g).T(0, y, 0)); pts = [(x, y + 0.14, z) for x, _, z in q(k * 0.97, 0)]; P += Y.rail(pts + [(-x, h, z) for x, h, z in pts[::-1]] + [pts[0]], int(y * 9), 0.1, h=0.95, post=1.8) if new else []
    P += [shell([(3.6, 4.6), (4.9, 3.0), (4.9, -2.6), (3.4, -3.8)], [(3.6, 2.5, 4.7), (5.0, 2.5, 3.0), (5.0, 2.5, -2.6), (3.4, 2.5, -3.8)], 0.0, s).T(0, 13.0, 0)] + [box(0.85, 0.8, 0.06, C["glass"]).T(x, 14.3, 4.72) for x in np.linspace(-3.1, 3.1, 7)] + [box(0.06, 0.8, 0.9, C["glass"]).T(e * 4.99, 14.3, z) for e in (-1, 1) for z in (-1.8, -0.4, 1.0, 2.3)]
    P += [rangefinder(C, 2.9, 2.6, 7.7, 0.72).T(0, 17.6, 0), lathe([(1.2, 0), (1.2, 1.1), (0.9, 1.5), (0, 1.6)], s, seg=14).T(0, 20.2, 0)] + [box(1.9, 2.4, 0.12, C["black"]).T(e * 4.2, 18.8, 0.9) for e in (-1, 1)] + [lathe([(0.55, 0), (0.7, 0.5), (0.7, 0.62)], g, seg=10, axis="z").T(e * 3.4, 12.0 + j, 4.6) for e in (-1, 1) for j in (0, 1.0)]
    P += [tube([(0, 17.4, -4.0), (0, 24.0, -5.0), (0, 30.0, -5.8)], 0.16, s, seg=7), tube([(-4.2, 25.0, -5.1), (4.2, 25.0, -5.1)], 0.07, s, seg=5)]
    return keep(P)


def after_tower():
    s = C["sup"]; q = lambda k, y: [(1.6 * k, y, 3.2 * k), (2.9 * k, y, 2.0 * k), (2.9 * k, y, -2.0 * k), (1.6 * k, y, -3.2 * k)]
    return keep([shell([(x, z) for x, _, z in q(1.3, 0)], q(1.0, 7.0), 0.0, s)] + [shell([(x, z) for x, _, z in q(k, 0)], q(k, 0.14), 0.0, C["grey"]).T(0, y, 0) for y, k in ((3.4, 1.6), (6.9, 1.45))] + [rangefinder(C, 2.4, 2.2, 5.2, 0.6).T(0, 7.0, 0), box(1.8, 2.2, 0.12, C["black"]).T(0, 9.6, -1.0)])


def upper(T, r, sister=False):
    """Everything over the upper deck amidships: the Yamato in April 1945 or (sister) the Musashi in October 1944, with 25 mm guns where the Yamato had six more 12.7 cm mounts."""
    P = []; g, s = C["grey"], C["sup"]; w = (0.5, 0.5, 1.6, 3.0)
    for i, (a, b, x, y0, y1) in enumerate(((105, 190, 12.6, SH, A1), (112, 181, 9.4, A1, A2), (118, 177, 6.6, A2, A3))): P += Y.house(T, a, b, x, y0 - 0.04, y1, w, doors=tuple(np.arange(a + 4, b - 2, 13.0)), bdoors=(0.0,), rot=0, seed=60 + i, round_=True) + [Y.floor(a - 0.4, b + 0.4, y1, lambda d, x=x: x + 0.4, (), C["iron"], step=3.0)] + Y.rail([(x + 0.25, y1, zd(a)), (x + 0.25, y1, zd(b))], 91 + i, post=2.4) + Y.rail([(-x - 0.25, y1, zd(a)), (-x - 0.25, y1, zd(b))], 92 + i, post=2.4)
    P += [tower().T(0, A3, zd(TOW)), after_tower().T(0, A3, zd(AFT))] + Y.funnel(FUN, A3, 3.3, 4.5, 15.0, 6.2, bands=((13.2, 15.0, C["black"]),)) + [box(6.6, 0.16, 0.16, C["black"]).T(0, A3 + 15.1, zd(FUN + 6.2 + k)) for k in np.linspace(-3.6, 3.6, 5)]
    P += Y.mast(MAST, A3, A3 + 21, 0.42, rake=9.0, tree=(13.0, 5.5)) + [tube([(e * 4.2, A3, zd(MAST + 7)), (0, A3 + 12, zd(MAST + 5.1))], 0.2, s, seg=7) for e in (-1, 1)] + [tube([(0, A3 + 20.6, zd(MAST + 9)), (0, A3 + 27.4, zd(TOW + 5.5))], 0.03, C["black"], seg=4)]
    for d, h, yaw in ((S1D, 10.0, 0), (S2D, 8.4, math.pi)): P += [refine(cyl(4.4, 4.4, h, s, seg=30), 2).T(0, SH - 0.05, zd(d)), sec_turret(0.05).R(0, yaw, 0).T(0, SH + h, zd(d))]
    for (d, h), yaw in zip(BARB, (0, 0, math.pi)): P.append(main_turret(0.03).R(0, yaw, 0).T(0, UP(d) + h, zd(d)))
    m, t, q = mount(C, "twin127", 0.35), mount(C, "t25", 0.5), mount(C, "m20", 0.4)
    for e in (-1, 1):
        for d in (134, 143.5, 153): P += [refine(cyl(2.7, 2.5, A2 - A1, s, seg=18), 1.8).T(e * 9.9, A1 - 0.02, zd(d)), m.copy().R(0, e * 1.1, 0).T(e * 10.0, A2, zd(d)), refine(cyl(2.9, 2.7, A1 - SH + 0.4, s, seg=18), 1.8).T(e * 14.8, SH - 0.02, zd(d + 4)), (t if sister else m).copy().R(0, e * 1.3, 0).T(e * 14.9, A1 + 0.4, zd(d + 4))]
        for d in list(np.arange(62, 72, 5)) + list(np.arange(88, 130, 7)) + list(np.arange(166, 206, 7)) + [222, 229]: x = min(W(d, UP(d)) - 2.3, 15.4); P += [cyl(1.6, 1.6, 0.55, s, seg=12).T(e * x, UP(d) - 0.02, zd(d)), t.copy().R(0, e * 1.2, 0).T(e * x, UP(d) + 0.5, zd(d))]
        for d, x, y in ((117, 10.6, A1), (124, 10.8, A1), (164, 10.8, A1), (171, 10.8, A1), (178, 10.4, A1), (139, 7.6, A2), (163, 7.8, A2), (170, 7.8, A2), (122, 7.9, A2)): P.append(t.copy().R(0, e * 1.3, 0).T(e * x, y, zd(d)))
        for d in (145.0, 157.5): P += [lamp(C, 0.85).R(0, e * P2, 0).T(e * 5.2, A3 + 3.1, zd(d)), refine(box(3.4, 0.16, 3.0, g), 1.8).T(e * 4.6, A3 + 2.95, zd(d))] + [tube([(e * 5.8, A3, zd(d + k)), (e * 5.8, A3 + 3.0, zd(d + k))], 0.09, g, seg=5) for k in (-1.1, 1.1)]
        P += [catapult(C, 19.5, 1.5, 1.0, 1.0).R(0, e * -0.22, 0).T(e * 9.6, UP(238), zd(238))]
        T.put("boat", 217.0, e * 6.2, UP(217) + 0.5, 0.0, s=1.0)
    P += [crane(C, 6.0, 13.0, 0.5).T(0, UP(257), zd(257.0)), floatplane(C, 11.0, 9.5, twin=False, biplane=True).R(0, 0.22 + math.pi, 0).T(9.6, UP(238) + 2.2, zd(236))]
    return P


# ── What lies about ──────────────────────────────────────────────────────────
def mound(r, rad, seed, extra=()): return Y.mound(r, rad, seed, extra)


def fallen(seed, el, depth, lean=0.0, tilt=0.0, sink=0.0, side=False):
    """A main turret upside down (or on its side) with its trunk."""
    m = stalk(C, 6.6, depth, seed)
    if tilt: k = sstep(-3, -6, m.v[:, 1]); m.v[:, 0] += k * (-3 - m.v[:, 1]) * math.tan(tilt); m.v[:, 1] += k * (-3 - m.v[:, 1]) * (1 - math.cos(tilt))
    m = merge([main_turret(splay=el), m]); crumple(m, 0.3, 0.14, seed + 9)
    return m.R(0, 0, 1.35 if side else math.pi).R(lean, 0, lean * 0.6).T(0, (6.4 if side else 5.4) - sink, 0)


OUT = ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole")


# ── The wreck of the Yamato ──────────────────────────────────────────────────
G_ = Site(310.0); BOW, MID, JOINT = 88.0, 95.0, 140.0; h_ = math.radians(310)
BOWL = G_.lay(L, math.radians(-72), 44.0, 310, -118 + 44 * math.sin(h_), 32 + 44 * math.cos(h_), 300, trim=-0.1, warp=0.2)
AFTL = G_.lay(L, math.pi, 179.0, 270, 0, 0, 320, warp=0.22)
LAY = AFTL


def _arch(o, d, v):
    """The shattered midships bent away from the stern where only a strip of the bottom holds them, and sagging."""
    k = sstep(JOINT + 2, JOINT - 2, d); u = (JOINT - d) * k; f = np.array([math.sin(-math.radians(270 - 310)), 0, math.cos(-math.radians(270 - 310))]); sd = np.array([f[2], 0, -f[0]])
    v = v + sd * (u * math.sin(0.16))[:, None]; v[:, 1] -= u * 0.055 + sstep(125, 97, d) * np.clip(18.9 - o[:, 1], 0, 19) * 0.17 * (0.6 + 0.8 * fbm(o, 0.08, 61, 2)); return v


AFTL.bend = _arch
HOLE = (158.0, 9.6, 13.0, 6.0)


def bow_cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.35, 41, 3) - 0.5; o = 0.9 - np.abs(y - 13.2 - 0.02 * d) + 1.3 * n - 3.5 * sstep(26, 40, d) - 3 * sstep(7, 3, d); return np.maximum(o, 2.2 * (1 + n) - np.hypot((d - 52) / 1.4, y - 8.5)) if s > 0 else o


def aft_cut(p, s):
    d, x, y = dist(p), np.abs(p[:, 0]), p[:, 1]; n = fbm(p, 0.24, 43, 3) - 0.5; j = 1.5 + 2.4 * n - np.abs(d - JOINT) - 6 * ((y < 4.0) & (x < 9))
    return np.maximum(j, np.where(y < 8.5, (1 - ((d - HOLE[0]) / HOLE[2]) ** 2 - ((x - HOLE[1]) / HOLE[3]) ** 2 + 1.6 * n) * 3, -9)) if s > 0 else j


def section(T, r, a, b, lie, cut, ends, **k): return Y.section(T, r, hull, SPEC, a, b, lie, cut, ends, **k)


def hole_edge(r, d0, x0, u, v, seed):
    P = []
    for i in range(16): t = 2 * math.pi * i / 16 + r.uniform(-0.2, 0.2); d, x = d0 + u * math.cos(t), x0 + v * math.sin(t); m = refine(torn_plate(r.uniform(1.6, 3.8), r.uniform(1.4, 3.0), C["low"], seed + i, r.uniform(0.5, 1.2), 2), 1.6) if i % 3 else bent_frame(r.uniform(3, 6), r.uniform(-1.5, 1.5), C["black"], seed + i); P.append(m.R(r.normal(0, 0.6), r.uniform(0, 6.2), r.normal(0, 0.6)).T(x, max(0.4, float(Y.keel(d))) + r.uniform(-0.6, 0.8), zd(d)))
    return P


def cloud(r, spots):
    """Somewhere about one of several places: spots = [(weight, e, n, spread e, spread n)]."""
    w = np.array([s[0] for s in spots], float); w /= w.sum()
    def f(): _, e, n, a, b = spots[r.choice(len(spots), p=w)]; return r.normal(e, a), r.normal(n, b)
    return f


def litter(site, r, spot, n, seed, cn=110): return Y.litter(site, r, spot, n, seed, cn)


def wreck():
    Y.mode(False); SPEC["slim"] = 0.06; r = np.random.default_rng(1945); Tb, Ta = Things(L, BOWL, BOWL.turn, OUT), Things(L, AFTL, AFTL.turn, OUT)
    bh, bi = section(Tb, r, 0.0, BOW, -2, bow_cut, [(BOW, 1)], anchors=(1,)); ah, ai = section(Ta, r, MID, L, 1, aft_cut, [(MID, -1)], screws=((1,), (-1, 1)), holed=HOLE); ai = merge([ai, keep(hole_edge(r, *HOLE, 900))])
    d = dist(bh.v); up_ = bh.v[:, 1] > 13.2 + 0.02 * d; bh.v[:, 1] += np.where(up_, 1.1 * sstep(38, 12, d), 0)
    BOWL.rest(bh.v, 4.8, 0.5); AFTL.on = 0; AFTL.rest(ah.v, 2.3, 0.5); AFTL.on = 1; print("lift", round(BOWL.lift, 2), round(AFTL.lift, 2))
    tw = tower(False); crumple(tw, 0.9, 0.2, 21); p = BOWL(np.array([[-9.0, SH + 9.0, zd(34)]]))[0]; bi_t = tw.R(0, 0, P2 + 0.2).R(0, 0.35 + math.pi, 0).T(p[0] - 1, 3.4, p[2])
    for m, l in ((bh, BOWL), (bi, BOWL), (ah, AFTL), (ai, AFTL)): m.v = l(m.v)
    tur = merge([G_.put(fallen(51, (0.1, 0.12, 0.1), 9.5, 0.03, sink=1.7), -20, -105, 160), G_.put(fallen(52, (0.05, 0.2, None), 9.0, -0.06, tilt=0.45, sink=2.2), 15, 68, 75), G_.put(fallen(54, (0.1, 0.1, 0.1), 8.5, 0.18, sink=6.4), 40, -48, 220)])
    s1 = merge([sec_turret(splay=(0.1, 0.08, 0.1)), stalk(C, 3.7, 5.0, 61)]); s2 = merge([sec_turret(0.2), stalk(C, 3.7, 5.5, 62)]); f = keep(Y.funnel(L / 2, 0, 3.3, 4.5, 11.0, 0, rot=0.3, seed=330, pipe=False)); f.v[:, 0] *= 0.55; crumple(f, 0.8, 0.2, 811)
    big = [G_.put(s1.R(0, 0, 1.45).T(0, 3.9, 0), -62, -36, 200), G_.put(s2.R(0, 0, math.pi).T(0, 2.2, 0), 5, 46, 20), G_.put(after_tower().R(0, 0, 1.45).T(0, 3.0, 0), 104, 32, 60), G_.put(screw(2.5, 3, C["brass"]).R(0.6, 0, 0.3), 72, -34, 300, 1.3), G_.put(catapult(C, 19.5).R(0, 0, 0.5), 60, 36, 250, 0.2)]
    M = ((-122, -58, 14, [refine(tube([(-13, 0.6, -5), (0, 3.4, 2), (15, 0.5, 9)], 0.42, C["sup"], seg=10), 2)]), (-86, -72, 16, [f.R(P2 - 0.25, 0.7, 0).T(4, 3.4, -4)]), (-50, -62, 12, []))
    big += [G_.put(mound(r, q, 700 + 60 * i, x), e, n, 0) for i, (e, n, q, x) in enumerate(M)]
    spot = cloud(r, [(4, -90, -62, 26, 15), (2, -100, 20, 30, 24), (1, -20, -105, 15, 14), (1, 15, 68, 15, 14), (1, 40, -48, 14, 14), (2, -20, -25, 80, 60)]); lit = keep(litter(G_, r, spot, 150, 1000))
    for n, q in (("bow", bh), ("bow in", bi), ("aft", ah), ("aft in", ai), ("turrets", tur), ("sand", lit)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return thin([("bow_section", bh), ("bow_inside", bi), ("tower_bridge", bi_t), ("stern_section", ah), ("stern_inside", ai), ("main_turrets", tur), ("debris_field", keep(big), "loose"), ("litter", lit, "loose")], 0.06), (Tb, Ta)


# ── As she sailed ────────────────────────────────────────────────────────────
def sail(K, sister=False):
    Y.mode(True); r = np.random.default_rng(1941); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L - 0.02); P = Y.waterline(P[:2], WL - 0.2) + P[2:] + upper(T, r, sister)
    P += [tube([(0, UP(1.4), zd(1.4)), (0, UP(1.4) + 6, zd(1.2))], 0.07, C["grey"], seg=5), tube([(0, UP(261), zd(261)), (0, UP(261) + 6, zd(262))], 0.07, C["grey"], seg=5)] + steel_doors(T, C)
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
