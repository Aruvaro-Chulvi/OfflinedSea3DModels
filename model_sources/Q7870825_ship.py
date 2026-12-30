"""
The USS Kittiwake (ASR-13): whole (mode(True)) as she was in the 1980s, or as the wreck, on her port side off Grand Cayman. Used by Q7870825_uss_kittiwake.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile after photographs of the 1960s to 1980s, not drawings: the flush hull with its sheer, the long house with the bridge, the squat funnel, the after mast with its booms and the
rescue chamber on the working deck. The wreck after divers' accounts: stripped, large openings cut in her, rolled over by a storm in 2017. The openings, the damage and the
arrangement inside (recompression chambers, mess, engine room) are a reconstruction.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, wall
from yardkit import keep, diesel, screw, Lay
from warkit import Warship, steel_doors, lamp, P2, DARK

L, B, WL, MD = 76.6, 13.1, 4.35, 6.3
PL, BT = 3.7, 1.0                                                    # the platform deck, the plates of the hold
A1, A2, A3 = 9.0, 11.5, 13.9                                         # the tops of the three storeys
C_NEW = dict(hull=(0.47, 0.5, 0.52), low=(0.36, 0.12, 0.09), boot=(0.09, 0.09, 0.1), deck=(0.27, 0.3, 0.31), iron=(0.36, 0.38, 0.39), sup=(0.53, 0.56, 0.58), black=(0.08, 0.08, 0.09), grey=(0.42, 0.44, 0.45), wood=(0.45, 0.33, 0.2), fun=(0.53, 0.56, 0.58), brass=(0.62, 0.48, 0.2),
             glass=(0.1, 0.12, 0.14), white=(0.85, 0.85, 0.82), red=(0.72, 0.18, 0.1), shell=(0.5, 0.45, 0.25))
C_NEW["in"] = (0.75, 0.76, 0.7); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.47, 0.45, 0.39), low=(0.43, 0.32, 0.25), boot=(0.3, 0.27, 0.24), deck=(0.45, 0.41, 0.33), iron=(0.4, 0.37, 0.32), sup=(0.52, 0.51, 0.45), black=(0.32, 0.28, 0.23), grey=(0.44, 0.42, 0.36), wood=(0.37, 0.3, 0.21), fun=(0.49, 0.47, 0.41), brass=(0.5, 0.43, 0.25),
             glass=(0.16, 0.17, 0.17), white=(0.6, 0.59, 0.53), red=(0.5, 0.36, 0.29), shell=(0.44, 0.38, 0.24))
C_OLD["in"] = (0.56, 0.55, 0.47); C_OLD["buff"] = C_OLD["sup"]
ER0, ER1 = 27.0, 46.0                                                # the two machinery rooms
SPEC = dict(top=lambda d: float(Y.deck_at(d)), bottom=BT, first=4, decks=[(PL, 4, ER0), (PL, ER1, 72), (BT, 8, 66)], bulks=[(d, 0.4, lambda d: float(Y.deck_at(d)), [PL, BT]) for d in (7, 15, ER0, 36.4, ER1, 56, 66)], cabins=[(16, 26.6, 1.7, PL), (47, 55.6, 1.7, PL)], mess=[(16, 26.6, PL, 2.0, 5.6), (56.4, 65.6, PL, 0.6, 4.6)],
            shafts=[(45.0, 68.0, 0.0, 2.1)], slim=0.012, web=0)
OPEN = ((13.0, 5.2, 1.2, 1.0, 1), (21.0, 5.0, 1.4, 1.1, 1), (33.0, 4.2, 1.7, 1.3, 1), (43.0, 4.4, 1.5, 1.2, 1), (53.0, 5.0, 1.3, 1.0, 1), (62.0, 5.0, 1.2, 1.0, 1), (16.0, 5.2, 1.2, 1.0, -1), (24.0, 4.6, 1.5, 1.2, -1), (31.0, 4.4, 1.8, 1.4, -1), (40.0, 4.2, 1.7, 1.4, -1), (50.0, 4.8, 1.5, 1.2, -1), (60.0, 5.0, 1.3, 1.1, -1))


class Rescue(Warship):
    def guts(self, T, r, sp, a, b, lie=0, seed=100): return super().guts(T, r, SPEC, a, b, lie, seed) + engines(T, r) + rooms(T, r)


Y = Rescue(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: 5.2 * np.clip(1 - np.asarray(y, float) / 9.4, 0, 1) ** 1.2, rise=(0.80, 0.985, 3.8), sheer=(3.0, 0.5), ent=(29, 19), entp=(1.1, 0.72), enty=(1.4, 7.6),
           run=(0.62, 2.0, 0.24, 0.5), runy=(2.2, 5.2), bilge=(2.8, 1.2), full=(1.6, 5.0), end=5.2, rows=[0, 1.0, 2.1, 3.2, 4.3, 5.4, 6.5, 7.8, 9.5], plate=6.0)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
UP = lambda d: float(Y.deck_at(d))
Y.top = lambda d: UP(d) + (0.95 * float(sstep(17, 13, d)) if d < 17 else 0) + 0.06                      # the bulwark of the bow
Y.stations = [L - 0.02 - Y.end * q for q in (1.0, 0.72, 0.48, 0.28, 0.13, 0.04)]
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.25)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.35)[:, None], C["boot"], C["hull"]))
near = lambda d, s: False


def cut(p, s):
    d, y = dist(p), p[:, 1]; return np.max([np.minimum(u - np.abs(d - a), v - np.abs(y - b)) for a, b, u, v, e in OPEN if e == s] + [np.full(len(p), -9.0)], 0)


def chamber(col):
    """The McCann rescue chamber: a steel bell that went down a cable to a sunken submarine."""
    g, k = C["grey"], C["black"]; P = [lathe([(0.0, 0.0), (1.05, 0.0), (1.12, 0.5), (0.95, 0.6), (1.1, 1.0), (1.12, 2.2), (0.95, 2.75), (0.5, 3.0), (0.5, 3.25), (0, 3.3)], col, seg=20)] + [lathe([(1.13, 0), (1.22, 0.05), (1.13, 0.1)], k, seg=20).T(0, y, 0) for y in (1.1, 1.9)]
    P += [cyl(0.16, 0.16, 1.5, g, seg=8).T(1.25 * math.cos(a), 0.8, 1.25 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]] + [tube([(-0.35, 2.95, 0), (-0.2, 3.7, 0), (0.2, 3.7, 0), (0.35, 2.95, 0)], 0.06, g, seg=6)]; return keep(P)


def hull(T, r, a, b, cut=None):
    new = Y.NEW; P = Y.hull(a, b, 0.06, 21, cut=cut, cell=2.6); P += [Y.transom()] if b > L - 1 else []; g, k, s = C["grey"], C["black"], C["sup"]
    H = [] if new else [(9.4, 10.8, 0.7), (50.4, 52.4, 1.0), (66.0, 67.2, 0.6)]
    P.append(Y.plating(0.6, L - 0.3, UP, holes=H, rot=0.06, seed=31)); P += [] if new else Y.beams(2, L - 2, UP, 1.6, 0.22, holes=H, n=3)
    for p, q, w in ((9.4, 10.8, 0.7), (50.4, 52.4, 1.0), (66.0, 67.2, 0.6)): P += [m for m in Y.coaming(p, q, w, UP((p + q) / 2) - 0.02, 0.45)]
    for y, p, q, e in ((lambda d: UP(d) - 1.0, 7, 26, 2.3), (lambda d: UP(d) - 1.0, 48, 72, 2.4)): Y.row(T, p, q, y, e, sc=0.85, skip=lambda d, s: near(d, s))
    for e in (-1, 1):
        P += Y.rail(Y.edge(17.4, L - 1.6, UP, e, 0.12, n=16), 36 + e, 0.35, post=1.8) + [box(0.09, 0.85, 0.5, s).T(e * (W(d, UP(d)) - 0.32), UP(d) - 0.03, zd(d)) for d in (4, 7, 10, 13)]
        T.put("anchor", 5.4, e * (W(5.4, 7.0) + 0.24), 6.0, 0.0, s=0.75); T.put("capstan", 8.4, e * 1.0, UP(8.4), 0.0, s=0.7)
        for d in (3.4, 12.4, 48.6, 57.0, 66.4, 72.0): T.put("bitts", d, e * (W(d, UP(d) - 0.1) - 0.75), UP(d), 0.0, s=0.8)
        P.append(refine(tube([(e * 1.0, UP(8.0) + 0.35, zd(7.9)), (e * 1.1, UP(6.4) + 0.1, zd(6.4)), (e * 1.5, UP(5.0) + 0.1, zd(5.0))], 0.1, k, seg=6), 1.4))
        P.append(refine(tube([(e * W(d, 5.1) + e * 0.05, 5.1, zd(d)) for d in np.arange(18, 70, 3.0)], 0.11, C["hull"], seg=6), 3))          # the rubbing strake
    return P + house(T, r) + working(T, r) + stern()


def stern():
    k = C["low"]; P = [F(cyl(0.3, 0.55, 2.6, k, seg=12)).R(P2, 0, 0).T(0, 2.1, zd(68.2)), screw(1.75, 4, C["brass"]).T(0, 2.1, zd(70.3)), F(box(0.35, 3.4, 0.6, k)).T(0, 0.9, zd(68.0)), F(box(0.35, 0.35, 5.4, k)).T(0, 0.15, zd(70.2)), F(box(0.35, 0.9, 6.0, k)).T(0, 0.15, zd(65.4))]
    return P + Y.rudder(72.0, 0.35, 4.6, 2.3, t=0.18)


def house(T, r):
    P = []; new = Y.NEW; g, s, k = C["grey"], C["sup"], C["black"]; w = (0.42, 0.42, 1.55, 2.3); y0 = UP(34) - 0.12
    for i, (a, b, x, u, v, D, fw) in enumerate(((17.5, 48.0, 4.9, y0, A1, (21.5, 30.0, 38.0, 45.0), w), (18.6, 36.0, 4.1, A1, A2, (24.0, 32.5), w), (19.6, 28.6, 3.4, A2, A3, (26.4,), (0.75, 0.75, 1.5, 1.12)))):
        P += Y.house(T, a, b, x, u - 0.04 - (0.0 if i else 0.3), v, w if i < 2 else (0.75, 0.75, 1.5, 1.7), doors=D, fwin=fw, bdoors=(-1.6, 1.6) if i == 0 else (0.0,), rot=0.05, seed=60 + 7 * i, round_=i < 2); o = (1.35, 1.2, 0.5)[i]; e1 = (49.4, 44.0, 28.9)[i]
        P += [Z(Y.floor(a - (0.3 if i else 0.8), e1, v, lambda d, x=x, o=o: min(x + o, W(d, MD) - 0.1), () if new or i > 1 else ((29.4, 30.8, -2.4, -1.2),), C["deck"], step=1.8), 0.06, 66 + i)] + ([] if new else Y.beams(a, b, v, 1.8, 0.18, x=lambda d, x=x: x, n=2))
        for e in (-1, 1):
            P += Y.rail([(e * (min(x + o, W(d, MD) - 0.1) - 0.05), v, zd(d)) for d in np.linspace(a, e1 - 0.2, 8)], 91 + 3 * i + e, 0.35, post=1.7) + [tube([(e * (min(x + o, W(d, MD) - 0.1) - 0.1), u, zd(d)), (e * (min(x + o, W(d, MD) - 0.1) - 0.1), v, zd(d))], 0.06, s, seg=5) for d in np.arange(a + 2, e1, 4.6) if i < 2]
            if i < 2: P += Y.ladder((e * (x + 0.55), u, zd(b - 5.0)), (e * (x + 0.55), v, zd(b - 3.6)), 0.6)
    for e in (-1, 1):                                                                            # wings of the bridge
        P += [refine(box(2.3, 0.12, 3.0, C["deck"]), 1.4).T(e * 4.5, A2 - 0.09, zd(21.4)), refine(box(2.3, 1.05, 0.08, s), 1.3).T(e * 4.5, A2, zd(19.95)), refine(box(0.08, 1.05, 3.0, s), 1.3).T(e * 5.6, A2, zd(21.4)), lamp(C, 0.36).T(e * 4.9, A2, zd(22.2))]
    P += [m for m in Y.funnel(41.0, A1 - 0.04, 1.35, 2.3, 4.8, 0.4, bands=((4.1, 4.8, k),) if new else (), rot=0.1, seed=70)] + [refine(box(3.6, 1.1, 5.6, s), 1.6).T(0, A1 - 0.04, zd(41.0))]
    top = 27.5 if new else 17.6; P += Y.mast(27.4, A3 - 0.05, top, 0.3, 0.2, tree=(8.2, 2.4) if new else None, rungs=True) + [tube([(e * 1.6, A2, zd(30.4)), (e * 0.15, min(top - 0.4, 20.6), zd(27.8))], 0.13, s, seg=6) for e in (-1, 1)] + [lamp(C, 0.34).T(0, A3, zd(22.0))]
    if new:
        P += [refine(cyl(1.0, 1.0, 0.12, g, seg=14), 1.2).T(0, 19.4, zd(26.9)), refine(box(2.4, 0.7, 0.14, k), 1).R(0, 0.5, 0).T(0, 19.9, zd(26.6)), tube([(0, 27.2, zd(27.6)), (0, 29.6, zd(27.6))], 0.05, g, seg=5)]; T.put("binnacle", 23.0, 0.0, A3 + 0.02, 0.0)
        for e in (-1, 1): T.put("boat", 34.6 if e > 0 else 40.0, e * 4.55, A1 + 1.0, 0.0, s=(0.75, 0.8, 0.72)); T.put("raft", 31.0, e * 4.7, A2 + 0.1, 0.0, s=0.8)
    for e in (-1, 1):
        d0 = 34.6 if e > 0 else 40.0; P += [tube([(e * 5.0, A1 - 0.05, zd(d0 + q)), (e * 5.1, A1 + 1.7, zd(d0 + q)), (e * 5.3, A1 + 2.4, zd(d0 + q)), (e * 6.0, A1 + 2.6, zd(d0 + q))], 0.09, s, seg=6) for q in (-2.3, 2.3)] + ([m for q in (-1.6, 1.6) for m in [box(0.9, 0.6, 0.16, g).T(e * 4.55, A1, zd(d0 + q))]] if new else [])
        # the slanted racks of the marker buoys at the after end of the house
        for q in (44.6, 46.4): P += [bar((e * 4.7, A1 + 2.4, zd(q - 0.5)), (e * 5.7, UP(47) + 0.1, zd(q + 1.4)), 0.14, 0.14, k, 3)] + ([refine(lathe([(0, -1.9), (0.42, -1.6), (0.62, -0.6), (0.62, 0.9), (0.4, 1.6), (0, 1.75)], C["red"], seg=14), 1.4).R(0.36 * 1, 0, 0).R(0, 0, e * 0.2).T(e * 5.75, A1 + 0.6, zd(q))] if new else [])
        T.put("cowl", 37.4, e * 2.8, A1, 0.0, s=0.75)
    return P


def working(T, r):
    """The after mast with its booms, winches, the cradle of the chamber, mooring buoys."""
    P = []; new = Y.NEW; g, s, k = C["grey"], C["sup"], C["black"]; y = UP(53.6); h = 12.4 if new else 9.0
    P += [tube([(e * 2.7, y - 0.05, zd(52.8 + 1.8 * q)), (e * 0.35, y + 9.2, zd(53.6))], 0.17, s, seg=7) for e in (-1, 1) for q in (0, 1)] + [m for e in (-1, 1) for m in (bar((e * 1.55, y + 4.6, zd(53.2)), (e * 1.55, y + 4.6, zd(54.2)), 0.16, 0.12, s, 2),)] + [bar((-1.6, y + 4.6, zd(53.6)), (1.6, y + 4.6, zd(53.6)), 0.18, 0.14, s, 3), refine(cyl(0.9, 0.9, 0.16, s, seg=14), 1.2).T(0, y + 9.1, zd(53.6))]
    P += [Y._pole([(0, y + 8.8 + (h - 5.8 if new else 1.8) * q, zd(53.6)) for q in np.linspace(0, 1, 4)], np.linspace(0.24, 0.16, 4), s, 9)]
    a = np.array([0, y + 1.6, zd(55.2)]); P += [Y.boom(a, (0.5, y + (4.4 if new else 1.3), zd(68.5)), 0.17), Y.boom((1.4, y + 1.4, zd(52.8)), (3.6, y + (8.0 if new else 3.4), zd(48.8)), 0.13), refine(box(1.2, 1.7, 1.2, s), 1.2).T(0, y - 0.03, zd(55.0))]
    if new: P += [tube([(0, y + 9.0, zd(54)), (0.5, y + 4.5, zd(68.3))], 0.03, k, seg=4), tube([(0, y + 12.6, zd(53.6)), (0, 26.0, zd(27.6))], 0.025, k, seg=3), tube([(0, 26.0, zd(27.4)), (0, UP(1) + 1.2, zd(1.6))], 0.025, k, seg=3)] + [chamber(C["white"]).T(-1.6, UP(60) + 0.42, zd(60.0))]
    else: P += [tube([(0.5, y + 1.3, zd(68.4)), (0.9, y + 0.2, zd(69.4))], 0.05, k, seg=5)]
    P += [lathe([(1.35, 0), (1.35, 0.42), (1.15, 0.42), (1.15, 0)], g, seg=20).T(-1.6, UP(60) - 0.02, zd(60.0))] + [box(0.18, 0.18, 5.0, g).T(-1.6 + e * 0.9, UP(61) - 0.02, zd(62.0)) for e in (-1, 1)]
    for d, x in ((57.0, 2.2), (57.0, -3.4), (64.8, 2.6)): T.put("winch", d, x, UP(d), math.pi / 2, s=0.62)
    for e in (-1, 1):
        P += [refine(box(0.9, 1.0, 1.5, g), 1.1).T(e * 4.3, UP(63) - 0.03, zd(63.0)), lathe([(0.12, -0.35), (0.5, -0.38), (0.5, -0.3), (0.16, -0.26), (0.16, 0.26), (0.5, 0.3), (0.5, 0.38), (0.12, 0.35)], g, seg=14).R(0, 0, P2).T(e * 3.9, UP(69) + 0.62, zd(69.0)), box(0.5, 0.45, 0.4, g).T(e * 3.9, UP(69) - 0.02, zd(69.0))]
        P += Y.rail([(e * 0.62 - 0.0, UP(66) + 0.4, zd(66.0)), (e * 0.62, UP(66) + 0.4, zd(67.2))], 140 + e, 0.3)
    return P


# ── Inside ───────────────────────────────────────────────────────────────────
def engines(T, r):
    """The diesel generators in their two rooms, the main motor on the shaft, switchboards, gratings, pipes."""
    P = []; g, k, n = C["grey"], C["black"], C["in"]
    for d, xs in ((28.4, (-2.6, 2.6)), (37.6, (-3.0, 3.0))):
        for x in xs: P += [diesel(6, 2.7, 4.8, C, 1.3).T(x, BT, zd(d)), refine(lathe([(0, -0.9), (0.75, -0.85), (0.8, 0.7), (0.5, 0.9), (0, 0.9)], g, seg=14, axis="z"), 1.4).T(x, BT + 1.1, zd(d + 6.2)), box(1.0, 0.4, 1.4, k).T(x, BT, zd(d + 6.2))]
    P += [refine(lathe([(0, -1.5), (1.0, -1.4), (1.05, 1.1), (0.7, 1.45), (0, 1.5)], g, seg=18, axis="z"), 1.6).T(0, 2.2, zd(43.8)), refine(box(1.6, 0.9, 2.4, k), 1.4).T(0, BT, zd(43.8))]
    for x, d in ((0, ER0 + 0.6), (-4.4, 35.4), (4.4, 45.0)): P += [refine(box(2.0, 1.8, 0.4, n), 1.2).T(x, PL + 0.12 if abs(x) > 1 else PL + 0.12, zd(d))] + [cyl(0.12, 0.12, 0.09, C["brass"], seg=9).R(P2, 0, 0).T(x - 0.7 + 0.35 * i, PL + 1.4, zd(d) - 0.24) for i in range(5)]
    for e in (-1, 1):
        for a, b in ((ER0 + 0.2, 36.2), (36.6, ER1 - 0.2)):
            x0 = 4.2; q = (W((a + b) / 2, PL) - x0) - 0.1; P += [Y.grating(q, 2.9, C["iron"]).T(e * (x0 + q / 2), PL + 0.06, zd(c + 1.45)) for c in np.arange(a, b - 2.6, 3.0)] + [bar((e * (x0 - 0.05), PL, zd(c)), (e * W(c, PL), PL, zd(c)), 0.16, 0.1, k, 2) for c in np.arange(a, b, 3.0)] + Y.rail([(e * x0, PL + 0.08, zd(a + 0.1)), (e * x0, PL + 0.08, zd(b - 0.1))], 150 + e + int(a), 0.25)
            P += Y.ladder((e * 3.6, BT, zd(a + 1.0)), (e * 3.6, PL + 0.1, zd(a + 2.4)), 0.55)
    P += Y.pipes(ER0 + 0.3, ER1 - 0.3, ((5.4, 3.4, 0.12), (5.4, -3.6, 0.12), (5.5, 1.2, 0.09), (2.7, 5.6, 0.1), (2.7, -5.6, 0.1)), (31.0, 41.0)) + Y.cables(r, 26, ER0 + 1, ER1 - 1, 5.0, lambda d: UP(d) - 0.15)
    P += [refine(cyl(0.55, 0.55, 2.4, g, seg=12), 1.4).T(e * 5.0, BT + 0.15, zd(33.4)) for e in (-1, 1)]
    return P


def rooms(T, r):
    """The house: recompression chambers and diving gear aft, galley and mess, cabins, the wheelhouse."""
    P = []; g, k, n = C["grey"], C["black"], C["in"]; y0 = UP(34)
    for d in (23.0, 29.6, 36.0, 40.0): P.append(corrode(wall((-4.8, zd(d)), (4.8, zd(d)), y0 - 0.1, A1 - 0.03, [(4.8 - 1.4, 1.1, 0.9, 1.95)] if d < 30 else [(4.8 + 1.5, 1.1, 0.9, 1.95), (1.0, 1.1, 0.9, 1.95)], n, 1.7), 0.05, 160 + int(d), cell=2.6, fine=1.1))
    for x in (-2.2, 2.2):                                                              # the two chambers: long tanks with their doors, ports and gauges
        P += [refine(lathe([(0.0, -2.9), (0.62, -2.86), (0.98, -2.5), (1.02, -2.4), (1.02, 2.4), (0.98, 2.5), (0.62, 2.86), (0.62, 2.95), (0.45, 2.95), (0.45, 2.6), (0, 2.6)], C["white"], seg=20, axis="z"), 1.3).T(x, y0 + 1.15, zd(43.6))] + [lathe([(1.03, -0.05), (1.1, 0), (1.03, 0.05)], k, seg=20, axis="z").T(x, y0 + 1.15, zd(43.6 + q)) for q in (-2.2, 0, 2.2)] + [box(1.5, 0.35, 0.3, k).T(x, y0 - 0.03, zd(43.6 + q)) for q in (-1.6, 1.6)]
        P += [cyl(0.17, 0.17, 0.09, C["brass"], seg=10).R(0, 0, P2).T(x + e * 1.07 + 0.045, y0 + 1.4, zd(43.6 + q)) for e in (-1, 1) for q in (-1.1, 1.1)] + [lathe([(0.66, -0.06), (0.7, 0), (0.66, 0.06), (0, 0.1)], g, seg=16, axis="z").R(0, 1.2, 0).T(x - 0.65, y0 + 1.15, zd(46.75))]
    P += [refine(cyl(0.16, 0.16, 1.5, g, seg=8), 1.2).T(e * 4.45, y0, zd(41.0 + 0.42 * i)) for e in (-1, 1) for i in range(6)]
    P += Y.mess(r, 30, 35.6, y0, 1.0, 4.6, p=1.0) + [refine(box(0.9, 0.95, 4.4, g), 1.3).T(-4.0, y0, zd(26.4)), refine(box(0.8, 0.95, 3.0, g), 1.3).T(1.2, y0, zd(26.2)), refine(box(0.8, 1.9, 0.9, g), 1.3).T(3.9, y0, zd(24.0))]
    for i in range(3): T.put("bed", 19.6 + 0.0 * i, (-3.9, 3.9, 0)[i], y0 + 0.03, 0.0) if i < 2 else None
    for s in (-1, 1):
        P.append(Y.partition(19.0, 35.6, 1.2, A1, 2.45, np.arange(21, 35, 4.2), s, 170 + s, rot=0.05)); P += [corrode(wall((s * 1.2, zd(d)) if s > 0 else (-4.0, zd(d)), (4.0, zd(d)) if s > 0 else (-1.2, zd(d)), A1, A2 - 0.03, [], n, 1.7), 0.05, 174 + int(d) + s, cell=2.6, fine=1.1) for d in (23.2, 27.4, 31.6)]
        for d in (21.4, 25.6, 29.8, 34.0): T.put("bed", d, s * 3.3, A1 + 0.03, 0.0); T.put("washstand", d - 1.4, s * 2.0, A1 + 0.03, s * P2)
    y = A2 + 0.02; T.put("liner_telegraph", 21.0, 1.3, y, math.pi)
    P += [cyl(0.24, 0.3, 0.95, g, seg=12).T(0, y, zd(21.2)), lathe([(0.4, -0.04), (0.48, 0), (0.4, 0.04)], C["brass"], seg=16, axis="z").T(0, y + 1.1, zd(21.5)), tube([(0, y + 0.9, zd(21.2)), (0, y + 1.1, zd(21.5))], 0.06, g, seg=6), refine(box(1.0, 1.05, 0.6, g), 1).T(-1.9, y, zd(20.6)), refine(box(1.8, 0.95, 1.1, C["wood"]), 1.0).T(-2.1, y, zd(27.4)), corrode(wall((-3.3, zd(25.2)), (3.3, zd(25.2)), A2, A3 - 0.03, [(3.3, 1.1, 0.9, 1.95)], n, 1.6), 0.05, 180, cell=2.6, fine=1.1)]
    P += Y.cables(r, 20, 18, 47, 4.2, lambda d: A1 - 0.1) + Y.cables(r, 12, 19, 35, 3.6, lambda d: A2 - 0.1) + Y.tubes(18, 47, lambda d: A1, (3.6, -3.6, 0.4), 0.08) + Y.tubes(19, 35, lambda d: A2 + 0.32, (0.6, -0.6), 0.1)
    for a, b, q, x in ((18, 47.6, y0, 4.8), (19, 35.6, A1, 4.0), (20, 28.2, A2, 3.3)): P.append(Y.wedge(a, b, q, lambda d, x=x: x, 190 + int(q), 0.55, 1))
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "winch", "cowl", "boat", "raft", "door", "window", "porthole", "binnacle")
LAY = Lay(L, math.radians(83), 0.0, L / 2, 300, trim=0.0, warp=0.1); LAY.to = (-7.5, 0.0)


def wreck():
    global near
    Y.mode(False); r = np.random.default_rng(2017); near = lambda d, s: bool(cut(np.array([[s * W(d, UP(d) - 1), UP(d) - 1, zd(d)]]), s).max() > -0.45); T, sand = Things(L, LAY, LAY.turn, OUT), Things(L, Lay(L, 0, 0, L / 2, 1, warp=0), _q(0.0, 0), OUT)
    h, i = Y.section(T, r, hull, SPEC, 0.0, L, 2, cut, ()); LAY.rest(h.v[(dist(h.v) > 14) & (dist(h.v) < 66) & (h.v[:, 1] < UP(30))], 0.9, 1.0); h.v, i.v = LAY(h.v), LAY(i.v); mid = 0.0; print("lift", round(LAY.lift, 2))
    x0, x1 = np.percentile(h.v[:, 0], 1), np.percentile(h.v[:, 0], 99); g = Y.scraps(r, 12, 8, 70, (x1 + 4, 2.4), 700, 0.35, (0.8, 2.6), ("sup", "deck", "grey"), 0.7) + Y.scraps(r, 7, 8, 70, (x0 - 3, 2.0), 740, 0.35, (0.8, 2.2), ("hull", "low"), 0.6)
    for a, b, k in (((x0 - 2, 4), (x0 - 24, 30), 1), ((x0 - 1, 62), (x0 - 20, 92), 2)):                 # two of the mooring chains, broken in 2017
        t = np.linspace(0, 1, 16); X, D = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t; g.append(refine(tube([(x + 1.6 * math.sin(5 * q + k), 0.32, zd(d) + 1.4 * math.cos(4 * q)) for x, d, q in zip(X, D, t)], 0.13, C["black"], seg=6), 2.0))
    g = keep(g); out = [("hull_section", h), ("interior", i), ("debris_field", g, "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], (T, sand)


# ── In service ───────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1985); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L - 0.02); P = Y.waterline(Y.waterline(P[:3], WL - 0.25), WL + 0.35) + P[3:]
    old = Y.GL; Y.GL = old | {"1": ".5,0,.5,1 .1,.72,.5,1", "3": "0,1,.7,1 .7,1,1,.8 1,.8,.7,.52 .3,.52,.7,.52 .7,.48,1,.25 1,.25,.7,0 .7,0,0,0"}; P += [m for s in (-1, 1) for m in Y.name("13", 9.0, lambda d: 5.7 + (UP(d) - UP(10)) * 0.8, 1.5, s, C["white"], 0.27, 0.2)]; Y.GL = old
    P += [tube([(0, UP(1) + 0.9, zd(1.0)), (0, UP(1) + 4.4, zd(0.8))], 0.05, C["grey"], seg=5), tube([(0, UP(75), zd(75.4)), (0, UP(75) + 3.8, zd(76.0))], 0.05, C["grey"], seg=5)] + steel_doors(T, C)
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
