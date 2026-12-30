"""
The USS Spiegel Grove (LSD-32): whole (mode(True)) as she was in her last years of service, or as the wreck, upright off Key Largo. Used by Q7874298_uss_spiegel_grove.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Hull and upperworks after photographs of the 1960s to 1980s, not drawings: the well deck between its two wing walls, open to the stern, with the machinery beneath it; the helicopter
deck on removable segments; the two cranes; the funnels out of line with each other. The wreck after divers' photographs (a gun mount, a large reel, a flag). The openings cut in
her sides, the place of the stern gate and everything inside are a reconstruction.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, wall
from yardkit import keep, screw, lattice
from warkit import Warship, steel_doors, rifle, lamp, crane, P2, DARK
from yardkit import Lay

L, B, WL, MD = 155.5, 25.6, 5.8, 13.6
A1, A2, A3, A4 = 16.2, 18.8, 21.4, 24.0                             # the levels of the superstructure
WF, WX, W0 = 6.4, 7.3, 38.0                                         # the well: its floor, half width and forward end
S0, S1 = 38.0, 84.0                                                 # where the sides are carried up two decks
H0, H1, HY = 110.0, 141.0, 14.7                                     # the helicopter deck
C_NEW = dict(hull=(0.5, 0.52, 0.53), low=(0.36, 0.12, 0.09), boot=(0.1, 0.1, 0.11), deck=(0.3, 0.31, 0.31), iron=(0.33, 0.35, 0.36), sup=(0.54, 0.56, 0.57), black=(0.08, 0.08, 0.09), grey=(0.42, 0.44, 0.45), wood=(0.45, 0.33, 0.2), fun=(0.54, 0.56, 0.57), brass=(0.62, 0.48, 0.2),
             bag=(0.2, 0.2, 0.2), glass=(0.1, 0.12, 0.14), shell=(0.5, 0.45, 0.25), white=(0.85, 0.85, 0.82))
C_NEW["in"] = (0.75, 0.76, 0.7); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.46, 0.44, 0.38), low=(0.43, 0.32, 0.25), boot=(0.29, 0.26, 0.23), deck=(0.44, 0.39, 0.31), iron=(0.39, 0.36, 0.31), sup=(0.5, 0.49, 0.43), black=(0.31, 0.27, 0.22), grey=(0.43, 0.41, 0.35), wood=(0.36, 0.29, 0.2), fun=(0.48, 0.46, 0.4), brass=(0.5, 0.42, 0.24),
             bag=(0.3, 0.27, 0.22), glass=(0.16, 0.17, 0.17), shell=(0.44, 0.38, 0.24), white=(0.58, 0.57, 0.51))
C_OLD["in"] = (0.54, 0.53, 0.45); C_OLD["buff"] = C_OLD["sup"]


class Dock(Warship):
    """A landing ship dock: what is inside goes round the well."""
    def guts(self, T, r, sp, a, b, lie=0, seed=100):
        P = []
        for i, q in enumerate(SPECS): P += super().guts(T, r, q, a, b, lie, seed + 200 * i)
        return P + well(T, r) + rooms(T, r)


Y = Dock(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: 7.4 * np.clip(1 - np.asarray(y, float) / 17.4, 0, 1) ** 1.15, rise=(0.78, 1.0, 3.4), sheer=(3.6, 0.0), ent=(56, 36), entp=(1.1, 0.72), enty=(2.5, 14.0),
         run=(0.62, 2.0, 0.07, 0.36), runy=(2.0, 7.0), bilge=(3.0, 1.4), full=(1.8, 8.0), rows=[0, 1.6, 3.4, 5.2, 7.0, 8.8, 10.6, 12.4, 14.2, 16.4, 18.9], plate=8.0)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
UP = lambda d: float(Y.deck_at(d))
Y.top = lambda d: max(UP(d) + 0.06, UP(d) + (A2 - UP(d)) * float(sstep(S0 - 5.0, S0 + 1.0, d) if d < 60 else sstep(S1 + 3.0, S1 - 0.5, d))) if S0 - 5 < d < S1 + 3 else UP(d) + 0.06
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.3)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.7)[:, None], C["boot"], C["hull"]))
MOUTH = (88.0, H0, WX)                                              # the well open to the sky between the cranes
SPECS = (dict(top=lambda d: WF, bottom=1.5, decks=[(1.5, 18, 138)], bulks=[(d, 0.6, WF, [1.5]) for d in (24, 38, 52, 66, 80, 94, 108, 124)], boilers=[(d, x, 4.6, 4.5, 5.6) for d in (72.6, 87.0) for x in (0.0,)], turbines=[(101, x, 4.6, 4.2, 9.0) for x in (-5.0, 5.0)], shafts=[(107, 133, 4.4, 3.0), (107, 133, -4.4, 3.0)], longs=[(40, 66, 6.0, 1.5, 6.3)]),
         dict(top=UP, bottom=WF, first=8, decks=[(10.0, 7, 151)], holes=[(W0 + 0.1, L, WX + 0.05)], bulks=[(d, 1.0, UP, [10.0, WF]) for d in (9, 18, 28)], cabins=[(10, 37, 2.6, 10.0), (19, 37, 2.6, WF)], mess=[(19, 37, 10.0, 3.2, 10), (19, 37, WF, 3.2, 9), (40, 84, 10.0, 7.9, 12.4), (90, 148, 10.0, 7.9, 12.4), (40, 84, WF, 7.9, 12.4)]))
DOORS = ((47.0, 11.7, 1.3, 1.1, 1), (66.0, 15.0, 1.2, 1.1, 1), (78.0, 11.7, 1.2, 1.2, 1), (100.0, 11.6, 1.4, 1.2, 1), (126.0, 9.6, 1.3, 1.2, 1), (54.0, 15.0, 1.2, 1.1, -1), (72.0, 11.8, 1.4, 1.2, -1), (93.0, 9.4, 1.3, 1.2, -1), (118.0, 11.6, 1.3, 1.1, -1), (30.0, 11.6, 1.2, 1.1, -1), (24.0, 11.6, 1.2, 1.1, 1))


def cut(p, s):
    """The square openings cut in her sides before she was sunk."""
    d, y = dist(p), p[:, 1]; return np.max([np.minimum(u - np.abs(d - a), v - np.abs(y - b)) for a, b, u, v, e in DOORS if e == s] + [np.full(len(p), -9.0)], 0)


def twin3(el=0.2):
    """The twin 3-inch mount, open: its stand, the carriage with the loaders, two barrels, the seats."""
    g, k = C["grey"], C["black"]; P = [lathe([(1.3, 0), (1.3, 0.16), (0.8, 0.3), (0.7, 0.9), (0.95, 0.95), (0.95, 1.05)], g, seg=16), refine(box(2.2, 0.5, 2.6, g), 1.2).T(0, 1.0, -0.3), box(3.4, 0.1, 1.5, k).T(0, 1.02, -0.4)]
    for e in (-1, 1):
        P += [refine(box(0.2, 1.1, 1.3, g), 1).T(e * 0.95, 1.4, 0), rifle(C, 3.9, 0.04, 0.13, el, seg=9).T(e * 0.42, 2.1, 0.4), refine(box(0.55, 0.9, 1.1, g), 1).R(-el, 0, 0).T(e * 0.42, 1.75, -0.6), box(0.5, 0.08, 0.5, k).T(e * 1.45, 1.35, 0.1), box(0.5, 0.6, 0.08, k).T(e * 1.45, 1.4, -0.15), tube([(e * 1.45, 1.35, 0.1), (e * 1.0, 1.1, 0.0)], 0.06, k, seg=5)]
    P.append(refine(cyl(0.12, 0.12, 2.0, g, seg=8), 1.2).R(0, 0, P2).T(1.0, 2.1, 0.1)); return keep(P)


def reel(r=1.15, w=1.5):
    """The large cable reel on her deck."""
    g, k = C["grey"], C["black"]; P = [refine(cyl(r * 0.45, r * 0.45, w, k, seg=14), 1.0).R(0, 0, P2).T(w / 2, r + 0.25, 0)] + [box(0.14, r + 0.35, 0.16, g).R(e * 0.35, 0, 0).T(s * (w / 2 + 0.2), 0, -e * 0.42) for s in (-1, 1) for e in (-1, 1)] + [cyl(0.1, 0.1, w + 0.7, k, seg=8).R(0, 0, P2).T(w / 2 + 0.35, r + 0.25, 0)]
    for s in (-1, 1): P += [lathe([(r, -0.05), (r, 0.05), (r * 0.8, 0.05), (r * 0.8, -0.05), (r, -0.05)], g, seg=22, axis="z").R(0, P2, 0).T(s * w / 2, r + 0.25, 0)] + [bar((s * w / 2, r + 0.25 + 0.15 * math.cos(t), 0.15 * math.sin(t)), (s * w / 2, r + 0.25 + r * 0.9 * math.cos(t), r * 0.9 * math.sin(t)), 0.2, 0.08, g) for t in np.linspace(0.3, 0.3 + 2 * math.pi, 7)[:-1]]
    return keep(P)


def boom_crane(h, reach, up, yaw):
    """One of the two big cranes: tub, revolving house, A-frame and lattice jib."""
    g, s = C["grey"], C["sup"]; m = [refine(cyl(2.0, 1.9, h, s, seg=20), 1.8), refine(box(3.6, 2.8, 4.6, s), 1.8).T(0, h, -0.6), box(1.2, 1.0, 0.08, DARK).T(-0.9, h + 1.4, 1.72), cyl(2.15, 2.15, 0.25, C["black"], seg=20).T(0, h - 0.2, 0)]; a = np.array([0, h + 0.6, 1.6]); e = a + [0, reach * math.sin(up), reach * math.cos(up)]
    for k in (-1, 1): m += lattice(a + [0, k * 0.0, 0], e, 0.8, 0.35, (1, 0, 0) if k > 0 else (0, 1, 0), g, n=11, r=0.15)
    top = np.array([0, h + 6.4, -1.6]); m += [tube([(k * 1.4, h + 2.7, 0.6), tuple(top + [k * 0.4, 0, 0])], 0.14, g, seg=6) for k in (-1, 1)] + [tube([(k * 1.4, h + 2.7, -2.6), tuple(top + [k * 0.4, 0, 0])], 0.12, g, seg=6) for k in (-1, 1)] + [box(1.2, 0.3, 0.3, g).T(top[0], top[1] - 0.15, top[2])]
    m += [tube([tuple(top + [k * 0.3, 0, 0]), tuple(e + [k * 0.2, 0.1, 0])], 0.045, C["black"], seg=4) for k in (-1, 1)] + [tube([tuple(e), (0, e[1] - 2.0, e[2])], 0.045, C["black"], seg=4), box(0.5, 0.8, 0.4, C["black"]).T(0, e[1] - 2.7, e[2])]
    return keep(m).R(0, yaw, 0)


def hull(T, r, a, b, cut=None):
    """The shell, the decks, the wing walls, the stern, and what stands on them."""
    new = Y.NEW; P = Y.hull(a, b, 0.05, 21, cut=cut, cell=3.4); g, s, k, lo = C["grey"], C["sup"], C["black"], C["low"]; sides = (-1, 1)
    P.append(Y.plating(0.6, L - 0.3, UP, holes=[MOUTH, (H0 - 0.01, L, WX)], rot=0.04, seed=31, col=C["deck"]))
    if not new: P += Y.beams(3, W0, UP, 2.0, 0.28, n=3) + Y.beams(W0, MOUTH[0], UP, 2.4, 0.5, w=0.2, n=3) + Y.beams(MOUTH[0], L - 1, UP, 2.4, 0.3, holes=[(MOUTH[0], L, WX)], n=2)
    for d in (91.5, 105.0): P += [refine(box(2 * WX, 0.55, 2.6 if d > 100 else 5.2, C["iron"]), 2.2).T(0, MD - 0.55, zd(d))]                  # segments of the cover left in place
    # the helicopter deck on its girders and stanchions
    P.append(Y.plating(H0, H1, lambda d: HY, rot=0.05, seed=35, col=C["deck"], x=lambda d: 11.6)); P += Y.beams(H0 + 0.6, H1 - 0.3, lambda d: HY, 2.5, 0.7, w=0.22, x=lambda d: 11.6, n=3) + [refine(box(0.25, 0.8, H1 - H0, C["iron"]), 2.4).T(x, HY - 0.9, zd((H0 + H1) / 2)) for x in (-11.3, -WX, 0, WX, 11.3)]
    P += [box(0.24, HY - MD + 0.05, 0.24, g).T(e * x, MD - 0.05, zd(d)) for e in sides for x in (WX + 0.4, 11.2) for d in np.arange(H0 + 1, H1, 4.8)]
    # the wing walls at the stern, the transom under the well, the gate let down on its hinges
    y1 = float(Y.keel(L - 0.3)); w = W(L - 0.4, 10); ys = np.linspace(y1, WF, 5); v = [(e * W(L - 0.35, y), y, zd(L - 0.35)) for y in ys for e in (-1, 0, 1)]; f = [t for i in range(4) for j in (0, 1) for q in [i * 3 + j] for t in ((q, q + 3, q + 1), (q + 1, q + 3, q + 4))]; P.append(F(Mesh(v, f, C["low"]), 2))
    for e in sides:
        v = [(e * x, y, zd(L - 0.35)) for y in np.linspace(WF, UP(L), 5) for x in (WX, (WX + W(L - 0.35, y)) / 2, W(L - 0.35, y))]; f = np.array([t for i in range(4) for j in (0, 1) for q in [i * 3 + j] for t in ((q, q + 3, q + 1), (q + 1, q + 3, q + 4))]); P.append(F(Mesh(v, f if e > 0 else f[:, ::-1], C["hull"]), 2))
        P += [refine(box(0.35, 0.5, 9.0, k), 2.2).T(e * (WX - 0.3), 7.6 + 2.2 * q, zd(L - 5.0)) for q in range(3)] + [tube([(e * (WX - 0.2), 12.6, zd(L - 0.5)), (e * (WX - 0.4), WF - 0.5 if not new else 12.8, zd(L + (5.6 if not new else 0.3)))], 0.07, k, seg=5)]
    gate = merge([refine(box(2 * WX - 0.3, 7.0, 0.7, C["hull"]), 1.8)] + [box(0.3, 6.6, 0.4, C["iron"]).T(x, 0.2, 0.5) for x in np.linspace(-6.6, 6.6, 7)]); P.append(gate.R(0 if new else -P2 - 0.12, 0, 0).T(0, WF - 0.1, zd(L - 0.1)))
    # the two decks of the superstructure within the sides, its front and back
    for y, q in ((A1, 0.06), (A2, 0.05)): P.append(Y.plating(S0, S1, lambda d, y=y: y, holes=() if new else ((62.0, 64.6, -4.4, -1.8), (76.0, 78.4, 2.0, 4.6)), rot=q, seed=40 + int(y), col=C["deck"])); P += [] if new else Y.beams(S0 + 1, S1, lambda d, y=y: y, 2.3, 0.26, n=3)
    fr = [(-0.6, 0.6, MD + 0.1, MD + 2.1), (-8.5, -7.4, MD + 0.1, MD + 2.1), (7.4, 8.5, MD + 0.1, MD + 2.1), (-4.6, -3.5, A1 + 0.1, A1 + 2.1), (3.5, 4.6, A1 + 0.1, A1 + 2.1)]
    for d, dd in ((S0, fr), (S1, fr[1:3] + fr[3:])):
        m = Y.bulk(d, MD - 0.2, A2, [] if new else dd, 45 + int(d), s, 0.04)
        if d == S0: m = [Mesh(q.v + np.stack([0 * q.v[:, 0], 0 * q.v[:, 0], 2.6 * (1 - (q.v[:, 0] / 12) ** 2)], 1), q.f, q.c) for q in m]
        P += m
    P.append(Y.floor(S0 - 2.7, S0 + 0.1, A2 - 0.02, lambda d: 12.0 * math.sqrt(max(0.02, 1 - (S0 - d) / 2.7)), (), C["deck"], step=0.6))
    for y in (7.9, 11.9): Y.row(T, 12, 36, y, 3.4, sc=0.85, skip=hole)
    for y in (8.4, 11.9, 14.9, 17.5): Y.row(T, 41, 83, y, 3.1, sc=0.9, skip=hole)
    Y.row(T, 90, 149, 11.9, 5.6, sc=0.85, skip=hole)
    P += bow(T, r) + upper(T, r) + aft(T, r); return P


hole = lambda d, s: False


def bow(T, r):
    P = []; g, k = C["grey"], C["black"]; new = Y.NEW
    P += Y.house(T, 27.0, S0 + 0.4, 7.6, UP(30) - 0.6, A1 + 0.4, (0.5, 0.5, 2.1, 3.2), doors=(31.0,), rot=0.05, seed=48, round_=True, back=False) + [Y.floor(26.0, S0 - 0.6, A1 + 0.4, lambda d: min(10.2, W(d, MD) - 0.4), (), C["deck"], step=2.4)] + ([] if new else Y.beams(27, S0 - 1, A1 + 0.4, 2.2, 0.22, x=lambda d: min(10, W(d, MD) - 0.5), n=2))
    P += [box(0.16, A1 + 0.45 - UP(d), 0.16, g).T(e * min(9.9, W(d, MD) - 0.6), UP(d) - 0.05, zd(d)) for e in (-1, 1) for d in (26.6, 30.4, 34.2)]
    for e in (-1, 1):
        if new or e > 0: P += [refine(lathe([(2.5, 0), (2.5, 1.0), (2.42, 1.0), (2.42, 0)], C["sup"], seg=22), 1.4).T(e * 6.2, A1 + 0.38, zd(31.4)), twin3(0.12 if new else 0.3).R(0, e * (0.0 if new else 0.5), 0).T(e * 6.2, A1 + 0.39, zd(31.4))]
        T.put("anchor", 9.0, e * (W(9.0, 12.4) + 0.3), 11.0, 0.0, s=1.1); T.put("capstan", 14.0, e * 2.0, UP(14), 0.0, s=1.05)
        P.append(refine(tube([(e * 2.0, UP(14) + 0.5, zd(13.2)), (e * 2.0, UP(10) + 0.12, zd(10)), (e * (W(8.0, 15.5) - 0.4), UP(8) + 0.12, zd(8))], 0.15, k, seg=7), 1.6))
        for d in (5.6, 11.5, 22.0): T.put("bitts", d, e * (W(d, UP(d) - 0.2) - 1.1), UP(d), 0.0)
        P += Y.rail(Y.edge(1.6, 33.5, UP, e, 0.2, n=12), 36 + e, 0.35, post=2.0) + Y.ladder((e * 7.0, UP(26) + 0.05, zd(24.4)), (e * 7.0, A1 + 0.4, zd(26.2)), 0.8)
    if not new: P.append(reel().R(0, 0.5, 0).T(-1.2, UP(21.0) - 0.02, zd(21.0)))
    P += [refine(box(1.7, 0.7, 1.7, g), 1.2).T(0.6 if new else 3.4, UP(18) - 0.03, zd(18.0)), tube([(0, UP(1.2), zd(1.4)), (0, UP(1.2) + 5.0, zd(1.0))], 0.06, g, seg=5)]
    return P


def upper(T, r):
    """What stands over the flush sides: house, pilothouse, mast, funnels, boats."""
    P = []; new = Y.NEW; g, s, k = C["grey"], C["sup"], C["black"]; w = (0.55, 0.55, 1.6, 2.7)
    for i, (a, b, x, y0, y1, fw) in enumerate(((42.0, 70.0, 8.4, A2, A3, w), (44.0, 57.0, 7.2, A3, A4, (1.0, 0.85, 1.6, 1.42)))):
        P += Y.house(T, a, b, x, y0 - 0.04, y1, w, doors=(a + 5.0, b - 4.0), fwin=fw, bdoors=(0.0,), rot=0.05, seed=60 + 7 * i, round_=i == 0) + [Z(Y.floor(a - 0.8, b + 0.6, y1, lambda d, x=x: x + 0.7, () if new or i else ((62.0, 64.2, -2.6, -0.4),), C["deck"], step=2.4), 0.05, 66 + i)]
        if not new: P += Y.beams(a, b, y1, 2.2, 0.2, x=lambda d, x=x: x, n=2)
        for e in (-1, 1): P += Y.rail([(e * (x + 0.6), y1, zd(d)) for d in np.linspace(a - 0.6, b + 0.4, 7)], 91 + 3 * i + e, 0.35, post=2.0)
    for e in (-1, 1):                                                                             # the wings of the bridge, the sides of the 02 deck
        P += [refine(box(4.0, 0.14, 4.4, C["deck"]), 1.8).T(e * 9.6, A3 - 0.12, zd(46.4)), refine(box(4.0, 1.1, 0.08, s), 1.6).T(e * 9.6, A3, zd(44.25)), refine(box(0.08, 1.1, 4.4, s), 1.6).T(e * 11.6, A3, zd(46.4)), tube([(e * 11.2, A3 - 0.1, zd(46.4)), (e * 11.6, A2 + 0.02, zd(46.4))], 0.1, g, seg=6)]
        P += Y.rail(Y.edge(S0 + 0.5, S1 - 0.6, lambda d: A2, e, 0.2, n=14), 100 + e, 0.35, post=2.1) + [lamp(C, 0.45).T(e * 10.8, A3, zd(47.6))]
        P += Y.ladder((e * 9.1, A2, zd(68.5)), (e * 9.1, A3, zd(66.6)), 0.7)
        if new: T.put("boat", 77.5, e * 10.6, A2 + 1.0, 0.0, s=0.9); P += [m for q in (-3.0, 3.0) for m in (box(0.3, 1.6, 0.3, g).T(e * 10.6, A2, zd(77.5 + q)), tube([(e * 9.0, A2, zd(77.5 + q)), (e * 9.0, A2 + 2.6, zd(77.5 + q)), (e * 10.8, A2 + 3.6, zd(77.5 + q))], 0.13, s, seg=6))]
        else: P += [tube([(e * 9.0, A2 - 0.05, zd(77.5 + q)), (e * 9.0, A2 + 2.6, zd(77.5 + q)), (e * 10.8, A2 + 3.4, zd(77.5 + q))], 0.13, s, seg=6) for q in (-3.0, 3.0)]
    P += [refine(box(1.3, 1.1, 1.0, g), 1).T(0, A4 - 0.02, zd(49.0)), lamp(C, 0.4).T(3.0, A4, zd(47.0)), lamp(C, 0.4).T(-3.0, A4, zd(47.0))]
    mt = 41.0 if new else A4 + 3.0; P += Y.mast(55.0, A4 - 0.05, mt, 0.42, tree=(9.0, 3.6) if new else None, rungs=new) + [tube([(e * 2.4, A3, zd(60.5)), (e * 0.2, min(mt - 0.5, 33.0), zd(55.4))] if new else [(e * 2.4, A3 - 0.05, zd(60.5)), (e * 1.7, A3 + 3.4, zd(58.9))], 0.2, s, seg=7) for e in (-1, 1)]
    if new: P += [refine(box(3.0, 0.32, 2.6, g), 1.4).T(0, 30.2, zd(55.0)), refine(box(3.4, 1.5, 0.16, k), 1.4).R(0, 0.5, 0).T(0, 31.0, zd(54.2)), refine(box(2.2, 1.0, 0.16, k), 1.4).R(0, -0.4, 0).T(0, 36.4, zd(55.0) + 0.6), tube([(0, 40.9, zd(55)), (0, 43.0, zd(55))], 0.06, g, seg=5)] + [tube([(e * 3.4, A4 + 9.0, zd(55)), (e * 6.4, A4, zd(56.4))], 0.03, k, seg=4) for e in (-1, 1)]
    for d, x in ((74.0, 7.6), (82.0, -7.6)): P += [m.T(x, 0, 0) for m in Y.funnel(d, A2 - 0.05, 1.35, 1.75, 7.6 if new else 6.4, 0.5, bands=((6.4, 7.6, k),) if new else (), rot=0.12, seed=70 + int(d))] + [refine(box(3.6, 1.2, 4.4, s), 1.6).T(x, A2 - 0.04, zd(d))]
    P += [refine(box(5.0, 2.3, 6.0, s), 1.8).T(0, A2 - 0.04, zd(77.0)), refine(cyl(1.5, 1.5, 1.0, s, seg=18), 1.4).T(0, A2 + 2.2, zd(77.0))]
    for x, d in ((3.2, 72.8), (-3.2, 72.8), (3.4, 82.2)): T.put("cowl", d, x, A2, math.pi, s=1.0)
    return P


def aft(T, r):
    P = []; new = Y.NEW; g, s, k = C["grey"], C["sup"], C["black"]
    for (d, x, yaw, up) in ((92.0, 10.0, math.pi - 0.12 if new else math.pi + 0.5, 0.16 if new else 0.02), (99.5, -10.0, math.pi + 0.14 if new else math.pi - 0.42, 0.24 if new else 0.05)):
        P.append(boom_crane(4.6, 17.0, up, yaw).T(x, MD - 0.05, zd(d)))
    for e in (-1, 1):
        P += Y.rail(Y.edge(S1 + 3.5, H0 - 0.5, UP, e, 0.2, n=9), 110 + e, 0.35, post=2.1) + Y.rail(Y.edge(H1 + 0.4, L - 0.6, UP, e, 0.2, n=5), 114 + e, 0.35, post=2.1) + Y.rail([(e * (WX + 0.15), MD, zd(d)) for d in np.linspace(S1 + 4, H0 - 0.4, 8)], 118 + e, 0.4, post=2.1)
        for d in (87.4, 106.6, 145.0, 151.6): T.put("bitts", d, e * (W(d, MD) - 1.0), MD, 0.0)
        T.put("winch", 146.6, e * 9.4, MD, 0.0 if e > 0 else math.pi, s=0.8); T.put("winch", 103.4, e * 9.8, MD, 0.0, s=0.75)
        P += [refine(box(1.2, 0.9, 2.0, g), 1.2).T(e * 9.6, MD - 0.02, zd(d)) for d in (86.6, 149.6)] + [box(0.9, 0.07, 30.0, k).T(e * 12.0, HY - 0.35, zd(125.5))] + [bar((e * 11.5, HY - 0.3, zd(d)), (e * 12.5, HY - 0.3, zd(d)), 0.1, 0.1, k) for d in np.arange(H0 + 0.6, H1, 3.0)]
    # the marks on the helicopter deck
    if new:
        c = C["white"]; q = lambda a, b, w=0.35: bar(a, b, 0.05, w, c, 6); yy = HY + 0.06; P += [q((-10.8, yy, zd(d)), (10.8, yy, zd(d))) for d in (H0 + 1.4, H1 - 1.2)] + [q((e * 10.8, yy, zd(H0 + 1.4)), (e * 10.8, yy, zd(H1 - 1.2))) for e in (-1, 1)] + [q((e * 10.6, yy, zd(H0 + 1.6)), (-e * 10.6, yy, zd(H1 - 1.4))) for e in (-1, 1)] + [q((0, yy, zd(H0 + 1.6)), (0, yy, zd(H1 - 1.4)))]
        P.append(lathe([(3.4, 0.0), (3.8, 0.0), (3.8, 0.06), (3.4, 0.06)], c, seg=36).T(0, HY + 0.02, zd((H0 + H1) / 2)))
    P += Y.twin(136.0, 4.6, 2.2, 1.95, 4) + [m.T(e * 4.6, 0, 0) for e in (-1, 1) for m in Y.rudder(140.4, 0.7, 3.6, 3.0, t=0.24)]
    return P


# ── Inside ───────────────────────────────────────────────────────────────────
def well(T, r):
    """The well deck: its floor with the timber battens, its walls with their doors, fenders, the control gallery."""
    P = []; g, k, n, wd = C["grey"], C["black"], C["in"], C["wood"]
    P.append(Y.plating(9.5, L - 0.4, lambda d: WF, rot=0.03, seed=300, col=C["iron"])); P += Y.beams(18, 138, lambda d: WF, 2.6, 0.35, n=2)
    for s in (-1, 1):
        al = lambda d: (L - 0.4 - d) if s > 0 else (d - W0); dd = [d for d in np.arange(W0 + 8, L - 6, 19.0)]
        P.append(corrode(wall(*Y.side(s * WX, W0, L - 0.4, s), WF, MD - 0.02, [(al(d + 3 * s), 1.15, 0.95, 2.0) for d in dd] + [(al(d + 6 + 3 * s), 4.75, 0.95, 2.0) for d in dd[:-1]], C["iron"], 2.4), 0.04, 310 + s, cell=3.4, fine=1.4))
        P += [refine(box(0.16, 0.3, 14.0, wd), 2.5).T(s * (WX - 0.09), y, zd(d)) for y in (7.4, 9.0) for d in np.arange(W0 + 9, L - 8, 16.0)]
        P += [refine(box(1.0, 0.1, 40.0, g), 2.4).T(s * (WX - 0.5), 11.4, zd(66.0))] + [bar((s * WX, 10.7, zd(d)), (s * (WX - 0.95), 11.4, zd(d)), 0.1, 0.1, k) for d in np.arange(48, 86, 5.0)] + Y.rail([(s * (WX - 0.95), 11.48, zd(d)) for d in np.linspace(46.5, 85.5, 8)], 320 + s, 0.3, post=2.1)
        for d in (12.0, 60.0, 96.0, 112.0, 130.0, 145.0):
            if d > W0: P += Y.bulk(d, WF, MD - 0.05, [(-WX - 0.02, WX + 0.02, WF - 1, MD + 1), (-10.6, -9.6, WF + 0.1, WF + 2.1), (9.6, 10.6, WF + 0.1, WF + 2.1), (-10.6, -9.6, 10.1, 12.1), (9.6, 10.6, 10.1, 12.1)], 330 + int(d), n, frame=False) if s > 0 else []
    P += [box(0.35, 0.09, 11.4, wd).T(x, WF + 0.02, zd(d + r.uniform(-0.1, 0.1))) for x in np.linspace(-6.0, 6.0, 9) for d in np.arange(W0 + 8, L - 6, 11.7) if r.random() > 0.14]
    P += Y.bulk(W0, WF, MD - 0.05, [(-1.2, 1.2, WF + 0.1, WF + 2.3), (-10.4, -9.2, 10.1, 12.1), (9.2, 10.4, 10.1, 12.1), (4.6, 5.7, 10.1, 12.1)], 350, C["iron"])
    P += Y.tubes(W0 + 1, H0, lambda d: MD, (3.0, -3.0, 6.4, -6.4), 0.14) + Y.cables(r, 26, W0 + 2, H1, 6.0, lambda d: MD - 0.5, (0.6, 2.6)) + [Y.drift(W0 + 0.5, L - 1.5, WF + 0.03, lambda d: WX - 0.2, 360, 0.3)]
    for _ in range(34): d, x = r.uniform(W0 + 3, L - 6), r.uniform(-6, 6); P.append(refine(box(r.uniform(0.6, 3.0), 0.09, r.uniform(0.3, 1.0), (wd, g, k)[r.integers(3)]), 1.4).R(r.normal(0, 0.1), r.uniform(0, 6), r.normal(0, 0.1)).T(x, WF + r.uniform(0.15, 0.35), zd(d)))
    return P


def rooms(T, r):
    """The corridors and rooms of the superstructure, the bridge."""
    P = []; n, g, k = C["in"], C["grey"], C["black"]
    for y, a, b, x in ((MD, S0 + 2, S1 - 1, 5.6), (A1, S0 + 2, S1 - 1, 5.6), (A2, 43.0, 69.5, 3.4)):
        lim = 8.3 if y == A2 else 12.6; P += [Y.partition(a, b, x, y, 2.55, np.arange(a + 2.6, b, 5.2), s, 370 + s + int(y)) for s in (-1, 1)] + ([Y.partition(a, b, 1.1, y, 2.55, np.arange(a + 5.0, b, 7.8), s, 380 + s + int(y)) for s in (-1, 1)] if y < A2 else [])
        for i, d in enumerate(np.arange(a + 5.2, b - 2, 5.2)):
            for s in (-1, 1): p, q = sorted((s * x, s * min(lim, W(d, MD) - 0.1))); P.append(corrode(wall((p, zd(d)), (q, zd(d)), y, y + 2.55, [], n, 2.4), 0.05, 390 + i + 20 * s + int(y), cell=3.0, fine=1.4))
        P += Y.mess(r, a, b, y, x + 0.4, lim, p=0.6) + Y.cables(r, 26, a, b, lim - 1, lambda d, y=y: y + 2.4) + Y.tubes(a, b, lambda d, y=y: y + 2.55, (0.7, -0.7, x + 0.6, -x - 0.6), 0.08) + [Y.drift(a, b, y + 0.02, lambda d, q=lim: min(q, W(d, MD) - 0.2), 400 + int(y), 0.22, [(61.5, 65.1, 5.0), (75.5, 78.9, 5.0)] if y == A1 else (), step=2.4)]
        for i, d in enumerate(np.arange(a + 2.0, b - 3, 10.4)):
            for s in (-1, 1): T.put("bed", d, s * (x + 1.5), y + 0.03, 0.0 if i % 2 else math.pi); T.put("washstand", d + 1.4, s * (min(lim, W(d, MD)) - 0.5), y + 0.03, -s * math.pi / 2)
    y = A3 + 0.02; T.put("liner_telegraph", 47.4, 1.8, y, math.pi); T.put("liner_telegraph", 47.4, -1.8, y, math.pi)
    P += [cyl(0.28, 0.34, 1.0, g, seg=12).T(0, y, zd(47.6)), lathe([(0.42, -0.04), (0.5, 0), (0.42, 0.04)], C["brass"], seg=16, axis="z").T(0, y + 1.15, zd(47.2) - 0.75), refine(box(1.2, 1.1, 0.7, g), 1).T(4.4, y, zd(46.4)), refine(box(1.2, 1.1, 0.7, g), 1).T(-4.4, y, zd(46.4)), refine(box(2.2, 0.95, 1.2, C["wood"]), 1.1).T(-4.2, y, zd(54.6)), Y.drift(44.4, 56.6, A3 + 0.02, lambda d: 7.0, 420, 0.14, step=2.0)]
    P.append(corrode(wall((-7.1, zd(52.4)), (7.1, zd(52.4)), A3, A4 - 0.02, [(5.0, 1.05, 0.9, 2.0), (10.4, 1.05, 0.9, 2.0)], n, 2.0), 0.05, 422, cell=3.0, fine=1.3)); return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole", "winch", "cowl")
LAY = Lay(L, math.radians(-2.5), 0.0, L / 2, 300, trim=0.006, warp=0.1)


def flag(c=((0.62, 0.16, 0.15), (0.78, 0.77, 0.72), (0.14, 0.19, 0.4))):
    """The flag that divers keep flying on her: thirteen stripes and the canton, waving, with its pole."""
    nu, nv, w, h = 16, 13, 1.9, 1.1; P = []
    for j in range(nv):
        for a, b, k in ((0.0, 0.42, c[2] if j > 5 else c[(nv - 1 - j) % 2]), (0.42, 1.0, c[(nv - 1 - j) % 2])):
            u = np.linspace(a, b, 7); f = lambda t: 0.16 * np.sin(t * 7.0) * (0.3 + t); v = [(e * 0.035 + float(f(t)), (j + q) * h / nv - 0.12 * t * t, -0.05 - t * w) for e in (-1, 1) for t in u for q in (0, 1)]; n = 14
            P.append(Mesh(v, [t for i in range(6) for q in [2 * i] for t in ((q, q + 1, q + 2), (q + 1, q + 3, q + 2), (n + q, n + q + 2, n + q + 1), (n + q + 1, n + q + 2, n + q + 3))], k))
    return merge(P)


def wreck():
    global hole
    Y.mode(False); r = np.random.default_rng(2002); hole = lambda d, s: bool(cut(np.array([[s * W(d, 12), y, zd(d)] for y in (8.4, 11.9, 14.9)]), s).max() > -1.0); T, Tg = Things(L, LAY, LAY.turn, OUT), Things(L, Lay(L, 0, 0, L / 2, 1, warp=0), _q(0.0, 0), OUT)
    h, i = Y.section(T, r, hull, dict(slim=0.05), 0.0, L, 0, cut, ()); LAY.rest(h.v[h.v[:, 1] < 4], 0.9, 1.0); h.v, i.v = LAY(h.v), LAY(i.v); print("lift", round(LAY.lift, 2))
    g = keep(Y.scraps(r, 16, 20, 150, (19, 4.5), 700, 0.35, (1.0, 3.2), ("hull", "deck", "grey"), 0.7) + Y.scraps(r, 12, 20, 150, (-19, 4.5), 740, 0.35, (1.0, 3.0), ("sup", "hull", "deck"), 0.7))
    p = LAY(np.array([[2.4, UP(12), zd(12.0)]]))[0]; po = tube([(p[0], p[1] - 0.1, p[2]), (p[0], p[1] + 3.6, p[2])], 0.05, C["grey"], seg=6); fl = flag(); fl.T(p[0], p[1] + 2.4, p[2])
    out = [("hull_section", h), ("interior", i), ("debris_field", g, "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    out[0] = ("hull_section", merge([h, po])); return out, [("flag", fl, "life")], (T, Tg)


# ── In service ───────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1980); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L - 0.02); P = Y.waterline(Y.waterline(P[:2], WL - 0.3), WL + 0.7) + P[2:]
    P += [Y.plating(W0, L - 0.4, lambda d: WF, col=C["iron"], x=lambda d: WX)] + [F(box(0.1, MD - WF, L - W0 - 0.4, C["iron"]), 6).T(e * WX, WF, zd((W0 + L) / 2)) for e in (-1, 1)] + steel_doors(T, C)
    P += numbers()
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit


def numbers():
    """The 32 on her bow."""
    G = {"3": "0,1,.7,1 .7,1,1,.8 1,.8,.7,.52 .3,.52,.7,.52 .7,.48,1,.25 1,.25,.7,0 .7,0,0,0", "2": "0,.8,.25,1 .25,1,.75,1 .75,1,1,.75 1,.75,0,0 0,0,1,0"}; old = Y.GL; Y.GL = old | G; P = [m for s in (-1, 1) for m in Y.name("32", 13.0, lambda d: 11.3 + UP(d) - UP(14), 2.4, s, C["white"], 0.2, 0.19)]; Y.GL = old; return P
