"""
The Lusitania, whole (mode(True)) as she sailed for Cunard, or as the collapsed wreck. Used by Q187425_lusitania.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile and decks after the published deck plans and photographs of the ship: the hull flush from the stem, the boat deck from the bridge to the engine
hatch, the second-class house aft, four raked funnels, flat-topped ventilators. The wreck after the surveys and the dive reports: on her starboard side,
slumped to about half her beam, in two parts; the bow, the best preserved, with its chains and capstans; the port side fallen over the decks, boilers in
view, the bridge and the docking bridge on the seabed on the side the decks face; nets; one screw left of four. Where the hull breaks, how much each part
has sunk, the nets and the rooms are a reasonable reconstruction, not a survey. She is the grave of some 1,200 people: nothing of theirs is shown.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall, torn_plate, bent_frame, refine, tear
from yardkit import Yard, Lay, Nets, keep, screw, lattice, davit

L, B, WL = 239.9, 26.8, 10.2
O_, G_, E_, D_, C_, B_, A_, RF = 5.6, 8.2, 10.8, 13.4, 16.0, 18.7, 21.4, 24.0            # orlop, lower, main, upper decks; C: shelter deck; B: promenade; A: boat deck; the roofs
FUN = (69.0, 95.0, 121.0, 147.0)
BR, S0, S1, T0, T1 = 44.0, 43.0, 180.0, 183.5, 218.0                                     # bridge, the long house, the second-class house
H1 = [(20.0, 23.5, 1.9), (29.0, 33.0, 2.2)]; ENG = (156.0, 170.0, 2.6)
CAS = [(d - 4.0, d + 4.0, 3.0) for d in FUN]; DOME = (106.0, 113.0, 4.0)                   # the well of the dining saloon
SPLIT = 131.5
BOATS = (59.0, 70.5, 82.0, 93.5, 117.0, 128.5, 140.0, 151.5, 163.0); BOATS2 = (192.0, 206.0)
C_NEW = dict(hull=(0.045, 0.045, 0.05), low=(0.36, 0.1, 0.07), deck=(0.6, 0.5, 0.36), sup=(0.88, 0.87, 0.83), buff=(0.55, 0.42, 0.25), black=(0.05, 0.05, 0.055), grey=(0.45, 0.45, 0.43), wood=(0.45, 0.3, 0.17), fun=(0.66, 0.2, 0.09), brass=(0.62, 0.48, 0.2), white=(0.88, 0.87, 0.83), gold=(0.72, 0.56, 0.22))
C_OLD = dict(hull=(0.43, 0.38, 0.31), low=(0.4, 0.32, 0.25), deck=(0.41, 0.35, 0.27), sup=(0.52, 0.48, 0.4), buff=(0.45, 0.39, 0.29), black=(0.33, 0.28, 0.22), grey=(0.42, 0.37, 0.3), wood=(0.34, 0.27, 0.19), fun=(0.45, 0.34, 0.25), brass=(0.48, 0.4, 0.22), white=(0.55, 0.51, 0.43), gold=(0.45, 0.4, 0.3))
Y = Yard(L, B, C_, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.2, 3.5, 25], [6.5, 2.6, 0.8, 0.0]), rise=(0.93, 0.988, 9.5), sheer=(2.6, 1.2), ent=(88, 66), entp=(1.3, 0.92), enty=(2.5, 19.0),
         run=(0.62, 2.3, 0.2, 0.66), runy=(5.0, 14.0), bilge=(4.2, 1.8), full=(1.8, 7.0), rows=[0, 1.5, 3.4, 5.3, 7.2, 9.1, 11.0, 12.9, 14.8, 16.6, 18.8, 21.5], plate=9.6)
Y.counter(19.0, 6.5, 9.0, 17.0)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(Y.deck_at(d)) - C_
up = lambda y: (lambda d: y + sh(d))
BOW = 47.0                                                                                # up to here the hull is plated to the promenade deck
Y.top = lambda d: (B_ + sh(d) + (1.05 if d < 8 else 0.05)) if d < BOW else C_ + sh(d) + 0.05
wd = lambda y, less=0.05: (lambda d: max(0.05, W(d, y) - less))
hb = lambda d: max(0.05, min(W(d, C_), 11.9) - 0.1)
HOUSES = [(47.0, 58.0, 5.4, 2.6), (74.0, 90.0, 5.6, 2.6), (99.5, 116.5, 6.4, 2.9), (125.5, 142.5, 5.8, 2.7), (151.5, 155.0, 4.6, 2.5), (171.0, 178.5, 5.2, 2.6)]


def ends(T, r):
    P = [Y.level(0.5, BOW + 3, up(B_), H1, 0.2, 31), Y.level(S1 - 40, L - 0.4, up(C_), [(221.5, 225.0, 1.9)], 0.24, 32)]; b = up(B_); c = up(C_)
    for a, e, w in H1: P += Y.coaming(a, e, w, b((a + e) / 2), 0.85)
    P += Y.coaming(221.5, 225.0, 1.9, c(223), 0.8)
    if Y.NEW: T.put("windlass", 9.5, 0, b(9.5), 0.0, s=1.15)
    for s in (-1, 1):
        for a, e, y in ((8, BOW, b), (T1 + 0.5, L - 1.4, c)): P += Y.rail(Y.edge(a, e, y, s, n=14), 34 + s + int(a), 0.6)
        for d, y in ((11.0, b), (17.0, b), (36.0, b), (228.0, c), (234.0, c)): T.put("bitts", d, s * (W(d, B_) - 1.2), y(d), 0.0)
        for d, x, y in ((14.0, 2.4, b), (26.0, 3.6, b), (227.0, 3.0, c), (232.0, 0.0, c)): T.put("capstan", d, s * x, y(d), 0.0)
        for d, x in ((25.4, 2.4), (34.8, 2.6)): T.put("winch", d, s * x, b(d), math.pi / 2, s=0.95)
        P.append(F(tube([(s * 1.1, b(9.5) + 0.6, zd(10)), (s * 1.4, b(7) + 0.2, zd(7)), (s * 1.5, b(5.4) + 0.14, zd(5.2))], 0.17, C["black"], seg=6)))
        if Y.NEW or s < 0: T.put("anchor", 6.6, s * (W(6.6, 17.0) + 0.28), 14.6, 0.0, s=1.1)
        P.append(F(lathe([(0.35, -0.12), (0.62, 0), (0.35, 0.14)], C["black"], seg=12)).R(0, 0, math.pi / 2).T(s * (W(6.6, 18.4) + 0.02), 18.6, zd(6.6)))
    P.append(F(tube([(0, b(4), zd(4.4)), (0, b(4) + 3.0, zd(4.0)), (0, b(4) + 4.2, zd(1.4)), (0, b(4) + 3.9, zd(0.0))], 0.17, C["buff"], seg=6)))
    k = C["low"]; z0 = zd(L - 9.0); ru = [(0, 0.6), (5.6, 0.7), (6.2, 2.0), (6.0, 5.6), (4.6, 8.0), (0, 8.2)]; n = len(ru)                    # the balanced rudder, wholly under water
    v = [(e, q, z0 - z) for e in (-0.35, 0.35) for z, q in ru]; P.append(F(Mesh(v, [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)] + [t for i in range(n) for j in [(i + 1) % n] for t in ((i, n + i, j), (j, n + i, n + j))], k), 1.6)); P += [F(box(0.8, 7.0, 1.2, k), 2).T(0, 3.4, zd(L - 9.6))]
    for s in (-1, 1):                                                                     # four screws; three were blasted off in 1982
        for x, y, d in ((3.0, 3.7, 228.0), (8.4, 4.4, 214.0)):
            P += [F(tube([(s * x, y, zd(d + 1.2)), (s * x, y, zd(d - 5)), (s * min(x, W(d - 16, y) + 0.4), y + 0.1, zd(d - 16))], 0.55, k, seg=10), 2.2), F(tube([(s * x, y, zd(d - 1.4)), (s * x * 0.45, y + 2.6, zd(d - 1.8))], 0.34, k, seg=6), 1.6)]
            P.append(screw(2.55, 4, C["brass"]).T(s * x, y, zd(d)) if Y.NEW or (s < 0 and x > 5) else F(cyl(0.42, 0.5, 0.9, k, seg=10)).R(math.pi / 2, 0, 0).T(s * x, y, zd(d) - 0.6))
    return P


def upper(T, r):
    """As she sailed: promenade deck, boat deck, houses, bridge, funnels, boats, ventilators."""
    P = []; q = lambda y: (lambda d: y + min(sh(d), 0.9)); w1 = (0.75, 0.95, 1.5, 2.4)
    P += [Y.level(BOW - 3.5, T1, q(B_), [], 0, 50, x=lambda d: W(d, C_) - 0.02), Y.level(S0 + 1.0, S1, q(A_), [], 0, 51, x=hb), Y.level(T0, T1 - 2, q(A_), [], 0, 52, x=lambda d: min(hb(d), 10.8))]
    P += Y.house(T, 62.0, 178.0, 10.0, C_ + 0.1, B_, w1, (70.0, 100.0, 130.0, 160.0), seed=60) + Y.house(T, T0 - 2, 214.0, 8.4, C_ + 0.1, B_, w1, (190.0, 205.0), seed=61)       # the shelter deck, open along the sides aft
    P += Y.house(T, 52.0, 178.0, 8.9, B_ + 0.05, A_, w1, (66.0, 96.0, 126.0, 158.0), seed=62) + Y.house(T, T0 + 1, 214.0, 7.4, B_ + 0.05, A_, w1, (192.0, 207.0), seed=63)
    for s in (-1, 1):
        # the white side of B deck, solid forward, and the black arcade of the shelter deck
        ds = np.linspace(BOW - 0.1, 104.0, 40); v = [(s * (W(d, C_) + 0.02), y, zd(d)) for d in ds for t in [min(1, 0.35 + (d - BOW) / 9)] for y0, y1 in [(C_ + sh(d), B_ + 1.1 + min(sh(d), 0.9))] for y in (y0, y0 + (y1 - y0) * t * 0.5, y0 + (y1 - y0) * t)]; f = np.array([t for i in range(39) for j in (0, 1) for k in [3 * i + j] for t in ((k, k + 3, k + 1), (k + 1, k + 3, k + 4))]); P.append(Mesh(v, f if s > 0 else f[:, ::-1], C["sup"]))
        for d in np.arange(53.0, 103.0, 2.4): T.put("window", d, s * (W(d, C_) + 0.04), C_ + 0.9 + sh(d) * 0.9, s * math.pi / 2, s=(1.05, 1.0, 1.0))
        for a, b in ((104.0, 217.0),):
            ds = np.linspace(a, b, 40); v = [(s * (W(d, C_) + 0.02), y, zd(d)) for d in ds for y in (C_, C_ + 1.1)]; f = np.array([t for i in range(39) for k in [2 * i] for t in ((k, k + 2, k + 1), (k + 1, k + 2, k + 3))]); P += [Mesh(v, f if s > 0 else f[:, ::-1], C["hull"]), Mesh(np.array(v) - [s * 0.08, 0, 0], f[:, ::-1] if s > 0 else f, C["sup"])]
            P += [box(0.3, B_ - C_ - 1.0, 0.3, C["sup"]).T(s * (W(d, C_) - 0.12), C_ + 1.0, zd(d)) for d in np.arange(a + 0.2, b, 3.2)]
            P += Y.rail([(s * (W(d, C_) - 0.1), q(B_)(d), zd(d)) for d in np.linspace(a, b, 30)], 0)
        P += [cyl(0.07, 0.07, A_ - B_, C["sup"], seg=6).T(s * (hb(d) - 0.1), q(B_)(d), zd(d)) for d in np.arange(56, 178, 3.2)] + [cyl(0.07, 0.07, A_ - B_, C["sup"], seg=6).T(s * (min(hb(d), 10.8) - 0.1), q(B_)(d), zd(d)) for d in np.arange(T0 + 1, T1 - 2, 3.4)]
        P += Y.rail([(s * (hb(d) - 0.1), q(A_)(d), zd(d)) for d in np.linspace(53, S1, 34)], 0) + Y.rail([(s * (min(hb(d), 10.8) - 0.1), q(A_)(d), zd(d)) for d in np.linspace(T0, T1 - 2, 9)], 0)
        P.append(tube([(s * (W(d, C_ + sh(d) - 0.35) + 0.05), C_ + sh(d) - 0.35, zd(d)) for d in np.r_[np.linspace(2.5, 40, 16), np.linspace(44, 236, 50)]], 0.07, C["gold"], seg=4))
        for d in BOATS + BOATS2:
            x = hb(d) if d < 180 else 10.8; y = q(A_)(d); T.put("boat", d, s * (x + 0.75), y + 1.35, 0.0, s=(1.1, 1.05, 1.22)); P += [davit(s * (x - 0.35), y, zd(d + e), s, C["sup"], 3.9, 1.35, 0.12) for e in (-3.7, 3.7)]
            P.append(lathe([(0.0, -4.0), (0.75, -3.2), (1.0, 0), (0.75, 3.2), (0, 4.0)], C["grey"], seg=10, axis="z").S(1, 0.35, 1).T(s * (x - 1.6), y + 0.4, zd(d)))              # the collapsible under each boat
    for a, b, x, h in HOUSES + [(T0 + 5, 203.0, 5.0, 2.6)]:
        y = q(A_)((a + b) / 2); P += Y.house(T, a, b, x, y, y + h, (0.7, 0.85, 1.5, 2.0), (a + 1.6,), seed=70 + int(a)) + [box(2 * x + 0.5, 0.12, b - a + 0.5, C["deck"]).T(0, y + h, zd((a + b) / 2))]
    # the bridge over the curved front of the house
    n = 14; y0 = C_ + 0.0
    for lo, hi, x, dd in ((B_ + 0.9, A_ + 0.9, 11.6, 5.0), (A_ + 0.9, RF + 0.9, 7.4, 3.6)):
        a = np.linspace(-1, 1, n); p = [(x * q_, zd(S0 + dd * q_ ** 2 + (3.0 if lo > B_ + 1 else 0))) for q_ in a]
        for (xa, za), (xb, zb) in zip(p[:-1], p[1:]):
            P.append(wall((xa, za), (xb, zb), lo, hi, [], C["sup"], 3)); T.put("window", L / 2 - (za + zb) / 2 - 0.03, (xa + xb) / 2, lo + 1.0, math.atan2(-(zb - za), xb - xa) if False else -math.atan2(zb - za, xb - xa), s=(1.0, 0.9, 1.0))
        P.append(Mesh([(0, hi, zd(S0 + dd + 5))] + [(u, hi, w) for u, w in p], [(0, i, i + 1) for i in range(1, n)], C["deck"]))
    yb = RF + 0.9; P += [box(26.0, 0.16, 3.0, C["deck"]).T(0, yb, zd(48.6)), box(26.0, 1.05, 0.1, C["sup"]).T(0, yb + 0.1, zd(47.2))] + Y.house(T, 48.4, 53.0, 4.4, yb + 0.1, yb + 2.5, (0.7, 0.9, 1.5, 1.3), (51.5,), (0.75, 0.95, 1.5, 1.0), seed=90) + [box(9.4, 0.12, 5.2, C["sup"]).T(0, yb + 2.5, zd(50.7))]
    for s in (-1, 1): P += [box(1.7, 2.2, 1.8, C["sup"]).T(s * 12.1, yb + 0.1, zd(48.6))] + [cyl(0.1, 0.1, RF - A_, C["sup"], seg=6).T(s * x, A_ + 0.9, zd(48.8)) for x in (8.6, 12.4)]; T.put("window", 47.65, s * 12.1, yb + 1.1, 0.0)
    T.put("binnacle", 51.0, 0.0, yb + 2.62, 0.0)
    # funnels with their hoops, stays; flat-topped ventilators
    for k, d in enumerate(FUN):
        P += Y.funnel(d, A_ + 0.2, 2.85, 3.6, 22.2, 1.9, bands=((16.6, 22.2, C["black"]), (5.4, 5.65, C["black"]), (11.0, 11.25, C["black"])), seed=80 + k, seg=36)
        P += [tube([(s * 2.8, A_ + 18.0, zd(d) + e * 2.0 - 1.5), (s * 8.6, A_ + 0.3, zd(d) + e * 6.0)], 0.028, C["black"], seg=3) for s in (-1, 1) for e in (-1, 0, 1)]
        for s in (-1, 1):
            for e, x, h in ((-6.5, 4.6, 3.6), (6.3, 4.7, 3.6), (-5.2, 7.6, 2.4), (0.0, 7.4, 2.4), (5.2, 7.6, 2.4)): P += [cyl(0.72, 0.72, h, C["sup"], seg=12).T(s * x, A_ + 0.3, zd(d + e)), cyl(0.95, 0.95, 0.55, C["sup"], seg=12).T(s * x, A_ + 0.3 + h, zd(d + e))]
    for d, x, ln in ((109.5, 3.0, 6.0), (134.0, 2.6, 5.0), (163.0, 2.4, 9.0)): T.put("skylight", d, 0.0, A_ + (2.95 if d < 142 else 0.35), 0.0, s=(x / 1.55, 1.2, ln / 5.1))
    P += [box(5.6, 1.6, 15.0, C["sup"]).T(0, A_ + 0.05, zd(163.0))]
    P += [box(16.0, 0.2, 2.0, C["sup"]).T(0, A_ + 2.4, zd(214.5))] + [cyl(0.09, 0.09, 2.5, C["sup"], seg=5).T(x, A_, zd(214.5)) for x in (-7.5, -3, 3, 7.5)] + Y.rail([(-7.9, A_ + 2.6, zd(215.4)), (7.9, A_ + 2.6, zd(215.4))], 0) + Y.rail([(-7.9, A_ + 2.6, zd(213.6)), (7.9, A_ + 2.6, zd(213.6))], 0); T.put("binnacle", 214.5, 0.0, A_ + 2.6, math.pi)
    # masts
    for d, y, h, rk in ((32.0, up(B_)(32), 44.0, 4.6), (185.0, A_, 35.0, 3.8)):
        P += Y.mast(d, y, y + h, 0.48, rk)
        for s in (-1, 1): P += [tube([(s * 0.3, y + h * 0.7, zd(d + rk * 0.7)), (s * (W(d, C_) - 0.4), y + 0.1, zd(d + e))], 0.035, C["black"], seg=3) for e in (0.5, 2.5, 4.5, 6.5, 8.5)]
    P += [cyl(0.9, 0.9, 1.2, C["buff"], seg=14, caps=False).T(0, B_ + 19.0, zd(33.6)), cyl(0.9, 0.9, 0.08, C["buff"], seg=14).T(0, B_ + 19.0, zd(33.6)), tube([(0, B_ + 45.0, zd(36.4)), (0, up(B_)(1) + 1.2, zd(1.0))], 0.04, C["black"], seg=3)] + [tube([(x, B_ + 44.5, zd(36.5)), (x, B_ + 40.0, zd(110)), (x, A_ + 34.0, zd(188.7))], 0.022, C["black"], seg=3) for x in (-1, 1)] + [tube([(-1.3, y, zd(d)), (1.3, y, zd(d))], 0.07, C["buff"], seg=5) for y, d in ((B_ + 44.5, 36.5), (A_ + 34.0, 188.7))] + [cyl(0.07, 0.05, 6.0, C["sup"], seg=6).R(-0.25, 0, 0).T(0, C_ + sh(236), zd(236.5))]
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
HOLES = ((61.0, 9.0, 5.0, 4.4), (84.0, 8.0, 7.5, 5.0), (108.0, 11.0, 5.5, 3.4), (150.0, 7.0, 8.0, 4.6), (176.0, 11.0, 6.0, 3.6), (203.0, 9.0, 9.0, 4.4))      # where the plates of the port side have gone


def split(m, w=2.2):
    """What is missing where she has parted."""
    f = lambda p: w + 2.2 * (fbm(p, 0.24, 77, 3) - 0.5) * 2 - np.abs(dist(p) - SPLIT)
    near = np.abs(dist(m.v) - SPLIT)[m.f].min(1) < 12; a = Mesh(m.v, m.f[~near], m.c); b = Mesh(m.v, m.f[near], m.c); return merge([a, tear(refine(b, 1.3, lambda p: np.abs(f(p)) < 0.8), f, thick=0.0)])


def hull(T, r):
    n = lambda p, k: 1.1 * (fbm(p, 0.3, k, 3) - 0.5); hole = lambda p: np.maximum.reduce([1.0 - np.hypot((dist(p) - a) / u, (p[:, 1] - b) / w) + n(p, 12) for a, b, u, w in HOLES])
    P = Y.hull(0.02, L - 0.02, 0.36, 21, cut=lambda p, s: hole(p) if s > 0 else np.full(len(p), -9.0), cell=3.0, where=lambda p: 0.16 + 0.84 * sstep(40, 72, dist(p)) + 0.3 * sstep(180, 225, dist(p)))
    P += S.frames(3.5, 226, lambda d: max(1.5, float(Y.keel(d)) + 0.5), lambda d: C_ + sh(d) - 0.05, 1.7, C["black"], 0.3, skip=lambda d, s: abs(d - SPLIT) < 3 or (s < 0 and d > 60))
    Y.row(T, 9, 56, up(14.6), 1.9, s=(1,)); Y.row(T, 6, 45, up(17.4), 2.2, s=(1,)); Y.row(T, 20, 128, up(12.0), 2.4, s=(1,), skip=lambda d, e: any(abs(d - h[0]) < h[2] + 1 and abs(12 - h[1]) < h[3] + 1 for h in HOLES)); Y.row(T, 58, 226, up(14.6), 2.1, s=(1,), skip=lambda d, e: abs(d - SPLIT) < 4 or any(abs(d - h[0]) < h[2] + 1 and abs(14.6 - h[1]) < h[3] + 1 for h in HOLES))
    P.append(corrode(S.floor(BOW, S1 - 38, up(C_), wd(C_), CAS[:3] + [DOME], C["deck"], step=2.4), 0.5, 40, cell=2.6, fine=1.2)); P += Y.beams(3, BOW, up(B_), 1.7, 0.28, holes=H1) + Y.beams(BOW + 1, 228, up(C_), 1.7, 0.28, holes=CAS + [DOME, ENG, (221, 226, 2.0)])
    # stumps of the houses, what stands of the davits
    st = lambda seed, h: (lambda p: p[:, 1] - B_ - h - 2.4 * np.clip(fbm(p, 0.2, seed, 3) - 0.42, 0, 1) * 3)
    for s in (-1, 1): P.append(corrode(wall(*S.side(s * 9.9, 52.0, 176.0, s), C_ - 0.05, A_, [], C["sup"], 1.8), 0.22, 60 + s, cut=st(120 + s, -1.9 if s > 0 else -2.2), fine=1.0))
    for k, d in enumerate((52.0, 90.0, 118.0, 150.0, 176.0)): P.append(corrode(wall((-9.9, zd(d)), (9.9, zd(d)), C_ - 0.05, B_ + 0.4, [], C["sup"], 1.8), 0.25, 64 + k, cut=st(124 + k, -1.9), fine=1.0))
    for d in BOATS + BOATS2:
        if r.random() < 0.5: P.append(F(davit(W(d, C_) - 0.3, C_ + sh(d), zd(d + 3.7), 1, C["grey"], r.uniform(2.6, 3.6), 1.3, 0.13), 1.6))
    y = up(B_); P.append(Y._pole([(0.1 * k, y(32) - 0.2 + 1.7 * k, zd(32) - 0.2 * k) for k in range(5)], np.linspace(0.48, 0.44, 5), C["buff"], 12))                       # the foot of the foremast
    return P + ends(T, r)


def inside(T, r):
    P = []; k, g, lo, sup = C["black"], C["grey"], C["low"], C["sup"]
    P.append(corrode(S.floor(8, 214, 1.5, lambda d: W(d, 1.8) - 0.1, [], lo, step=3.0), 0.04, 120, cell=3.4))
    for y, a, b, ho, rot, sd in ((D_, 5, 226, H1 + CAS + [DOME, ENG], 0.3, 1), (E_, 6, 222, H1 + CAS + [(154.0, 178.0, 6.4)], 0.32, 2), (G_, 8, 62, H1, 0.16, 3), (O_, 10, 60, H1, 0.16, 4), (G_, 176, 216, [], 0.3, 5)):
        P.append(corrode(S.floor(a, b, up(y), wd(y), ho, C["deck"], step=2.8), rot, 121 + sd, cell=3.0, fine=1.3, where=lambda p: 0.4 + 0.6 * sstep(45, 75, dist(p))))
        P += Y.beams(a + 0.6, min(b, 62), up(y), 1.7, 0.27, 0.12, holes=ho) + (Y.beams(80, b, up(y), 3.4, 0.27, 0.12, holes=ho) if b > 200 and y > 9 else [])
    for d, hs in ((7.0, []), (16.0, [(-0.9, 0.9, 8.6, 10.6)]), (26.0, [(-1.0, 1.2, 9.4, 11.5), (-1.3, 1.0, 14.4, 16.4)]), (38.5, [(-1.2, 1.0, 9.2, 11.4), (0.6, 2.4, 14.2, 16.3), (-1.4, 1.1, 1.8, 4.4)]), (50.5, [(-1.1, 1.3, 9.0, 11.2), (-2.4, -0.6, 13.9, 16.0)]), (62.0, [(-0.9, 0.9, 1.6, 3.8)]), (81.5, [(-0.9, 0.9, 1.6, 3.8)]), (108.0, [(-0.9, 0.9, 1.6, 3.8)]), (127.0, []), (137.0, [(-0.9, 0.9, 1.6, 3.8)]), (154.0, [(-0.9, 0.9, 1.6, 3.8)]), (178.0, []), (200.0, [])):
        P.append(corrode(S.cross(d, 1.4 + float(Y.keel(d)), (B_ if d < 40 else D_) + sh(d) - 0.05, hs, lo, cell=2.0), 0.08, 130 + int(d), cell=2.8, fine=1.2))
    # boilers: double-ended, the rows still in place
    for d, xs in ((67.0, (-4.2, 1.2)), (76.0, (-7.6, -2.0, 3.6)), (90.0, (-8.0, -2.2, 3.8)), (100.5, (-8.0, -2.2, 3.8)), (114.5, (-7.8, -2.0, 4.0)), (143.5, (-8.0, -2.2, 3.8))):
        for x in xs:
            T.put("boiler", d - 3.1, x, 4.4, 0.0, s=(1.05, 1.05, 0.53)); T.put("boiler", d + 3.1, x, 4.4, math.pi, s=(1.05, 1.05, 0.53)); P.append(F(box(3.4, 1.0, 4.8, k), 2.4).T(x, 1.5, zd(d))); f = min(FUN, key=lambda q: abs(q - d)); P.append(F(tube([(x, 6.8, zd(d + 1.6)), (x * 0.7, 8.4, zd(d * 0.6 + f * 0.4)), (x * 0.3, 10.6, zd(f))], 0.6, k, seg=8), 2.6))
    # turbines: the low-pressure cylinders in the middle, the high-pressure ones in the wings
    for x, ra, ln, d in ((-3.6, 2.2, 11.0, 165.0), (3.6, 2.2, 11.0, 165.0), (-8.6, 1.5, 8.0, 160.0)): P += [F(lathe([(0, ln / 2 + 1.6), (0.7, ln / 2 + 1.5), (ra * 0.7, ln / 2 + 0.6), (ra * 0.8, ln / 2), (ra, -ln * 0.3), (ra, -ln / 2), (ra * 0.6, -ln / 2 - 0.8), (0, -ln / 2 - 1.2)], g, seg=18, axis="z"), 1.9).T(x, 4.0, zd(d)), F(box(ra * 1.7, 1.2, ln * 0.9, k), 2.2).T(x, 1.5, zd(d)), F(cyl(0.3, 0.3, 34, g, seg=10), 4).R(math.pi / 2, 0, 0).T(x, 4.0, zd(d + 40))] + [F(lathe([(ra + 0.03, -0.15), (ra + 0.2, 0), (ra + 0.03, 0.15)], g, seg=18, axis="z")).T(x, 4.0, zd(d + e)) for e in (-ln * 0.1, ln * 0.18, ln * 0.4)]
    for s in (-1, 1): P += Y.pipes(155, 177, ((8.6, s * 7.4, 0.2), (7.6, s * 8.4, 0.13)), (163.0, 172.0)) + Y.pipes(64, 80, ((9.4, s * 5.6, 0.2),), (72.0,))
    # the third-class cabins and stores of the bow: bulkheads with their doors, empty; the chain locker
    for y, y1, a, b in ((D_, C_, 27.0, 38.0), (D_, C_, 39.4, 50.0), (E_, D_, 27.0, 38.0), (E_, D_, 39.4, 50.0)):
        for s in (-1, 1):
            al = lambda d: (b - d) if s > 0 else (d - a); y0 = y + sh(38); P.append(corrode(wall(*S.side(s * 2.3, a, b, s), y0, y1 + sh(38), [(al(d), 1.05, 0.85, 2.0) for d in np.arange(a + 1.5, b - 0.8, 3.2)], sup, 1.6), 0.2, 160 + s + int(a + y)))
            for i, d in enumerate(np.arange(a + 3.1, b - 1, 3.2)): x = W(d, y0 + 1.2) - 0.15; P.append(corrode(wall(*(((2.3, zd(d)), (x, zd(d))) if s > 0 else ((-x, zd(d)), (-2.3, zd(d)))), y0, y1 + sh(38), [], sup, 1.7), 0.28, 170 + i + s + int(a + y))) if x > 3.2 else None
            T.put("washstand", a + 0.5, s * 3.0, y0, 0.0) if a > 30 else None
    P += Y.ladder((1.0, O_ + sh(22), zd(20.6)), (1.0, B_ + sh(22), zd(20.6)), 0.6)
    for d, x in ((108.0, 0),): 
        for a in np.linspace(0, 2 * math.pi, 11)[:-1]: T.put("column", 109.5 + 4.3 * math.sin(a), 4.9 * math.cos(a), D_ + 0.02, 0.0, s=(1, (C_ - D_) / 2.45, 1))                                            # round the well of the dining saloon
    for x in (-1.6, 1.6):                                                                 # the cages of the lifts of the main entrance
        for yy in (D_, C_): P += [F(tube([(x + e * 1.05, yy, zd(102.6 + q)), (x + e * 1.05, yy + 2.6, zd(102.6 + q))], 0.08, g, seg=5), 1.6) for e in (-1, 1) for q in (-0.9, 0.9)] + [F(tube([(x + e, yy + h, zd(101.7)), (x + e, yy + h, zd(103.5))], 0.07, g, seg=4)) for e in (-1.05, 1.05) for h in (0.2, 1.3, 2.4)]
    # silt and what fell along the low side
    for a, b, y, h, dp in ((17, 25.6, O_ + 1.6, 9.0, 0.9), (27, 38, O_ + 1.0, 8.0, 1.1), (39, 50, O_ + 0.6, 8.0, 1.2), (27, 38, E_ + 0.9, 13.0, 0.8), (39.6, 50, E_ + 0.6, 12.8, 0.8), (27, 38, D_ + 0.9, 15.6, 0.8), (39.6, 50, D_ + 0.6, 15.4, 0.8), (63, 81, 1.55, 4.0, 1.8), (83, 107, 1.55, 4.0, 1.8), (155, 177, 1.55, 4.0, 1.8), (52, 61, D_ + 0.3, 15.0, 0.9)):
        w = lambda d, h=h: W(d, h) - 0.3; P.append(Y.wedge(a, b, y, w, 240 + int(a + y), dp, -1))
        for _ in range(12): m = box(r.uniform(0.5, 2.2), 0.09, r.uniform(0.2, 0.8), (C["wood"], g, k)[r.integers(3)]).R(r.normal(0, 0.1), r.uniform(0, 6), 0); P.append(m.R(0, 0, -math.pi / 2 + 0.5).T(-(w((a + b) / 2) - r.uniform(0.5, 1.3)), y + r.uniform(0.4, 1.4), zd(r.uniform(a + 1, b - 1))))
    for _ in range(16): d = r.uniform(28, 49); q = r.uniform(0.6, 1.0); P.append(F(box(q, q * 0.8, q * r.uniform(1, 1.6), np.array(C["wood"]) * r.uniform(0.8, 1.2)), 0.9).R(r.normal(0, 0.2), r.uniform(0, 6), -0.9).T(-(W(d, 7.6) - r.uniform(0.9, 1.8)), O_ + sh(38) + r.uniform(0.8, 1.6), zd(d)))      # cases in the hold
    P += Y.cables(r, 30, 18, 50, 3.4, lambda d: C_ + sh(d) - 0.25) + Y.cables(r, 24, 18, 50, 3.0, lambda d: D_ + sh(d) - 0.25) + Y.cables(r, 24, 62, 120, 7.0, lambda d: E_ - 0.25)
    # torn plates and frames at the break
    for i in range(36):
        s = 1 if i % 2 else -1; yy = r.uniform(2, C_); x = r.uniform(-0.95, 0.95) * W(SPLIT, yy); m = F(torn_plate(r.uniform(1.6, 4.4), r.uniform(1.4, 3.6), C["hull"] if yy > WL else lo, 600 + i, r.uniform(0.4, 1.1), 2), 1.6) if i % 3 else bent_frame(r.uniform(2.5, 6), r.uniform(-1.5, 1.5), k, 600 + i); P.append(m.R(r.normal(0, 0.6), r.uniform(0, 6), r.normal(0, 0.8)).T(x, yy, zd(SPLIT + s * r.uniform(2.6, 4.6))))
    return P


def seabed(T, r):
    """The debris field on the side her decks face (-x): bridge, docking bridge, davits, ventilators, the whistle, pieces of the houses, two boilers."""
    P = []; g, sup = C["grey"], C["sup"]
    P += [F(box(22.0, 0.3, 2.6, sup), 2.0).R(0.05, 0.5, 0.04).T(-26, 0.35, zd(52)), F(box(9.0, 1.1, 0.14, sup), 1.6).R(-1.2, 0.5, 0).T(-24, 0.6, zd(48))]; T.put("liner_telegraph", 51.0, -25.0, 0.62, 0.6, rx=1.45); T.put("liner_telegraph", 55.0, -29.5, 0.3, 2.0, rx=1.4); T.put("telemotor", 53.0, -27.0, 0.6, 0.5, rx=0.5)
    P += [F(box(15.0, 0.28, 2.0, sup), 2.0).R(-0.06, 1.2, 0.05).T(-25, 0.4, zd(208))] + [F(tube([(-25 + x * 0.36, 0.55, zd(208) - x * 0.93), (-24.4 + x * 0.36, 1.7, zd(208) - x * 0.93)], 0.08, sup, seg=5)) for x in (-6.5, -2.5, 2.5, 6.0)]; T.put("telemotor", 208.6, -25.0, 0.55, 1.2, rx=0.3); T.put("liner_telegraph", 206.0, -24.2, 0.6, 1.0, rx=1.4)
    for d, x, a in ((100.0, -21.0, 0.6), (188.0, -20.0, 2.2)): T.put("liner_bath", d, x, 0.3, a, rz=0.25)
    P += [F(tube([(-22.4 + 0.9 * math.cos(a), 0.55, zd(101.4) + 0.5 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)], 0.06, C["brass"], seg=5))]
    for e in (-0.36, 0.0, 0.36): P.append(F(lathe([(0.16, 0), (0.17, 0.95), (0.12, 1.05), (0.12, 1.12), (0.17, 1.2), (0.0, 1.35)], C["brass"], seg=10)).R(1.35, 0.8, 0).T(-24.6 + e, 0.35, zd(106.0) + e * 0.7))      # the whistle of three chimes
    P.append(F(tube([(-25.2, 0.3, zd(105.2)), (-24.0, 0.3, zd(106.6))], 0.13, C["brass"], seg=7)))
    for d, x, a in ((90.0, -24.5, 0.3), (118.0, -27.0, 1.9)): T.put("boiler", d, x, 2.0, a, rz=0.4, s=(1.05, 1.05, 0.95))
    for i in range(9): d, x, a = r.uniform(58, 210), r.uniform(-30, -19), r.uniform(0, 6); P.append(F(davit(0, 0, 0, 1, g, 3.9, 1.5, 0.13), 1.6).R(1.5, a, 0).T(x, 0.35, zd(d)))
    for i in range(11): d, x, a = r.uniform(58, 175), r.uniform(-31, -19), r.uniform(0, 6); P.append(F(lathe([(0.7, 0), (0.72, 2.4), (0.95, 2.45), (0.97, 2.95), (0, 3.0)], sup, seg=12), 1.2).R(1.52, a, 0).T(x, 0.55, zd(d)))                 # the flat-topped ventilators
    for i in range(7): d, x = r.uniform(60, 205), r.uniform(-28, -19); n = 5; m = wall((0, 0), (r.uniform(5, 9), 0), 0, 2.5, [(1.2 + 1.7 * j, 1.5, 0.75, 1.0) for j in range(int(n * 0.6))], sup, 1.4); P.append(corrode(m, 0.3, 500 + i, cell=1.5).R(-math.pi / 2 + r.normal(0, 0.12), r.uniform(0, 6), 0).T(x, 0.4, zd(d)))      # walls of the houses, lying flat
    at = lambda t: np.array([-15 - 19 * t, 0.55 + 6.0 * (1 - t) ** 2.4, zd(44) - 12 * t]); P.append(Y._pole([at(t) for t in np.linspace(0, 1, 12)], np.linspace(0.46, 0.24, 12), C["buff"], 12))                                           # the foremast, across the wreckage
    P += Y.scraps(r, 80, 46, 225, (-23, 4.5), 360, 0.42, (1.2, 5.0), ("sup", "deck", "hull"), 0.7) + Y.scraps(r, 22, 170, 245, (9, 7), 470, 0.42, (1.2, 4.6), ("hull", "low"), 0.8) + Y.scraps(r, 16, 56, 120, (19, 3.0), 520, 0.42, (1.0, 3.6), ("low", "hull"), 0.6)
    return P


OUT = ("bitts", "winch", "cowl", "anchor", "boat", "door", "window", "capstan", "skylight", "binnacle", "porthole", "windlass", "telemotor")


class Slump(Lay):
    """On her starboard side, then fallen in on herself: how high each part still stands, the upper side sliding over the decks; the after part turned a little."""
    sq = 0

    def __call__(self, v):
        v = np.asarray(v, float); d = self.L / 2 - v[:, 2]; o = v; v = super().__call__(v)
        if self.sq:
            s = np.interp(d, [0, 40, 66, 126, 134, 170, 205, 240], [0.98, 0.86, 0.6, 0.55, 0.6, 0.52, 0.42, 0.34]) * (0.94 + 0.12 * fbm(o * [0.3, 0.3, 1], 0.06, 93, 2)); h = np.maximum(v[:, 1], 0); v[:, 1] = np.where(v[:, 1] > 0, v[:, 1] * s, v[:, 1]); v[:, 0] -= (1 - s) * h * 0.42; k = sstep(48, 78, d) * np.clip(h / 12, 0, 1); v[:, 1] -= k * (5.5 * np.clip(fbm(o, 0.055, 97, 2) - 0.38, 0, 1) * 2 + 1.6 * (fbm(o, 0.17, 98, 2) - 0.4)); v[:, 1] -= 2.2 * (1 - sstep(4, 42, d))
            a = (d > SPLIT) * 0.05; v[:, 0] += a * (d - SPLIT) * 1.0 - (d > SPLIT) * 1.5; v[:, 2] -= (d > SPLIT) * 1.5
        return v


LAY = Slump(L, math.radians(-64), 0.0, 120, 300, warp=0.3)


def wreck():
    Y.mode(False); r = np.random.default_rng(1915); lay, sand = LAY, Lay(L, 0, 0, 120, 360, warp=0); T, Tg = Things(L, lay, lay.turn, OUT), Things(L, sand, sand.turn, OUT)
    h, i, g = split(keep(hull(T, r))), split(keep(inside(T, r))), keep(seabed(Tg, r)); q = h.v[(h.v[:, 1] < C_) & (dist(h.v) > 60) & (dist(h.v) < 190)]; lay.sq = 0; lay.rest(q, 3.6); lay.sq = 1; lay.to = (6.0, 0.0); h.v, i.v = lay(h.v), lay(i.v); print("lift", round(lay.lift, 2))
    for n, q in (("hull", h), ("inside", i), ("sand", g)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    N = Nets(h); nets = merge([N.drape(-4, zd(26), 13, 17, 501), N.drape(-8, zd(74), 15, 12, 503), N.drape(-3, zd(158), 14, 14, 505), N.drape(-9, zd(198), 14, 11, 506)] + [N.curtain((-2, zd(12)), (-9, zd(30)), 5.0, 601), N.curtain((-6, zd(104)), (-10, zd(122)), 6.0, 602), N.curtain((-6, zd(172)), (-3, zd(186)), 4.0, 603)])
    return h, i, g, nets, (T, Tg)


# ── As she sailed ────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1907); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = Y.waterline(Y.hull(0.02, L - 0.02, 0, 21, cell=3.4), WL - 0.2) + ends(T, r) + upper(T, r)
    Y.row(T, 6, 45, up(17.4), 2.2); Y.row(T, 8, 230, up(14.7), 1.9); Y.row(T, 16, 226, up(12.1), 2.2)
    for s in (-1, 1): P += [Y.paint(2.6, 236, WL - 0.35, WL + 0.0, s, C["white"], 0.13)] + Y.name("LUSITANIA", 13.5, up(18.0), 1.0, s, C["white"])
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
