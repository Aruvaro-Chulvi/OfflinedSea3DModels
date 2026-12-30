"""
The Britannic, whole (mode(True)) as the hospital ship of 1916, or as the wreck on her starboard side. Used by Q215692_britannic.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile after photographs of the ship at Moudros in October 1916: hull and funnels of one colour each (white; buff without black tops), the green band broken
by the crosses, five sets of gantry davits (two on each side aft, one forward to starboard), Welin davits between them, the houses of the poop.
The wreck after the published descriptions of its divers: whole on her starboard side, the bow nearly torn away at the great hole under the forward
well deck, the gantry davits of the port side in place, the bridge with its telegraphs, the shaft of the staircase and the promenades open; the
first funnel by the boat deck, the others beyond the stern; the foremast bent on the seabed. The rooms are a reasonable reconstruction, not a survey.
Thirty people died: nothing of theirs is shown. Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, qmul, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall, torn_plate, bent_frame
from yardkit import Yard, Lay, keep, engine, screw

L, B, WL = 269.1, 28.65, 10.5
G_, F_, E_, D_, C_, B_, A_, BT = 8.4, 11.2, 13.9, 16.6, 19.6, 22.3, 25.0, 27.9          # decks over the keel; BT: the boat deck
FCE, W1, W2, PO = 39.0, 58.0, 207.0, 227.0                                               # forecastle, forward well, the long house, after well, poop
FUN = (77.0, 103.0, 129.0, 155.0)
SH = (87.2, 94.6, 3.5)                                                                   # the shaft of the forward grand staircase
SKY = (164.0, 175.0, 2.3)                                                                # the light and air casing of the engine room
H1, H2 = [(24.0, 28.0, 2.3), (43.0, 47.5, 3.0), (50.3, 54.8, 3.0)], [(211.0, 215.5, 2.7), (218.5, 223.0, 2.7), (237.5, 242.0, 2.4)]
CAS = [(d - 3.3, d + 3.3, 2.9) for d in FUN[:3]]
OPEN = CAS + [SH, SKY]
SETS = [(172.0 - 5.6, 1), (172.0 + 5.6, 1), (192.5 - 5.6, 1), (192.5 + 5.6, 1)]; SETS = SETS + [(d, -1) for d, _ in SETS] + [(65.5, -1), (76.5, -1)]     # the arms of the gantry davits
CROSS = (16.0, 104.0, 214.0)
C_NEW = dict(hull=(0.86, 0.85, 0.8), low=(0.34, 0.11, 0.08), deck=(0.6, 0.5, 0.36), sup=(0.88, 0.87, 0.83), buff=(0.62, 0.47, 0.27), black=(0.06, 0.06, 0.065), grey=(0.45, 0.45, 0.43), wood=(0.45, 0.3, 0.17), fun=(0.68, 0.5, 0.27), brass=(0.6, 0.48, 0.22), white=(0.88, 0.87, 0.83), green=(0.1, 0.36, 0.2), red=(0.66, 0.07, 0.06))
C_OLD = dict(hull=(0.56, 0.53, 0.46), low=(0.47, 0.38, 0.31), deck=(0.45, 0.4, 0.32), sup=(0.62, 0.59, 0.52), buff=(0.52, 0.46, 0.36), black=(0.38, 0.33, 0.27), grey=(0.47, 0.43, 0.36), wood=(0.36, 0.29, 0.21), fun=(0.55, 0.46, 0.34), brass=(0.45, 0.4, 0.27), white=(0.62, 0.59, 0.52), green=(0.42, 0.45, 0.38), red=(0.5, 0.36, 0.3))
Y = Yard(L, B, C_, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.0, 3, 25], [5.5, 2.2, 0.7, 0.0]), rise=(0.9, 0.985, 11.5), sheer=(0.6, 0.6), ent=(72, 52), entp=(1.35, 0.95), enty=(3.0, 20.0),
         run=(0.7, 2.2, 0.26, 0.6), runy=(5.5, 16.5), bilge=(4.2, 1.8), full=(1.8, 7.0), rows=[0, 1.6, 3.6, 5.6, 7.6, 9.6, 11.6, 13.6, 15.6, 17.6, 19.6, 21.0, 22.4, 25.4], plate=9.1)
Y.counter(15.0, 7.5, 11.0, 20.0)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(Y.deck_at(d)) - C_                                                    # the sheer
up = lambda y: (lambda d: y + sh(d))
Y.top = lambda d: B_ + sh(d) + (1.0 if d < 9 else 0.04) if d < FCE or d > W2 else C_ + 1.1 + sh(d) if d < W1 else A_ + sh(d)
wd = lambda y, less=0.05: (lambda d: max(0.05, W(d, y) - less))
hb = lambda d: min(13.5, max(0.05, W(d, C_) - 0.1))                                        # half width of A deck and the boat deck
BOATS = (82.0, 91.5, 101.0, 110.5, 120.0, 129.5, 139.0, 148.5)                            # under Welin davits
HOUSES = [(61.0, 81.0, 7.0, 2.6), (83.2, 98.4, 6.6, 2.7), (107.0, 123.0, 6.0, 2.4), (133.0, 151.0, 6.0, 2.4), (159.5, 179.0, 5.4, 2.4), (184.0, 200.0, 5.4, 2.6)]


def lattice(a, b, w0, w1, side, col, n=8, r=0.11, depth=0.0):
    """A braced girder from a to b, its two chords apart along `side`."""
    a, b, u = (np.asarray(q, float) for q in (a, b, side)); P = [tube([a + u * s * w0, (a + b) / 2 + u * s * (w0 + w1) / 2, b + u * s * w1], r, col, seg=6) for s in (-1, 1)]
    for k in range(n): t, q = k / n, (k + 1) / n; s = 1 if k % 2 else -1; P.append(tube([a + (b - a) * t + u * s * (w0 + (w1 - w0) * t), a + (b - a) * q - u * s * (w0 + (w1 - w0) * q)], r * 0.6, col, seg=4))
    return P


def gantry(d, s, lean=0.0, r=None):
    """One arm of a gantry davit: a braced leg on its bed at the deck's edge, its head curved over the boats."""
    c = C["buff"] if Y.NEW else C["grey"]; y = BT + sh(d); x0, x1 = 11.6, 9.2 + lean; z = zd(d); P = [F(box(2.6, 0.7, 2.6, C["sup"]), 1.4).T(s * x0, y, z), F(cyl(0.55, 0.55, 2.2, c, seg=10)).R(math.pi / 2, 0, 0).T(s * x0, y + 0.9, z - 1.1)]
    P += lattice((s * x0, y + 0.8, z), (s * x1, y + 7.6, z), 0.95, 0.5, (0, 0, 1), c, 7, 0.13)
    for e in (-1, 1): P.append(F(tube([(s * x1, y + 7.5, z + e * 0.5), (s * (x1 + 0.1), y + 8.7, z + e * 0.42), (s * (x1 + 1.0), y + 9.6, z + e * 0.32), (s * (x1 + 2.2), y + 9.5, z + e * 0.22), (s * (x1 + 2.9), y + 8.7, z + e * 0.15)], 0.15, c, seg=6), 1.6))
    P += [tube([(s * (x1 + u), y + v, z - 0.4), (s * (x1 + u), y + v, z + 0.4)], 0.09, c, seg=5) for u, v in ((0.1, 8.6), (1.0, 9.55), (2.2, 9.5))] + [cyl(0.32, 0.32, 0.5, C["black"], seg=9).R(math.pi / 2, 0, 0).T(s * (x1 + 2.9), y + 8.6, z - 0.25)]
    return P


def ends(T, r):
    """Forecastle, wells and poop: decks, gear, hatches, cranes."""
    P = [Y.level(0.5, FCE, up(B_), H1[:1], 0.16, 31), Y.level(W2 - 0.2, L - 0.5, up(B_), [H2[2]] + ([] if Y.NEW else H2[:2]), 0.16, 32), Y.level(FCE, W1, up(C_), H1[1:], 0.2, 33)]
    P.append(Z(S.cross(FCE, C_ + sh(FCE), B_ + sh(FCE), [] if Y.NEW else [(-7.6, -6.6, C_ + 0.5, C_ + 2.4), (6.6, 7.6, C_ + 0.5, C_ + 2.4)], C["sup"]), 0.08, 34))
    b = lambda d: B_ + sh(d); c_ = lambda d: C_ + sh(d)
    for a, e, w in H1[:1] + H2: P += Y.coaming(a, e, w, b((a + e) / 2), 0.9)
    for a, e, w in H1[1:]: P += Y.coaming(a, e, w, c_((a + e) / 2), 0.9)
    if Y.NEW: T.put("windlass", 10.0, 0, b(10), 0.0, s=1.3)
    P.append(F(lathe([(0.45, 0), (0.42, 5.0), (0.3, 5.3)], C["buff"], seg=10)).T(0, b(4), zd(4.6))); P.append(F(tube([(0, b(4) + 5.0, zd(4.6)), (0, b(4) + 5.4, zd(1.6)), (0, b(4) + 5.0, zd(0.4))], 0.2, C["buff"], seg=6)))     # the crane of the centre anchor
    for s in (-1, 1):
        for a, e, y in ((9, FCE - 0.3, b), (W2, L - 1.6, b)): P += Y.rail(Y.edge(a, e, y, s, n=16), 36 + s + int(a), 0.55)
        P += Y.rail([(s * W(FCE, B_) * k, b(FCE), zd(FCE - 0.2)) for k in (0.02, 0.5, 0.97)], 42 + s, 0.6)
        for d in (13.0, 22.0, 32.0, 236.0, 247.0, 257.0): T.put("bitts", d, s * (W(d, B_) - 1.3), b(d), 0.0)
        for d, x in ((15.5, 3.4), (31.0, 3.4), (234.0, 5.4), (249.0, 5.0)): T.put("capstan", d, s * x, b(d), 0.0)
        T.put("anchor", 9.0, s * (W(9.0, 17.0) + 0.3), 15.2, 0.0, s=1.1)
        P.append(F(tube([(s * 1.3, b(10) + 0.7, zd(10.5)), (s * 1.7, b(7.5) + 0.2, zd(7.5)), (s * 1.9, b(6) + 0.12, zd(5.8))], 0.16, C["black"], seg=6)))
        for d, y, k in ((41.2, c_, 1), (56.4, c_, -1), (209.0, b, 1), (225.0, b, -1), (244.5, b, -1)):                     # the electric cranes, their jibs lowered
            x = 5.6; z = zd(d); T.put("crane", d, s * x, y(d), 0.0 if k < 0 else math.pi, s=1.05); a = np.array([s * x, y(d) + 1.7, z - 0.9 * k]); q = np.array([s * (x - 0.7), y(d) + (5.6 if Y.NEW else 4.0), z - 8.2 * k]); P += lattice(a, q, 0.42, 0.12, (1, 0, 0), C["sup"], 8, 0.075)
            P.append(tube([q, (s * x, y(d) + 2.7, z)], 0.028, C["black"], seg=3))
    # the after houses: over the poop, with the docking bridge and two boats
    y = b(240); P += Y.house(T, 229.5, 253.0, 6.0, y, y + 2.5, (0.6, 0.62, 1.45, 2.2), (232.0, 246.0), rot=0.22, seed=44, round_=True) + [Y.level(227.0, 256.0, y + 2.5, rot=0.34, seed=45, x=lambda d: min(W(d, B_) - 0.3, 11.0))]
    for d in np.arange(228, 256, 3.5):
        for s in (-1, 1): P.append(F(cyl(0.09, 0.09, 2.6, C["sup"], seg=6)).T(s * min(W(d, B_) - 0.45, 10.8), y - 0.05, zd(d)))
    P += [Z(box(17.0, 0.25, 2.4, C["sup"]).T(0, y + 5.0, zd(254)), 0.1, 46)] + [F(cyl(0.12, 0.12, 2.6, C["sup"], seg=6)).T(x, y + 2.45, zd(254 + e)) for x in (-8, -3.5, 3.5, 8) for e in (-1, 1)] + Y.rail([(-8.4, y + 5.25, zd(255.1)), (8.4, y + 5.25, zd(255.1))], 47, 0.4) + Y.rail([(-8.4, y + 5.25, zd(252.9)), (8.4, y + 5.25, zd(252.9))], 48, 0.4)
    T.put("binnacle" if Y.NEW else "telemotor", 254.0, 0.0, y + 5.25, math.pi)
    if Y.NEW:
        for s in (-1, 1):
            T.put("boat", 236.0, s * 9.0, y + 3.7, 0.0, s=(1.2, 1.15, 1.2)); [T.put("welin", 236.0 + e, s * 8.1, y + 2.55, 0.0 if s > 0 else math.pi) for e in (-3.2, 3.2)]; P += Y.rail([(s * 10.8, y + 2.5, zd(d)) for d in (241, 248, 255.6)], 0)
    # rudder and screws
    k = C["low"]; yk = float(Y.keel(262)); ru = [(0, 0.8), (3.6, 1.2), (4.3, 4.0), (4.0, 8.0), (2.4, 12.0), (1.2, 15.2), (0, 15.4)]; n = len(ru); z0 = zd(259.3)
    v = [(e, q, z0 - z) for e in (-0.35, 0.35) for z, q in ru]; P.append(F(Mesh(v, [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)] + [t for i in range(n) for j in [(i + 1) % n] for t in ((i, n + i, j), (j, n + i, n + j))], k), 1.6))
    P += [F(box(0.7, 14.5, 1.0, k), 2.0).T(0, 0.3, zd(258.4)), F(box(0.7, 0.9, 9.0, k), 2.0).T(0, 0.0, zd(254.5)), screw(2.55, 4, C["brass"]).T(0, 5.2, zd(256.2)), F(cyl(0.6, 1.0, 8.0, k, seg=14)).R(math.pi / 2, 0, 0).T(0, 5.2, zd(255.5))]
    for s in (-1, 1): P += [screw(3.55, 3, C["brass"]).T(s * 7.4, 5.4, zd(249.0)), F(tube([(s * 7.4, 5.4, zd(249.3)), (s * 7.1, 5.4, zd(243)), (s * 6.0, 5.6, zd(230)), (s * 5.4, 5.6, zd(224))], 0.95, k, seg=12), 2.4), F(box(4.6, 0.4, 1.5, k), 1.6).R(0, 0, s * 0.25).T(s * 4.6, 5.0, zd(247.6))]
    return P


def upper(T, r):
    """The long house: B deck flush with the sides, A deck with its promenade, the boat deck with its houses, bridge, davits."""
    P = []; w = lambda d: hb(d)
    P.append(Z(S.cross(W1, C_ + sh(W1), A_ + sh(W1), [] if Y.NEW else [(-7.6, -6.6, C_ + 0.4, C_ + 2.3), (6.6, 7.6, C_ + 0.4, C_ + 2.3)], C["sup"], cell=1.35), 0.08, 50)); P.append(Z(S.cross(W2, B_ + sh(W2), A_ + sh(W2), [] if Y.NEW else [(-5.6, -4.4, B_ + 0.1, B_ + 2.2), (4.4, 5.6, B_ + 0.1, B_ + 2.2)], C["sup"], cell=1.35), 0.08, 51))
    P += [Y.level(W1, W2, up(A_), OPEN, 0.12, 52), Y.level(W1 - 1.4, 204.5, up(BT), OPEN if not Y.NEW else [], 0.34, 53, x=w, where=lambda p: 0.55 + 0.9 * sstep(100, 150, dist(p)))]
    for s in (-1, 1):
        for d in np.arange(60.5, 204, 2.15): T.put("window", d, s * (float(Y.skin(d, B_ + 1.3, s)) + 0.03), up(B_ + 0.8)(d), s * math.pi / 2, s=(1.15, 1.05, 1.0))
        # A deck: screened forward, open abaft the second funnel; the inner wall
        a, b = 59.5, 104.0; al = lambda d: (b - d) if s > 0 else (d - a); ho = [] if Y.NEW else [(al(d), 1.6, 1.2, 1.2) for d in np.arange(a + 1.3, b - 0.8, 1.9)]
        m = wall(*Y.side(s * 13.45, a, b, s), A_ + sh(80), BT + sh(80), ho, C["sup"], 1.6); m.v[:, 0] = s * np.minimum(np.abs(m.v[:, 0]), [hb(d) for d in dist(m.v)]); P.append(Z(m, 0.16, 54 + s, fine=1.0))
        if Y.NEW:
            for d in np.arange(a + 1.3, b - 0.8, 1.9): T.put("window", d, s * (hb(d) + 0.02), A_ + sh(d) + 1.0, s * math.pi / 2, s=(1.4, 1.1, 1.0))
        P.append(Z(wall(*Y.side(s * 13.45, 104.0, 203.5, s), A_ + sh(150), A_ + sh(150) + 1.05, [], C["sup"], 2.0), 0.2, 56 + s, fine=1.0))
        P += [F(box(0.24, BT - A_, 0.24, C["sup"]), 1.5).T(s * 13.35, A_, zd(d)) for d in np.arange(105.5, 204, 3.1)] + [F(box(0.16, 0.5, 98.0, C["sup"]), 3.0).T(s * 13.4, BT - 0.55, zd(153.5))]
        P += Y.rail([(s * (hb(d) - 0.1), BT + sh(d), zd(d)) for d in np.linspace(60, 204, 40)], 58 + s, 0.45)
    P += Y.house(T, 62.0, 202.0, 9.8, A_, BT, (0.85, 1.1, 1.6, 3.1), (70.0, 96.0, 117.0, 143.0, 168.0, 190.0), rot=0.1, seed=60, bdoors=(-3.0, 3.0))
    # the houses of the boat deck; the raised roofs
    for k, (a, b, x, h) in enumerate(HOUSES):
        y = BT + sh((a + b) / 2); P += Y.house(T, a, b, x, y, y + h, (0.75, 0.95, 1.5, 2.2), (a + 3.0, b - 3.4), rot=0.14, seed=64 + 5 * k)
        o = [(SH[0] - 0.3, SH[1] + 0.3, 3.4)] if k == 1 else [SKY] if k == 4 else [CAS[0]] if k == 0 else []
        P.append(Y.level(a - 0.2, b + 0.2, y + h, o if not Y.NEW else [], 0.4, 90 + k, x=lambda d, x=x: x + 0.2))
        if Y.NEW: P += Y.rail([(s * x, y + h, zd(d)) for s in (1,) for d in np.linspace(a, b, 5)], 0) + Y.rail([(-x, y + h, zd(d)) for d in np.linspace(a, b, 5)], 0)
    # the bridge and its wings
    y = BT + sh(58); P += [Z(box(27.4, 0.18, 3.2, C["deck"]).T(0, y, zd(58.2)), 0.05, 100), Z(box(27.4, 1.1, 0.12, C["sup"]).T(0, y + 0.1, zd(56.7)), 0.1, 101)]
    if Y.NEW:
        P += Y.house(T, 58.0, 61.2, 4.6, y + 0.15, y + 2.7, (0.7, 0.9, 1.6, 1.5), (), (0.7, 0.9, 1.6, 1.0), (0.0,), seed=102) + [box(9.8, 0.12, 3.8, C["sup"]).T(0, y + 2.7, zd(59.5))]
        for s in (-1, 1): P += [box(2.0, 2.3, 2.0, C["sup"]).T(s * 12.7, y + 0.1, zd(58.0)), box(2.3, 0.1, 2.3, C["sup"]).T(s * 12.7, y + 2.4, zd(58.0))]; [T.put("window", 56.95, s * 12.7, y + 1.15, 0.0), T.put("window", 58.0, s * 13.75, y + 1.15, s * math.pi / 2)]
    # davits and boats
    for d, s in SETS: P += gantry(d, s, 0.0 if Y.NEW or s > 0 else 1.6)
    for s in (-1, 1):
        for d in BOATS + ((70.5,) if s > 0 else ()):
            if Y.NEW: T.put("boat", d, s * 13.9, BT + sh(d) + 1.15, 0.0, s=(1.15, 1.1, 1.18)); [T.put("welin", d + e, s * 12.5, BT + sh(d), 0.0 if s > 0 else math.pi) for e in (-3.2, 3.2)]
            else: P += [F(tube([(s * 12.6, BT + sh(d) - 0.1, zd(d + e)), (s * 12.7, BT + 1.9, zd(d + e)), (s * 13.1, BT + 3.0, zd(d + e)), (s * 13.9, BT + 3.6, zd(d + e)), (s * 14.5, BT + 3.2, zd(d + e))], 0.14, C["grey"], seg=6), 1.8) for e in (-3.2, 3.2) if s > 0 or r.random() < 0.4]
    if Y.NEW:                                                                             # the big boats stacked between the arms of the gantries
        for d, s in [(172.0, 1), (192.5, 1), (172.0, -1), (192.5, -1), (71.0, -1)]:
            for x in (8.0, 11.0):
                for k in range(3): T.put("boat", d, s * x, BT + sh(d) + 1.6 + 1.35 * k, 0.0, s=(1.05, 1.0, 1.28))
    for d, x in ((85.5, 8.6), (99.5, 8.6), (106.0, 7.6), (125.5, 7.4), (131.5, 7.4), (153.0, 7.4), (158.0, 7.6), (181.5, 7.4), (201.6, 7.0)):
        for s in (-1, 1):
            if Y.NEW or s > 0 and r.random() < 0.7: T.put("cowl", d, s * x, BT + sh(d), 0.0, s=1.05)
    return P


def funnels():
    P = []
    for k, d in enumerate(FUN): P += Y.funnel(d, BT + 0.1, 2.9, 3.68, 25.2, 1.3, rot=0.1, seed=70 + k, seg=36) + [tube([(s * 2.8, BT + 21.0, zd(d) + e * 2.0 - 1.0), (s * 6.6, BT + 2.6, zd(d) + e * 5.0)], 0.03, C["black"], seg=3) for s in (-1, 1) for e in (-1, 1)]
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
TORN = 48.0                                                                               # where the bow all but came away


def gone(p, s=0, k=5, low=True):
    """The great hole under the forward well deck: positive = torn away."""
    d, y = dist(p), p[:, 1]; n = 0.55 * (fbm(p, 0.22, k, 3) - 0.5); return 5.0 * (1 - np.hypot((d - TORN) / 8.4, (y - 5.0) / 10.6) + n)


def hull(T, r):
    n = lambda p, k: 1.0 * (fbm(p, 0.35, k, 3) - 0.5)
    slots = lambda p: np.minimum(np.minimum(dist(p) - 209.5, 224.5 - dist(p)), np.minimum(p[:, 1] - C_ - 1.0 - 0.3, B_ + 0.02 - p[:, 1])) - 5 * (np.abs((dist(p) - 209.5) % 3.0 - 1.5) > 1.3)      # the after well is plated up, with openings
    small = lambda p: np.maximum.reduce([1.0 - np.hypot((dist(p) - a) / u, (p[:, 1] - b) / w) + n(p, 12) for a, b, u, w in ((114.0, 13.6, 2.6, 1.4), (186.0, 9.4, 3.2, 1.8), (69.0, 18.4, 1.8, 1.0))])
    P = Y.hull(0.02, L - 0.02, 0.1, 21, cut=lambda p, s: np.maximum(np.maximum(gone(p, s), slots(p)), small(p) if s > 0 else -9.0), cell=3.4, where=lambda p: 0.7 + 0.8 * sstep(16, 24, p[:, 1]))
    P += S.frames(3.5, 255, lambda d: max(1.4, float(Y.keel(d)) + 0.6), lambda d: C_ + sh(d) - 0.05, 1.83, C["black"], 0.3, skip=lambda d, s: abs(d - TORN) < 9.5 or 118 < d < 156 or 200 < d < 206)
    Y.row(T, 19, 246, up(17.9), 2.3, s=(1,)); Y.row(T, 24, 240, up(15.2), 2.3, s=(1,)); Y.row(T, 64, 234, up(12.4), 3.1, s=(1,), skip=lambda d, e: 150 < d < 152 or 221.5 < d < 223); Y.row(T, 6, 37, up(B_ - 1.3), 2.4, s=(1,)); Y.row(T, 228, 258, up(B_ - 1.3), 2.6, s=(1,))
    P += Y.beams(2, FCE, up(B_), 1.83, 0.28, holes=H1[:1]) + Y.beams(W2, 262, up(B_), 1.83, 0.28, holes=H2) + Y.beams(FCE + 0.5, W1, up(C_), 1.3, 0.3, holes=H1[1:]) + Y.beams(W1 + 0.6, 204, up(BT), 2.2, 0.28, 0.12, holes=OPEN, x=hb)
    P += gear(T, r)
    # torn feet of the funnels
    for k, d in enumerate(FUN): q = keep(Y.funnel(d, BT - 0.1, 2.9, 3.68, 5.0 if k == 0 else 3.4, 0, rot=0.0, seg=32, pipe=False)); P.append(corrode(q, 0.2, 110 + k, cell=1.4, fine=0.8, cut=lambda p, k=k: p[:, 1] - BT - (3.0 if k == 0 else 0.8) - 2.4 * np.clip(fbm(p, 0.4, 115 + k, 3) - 0.3, 0, 1) * 2))
    for k in range(20):                                                                   # the frame of the dome
        a = 2 * math.pi * k / 20
        if r.random() < 0.6: P.append(F(tube([(3.5 * math.cos(a), BT + 2.8, zd(90.9) + 3.8 * math.sin(a)), (3.1 * math.cos(a), BT + 3.7, zd(90.9) + 3.4 * math.sin(a)), (1.6 * math.cos(a), BT + 4.5, zd(90.9) + 1.7 * math.sin(a))], 0.07, C["grey"], seg=5), 1.4))
    y = BT + sh(58) + 0.18; T.put("telemotor", 57.8, 0.0, y, 0.0, s=1.1); [T.put("liner_telegraph", 57.7, x, y, 0.0, s=1.1) for x in (-6.0, -2.2, 2.2, 6.0)]                    # on the bridge, still on their feet
    return P + ends(T, r) + upper(T, r)


def gear(T, r):
    """What still stands on the boat deck and the roofs: fan housings, trunks, skylights without their glass, pipes along the coamings."""
    P = []; g, sup, k = C["grey"], C["sup"], C["black"]; roof = lambda d: next((h for a, b, x, h in HOUSES if a < d < b), 0.0)
    for d, x, w, h, ln in ((64.5, -3.6, 1.8, 1.3, 2.4), (85.0, 4.6, 1.4, 1.2, 1.6), (97.0, -4.4, 1.6, 1.5, 1.8), (108.6, 3.8, 1.9, 1.6, 2.2), (109.0, -3.9, 1.5, 1.2, 2.0), (121.2, 0.0, 2.6, 1.1, 1.8), (134.8, 4.0, 1.8, 1.5, 2.2), (149.0, -4.0, 1.8, 1.4, 2.0), (161.0, 3.8, 1.6, 1.2, 1.6), (177.4, -3.6, 1.5, 1.3, 1.8), (186.0, 3.4, 2.0, 1.4, 2.2), (198.0, -3.2, 1.8, 1.2, 2.0),
                           (99.8, 8.8, 1.6, 1.4, 2.0), (125.6, 9.0, 1.7, 1.2, 2.4), (154.0, -8.8, 1.8, 1.3, 2.2), (154.6, 9.2, 1.6, 1.4, 1.8), (181.4, 0.5, 2.4, 1.7, 2.6), (202.0, 5.0, 1.4, 1.2, 1.6)):
        y = BT + sh(d) + roof(d); P.append(corrode(box(w, h, ln, sup).T(x, y - 0.02, zd(d)), 0.3, 700 + int(d) + int(x), cell=1.2, fine=0.7)); P.append(F(cyl(0.34, 0.34, 0.7, g, seg=10)).T(x, y + h - 0.05, zd(d)))
    for d, w, ln in ((115.0, 1.7, 4.4), (141.5, 1.9, 6.0), (191.0, 1.6, 5.0), (68.0, 1.4, 3.2)):                                   # skylights: a coaming and the bare bars
        y = BT + sh(d) + roof(d); P += Y.coaming(d - ln / 2, d + ln / 2, w, y, 0.75) + [F(tube([(-w, y + 0.7, zd(q)), (0, y + 1.7, zd(q)), (w, y + 0.7, zd(q))], 0.06, g, seg=4), 1.2) for q in np.arange(d - ln / 2, d + ln / 2 + 0.1, 0.8) if r.random() < 0.75] + [F(tube([(0, y + 1.7, zd(d - ln / 2)), (0, y + 1.7, zd(d + ln / 2))], 0.08, g, seg=5), 1.6)]
    for s in (-1, 1):
        for a, b in ((63, 80), (108, 122), (134, 150), (160, 178)): P.append(F(tube([(s * 7.6, BT + sh(d) + 0.3 + 0.1 * math.sin(d), zd(d)) for d in np.linspace(a, b, 7)], 0.12, k, seg=5), 2.0))
    return P


def low(r, d, y, k=0.6): return -(W(d, y) - r.uniform(0.5, 0.5 + k))


def inside(T, r):
    P = []; k, g, lo, sup = C["black"], C["grey"], C["low"], C["sup"]; fwd = lambda p: gone(p) - 0.8; q = lambda a: a if a > TORN else a
    P.append(corrode(S.floor(10, 246, 1.55, lambda d: W(d, 1.9) - 0.1, [], lo, step=3.2), 0.03, 120, cell=3.6, cut=fwd))
    # the decks from end to end; open where the shafts pass
    for y, a, b, ho, rot, sd in ((C_, W1, W2, OPEN, 0.05, 1), (B_, W1, W2, OPEN, 0.06, 2), (D_, 6, 252, H1 + H2 + OPEN, 0.07, 3), (E_, 8, 246, H1 + H2 + OPEN, 0.07, 4), (F_, 10, 240, H1 + H2 + CAS + [(158.0, 183.0, 6.0)], 0.05, 5), (G_, 12, 57, H1, 0.12, 6)):
        P.append(corrode(S.floor(a, b, up(y), wd(y), ho, C["deck"], step=3.4), rot, 120 + sd, cell=3.8, fine=1.6, cut=fwd if a < 57 else None))
        for u, v in ((9, 57), (80, 105), (156, 184)):
            if v > a and u < b and (y > 9 or u < 50): P += [m for m in Y.beams(max(u, a) + 0.5, min(v, b), up(y), 1.83, 0.3, 0.13, holes=ho) if abs(dist(m.v).mean() - TORN) > 8.6 or y > 15.8]
    for d, hs in ((14.0, []), (30.5, [(-1.1, 1.1, 1.6, 3.8), (3.5, 5.0, 12.0, 13.6)]), (58.6, [(-1.1, 1.1, 1.7, 3.8), (4.0, 5.2, 11.4, 13.5)]), (71.8, [(-0.9, 0.9, 1.7, 3.9)]), (93.0, [(-0.9, 0.9, 1.7, 3.9)]), (114.5, [(-0.9, 0.9, 1.7, 3.9)]), (134.5, [(-0.9, 0.9, 1.7, 3.9)]), (156.0, [(-1.0, 1.0, 1.7, 3.9), (5.2, 6.4, 1.7, 3.9)]), (183.5, [(-0.9, 0.9, 1.7, 3.9)]), (201.0, []), (225.0, []), (245.0, [])):
        P.append(corrode(S.cross(d, 1.5 + float(Y.keel(d)), (E_ if 60 < d < 200 else D_) + sh(d) - 0.05, hs, lo, cell=2.2), 0.04, 130 + int(d), cell=3.4, fine=1.4))
        for x0, x1, y0, y1 in hs[:1]: P.append(F(box(0.18, y1 - y0, x1 - x0, k), 1.4).T(x1 + 0.25, y0, zd(d + 0.4 + (x1 - x0) / 2)))                                                    # a watertight door, open
    # the firemen's tunnel, from their quarters in the bow to the first boiler room
    for a, b in ((14.2, 39.6), (56.2, 58.5)):
        for s in (-1, 1): P.append(corrode(wall(*S.side(s * 1.35, a, b, s), 1.55, 4.0, [], lo, 1.8), 0.1, 150 + s + int(a), fine=1.0))
        P.append(corrode(S.floor(a, b, 4.0, lambda d: 1.35, [], lo), 0.1, 153 + int(a), fine=1.0)); P += Y.pipes(a, b, ((3.6, 1.05, 0.09), (3.6, -1.05, 0.09)))
    for i in range(40):                                                                   # torn plates and frames about the hole
        a = r.uniform(0, 2 * math.pi); d = TORN + 8.2 * math.cos(a) * r.uniform(0.85, 1.1); y = 5.5 + 9.6 * math.sin(a) * r.uniform(0.85, 1.0)
        if y < 1.0: continue
        s = 1 if i % 3 else -1; x = s * (W(d, y) - 0.5) * (r.uniform(0.6, 1.0) if y < 15 else r.uniform(0.2, 1))
        P.append((F(torn_plate(r.uniform(1.8, 4.6), r.uniform(1.4, 3.4), C["hull"] if y > WL else lo, 600 + i, r.uniform(0.4, 1.2), 2), 1.6) if i % 2 else bent_frame(r.uniform(2.5, 6.5), r.uniform(-1.5, 1.5), k, 600 + i)).R(r.normal(0, 0.5), r.uniform(0, 6.2), 1.35 * s + r.normal(0, 0.4)).T(x, y, zd(d)))
    # boiler rooms: double-ended boilers in rows, the uptakes gathered under each funnel
    for d, n in ((64.8, 3), (78.0, 4), (88.0, 5), (99.0, 5), (109.0, 5), (120.0, 5), (129.0, 5)):
        for x in (np.arange(n) - (n - 1) / 2) * 5.05:
            T.put("boiler", d - 2.9, x, 4.5, 0.0, s=(1, 1, 0.5)); T.put("boiler", d + 2.9, x, 4.5, math.pi, s=(1, 1, 0.5)); f = min(FUN[:3], key=lambda q: abs(q - d))
            P += [F(box(3.6, 1.1, 4.6, k), 2.4).T(x, 1.55, zd(d)), F(tube([(x, 6.7, zd(d + 1.9)), (x * 0.75, 8.4, zd(d * 0.6 + f * 0.4)), (x * 0.3, 11.0, zd(d * 0.2 + f * 0.8)), (x * 0.24, 13.0, zd(f))], 0.62, k, seg=8), 3.0)]
    for d in (84.0, 104.0, 125.0):
        for s in (-1, 1): P += Y.pipes(d - 6, d + 6, ((10.2, s * 7.0, 0.22), (9.6, s * 9.0, 0.14)), (d,))
    for a, b, hw in CAS + [SKY]:                                                              # the casings up to the boat deck
        for s in (-1, 1): P.append(corrode(wall(*S.side(s * hw, a, b, s), F_ + sh(a), BT + sh(a), [], k, 2.2), 0.08, 160 + int(a) + s, cell=3.4, fine=1.3))
        for d in (a, b): P.append(corrode(wall((-hw, zd(d)), (hw, zd(d)), F_ + sh(a), BT + sh(a), [], k, 2.2), 0.08, 162 + int(d), cell=3.4, fine=1.3))
    P += Y.ladder((SKY[2] - 0.35, F_, zd(SKY[0] + 2)), (SKY[2] - 0.35, BT, zd(SKY[0] + 2)), 0.6)
    # the engine room: two engines of four cylinders, their platforms; the turbine abaft
    for s in (-1, 1):
        e = engine([1.35, 1.1, 1.75, 1.75], 10.6, C, 17.5, 4.2); P += [e.T(s * 5.6, 1.55, zd(160.5)), F(cyl(0.32, 0.32, 44.0, g, seg=12), 4).R(math.pi / 2, 0, 0).T(s * 5.6, 5.5 if False else 3.0, zd(200.0))]
        for y, x0 in ((5.4, 2.6), (8.7, 2.6)):
            for a in np.arange(160.6, 178.0, 3.0): P.append(Y.grating(2.4, 2.95).T(s * (x0 - 1.0), y, zd(a + 1.5)) if y > 6 or s > 0 else Mesh()); P.append(bar((s * 0.1, y - 0.05, zd(a)), (s * 3.4, y - 0.05, zd(a)), 0.22, 0.12, k, 2))
            P += Y.rail([(s * 2.75, y, zd(160.8)), (s * 2.75, y, zd(178.0))], 170 + s + int(y), 0.3) + Y.ladder((s * 1.6, y - 3.2, zd(163.0)), (s * 1.6, y, zd(165.0)), 0.7)
        for y, x in ((9.8, 10.6), (8.6, 11.4), (3.6, 11.2)): P += Y.pipes(157, 183, ((y, s * x, 0.2),), (166.0, 176.0))
    P += [F(lathe([(0, 6.0), (1.2, 5.8), (1.9, 5.0), (2.4, 4.6), (2.5, -4.0), (1.9, -4.8), (1.2, -5.6), (0, -5.8)], g, seg=20, axis="z"), 2.0).T(0, 4.7, zd(192.0)), F(box(4.0, 1.4, 9.0, k), 2.4).T(0, 1.55, zd(192.0))] + [F(lathe([(2.55, -0.18), (2.75, 0), (2.55, 0.18)], g, seg=20, axis="z")).T(0, 4.7, zd(d)) for d in (188.0, 191.5, 195.0)]
    P += stairs(T, r); P += wards(T, r)
    # silt and what fell, along the low side
    for a, b, y, h, dp in ((60, 71, 1.6, 4.0, 1.8), (72.5, 92, 1.6, 4.0, 1.5), (94, 114, 1.6, 4.0, 1.5), (157, 183, 1.6, 4.0, 1.8), (15, 38, G_ + 0.3, 10.0, 1.0), (15, 40, E_ + 0.4, 15.0, 0.9), (15, 42, D_ + 0.4, 18.0, 0.9), (57, 78, F_ + 0.2, 12.4, 0.9)):
        w = lambda d, h=h: W(d, h) - 0.3; P.append(Y.wedge(a, b, y, w, 240 + int(a + y), dp, -1))
        for _ in range(12): m = box(r.uniform(0.6, 2.4), 0.09, r.uniform(0.2, 0.9), (C["wood"], g, k)[r.integers(3)]).R(r.normal(0, 0.1), r.uniform(0, 6), 0); P.append(m.R(0, 0, -math.pi / 2 + 0.35).T(-(w((a + b) / 2) - r.uniform(0.6, 1.4)), y + r.uniform(0.4, 1.5), zd(r.uniform(a + 1, b - 1))))
    P += Y.cables(r, 26, 16, 38, 5.0, lambda d: E_ + sh(d) - 0.3) + Y.cables(r, 26, 60, 112, 9.0, lambda d: F_ + sh(d) - 0.3) + Y.cables(r, 20, 158, 182, 8.0, lambda d: E_ - 0.3)
    return P


def stairs(T, r):
    """Round the shaft of the staircase, from the dome to D deck: landings, panelling, corridors, cabins; the reception room at its foot."""
    P = []; a0, a1, sx = SH; l0, l1, lx = a0 - 2.6, a1 + 2.6, 6.6; zA, zB = 80.4, 99.6; s0 = sh(90); cream, k = C["sup"], C["black"]
    for y, top, i in ((A_, BT, 0), (B_, A_, 1), (C_, B_, 2), (D_, C_, 3)):
        y0, y1 = y + s0, top + s0; ho = i < 3
        for e, (p, q) in enumerate((((-sx, a0), (sx, a0)), ((-sx, a1), (sx, a1)), ((-sx, a0), (-sx, a1)), ((sx, a0), (sx, a1)))):
            if ho: P.append(bar((p[0], y0 + 0.02, zd(p[1])), (q[0], y0 + 0.02, zd(q[1])), 0.42, 0.14, C["wood"], 4))
        for d in (a0 - 0.15, a1 + 0.15): P += [F(box(0.24, y1 - y0, 0.24, C["wood"]), 1.6).T(s * (sx + 0.15), y0, zd(d)) for s in (-1, 1)]
        if ho:                                                                            # what is left of the flights: the stringers, a few treads
            for s in (-1, 1):
                p, q = np.array([s * 2.9, y1 - 0.1, zd(a1 - 0.3)]), np.array([s * 2.9, y0 + 1.6, zd(a0 + 2.4)]); n = r.uniform(0.35, 1.0)
                for e in (-0.55, 0.55): P.append(F(tube([p + [e, 0, 0], p + (q - p) * n + [e, 0, 0]], 0.11, C["wood"], seg=5), 1.6))
                P += [F(box(1.1, 0.08, 0.34, C["wood"])).T(*(p + (q - p) * t)) for t in np.arange(0.06, n - 0.05, 0.085) if r.random() < 0.6]
        for s in (-1, 1):
            if i < 3:
                dr = [82.6, 86.0, 92.4, 97.6]; al = lambda d: (zB - d) if s > 0 else (d - zA); P.append(corrode(wall(*S.side(s * lx, zA, zB, s), y0, y1, [(al(d), 1.05, 0.95, 2.05) for d in dr], cream, 1.5), 0.24, 180 + 3 * i + s, cell=1.8, fine=0.9))
                for d in np.arange(l0 + 0.6, l1 - 0.3, 1.24):
                    if min(abs(d - q) for q in dr) > 1.1 and r.random() < 0.75: T.put("panel", d, s * (lx - 0.06), y0, -s * math.pi / 2, s=(1.0, (y1 - y0 - 0.25) / 2.35, 1.0))
                for d in dr: T.put("door", d - 0.44, s * (lx + 0.06), y0 + 0.02, math.pi / 2 + (1.45 if s < 0 else -1.5) * r.uniform(0.7, 1.0)) if r.random() < 0.6 else None
                for j, d in enumerate((84.4, 89.2, 94.8)):                                 # partitions of the cabins, empty; the washplaces stay on the bulkheads
                    xo = 9.75 if i == 0 else W(d, y0 + 1) - 0.15; p, q = ((lx, zd(d)), (xo, zd(d))) if s > 0 else ((-xo, zd(d)), (-lx, zd(d))); P.append(corrode(wall(p, q, y0, y1, [], cream, 1.6), 0.3, 200 + 9 * i + 2 * j + s, cell=2.0, fine=0.9))
                    if i: T.put("washstand", d - 0.3, s * (lx + 1.6), y0 + 0.02, 0.0); T.put("liner_basin", d + 0.36, s * (lx + 3.2), y0 + 0.02, math.pi)
                    if i and j == 1: T.put("liner_bath", d + 1.0, s * (lx + 5.0), y0 + 0.02, math.pi / 2)
            else:                                                                         # the reception room, from side to side: columns, leaded lights before the ports
                for d in (85.2, 90.9, 96.6):
                    for x in (4.9, 9.0): T.put("column", d, s * x, y0 - 0.02, 0.0, s=(1, (y1 - y0) / 2.45, 1))
                for d in np.arange(83.4, 98.6, 1.95): xx = W(d, y0 + 1.4) - 0.8; T.put("leaded", d, s * xx, y0 + 0.35, -s * math.pi / 2); P += [F(box(0.18, 0.4, 1.86, cream), 1.4).T(s * xx, y0, zd(d)), F(box(0.14, y1 - y0, 0.16, cream), 1.6).T(s * xx, y0, zd(d + 0.97))]
            for d in (83.2, 90.9, 98.2): T.put("lamp", d, s * 5.2, y1 - 0.32, 0.0)
        for d, dy in ((zA, 1), (zB, -1)): P.append(corrode(S.cross(d, y0, y1, [(5.0, 6.2, y0 + 0.1, y0 + 2.1), (-6.2, -5.0, y0 + 0.1, y0 + 2.1)], cream, hw=9.8 if i == 0 else None, cell=1.4), 0.1, 230 + i + int(d), cell=2.2))
        P += Y.cables(r, 16, l0, l1, lx - 0.3, y1 - 0.05); w = (lambda d, x=(9.7 if i == 0 else None), y=y0 + 1.2: x or W(d, y) - (0.9 if i == 3 else 0.2)); P.append(Y.wedge(zA + 0.3, zB - 0.3, y0 + 0.03, w, 236 + i, 0.8, -1))
        for _ in range(16):
            d = r.uniform(zA + 1, zB - 1); m = box(r.uniform(0.5, 1.9), 0.08, r.uniform(0.15, 0.6), (C["wood"], cream)[r.integers(2)]).R(r.normal(0, 0.1), r.uniform(0, 6), 0); P.append(m.R(0, 0, -math.pi / 2 + 0.3).T(-(w(d) - r.uniform(0.35, 1.0)), y0 + r.uniform(0.3, 1.8), zd(d)))
    return P


def wards(T, r):
    """The iron cots of the wards, fallen in a heap against the low side."""
    P = []
    for a, b, y, h in ((81.5, 98.5, C_, 0.9), (81.5, 98.5, B_, 0.9), (81.5, 98.5, D_, 0.9), (60.5, 78.0, C_, 0.9), (17.0, 37.0, D_, 0.7)):
        for i in range(6): d = r.uniform(a, b); y0 = y + sh(d); T.put("bed", d, -(W(d, y0 + 1.2) - (1.5 if y == D_ and a > 80 else 0.75) - 0.55 * (i % 2)), y0 + r.uniform(0.7, 1.7), r.uniform(-0.5, 0.5), rz=-1.45 + r.normal(0, 0.18), rx=r.normal(0, 0.12))
    return P


def seabed(T, Tb, r):
    """On the sand, on the side her decks face (-x): a funnel by the boat deck, the others beyond the stern; the foremast; davits, boats' gear, plates."""
    P = []; g = C["grey"]
    for k, (d, x, a) in enumerate(((84.0, -29.0, 0.35), (252.0, -46.0, 1.1), (276.0, -14.0, 2.2), (283.0, -44.0, 0.2))):
        m = keep(Y.funnel(L / 2, 0, 2.9, 3.68, 24.0, 0, rot=0.2, seed=330 + k, seg=32)); m = m.R(0, 0, 1.55); m.v[:, 1] *= 0.42; m.v[:, 1] += 0.7 * (fbm(m.v, 0.16, 340 + k, 2) - 0.5); P.append(m.R(0, a, 0).T(x + 9 * math.cos(a), 1.0, zd(d)))
    at = lambda t: np.array([-14.0 - 24.0 * t, 0.6 + 2.2 * (1 - t) ** 3, zd(43.0) + 9.0 * math.sin(1.9 * t) - 4 * t]); P.append(Y._pole([at(k) for k in np.linspace(0, 1, 16)], np.linspace(0.5, 0.26, 16), C["buff"], 12)); q = at(0.52)
    P += [F(lathe([(0.95, 0), (1.0, 0.6), (1.0, 1.2), (0.9, 1.2), (0.88, 0.1), (0, 0.08)], C["buff"], seg=14), 0.9).R(0, 0, 1.3).T(q[0], 0.95, q[2] + 0.75)]                       # its crow's nest
    P += [F(tube([at(0.9), at(0.9) + [3.0, -0.4, 6.0], at(0.9) + [9.0, -0.5, 9.0]], 0.07, C["black"], seg=4))]
    for d, x, a in ((66, -21, 0.5), (78, -25, 2.0), (95, -19, 4.0), (118, -20, 5.2), (142, -22, 1.0), (176, -21, 3.0), (203, -19, 0.2)): T.put("cowl", d, x, 0.45, a, rz=1.45, s=1.1)
    for d, x, a in ((52, -18, 0.4), (216, -17, 1.2)): T.put("winch", d, x, 0.1, a, rz=0.12)
    for d, x, a in ((71, -24.0, 0.4), (170, -27.0, -0.5), (196, -24.5, 0.9)): Q = lattice((x, 0.4, zd(d)), (x - 7.5 * math.cos(a), 0.5, zd(d) + 7.5 * math.sin(a)), 0.95, 0.5, (math.sin(a), 0, math.cos(a)), g, 7, 0.13); P += Q                # arms of the gantries of the low side
    P += Y.scraps(r, 60, 60, 205, (-20, 4.5), 360, 0.42, (1.2, 5.0), ("sup", "deck", "sup"), 0.6) + Y.scraps(r, 26, 28, 62, (-14, 6), 440, 0.42, (1.2, 4.6), ("hull", "low", "deck"), 0.8) + Y.scraps(r, 24, 215, 285, (-28, 13), 480, 0.4, (1.0, 4.0), ("sup", "fun"), 0.5)
    P += Y.scraps(r, 16, 34, 60, (16, 5), 520, 0.42, (1.2, 4.0), ("low", "hull"), 0.8)
    return P


OUT = ("bitts", "winch", "cowl", "anchor", "boat", "door", "window", "capstan", "skylight", "binnacle", "crane", "porthole", "welin", "windlass", "telemotor")


class Bent(Lay):
    """On her starboard side; the bow bent and turned about the great hole, fallen onto the sand, its low side crushed."""
    A, TW = -0.24, -0.16

    def __call__(self, v):
        v = np.asarray(v, float).copy(); d = self.L / 2 - v[:, 2]; k = 1 - sstep(38.0, 58.0, d); z0, y0 = zd(52.0), 14.0
        c = 1 - sstep(8, 40, d); lim = -np.maximum(W_(d, v[:, 1]) * (1 - 0.30 * c), 0.02); n = 0.8 * c * (fbm(v, 0.3, 91, 2) - 0.5); v[:, 0] = np.where(v[:, 0] < lim, lim + 0.25 * (v[:, 0] - lim) + n, v[:, 0] + n * 0.5)
        t = self.TW * k; co, si = np.cos(t), np.sin(t); x, y = v[:, 0].copy(), v[:, 1] - y0; v[:, 0], v[:, 1] = x * co + y * si, y0 - x * si + y * co
        a = self.A * k; co, si = np.cos(a), np.sin(a); y, z = v[:, 1] - y0, v[:, 2] - z0; v[:, 1], v[:, 2] = y0 + y * co - z * si, z0 + y * si + z * co
        v += np.stack([(fbm(v, f, 95 + i, 2) - 0.5) * a for i, (f, a) in enumerate(((0.11, 3.4), (0.14, 3.0), (0.13, 3.8)))], 1) * c[:, None]; v[:, 0] -= 5.5 * k ** 1.3; return super().__call__(v)

    @property
    def bow(self): return qmul(self.turn, qmul(_q(self.A, 0), _q(-self.TW, 2)))


W_ = lambda d, y: np.asarray(Y.half(d, np.clip(y, 0.3, 25)))


class Two:
    """The pieces of the ship, with those of the bent bow apart."""
    def __init__(self, a, b): self.a, self.b = a, b
    def put(self, kind, d, *q, **k): (self.b if d < 47 else self.a).put(kind, d, *q, **k)


LAY = Bent(L, math.radians(-85), 0.0, 135, 300, warp=0.16); LAY.lift = 11.7                    # (the lift is worked out again in wreck())


def wreck():
    Y.mode(False); r = np.random.default_rng(1916); lay, sand = Bent(L, math.radians(-85), 0.0, 135, 300, warp=0.16), Lay(L, 0, 0, 135, 360, warp=0)
    T = Two(Things(L, lay, lay.turn, OUT), Things(L, lay, lay.bow, OUT)); Tg = Things(L, sand, sand.turn, OUT)
    h, i, g = keep(hull(T, r)), keep(inside(T, r)), keep(seabed(Tg, T, r)); lay.rest(h.v[(h.v[:, 1] < C_) & (dist(h.v) > 70) & (dist(h.v) < 200)], 2.6); print('lift', round(lay.lift, 2)); h.v, i.v = lay(h.v), lay(i.v)
    for n, q in (("hull", h), ("inside", i), ("sand", g)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return h, i, g, (T.a, T.b, Tg)


# ── As she sailed ────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1915); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = Y.waterline(Y.hull(0.02, L - 0.02, 0, 21, cell=3.4), WL - 0.2) + ends(T, r) + upper(T, r) + funnels()
    Y.row(T, 14, 250, up(17.9), 1.9); Y.row(T, 20, 244, up(15.4), 2.1); Y.row(T, 60, 238, up(12.0), 2.6); Y.row(T, 5, 38, up(B_ - 1.3), 2.2); Y.row(T, 228, 262, up(B_ - 1.3), 2.2)
    for s in (-1, 1):
        cuts = [5.0] + [q for c in CROSS for q in (c - 4.6, c + 4.6)] + [262.0]
        for a, b in zip(cuts[::2], cuts[1::2]): P.append(Y.paint(a, b, up(13.0), up(14.5), s, C["green"], 0.09))
        for c in CROSS: P += [Y.paint(c - 1.05, c + 1.05, up(10.7), up(16.8), s, C["red"], 0.1, 0.7), Y.paint(c - 3.05, c + 3.05, up(12.7), up(14.8), s, C["red"], 0.12, 0.7)]
        for d in np.arange(209.5, 224, 3.0): P.append(Y.paint(d + 0.3, d + 2.7, up(C_ + 1.2), up(C_ + 2.3), s, (0.05, 0.055, 0.06), 0.06))
        P.append(tube([(s * (W(d, B_) + 0.06), Y.top(d) if d < FCE else B_ + sh(d), zd(d)) for d in np.r_[np.linspace(1.5, FCE - 0.2, 14)]], 0.09, C["sup"], seg=4))
    # masts with their shrouds, stays and the wires of the wireless
    for d, h, y in ((46.0 + 3.2, 42.0, C_), (216.9, 36.0, B_)):
        P += Y.mast(d, y + sh(d), y + sh(d) + h, 0.5, 3.0)
        for s in (-1, 1): P += [tube([(s * 0.3, y + h * 0.72, zd(d + 2.1)), (s * (W(d, y) - 0.2), y + sh(d) + 1.0, zd(d + e))], 0.035, C["black"], seg=3) for e in (1.5, 3.5, 5.5, 7.5)]
    P += [cyl(0.95, 0.95, 1.2, C["buff"], seg=14, caps=False).T(0, C_ + 15.0, zd(49.6)), cyl(0.95, 0.95, 0.07, C["buff"], seg=14).T(0, C_ + 15.0, zd(49.6)), tube([(0, C_ + 41.5, zd(52.1)), (0, B_ + 1.4, zd(1.6))], 0.04, C["black"], seg=3)] + [tube([(x, C_ + 40.5, zd(52.2)), (x, C_ + 37.0, zd(135)), (x, B_ + 34.5, zd(219.4))], 0.022, C["black"], seg=3) for x in (-1.2, 1.2)]
    P += [tube([(-1.5, y, zd(d)), (1.5, y, zd(d))], 0.07, C["buff"], seg=5) for y, d in ((C_ + 40.5, 52.2), (B_ + 34.5, 219.4))] + [cyl(0.07, 0.05, 6.0, C["sup"], seg=6).R(-0.25, 0, 0).T(0, B_ + sh(266), zd(266.5))]
    # the dome of the staircase, skylights
    pr = [(3.6, 0.0), (3.5, 0.5), (3.0, 1.1), (2.0, 1.65), (0, 1.95)]; P += [lathe(pr, (0.62, 0.72, 0.74), seg=24).T(0, BT + 2.7 + sh(91), zd(90.9))] + [tube([(q * math.cos(a) * 1.01, BT + 2.74 + sh(91) + h, zd(90.9) + q * math.sin(a) * 1.01) for q, h in pr], 0.05, C["sup"], seg=4) for a in np.linspace(0, 2 * math.pi, 13)[:-1]]
    for d, y in ((67.0, 2.6), (111.0, 2.4), (118.0, 2.4), (138.0, 2.4), (146.0, 2.4), (166.0, 2.4), (173.0, 2.4), (190.0, 2.6)): T.put("skylight", d, 0.0, BT + y + sh(d), 0.0, s=0.95)
    T.put("binnacle", 119.8 - 5.2, 0.0, BT + 2.4, 0.0); P.append(box(3.0, 0.1, 3.0, C["wood"]).T(0, BT + 2.38, zd(114.6)))
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
