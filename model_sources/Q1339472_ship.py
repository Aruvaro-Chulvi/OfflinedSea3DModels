"""
The Empress of Ireland, whole (mode(True)) as she sailed in 1914, or as the wreck on her starboard side. Used by Q1339472_empress_of_ireland.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile after photographs of the ship: straight stem, long forecastle with the raked foremast, a short well before the white house, two raked buff funnels,
the mainmast at the after end of the house, a counter stern. The wreck after the published dive reports: whole, on her starboard side, the
superstructure gone, the decks in place, her name on the bow, the opening of the 1914 salvors in the port side with the way to the mail and baggage rooms
and its hanging cables, the saloon with its tables still fixed to the floor, silt up to half of the rooms, one screw gone. The wound of the
collision is on the side underneath. The list, the holes, the plan of the rooms and what lies round her are a reasonable reconstruction, not a survey.
She is the grave of 1,012 people and a national historic site: nothing of theirs is shown.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall, torn_plate, bent_frame, refine
from yardkit import Yard, Lay, Fall, Nets, keep, engine, davit

L, B, WL = 173.7, 20.0, 8.3
OR, LO, MA, UP, SH, PR, UB, BT = 3.9, 6.4, 9.1, 11.8, 14.5, 17.1, 19.7, 22.2            # orlop, lower, main, upper, shelter decks; promenades; boat deck
FCE, H0, H1_ = 47.0, 57.0, 151.0
FUN = (90.0, 110.5); FM, MM = 39.6, 147.0
H1 = [(20.0, 25.5, 2.3), (31.0, 36.5, 2.4), (49.0, 54.0, 2.6)]; H2 = [(153.0, 157.5, 2.2)]
CAS = [(d - 3.4, d + 3.4, 2.4) for d in FUN]; ENG = (118.0, 129.0, 2.5); SHAFT = (70.0, 75.0, 2.6)
OPEN = CAS + [ENG, SHAFT]; BOATS = tuple(73.0 + 9.6 * k for k in range(8))
C_NEW = dict(hull=(0.05, 0.05, 0.055), low=(0.38, 0.11, 0.08), deck=(0.6, 0.5, 0.36), sup=(0.87, 0.86, 0.82), buff=(0.62, 0.45, 0.24), black=(0.05, 0.05, 0.055), grey=(0.45, 0.45, 0.43), wood=(0.45, 0.3, 0.17), fun=(0.86, 0.62, 0.2), brass=(0.62, 0.48, 0.2), white=(0.87, 0.86, 0.82))
C_OLD = dict(hull=(0.44, 0.38, 0.3), low=(0.43, 0.34, 0.27), deck=(0.42, 0.36, 0.27), sup=(0.54, 0.5, 0.42), buff=(0.47, 0.41, 0.31), black=(0.35, 0.29, 0.23), grey=(0.44, 0.39, 0.32), wood=(0.35, 0.28, 0.2), fun=(0.48, 0.4, 0.29), brass=(0.5, 0.42, 0.24), white=(0.6, 0.56, 0.47))
Y = Yard(L, B, SH, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.0, 3, 24], [4.6, 1.8, 0.6, 0.0]), rise=(0.9, 0.985, 9.0), sheer=(2.4, 1.3), ent=(50, 37), entp=(1.25, 0.8), enty=(2.5, 16.0),
         run=(0.68, 2.2, 0.24, 0.62), runy=(4.8, 13.0), bilge=(4.2, 1.8), full=(1.8, 7.0), rows=[0, 1.5, 3.2, 5.0, 6.8, 8.6, 10.4, 12.2, 13.8, 15.4, 17.2, 19.6], plate=8.2)
Y.counter(15.0, 7.2, 8.5, 15.5)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(Y.deck_at(d)) - SH
up = lambda y: (lambda d: y + sh(d))
Y.top = lambda d: PR + sh(d) + (1.0 if d < 8 else 0.05) if d < FCE else SH + sh(d) + 1.05
wd = lambda y, less=0.05: (lambda d: max(0.05, W(d, y) - less))
hb = lambda d: max(0.05, min(W(d, SH) - 0.1, 9.9))


def ends(T, r):
    P = [Y.level(0.5, FCE, up(PR), H1[:2], 0.12, 31), Y.level(FCE, H0 + 1, up(SH), H1[2:], 0.16, 33), Y.level(H1_ - 1, L - 0.4, up(SH), H2, 0.18, 32)]; b, c = up(PR), up(SH)
    P.append(Z(S.cross(FCE, c(FCE), b(FCE), [] if Y.NEW else [(-6.4, -5.4, c(FCE) + 0.2, c(FCE) + 2.2), (5.4, 6.4, c(FCE) + 0.2, c(FCE) + 2.2)], C["sup"]), 0.1, 34))
    for i, (a, e, w) in enumerate(H1 + H2): P += Y.coaming(a, e, w, (b if i < 2 else c)((a + e) / 2), 0.9)
    if Y.NEW: T.put("windlass", 9.0, 0, b(9), 0.0, s=1.05)
    for s in (-1, 1):
        P += Y.rail(Y.edge(8, FCE - 0.3, b, s, n=12), 36 + s, 0.45) + Y.rail(Y.edge(158, L - 1.4, up(SH + 1.05), s, n=5), 38 + s, 0.6, h=0.5, wires=())
        for d, y in ((10.5, b), (17.0, b), (44.0, b), (160.0, c), (168.0, c)): T.put("bitts", d, s * (W(d, SH) - 1.0), y(d), 0.0, s=0.9)
        for d, x, y in ((13.5, 2.2, b), (163.0, 2.6, c)): T.put("capstan", d, s * x, y(d), 0.0, s=0.9)
        for d, x in ((27.0, 2.0), (29.6, 2.0), (41.8, 2.2), (45.2, 2.2)): T.put("winch", d, s * x, b(d), math.pi / 2, s=0.9)
        for d in (150.6 if False else 159.0,): T.put("winch", d, s * 2.2, c(d), math.pi / 2, s=0.9)
        for d, x, y in ((37.6, 5.2, b), (55.4, 6.2, c), (161.0, 5.0, c)): T.put("cowl", d, s * x, y(d), 0.0, s=1.0) if Y.NEW or s > 0 else None
        if Y.NEW or s > 0: T.put("anchor", 6.0, s * (W(6.0, 14.6) + 0.26), 12.4, 0.0, s=0.95)
        P.append(F(tube([(s * 1.0, b(9) + 0.6, zd(9.2)), (s * 1.3, b(7) + 0.2, zd(7)), (s * 1.4, b(5.4) + 0.12, zd(5.2))], 0.15, C["black"], seg=6))); P.append(F(lathe([(0.32, -0.12), (0.56, 0), (0.32, 0.14)], C["black"], seg=12)).R(0, 0, math.pi / 2).T(s * (W(6, 16) + 0.02), 16.0, zd(6)))
        P += Y.name("EMPRESS OF IRELAND", 9.5, up(15.55), 0.72, s, C["brass"] if Y.NEW else C["white"]) if Y.NEW or s > 0 else []
    P.append(F(tube([(0, b(4), zd(4.2)), (0, b(4) + 2.6, zd(3.8)), (0, b(4) + 3.6, zd(1.6)), (0, b(4) + 3.4, zd(0.3))], 0.15, C["buff"], seg=6)))
    return P + Y.rudder(166.0, 0.8, 9.6, 4.6) + Y.twin(159.6, 4.6, 3.9, 2.75, 4, (-1, 1) if Y.NEW else (-1,))


def upper(T, r):
    """As she sailed: the white side, two open promenades, the boat deck, bridge, funnels, masts."""
    P = []; w = (0.75, 0.95, 1.5, 2.3); q = lambda y: (lambda d: y + min(sh(d), 0.6)); x0 = 9.75
    P += Y.strake(H0 - 0.1, H1_, up(SH), q(PR), C["sup"]) + [Y.level(H0, H1_, q(PR), [], 0, 50, x=hb), Y.level(H0 + 1, H1_ - 3, q(UB), [], 0, 51, x=hb), Y.level(H0 + 2, H1_ - 4, q(BT), [], 0, 52, x=hb)]
    for d in np.arange(H0 + 2, H1_ - 1, 1.95):
        for s in (-1, 1): T.put("porthole", d, s * (W(d, SH) + 0.05), up(SH)(d) + 1.35, s * math.pi / 2, s=1.0)
    for y0, y1, x, a, b in ((SH, PR, 9.0, H0 + 0.1, H0 + 8), (PR, UB, 7.6, H0 + 0.6, H1_ - 4), (UB, BT, 7.2, H0 + 2.4, H1_ - 6)): P += Y.house(T, a, b, x, q(y0)(a) + 0.05, y1 + (0.3 if a < 60 else 0), w, tuple(d for d in (72, 98, 124) if d < b), seed=60 + int(y0), fwin=(0.75, 0.9, 1.5, 1.7))
    for y0, y1, b, close in ((PR, UB, H1_ - 3, 74), (UB, BT, H1_ - 4, 66)):
        for s in (-1, 1):
            P += [cyl(0.07, 0.07, y1 - y0, C["sup"], seg=6).T(s * (hb(d) - 0.1), q(y0)(d), zd(d)) for d in np.arange(close, b, 3.0)] + Y.rail([(s * (hb(d) - 0.1), q(y0)(d), zd(d)) for d in np.linspace(close, b, 26)], 0)
        P += Y.strake(H0 + (1.0 if y0 == PR else 2.0), close, q(y0), q(y1), C["sup"])
    for s in (-1, 1):
        P += Y.rail([(s * (hb(d) - 0.1), q(BT)(d), zd(d)) for d in np.linspace(H0 + 3, H1_ - 4, 30)], 0)
        for d in BOATS:
            x = hb(d); y = q(BT)(d); T.put("boat", d, s * (x + 0.35), y + 1.3, 0.0, s=(1.05, 1.0, 1.15)); P += [davit(s * (x - 0.5), y, zd(d + e), s, C["sup"], 3.6, 1.1, 0.11) for e in (-3.4, 3.4)]
        for d, x in ((82, 4.8), (85.5, 3.2), (97.5, 4.4), (102, 3.4), (106, 4.6), (116, 4.6), (120, 3.6), (126, 4.4), (133, 4.0), (139, 4.2)): T.put("cowl", d, s * x, BT, 0.0, s=1.12)
    P += Y.house(T, 62.0, 79.0, 5.4, BT, BT + 2.5, w, (74,), seed=70) + Y.house(T, 86, 95.0, 3.6, BT, BT + 2.0, None or (0.6, 0.7, 1.3, 2.6), (), seed=74) + Y.house(T, 106, 130.0, 3.6, BT, BT + 2.0, (0.6, 0.7, 1.3, 2.6), (), seed=78) + Y.house(T, 135, 144.0, 4.2, BT, BT + 2.4, w, (140,), seed=82)
    P += [box(2 * x + 0.4, 0.12, b - a + 0.4, C["deck"]).T(0, BT + h, zd((a + b) / 2)) for a, b, x, h in ((62, 79, 5.4, 2.5), (86, 95, 3.6, 2.0), (106, 130, 3.6, 2.0), (135, 144, 4.2, 2.4))]
    yb = BT + 2.6; P += [box(19.6, 0.14, 3.0, C["deck"]).T(0, yb, zd(63.0)), box(19.6, 1.05, 0.1, C["sup"]).T(0, yb + 0.1, zd(61.6))] + Y.house(T, 62.4, 66.6, 3.4, yb + 0.1, yb + 2.4, (0.7, 0.8, 1.5, 1.2), (), seed=90) + [box(7.4, 0.12, 4.8, C["sup"]).T(0, yb + 2.4, zd(64.5))] + [cyl(0.09, 0.09, 2.6, C["sup"], seg=6).T(s * 9.4, BT, zd(63)) for s in (-1, 1)]; T.put("binnacle", 64.5, 0, yb + 2.5, 0.0)
    for k, d in enumerate(FUN): P += Y.funnel(d, BT + 1.9, 2.05, 2.6, 16.0, 1.5, seed=80 + k, seg=32) + [tube([(s * 2.0, BT + 14.5, zd(d) + e * 1.6 - 1.2), (s * 6.8, BT + 0.2, zd(d) + e * 5.0)], 0.028, C["black"], seg=3) for s in (-1, 1) for e in (-1, 1)]
    T.put("skylight", 123.5, 0, BT + 2.1, 0.0, s=(1.7, 1.2, 1.6))
    for d, y, h, rk in ((FM, up(PR)(FM), 37.0, 5.4), (MM, q(PR)(MM), 36.0, 3.6)):
        P += Y.mast(d, y, y + h, 0.42, rk)
        for s in (-1, 1): P += [tube([(s * 0.3, y + h * 0.66, zd(d + rk * 0.66)), (s * (W(d, SH) - 0.4), y + 0.1, zd(d + e))], 0.032, C["black"], seg=3) for e in (0.5, 2.7, 4.9, 7.1)]; P.append(Y.boom((s * 0.9, y + 2.4, zd(d - 0.6)), (s * 2.6, y + 3.6, zd(d - 14)), 0.16) if d < 60 else Y.boom((s * 0.9, y + 2.0, zd(d + 0.6)), (s * 2.4, y + 2.6, zd(d + 11)), 0.15))
    P += [cyl(0.75, 0.75, 1.1, C["buff"], seg=14, caps=False).T(0, PR + 17.6, zd(FM + 3.0)), cyl(0.75, 0.75, 0.08, C["buff"], seg=14).T(0, PR + 17.6, zd(FM + 3.0))] + [tube([(x, PR + 37, zd(FM + 5.2)), (x, PR + 34, zd(MM + 3.4))], 0.022, C["black"], seg=3) for x in (-0.8, 0.8)]
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
HOLES = ((98.5, 13.0, 2.9, 2.3), (124.0, 11.0, 4.4, 3.0), (137.0, 13.2, 2.6, 1.7), (60.0, 7.6, 2.6, 1.9), (28.0, 11.6, 2.0, 1.7))      # the first: the opening of the salvors, cut square


def hull(T, r):
    n = lambda p, k: 0.9 * (fbm(p, 0.35, k, 3) - 0.5)
    hole = lambda p: np.maximum.reduce([np.minimum(1.0 - np.abs(dist(p) - HOLES[0][0]) / HOLES[0][2], 1.0 - np.abs(p[:, 1] - HOLES[0][1]) / HOLES[0][3]) + 0.12 * n(p, 9)] + [1.0 - np.hypot((dist(p) - a) / u, (p[:, 1] - b) / w) + n(p, 12) for a, b, u, w in HOLES[1:]])
    wound = lambda p: 1.0 - np.maximum(np.abs(dist(p) - 84.0) / (1.6 + 0.24 * p[:, 1]), np.abs(p[:, 1] - 8.0) / 6.0) + n(p, 15)
    P = Y.hull(0.02, L - 0.02, 0.16, 21, cut=lambda p, s: hole(p) if s > 0 else wound(p), cell=3.0, where=lambda p: 0.4 + 0.6 * sstep(50, 110, dist(p)))
    ok = lambda d, y: all(abs(d - h[0]) > h[2] + 0.8 or abs(y - h[1]) > h[3] + 0.8 for h in HOLES); P += S.frames(3.5, 164, lambda d: max(1.4, float(Y.keel(d)) + 0.5), lambda d: SH + sh(d) - 0.05, 1.6, C["black"], 0.28, skip=lambda d, s: abs(d - 98.5) < 3)
    for y, a, b, e in ((13.0, 7, 166, 2.0), (10.4, 12, 160, 2.1), (7.8, 58, 140, 3.0)): Y.row(T, a, b, up(y), e, s=(1,), skip=lambda d, _, y=y: not ok(d, y))
    P.append(corrode(S.floor(H0, H1_, up(SH), wd(SH), OPEN, C["deck"], step=2.4), 0.2, 40, cell=2.4, fine=1.1)); P += Y.beams(4, FCE, up(PR), 1.6, 0.26, holes=H1[:2]) + Y.beams(FCE + 1, 168, up(SH), 1.6, 0.26, holes=H1[2:] + H2 + OPEN)
    st = lambda seed, h: (lambda p: p[:, 1] - SH - h - 2.2 * np.clip(fbm(p, 0.22, seed, 3) - 0.42, 0, 1) * 3)                        # the feet of the house
    for s in (-1, 1): P.append(corrode(wall(*S.side(s * 7.4, H0 + 1, H1_ - 4, s), SH - 0.05, PR + 0.2, [], C["sup"], 1.7), 0.22, 60 + s, cut=st(120 + s, 0.1), fine=1.0))
    for k, d in enumerate((H0 + 1, 80.0, 104.0, 131.0, H1_ - 4)): P.append(corrode(wall((-7.4, zd(d)), (7.4, zd(d)), SH - 0.05, PR + 0.1, [], C["sup"], 1.7), 0.24, 64 + k, cut=st(124 + k, 0.2), fine=1.0))
    m = keep(Y.strake(H0, H1_, up(SH), up(PR), C["sup"], step=1.6)); m = Mesh(m.v, m.f[m.v[m.f].mean(1)[:, 0] > 0], m.c); P.append(corrode(m, 0.22, 70, cut=st(130, 1.0), fine=1.0))
    for a, b, w in CAS + [ENG]:                                                           # the coamings of casings and skylight
        for s in (-1, 1): P.append(corrode(wall(*S.side(s * w, a, b, s), SH - 0.05, SH + 1.4, [], C["grey"], 1.4), 0.16, 90 + int(a) + s, cut=st(140 + int(a), 0.6), fine=0.9))
        for d in (a, b): P.append(corrode(wall((-w, zd(d)), (w, zd(d)), SH - 0.05, SH + 1.4, [], C["grey"], 1.4), 0.16, 92 + int(d), cut=st(141 + int(d), 0.6), fine=0.9))
    for d in BOATS:
        if r.random() < 0.5: P.append(F(davit(8.9, SH, zd(d + 3.4), 1, C["grey"], r.uniform(2.4, 3.4), 1.1, 0.12), 1.5))
    y = up(PR); P.append(Y._pole([(0, y(FM) - 0.2 + 1.3 * k, zd(FM) - 0.18 * k) for k in range(5)], np.linspace(0.42, 0.38, 5), C["buff"], 12)); P.append(Y._pole([(0, SH + 1.2 * k, zd(MM) - 0.1 * k) for k in range(4)], np.linspace(0.4, 0.37, 4), C["buff"], 12))
    return P + ends(T, r)


def table(x, y, d, C, ln=2.6):
    """A table of the saloon on its iron feet, bolted to the deck."""
    return keep([F(box(1.0, 0.09, ln, C["wood"]), 0.9).T(x, y + 0.74, zd(d))] + [q for e in (-1, 1) for q in (cyl(0.06, 0.06, 0.72, C["grey"], seg=7).T(x, y + 0.03, zd(d) + e * ln * 0.32), cyl(0.26, 0.26, 0.07, C["grey"], seg=10).T(x, y, zd(d) + e * ln * 0.32))])


def inside(T, r):
    P = []; k, g, lo, sup = C["black"], C["grey"], C["low"], C["sup"]
    P.append(corrode(S.floor(8, 156, 1.5, lambda d: W(d, 1.8) - 0.1, [], lo, step=3.0), 0.03, 120, cell=3.4))
    for y, a, b, ho, rot, sd in ((UP, 5, 166, H1 + H2 + OPEN, 0.12, 1), (MA, 6, 164, H1 + H2 + CAS + [ENG], 0.12, 2), (LO, 7, 60, H1, 0.12, 3), (LO, 136, 160, H2, 0.12, 4), (OR, 8, 58, H1, 0.12, 5)):
        P.append(corrode(S.floor(a, b, up(y), wd(y), ho, C["deck"], step=2.8), rot, 121 + sd, cell=3.0, fine=1.3)); P += Y.beams(a + 0.6, min(b, 160), up(y), 1.6 if b < 70 else 2.4, 0.26, 0.12, holes=ho)
    for d, hs in ((7.0, []), (18.0, [(-0.9, 0.9, 7.2, 9.0)]), (29.0, [(-1.0, 1.2, 7.0, 8.9), (-1.3, 1.0, 12.8, 14.8)]), (46.6, [(-1.1, 1.3, 6.8, 8.9), (0.6, 2.4, 12.4, 14.4), (-1.0, 1.0, 1.8, 3.8)]), (59.0, [(-1.0, 1.0, 1.7, 3.8), (-2.4, -1.0, 9.3, 11.4)]), (78.0, [(-0.9, 0.9, 1.6, 3.7)]), (98.0, [(-0.9, 0.9, 1.6, 3.7)]), (115.0, [(-0.9, 0.9, 1.6, 3.7)]), (131.5, []), (148.0, [])):
        P.append(corrode(S.cross(d, 1.4 + float(Y.keel(d)), (SH if d < 57 else MA) + sh(d) - 0.05, hs, lo, cell=2.0), 0.06, 130 + int(d), cell=2.8, fine=1.2)); P += [F(box(0.16, hs[0][3] - hs[0][2], hs[0][1] - hs[0][0], k), 1.4).T(hs[0][1] + 0.22, hs[0][2], zd(d + 0.4 + (hs[0][1] - hs[0][0]) / 2))] if hs else []
    for a, b, hw in CAS + [ENG]:
        for s in (-1, 1): P.append(corrode(wall(*S.side(s * hw, a, b, s), MA, SH, [], k, 2.2), 0.1, 160 + int(a) + s, cell=3.0, fine=1.3))
        for d in (a, b): P.append(corrode(wall((-hw, zd(d)), (hw, zd(d)), MA, SH, [], k, 2.2), 0.1, 162 + int(d), cell=3.0, fine=1.3))
    P += Y.ladder((1.0, LO + sh(22), zd(20.6)), (1.0, PR + sh(22), zd(20.6)), 0.6)
    # boilers in three pairs of rows; the uptakes to each funnel
    for d in (66.0, 72.8, 85.0, 91.8, 104.8, 110.0):
        for x in (-4.9, 0.0, 4.9): T.put("boiler", d - 2.9, x, 4.3, 0.0, s=(1, 1, 0.5)); T.put("boiler", d + 2.9, x, 4.3, math.pi, s=(1, 1, 0.5)) if d < 100 else None; P.append(F(box(3.4, 1.0, 4.6 if d < 100 else 2.4, k), 2.4).T(x, 1.5, zd(d if d < 100 else d - 1.4))); f = min(FUN, key=lambda q: abs(q - d)); P.append(F(tube([(x, 6.5, zd(d)), (x * 0.7, 7.6, zd(d * 0.6 + f * 0.4)), (x * 0.3, 9.6, zd(f))], 0.55, k, seg=8), 2.6))
    # the two quadruple-expansion engines
    for s in (-1, 1):
        P += [engine([0.62, 0.86, 1.2, 1.45], 8.8, C, 13.0, 3.4).T(s * 4.5, 1.5, zd(116.4)), F(cyl(0.26, 0.26, 28, g, seg=10), 4).R(math.pi / 2, 0, 0).T(s * 4.5, 3.4, zd(144.0))]
        for y in (4.8, 7.4):
            for a in np.arange(116.6, 130.0, 3.0): P.append(Y.grating(1.9, 2.95).T(s * 1.2, y, zd(a + 1.5)) if y > 6 or s > 0 else Mesh())
            P += Y.rail([(s * 2.2, y, zd(116.8)), (s * 2.2, y, zd(130.6))], 170 + s + int(y), 0.3) + (Y.ladder((s * 1.2, y - 2.6, zd(118.0)), (s * 1.2, y, zd(119.6)), 0.6) if y > 6 or s > 0 else [])
        for y, x in ((8.4, 8.6), (7.4, 8.9), (3.4, 7.8)): P += Y.pipes(116, 131, ((y, s * x, 0.18),), (121.0, 128.0))
    # the saloon on the shelter deck's underside: tables fixed to the floor, now hanging; columns, the well of the stairs
    y0 = UP
    for s in (-1, 1):
        for d in (61.4, 65.0, 68.6, 77.4, 81.0, 84.4):
            for x in (4.2, 7.4):
                if W(d, y0) > x + 1.0 and r.random() < 0.85:
                    P.append(table(s * x, y0, d, C))
                    for e in (-0.75, 0.75):
                        for q in (-1, 1):
                            if r.random() < 0.6: T.put("chair", d + e, s * x + q * 0.95, y0, q * math.pi / 2 + r.normal(0, 0.3))
        for d in (63.2, 70.0, 75.0, 82.6): T.put("column", d, s * 2.85, y0, 0.0, s=(1, (SH - UP) / 2.45, 1))
        for d in (64.0, 80.0): T.put("lamp", d, s * 5.8, SH - 0.3, 0.0)
        P += [F(tube([(s * 1.6 + e, SH - 0.05, zd(74.6)), (s * 1.6 + e, y0 + 0.3, zd(70.8))], 0.12, C["wood"], seg=5), 1.5) for e in (-0.6, 0.6)] + [F(box(1.2, 0.07, 0.3, C["wood"])).T(s * 1.6, y0 + 0.3 + (SH - y0 - 0.35) * u, zd(70.8 + 3.8 * u)) for u in np.arange(0.05, 1, 0.1) if r.random() < 0.7]
    P.append(corrode(S.cross(86.4, UP, SH, [(-5.6, -4.6, UP + 0.1, UP + 2.1), (4.6, 5.6, UP + 0.1, UP + 2.1)], sup, cell=1.5), 0.12, 176, cell=2.0))
    # the galley beside the opening, its ranges; the passage to the baggage and mail rooms: racks and shelves, empty
    for x in (5.4, 7.6): P += [F(box(1.0, 0.95, 3.4, k), 1.0).T(x, UP, zd(92.0)), F(box(1.1, 0.08, 3.6, g), 1.0).T(x, UP + 0.95, zd(92.0)), F(cyl(0.2, 0.2, SH - UP - 1.0, k, seg=8)).T(x, UP + 1.0, zd(93.3))] + [box(0.06, 0.4, 0.7, g).T(x - 0.52, UP + 0.25, zd(92 + e)) for e in (-1.1, 0, 1.1)]
    P.append(corrode(wall(*S.side(3.4, 95.2, 116.0, 1), UP, SH, [(2.0, 1.1, 1.0, 2.1), (8.5, 1.1, 1.0, 2.1), (14.5, 1.3, 1.6, 1.0)], sup, 1.5), 0.12, 180)); P.append(corrode(S.cross(95.2, UP, SH, [(4.4, 5.6, UP + 0.1, UP + 2.2)], sup, cell=1.5), 0.12, 181, cell=2.0))
    for d in (104.0, 107.0, 110.0, 113.0): P += [F(box(0.09, 2.1, 0.09, C["wood"])).T(x, UP, zd(d)) for x in (4.6, 6.2, 7.8)] + [F(box(3.3, 0.07, 0.7, C["wood"]), 1.2).T(6.2, UP + h, zd(d)) for h in (0.4, 1.0, 1.6) if r.random() < 0.8]
    P += Y.cables(r, 40, 93, 114, 8.0, lambda d: SH - 0.25, (0.8, 2.4))
    # cabins of the upper and main decks, empty, their washplaces on the bulkheads
    for y, a, b in ((UP, 30.0, 46.0), (MA, 30.0, 46.0), (MA, 60.0, 84.0), (UP, 133.0, 147.0), (MA, 133.0, 147.0)):
        for s in (-1, 1):
            xi = 2.2 if a < 60 or a > 130 else 4.0; al = lambda d: (b - d) if s > 0 else (d - a); y0 = y + sh((a + b) / 2); y1 = y0 + 2.6; P.append(corrode(wall(*S.side(s * xi, a, b, s), y0, y1, [(al(d), 1.05, 0.85, 2.0) for d in np.arange(a + 1.5, b - 0.8, 3.2)], sup, 1.6), 0.14, 190 + s + int(a + y)))
            for i, d in enumerate(np.arange(a + 3.1, b - 1, 3.2)):
                x = W(d, y0 + 1.2) - 0.15
                if x > xi + 1: P.append(corrode(wall(*(((xi, zd(d)), (x, zd(d))) if s > 0 else ((-x, zd(d)), (-xi, zd(d)))), y0, y1, [], sup, 1.7), 0.2, 210 + i + s + int(a + y))); T.put("washstand", d - 0.3, s * (xi + 1.2), y0 + 0.02, 0.0) if i % 2 == 0 else None
                if s < 0 and x > xi + 2: T.put("bed", d + 1.4, -(x - 0.8), y0 + 0.8, 0.0, rz=-1.3 + r.normal(0, 0.1))
    # silt up to half of the rooms on the low side, and what fell into it
    for a, b, y, h, dp in ((8.5, 17, LO + 1.4, 9.0, 1.2), (30, 46, UP + 1.0, 13.0, 1.9), (30, 46, MA + 1.0, 10.4, 1.9), (30, 46, LO + 0.9, 7.6, 1.6), (60, 86, UP + 0.05, 13.0, 3.0), (88, 114, UP + 0.05, 13.0, 2.4), (60, 84, MA + 0.05, 10.2, 2.4), (60, 77, 1.55, 4.0, 1.8), (79, 97, 1.55, 4.0, 1.8), (116, 131, 1.55, 4.0, 2.0), (133, 147, UP + 0.1, 13.0, 2.2), (133, 147, MA + 0.1, 10.2, 2.0)):
        w = lambda d, h=h: W(d, h) - 0.3; P.append(Y.wedge(a, b, y, w, 240 + int(a + y), dp, -1))
        for _ in range(12): m = box(r.uniform(0.5, 2.2), 0.09, r.uniform(0.2, 0.8), (C["wood"], g, sup)[r.integers(3)]).R(r.normal(0, 0.1), r.uniform(0, 6), 0); P.append(m.R(0, 0, -math.pi / 2 + 0.5).T(-(w((a + b) / 2) - r.uniform(0.7, 1.6)), y + r.uniform(0.4, 1.6), zd(r.uniform(a + 1, b - 1))))
    P += Y.cables(r, 24, 14, 45, 3.4, lambda d: SH + sh(d) - 0.25) + Y.cables(r, 20, 60, 86, 7.0, lambda d: MA + 2.4) + Y.cables(r, 20, 116, 131, 6.0, lambda d: MA - 0.25)
    return P


def seabed(T, r):
    """In the silt on the side her decks face (-x): the feet of davits, ventilators, a length of funnel, pieces of the house; the foremast."""
    P = []; g, sup = C["grey"], C["sup"]
    m = keep(Y.funnel(L / 2, 0, 2.05, 2.6, 11.0, 0, rot=0.34, seed=330, seg=28, pipe=False)).R(0, 0, 1.5); m.v[:, 1] *= 0.4; m.v[:, 1] += 0.6 * (fbm(m.v, 0.2, 340, 2) - 0.5); P.append(m.R(0, 0.5, 0).T(-22.0, 0.5, zd(96)))
    at = lambda t: np.array([-15 - 16 * t, 0.5 + 1.6 * (1 - t) ** 2, zd(42) - 9 * t]); P.append(Y._pole([at(t) for t in np.linspace(0, 1, 9)], np.linspace(0.4, 0.22, 9), C["buff"], 12))
    for i in range(8): d, x, a = r.uniform(64, 145), r.uniform(-24, -15), r.uniform(0, 6); P.append(F(davit(0, 0, 0, 1, g, 3.6, 1.2, 0.12), 1.6).R(1.5, a, 0).T(x, 0.3, zd(d)))
    for d, x, a in ((78, -20, 0.5), (112, -18, 2.0), (131, -23, 4.0), (58, -17, 1.0)): T.put("cowl", d, x, 0.35, a, rz=1.45, s=1.1)
    for i in range(6): d, x = r.uniform(62, 148), r.uniform(-23, -15); m = wall((0, 0), (r.uniform(4, 8), 0), 0, 2.5, [(1.2 + 1.7 * j, 1.5, 0.75, 0.95) for j in range(3)], sup, 1.4); P.append(corrode(m, 0.3, 500 + i, cell=1.5).R(-math.pi / 2 + r.normal(0, 0.12), r.uniform(0, 6), 0).T(x, 0.35, zd(d)))
    P += Y.scraps(r, 54, 52, 155, (-18, 4), 360, 0.38, (1.0, 4.4), ("sup", "deck", "sup"), 0.6) + Y.scraps(r, 14, 40, 150, (13, 2.5), 520, 0.38, (1.0, 3.4), ("low", "hull"), 0.6)
    return P


OUT = ("bitts", "winch", "cowl", "anchor", "boat", "door", "window", "capstan", "skylight", "binnacle", "porthole", "windlass")


def _bend(o, d, v):
    s = np.interp(d, [0, 40, 90, 130, 174], [1.0, 0.97, 0.88, 0.9, 0.95]); h = np.maximum(v[:, 1], 0); v[:, 1] = np.where(v[:, 1] > 0, v[:, 1] * s, v[:, 1]); k = sstep(56, 80, d) * (1 - sstep(140, 158, d)) * np.clip(h / 10, 0, 1); v[:, 1] -= k * (2.6 * np.clip(fbm(o, 0.07, 97, 2) - 0.42, 0, 1) * 2 + 0.7 * (fbm(o, 0.2, 98, 2) - 0.4)); return v


LAY = Fall(L, math.radians(-76), 0.0, 87, 300, warp=0.16); LAY.bend = _bend


def wreck():
    Y.mode(False); r = np.random.default_rng(1914); lay, sand = LAY, Lay(L, 0, 0, 87, 360, warp=0); T, Tg = Things(L, lay, lay.turn, OUT), Things(L, sand, sand.turn, OUT)
    h, i, g = keep(hull(T, r)), keep(inside(T, r)), keep(seabed(Tg, r)); q = h.v[(h.v[:, 1] < SH) & (dist(h.v) > 45) & (dist(h.v) < 135)]; lay.on = 0; lay.rest(q, 4.6); lay.on = 1; lay.to = (4.0, 0.0); h.v, i.v = lay(h.v), lay(i.v); print("lift", round(lay.lift, 2))
    for n, q in (("hull", h), ("inside", i), ("sand", g)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    N = Nets(h); nets = merge([N.drape(-6, zd(146), 9, 9, 501), N.drape(-3, zd(50), 9, 8, 502)])
    return h, i, g, nets, (T, Tg)


# ── As she sailed ────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1906); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = Y.waterline(Y.hull(0.02, L - 0.02, 0, 21, cell=3.4), WL - 0.2) + ends(T, r) + upper(T, r)
    Y.row(T, 7, 166, up(13.0), 1.9); Y.row(T, 12, 162, up(10.4), 2.1); Y.row(T, 9, 45, up(PR - 1.0), 2.6, skip=lambda d, s: d < 24)
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
