"""
The battleship Nagato: whole (mode(True)) as she was in December 1941, or as the wreck of Bikini. Used by Q1291512_nagato.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after the description and the sketches of the survey of 1989-90 by the United States National Park Service ("The Archeology of the Atomic Bomb", 1991, public domain): upside down on the tops
of her turrets, all four in place, the after ones trained aft; the hull torn across behind the rudders and the stern folded down to the seabed at a steep angle; the tower bridge folded over and lying out
beyond the port beam; the bilges dished between the frames; a hole about three metres square by the port hawsepipe; the anchor chains run out. Funnel, mainmast and the lighter guns had been taken off in
1945. The ship after her published dimensions and photographs of 1941-46. Drawn anew, not traced; places and sizes are approximate and what is inside is a reconstruction.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from carrierkit import Carrier, gun
from hullkit import Things, corrode, bar, _q, qmul
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep, crumple
from warkit import steel_doors, turret, mount, rangefinder, lamp, shell, catapult, crane, floatplane, P2, DARK
from woodkit import Copies
from wreckkit import refine, torn_plate, bent_frame
from yardkit import keep, Fall

L, B, WL, SH = 224.9, 30.4, 9.5, 15.0
FO = 2.9                                                                    # how much higher the forecastle is
STEP, TA, TB, TC, TD, RB = 80.0, 55.0, 71.5, 154.0, 171.0, 5.35; BARB = ((TA, 0.9), (TB, 4.0), (TC, 4.4), (TD, 1.0))
A1 = SH + FO; BRK = 211.0
C_NEW = dict(hull=(0.36, 0.39, 0.41), low=(0.4, 0.13, 0.1), boot=(0.1, 0.1, 0.11), deck=(0.56, 0.47, 0.34), iron=(0.33, 0.36, 0.38), sup=(0.38, 0.41, 0.43), black=(0.08, 0.08, 0.09), grey=(0.33, 0.36, 0.38), wood=(0.45, 0.32, 0.19), fun=(0.38, 0.41, 0.43), brass=(0.68, 0.52, 0.2),
             bag=(0.72, 0.7, 0.62), glass=(0.1, 0.12, 0.14), plane=(0.3, 0.36, 0.26), plane2=(0.6, 0.62, 0.62), shell=(0.5, 0.45, 0.25), white=(0.85, 0.85, 0.82))
C_NEW["in"] = (0.74, 0.74, 0.68); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.4, 0.37, 0.32), low=(0.41, 0.31, 0.24), boot=(0.27, 0.24, 0.21), deck=(0.42, 0.36, 0.28), iron=(0.37, 0.34, 0.3), sup=(0.44, 0.42, 0.37), black=(0.3, 0.25, 0.2), grey=(0.41, 0.38, 0.33), wood=(0.34, 0.27, 0.19), fun=(0.43, 0.41, 0.36), brass=(0.5, 0.42, 0.24),
             bag=(0.34, 0.31, 0.25), glass=(0.16, 0.17, 0.17), plane=(0.35, 0.37, 0.32), plane2=(0.45, 0.45, 0.41), shell=(0.44, 0.38, 0.24), white=(0.52, 0.51, 0.46))
C_OLD["in"] = (0.5, 0.48, 0.41); C_OLD["buff"] = C_OLD["sup"]
Y = Carrier(L, B, SH, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.2, 3.5, 9.5, 14, 20.6], [12.0, 8.4, 6.6, 4.8, 3.0, 0.0]), rise=(0.8, 0.962, 8.2), sheer=(0.0, 0.0), ent=(96, 70), entp=(1.1, 0.72), enty=(2.5, 18.0),
            run=(0.66, 2.0, 0.4, 0.42), runy=(4.0, 11.5), bilge=(3.6, 1.8), full=(1.8, 8.0), end=8.0, rows=[0, 1.6, 3.4, 5.2, 7.0, 8.8, 10.6, 12.4, 14.0, 15.6, 17.4, 20.6], plate=8.0)
Y.deck_at = lambda d: SH + (FO + 2.6 * np.clip((STEP - 6 - np.asarray(d, float)) / (STEP - 6), 0, 1) ** 2.2) * sstep(STEP - 0.4, STEP - 0.45, np.asarray(d, float)) + 0.5 * np.clip((np.asarray(d, float) - 190) / 35, 0, 1); Y.deck = Y.deck_at
Y.stations = Y.sterns = [L - 0.02 - 8.0 * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]
C, W, zd, dist, Z = Y.C, Y.W, Y.zd, Y.dist, Y.Z
UP = lambda d: float(Y.deck_at(d)); Y.top = lambda d: UP(d) + 0.05
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.3)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.5)[:, None], C["boot"], C["hull"]))
UD, MD, LD, PF = lambda d: 12.6, lambda d: 10.0, lambda d: 7.4, lambda d: 4.8
CASE = [84.0, 90.0, 96.0, 102.0, 108.0, 114.0, 120.0, 126.0]
SPEC = dict(top=UP, bottom=1.5, decks=[(lambda d: 15.1, 5, 79), (UD, 6, 209), (MD, 8, 208), (LD, 11, 205), (PF, 15, 92), (PF, 146, 190), (1.5, 20, 182)], rings=[(d, 0.0, RB - 0.4) for d, _ in BARB],
            bulks=[(d, 0.6, UP, [lambda d: 15.1, UD, MD, LD, PF, 1.5]) for d in (12, 24, 36, 47, 63.5, 79)] + [(d, 0.6, UP, [UD, MD, LD, 1.5]) for d in (92, 104, 116, 128, 140)] + [(d, 0.6, UP, [UD, MD, LD, PF, 1.5]) for d in (146, 162.5, 180, 192, 204)],
            longs=[(48, 182, 11.4, 1.6, 12.4), (92, 146, 5.4, 1.6, 7.3)], cabins=[(13, 46, 2.8, UD), (92, 146, 5.4, UD), (14, 46, 2.6, MD), (92, 146, 6.0, MD), (181, 203, 3.4, UD), (181, 203, 3.0, MD)],
            mess=[(12, 46, UD, 2.8, 12), (92, 146, UD, 5.8, 13.4), (92, 146, MD, 6.4, 12), (181, 203, UD, 3.8, 10)],
            boilers=[(d, x, 4.8, 5.4, 5.6) for d in (97, 104, 111) for x in (-8.2, -2.7, 2.7, 8.2)], turbines=[(123, x, 5.2, 5.0, 8.6) for x in (-5.4, 5.4)] + [(135, x, 5.2, 5.0, 8.6) for x in (-5.4, 5.4)],
            rounds=[(d, s * 8.0, PF, 5, 5, 0.41, 1.6) for d in (55, 71, 154, 171) for s in (-1, 1)], shafts=[(140, 183, s * 7.8, 3.0) for s in (-1, 1)] + [(140, 186, s * 3.2, 2.9) for s in (-1, 1)])


def main_turret(rf):
    """A twin 41 cm turret of 1936."""
    m = turret(C, [(3.4, 6.0), (4.7, 4.6), (5.35, -0.4), (4.8, -5.8), (3.1, -7.8)], [(3.1, 2.9, 5.1), (4.3, 3.25, 3.7), (4.95, 3.5, -0.5), (4.4, 3.5, -5.5), (2.8, 3.4, -7.3)], (-1.25, 1.25), 15.4, 0.205, 0.68, 1.6, 0.03, rf=(3.5, -4.6, 5.2, 0.6) if rf else None, hoods=((2.8, 2.4), (-2.8, 2.4), (0.0, 2.9)), bags=Y.NEW)
    return m


def casemate():
    """A 14 cm gun in its casemate, trained to +z."""
    g = C["grey"]; return keep([lathe([(1.35, 0), (1.35, 1.9), (1.1, 2.15), (0, 2.2)], C["sup"], seg=16), refine(gun_tube(6.2), 2.5).T(0, 1.15, 0.9), lathe([(0.45, -0.1), (0.42, 0.3), (0.26, 0.6)], C["bag"], seg=10, axis="z").T(0, 1.15, 1.2), box(2.0, 0.05, 1.4, g).T(0, 0.01, 0)])


def gun_tube(ln): from warkit import rifle; return rifle(C, ln, 0.07, 0.24, 0.05, seg=10)


def pieces(Q):
    return Q.add("casemate", casemate(), "metal").add("twin127", mount(C, "twin127", 0.35), "metal").add("d25", gun(C, "d25"), "metal").add("seaplane", floatplane(C, 11.0, 9.5, twin=False, biplane=True), "paint")


def bulge(a, b, cut):
    """The bulges of 1934-36; on the wreck dished between their frames."""
    P = []; T_ = np.linspace(a, b, max(4, int((b - a) / 4) + 1)); Q = np.linspace(0, math.pi, 9)
    for s in (-1, 1):
        v = []
        for d in T_:
            k = min(1.0, max(0.0, min((d - 40) / 16, (194 - d) / 16))) ** 0.6
            for q in Q: y = 6.6 - 5.4 * math.cos(q); v.append((s * (W(d, y) + 0.03 + 2.05 * k * math.sin(q) ** 0.8), y, zd(d)))
        n = len(Q); f = []
        for i in range(len(T_) - 1):
            for j in range(n - 1): k0, k1, k2, k3 = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1; f += [(k0, k2, k1), (k1, k2, k3)] if s > 0 else [(k0, k1, k2), (k1, k3, k2)]
        m = Mesh(v, f, C["low"])
        if Y.NEW: m.c = np.where((m.v[:, 1] < WL - 0.3)[:, None], C["low"], np.where((m.v[:, 1] < WL + 0.5)[:, None], C["boot"], C["hull"]))
        P.append(corrode(refine(m, 3.0), 0.05, 66 + s, cell=3.0, fine=1.2, cut=lambda p, s=s: cut(p, s)) if cut else m)
    return P


LEV = [(81.6, 98.0, 5.4, 20.6, 23.2), (83.0, 96.4, 4.7, 23.2, 25.8), (83.8, 95.4, 4.2, 25.8, 28.4), (84.6, 94.4, 3.7, 28.4, 31.0), (84.2, 94.2, 3.9, 31.0, 33.5), (85.4, 93.4, 3.1, 33.5, 36.1), (84.8, 93.0, 3.4, 36.1, 38.5), (86.0, 92.4, 2.7, 38.5, 40.9), (85.6, 92.0, 2.9, 40.9, 43.0)]
WD, SQ, FEW = (0.5, 0.55, 1.6, 2.4), (0.9, 0.8, 1.5, 1.3), (0.5, 0.5, 1.6, 6.5)


def pagoda(T, r):
    """The tower bridge that gave her her look."""
    s, g, k = C["sup"], C["grey"], C["black"]; P, I = Y.tower(T, [(*e, WD if i in (4, 6, 8) else SQ if i % 2 else FEW, SQ if i > 1 else FEW) for i, e in enumerate(LEV)], 0.0, 60, r=r, wings=1.9, ladders=False)
    for i, (a, b, x, y0, y1) in enumerate(LEV):
        if i in (1, 3, 5, 7):
            for e in (-1, 1): P += [refine(cyl(1.15, 1.15, 1.2, s, seg=14), 1.6).T(e * (x + 1.1), y1 - 0.02, zd(a + 1.8)), rangefinder(C, 0.62, 0.8, 1.5, 0.2).R(0, e * 0.8, 0).T(e * (x + 1.1), y1 + 1.15, zd(a + 1.8))]
        if i in (0, 2, 5, 7): P += [fl for q, dy in ((1.0, 0.0), (0.72, 1.2)) for fl in [refine(cyl((x + 2.9) * q, (x + 2.7) * q, 0.16, s, seg=26), 2.2).S(1, 1, 0.95).T(0, y1 - 0.2 - dy * 0.001, zd((a + b) / 2 - 1.6))]][:1]      # the rounded fighting tops that overhang each other
        if i in (2, 4): P += [lamp(C, 0.6).R(0, e * 1.3, 0).T(e * (x + 1.0), y1, zd(b - 1.4)) for e in (-1, 1)]
    P += [refine(tube([(e * 3.3, 20.6, zd(98.6)), (e * 2.3, 34, zd(94.2)), (e * 1.5, 43, zd(92.2))], 0.34, s, seg=8), 3) for e in (-1, 1)] + [rangefinder(C, 1.7, 2.0, 5.0, 0.5).T(0, 43.0, zd(87.6)), refine(cyl(1.1, 1.0, 1.6, s, seg=14), 1.6).T(0, 44.9, zd(87.6))]
    return P + [tube([(0, 43, zd(91.2)), (0, 50.5, zd(91.6))], 0.15, s, seg=7), tube([(-4.4, 46.6, zd(91.4)), (4.4, 46.6, zd(91.4))], 0.08, g, seg=5)], I


def hull(T, r, a, b, cut=None, Q=None, tops=True):
    new = Y.NEW; P = Y.hull(a, min(b, L - 0.02), 0.08, 21, cut=cut, cell=3.4); i = lambda d, m=0.0: a + m < d < b - m; s_, g, k = C["sup"], C["grey"], C["black"]
    if a < 180 and b > 60: P += bulge(max(40, a), min(194, b), cut)
    rings = [(d, 0.0, RB - 0.1) for d, _ in BARB]
    if b > L - 1: P.append(Y.transom(12))
    if a < 1: P.append(Mesh((q := refine(tube([(0, y, zd(float(Y.stem(y)) - 0.02)) for y in np.linspace(1.5, UP(0), 14)], 0.2, C["hull"], seg=6), 2)).v, q.f, Y.livery(dist(q.v), q.v[:, 1]) if new else q.c))
    for u, v in ((0.6, STEP - 0.5), (STEP - 0.35, L - 0.5)):
        u, v = max(u, a), min(v, b)
        if v - u > 3: P.append(Y.plating(u, v, UP, holes=() if new else ((41.0, 43.0, 1.0),), rings=rings, rot=0.05, seed=31, col=C["deck"])); P += Y.beams(u + 1, v - 1, UP, 2.4, 0.28, holes=[(d - RB, d + RB, RB) for d, _ in BARB], n=3) if not new else []
    if i(STEP, 2): P.append(Z(Y.cross(STEP - 0.42, SH, A1, [], s_), 0.05, 33))
    for d, h in BARB:
        if i(d, -3): P += Y.barbette(d, RB, UP(d), UP(d) + h, 1.6, open_=not new, seed=int(d), seg=40, doors=[(t, y(d) + 0.05, 2.0, 2.0) for y in (UD, MD, LD, PF) for t in (0.0, math.pi, P2)])
    for y, u, v, e in ((16.4, 8, 78, 2.7), (13.6, 10, 78, 2.7), (13.4, 146, 209, 2.7), (11.0, 14, 40, 2.8), (11.0, 196, 209, 2.8)): Y.row(T, max(u, a + 1), min(v, b - 1), (lambda d, y=y: y + (UP(d) - A1) * 0.7) if u < 20 and y > 13.5 else y, e, sc=0.85, skip=(lambda d, s: cut(np.array([[s * W(d, 13), 13.0, zd(d)]]), s)[0] > -1.4) if cut else None)
    for s in (-1, 1):
        if i(9, 1):
            if new or s < 0: T.put("anchor", 13.5, s * (W(13.5, 15.6) + 0.3), 13.8, 0.0, s=1.4)
            if s > 0: T.put("capstan", 34.0, 0.0, UP(34), 0.0, s=1.4)
            T.put("capstan", 27.0, s * 2.6, UP(27), 0.0, s=1.3); P.append(refine(tube([(s * 2.6, UP(26) + 0.5, zd(26)), (s * 3.0, UP(19) + 0.14, zd(19)), (s * (W(13.6, 19) - 0.8), UP(13.6) + 0.14, zd(13.6))], 0.18, k, seg=7), 1.6))
        for d in (8.0, 17.0, 38.0, 190.0, 206.0): T.put("bitts", d, s * (W(d, UP(d) - 0.2) - 1.3), UP(d), 0.0, s=1.1) if i(d, 1) else None
        for d, x in ((40.0, 6.0), (62.0, 8.4), (164.0, 9.0), (186.0, 4.0), (198.0, 2.6)): P += [refine(box(1.5, 0.55, 1.9, g), 1.2).T(s * x, UP(d) - 0.03, zd(d)), box(1.6, 0.1, 2.0, k).T(s * x, UP(d) + 0.52, zd(d))] if i(d, 2) else []
        for a0, b0 in ((3, 79), (81, 150), (151, 220)):
            u, v = max(a0, a + 0.5), min(b0, b - 1)
            if v - u > 6 and (new or r.random() < 2): P += Y.rail(Y.edge(u, v, UP, s, 0.25, n=max(5, int((v - u) / 5))), 36 + s + a0, 0.5, post=2.2)
    if a < 90 and b > 150: P += Y.bilge_keels(76, 158, y=1.5, w=0.9)
    if b > 205: P += Y.twin(198.5, 7.6, 2.3, 2.1, 3) + Y.twin(204.0, 3.2, 3.2, 2.1, 3) + [m.T(e * 2.1, 0, 0) for e in (-1, 1) for m in Y.rudder(208.0, 1.4, 8.0, 5.2, t=0.32)]
    if a < 60 and b > 150: P += [refine(box(1.3, 0.05, 2.4, DARK), 2).T(x, float(Y.keel(d)) - 0.02, zd(d)) for d in (101, 106, 118, 124, 131, 138) for x in (-7.2, -3.0, 3.6, 6.8)]         # inlets in the bottom
    if a < 60 and b > 150:
        for (d, h), yaw, rf in zip(BARB, (0, 0, math.pi, math.pi), (0, 1, 1, 0)): P.append(main_turret(rf).R(0, yaw, 0).T(0, UP(d) + h + 0.02, zd(d)))
    if not tops: return P
    U = []; case = [(d - 1.2, d + 1.2, SH + 0.4, SH + 2.4) for d in CASE]; t = Things(L, T.lay, T.turn, T.outside); x_ = lambda d: float(np.interp(d, [STEP, 84, 128, 148], [13.6, 13.2, 12.6, 9.0]))
    for s in (-1, 1): U.append(Y.sheet(s, STEP, 148.0, SH - 0.03, A1, [] if new else case, x_, s_, 40 + s))
    U += [Y.across(148.0, SH - 0.03, A1, 9.0, [(-0.5, 0.5, SH + 0.1, SH + 2.1), (4, 5, SH + 0.1, SH + 2.1)], s_, 43, False), Z(Y.floor(STEP - 0.4, 148.3, A1, lambda d: x_(d) + 0.3, (), C["deck"], step=3.0), 0.05, 44)]; U.append(Mesh(U[-1].v - [0, 0.09, 0], U[-1].f[:, ::-1], C["iron"]))
    for i_, (u, v, x, y0, y1) in enumerate(((78.0, 146.0, 7.2, A1, 20.6), (100.0, 120.0, 5.6, 20.6, 23.0), (132.0, 145.0, 4.4, 20.6, 23.2), (134.0, 143.4, 3.2, 23.2, 26.0), (134.6, 142.6, 2.8, 26.0, 28.8))):
        U += Y.house(T, u, v, x, y0 - 0.04, y1, WD, doors=tuple(np.arange(u + 3.5, v - 2, 11.0)), bdoors=(0.0,), rot=0.05, seed=60 + i_, fwin=WD); fl = Z(Y.floor(u - 1.0, v + 1.0, y1, lambda d, x=x: x + 1.0, (), C["deck"] if i_ == 0 else C["iron"], step=3.0), 0.05, 80 + i_); U += [fl, Mesh(fl.v - [0, 0.09, 0], fl.f[:, ::-1], s_)]
        for e in (-1, 1): U += Y.rail([(e * (x + 0.9), y1, zd(d)) for d in np.linspace(u - 0.9, v + 0.9, max(3, int((v - u) / 6)))], 91 + i_ + e, 0.4, post=2.3)
    U.append(refine(shell([(1.6, 3.2), (3.0, 1.4), (3.1, -1.6), (1.8, -3.2)], [(1.5, 3.4, 3.0), (2.8, 3.4, 1.3), (2.9, 3.4, -1.5), (1.7, 3.4, -3.0)], 0.0, s_), 2).T(0, 20.4, zd(79.6)))          # conning tower
    if new:
        for s in (-1, 1):
            for d in CASE: Q.put("casemate", d, s * (x_(d) - 0.35), SH + 0.35, s * (P2 - 0.25 * (1 if d < 100 else -0.4)))
            for d, x, y in ((99.0, 9.6, 21.0), (107.0, 10.0, 21.0), (122.0, 9.6, 21.0), (130.0, 9.0, 21.0)): U += [refine(cyl(2.4, 2.2, y - A1, s_, seg=18), 2).T(s * x, A1 - 0.02, zd(d)), refine(cyl(2.9, 2.9, 0.2, s_, seg=20), 2).T(s * x, y - 0.19, zd(d))]; Q.put("twin127", d, s * x, y, s * P2 * 0.9)
            for d, x, y in ((104.0, 5.0, 23.0), (116.0, 5.0, 23.0), (133.4, 3.8, 23.2), (143.6, 3.2, 26.0)): Q.put("d25", d, s * x, y, s * P2)
            U += [refine(cyl(1.0, 0.8, 7.0, s_, seg=10), 2).T(s * 4.4, 23.0, zd(d)) for d in (103.0, 117.0)] + [lamp(C, 0.8).R(0, s * P2, 0).T(s * 4.4, 30.0, zd(d)) for d in (103.0, 117.0)]
            for d in (127.0, 137.5): T.put("boat", d, s * 5.8, 20.9, 0.0, s=1.0)
        U += Y.funnel(110.0, 20.6, 3.2, 4.8, 15.4, 1.0, seg=30) + [cyl(1, 1, 0.2, k, seg=26).S(3.3, 1, 4.9).T(0, 35.8, zd(111.0)), rangefinder(C, 1.6, 1.8, 3.4, 0.4).T(0, 28.9, zd(139.6))]
        U += Y.mast(140.5, 28.8, 50.0, 0.42, tree=None) + [refine(tube([(e * 3.4, 23.2, zd(144.4)), (0, 41.0, zd(140.9))], 0.32, s_, seg=8), 3) for e in (-1, 1)] + [tube([(-5.5, 43, zd(140.6)), (5.5, 43, zd(140.6))], 0.09, g, seg=5), tube([(0, 49.8, zd(140.5)), (0, 50.0, zd(116)), (0, 50.3, zd(91.6))], 0.03, k, seg=4)]
        U += [catapult(C, 19.0).R(0, 0.5, 0).T(10.4, SH + 0.02, zd(146.0)), crane(C, 9.0, 13.0, 0.75).R(0, 2.5, 0).T(4.0, A1, zd(147.0))]; Q.put("seaplane", 145.6, 10.4, SH + 2.5, 0.5); Q.put("seaplane", 150.0, -8.6, SH + 0.3, 2.8)
        P += [lathe([(0, 0.25), (0.75, 0.2), (0.85, 0.05), (0.85, 0)], C["brass"], seg=16, axis="z").T(0, 18.7, zd(1.0)), tube([(0, UP(222), zd(223)), (0, UP(222) + 7, zd(224.6))], 0.08, g, seg=5)]; p, I = pagoda(T, r); U += p
    else: U += Y.lose([refine(cyl(3.4, 3.6, 2.4, s_, seg=24, caps=False), 2.4).S(1, 1, 1.45).T(0, 20.5, zd(110.0))]); U += [bar((e * 4.6, 20.4, zd(d)), (e * 4.0, 21.9, zd(d + 1)), 0.5, 0.4, g, 2) for e in (-1, 1) for d in (84, 97)]
    return P + Y.lose(U)


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole")


class Keelup(Fall):
    def bend(self, o, d, v):
        """The bilges dished between the frames by the pressure of the blast, most of all aft to port."""
        x = np.abs(o[:, 0]); k = sstep(44, 60, d) * sstep(196, 186, d) * sstep(9, 12, x) * sstep(0.6, 2.4, o[:, 1]) * sstep(13.0, 10.5, o[:, 1]) * np.where(o[:, 0] > 0, 1.0, 0.6) * (0.55 + 0.45 * sstep(100, 150, d)); w = v.copy()
        s = np.sign(o[:, 0]) * -1; w[:, 0] -= s * k * (0.15 + 1.15 * np.abs(np.sin(math.pi * d / 5.2)) * (0.5 + fbm(o * [0.3, 0.3, 1], 0.06, 9, 2))); return w


class Folded(Fall):
    """The stern, turned down across its deck about a hinge before it is laid like the rest."""
    A, H = math.radians(66), (BRK, 10.5)

    def __call__(self, v):
        v = np.asarray(v, float).copy(); y, z = v[:, 1] - self.H[1], v[:, 2] - (self.L / 2 - self.H[0]); c, s = math.cos(self.A), math.sin(self.A); v[:, 1], v[:, 2] = y * c - z * s + self.H[1] + 0.6, y * s + z * c + (self.L / 2 - self.H[0]) - 2.4; return super().__call__(v)

    @property
    def turn(self): return qmul(super().turn, _q(self.A, 0))


LAY = Keelup(L, math.pi - math.radians(4.0), 0.0, 112.0, 300, trim=0.006, warp=0.14); LAY.on = 1
STL = Folded(L, math.pi - math.radians(4.0) + 0.1, 0.0, 112.0, 300, trim=0.006, warp=0.14)


def cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.3, 41, 3) - 0.5; H = ((20.5, 12.2, 1.9, 1.7), (118.0, 3.6, 0.7, 0.6), (176, 5.0, 3.2, 2.0)) if s > 0 else ((168.0, 5.4, 4.0, 2.4), (131, 4.6, 2.2, 1.4))
    return np.max([(1 - np.abs((d - a) / u) ** 3 - np.abs((y - b) / v) ** 3 + 1.0 * n) * 1.6 for a, b, u, v in H] + [np.interp(d, [186, 206, 211], [-3, -1.4, -0.7]) + 2.6 * n], 0)


def flat(p):
    """What stood above her decks has been pressed into the seabed."""
    return np.where((dist(p) > STEP - 6) & (dist(p) < 149), p[:, 1] - 21.6 - 2.0 * (fbm(p, 0.3, 47, 3) - 0.5), -5.0)


def wreck():
    Y.mode(False); r = np.random.default_rng(1919); Y.lost = flat; out, TT = [], []; T = Things(L, LAY, LAY.turn, OUT); S = Things(L, STL, STL.turn, OUT)
    h, i = Y.section(T, r, hull, dict(SPEC, slim=0.05, web=54), 0.0, BRK, 1, cut, [(BRK, 1)])
    h = refine(h, 2.4, lambda p: (np.abs(p[:, 0]) > 9) & (p[:, 1] > 0.5) & (p[:, 1] < 13) & (dist(p) > 44) & (dist(p) < 196))
    LAY.lift = 21.2; STL.lift = 21.2; h.v, i.v = LAY(h.v), LAY(i.v); print("lift", LAY.lift)
    h2, i2 = Y.section(S, r, hull, dict(SPEC, slim=0.05, web=40), BRK, L, 1, lambda p, s: 2.6 * (fbm(p, 0.3, 43, 3) - 0.5) - 1.0, [(BRK, -1)], tops=False); h2.v, i2.v = STL(h2.v), STL(i2.v); out += [("hull", h), ("inside", i), ("stern_section", h2), ("stern_inside", i2)]; TT += [T, S]
    # the tower, folded over and out beyond the port beam
    Y.lost = None; V = Things(L, lambda v: v, _q(0.0, 0)); P, I = pagoda(V, r); b = keep(P + I); b.v -= [0, 20.6, zd(90.0)]; crumple(b, 0.5, 0.22, 77); b.v[:, 0] += 0.07 * b.v[:, 1] * np.sin(b.v[:, 1] * 0.1); b.R(0, 0.35, 0).R(0, 0, P2 + 0.1).R(0, 0.22, 0)
    b.T(-9.5, -np.percentile(b.v[b.v[:, 0] < -12][:, 1], 1.0) - 1.4, zd(91.0)); out.append(("bridge_section", b))
    ch = []
    for s in (-1, 1): p = LAY(np.array([[s * (W(13.5, 15.6) + 0.1), 15.4, zd(13.5)]]))[0]; e = 1 if p[0] > 0 else -1; ch.append(refine(tube([tuple(p), (p[0] + e * 1.4, p[1] * 0.45, p[2] + 7), (p[0] + e * 3.2, 0.5, p[2] + 14), (p[0] + e * 6, 0.1, p[2] + 24), (p[0] + e * 15, -0.1, p[2] + 52)], 0.15, C["black"], seg=7), 1.6))
    ch.append(refine(box(4.2, 2.6, 4.2, C["iron"]), 1.8).R(0.1, 0.5, 0.12).T(2.0, -0.7, zd(9.0)))                                    # the great mooring weight below the bow
    ch += [refine(cyl(0.12, 0.12, q, C["grey"], seg=7), 2).R(P2, a, 0).T(x, 0.05, z) for x, z, q, a in ((-24, 40, 9, 0.5), (-31, 8, 7, 1.2), (24, -30, 8, 2.0))] + [rangefinder(C, 1.5, 1.7, 3.2, 0.4).R(0.4, 0.6, 1.2).T(-30, 0.9, 6)]
    g = keep(ch + Y.scraps(r, 40, 60, 200, (-22, 7), 700, 0.35, (1.2, 5.0), ("sup", "hull", "deck"), 0.8) + Y.scraps(r, 22, 50, 205, (21, 6), 740, 0.35, (1.0, 4.2), ("sup", "hull", "deck"), 0.8)); out.append(("litter", g, "loose"))
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], TT, []


# ── In December 1941 ─────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1919); T = Things(L, lambda v: v, _q(0.0, 0), OUT); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0))); P = hull(T, r, 0.02, L - 0.02, Q=Q); P = Y.waterline(Y.waterline(P[:2], WL - 0.3), WL + 0.5) + P[2:]
    P += steel_doors(T, C); m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)] + Q.list("fit_"); print("sailing", len(m.f)); return m, fit
