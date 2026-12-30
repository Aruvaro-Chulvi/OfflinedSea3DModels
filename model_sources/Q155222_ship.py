"""
The Scharnhorst (1939–1943): whole (mode(True)) as she sailed in December 1943, or as the wreck. Used by Q155222_scharnhorst.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Hull and upperworks after photographs and published general plans, not drawings. The wreck after the little that has been published of the Norwegian survey of September 2000: the
hull upside down, holed by shells and torpedoes, the bow blown off and lying apart in a tangle, the mainmast and the rangefinders on the seabed around her. Which holes, their
size, every place and heading are approximate; the main turrets, of which nothing was published, are not shown; the inside is a reconstruction. A war grave: nothing of her
crew is shown.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import merge, box, cyl, lathe, tube, fbm, sstep, crumple
from wreckkit import refine, torn_plate, bent_frame
from yardkit import keep, screw
from warkit import Warship, Site, steel_doors, turret, mount, rangefinder, dome, lamp, catapult, crane, floatplane, rifle, shell, P2, DARK

L, B, WL, SH = 234.9, 30.0, 9.6, 14.2
ANTON, BRUNO, CAESAR, RB = 52.0, 69.5, 188.0, 5.0; BARB = ((ANTON, 1.1), (BRUNO, 4.0), (CAESAR, 1.4))
A1, A2, A3, A4 = 16.9, 19.5, 22.1, 24.7
CT, TOW, FUN, CAT, MAST, AFT = 78.5, 89.0, 112.0, 129.0, 150.0, 159.0
C_NEW = dict(hull=(0.42, 0.44, 0.45), low=(0.36, 0.12, 0.09), boot=(0.12, 0.12, 0.13), deck=(0.55, 0.46, 0.33), iron=(0.33, 0.35, 0.36), sup=(0.5, 0.52, 0.53), black=(0.08, 0.08, 0.09), grey=(0.38, 0.4, 0.41), wood=(0.45, 0.32, 0.19), fun=(0.5, 0.52, 0.53), brass=(0.62, 0.48, 0.2),
             bag=(0.2, 0.2, 0.2), glass=(0.1, 0.12, 0.14), plane=(0.29, 0.34, 0.29), plane2=(0.5, 0.52, 0.5), shell=(0.5, 0.45, 0.25), white=(0.85, 0.85, 0.82))
C_NEW["in"] = (0.75, 0.75, 0.7); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.4, 0.38, 0.33), low=(0.41, 0.3, 0.23), boot=(0.27, 0.24, 0.21), deck=(0.43, 0.37, 0.28), iron=(0.37, 0.34, 0.3), sup=(0.46, 0.45, 0.4), black=(0.3, 0.25, 0.2), grey=(0.41, 0.38, 0.33), wood=(0.34, 0.27, 0.19), fun=(0.44, 0.42, 0.37), brass=(0.5, 0.42, 0.24),
             bag=(0.3, 0.27, 0.22), glass=(0.16, 0.17, 0.17), plane=(0.35, 0.37, 0.32), plane2=(0.45, 0.45, 0.41), shell=(0.44, 0.38, 0.24), white=(0.52, 0.51, 0.46))
C_OLD["in"] = (0.5, 0.48, 0.41); C_OLD["buff"] = C_OLD["sup"]
Y = Warship(L, B, SH, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4, 9.6, 21], [17.0, 11.5, 8.6, 5.4, 0.0]), rise=(0.885, 1.0, 7.6), sheer=(5.4, 0.6), ent=(108, 92), entp=(1.12, 0.84), enty=(2.5, 16.5),
            run=(0.69, 2.1, 0.38, 0.40), runy=(4.0, 10.5), bilge=(4.0, 1.7), full=(1.8, 8.0), end=8.6, rows=[0, 1.6, 3.4, 5.2, 7.0, 8.8, 10.6, 12.4, 14.2, 16.2, 18.4, 20.4], plate=8.0)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(Y.deck_at(d)) - SH
up = lambda y, k=1.0: (lambda d: y + k * sh(d))
UP = lambda d: SH + sh(d); Y.top = lambda d: UP(d) + 0.05
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.2)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.6)[:, None], C["boot"], C["hull"]))
BAT, MID, PL = up(11.55, 0.85), up(8.95, 0.5), lambda d: 6.3
SPEC = dict(top=UP, bottom=1.4, decks=[(BAT, 6, 228), (MID, 9, 226), (PL, 16, 102), (PL, 166, 222), (1.4, 22, 210)], rings=[(d, 0.0, RB - 0.4) for d, _ in BARB],
            bulks=[(d, 0.6, UP, [BAT, MID, PL, 1.4]) for d in (14, 27, 38, 45, 60.5, 78, 90, 101)] + [(d, 0.6, UP, [BAT, MID, 1.4]) for d in (113, 125, 137, 149, 163)] + [(d, 0.6, UP, [BAT, MID, PL, 1.4]) for d in (178, 197, 210, 220)],
            longs=[(60, 198, 11.0, 1.5, 11.5), (101, 163, 0, 1.5, 8.8), (78, 101, 5.0, 1.5, 8.8)],
            cabins=[(15, 44, 2.8, BAT), (79, 177, 5.4, BAT), (28, 44, 2.6, MID), (79, 177, 5.6, MID), (198, 209, 4.4, BAT), (211, 219, 3.6, BAT)], mess=[(28, 44, BAT, 3.2, 12), (79, 177, BAT, 5.8, 14), (79, 177, MID, 6.0, 10.8), (198, 219, BAT, 4.8, 12)],
            boilers=[(d, x, 4.8, 6.0, 5.4) for d in (107, 119, 131) for x in (-7.6, -2.6, 2.6, 7.6)], turbines=[(143, x, 6.0, 5.4, 10.0) for x in (-5.4, 5.4)] + [(156, 2.4, 6.0, 5.4, 10.0)],
            rounds=[(d, s * 7.6, PL, 6, 6, 0.283, 1.2) for d in (52, 69.5, 188) for s in (-1, 1)], shafts=[(162, 205, 0.0, 3.0), (149, 198, 6.4, 3.0), (149, 198, -6.4, 3.0)])
HOLES = ((58.0, 5.5, 5.0, 3.0, 1), (92.0, 5.0, 6.4, 3.4, 1), (128.0, 4.8, 5.4, 3.0, 1), (163.0, 5.4, 5.6, 3.2, 1), (74.0, 5.2, 5.4, 3.0, -1), (112.0, 4.6, 6.6, 3.5, -1), (147.0, 5.4, 5.2, 3.0, -1), (203.0, 6.4, 4.6, 2.6, -1))   # torpedoes
SHOTS = ((62, 11.6, 1, 0.9), (84, 12.8, 1, 1.2), (118, 11.8, 1, 0.8), (142, 12.6, 1, 1.0), (178, 11.4, 1, 0.9), (68, 12.4, -1, 1.1), (98, 11.8, -1, 0.8), (133, 12.4, -1, 1.2), (170, 12.0, -1, 0.9), (212, 11.0, -1, 0.8))


def cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.34, 41, 3) - 0.5
    return np.max([(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.7 * n) * 3 for a, b, u, v, e in HOLES if e == s] + [q * (1 + 0.8 * n) - np.hypot(d - a, y - b) for a, b, e, q in SHOTS if e == s] + [1.6 * n * 2 - 1.5 + 1.2 * sstep(30, 40, d) * sstep(41, 40, d)], 0)


def main_turret(el=0.0, rf=True):
    return turret(C, [(3.6, 6.0), (5.2, 4.4), (5.75, 0.9), (5.5, -5.2), (4.2, -7.6)], [(3.3, 2.1, 5.3), (4.6, 2.8, 3.8), (5.0, 3.3, 0.8), (4.8, 3.35, -5.0), (3.8, 3.25, -7.3)], (-2.75, 0.0, 2.75), 13.6, 0.142, 0.5, 1.5, el, rf=(2.25, -5.0, 6.0, 0.6) if rf else None, hoods=((3.8, 2.1), (-3.8, 2.1)), cup=(0.0, -3.1))


def sec_turret(el=0.05):
    return turret(C, [(1.7, 3.0), (2.7, 2.0), (3.0, -0.4), (2.2, -3.8)], [(1.5, 1.7, 2.5), (2.3, 2.2, 1.4), (2.55, 2.4, -0.4), (1.9, 2.4, -3.6)], (-0.85, 0.85), 6.6, 0.075, 0.29, 1.15, el, hoods=((0.0, 0.6),))


def single(el=0.05):
    """The single 15 cm gun behind its shield, open at the back."""
    s = C["sup"]; return keep([cyl(1.5, 1.4, 0.7, C["grey"], seg=14), shell([(1.0, 1.7), (1.9, 0.9), (2.0, -1.4)], [(0.9, 2.3, 1.1), (1.7, 2.4, 0.5), (1.8, 2.4, -1.2)], 0.5, s), rifle(C, 7.2, 0.075, 0.28, el, seg=10).T(0, 1.7, 0.4)])


def hull(T, r, a, b, anchors=(-1, 1), cut=None):
    new = Y.NEW; P = Y.hull(a, b, 0.12, 21, cut=cut, cell=3.4); i = lambda d, m=0.0: a + m < d < b - m
    for y0, y1, th, j in ((6.6, 11.5, 0.17, 6.0), (11.6, 14.0, 0.09, 7.2)):
        if b > 60:
            for m in Y.belt(max(44, a), min(200, b), y0, y1, th, j): s = 1 if m.v[0, 0] > 0 else -1; P.append(corrode(m, 0.03, 60, cell=2.7, fine=1.0, cut=lambda p, s=s: cut(p, s)) if cut and len(m.f) > 200 else m)
    rings = [(d, 0.0, RB - 0.1) for d, _ in BARB]; u, v = max(0.6, a), min(L - 0.5, b); P.append(Y.plating(u, v, UP, rings=rings, rot=0.06, seed=31, wounds=() if new else ((84, 9.0, 2.0), (118, -8.0, 2.4), (172, 6.0, 1.8), (205, 0, 2.0))))
    if not new: P += Y.beams(u + 1, v - 1, UP, 2.0, 0.28, holes=[(d - RB, d + RB, RB) for d, _ in BARB], n=3)
    for d, h in BARB:
        if i(d, -3): P += Y.barbette(d, RB, UP(d), UP(d) + h, 1.6, open_=not new, seed=int(d), seg=40, doors=[(t, y(d) + 0.05, 2.0, 2.1) for y in (BAT, MID, PL) for t in (0.0, math.pi, P2)])
    for y, p, q, e in ((up(15.8, 0.95) if False else up(12.9), 9, 78, 2.4), (up(10.4, 0.8), 14, 46, 2.5), (up(12.9), 80, 176, 3.0), (up(12.7), 178, 228, 2.4), (up(10.3, 0.8), 200, 224, 2.6)): Y.row(T, max(p, a + 1), min(q, b - 1), y, e, sc=0.85, skip=(lambda d, s: cut(np.array([[s * W(d, 12), 12.0, zd(d)]]), s)[0] > -0.8) if cut else None)
    for s in (-1, 1):
        if i(8, 1):
            if s in anchors: T.put("anchor", 8.4, s * (W(8.4, 16.4) + 0.3), 14.6, 0.0, s=1.2)
            for d, x, z in ((21.0, 2.9, 1.3), (28.0, 2.4, 1.0)): T.put("capstan", d, s * x, UP(d), 0.0, s=z)
            P.append(refine(tube([(s * 2.9, UP(20) + 0.5, zd(20)), (s * 2.9, UP(14) + 0.12, zd(14)), (s * (W(9, 19) - 0.9), UP(9) + 0.14, zd(9))], 0.17, C["black"], seg=7), 1.6))
        if i(37, 2): P += [refine(box(11.6, 1.2, 0.1, C["sup"]), 1.5).R(0, s * 0.44, 0).T(s * 5.1, UP(37) - 0.25, zd(37) - 1.6)] + [bar((s * 5.1 + e, UP(37) + 0.75, zd(38.6) - s * e * 0.471), (s * 5.1 + e, UP(37) - 0.2, zd(39.6) - s * e * 0.471), 0.1, 0.1, C["grey"]) for e in np.linspace(-4.6, 4.6, 5)]
        for d in (6.5, 14.0, 32.0, 47.0, 178.0, 200.0, 218.0, 228.0): T.put("bitts", d, s * (W(d, UP(d) - 0.2) - 1.3), UP(d), 0.0, s=1.05) if i(d, 1) else None
        for d, x in ((33.0, 3.4), (45.0, 7.0), (176.0, 7.0), (199.0, 5.0), (212.0, 2.6)): P += [refine(box(1.5, 0.55, 1.9, C["grey"]), 1.2).T(s * x, UP(d) - 0.03, zd(d)), box(1.6, 0.1, 2.0, C["black"]).T(s * x, UP(d) + 0.52, zd(d))] if i(d, 2) else []
        for a0, b0 in ((3, 44), (44, 100), (100, 172), (172, 231)):
            p, q = max(a0, a + 0.5), min(b0, b - 1)
            if q - p > 6: P += Y.rail(Y.edge(p, q, UP, s, 0.25, n=max(5, int((q - p) / 5))), 36 + s + a0, 0.5, post=2.1)
    if b > 200:
        P += Y.bilge_keels(max(78, a + 1), 164) + Y.twin(202.0, 6.0, 3.2, 2.3, 3, sides=(-1, 1)) + [F(tube([(0, 3.0, zd(214.2)), (0, 3.0, zd(205)), (0, 3.4, zd(196))], 0.45, C["low"], seg=10), 2.4), screw(2.3, 3, C["brass"]).T(0, 3.0, zd(213.4)), F(box(0.3, 4.2, 1.3, C["low"]), 1.6).T(0, 3.2, zd(211.4))]
        for s in (-1, 1): P += [m.T(s * 2.6, 0, 0) for m in Y.rudder(221.0, 1.4, 7.6, 4.8, t=0.33)]
    return P


def tower(new=True):
    """The forward tower: its drum, platforms and foretop, foot at y = 0 (the deck at A3)."""
    g, s = C["grey"], C["sup"]; P = [refine(cyl(2.5, 2.3, 12.4, s, seg=20), 1.8)]
    for y, q in ((3.0, 3.6), (6.2, 4.0), (9.2, 3.5), (12.3, 3.7)): P += [cyl(q, q, 0.16, s, seg=22).T(0, y, 0)] + Y.rail([(q * 0.97 * math.sin(t), y + 0.14, q * 0.97 * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 15)], 1) + [bar((2.35 * math.sin(t), y - 1.4, 2.35 * math.cos(t)), (q * 0.94 * math.sin(t), y, q * 0.94 * math.cos(t)), 0.12, 0.08, g) for t in np.linspace(0, 2 * math.pi, 9)[:-1]]
    return keep(P + [rangefinder(C, 2.2, 2.2, 5.2, 0.45, (4.0, 2.0) if new else None).T(0, 12.4, 0)] + [lamp(C, 0.6).T(e * 3.2, 6.34, 0) for e in (-1, 1)])


def upper(T, r):
    P = []; g, s = C["grey"], C["sup"]; w = (0.5, 0.5, 1.55, 2.7)
    for i, (a, b, x, y0, y1) in enumerate(((75, 99, 8.6, SH, A1), (99, 154, 11.4, SH, A1), (154, 170, 7.4, SH, A1), (77, 98, 6.6, A1, A2), (99, 122, 5.8, A1, A2), (146, 165, 5.2, A1, A2), (80, 97, 5.2, A2, A3), (153, 163, 3.6, A2, A3), (83, 95, 4.4, A3, A4))):
        P += Y.house(T, a, b, x, y0 - 0.04, y1, w, doors=tuple(np.arange(a + 3, b - 1.5, 9.5)), bdoors=(0.0,), rot=0, seed=60 + i, round_=True, fwin=(0.95, 0.8, 1.6, 1.4) if y0 >= A2 else w) + [Y.floor(a - 0.35, b + 0.35, y1, lambda d, x=x: x + 0.35, (), C["deck"] if y0 == SH else C["iron"], step=3.0)]
        for e in (-1, 1): P += Y.rail([(e * (x + 0.2), y1, zd(a)), (e * (x + 0.2), y1, zd(b))], 91 + i + e, post=2.2)
    for d, y0, y1, rx, rz in ((CT, A1, 22.8, 3.6, 3.2), (AFT, A3, 23.4, 2.8, 2.5)):
        P += [refine(lathe([(1, 0), (1, y1 - y0 - 0.2), (0.93, y1 - y0), (0, y1 - y0 + 0.02)], s, seg=22), 1.4).S(rx, 1, rz).T(0, y0, zd(d))] + [box(0.55, 0.22, 0.12, DARK).R(0, t, 0).T(rx * math.sin(t), y1 - 0.8, zd(d) + rz * math.cos(t)) for t in np.linspace(-1.9, 1.9, 11)] + [rangefinder(C, 2.0, 1.9, 3.8 if d == AFT else 3.6, 0.42).T(0, y1, zd(d))]
    P += [tower().T(0, A4, zd(TOW))] + [dome(C, 1.4).T(e * 4.0, A2, zd(97.0)) for e in (-1, 1)] + [dome(C, 1.4).T(0, A1, zd(168.0)), dome(C, 1.4).T(0, A2, zd(148.6))] + Y.mast(TOW + 1.6, A4 + 14.4, 53.0, 0.26, tree=(7.0, 4.0))
    P += Y.funnel(FUN, A2, 3.0, 4.7, 11.8, 1.4, pipe=True) + [refine(shell([(3.05, 4.4), (3.3, 0), (3.05, -4.8)], [(2.9, 1.9, 3.4), (3.1, 2.2, -0.4), (2.9, 3.4, -5.4)], 0.0, C["black"]), 2).T(0, A2 + 11.0, zd(FUN + 1.3))] + [refine(box(9.0, 0.16, 5.6, g), 2).T(0, 25.6, zd(FUN + 0.8))] + [lamp(C, 0.7).R(0, e * P2, 0).T(e * 4.0, 25.75, zd(FUN + 0.8 + k)) for e in (-1, 1) for k in (-1.7, 1.7)]
    P += [refine(box(11.6, 4.0, 11.0, s), 2.4).T(0, A1, zd(139.0))] + [refine(box(2.2, 3.6, 0.1, g), 1.6).T(-4.6 + 2.3 * k, A1 + 0.05, zd(133.42)) for k in range(5)] + [catapult(C, 16.5, 1.5, 1.0, 1.0).R(0, P2, 0).T(0, A1, zd(CAT)), floatplane(C, 12.4, 11.0).R(0, P2, 0).T(0, A1 + 2.4, zd(CAT))]
    P += Y.mast(MAST, A2, 47.0, 0.42, tree=(18.0, 5.0)) + [tube([(e * 3.4, A2, zd(MAST + 5)), (0, 34.0, zd(MAST + 0.2))], 0.2, s, seg=7) for e in (-1, 1)] + [refine(cyl(1.8, 1.8, 0.2, s, seg=16), 2).T(0, 30.0, zd(MAST)), tube([(0, 46.6, zd(MAST)), (0, 47.4, zd((MAST + TOW) / 2)), (0, 52.6, zd(TOW + 1.6))], 0.03, C["black"], seg=4)]
    f, q, m = mount(C, "twin105", 0.35), mount(C, "twin37", 0.4), mount(C, "m4x20", 0.5)
    for e in (-1, 1):
        for d in (104.0, 119.0, 148.0): P.append(f.copy().R(0, e * 0.4, 0).T(e * 9.7, A1, zd(d)))
        for d, x, y in ((91.0, 6.9, A1), (125.0, 9.6, A1), (156.5, 6.3, A1), (163.0, 4.2, A2)): P.append(q.copy().R(0, e * 0.8, 0).T(e * x, y, zd(d)))
        for d, x, y in ((85.0, 5.8, A2), (103.0, 5.0, A2), (119.5, 4.8, A2)): P.append(m.copy().R(0, e * 0.8, 0).T(e * x, y, zd(d)))
        for d, yaw in ((92.5, 0), (161.5, math.pi)): x = min(W(d, SH) - 3.4, 11.6); P += [refine(cyl(2.9, 2.9, 0.8, s, seg=22), 1.6).T(e * x, UP(d) - 0.05, zd(d)), sec_turret().R(0, yaw, 0).T(e * x, UP(d) + 0.72, zd(d))]
        for d in (111.0, 142.0): P.append(single().R(0, e * 0.25, 0).T(e * (W(d, SH) - 1.9), UP(d) - 0.02, zd(d)))
        P.append(crane(C, 5.0, 11.5, 0.42).T(e * 8.8, A1, zd(124.0 + 8.2)))
        for d, x, y in ((112.0, 7.6, A1 + 0.5), (140.0, 3.4, A1 + 4.5)): T.put("boat", d, e * x, y, 0.0, s=0.9)
    P += [f.copy().R(0, math.pi, 0).T(0, A2, zd(168.0 - 5.0 + 0.4))] if False else []
    P += [refine(cyl(2.4, 2.4, 0.9, s, seg=18), 2).T(0, UP(174.5) - 0.02, zd(174.5)), f.copy().R(0, math.pi, 0).T(0, UP(174.5) + 0.86, zd(174.5))]
    for (d, h), yaw in zip(BARB, (0, 0, math.pi)): P.append(main_turret(0.03).R(0, yaw, 0).T(0, UP(d) + h, zd(d)))
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole")
G_ = Site(0.0); BOW = 40.0
HULL = G_.lay(L, math.pi - 0.05, L / 2, 0, 0, 0, 500, trim=0.01, warp=0.24)
BOWL = G_.lay(L, math.radians(100), 20.0, 325, 34, zd(40) + 82, 520, trim=0.04, warp=0.5)
LAY = HULL


def _sag(o, d, v):
    """Her back sagging where the torpedoes went in, on what is left of the upperworks."""
    v[:, 1] -= 1.1 * np.exp(-((d - 118) / 26) ** 2) + 1.4 * sstep(60, 40, d); return v


HULL.bend = _sag


def wreck():
    Y.mode(False); r = np.random.default_rng(1943); T = [Things(L, l, l.turn, OUT) for l in (HULL, BOWL)]; out = []; HULL.on = 1
    for n, l, t, (a, b, lie, ends), sink in (("hull", HULL, T[0], (BOW, L, 1, [(BOW, -1)]), 1.6), ("bow", BOWL, T[1], (0.0, BOW - 3, 2, [(BOW - 3, 1)]), 2.6)):
        h, i = Y.section(t, r, hull, SPEC, a, b, lie, cut, ends)
        if n == "bow":
            for m in (h, i): crumple(m, 1.5, 0.2, 601, sstep(29, 37, dist(m.v)))
            for k in t.I: t.I[k] = [e for e in t.I[k] if L / 2 - e[2] < 28.6]        # nothing set on crushed plating
        l.rest(h.v, sink, 0.5); h.v, i.v = l(h.v), l(i.v); out += [(n + "_section", h), (n + "_inside", i)]
    print("lift", [round(float(l.lift), 2) for l in (HULL, BOWL)])
    s, g = C["sup"], C["grey"]; tw = tower(False); crumple(tw, 0.4, 0.3, 601); f = keep(Y.funnel(L / 2, 0, 3.0, 4.7, 11.0, 0, rot=0.3, seed=330, pipe=False)); f.v[:, 0] *= 0.5; crumple(f, 0.8, 0.2, 811)
    big = [G_.put(tw.R(0, 0, 1.45).T(0, 2.4, 0), 36, 44, 60), G_.put(f.R(P2 - 0.1, 0, 0).T(0, 1.8, 0), -38, 8, 30), G_.put(Y._pole([(0, 0.5, q) for q in np.linspace(0, 26, 8)], np.linspace(0.42, 0.22, 8), s, 10), 28, -52, 110), G_.put(refine(tube([(-5, 0.6, 18), (5, 0.6, 18)], 0.13, s, seg=6), 2), 28, -52, 110),
           G_.put(rangefinder(C, 2.0, 1.9, 3.8, 0.42).R(0.3, 0, 0.4).T(0, 0.7, 0), 44, -28, 200), G_.put(rangefinder(C, 2.0, 1.9, 3.8, 0.42).R(P2, 0, 0.2).T(0, 1.9, 0), -36, -40, 80), G_.put(dome(C).R(1.9, 0.4, 0).T(0, 0.9, 0), -32, 30, 0), G_.put(crane(C, 5.0, 11.5, 0.3).R(P2 * 0.92, 0, 0.2).T(0, 0.9, 0), -30, -14, 200), G_.put(catapult(C, 16.5).R(0, 0, 0.6), 32, -8, 160, 0.4),
           G_.put(Y.mound(r, 13, 706, [], "twin105", "twin37", (4.8, 6.0, 5.4), 44), 22, 130, 0), G_.put(Y.mound(r, 9, 760, [], "twin105", "twin37", (4.8, 6.0, 5.4), 24), -14, 106, 0)]
    from Q215010_ship import cloud
    q = cloud(r, [(3, 20, 128, 26, 20), (2, 32, 10, 9, 60), (2, -32, 0, 9, 60), (1, 10, -130, 22, 14)]); ok = lambda e, n: abs(e) > 19 or not -120 < n < 80
    spot = lambda: next(p for p in iter(q, None) if ok(*p)); lit = keep(Y.litter(G_, r, spot, 170, 1000, 60, "twin105", "twin37", (0.16, 0.9)))
    out += [("debris_field", keep(big), "loose"), ("litter", lit, "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, T


# ── In December 1943 ─────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1940); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L - 0.02); P = Y.waterline(Y.waterline(P[:2], WL - 0.2), WL + 0.6) + P[2:] + upper(T, r)
    P += [tube([(0, UP(1.6), zd(1.6)), (0, UP(1.6) + 5.5, zd(1.2))], 0.06, C["grey"], seg=5), tube([(0, UP(232), zd(232)), (0, UP(232) + 7, zd(233.4))], 0.07, C["grey"], seg=5)] + steel_doors(T, C)
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
