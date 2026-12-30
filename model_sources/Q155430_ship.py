"""
The heavy cruiser Prinz Eugen: whole (mode(True)) as she sailed in May 1941, or as the wreck of Kwajalein. Used by Q155430_prinz_eugen.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after the survey of 1989-90 by the United States National Park Service ("The Archeology of the Atomic Bomb", 1991, public domain), the photographs from the air of the oil recovery of 2018 and the
descriptions of divers: upside down, her stern up on the reef with the rudder and the middle screw out of the water and the bow clear of the bottom some 35 m down; leaning on her starboard gunwale and on her
crushed upperworks, so that one can pass under the port side; the port screw taken away in 1979; the forward turret without its guns, the second one shaken loose, the after ones half out of their seats;
the bottom plates failed between the frames at the stern. The ship after her published dimensions, photographs and the recognition sheet of the class. Drawn anew, not traced: the slope of the reef, the
angle, the holes and the places of what fell are approximate, and the inside is a reconstruction.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep, crumple
from wreckkit import refine, torn_plate, bent_frame
from yardkit import keep, screw, Fall
from carrierkit import Carrier
from warkit import steel_doors, turret, mount, rangefinder, dome, lamp, catapult, crane, floatplane, shell, P2, DARK
from Q2616711_ship import boulder

L, B, WL, SH = 212.5, 21.7, 7.2, 12.4
TA, TB, TC, TD, RB = 45.0, 56.5, 153.0, 165.0, 3.25; BARB = ((TA, 0.8), (TB, 3.5), (TC, 3.5), (TD, 0.8))
A1, A2, A3, A4 = 15.0, 17.5, 20.0, 22.5
TOW, FUN, HAN, CAT, MAST, AFT = 82.0, 98.0, 110.0, 122.5, 129.5, 140.0
C_NEW = dict(hull=(0.47, 0.5, 0.52), low=(0.36, 0.12, 0.09), boot=(0.12, 0.12, 0.13), deck=(0.55, 0.46, 0.33), iron=(0.33, 0.35, 0.36), sup=(0.54, 0.57, 0.59), black=(0.08, 0.08, 0.09), grey=(0.38, 0.4, 0.41), wood=(0.45, 0.32, 0.19), fun=(0.54, 0.57, 0.59), brass=(0.62, 0.48, 0.2),
             bag=(0.2, 0.2, 0.2), glass=(0.1, 0.12, 0.14), plane=(0.29, 0.34, 0.29), plane2=(0.5, 0.52, 0.5), shell=(0.5, 0.45, 0.25), white=(0.85, 0.85, 0.82))
C_NEW["in"] = (0.75, 0.75, 0.7); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.42, 0.4, 0.35), low=(0.42, 0.32, 0.25), boot=(0.27, 0.24, 0.21), deck=(0.43, 0.37, 0.28), iron=(0.37, 0.34, 0.3), sup=(0.47, 0.46, 0.41), black=(0.3, 0.25, 0.2), grey=(0.41, 0.38, 0.33), wood=(0.34, 0.27, 0.19), fun=(0.45, 0.43, 0.38), brass=(0.5, 0.42, 0.24),
             bag=(0.3, 0.27, 0.22), glass=(0.16, 0.17, 0.17), plane=(0.35, 0.37, 0.32), plane2=(0.45, 0.45, 0.41), shell=(0.44, 0.38, 0.24), white=(0.52, 0.51, 0.46))
C_OLD["in"] = (0.5, 0.48, 0.41); C_OLD["buff"] = C_OLD["sup"]
Y = Carrier(L, B, SH, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4, 7.2, 17], [13.0, 9.0, 7.2, 5.2, 0.0]), rise=(0.87, 0.99, 5.6), sheer=(4.0, 0.5), ent=(100, 84), entp=(1.15, 0.86), enty=(2.0, 14.0),
            run=(0.62, 2.1, 0.5, 0.36), runy=(3.0, 8.5), bilge=(3.4, 1.5), full=(1.8, 8.0), end=9.0, rows=[0, 1.5, 3.1, 4.8, 6.4, 8.0, 9.6, 11.2, 12.4, 14.4, 16.8], plate=7.4)
Y.stations = Y.sterns = [L - 0.02 - 9.0 * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(Y.deck_at(d)) - SH
up = lambda y, k=1.0: (lambda d: y + k * sh(d))
UP = lambda d: SH + sh(d); Y.top = lambda d: UP(d) + 0.05
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.2)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.6)[:, None], C["boot"], C["hull"]))
BAT, MID, PL = up(9.9, 0.85), up(7.4, 0.5), lambda d: 4.9
SPEC = dict(top=UP, bottom=1.25, decks=[(BAT, 6, 206), (MID, 9, 204), (PL, 15, 68), (PL, 146, 186), (1.25, 20, 180)], rings=[(d, 0.0, RB - 0.35) for d, _ in BARB],
            bulks=[(d, 0.6, UP, [BAT, MID, PL, 1.25]) for d in (14, 26, 38, 50.5, 62)] + [(d, 0.6, UP, [BAT, MID, 1.25]) for d in (73, 85, 97, 109, 121, 133, 144)] + [(d, 0.6, UP, [BAT, MID, PL, 1.25]) for d in (159, 172, 184, 197)],
            longs=[(62, 146, 7.4, 1.3, 9.8)], cabins=[(15, 38, 2.4, BAT), (64, 146, 4.2, BAT), (64, 146, 4.4, MID), (173, 196, 3.0, BAT)], mess=[(27, 38, BAT, 2.8, 8), (64, 146, BAT, 4.6, 10), (64, 146, MID, 4.8, 9), (173, 196, BAT, 3.4, 8)],
            boilers=[(d, x, 4.4, 5.0, 4.6) for d in (79, 91, 103) for x in (-4.6, 0.0, 4.6)], turbines=[(115, 3.6, 4.6, 4.4, 7.6), (115, -3.6, 4.6, 4.4, 7.6), (127, 0.0, 4.8, 4.4, 7.8)],
            rounds=[(d, s * 5.4, PL, 6, 5, 0.203, 0.95) for d in (45, 56.5, 153, 165) for s in (-1, 1)], shafts=[(120, 184, 5.6, 2.8), (120, 184, -5.6, 2.8), (131, 186, 0.0, 2.6)])
TILT, SLOPE, LIFT = 0.35, 0.103, 26.3


class Over(Fall):
    def bend(self, o, d, v):
        """Bottom plates dished between the frames at the stern."""
        k = sstep(168, 182, d) * sstep(5.5, 3.0, o[:, 1]) * sstep(0.8, 2.0, np.abs(o[:, 0])); v = v.copy(); v[:, 1] -= 0.75 * k * np.abs(np.sin(math.pi * d / 3.4)) * (0.5 + fbm(o, 0.1, 9, 2)); return v


LAY = Over(L, math.pi + TILT, 0.0, L / 2, 300, trim=-SLOPE, warp=0.12); LAY.on = 1; LAY.lift = LIFT


def ground(x, z):
    """The reef she lies on: higher aft and to starboard, falling away under the port side."""
    x, z = np.asarray(x, float), np.asarray(z, float); d = L / 2 - z; p = np.stack([x.ravel(), 0 * x.ravel(), z.ravel()], 1)
    base = LIFT + (np.minimum(d, 222) - L / 2) * SLOPE - 12.4 * math.cos(TILT) - 5.0; h = base + 0.19 * (np.clip(x, -26, 34) + 4.3); w = sstep(66, 32, x) * sstep(-62, -20, x) * sstep(L + 48, L + 6, d)
    return np.maximum(h, 0) * w + sstep(0, 3, h * w) * (3.2 * (fbm(p, 0.045, 712, 3) - 0.5) + 0.9 * (fbm(p, 0.22, 713, 2) - 0.5)).reshape(x.shape)


def pressed(p):
    """What stood above her decks and has been pressed into the reef."""
    w = LAY(p); return ground(w[:, 0], w[:, 2]) - w[:, 1] - 0.9 + 1.4 * (fbm(p, 0.4, 47, 3) - 0.5)


HOLES = ((104.0, 7.4, 5.0, 2.2, 1), (131.0, 8.0, 3.4, 1.9, 1), (72.0, 8.8, 2.0, 1.4, 1), (118.0, 6.6, 3.0, 1.7, -1))


def cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.34, 41, 3) - 0.5
    st = 2.2 * n - 0.75 + 0.5 * np.cos(2 * math.pi * d / 3.4) - np.abs(d - 184) / 9 - np.abs(y - 3.2) / 2.2 - 0.6 * (np.abs(p[:, 0]) < 1.2)                                    # plates failed between the frames
    return np.max([(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.7 * n) * 2.4 for a, b, u, v, e in HOLES if e == s] + [st + 0.9], 0)


def main_turret(rf=True, ln=9.6, bags=None):
    return turret(C, [(2.2, 4.4), (3.4, 3.2), (3.7, 0.4), (3.5, -3.6), (2.5, -5.2)], [(2.0, 1.7, 3.9), (3.0, 2.2, 2.8), (3.2, 2.55, 0.3), (3.0, 2.6, -3.4), (2.2, 2.5, -4.9)], (-1.08, 1.08), ln, 0.1015, 0.36, 1.2, 0.04, rf=(1.85, -3.2, 4.4, 0.45) if rf else None, hoods=((2.4, 1.5), (-2.4, 1.5)))


def tubes():
    """A triple bank of torpedo tubes on its turntable, trained to +z."""
    g, s = C["grey"], C["sup"]; P = [refine(cyl(1.35, 1.45, 0.5, g, seg=18), 1.4), refine(box(1.7, 0.5, 3.6, g), 1.6).T(0, 0.45, 0), refine(lathe([(1.0, 0), (1.05, 1.1), (0.7, 1.5), (0, 1.6)], s, seg=14), 1.4).T(0, 1.4, -1.6)]
    for x in (-0.66, 0, 0.66): P += [refine(tube([(x, 1.15, -4.0), (x, 1.15, 3.7)], 0.3, s, seg=12), 1.8), cyl(0.33, 0.33, 0.16, g, seg=12).R(P2, 0, 0).T(x, 1.15, 3.55), cyl(0.33, 0.33, 0.3, g, seg=12).R(P2, 0, 0).T(x, 1.15, -4.15), cyl(0.22, 0.22, 0.03, DARK, seg=10).R(P2, 0, 0).T(x, 1.15, 3.72)]
    return keep(P + [refine(box(2.2, 0.12, 0.3, g), 1.4).T(0, 1.42, z) for z in (-2.6, 0.6, 2.6)])


def hull(T, r, a, b, cut=None):
    new = Y.NEW; P = Y.hull(a, b, 0.06, 21, cut=cut, cell=3.2); i = lambda d, m=0.0: a + m < d < b - m; g, k, s_ = C["grey"], C["black"], C["sup"]; P.append(Y.transom(12))
    for m in Y.belt(44, 160, 4.8, 8.4, 0.08, 6.0): s = 1 if m.v[0, 0] > 0 else -1; P.append(corrode(m, 0.03, 60, cell=2.7, fine=1.0, cut=lambda p, s=s: cut(p, s)) if cut and len(m.f) > 200 else m)
    rings = [(d, 0.0, RB - 0.1) for d, _ in BARB]; P.append(Y.plating(0.6, L - 0.5, UP, holes=() if new else ((192.0, 193.8, 0.9), (30.0, 31.6, 0.8)), rings=rings, rot=0.05, seed=31, wounds=() if new else ((104, 7.0, 2.0), (131, 7.0, 1.6))))
    if not new: P += Y.beams(1.6, L - 1.5, UP, 2.2, 0.26, holes=[(d - RB, d + RB, RB) for d, _ in BARB], n=3)
    for d, h in BARB: P += Y.barbette(d, RB, UP(d), UP(d) + h, 1.5, open_=not new, seed=int(d), seg=36, doors=[(t, y(d) + 0.05, 1.8, 2.0) for y in (BAT, MID, PL) for t in (0.0, math.pi, P2)])
    for y, p, q, e in ((up(11.4), 9, 62, 2.6), (up(9.0, 0.8), 14, 44, 2.7), (up(11.3), 64, 144, 2.8), (up(11.3), 146, 206, 2.6), (up(9.0, 0.8), 172, 200, 2.7)): Y.row(T, p, q, y, e, sc=0.8, skip=(lambda d, s: cut(np.array([[s * W(d, 10), 10.0, zd(d)]]), s)[0] > -0.8) if cut else None)
    for s in (-1, 1):
        T.put("anchor", 7.6, s * (W(7.6, 14.0) + 0.3), 12.6, 0.0, s=1.05)
        for d, x, z in ((19.0, 2.2, 1.2), (199.0, 0.0, 1.0)): T.put("capstan", d, s * x, UP(d), 0.0, s=z) if x or s > 0 else None
        P.append(refine(tube([(s * 2.2, UP(18) + 0.45, zd(18)), (s * 2.2, UP(12) + 0.12, zd(12)), (s * (W(8, 15) - 0.7), UP(8) + 0.14, zd(8))], 0.14, k, seg=7), 1.6))
        P += [refine(box(8.4, 1.0, 0.1, s_), 1.5).R(0, s * 0.44, 0).T(s * 3.7, UP(33) - 0.2, zd(33) - 1.2)]
        for d in (5.5, 13.0, 27.0, 40.0, 172.0, 186.0, 204.0): T.put("bitts", d, s * (W(d, UP(d) - 0.2) - 1.2), UP(d), 0.0, s=0.95)
        for d, x in ((29.0, 3.2), (38.0, 5.0), (174.0, 5.0), (190.0, 3.0)): P += [refine(box(1.4, 0.5, 1.8, g), 1.2).T(s * x, UP(d) - 0.03, zd(d)), box(1.5, 0.1, 1.9, k).T(s * x, UP(d) + 0.47, zd(d))]
        for a0, b0 in ((3, 44), (44, 100), (100, 158), (158, 210)): P += Y.rail(Y.edge(a0, b0, UP, s, 0.22, n=max(5, int((b0 - a0) / 5))), 36 + s + a0, 0.5, post=2.1)
        lp = [(s * (W(d, 9.4) + 0.05), up(10.7)(d), zd(d)) for d in np.linspace(8, 206, 60)]; P.append(refine(tube(lp, 0.07, g, seg=5), 4))                                 # the degaussing cable that rings the hull
    P += Y.bilge_keels(70, 146) + Y.twin(191.0, 5.4, 2.4, 2.05, 3, sides=(-1, 1) if new else (-1,)) + [F(tube([(0, 2.1, zd(201.0)), (0, 2.1, zd(192)), (0, 2.3, zd(182))], 0.42, C["low"], seg=10), 2.4), screw(2.05, 3, C["brass"]).T(0, 2.1, zd(200.4))]
    P += [F(box(0.34, 3.6, 15.0, C["low"]), 1.8).T(0, 2.6, zd(189.0))] + Y.rudder(205.4, 0.0, 6.2, 4.6, t=0.32)
    return P


def tower(new=True):
    """The forward tower with its platforms and foretop, foot at y = 0 (the deck at A3)."""
    g, s = C["grey"], C["sup"]; P = [refine(cyl(2.3, 2.0, 11.6, s, seg=20), 1.8)]
    for y, q, z in ((2.8, 3.4, 0.4), (5.6, 3.0, 0.2), (8.0, 4.0, 0.0), (11.4, 3.0, 0.0)): P += [cyl(q, q, 0.16, s, seg=22).T(0, y, z), refine(cyl(q, q, 0.95, s, seg=22, caps=False), 2).T(0, y + 0.1, z)] + [bar((1.95 * math.sin(t), y - 1.3, 1.95 * math.cos(t)), (q * 0.94 * math.sin(t), y, q * 0.94 * math.cos(t) + z), 0.12, 0.08, g) for t in np.linspace(0, 2 * math.pi, 9)[:-1]]
    return keep(P + [rangefinder(C, 1.9, 2.0, 4.6, 0.4, (3.6, 1.8) if new else None).T(0, 12.4, 0)] + [lamp(C, 0.6).T(e * 2.8, 8.16, 0) for e in (-1, 1)] + [refine(box(0.12, 1.8, 3.6, g), 1.6).T(0, 14.4, -0.4)])


HOUSE = ((62, 74, 5.2, SH, A1), (74, 106, 8.0, SH, A1), (106, 118.5, 7.0, SH, A1), (126, 148, 6.2, SH, A1), (63.5, 74, 4.0, A1, A2), (75, 94, 6.0, A1, A2), (133, 147, 4.6, A1, A2), (75, 91, 4.6, A2, A3), (136, 144, 3.2, A2, A3), (77, 88, 3.6, A3, A4))


def upper(T, r):
    P = []; g, s = C["grey"], C["sup"]; w = (0.5, 0.5, 1.55, 2.7)
    for i, (a, b, x, y0, y1) in enumerate(HOUSE):
        P += Y.house(T, a, b, x, y0 - 0.04, y1, w, doors=tuple(np.arange(a + 3, b - 1.5, 9.5)), bdoors=(0.0,), rot=0 if Y.NEW else 0.05, seed=60 + i, round_=True, fwin=(0.95, 0.8, 1.6, 1.4) if y0 >= A2 else w) + [Y.floor(a - 0.35, b + 0.35, y1, lambda d, x=x: x + 0.35, (), C["deck"] if y0 == SH else C["iron"], step=3.0)]
        if Y.NEW or y0 == SH:
            for e in (-1, 1): P += Y.rail([(e * (x + 0.2), y1, zd(a)), (e * (x + 0.2), y1, zd(b))], 91 + i + e, post=2.2)
    if not Y.NEW:
        for i, (a, b, x, y0, y1) in enumerate(HOUSE): P[:] = P; P.append(Mesh((m := Y.floor(a - 0.35, b + 0.35, y1 - 0.07, lambda d, x=x: x + 0.35, (), s, step=3.0)).v, m.f[:, ::-1], m.c))
    P += Y.funnel(FUN, A2, 2.6, 4.4, 10.6, 1.6, pipe=True) + [refine(shell([(2.7, 4.2), (2.9, 0), (2.7, -4.8)], [(2.5, 1.9, 3.0), (2.7, 2.2, -0.6), (2.5, 3.2, -5.6)], 0.0, C["black"]), 2).T(0, A2 + 10.0, zd(FUN + 1.5))]
    P += [refine(box(10.4, 3.4, 11.0, s), 2.4).T(0, A1, zd(HAN + 1.0))] + [refine(box(2.0, 3.0, 0.1, g), 1.6).T(-4.2 + 2.1 * k, A1 + 0.05, zd(HAN + 6.58)) for k in range(5)]
    if Y.NEW:
        for d, y0, y1, rx, rz in ((71.5, A2, 20.9, 2.9, 2.6), (AFT, A3, 22.0, 2.3, 2.1)): P += [refine(lathe([(1, 0), (1, y1 - y0 - 0.2), (0.93, y1 - y0), (0, y1 - y0 + 0.02)], s, seg=22), 1.4).S(rx, 1, rz).T(0, y0, zd(d)), rangefinder(C, 1.8, 1.8, 3.4, 0.4).T(0, y1, zd(d))]
        P += [tower().T(0, A4, zd(TOW))] + [lamp(C, 0.7).R(0, e * P2, 0).T(e * 3.6, 24.4, zd(FUN + 0.8)) for e in (-1, 1)] + [refine(box(8.0, 0.16, 3.4, g), 2).T(0, 24.25, zd(FUN + 0.8))] + Y.mast(TOW + 1.4, A4 + 15.0, 46.0, 0.2, tree=(4.0, 2.6))
        P += [catapult(C, 15.0, 1.4, 1.0, 1.0).R(0, P2, 0).T(0, A1 - 2.4, zd(CAT)), floatplane(C, 12.4, 11.0).R(0, P2, 0).T(0, A1, zd(CAT))] + [refine(cyl(1.6, 1.7, 0.2, s, seg=16), 2).T(0, SH, zd(CAT))]
        P += Y.mast(MAST, A1, 45.0, 0.4, tree=(18.0, 4.4)) + [tube([(e * 3.0, A1, zd(MAST + 5)), (0, 32.0, zd(MAST + 0.2))], 0.2, s, seg=7) for e in (-1, 1)] + [tube([(0, 44.6, zd(MAST)), (0, 45.2, zd((MAST + TOW) / 2)), (0, 45.7, zd(TOW + 1.4))], 0.03, C["black"], seg=4)]
    f, q, m, t = mount(C, "twin105", 0.35), mount(C, "twin37", 0.4), mount(C, "m4x20", 0.5), tubes()
    for e in (-1, 1):
        for d, x in ((76.0, 8.6), (117.5, 8.8), (137.0, 8.0)): P += [refine(cyl(2.5, 2.3, A1 - SH, s, seg=18), 2).T(e * x, SH, zd(d)), refine(cyl(2.9, 2.9, 0.18, s, seg=20), 2).T(e * x, A1 - 0.17, zd(d)), f.copy().R(0, e * 0.5, 0).T(e * x, A1, zd(d))]
        for d, x, y in ((67.0, 5.0, A1), (90.0, 6.8, A1), (145.0, 5.4, A1)): P.append(q.copy().R(0, e * 0.8, 0).T(e * x, y, zd(d)))
        for d, x, y in ((80.0, 5.3, A2), (134.5, 3.9, A2)): P.append(m.copy().R(0, e * 0.8, 0).T(e * x, y, zd(d)))
        for d, tr in ((101.0, 0.0), (128.5, math.pi)): P.append(t.copy().R(0, tr + (0 if Y.NEW else e * 0.35), 0).T(e * 8.7, SH + 0.02, zd(d)))
        P += [bar((e * 6.6, SH + 1.2, zd(105.5)), (e * 6.6, SH + 1.2, zd(114.5)), 0.12, 0.25, g), bar((e * 6.6, SH + 2.2, zd(105.5)), (e * 6.6, SH + 2.2, zd(114.5)), 0.12, 0.25, g)]                              # the rails that load the tubes
        for d, y in ((88.5, A2), (131.0, A2)): P += [refine(cyl(1.25, 1.05, 4.0, s, seg=14), 1.8).T(e * 6.0, y - 0.02, zd(d)), dome(C, 1.45).T(e * 6.0, y + 3.95, zd(d))] + ([] if y < A2 or Y.NEW else [])
        P.append(crane(C, 5.0, 11.0, 0.42).T(e * 7.6, A1, zd(120.0)))
        for d, x, y in ((95.0, 6.6, A1 + 0.5), (107.0, 6.6, A1 + 3.4)): T.put("boat", d, e * x, y, 0.0, s=0.85) if Y.NEW else None
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole")


def flat(m, r):
    """A torn piece as it comes to rest: its thinnest way up, a little aslant."""
    o = np.argsort(np.ptp(m.v, 0)); v = (m.v - m.v.mean(0))[:, [o[1], o[0], o[2]]]; f = m.f if np.linalg.det(np.eye(3)[[o[1], o[0], o[2]]]) > 0 else m.f[:, ::-1]
    return Mesh(v, f, m.c).R(r.uniform(-0.2, 0.2), r.uniform(0, 6), r.uniform(-0.15, 0.15))


def lay_on(m, x, z, dy=0.0): lo = float(np.percentile(m.v[:, 1], 1)); return m.T(x, float(ground(x, z)) - lo + dy, z)


def wreck():
    Y.mode(False); r = np.random.default_rng(1946); T = Things(L, LAY, LAY.turn, OUT); Y.lost = pressed
    def whole(T, r, a, b, cut=None):
        P = hull(T, r, a, b, cut=cut); U = upper(T, r)
        for (d, h), yaw, rf, tl, ln in zip(BARB, (0, 0.12, math.pi, math.pi), (0, 1, 1, 0), ((0, 0, 0), (0.09, 0.07, 0.9), (0.05, -0.05, 0.4), (0.04, 0.06, 0.3)), (0.7, 9.6, 9.6, 9.6)): P.append(main_turret(rf, ln).R(tl[0], yaw, tl[1]).T(0.2, UP(d) + h + 0.05 + tl[2], zd(d)))
        return P + Y.lose(U)
    h, i = Y.section(T, r, whole, dict(SPEC, slim=0.05, web=44), 0.02, L - 0.02, 1, cut, []); h.v, i.v = LAY(h.v), LAY(i.v)
    s, g = C["sup"], C["grey"]; tw = tower(False); crumple(tw, 0.5, 0.3, 601); f = keep(Y.funnel(L / 2, 0, 2.6, 4.4, 9.6, 0, rot=0.3, seed=330, pipe=False)); f.v[:, 0] *= 0.55; crumple(f, 0.8, 0.2, 811)
    big = [lay_on(tw.R(0, 0, 1.4).R(0, 0.5, 0), -20, zd(80), -0.8), lay_on(f.R(P2 - 0.1, 0.9, 0), -18, zd(102), -0.8), lay_on(dome(C, 1.45).R(2.0, 0.4, 0), -27, zd(92), -0.4), lay_on(dome(C, 1.45).R(1.0, 0.4, 0.4), -22, zd(132), -0.5), lay_on(rangefinder(C, 1.8, 1.8, 3.4, 0.4).R(0.3, 1.0, 0.5), -25, zd(66), -0.3),
           lay_on(Y._pole([(0, 0, q) for q in np.linspace(0, 24, 8)], np.linspace(0.4, 0.22, 8), s, 10).R(-0.04, 2.0, 0), -14, zd(126), 0.1), lay_on(crane(C, 5.0, 11.0, 0.3).R(P2 * 0.92, 0.7, 0.2), -21, zd(118), -0.3), lay_on(mount(C, "twin105", 0.3).R(2.7, 0.8, 0), -19, zd(140), -0.3), lay_on(catapult(C, 15.0, 1.4, 1.0, 1.0).R(0.1, 0.5, 0.5), -24, zd(110), -0.3)]
    big += [lay_on(flat(m, r), float(x), float(z), -0.15) for q in range(46) for x, z in [((r.uniform(-32, -11) if q % 5 else r.uniform(14, 26)), zd(r.uniform(40, 178)))] for m in [refine(torn_plate(r.uniform(1.4, 5.5), r.uniform(1.0, 3.4), C[("sup", "hull", "deck")[q % 3]], 700 + q, 0.35, 3, cell=1.4), 2.6)if q % 3 else bent_frame(r.uniform(3, 8), 0.3, C["hull"], 740 + q, 0.8)]]
    out = [("hull", h), ("inside", i), ("litter", keep(big), "loose")]
    x, z = np.meshgrid(np.arange(-64, 69, 0.9), np.arange(-L / 2 - 50, L / 2 - 14, 0.9), indexing="ij"); y = ground(x, z); v = np.stack([x.ravel(), y.ravel(), z.ravel()], 1); v = v[v[:, 1] > 0.02]; mud = Mesh(v, np.array([[0, 1, 2]]), C["deck"])
    rk = []
    for q in range(150):
        x, z = r.uniform(-52, 58), r.uniform(-L / 2 - 34, 66); y = float(ground(x, z))
        if y < 1.0 or -13 < x < 9 and z > -L / 2: continue
        e = r.uniform(0.5, 1.0) * (3.4 if q % 6 == 0 else 1.5); rk.append(boulder(e, 900 + q, 2 if e > 2 else 1).S(1.3, 0.7, 1.1).R(0, r.uniform(0, 6), 0).T(x, y + 0.05 * e, z))
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [("reef_rocks", keep(rk), "rock")], [T], [], [mud]


# ── In May 1941 ──────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1940); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L - 0.02); P = Y.waterline(Y.waterline(P[:2], WL - 0.2), WL + 0.6) + P[2:] + upper(T, r)
    for (d, h), yaw, rf in zip(BARB, (0, 0, math.pi, math.pi), (0, 1, 1, 0)): P.append(main_turret(rf).R(0, yaw, 0).T(0, UP(d) + h + 0.02, zd(d)))
    P += [tube([(0, UP(1.6), zd(1.6)), (0, UP(1.6) + 5.0, zd(1.2))], 0.06, C["grey"], seg=5), tube([(0, UP(210), zd(210)), (0, UP(210) + 6, zd(211.2))], 0.07, C["grey"], seg=5)] + steel_doors(T, C)
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
