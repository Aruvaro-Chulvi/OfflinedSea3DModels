"""
The USS Saratoga (CV-3): whole (mode(True)) as she was moored at Bikini in July 1946, or as the wreck. Used by Q852981_uss_saratoga.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after the text and the measured drawings (plan and both profiles) of the survey of 1989-90 by the United States National Park Service, published in 1991 as "The Archeology of the Atomic Bomb"
(public domain): where the lifts, gun houses, island, stump and wreckage of the funnel, collapses of the flight deck, dished blister, test equipment and aeroplanes of the hangar are. The hull after her
sister Lexington (Q838148_ship.py) with the blister, the longer flight deck and the wider lift of 1942-45. Drawn anew, not traced; the finer shapes, the places of the aeroplanes on the seabed and most of
what is below the hangar are approximate or a reconstruction.
"""
import math

import numpy as np

from carrierkit import Carrier, aged, gun, warbird, slab_funnel, plate, star, strokes
from hullkit import Things, bar, corrode, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep, crumple
from warkit import lamp, rangefinder, rifle, shell, steel_doors, P2
from woodkit import Copies
from wreckkit import refine, torn_plate
from yardkit import keep, lattice, Fall
from yorktown_class import C_NEW, C_OLD

L, B, WL, HD, FD, TOP = 274.4, 32.6, 10.2, 19.8, 27.9, 27.3
H0, H1, D0, D1 = 86.0, 196.0, 0.4, 274.0
LIFTS = [(94.6, 108.0, -6.7, 6.7), (142.6, 155.6, -6.4, 6.4)]
IX, GY = -12.6, 23.8                                                    # middle line of the island; floor of the gun galleries
C_NEW, C_OLD = dict(C_NEW), dict(C_OLD)
C_NEW.update(hull=(0.25, 0.29, 0.35), sup=(0.27, 0.31, 0.37), fun=(0.27, 0.31, 0.37), grey=(0.3, 0.34, 0.39), deck=(0.33, 0.35, 0.37))


class Ship(Carrier):
    def guts(self, T, r, sp, a, b, lie=0, seed=100):
        P = super().guts(T, r, SPEC, a, min(b, 266.0), lie, seed)
        return P + self.hangar(r, HD, FD - 0.4, H0 + 0.3, H1 - 0.3, [], None, junk=70, galleries=None) + walls() + stores(r) + ends(T, r)


Y = Ship(L, B, TOP, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4, 9.6, 20, 27.3], [13.0, 10.2, 9.8, 9.6, 6.2, 3.8]), rise=(0.82, 0.975, 8.6), sheer=(0.0, 0.0), ent=(112, 66), entp=(1.05, 0.5), enty=(3.0, 27.0),
         run=(0.62, 2.0, 0.22, 0.6), runy=(4.0, 16.0), bilge=(3.8, 1.6), full=(1.8, 8.0), rows=[0, 1.8, 3.8, 5.8, 7.8, 9.8, 11.9, 14.0, 15.3, 16.4, 18.2, 20.3, 22.4, 24.6, 27.5], plate=8.0)
_h = Y._half


def half(d, y=None):
    """The hull of her sister, with the blister of 1942 and the round stern."""
    d = np.asarray(d, float); h = np.asarray(_h(d, y)) * np.sqrt(np.clip(1 - np.clip((d - (L - 15)) / 15, 0, 1) ** 2, 0, 1))
    if y is not None: y = np.asarray(y, float); h = h + 1.75 * sstep(50, 62, d) * sstep(249, 236, d) * sstep(0.8, 4.0, y) * sstep(15.35, 14.1, y)
    return np.maximum(h, 0.002)


Y.half = half
Y.stations = Y.sterns = [L - 0.02 - 15 * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]
C, W, zd, dist = Y.C, Y.W, Y.zd, Y.dist
Y.top = lambda d: TOP
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.4)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.7)[:, None], C["boot"], C["hull"]))
port = lambda d: float(np.interp(d, [0, 38, 58, 80, 120, 170, 207, 264, 274], [9.8, 12.8, 14.6, 16.6, 16.9, 16.7, 15.2, 12.4, 10.8]))
stbd = lambda d: float(np.interp(d, [0, 38, 58, 80, 120, 170, 207, 264, 274], [9.8, 12.8, 14.6, 16.4, 16.6, 16.5, 15.0, 12.4, 10.8]))
fy = lambda d: FD - 0.5 * float(np.clip((4.0 - d) / 4.0, 0, 1)) ** 2 - 1.0 * float(np.clip((d - 266.0) / 8.0, 0, 1)) ** 2
side = lambda d: min(W(d, HD) - 0.6, 10.35)
Y.fit(HD, FD, (D0, D1), port, stbd, side, (H0, H1), LIFTS, fy)
CELLS = {1: [(116.0, 131.0), (143.0, 157.0), (168.0, 180.0), (186.0, 204.0)], -1: [(181.0, 200.0)]}      # the recesses of the boats
R0, R1, RX = 15.5, 19.4, 12.2
FIVE = [(45.0, 67.0), (208.0, 232.0)]
RAMP = (130.0, 137.0)
DK = [15.4, 12.4, 9.4, 6.4]
SPEC = dict(top=lambda d: TOP, bottom=1.7, decks=[(HD, 10, 264), (23.6, 11, 84), (23.6, 198, 260), (DK[0], 12, 262), (DK[1], 14, 258), (DK[2], 18, 92), (DK[2], 198, 252), (DK[3], 22, 88), (DK[3], 202, 242), (1.7, 28, 242)],
            bulks=[(d, 0.6, TOP, [23.6, HD, *DK, 1.7]) for d in (22, 38, 54, 70, 210, 226, 242)] + [(d, 0.6, HD, [*DK, 1.7]) for d in (84, 197)] + [(d, 0.6, HD, [DK[0], DK[1], 1.7]) for d in (100, 116, 132, 148, 164, 180)],
            longs=[(94, 188, 8.8, 1.8, 12.3)], cabins=[(22, 90, 4.6, DK[0]), (193, 253, 4.6, DK[0]), (32, 90, 4.6, DK[1]), (18, 78, 4.4, 23.6), (200, 253, 4.6, 23.6)], mess=[(94, 188, DK[0], 2.0, 11.0), (94, 188, DK[1], 2.0, 14.0), (32, 90, DK[1], 5.0, 13.0), (197, 253, DK[0], 5.0, 13.0), (18, 78, 23.6, 4.8, 12.0)],
            boilers=[(d, x, 5.4, 6.4, 6.4) for d in (108, 124, 140, 156) for x in (-11.6, 11.6)], turbines=[(d, 0.0, 9.0, 6.6, 12.6) for d in (108, 124, 140, 156)], shafts=[(184, 238, 4.6, 3.4), (184, 238, -4.6, 3.4)], rounds=[(d, s * 4.4, DK[3], 8, 5, 0.13, 0.9) for d in (46, 64, 216) for s in (-1, 1)])


def rect(d, y, a, b, u, v, q=0.6):
    """> 0 inside a rectangle with round corners."""
    cx, cy, hx, hy = (a + b) / 2, (u + v) / 2, (b - a) / 2, (v - u) / 2; px, py = np.abs(d - cx) - hx + q, np.abs(y - cy) - hy + q; return q - np.hypot(np.maximum(px, 0), np.maximum(py, 0)) - np.minimum(np.maximum(px, py), 0)


def holes(p, s):
    d, y = dist(p), p[:, 1]; H = [rect(d, y, a, b, R0 + 0.05, R1) for a, b in CELLS[s]] + [rect(d, y, a + 0.4, b - 0.4, GY + 0.1, TOP - 0.55, 0.4) for a, b in FIVE]; return np.maximum(np.max(H, 0), -3.0)


def cut(p, s):
    """The openings she was built with; to starboard aft, the plates torn off by the blast and the wave."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.3, 41, 3) - 0.5; H = ((226, 7.6, 7.0, 3.0), (212, 12.6, 3.4, 1.8), (239, 9.0, 2.6, 3.4), (122, 9.0, 2.2, 1.2)) if s < 0 else ((243, 9.6, 1.6, 1.0),)
    return np.max([holes(p, s)] + [(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.4 * n) * 2.0 for a, b, u, v in H], 0)


def boat(ln=9.0):
    """A ship's boat under its cover."""
    P = [refine(lathe([(0.02, -ln / 2), (0.7, -ln * 0.44), (1.15, -ln * 0.2), (1.2, ln * 0.1), (0.85, ln * 0.36), (0.02, ln / 2)], C["hull"], seg=12, axis="z"), 2.4).S(1, 0.8, 1).T(0, 1.25, 0), refine(box(1.7, 0.5, ln * 0.5, C["sup"]), 2).T(0, 1.8, 0)]
    return keep(P + [box(1.9, 0.5, 0.3, C["black"]).T(0, 0, e * ln * 0.27) for e in (-1, 1)])


def longtom():
    """The Army's 155 mm gun that was bolted to the flight deck for the tests, trained to +z."""
    g, k = C["iron"], C["black"]; return keep([rifle(C, 7.2, 0.078, 0.2, 0.12, seg=10).T(0, 1.55, 0.4), refine(box(0.62, 0.5, 2.6, g), 1.4).R(-0.12, 0, 0).T(0, 1.15, -0.4), refine(box(1.1, 0.9, 1.5, g), 1.2).T(0, 0.55, -0.2)] + [q for e in (-1, 1) for q in (cyl(0.52, 0.52, 0.34, k, seg=14).R(0, 0, P2).T(e * 1.15 + 0.17, 0.52, 0.1), cyl(0.52, 0.52, 0.34, k, seg=14).R(0, 0, P2).T(e * 1.15 + 0.17, 0.52, -1.1), refine(tube([(e * 0.4, 0.6, -0.6), (e * 1.4, 0.18, -4.6)], 0.17, g, seg=6), 2))])


def trailer(box_=True):
    g, k = C["iron"], C["black"]; return keep([refine(box(2.1, 0.22, 3.6, g), 1.4).T(0, 0.75, 0), refine(tube([(0, 0.8, 1.8), (0, 0.55, 3.0)], 0.08, g, seg=5), 1.5)] + [cyl(0.42, 0.42, 0.26, k, seg=12).R(0, 0, P2).T(e * 1.12 + 0.13, 0.42, z) for e in (-1, 1) for z in (-0.6, 0.45)] + ([refine(box(2.0, 1.8, 3.2, C["sup"]), 1.4).T(0, 0.96, 0)] if box_ else []))


def tank(ln, w, tur):
    """One of the two tanks the Army sent."""
    g, k = (0.27, 0.28, 0.2), C["black"]; return keep([refine(box(w * 0.62, 0.8, ln * 0.94, g), 1.6).T(0, 0.75, 0), lathe([(tur, 0), (tur * 0.95, 0.62), (tur * 0.7, 0.8), (0, 0.82)], g, seg=14).T(0, 1.55, 0.1), rifle(dict(C, grey=g), 3.4, 0.04, 0.12, 0.04, seg=8).T(0, 1.95, tur * 0.9)] + [refine(shell([(w * 0.12, ln * 0.4), (w * 0.12, -ln * 0.42)], [(w * 0.12, 1.05, ln * 0.5), (w * 0.12, 1.05, -ln * 0.5)], 0.0, k), 2).T(e * w * 0.38, 0, 0) for e in (-1, 1)])


def bomb(q=0.23, ln=1.5):
    s = C["shell"]; return keep([lathe([(0, ln * 0.5), (q * 0.7, ln * 0.4), (q, ln * 0.18), (q, -ln * 0.2), (q * 0.3, -ln * 0.5)], s, seg=10, axis="z")] + [box(0.03, q * 2.4, 0.3, s).R(0, 0, a).T(0, 0, -ln * 0.52).T(math.sin(a) * q * 1.2, -math.cos(a) * q * 1.2, 0) for a in (P2 / 2, -P2 / 2)])


def pieces(Q):
    n = Y.NEW; m = "metal" if n else "steel"; Q.add("twin5", gun(C, "us5tw"), m).add("five", gun(C, "us538"), m).add("bofors", gun(C, "q40"), m).add("oerlikon", gun(C, "o20"), m).add("boat", boat(), "paint" if n else "steel").add("longtom", longtom(), m).add("trailer", trailer(n), "paint" if n else "steel")
    up, lo = ((0.14, 0.18, 0.27), (0.62, 0.65, 0.66)) if n else ((0.24, 0.3, 0.37), (0.55, 0.57, 0.56)); F = lambda k, *a, **q: warbird(k, up, lo, mark="us", **q)
    if n: Q.add("sb2c", F("sb2c"), "paint").add("tbm", F("tbm"), "paint").add("light_tank", tank(5.0, 2.9, 0.95), "paint").add("heavy_tank", tank(6.6, 3.5, 1.2), "paint")
    else:
        for i, (k, m_) in enumerate((("hell_a", F("sb2c", fold=True, lost=("engine",))), ("hell_b", F("sb2c", fold=True)), ("avenger", F("tbm", fold=True)), ("lost_a", F("sb2c", lost=("glass",))), ("lost_b", F("tbm", lost=("tail",))))): crumple(m_, 0.05, 0.6, 5 + i); Q.add(k, aged(refine(m_, 0.9), 3 + i, 0.95), "artefact")
    return Q


def walls():
    """The long walls of the hangar, inside the plating."""
    P = [Y.sheet(s, H0, H1, HD, FD - 0.5, [(d, d + 1.0, HD + 0.1, HD + 2.1) for d in np.arange(90, 194, 14.0)] + [(d, d + 5.0, HD + 0.1, HD + 3.6) for d in (114.0, 134.0, 166.0)], side, C["in"], 140 + s) for s in (-1, 1)]
    return P + [Y.across(H0, HD, FD - 0.5, side(H0), [(-4.0, 4.0, HD + 0.1, HD + 4.4)], C["in"], 146), Y.across(H1, HD, FD - 0.5, side(H1), [(-4.0, 4.0, HD + 0.1, HD + 4.4)], C["in"], 147, False)]


def stores(r):
    """Where the divers saw them: bombs on their carts by the lift, torpedoes on racks farther aft, drums, fallen racks; the platform of the forward lift."""
    P = []; k, g = C["black"], C["grey"]; y = HD + 0.02
    for i in range(5): P += [bomb().R(0, P2 + 0.12 * (i % 2), 0).T(-7.6, y + 0.62, zd(110.2 + 0.72 * i)), box(1.0, 0.34, 0.5, g).T(-7.6, y + 0.06, zd(110.2 + 0.72 * i))] + [cyl(0.2, 0.2, 0.12, k, seg=9).R(0, 0, P2).R(0, P2, 0).T(-7.6 + e * 0.45, y + 0.2, zd(110.2 + 0.72 * i) + 0.06) for e in (-1, 1)]
    for i in range(4): P.append(bomb(0.17, 1.3).R(0, 0.2 * i, 0).T(7.4 + 0.1 * i, y + 0.2, zd(110.0 + 0.55 * i)))
    for i in range(6): P += [refine(lathe([(0, 2.0), (0.2, 1.92), (0.285, 1.6), (0.285, -1.3), (0.1, -1.95), (0, -2.0)], C["shell"], seg=11, axis="z"), 1.6).T((6.4 + 0.7 * (i % 3)), y + 0.4 + 0.66 * (i // 3), zd(178.0)), box(0.12, 0.14, 0.12, g).T(6.4 + 0.7 * (i % 3), y, zd(177.0))]
    P += [box(2.4, 0.12, 0.14, g).T(7.1, y + h, zd(d)) for d in (177.0, 179.0) for h in (0.04, 0.7)] + [box(0.12, 1.5, 0.14, g).T(x, y, zd(d)) for d in (177.0, 179.0) for x in (5.95, 8.25)]
    P += [cyl(0.32, 0.32, 0.9, g, seg=11).R(P2, a, 0).T(x, y + 0.32, zd(d)) for x, d, a in ((2.4, 116.0, 0.4), (-1.5, 119.5, 1.6))]
    for i in range(16): P.append(refine(tube([(0, 0, -1.0), (0, 0, 1.0), (0.7, 0, 1.0), (0.7, 0, -1.0), (0, 0, -1.0)], 0.035, g, seg=5), 1.2).R(r.normal(0, 0.4), r.uniform(0, 6), r.normal(0, 0.5)).T(r.uniform(-7, 7), y + r.uniform(0.3, 1.5), zd(r.uniform(190, 194.5))))      # what may be the bunks of 1945
    m = keep(Y.lift_down(*LIFTS[0], 0.0, 0.0, 77)); u = (m.v[:, 0] / 6.7 + (m.v[:, 2] - zd(101.3)) / 6.7) / 2; m.v[:, 1] += 5.6 * np.maximum(u, 0) ** 1.5 * 2.0 + 1.6 * np.maximum(-u, 0); m.v[:, 0] *= 0.93; P.append(m.T(0, y - 0.1, 0))      # bent along its diagonal
    return P


def ends(T, r):
    """Capstans, cables and bitts in the closed bow."""
    P = []; k = C["black"]
    for s in (-1, 1): T.put("capstan", 25.0, s * 2.6, HD, 0.0, s=1.3); T.put("bitts", 30.0, s * 6.4, HD, 0.0, s=1.1); T.put("bitts", 250.0, s * 8.6, HD, 0.0, s=1.1); P.append(refine(tube([(s * 2.6, HD + 0.6, zd(24.0)), (s * 2.4, HD + 0.16, zd(20.0)), (s * 2.6, HD + 0.16, zd(15.0))], 0.18, k, seg=7), 1.6))
    return P


def bedspring(a, h):
    k, g = C["black"], C["grey"]; return keep([box(a, 0.07, 0.07, k).T(0, h * i / 6, 0.45) for i in range(7)] + [box(0.07, h, 0.07, k).T(a * (i / 8 - 0.5), 0, 0.45) for i in range(9)] + [box(0.3, h, 0.3, g).T(0, 0, 0.12)])


SQ, WD = (0.85, 0.8, 1.6, 1.25), (0.5, 0.55, 1.6, 2.7)
LEVELS = [(87.4, 113.0, 2.6, FD, FD + 2.7, WD, WD), (98.4, 112.4, 2.5, FD + 2.7, FD + 5.3, WD, WD), (99.0, 111.6, 2.5, FD + 5.3, FD + 7.9, WD, SQ), (99.6, 111.0, 2.6, FD + 7.9, FD + 10.5, SQ, SQ), (101.4, 109.4, 2.2, FD + 10.5, FD + 12.9, SQ, SQ)]


def director():
    """A Mark 37 director."""
    s = C["sup"]; return keep([refine(cyl(1.5, 1.5, 0.9, s, seg=16), 1.6), shell([(1.3, 1.6), (1.9, 1.0), (1.9, -1.4), (1.2, -1.8)], [(1.2, 1.9, 1.2), (1.7, 1.95, 0.8), (1.7, 1.95, -1.3), (1.1, 1.9, -1.6)], 0.0, s, cell=1.4).T(0, 0.9, 0), refine(cyl(0.3, 0.3, 4.8, s, seg=9), 1.6).R(0, 0, P2).T(2.4, 2.1, -0.1)])


def bridge(T, r, dx=IX):
    """The island: the handling room of the second gun house, the bridges, the director on its roof, the pole mast."""
    g, s, k = C["grey"], C["sup"], C["black"]; P, I = Y.tower(T, LEVELS, dx, 60, r=r); y = FD + 12.95; new = Y.NEW; d = 113.8; top = FD + (36.0 if new else 31.0)
    P += [director().T(dx, y, zd(104.6))] + [lamp(C, 0.42).T(dx + e * 2.5, y - 2.4, zd(110.2)) for e in (-1, 1)] + Y.mast(d, FD - 0.1, top, 0.52, x=dx, rungs=True, seg=10) + [refine(tube([(dx + e * 2.2, FD + 10.5, zd(d - 3.0)), (dx + e * 0.2, FD + 17.5, zd(d - 0.2))], 0.26, s, seg=7), 3) for e in (-1, 1)]
    P += [bar((dx, FD + 2.7 + 2.6 * i, zd(112.4)), (dx, FD + 2.7 + 2.6 * i, zd(d)), 0.2, 0.3, k, 1) for i in range(1, 4)] + [refine(lathe([(2.35, 0), (2.35, 1.0), (1.9, 1.0), (1.9, 0.1), (0, 0.1)], s, seg=24), 2).T(dx, FD + 2.68, zd(92.0))]                                     # the empty ring of house No. 2
    if new: P += [refine(box(3.4, 0.14, 3.4, g), 2).T(dx, FD + 22.0, zd(d)), bedspring(4.6, 4.6).T(dx, FD + 22.1, zd(d - 0.9)), box(6.0, 0.14, 0.14, s).T(dx, FD + 31.0, zd(d))] + [tube([(dx + e * 2.8, FD + 31.0, zd(d)), (dx + e * 2.2, y + 0.4, zd(d - 3))], 0.025, k, seg=3) for e in (-1, -0.5, 0.5, 1)]
    return P, I


def fallen(r):
    """The funnel across the flight deck, towards port and a little towards the bow: its frames, what is left of its plates, and whole its forward end with the secondary conning position."""
    P = []; k, s, g = C["iron"], C["fun"], C["grey"]; y = FD + 0.25; a = [(-11.2, 143.5, 8.6, 139.8), (-11.2, 134.8, 9.4, 128.0), (-11.0, 129.0, 9.6, 120.6), (-10.8, 125.0, 9.0, 113.6)]
    for i, (x0, d0, x1, d1) in enumerate(a):
        p, q = np.array([x0, y + 0.5, zd(d0)]), np.array([x1, y + 0.3 + 0.5 * (i == 3), zd(d1)]); P += lattice(p, q, 1.5, 1.3, (0, 1, 0), k, n=13, r=0.14); u = (q - p) / np.linalg.norm(q - p); w = np.array([-u[2], 0, u[0]])
        for t in np.linspace(0.08, 0.92, 7):
            if r.random() < 0.25: continue
            m = refine(torn_plate(r.uniform(1.6, 3.4), r.uniform(1.8, 4.2), (s, k, g)[r.integers(3)], int(900 * t) + i, r.uniform(0.2, 0.8), 2), 1.4); c = p + (q - p) * t + w * r.uniform(-1.4, 1.4); P.append(m.R(r.normal(0, 0.16), r.uniform(0, 6), r.normal(0, 0.16)).T(c[0], y + r.uniform(0.15, 0.9), c[2]))
    for (x0, d0, x1, d1), (x2, d2, x3, d3) in zip(a[:-1], a[1:]):
        for t in (0.12, 0.38, 0.66, 0.93):
            if r.random() < 0.22: continue
            P.append(refine(bar((x0 + (x1 - x0) * t, y + 0.35, zd(d0 + (d1 - d0) * t)), (x2 + (x3 - x2) * t, y + 0.35, zd(d2 + (d3 - d2) * t)), 0.5, 0.3, k, 2), 2.4))
    c = keep(Y.house(Things(L, lambda v: v, _q(0.0, 0)), L / 2 - 2.6, L / 2 + 2.6, 1.9, 0, 2.7, SQ, fwin=SQ, rot=0.06, seed=88) + [refine(box(4.6, 0.12, 6.0, k), 2).T(0, 2.7, 0), rangefinder(C, 0.8, 1.0, 1.3, 0.2).T(0, 2.75, 1.2)]); P.append(c.R(0, 0, 1.15).R(0, 0.45, 0).T(9.4, FD + 1.75, zd(115.0)))
    P += [refine(lathe([(0.1, -0.35), (0.7, -0.22), (1.2, 0.1), (1.24, 0.1), (0.72, -0.28), (0.1, -0.42)], g, seg=16, axis="z"), 1.4).R(0.5, 0.8, 0).T(6.6, FD + 0.95, zd(112.2)), refine(tube([(-9.6, FD + 0.3, zd(121)), (-15.2, FD + 0.35, zd(133))], 0.16, k, seg=7), 2.4)]
    return P


def hull(T, r, a, b, cut=None, Q=None, wounds=(), tops=True):
    new = Y.NEW; P = Y.hull(a, min(b, L - 0.02), 0.045, 21, cut=cut or holes, cell=3.8); k, s_ = C["iron"], C["sup"]; P.append(Y.transom(14)); g = C["grey"]
    P += Y.flight(wounds, 31, (1,))
    for d in np.arange(6, 76, 5.0):                                                 # what overhangs the bow
        for s in (-1, 1):
            h, o = W(d, 24.0), Y.wide[s](d) - 0.5
            if o - h > 1.0 and not (FIVE[0][0] - 1 < d < FIVE[0][1] + 1): P += [bar((s * (h - 0.05), 23.6, zd(d)), (s * o, FD - 0.6, zd(d)), 0.34, 0.24, k, 3)]
    for d in np.arange(238, 270, 5.0):
        for s in (-1, 1):
            h, o = W(d, 24.0), Y.wide[s](d) - 0.5
            if o - h > 1.0: P += [bar((s * (h - 0.05), 23.2, zd(d)), (s * o, FD - 0.6, zd(d)), 0.34, 0.24, k, 3)]
    for s in (-1, 1):
        for i, (u, v) in enumerate(CELLS[s]):                                       # recesses: floor, walls, davits, boats
            P += [Y.sheet(s, u - 0.6, v + 0.6, R0 - 0.1, HD, [] if new else [(u + 3.2, u + 4.15, R0, R0 + 2.0)], RX, C["hull"], 40 + s + 3 * i)]
            fl = Y.sheet_floor(s, u - 0.6, v + 0.6, R0 - 0.02, RX - 0.1, lambda d: W(d, R0) - 0.03, k, 300 + i); P += [fl, Mesh(fl.v - [0, 0.1, 0], fl.f[:, ::-1], k)] + [refine(box(W(d, 17) - RX, R1 - R0 + 0.5, 0.12, C["hull"]), 2.4).T(s * (W(d, 17) + RX) / 2, R0 - 0.1, zd(d)) for d in (u - 0.5, v + 0.5)]
            P += Y.rail([(s * (W(d, R0) - 0.15), R0, zd(d)) for d in np.linspace(u + 0.3, v - 0.3, 5)], 60 + i * 3 + s, 0.4, post=2.2) + [tube([(s * (RX + 0.4), R1 + 0.3, zd(d)), (s * (W(d, 17) - 0.4), R1 + 0.15, zd(d))], 0.12, g, seg=5) for d in (u + 3.4, v - 3.4)]
            if new: Q.put("boat", (u + v) / 2, s * (RX + 1.75), R0, 0.0 if i % 2 else math.pi)
        for i, (u, v) in enumerate(FIVE):
            P += Y.gallery(s, u, v, lambda d: W(d, GY) - 0.1, GY, 3.4, shield=1.0, foot=lambda d: W(d, GY - 2)); fl = Y.sheet_floor(s, u, v, GY, lam(u, v) - 4.6, lambda d: W(d, GY) - 0.05, k, 320 + i); P += [fl, Mesh(fl.v - [0, 0.1, 0], fl.f[:, ::-1], k), Y.sheet(s, u, v, GY, FD - 0.5, [] if new else [(u + 4, u + 5, GY + 0.05, GY + 2.05), (v - 6, v - 5, GY + 0.05, GY + 2.05)], lam(u, v) - 4.55, C["hull"], 90 + i + s)]
            P += [refine(box(4.4, FD - GY - 0.4, 0.12, C["hull"]), 2.4).T(s * (lam(u, v) - 2.3), GY, zd(d)) for d in (u + 0.1, v - 0.1)]
            ok = {(1, 0): (0,), (-1, 0): (2,), (1, 1): (1,), (-1, 1): (0,)}[(s, i)]                      # four of her single guns were seen on the wreck
            for j, d in enumerate(np.linspace(u + 4.0, v - 4.0, 3)):
                if new or j in ok: Q.put("five", d, s * (W(d, GY) + 1.3), GY + 0.05, s * (P2 if new else P2 + r.normal(0, 0.45)))
        for d, x in (((94.0, 18.6), (103.0, 18.6), (236.0, 15.6)) if s > 0 else ((128.6, 18.5), (137.0, 18.5), (146.0, 18.5), (236.0, 15.6))):      # quadruple 40 mm
            e = Y.wide[s](d) - 0.4; P += Y.tub(d, s, x, FD - 1.7, 2.5, e, shield=1.2); Q.put("bofors", d, s * x, FD - 1.66, s * (P2 if new else P2 + r.normal(0, 0.8)))
        for u, v, n in ((20, 40, 5), (70, 78, 2), (243, 262, 5) if s > 0 or new else (243, 251, 2)):
            P += Y.gallery(s, u, v, Y.wide[s], FD - 1.25, 2.1, shield=1.1, petals=n, foot=lambda d, s=s: Y.wide[s](d) - 0.6)
            for i, (d, x) in enumerate(Y.petal(u, v, n, Y.wide[s], 2.1)):
                if new or i % 4 == 1: Q.put("oerlikon", d, s * (x + 0.05), FD - 1.2, s * (P2 if new else P2 + r.normal(0, 0.7)))
        for u, v in ((108, 127), (140, 204)) if s > 0 else ((152, 204),): P += Y.gallery(s, u, v, Y.wide[s], FD - 1.35, 1.2, shield=0, foot=lambda d, s=s: min(W(d, TOP - 2), Y.wide[s](d) - 0.4))
        if s > 0 or new: T.put("anchor", 16.6, s * (W(16.6, 17.0) + 0.3), 15.8, 0.0, s=1.6)
        for y, p, q, e in ((21.6, 18, 44, 5.0), (21.6, 70, 206, 5.0), (21.6, 234, 258, 5.0), (17.2, 22, 114, 4.8), (17.2, 206, 253, 4.8), (12.6, 22, 48, 4.8), (12.6, 246, 256, 4.8)): Y.row(T, p, q, y, e, sc=1.0, s=(s,), skip=lambda d, s_, y=y: near(d, s_, y))
        if s < 0:
            for d in np.arange(119, 178, 4.8): P.append(box(0.1, 1.9, 0.95, C["black"]).T(-W(d, 17.4) - 0.02, 16.5, zd(d)))                    # the row of doors below the funnel
        x = W(120, 16) + 0.2
        for d0, d1 in ((114.0, 121.0), (171.0, 164.0)) if s < 0 else (): P += Y.ladder((-x, 15.4, zd(d0)), (-Y.wide[-1](d1) - 0.3, FD - 1.3, zd(d1)), 0.8)
    u, v = RAMP; P += [refine(box(4.6, 0.24, v - u, k), 2.4).R(0, 0, -0.28).T(18.6, FD - 1.15, zd((u + v) / 2))] + [bar((16.2, FD - 3.4, zd(d)), (20.2, FD - 1.5, zd(d)), 0.3, 0.24, k, 2) for d in (u + 0.6, v - 0.6)]      # the ramp to throw aeroplanes overboard
    P += Y.twin(249.0, 4.6, 3.3, 2.3, 3) + Y.twin(233.0, 8.8, 3.1, 2.3, 3) + Y.rudder(259.0, 1.6, 9.0, 5.6, t=0.45) + deck_things(r, Q)
    U, In = bridge(T, r) if tops else ([], []); h = 16.8; U += slab_funnel(Y, 138.6, IX, FD, h, 2.6, 32.0, 80, rake=0.0, cap=None, uptakes=4) + [refine(box(6.0, 2.6, 33.4, s_), 3).T(IX, FD, zd(138.6))]
    t = 152.8; U += [refine(cyl(2.0, 2.0, 0.2, g, seg=16), 1.8).T(IX, FD + h - 1.1, zd(t)), director().T(IX, FD + h - 0.9, zd(t)), refine(tube([(IX, FD + h, zd(t + 0.8)), (IX, FD + h + 5.2, zd(t + 0.8))], 0.22, s_, seg=8), 2), bar((IX - 1.8, FD + h + 3.9, zd(t + 0.8)), (IX + 1.8, FD + h + 3.9, zd(t + 0.8)), 0.14, 0.14, k, 2)]
    if new: U += [refine(box(4.8, 2.6, 5.0, s_), 2).T(IX, FD + h - 0.4, zd(125.4)), refine(lathe([(0.1, -0.35), (0.7, -0.22), (1.2, 0.1), (1.24, 0.1), (0.72, -0.28), (0.1, -0.42)], g, seg=16, axis="z"), 1.4).T(IX, FD + h + 3.4, zd(124.0)), refine(tube([(IX, FD + h + 2.2, zd(124.6)), (IX, FD + h + 3.4, zd(124.4))], 0.2, g, seg=7), 2)]
    A = Things(L, T.lay, T.turn, T.outside); m = Y.house(A, 156.4, 165.2, 2.8, FD - 0.04, FD + 2.7, WD, doors=(158.6,), fwin=WD, bdoors=(0.0,), rot=0.05, seed=71) + [refine(Y.floor(155.6, 166.0, FD + 2.7, lambda d: 3.4, (), k, step=2.6), 3)]; m.append(Mesh(m[-1].v - [0, 0.09, 0], m[-1].f[:, ::-1], s_))
    for q in m: q.v = q.v + [IX, 0, 0]
    for q, E in A.I.items(): T.I.setdefault(q, []).extend([(e[0] + IX, *e[1:]) for e in E])
    P += m
    for d, y, q, on in ((82.0, FD, 0.0, True), (92.0, FD + 2.8, 0.0, False), (160.8, FD + 2.72, -P2 if not new else math.pi, True), (169.0, FD, math.pi, False)):
        x = IX + (0.6 if d == 82 else 0)
        if on: Q.put("twin5", d, x, y + 0.02, q)
        elif d > 100: U.append(refine(lathe([(2.3, 0), (2.3, 0.9), (1.9, 0.9), (1.9, 0.06), (0, 0.06)], s_, seg=24), 2).T(x, y - 0.02, zd(d)))
    for d in (118.4, 170.0 if new else 173.6): x = IX + 1.0; U += [refine(lathe([(2.5, 0), (2.5, 1.2), (2.42, 1.2), (2.42, 0.1), (0, 0.1)], s_, seg=22), 2).T(x, FD - 0.02, zd(d))]; Q.put("bofors", d, x, FD + 0.1, -P2 * 0.8)
    global INNER; INNER = Y.lose(In); return P + Y.lose(U)


def deck_things(r, Q):
    """What stood on the flight deck: bitts of the arresting gear, the crane, the palisades, catapult tracks, what was brought for the tests."""
    P = []; k, g = C["black"], C["iron"]; new = Y.NEW; y = FD + 0.02
    P += [refine(box(0.3, 0.1, 58.0, k), 4).T(x, FD + 0.02, zd(35.0)) for x in (-5.6, 5.6)]                                   # catapults
    for i in range(15): x = -14.0 + 2.0 * i; P.append(refine(box(0.12, 0.1, 3.0, k), 2).T(x, y, zd(85.2)) if new or i % 3 else refine(box(0.12, 2.4, 0.12, k), 1.4).R(0.3, 0, 0.1 * (i % 5 - 2)).T(x, y, zd(83.8)))      # the windbreak, lowered
    a, b = np.array([-13.2, y + 0.75, zd(78.0)]), np.array([-10.6, y + 0.6, zd(51.0)]); P += lattice(a, b, 1.1, 0.5, (0, 1, 0), g, n=16, r=0.12) if not new else lattice(np.array([-14.0, FD + 7.4, zd(76)]), np.array([-13.0, FD + 11.0, zd(58)]), 1.1, 0.5, (0, 1, 0), g, n=12, r=0.12) + [refine(cyl(0.8, 0.6, 7.6, g, seg=12), 2).T(-14.0, FD, zd(76)), tube([(-14.0, FD + 7.6, zd(76)), (-13.0, FD + 11.0, zd(58))], 0.05, k, seg=4)]
    if not new:
        P += [refine(box(1.1, 0.9, 1.1, g), 1.2).T(-13.4, y, zd(78.6))] + [box(0.09, 0.7, 0.09, k).T(x, y - 0.05, zd(d)) for d in np.arange(6, 262, 8.0) for x in (-8.0, 8.0) if r.random() < 0.55 and not 170 < d < 262] + [refine(box(0.16, 0.05, 6.0, k), 3).T(x, y, zd(d)) for d in np.arange(42, 90, 7.4) for x in (-11, -8, -2.6, 2.6, 8, 11) if r.random() < 0.7]
    for d in np.arange(204, 264, 9.0):
        for s in (-1, 1): P.append(refine(lathe([(0.3, 0), (0.27, 0.4), (0.36, 0.55), (0, 0.6)], k, seg=9), 1).T(s * (Y.wide[s](d) - 1.0), y - 0.05, zd(d)))
        x = Y.wide[1](d) - 1.0; P.append(tube([(-x, y + 0.2, zd(d)), (-x * 0.4, y + 0.12, zd(d + (0 if new else r.uniform(-1.5, 1.5)))), (x * 0.4, y + 0.12, zd(d + (0 if new else r.uniform(-1.5, 1.5)))), (x, y + 0.2, zd(d))], 0.045, k, seg=4) if new or r.random() < 0.7 else box(0.3, 0.3, 0.3, k).T(x, y, zd(d)))
    Q.put("longtom", 171.0, 11.6, y, 0.75)
    for x, d in ((3.6, 197.0), (-1.4, 197.4), (-0.6, 201.6)): P += [refine(box(3.0, 0.2, 2.8, g), 2).T(x, y, zd(d))] + ([] if new else [refine(box(1.4, 0.7, 1.0, C["grey"]), 1.2).R(0, 0.3, 0).T(x + 0.3, y + 0.18, zd(d)), box(0.3, 0.9, 0.3, k).T(x - 0.9, y + 0.18, zd(d + 0.8))])
    for x, d, w in ((8.2, 163.0, 0.3), (9.8, 185.0, 1.8)): Q.put("trailer", d, x, y, w)
    if not new:
        P += [refine(tube([(-9.6, y + 0.35, zd(176.0)), (-6.2, y + 0.35, zd(177.5))], 0.2, k, seg=7), 1.6), refine(box(2.6, 0.5, 0.9, k), 1.4).R(0, -0.4, 0.2).T(-9.8, y + 0.1, zd(176.0))]                     # a Navy anchor, thrown on board by the wave
        P.append(corrode(refine(box(5.0, 0.16, 6.0, g), 2.2), 0.04, 97, cell=2.4).R(0, 0.5, 0.42).T(-13.2, FD + 0.9, zd(259.0)))                                                                          # the pan that one of the aeroplanes stood in
    return P


def lam(u, v): return W((u + v) / 2, GY)


INNER = []
near = lambda d, s, y: any(a - 1.2 < d < b + 1.2 for a, b in CELLS[s]) and R0 - 1 < y < R1 + 1


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "door", "window", "porthole")


class Sag(Fall):
    def bend(self, o, d, v):
        """The flight deck pressed down on the hangar aft, between its long bulkheads, and in a small place near the bow; the blister to starboard dished between its frames."""
        w = v.copy(); u = np.clip((o[:, 1] - HD - 0.6) / (FD - HD - 2.3), 0, 1.0); x = np.abs(o[:, 0]); n = fbm(o * [0.6, 0, 1], 0.07, 7, 2) - 0.5; hw = np.interp(d, [168, 178, 205, 235, 262], [4.4, 7.6, 9.4, 9.0, 10.2])
        deep = np.interp(d, [168, 176, 190, 215, 240, 257, 263], [0, 2.6, 4.0, 5.3, 5.6, 4.0, 0]) * (1 + 0.7 * n) * sstep(hw + 1.0, hw - 1.6, x) + 0.35 * sstep(150, 200, d) * sstep(266, 255, d)
        deep = deep + 2.8 * sstep(8.5, 12, d) * sstep(23, 19.5, d) * sstep(5.4, 3.6, x); w[:, 1] -= deep * u ** 1.6
        k = (o[:, 0] < 0) * sstep(80, 88, d) * sstep(182, 174, d) * sstep(1.5, 4, o[:, 1]) * sstep(15.6, 13.4, o[:, 1]) * sstep(12.5, 14.5, x); w[:, 0] += k * (0.25 + 1.45 * np.abs(np.sin(math.pi * (d - 82) / 9.6)) * (0.7 + 0.8 * n)); return w


LAY = Sag(L, math.radians(2.0), 0.0, 137.0, 300, trim=0.004, warp=0.1)


def no_funnel(p):
    """A fifth of the funnel stands, aft; the rest lies across the deck."""
    d = dist(p); n = fbm(p, 0.35, 47, 3) - 0.5; return np.where((p[:, 0] < -9) & (p[:, 1] > FD + 0.3) & (d > 120.8) & (d < 156), np.minimum((147.6 + 3.0 * n - d) * 1.0, p[:, 1] - (FD + 1.6 + 2.6 * n)), -5.0)


def wreck():
    global near
    Y.mode(False); r = np.random.default_rng(1946); near0 = near; near = lambda d, s, y: near0(d, s, y) or bool(cut(np.array([[s * W(d, y), y, zd(d)]]), s).max() > -1.2); out, TT, QQ = [], [], []; Y.lost = no_funnel
    WN = [(15.0, -3.6, 1.6), (17.0, 3.4, 1.9), (13.0, 1.0, 1.2)] + [(d, s * (np.interp(d, [168, 178, 205, 235, 262], [4.0, 7.2, 9.2, 8.8, 9.6]) + r.normal(0, 0.4)), r.uniform(0.9, 1.7)) for d in np.arange(172, 262, 6.5) for s in (-1, 1) if r.random() < 0.8] + [(178.0, 1.0, 2.6), (184.0, -2.4, 2.0), (246.0, 5.0, 2.6), (254.0, -5.6, 2.8)]
    LAY.on = 1; T = Things(L, LAY, LAY.turn, OUT); Q = pieces(Copies(L, LAY, LAY.turn)); h, i = Y.section(T, r, hull, dict(slim=0.05, web=10), 0.0, L, 0, cut, [], Q=Q, wounds=WN); i = merge([i, keep(INNER)]); h = merge([h, keep(fallen(r))])
    h = refine(h, 2.3, lambda p: (p[:, 1] > FD - 2.2) & (np.abs(p[:, 0]) < 12.5) & ((dist(p) > 164) & (dist(p) < 267) | (dist(p) < 25)) | (p[:, 0] < -11) & (p[:, 1] > 1) & (p[:, 1] < 16) & (dist(p) > 79) & (dist(p) < 184)); i = refine(i, 3.0, lambda p: (p[:, 1] > HD + 2) & (dist(p) > 164) & (dist(p) < 267))       # so that they can give way
    Y.seated(Q, [h, i])
    for k, d, x, yaw in (("hell_a", 119.0, -5.0, 0.04), ("hell_b", 132.5, -5.2, -0.05), ("hell_b", 146.6, -4.8, 0.06), ("avenger", 161.0, -4.6, -0.06)): Q.put(k, d, x, HD + 0.02, yaw)
    e = refine(lathe([(0.0, 0.5), (0.3, 0.3), (0.74, 0.1), (0.76, -0.9), (0.2, -1.1)], C["iron"], seg=16, axis="z"), 1).R(0.5, 0.7, 0).T(-3.0, HD + 0.6, zd(112.6)); i = merge([i, e])                                             # the engine of the first one
    LAY.rest(h.v[h.v[:, 1] < 7], 4.0, 1.0); print("lift", round(LAY.lift, 2)); h.v, i.v = LAY(h.v), LAY(i.v); out += [("hull", h), ("inside", i)]; TT.append(T); QQ += Q.list()
    ch = [refine(tube([(s * 2.0, 17.6 + LAY.lift, zd(9.0 + 1.5 * (s > 0))), (s * 2.2, 8.0, zd(8.6)), (s * 2.6, 0.3, zd(8.2)), (s * 3.4, 0.05, zd(-6.0)), (s * 6.0, -0.1, zd(-24.0))], 0.2, C["black"], seg=7), 1.6) for s in (-1, 1)]
    ch += [refine(box(2.6, 2.0, 2.6, C["iron"]), 1.4).R(0.2, 0.5, 0.1).T(-34, -0.5, 26), trailer(False).R(0.1, 0.8, 0.3).T(27, -0.1, -24), refine(box(6.0, 0.3, 2.2, C["iron"]), 2).R(0.15, 0.3, 0.2).T(-19, -0.1, zd(252))] + [gun(C, "o20").R(1.2, a, 0.3).T(x, 0.1, z) for x, z, a in ((-18, zd(248), 0.4), (-21, zd(256), 2.0))]
    g = keep(ch + Y.scraps(r, 30, 60, 240, (-25, 7), 700, 0.35, (1.2, 4.6), ("hull", "deck", "grey"), 0.8) + Y.scraps(r, 24, 60, 240, (25, 7), 740, 0.35, (1.0, 4.4), ("sup", "hull", "deck"), 0.8)); out.append(("litter", g, "loose"))
    S_ = Copies(L, lambda v: v, _q(0.0, 0)); S_.kinds = {k: v for k, v in Q.kinds.items() if k.startswith("lost")}
    for n, x, z, yaw, rx, rz in (("lost_a", -44, 40, 0.8, 0.03, 0.1), ("lost_b", -52, -58, 2.4, 0.02, -0.08), ("lost_a", 41, -84, 4.4, 0.05, -0.1)): S_.put(n, L / 2 - z, x, -0.4, yaw, rx, rz)
    out.append(("under", keep([box(3.0, 0.1, 3.0, C["iron"]).T(e[0], -0.6, e[2]) for E in S_.I.values() for e in E]), "loose"))
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], TT, QQ + S_.list()


def sail(K):
    Y.mode(True); r = np.random.default_rng(1946); T = Things(L, lambda v: v, _q(0.0, 0), OUT); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0))); P = hull(T, r, 0.02, L, Q=Q); P = Y.waterline(Y.waterline(P[:2], WL - 0.4), WL + 0.7) + P[2:]; y = FD + 0.03; w = (0.66, 0.69, 0.7)
    P += [bar((0, y, zd(d)), (0, y, zd(d + 5)), 0.05, 0.3, w, 2) for d in np.arange(26, 250, 10.0) if not any(h[0] - 5 < d < h[1] for h in LIFTS)] + strokes("3", (-2.6, y + 0.02, zd(10.0)), (1, 0, 0), (0, 0, -1), 9.0, w, 0.16, 0.03) + strokes("3", (2.6, y + 0.02, zd(252.0)), (-1, 0, 0), (0, 0, 1), 9.0, w, 0.16, 0.03)
    for k, d, x, a in (("sb2c", 30, 3.6, 0.1), ("tbm", 122, 5.0, 0.0), ("sb2c", 206, -4.6, -0.1), ("sb2c", 264, -6.0, 2.7), ("sb2c", 257.6, 6.2, -2.9), ("light_tank", 180, -5.0, 1.2), ("heavy_tank", 188, -4.6, -0.6)): Q.put(k, d, x, y, a)
    P += steel_doors(T, C); m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)] + Q.list("fit_"); print("sailing", len(m.f)); return m, fit
