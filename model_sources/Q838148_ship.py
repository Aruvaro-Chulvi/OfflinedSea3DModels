"""
The USS Lexington (CV-2): whole (mode(True)) as in the spring of 1942, or as the wreck. Used by Q838148_uss_lexington.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The ship after her published dimensions, an outboard profile of the time (US National Archives) and photographs: plated up to the flight deck, five recesses for boats on each side, the flat funnel
as long as a small ship, twelve 5-inch guns in galleries at the four corners, the 8-inch turrets already taken off and light guns in their place.
The wreck after what was published of the dives of March 2018: the main section upright; the bow, lying flat, and the stern, upright, some 500 m west of it; the bridge alone between those two; farther west
eleven aeroplanes (seven Devastators, three Dauntless and one Wildcat). The exact places, the headings and the damage are approximate, and what is inside is a reconstruction.
"""
import math

import numpy as np

from carrierkit import Carrier, aged, gun, warbird, slab_funnel, plate, star, strokes
from hullkit import Things, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep, crumple
from warkit import lamp, rangefinder, mount, steel_doors, P2
from woodkit import Copies
from wreckkit import refine
from yardkit import keep, Fall
from yorktown_class import C_NEW, C_OLD

L, B, WL, HD, FD, TOP = 270.7, 32.3, 9.6, 19.8, 27.9, 27.3
H0, H1, D0, D1 = 62.0, 191.0, 1.6, 269.2
LIFTS = [(80.0, 89.4, -9.15, 9.15), (170.0, 179.4, -5.5, 5.5)]
IX, GY = -12.6, 23.8                                                    # middle line of the island; floor of the gun galleries
C_NEW, C_OLD = dict(C_NEW), dict(C_OLD)


class Ship(Carrier):
    def guts(self, T, r, sp, a, b, lie=0, seed=100):
        P = super().guts(T, r, SPEC, a, min(b, 262.0), lie, seed)
        if a < 100 < b: P += self.hangar(r, HD, FD - 0.4, H0 + 0.3, H1 - 0.3, [(126.0, 7.0)], None, junk=60, galleries=None) + walls()
        return P + ends(T, r)


Y = Ship(L, B, TOP, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4, 9.6, 20, 27.3], [10.0, 7.0, 6.6, 6.4, 2.6, 0.0]), rise=(0.82, 0.975, 8.6), sheer=(0.0, 0.0), ent=(112, 66), entp=(1.05, 0.5), enty=(3.0, 27.0),
         run=(0.62, 2.0, 0.22, 0.6), runy=(4.0, 16.0), bilge=(3.8, 1.6), full=(1.8, 8.0), rows=[0, 1.8, 3.8, 5.8, 7.8, 9.8, 11.9, 14.0, 16.1, 18.2, 20.3, 22.4, 24.6, 27.5], plate=8.0)
_h = Y._half; Y.half = lambda d, y=None: np.maximum(np.asarray(_h(d, y)) * np.sqrt(np.clip(1 - np.clip((np.asarray(d, float) - (L - 15)) / 15, 0, 1) ** 2, 0, 1)), 0.002)
Y.stations = Y.sterns = [L - 0.02 - 15 * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]
C, W, zd, dist = Y.C, Y.W, Y.zd, Y.dist
Y.top = lambda d: TOP
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.4)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.7)[:, None], C["boot"], C["hull"]))
port = lambda d: W(max(d, 2.0), TOP) + 0.35
stbd = lambda d: W(max(d, 2.0), TOP) + 0.35 + 0.5 * float(sstep(92, 98, d) * sstep(166, 160, d))
fy = lambda d: FD - 0.9 * float(np.clip((7.0 - d) / 6.0, 0, 1)) ** 2 - 1.2 * float(np.clip((d - 263.0) / 6.0, 0, 1)) ** 2
side = lambda d: min(W(d, HD) - 0.6, 10.35)
Y.fit(HD, FD, (D0, D1), port, stbd, side, (H0, H1), LIFTS, fy)
CELLS = [(95.5, 109.5), (113.0, 127.0), (130.5, 144.5), (148.0, 162.0), (165.5, 182.5)]                  # the recesses of the boats
R0, R1, RX = 15.5, 19.4, 12.2
FIVE = [(45.0, 66.0), (207.0, 228.0)]
DK = [15.4, 12.4, 9.4, 6.4]
SPEC = dict(top=lambda d: TOP, bottom=1.7, decks=[(HD, 7, 262), (23.6, 8, 60), (23.6, 193, 258), (DK[0], 8, 260), (DK[1], 10, 256), (DK[2], 14, 92), (DK[2], 196, 250), (DK[3], 18, 88), (DK[3], 200, 240), (1.7, 24, 240)],
            bulks=[(d, 0.6, TOP, [23.6, HD, *DK, 1.7]) for d in (18, 34, 50, 206, 222, 238)] + [(d, 0.6, HD, [*DK, 1.7]) for d in (66, 82, 194)] + [(d, 0.6, HD, [DK[0], DK[1], 1.7]) for d in (98, 114, 130, 146, 162, 178)],
            longs=[(92, 186, 8.8, 1.8, 12.3)], cabins=[(18, 88, 4.6, DK[0]), (190, 250, 4.6, DK[0]), (28, 88, 4.6, DK[1]), (14, 58, 4.4, 23.6), (195, 250, 4.6, 23.6)], mess=[(92, 186, DK[0], 2.0, 11.0), (92, 186, DK[1], 2.0, 14.0), (28, 88, DK[1], 5.0, 13.0), (194, 250, DK[0], 5.0, 13.0), (14, 58, 23.6, 4.8, 12.0)],
            boilers=[(d, x, 5.4, 6.4, 6.4) for d in (106, 122, 138, 154) for x in (-11.6, 11.6)], turbines=[(d, 0.0, 9.0, 6.6, 12.6) for d in (106, 122, 138, 154)], shafts=[(182, 236, 4.6, 3.4), (182, 236, -4.6, 3.4)], rounds=[(d, s * 4.4, DK[3], 8, 5, 0.13, 0.9) for d in (42, 60, 214) for s in (-1, 1)])


def rect(d, y, a, b, u, v, q=0.6):
    """> 0 inside a rectangle with round corners."""
    cx, cy, hx, hy = (a + b) / 2, (u + v) / 2, (b - a) / 2, (v - u) / 2; px, py = np.abs(d - cx) - hx + q, np.abs(y - cy) - hy + q; return q - np.hypot(np.maximum(px, 0), np.maximum(py, 0)) - np.minimum(np.maximum(px, py), 0)


def holes(p, s):
    d, y = dist(p), p[:, 1]; H = [rect(d, y, a, b, R0, R1) for a, b in CELLS] + [rect(d, y, a + 0.4, b - 0.4, GY + 0.1, TOP - 0.55, 0.4) for a, b in FIVE]; return np.maximum(np.max(H, 0), -3.0)


def cut(p, s):
    """The openings she was built with, and those of the torpedoes to port and of the ones that sank her to starboard."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.3, 41, 3) - 0.5; H = ((64, 6.8, 6.0, 4.6), (103, 7.0, 5.4, 4.2)) if s > 0 else ((118, 7.6, 5.0, 4.0), (150, 7.6, 5.4, 4.2), (190, 8.2, 4.4, 3.6))
    return np.max([holes(p, s)] + [(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.4 * n) * 2.4 for a, b, u, v in H], 0)


def boat(ln=9.0):
    """A ship's boat under its cover."""
    P = [refine(lathe([(0.02, -ln / 2), (0.7, -ln * 0.44), (1.15, -ln * 0.2), (1.2, ln * 0.1), (0.85, ln * 0.36), (0.02, ln / 2)], C["hull"], seg=12, axis="z"), 2.4).S(1, 0.8, 1).T(0, 1.25, 0), refine(box(1.7, 0.5, ln * 0.5, C["sup"]), 2).T(0, 1.8, 0)]
    return keep(P + [box(1.9, 0.5, 0.3, C["black"]).T(0, 0, e * ln * 0.27) for e in (-1, 1)])


def pieces(Q):
    m = "metal" if Y.NEW else "steel"; Q.add("five", gun(C, "us525"), m).add("quad", gun(C, "q11"), m).add("oerlikon", gun(C, "o20"), m).add("boat", boat(), "paint" if Y.NEW else "steel")
    up, lo = ((0.27, 0.36, 0.44), (0.62, 0.65, 0.66))
    for k, f in (("sbd", 0), ("tbd", 1), ("f4f", 0)): Q.add(k, warbird(k, up, lo, fold=bool(f), mark="us"), "paint")
    return Q


def walls():
    """The long walls of the hangar, inside the plating."""
    P = [Y.sheet(s, H0, H1, HD, FD - 0.5, [(d, d + 1.0, HD + 0.1, HD + 2.1) for d in np.arange(70, 188, 14.0)] + [(d, d + 5.0, HD + 0.1, HD + 3.6) for d in (76.0, 134.0, 160.0)], side, C["in"], 140 + s) for s in (-1, 1)]
    return P + [Y.across(H0, HD, FD - 0.5, side(H0), [(-4.0, 4.0, HD + 0.1, HD + 4.4)], C["in"], 146), Y.across(H1, HD, FD - 0.5, side(H1), [(-4.0, 4.0, HD + 0.1, HD + 4.4)], C["in"], 147, False)]


def ends(T, r):
    """Capstans, cables and bitts in the closed bow."""
    P = []; k = C["black"]
    for s in (-1, 1): T.put("capstan", 21.0, s * 2.6, HD, 0.0, s=1.3); T.put("bitts", 26.0, s * 6.4, HD, 0.0, s=1.1); T.put("bitts", 246.0, s * 8.6, HD, 0.0, s=1.1); P.append(refine(tube([(s * 2.6, HD + 0.6, zd(20.0)), (s * 2.4, HD + 0.16, zd(16.0)), (s * 2.6, HD + 0.16, zd(11.0))], 0.18, k, seg=7), 1.6))
    return P


def bedspring(a, h):
    k, g = C["black"], C["grey"]; return keep([box(a, 0.07, 0.07, k).T(0, h * i / 6, 0.45) for i in range(7)] + [box(0.07, h, 0.07, k).T(a * (i / 8 - 0.5), 0, 0.45) for i in range(9)] + [box(0.3, h, 0.3, g).T(0, 0, 0.12)])


SQ, WD = (0.85, 0.8, 1.6, 1.25), (0.5, 0.55, 1.6, 2.7)
LEVELS = [(100.0, 113.0, 2.5, FD, FD + 2.7, WD, WD), (100.6, 112.0, 2.4, FD + 2.7, FD + 5.3, WD, WD), (101.0, 111.2, 2.4, FD + 5.3, FD + 7.9, WD, SQ), (101.4, 110.4, 2.5, FD + 7.9, FD + 10.5, SQ, SQ)]


def bridge(T, r, dx=IX):
    """The island: the levels of the bridge, the rangefinder on its roof, the tripod with its tops."""
    g, s = C["grey"], C["sup"]; P, I = Y.tower(T, LEVELS, dx, 60, r=r); y = FD + 10.55; new = Y.NEW; top = FD + (31.0 if new else 15.5); d = 107.6
    P += [rangefinder(C, 1.55, 2.0, 3.05, 0.36).T(dx, y, zd(103.6))] + [lamp(C, 0.42).T(dx + e * 2.5, y, zd(109.4)) for e in (-1, 1)] + Y.mast(d, y - 0.2, top, 0.55, x=dx, rungs=new, seg=10) + [refine(tube([(dx + e * 1.9, FD + 7.9, zd(d + 4.6)), (dx + e * 0.3, FD + 21.0 if new else FD + 14.5, zd(d + 0.4))], 0.3, s, seg=8), 3) for e in (-1, 1)]
    if new: P += [refine(cyl(2.5, 2.3, 2.2, s, seg=18), 1.8).T(dx, FD + 20.8, zd(d)), refine(cyl(1.6, 1.6, 1.8, s, seg=14), 1.6).T(dx, FD + 24.2, zd(d)), box(7.0, 0.14, 0.14, s).T(dx, FD + 27.6, zd(d))] + [tube([(dx + e * 3.3, FD + 27.6, zd(d)), (dx + e * 2.2, y + 0.9, zd(d + 2))], 0.025, C["black"], seg=3) for e in (-1, -0.5, 0.5, 1)]
    return P, I


def hull(T, r, a, b, cut=None, Q=None, wounds=(), tops=True):
    new = Y.NEW; P = Y.hull(a, min(b, L - 0.02), 0.045, 21, cut=cut or holes, cell=3.8); k, s_ = C["iron"], C["sup"]; P.append(Y.transom(14)); g = C["grey"]
    P += Y.flight(wounds, 31, ())
    for s in (-1, 1):
        P += [Y.sheet(s, 94.6, 183.4, R0 - 0.1, HD, [] if new else [(d, d + 0.95, R0, R0 + 2.0) for d in (99.0, 117.0, 135.0, 152.0, 170.0)], RX, C["hull"], 40 + s)]
        for i, (u, v) in enumerate(CELLS):                                          # recesses: floor, ends, davits, boats
            fl = Y.sheet_floor(s, u - 0.6, v + 0.6, R0 - 0.02, RX - 0.1, lambda d: W(d, R0) - 0.03, k, 300 + i); P += [fl, Mesh(fl.v - [0, 0.1, 0], fl.f[:, ::-1], k)] + [refine(box(W(d, 17) - RX, R1 - R0 + 0.5, 0.12, C["hull"]), 2.4).T(s * (W(d, 17) + RX) / 2, R0 - 0.1, zd(d)) for d in (u - 0.5, v + 0.5)]
            P += Y.rail([(s * (W(d, R0) - 0.15), R0, zd(d)) for d in np.linspace(u + 0.3, v - 0.3, 5)], 60 + i * 3 + s, 0.4, post=2.2) + [tube([(s * (RX + 0.4), R1 + 0.3, zd(d)), (s * (W(d, 17) - 0.4), R1 + 0.15, zd(d))], 0.12, g, seg=5) for d in (u + 3.4, v - 3.4)]
            if new: Q.put("boat", (u + v) / 2, s * (RX + 1.75), R0, 0.0 if i % 2 else math.pi)
        for i, (u, v) in enumerate(FIVE):
            P += Y.gallery(s, u, v, lambda d: W(d, GY) - 0.1, GY, 2.7, shield=1.0, foot=lambda d: W(d, GY - 2)); fl = Y.sheet_floor(s, u, v, GY, lambda_(u, v) - 4.6, lambda d: W(d, GY) - 0.05, k, 320 + i); P += [fl, Mesh(fl.v - [0, 0.1, 0], fl.f[:, ::-1], k), Y.sheet(s, u, v, GY, FD - 0.5, [] if new else [(u + 4, u + 5, GY + 0.05, GY + 2.05), (v - 6, v - 5, GY + 0.05, GY + 2.05)], lambda_(u, v) - 4.55, C["hull"], 90 + i + s)]
            P += [refine(box(4.4, FD - GY - 0.4, 0.12, C["hull"]), 2.4).T(s * (lambda_(u, v) - 2.3), GY, zd(d)) for d in (u + 0.1, v - 0.1)]
            for d in np.linspace(u + 4.0, v - 4.0, 3): Q.put("five", d, s * (W(d, GY) + 0.9), GY + 0.05, s * (P2 if new else P2 + r.normal(0, 0.45)))
        for u, v, n in ((68, 84, 4), (186, 202, 4), (236, 248, 3)):
            P += Y.gallery(s, u, v, Y.wide[s], FD - 1.25, 2.1, shield=1.1, petals=n, foot=lambda d: W(d, TOP - 2))
            for d, x in Y.petal(u, v, n, Y.wide[s], 2.1): Q.put("oerlikon", d, s * (x + 0.05), FD - 1.2, s * (P2 if new else P2 + r.normal(0, 0.7)))
        for u, v in ((92, 164), (24, 42)) if s > 0 else ((168, 184), (24, 42)): P += Y.gallery(s, u, v, Y.wide[s], FD - 1.35, 1.2, shield=0, foot=lambda d: W(d, TOP - 2))
        T.put("anchor", 13.0, s * (W(13.0, 17.0) + 0.3), 15.8, 0.0, s=1.6)
        for y, p, q, e in ((21.6, 14, 256, 5.0), (14.0, 18, 250, 4.8), (17.2, 18, 92, 4.8), (17.2, 186, 250, 4.8), (11.6, 22, 246, 5.4)): Y.row(T, p, q, y, e, sc=1.0, s=(s,), skip=lambda d, s_: near(d, s_, y))
    P += Y.bilge_keels(88, 184) + Y.twin(246.0, 4.6, 3.3, 2.3, 3) + Y.twin(230.0, 8.8, 3.1, 2.3, 3) + Y.rudder(256.0, 1.6, 9.0, 5.6, t=0.45) + nameplate()
    U, In = bridge(T, r) if tops else ([], []); h = 22.5; U += slab_funnel(Y, 138.4, IX, FD, h, 2.6, 32.0, 80, rake=0.0, cap=2.2 if new else None, uptakes=4) + [refine(box(6.0, 2.6, 33.4, s_), 3).T(IX, FD, zd(138.4))]
    U += [refine(cyl(2.2, 2.2, 0.2, g, seg=16), 1.8).T(IX, FD + h - 1.4, zd(121.0)), rangefinder(C, 1.4, 1.9, 2.2, 0.3).T(IX, FD + h - 1.2, zd(120.8)), bar((IX, FD + h - 5, zd(122.6)), (IX, FD + h - 1.4, zd(120.2)), 0.5, 0.6, g, 2)]
    if new: U.append(bedspring(4.6, 4.6).R(0, 0.4, 0).T(IX, FD + h + 0.02, zd(123.4)))
    for d, y, q in ((90.0, FD, 0), (95.4, FD + 2.2, 0), (158.4, FD + 2.2, math.pi), (163.6, FD, math.pi)):          # where the 8-inch turrets had been
        U += [refine(cyl(2.7, 2.8, max(0.3, y - FD), s_, seg=24), 2).T(IX, FD, zd(d))]; y0 = max(y, FD + 0.3); Q.put("quad", d, IX, y0 + 0.02, q + (0 if new else r.normal(0, 0.8))); t = np.linspace(0, 2 * math.pi, 19); v = [(IX + 2.65 * math.sin(e), y0 + z, zd(d) + 2.65 * math.cos(e)) for e in t for z in (-0.05, 1.15)]
        f = np.array([w for i in range(18) for c in [2 * i] for w in ((c, c + 2, c + 1), (c + 1, c + 2, c + 3))]); U += [Mesh(v, f, s_), Mesh(np.array(v) * [1, 1, 1], f[:, ::-1], s_)]
    global INNER; INNER = Y.lose(In); return P + Y.lose(U)


def lambda_(u, v): return W((u + v) / 2, GY)


INNER = []
near = lambda d, s, y: any(a - 1.2 < d < b + 1.2 for a, b in CELLS) and R0 - 1 < y < R1 + 1


def nameplate():
    """Her name round the stern, in letters of plate."""
    y = 20.6; h = 1.15; ds = np.linspace(L - 9, L - 0.06, 60); p = np.array([(W(d, y) + 0.06, zd(d)) for d in ds]); p = np.vstack([p, (p * [-1, 1])[::-1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = "LEXINGTON"; P = []; at = lambda u: np.array([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])]); w = 0.92 * h
    for i, c in enumerate(t): u = s[-1] / 2 + (i - len(t) / 2) * w; a, b = at(u), at(u + w * 0.68); e = (b - a) / np.linalg.norm(b - a); P += strokes(c, (a[0] + 0.0, y, a[1]), (e[0], 0, e[1]), (0, 1, 0), h, C["white"], 0.17, 0.12)
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "door", "window", "porthole")
BOW_, AFT = 40.0, 231.0


class Sag(Fall):
    def bend(self, o, d, v):
        """The flight deck gives way towards both breaks and over the great hole amidships."""
        u = np.clip((o[:, 1] - HD) / (FD - HD), 0, 1) ** 2; f = 3.4 * sstep(66, 44, d) + 2.8 * sstep(206, 228, d) + 0.9 * (fbm(o * [0.5, 0, 1], 0.09, 7, 2) - 0.5); w = v.copy(); w[:, 1] -= f * u; return w


LAY = Sag(L, math.radians(-3.0), 0.0, 135.0, 300, trim=0.006, warp=0.14)
BOWL = Fall(L, math.radians(83), -0.7, 20.0, 310, warp=0.12); STL = Fall(L, math.radians(4), 2.5, 250.0, 320, trim=-0.03, warp=0.12)
BOWL.to = (478.0, 52.0 - zd(20.0)); STL.to = (506.0, -46.0 - zd(250.0))


def no_bridge(p):
    """The bridge has gone, and most of the funnel."""
    d = dist(p); n = fbm(p, 0.35, 47, 3) - 0.5; return np.where((p[:, 0] < -9) & (p[:, 1] > FD + 0.4), np.where(d < 117, 2.0 + 0 * d, p[:, 1] - (FD + 4.5 + 7 * n - 0.10 * (d - 138))), -5.0)


def wreck():
    global near
    Y.mode(False); r = np.random.default_rng(1927); near0 = near; near = lambda d, s, y: near0(d, s, y) or bool(cut(np.array([[s * W(d, y), y, zd(d)]]), s).max() > -1.2); out, TT, QQ = [], [], []
    WN = ((56, 5.0, 3.4), (72, -7.0, 2.2), (112, 6.0, 3.6), (142, -2.0, 4.6), (196, 6.5, 2.4), (214, -5.0, 2.6), (24, 1.0, 1.8), (248, -4.0, 1.7)); Y.lost = no_bridge
    for n, lay, a, b, en, lie, sink in (("hull", LAY, BOW_ + 3, AFT - 2, [(BOW_ + 3, -1), (AFT - 2, 1)], 0, 4.0), ("bow_section", BOWL, 0.0, BOW_, [(BOW_, 1)], 2, 2.6), ("stern_section", STL, AFT, L, [(AFT, -1)], 0, 2.4)):
        lay.on = 1; T = Things(L, lay, lay.turn, OUT); Q = pieces(Copies(L, lay, lay.turn)); h, i = Y.section(T, r, hull, dict(slim=0.05, web=60), a, b, lie, cut, en, Q=Q, wounds=WN, tops=False); i = merge([i, keep(INNER)]) if n == "hull" else i
        for k in Q.I: Q.I[k] = [e for e in Q.I[k] if a + 1 < L / 2 - e[2] < b - 1]
        Y.seated(Q, [h, i]); lay.rest(h.v if lie else h.v[h.v[:, 1] < 7], sink, 0.6 if lie else 1.0); h.v, i.v = lay(h.v), lay(i.v); out += [(n, h), (n.split("_")[0] + "_inside", i)]; TT.append(T); QQ += [(f"{e[0]}_{n[:3]}", *e[1:]) for e in Q.list()]
        if n == "hull": print("lift", round(lay.lift, 2))
        print(n, "lay", lay.lift, lay.to)
    Y.lost = None; t = Things(L, lambda v: v, _q(0.0, 0)); b, i = bridge(t, r, 0.0); b = keep(b + i); b.v -= [0, FD, zd(106.4)]; crumple(b, 0.4, 0.25, 77); b.R(0.06, 0.9, 0.16); b.T(488, -np.percentile(b.v[:, 1], 0.6) - 0.9, 4)
    g = keep(Y.scraps(r, 26, 30, 240, (-30, 9), 700, 0.35, (1.4, 5.4), ("hull", "deck", "grey"), 0.8) + Y.scraps(r, 26, 30, 240, (31, 9), 740, 0.35, (1.2, 5.0), ("sup", "hull", "deck"), 0.8)); f = keep(Y.scraps(r, 40, 60, 200, (490, 26), 780, 0.35, (1.2, 5.0), ("sup", "hull", "deck"), 0.8))
    out += [("bridge_section", b), ("debris_field", g, "loose"), ("litter", f, "loose")]
    W_ = Copies(L, lambda v: v, _q(0.0, 0)); up, lo = (0.26, 0.35, 0.42), (0.58, 0.6, 0.6); K = [("tbd_a", "tbd", True, ()), ("tbd_b", "tbd", False, ("engine",)), ("tbd_c", "tbd", False, ("glass",)), ("sbd_a", "sbd", False, ()), ("f4f_a", "f4f", False, ())]
    for n, k, fo, lost in K: m = warbird(k, up, lo, fold=fo, mark="us", lost=lost); crumple(m, 0.05, 0.6, len(n) + len(lost)); W_.add(n, aged(refine(m, 0.9), 3 + len(n) + len(lost), 0.95), "artefact")
    for i, (n, x, z, yaw, rx, rz) in enumerate((("tbd_a", 612, 40, 0.6, 0.0, 0.05), ("tbd_c", 634, 12, 2.2, 0.03, -0.09), ("tbd_b", 655, 58, 4.1, 0.1, 0.06), ("tbd_a", 660, -22, 5.2, -0.03, -0.05), ("tbd_c", 684, 30, 1.2, 0.02, 0.08), ("tbd_b", 640, -58, 3.0, 0.08, 0.1), ("tbd_a", 606, -30, 3.9, 0.02, 0.04), ("sbd_a", 676, 74, 2.8, 0.02, 0.1), ("sbd_a", 622, 82, 0.2, 0.04, -0.09), ("sbd_a", 690, -10, 4.5, 0.03, 0.06), ("f4f_a", 648, 24, 5.8, 0.02, 0.12))): W_.put(n, L / 2 - z, x, -0.45, yaw, rx, rz)
    pads = keep([box(3.0, 0.1, 3.0, C["iron"]).T(e[0], -0.6, e[2]) for E in W_.I.values() for e in E]); out.append(("under", pads, "loose"))
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], TT, QQ + W_.list()


def sail(K):
    Y.mode(True); r = np.random.default_rng(1927); T = Things(L, lambda v: v, _q(0.0, 0), OUT); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0))); P = hull(T, r, 0.02, L, Q=Q); P = Y.waterline(Y.waterline(P[:2], WL - 0.4), WL + 0.7) + P[2:]; y = FD + 0.03; w = (0.42, 0.47, 0.52)
    P += [bar((0, y, zd(d)), (0, y, zd(d + 5)), 0.05, 0.3, w, 2) for d in np.arange(12, 258, 10.0) if not any(h[0] - 5 < d < h[1] for h in LIFTS)] + [bar((-12.0, y + 0.05, zd(d)), (12.0, y + 0.05, zd(d)), 0.05, 0.1, C["black"], 4) for d in (184, 192, 200, 208, 216, 224, 232, 240)]
    for i, d in enumerate(np.arange(206, 256, 9.6)): Q.put("sbd" if i % 2 else "tbd", d, 5.6, y, 0.06); Q.put("tbd" if i % 2 else "sbd", d + 4.6, -6.2, y, -0.06)
    for d in (184, 193.4): Q.put("f4f", d, 6.4, y, 0.05); Q.put("f4f", d + 4, -6.4, y, -0.05)
    Q.put("f4f", 40, 3.0, y, 0.1); P += steel_doors(T, C); m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)] + Q.list("fit_"); print("sailing", len(m.f)); return m, fit
