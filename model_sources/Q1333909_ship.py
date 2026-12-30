"""
The aircraft carrier Ark Royal (91): whole (mode(True)) as in the spring of 1941, or as the wreck. Used by Q1333909_hms_ark_royal.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The ship after her published dimensions and photographs of 1938-41: plated up to the flight deck, which runs out far beyond the stern; two closed hangars one over the other, three narrow lifts, openings with
boats along the sides, eight twin 4.5-inch turrets on sponsons. The wreck after what was published of the survey of December 2002 made for the BBC, some 1,000 m deep off Gibraltar: the stern part upright, the bow
part upside down with its last 20 m broken off, and between them a field of debris with the bridge, the funnel and aircraft. How far apart the parts lie, their headings, the breaks and everything inside are
approximate. Drawn anew, not traced. Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from carrierkit import Carrier, aged, slab_funnel, swordfish, strokes
from hullkit import Things, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep, crumple
from warkit import lamp, mount, steel_doors, rifle, dome, P2
from woodkit import Copies
from wreckkit import refine
from yardkit import keep, Fall
from yorktown_class import C_NEW, C_OLD

L, B, WL, HD, H2, FD, TOP = 226.0, 28.9, 8.3, 17.2, 22.7, 28.3, 27.6
D0, D1 = 1.4, 238.6; H0, H1 = 42.0, 200.0
LIFTS = [(56.0, 69.7, -3.8, 3.8), (117.5, 131.2, -1.2, 5.6), (172.0, 185.7, -3.4, 3.4)]
IX, GY, R0, R1, RX = -12.2, 23.0, 14.6, 17.7, 10.6
C_NEW, C_OLD = dict(C_NEW), dict(C_OLD); C_NEW.update(hull=(0.42, 0.45, 0.47), sup=(0.47, 0.5, 0.52), fun=(0.45, 0.48, 0.5), deck=(0.3, 0.31, 0.32), low=(0.36, 0.12, 0.1))
CELLS = [(78.0, 88.0), (91.0, 101.0), (104.0, 114.0), (138.0, 149.0), (152.0, 163.0), (166.0, 176.0)]
UPR = [(74.0, 96.0), (136.0, 166.0)]
GUNS = (48.0, 62.0, 186.0, 200.0)
SPEC = dict(top=lambda d: TOP, bottom=1.6, decks=[(HD, 7, 219), (H2, 8, H0), (H2, H1, 217), (14.4, 8, 218), (11.6, 10, 216), (8.8, 13, 88), (8.8, 178, 212), (6.0, 17, 82), (6.0, 180, 204), (1.6, 22, 200)],
            bulks=[(d, 0.6, TOP, [H2, HD, 14.4, 11.6, 8.8, 6.0, 1.6]) for d in (14, 28, 41, 201, 212)] + [(d, 0.6, HD, [14.4, 11.6, 8.8, 6.0, 1.6]) for d in (55, 69, 83, 182)] + [(d, 0.6, HD, [14.4, 11.6, 1.6]) for d in (97, 111, 125, 139, 153, 168)],
            longs=[(84, 180, 8.4, 1.7, 11.5)], cabins=[(15, 82, 4.2, 14.4), (180, 211, 4.2, 14.4), (28, 82, 4.2, 11.6), (15, 41, 3.6, H2)], mess=[(84, 178, 14.4, 2.0, 9.8), (84, 178, 11.6, 2.0, 12.0), (28, 82, 11.6, 4.6, 11.0), (180, 211, 14.4, 4.6, 11.0), (15, 41, H2, 4.0, 9.0)],
            boilers=[(d, x, 5.0, 5.8, 5.6) for d in (90, 104, 118) for x in (-5.8, 0, 5.8)], turbines=[(d, x, 5.6, 5.0, 9.4) for d, x in ((132, 5.4), (146, 0.0), (160, -5.4))], shafts=[(164, 196, 6.0, 3.0), (152, 200, 0.0, 2.8), (168, 196, -6.0, 3.0)], rounds=[(d, s * 4.2, 6.0, 8, 5, 0.114, 0.8) for d in (50, 62, 190) for s in (-1, 1)])


class Ship(Carrier):
    def guts(self, T, r, sp, a, b, lie=0, seed=100):
        P = super().guts(T, r, SPEC, a, min(b, 218.0), lie, seed); w = [(u, v, p, q) for u, v, p, q in LIFTS]
        P += [self.plating(H0 + 0.2, H1 - 0.2, H2, holes=w, rot=0.05, seed=180, col=C["iron"], x=lambda d: side(d) - 0.05, cell=4.0, fine=1.5, wounds=((150, 4.0, 2.2), (196, -3.0, 1.8)))] + self.beams(H0 + 1, H1 - 1, H2, 3.0, 0.3, x=side, holes=[(u, v, max(abs(p), abs(q))) for u, v, p, q in w], n=3)
        for u, v, p, q in w: P += [refine(box(0.3, H2 - HD, 0.3, C["black"]), 3).T(x, HD, zd(d)) for x in (p, q) for d in (u, v)]
        P += self.hangar(r, HD + 0.02, H2, H0 + 0.3, H1 - 0.3, [(95.0, 6.0), (150.0, 6.0)], seed=200, junk=50) + self.hangar(r, H2 + 0.02, FD - 0.4, H0 + 0.3, H1 - 0.3, [(95.0, 6.0), (150.0, 6.0)], seed=260, wells=w, junk=50)
        for y0, y1 in ((HD, H2), (H2, FD - 0.5)):
            P += [self.sheet(s, H0, H1, y0, y1, [(d, d + 0.95, y0 + 0.1, y0 + 2.1) for d in np.arange(52, 196, 17.0)], side, C["in"], 140 + s + int(y0)) for s in (-1, 1)] + [self.across(d, y0, y1, side(d), [(-3.6, 3.6, y0 + 0.1, y0 + 4.2)], C["in"], 146 + int(y0 + d), d == H0) for d in (H0, H1)]
        for s in (-1, 1): T.put("capstan", 19.0, s * 2.4, HD, 0.0, s=1.2); T.put("bitts", 24.0, s * 5.4, HD, 0.0, s=1.1); P.append(refine(tube([(s * 2.4, HD + 0.6, zd(18.0)), (s * 2.2, HD + 0.16, zd(14.0)), (s * 2.4, HD + 0.16, zd(9.5))], 0.17, C["black"], seg=7), 1.6))
        return P


Y = Ship(L, B, TOP, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.4, 3.6, 8.3, 18, 27.6], [9.0, 6.4, 5.8, 5.2, 2.0, 0.0]), rise=(0.82, 0.97, 8.0), sheer=(0.0, 0.0), ent=(100, 62), entp=(1.05, 0.5), enty=(3.0, 27.0),
         run=(0.62, 2.0, 0.26, 0.56), runy=(4.0, 15.0), bilge=(3.6, 1.6), full=(1.8, 8.0), rows=[0, 1.8, 3.8, 5.8, 7.8, 9.8, 11.9, 14.0, 16.1, 18.2, 20.3, 22.4, 24.6, 27.8], plate=8.0)
_h = Y._half; Y.half = lambda d, y=None: np.maximum(np.asarray(_h(d, y)) * np.sqrt(np.clip(1 - np.clip((np.asarray(d, float) - (L - 13)) / 13, 0, 1) ** 2, 0, 1)), 0.002)
Y.stations = Y.sterns = [L - 0.02 - 13 * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]
C, W, zd, dist = Y.C, Y.W, Y.zd, Y.dist
Y.top = lambda d: TOP
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.4)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.6)[:, None], C["boot"], C["hull"]))
wing = lambda d: W(max(d, 2.0), TOP) + 0.35 if d < 188 else float(np.interp(d, [188, 206, 230, D1], [W(188, TOP) + 0.35, 13.6, 11.6, 9.4]))
side = lambda d: min(W(d, HD) - 0.6, 9.15)
fy = lambda d: FD - 0.8 * float(np.clip((8.0 - d) / 7.0, 0, 1)) ** 2 - 2.0 * float(np.clip((d - 226.0) / 13.0, 0, 1)) ** 2
Y.fit(HD, FD, (D0, D1), wing, wing, side, (H0, H1), LIFTS, fy)
OUT = ("bitts", "anchor", "capstan", "door", "window", "porthole")


def rect(d, y, a, b, u, v, q=0.5):
    cx, cy, hx, hy = (a + b) / 2, (u + v) / 2, (b - a) / 2, (v - u) / 2; px, py = np.abs(d - cx) - hx + q, np.abs(y - cy) - hy + q; return q - np.hypot(np.maximum(px, 0), np.maximum(py, 0)) - np.minimum(np.maximum(px, py), 0)


def holes(p, s):
    d, y = dist(p), p[:, 1]; return np.maximum(np.max([rect(d, y, a, b, R0, R1) for a, b in CELLS] + [rect(d, y, a, b, GY + 0.1, TOP - 0.7) for a, b in UPR], 0), -3.0)


def cut(p, s):
    """Her openings, and to starboard, under the bridge, the hole of the torpedo, 40 m long and 9 high."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.3, 41, 3) - 0.5; H = ((116, 5.6, 20.0, 4.6),) if s < 0 else ((190, 7.2, 3.2, 2.4),); return np.max([holes(p, s)] + [(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.2 * n) * 2.4 for a, b, u, v in H], 0)


near = lambda d, s, y: any(a - 1 < d < b + 1 for a, b in CELLS) and R0 - 1 < y < R1 + 1 or any(a - 1 < d < b + 1 for a, b in UPR) and GY - 1 < y


def bd45():
    """A twin 4.5-inch gun in its round, flat house, trained to +z."""
    s, g = C["sup"], C["grey"]; return keep([refine(lathe([(2.55, 0), (2.6, 0.9), (2.35, 1.45), (1.5, 1.85), (0, 1.95)], s, seg=26), 1.6), refine(box(2.5, 1.0, 1.4, s), 1.4).T(0, 0.45, 1.85)] + [rifle(C, 5.2, 0.057, 0.2, 0.22, seg=10).T(x, 1.05, 1.9) for x in (-0.48, 0.48)] + [box(0.7, 0.34, 0.7, g).T(e * 1.1, 1.7, 0.2) for e in (-1, 1)])


def quad50():
    """Four half-inch machine guns on one pedestal."""
    g, k = C["grey"], C["black"]; return keep([cyl(0.6, 0.55, 0.12, g, seg=12), cyl(0.24, 0.2, 0.95, g, seg=10), refine(box(0.7, 0.75, 0.7, g), 1).T(0, 0.85, -0.1)] + [rifle(C, 1.5, 0.013, 0.055, 0.45, seg=6).T(e * 0.42, 0.95 + 0.2 * i, 0.2 - 0.1 * i) for e in (-1, 1) for i in (0, 1)] + [box(0.9, 0.05, 0.4, k).T(0, 1.65, -0.35)])


def boat(ln=9.5):
    P = [refine(lathe([(0.02, -ln / 2), (0.7, -ln * 0.44), (1.15, -ln * 0.2), (1.2, ln * 0.1), (0.85, ln * 0.36), (0.02, ln / 2)], C["hull"], seg=12, axis="z"), 2.4).S(1, 0.8, 1).T(0, 1.15, 0), refine(box(1.7, 0.5, ln * 0.5, C["sup"]), 2).T(0, 1.6, 0)]; return keep(P + [box(1.9, 0.45, 0.3, C["black"]).T(0, 0, e * ln * 0.27) for e in (-1, 1)])


def pieces(Q):
    m = "metal" if Y.NEW else "steel"; Q.add("bd45", bd45(), m).add("pompom", mount(C, "pompom"), m).add("quad50", quad50(), m).add("boat", boat(), "paint" if Y.NEW else "steel")
    if Y.NEW: Q.add("swordfish", swordfish(torpedo=True), "paint").add("folded", swordfish(fold=True), "paint")
    return Q


SQ, WD = (0.85, 0.8, 1.6, 1.25), (0.5, 0.55, 1.6, 2.7)
LEVELS = [(86.0, 117.0, 2.1, FD, FD + 2.6, WD, WD), (88.0, 114.0, 2.1, FD + 2.6, FD + 5.2, WD, WD), (88.6, 99.0, 2.1, FD + 5.2, FD + 7.8, SQ, SQ), (89.2, 97.0, 2.1, FD + 7.8, FD + 10.2, SQ, SQ)]


def island(T, r, dx=IX):
    """Bridge, funnel, tripod mast with the drum of the homing beacon, directors for the guns, life rafts."""
    g, s = C["grey"], C["sup"]; P, I = Y.tower(T, LEVELS, dx, 60, r=r, wings=0.9); new = Y.NEW; d = 98.4; top = FD + (23.5 if new else 19.0)
    P += slab_funnel(Y, 106.4, dx, FD + 5.2, 9.8, 2.1, 9.6, 80, rake=0.0, cap=1.0 if new else None, uptakes=2) + Y.mast(d, FD + 5.2, top, 0.36, x=dx, rungs=new, seg=10) + [refine(tube([(dx + e * 1.8, FD + 5.2, zd(d + 3.0)), (dx + e * 0.2, FD + 16.0, zd(d + 0.3))], 0.22, s, seg=7), 3) for e in (-1, 1)]
    P += [refine(cyl(1.5, 1.4, 1.2, s, seg=14), 1.6).T(dx, FD + 16.0, zd(d)), refine(box(8.0, 0.14, 0.14, s), 2).T(dx, FD + 18.4, zd(d))] + ([refine(cyl(1.25, 1.25, 2.3, g, seg=18), 1.6).T(dx, top, zd(d)), cyl(1.5, 1.5, 0.12, g, seg=18).T(dx, top - 0.05, zd(d))] if new else [])
    for u, y in ((90.8, FD + 10.2), (112.6, FD + 5.2)): P += [refine(cyl(1.15, 1.0, 1.5, s, seg=14), 1.6).T(dx, y, zd(u)), dome(C, 1.4).T(dx, y + 1.45, zd(u))]
    P += [lamp(C, 0.5).T(dx + e * 1.6, FD + 7.82, zd(98.2)) for e in (-1, 1)]
    for i in range(9): u = 90.0 + 2.6 * i; P.append(refine(tube([(dx - 2.25, FD + 3.5 + 0.95 * math.sin(a), zd(u) + 1.1 * math.cos(a)) for a in np.linspace(0, 2 * math.pi, 11)], 0.17, C["bag"], seg=6), 1.6))
    return P, I


def counter():
    """The shell that carries the flight deck out over the stern."""
    a, y0 = 196.0, 20.6; bot, tp = [], []; m = lambda t: 1 - (1 - t) ** 1.8
    for u in np.linspace(0, 1, 15): d0, d1 = a + (L - 0.03 - a) * m(u), a + (D1 - 0.3 - a) * u; bot.append((W(d0, y0), y0, zd(d0))); tp.append((wing(d1) - 0.1, fy(d1) - 0.32, zd(d1)))
    for u in np.linspace(0, 1, 6)[1:]: bot.append((bot[14][0] * (1 - u), y0, zd(L) - 0.02)); tp.append((tp[14][0] * (1 - u), fy(D1) - 0.32, zd(D1 - 0.3)))
    Bt = bot + [(-x, y, z) for x, y, z in bot[-2::-1]]; Tp = tp + [(-x, y, z) for x, y, z in tp[-2::-1]]; n = len(Bt); v, K = [], 5
    for j in range(K): t = j / (K - 1); e = t ** 1.35; v += [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * e ** 0.8, p[2] + (q[2] - p[2]) * t) for p, q in zip(Bt, Tp)]
    f = [w for j in range(K - 1) for i in range(n - 1) for k in [j * n + i] for w in ((k, k + n, k + 1), (k + 1, k + n, k + n + 1))]; m_ = Mesh(v, f, C["hull"]); return [Y.Z(m_, 0.05, 97, cell=3.4)]


def hull(T, r, a, b, cut=None, Q=None, wounds=(), pits=(), tops=True):
    new = Y.NEW; P = Y.hull(a, min(b, L - 0.02), 0.045, 21, cut=cut or holes, cell=3.8); k, s_, g = C["iron"], C["sup"], C["grey"]; P += [Y.transom(12)] + counter() + Y.flight(wounds, 31, pits, shut=new)
    for s in (-1, 1):
        P += [Y.sheet(s, 76.6, 177.6, R0 - 0.1, HD + 0.7, [] if new else [(d, d + 0.95, R0, R0 + 2.0) for d in (81.0, 95.0, 108.0, 142.0, 156.0, 170.0)], RX, C["hull"], 40 + s)]
        for i, (u, v) in enumerate(CELLS):
            fl = Y.sheet_floor(s, u - 0.5, v + 0.5, R0 - 0.02, RX - 0.1, lambda d: W(d, R0) - 0.03, k, 300 + i); P += [fl, Mesh(fl.v - [0, 0.1, 0], fl.f[:, ::-1], k)] + [refine(box(W(d, 17) - RX, R1 - R0 + 0.5, 0.12, C["hull"]), 2.4).T(s * (W(d, 17) + RX) / 2, R0 - 0.1, zd(d)) for d in (u - 0.4, v + 0.4)]
            P += Y.rail([(s * (W(d, R0) - 0.15), R0, zd(d)) for d in np.linspace(u + 0.3, v - 0.3, 4)], 60 + i * 3 + s, 0.4, post=2.4)
            if new and i % 2: Q.put("boat", (u + v) / 2, s * (RX + 1.8), R0, 0.0)
        for i, (u, v) in enumerate(UPR):
            fl = Y.sheet_floor(s, u - 0.5, v + 0.5, GY, 9.9, lambda d: W(d, GY) - 0.03, k, 320 + i); P += [fl, Mesh(fl.v - [0, 0.1, 0], fl.f[:, ::-1], k), Y.sheet(s, u - 0.4, v + 0.4, GY, FD - 0.5, [] if new else [(u + 5, u + 6, GY + 0.05, GY + 2.05), (v - 6, v - 5, GY + 0.05, GY + 2.05)], 9.95, C["hull"], 90 + i + s)] + [refine(box(W(d, 25) - 9.9, TOP - GY, 0.12, C["hull"]), 2.4).T(s * (W(d, 25) + 9.9) / 2, GY, zd(d)) for d in (u - 0.4, v + 0.4)]
            P += Y.rail([(s * (W(d, GY) - 0.15), GY, zd(d)) for d in np.linspace(u + 0.3, v - 0.3, 6)], 66 + i * 3 + s, 0.4, post=2.4)
            if new: [Q.put("boat", d, s * 12.2, GY, 0.0) for d in np.arange(u + 5.6, v - 4, 11.0)]
        for i, d in enumerate(GUNS):
            y = FD - 3.0; x = W(d, y) + (2.3 if d < 100 else 2.0); P += Y.tub(d, s, x, y, 3.0, W(d, y) - 0.2, shield=0.0) + [refine(cyl(0.35, 2.6, 5.4, C["hull"], seg=18), 2).S(1, 1, 1.0).T(s * (x - 0.6), y - 5.6, zd(d))]; Q.put("bd45", d, s * x, y + 0.03, s * P2 if new else s * P2 + r.normal(0, 0.35))
        for u, v in ((22, 42), (68, 74), (168, 180)): P += Y.gallery(s, u, v, wing, FD - 1.35, 1.5, shield=0.9, foot=lambda d: W(d, TOP - 2)); Q.put("quad50", (u + v) / 2, s * (wing((u + v) / 2) + 0.75), FD - 1.33, s * P2)
        T.put("anchor", 11.0, s * (W(11.0, 16.0) + 0.3), 14.6, 0.0, s=1.6)
        for y, p, q, e in ((20.4, 12, 214, 4.6), (12.9, 14, 212, 4.4), (16.0, 12, 74, 4.4), (16.0, 180, 212, 4.4), (10.4, 18, 206, 5.0)): Y.row(T, p, q, y, e, sc=0.95, s=(s,), skip=lambda d, s_: near(d, s_, y))
    for d, s, yaw in ((102.0, 1, P2), (112.0, 1, P2)): x = wing(d) + 1.7; P += Y.tub(d, s, x, FD - 1.7, 2.2, W(d, FD - 3) - 0.2, shield=0.9); Q.put("pompom", d, s * x, FD - 1.66, s * yaw)
    P += Y.bilge_keels(72, 156) + Y.twin(203.0, 6.4, 3.0, 2.3, 3) + [m for m in Y.twin(208.0, 0.0, 2.7, 2.3, 3, sides=(1,))[:3]] + Y.rudder(216.0, 1.4, 8.4, 5.2, t=0.42) + name()
    U, In = [], []
    if tops:
        U, In = island(T, r)
        for d in (81.0, 122.0): U += [refine(cyl(2.5, 2.5, 1.2, s_, seg=20), 2).T(IX, FD, zd(d))]; Q.put("pompom", d, IX, FD + 1.22, 0.0 if d < 100 else math.pi)
    global INNER; INNER = In; return P + U


INNER = []


def name():
    """Her name on both quarters, in letters of plate."""
    P = []; y, h = 13.0, 0.8; w = 0.92 * h; t = "ARK ROYAL"
    for s in (1, -1):
        for i, c in enumerate(t):
            if c == " ": continue
            d = 206.0 + i * w if s < 0 else 206.0 + (len(t) - 1 - i) * w; d2 = d + (0.6 * w if s < 0 else -0.6 * w); a, b = (np.array([s * (W(q, y) + 0.05), y, zd(q)]) for q in (d, d2)); e = (b - a) / np.linalg.norm(b - a); P += strokes(c, tuple(a), tuple(e), (0, 1, 0), h, C["white"], 0.12, 0.1)
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
TIP, BR0, BR1 = 20.0, 108.0, 116.0


class Sag(Fall):
    def bend(self, o, d, v):
        """The decks give way towards the break; the overhang aft droops."""
        u = np.clip((o[:, 1] - HD) / (FD - HD), 0, 1.1); f = 3.0 * sstep(140, BR1, d) * sstep(60, 90, d) + 2.6 * sstep(222, 239, d) + 0.8 * (fbm(o * [0.5, 0, 1], 0.09, 7, 2) - 0.5); w = v.copy(); w[:, 1] -= f * u ** 1.5; return w


AFTL = Sag(L, math.radians(4.5), 0.0, 172.0, 300, trim=-0.012, warp=0.14); FORL = Fall(L, math.pi - 0.1, 0.42, 64.0, 310, trim=0.02, warp=0.16); TIPL = Fall(L, math.pi + 0.32, -0.8, 10.0, 320, warp=0.12)
FORL.to = (26.0, 165.0); TIPL.to = (-34.0, 178.0)


def wreck():
    global near
    Y.mode(False); r = np.random.default_rng(1938); near0 = near; near = lambda d, s, y: near0(d, s, y) or bool(cut(np.array([[s * W(d, y), y, zd(d)]]), s).max() > -1.2); out, TT, QQ = [], [], []
    WN = ((38, 4.0, 2.0), (92, 3.0, 3.0), (128, -6.0, 3.0), (160, 5.0, 2.6), (206, -4.0, 2.2)); ID = np.eye(3)
    for n, lay, a, b, en, lie, sink in (("hull", AFTL, BR1, D1, [(BR1, -1)], 0, 3.0), ("fore_section", FORL, TIP + 2, BR0, [(TIP + 2, -1), (BR0, 1)], 1, 1.6), ("bow_section", TIPL, 0.0, TIP, [(TIP, 1)], 1, 1.4)):
        lay.on = 1; T = Things(L, lay, lay.turn, OUT); Q = pieces(Copies(L, lay, lay.turn)); h, i = Y.section(T, r, hull, dict(slim=0.05, web=54), a, min(b, L), lie, cut, en, Q=Q, wounds=WN, pits=(1,), tops=False)
        for K in (Q.I, T.I):
            for k in K: K[k] = [e for e in K[k] if a + 1.4 < L / 2 - e[2] < b - 1.4]
        Y.seated(Q, [h, i]); lay.rest(h.v if lie else h.v[h.v[:, 1] < 7], sink, 0.6 if lie else 1.0); h.v, i.v = lay(h.v), lay(i.v); out += [(n, h), (n.split("_")[0] + "_inside", i)]; TT.append(T); QQ += [(f"{e[0]}_{n[:3]}", *e[1:]) for e in Q.list()]; print(n, "lift", round(float(lay.lift), 2), lay.to)
    t = Things(L, lambda v: v, _q(0.0, 0)); b, i = island(t, r, 0.0); b = keep(b + i); b.v -= [0, FD, zd(101.0)]; crumple(b, 0.5, 0.2, 77); b.R(0, 0.5, 0).R(0, 0, 1.32).R(0, 0.5, 0); b.T(-18, -np.percentile(b.v[:, 1], 1.2) - 1.0, 74); out.append(("island_section", b))
    g = keep(Y.scraps(r, 46, -10, 175, (8, 26), 700, 0.35, (1.4, 6.0), ("hull", "deck", "sup"), 0.8) + Y.scraps(r, 30, 60, 170, (30, 8), 740, 0.35, (1.2, 5.0), ("sup", "hull", "grey"), 0.8)); lift = keep(Y.flight((), 5)[:0] + [refine(box(6.8, 0.35, 13.7, C["deck"]), 2.4), refine(box(0.3, 0.6, 13, C["iron"]), 2.4).T(-2, -0.6, 0), refine(box(0.3, 0.6, 13, C["iron"]), 2.4).T(2, -0.6, 0)]); crumple(lift, 0.3, 0.2, 5); lift.R(0.1, 0.7, 0.06).T(22, 0.5, 58)
    out += [("lift", lift, "loose"), ("debris_field", g, "loose")]
    S = Copies(L, lambda v: v, _q(0.0, 0)); up, lo = (0.3, 0.33, 0.3), (0.5, 0.52, 0.5); K = [("sw_a", False, ()), ("sw_b", True, ()), ("sw_c", False, ("cloth",)), ("sw_d", False, ("stbd", "engine"))]
    for n, fo, lost in K: m = swordfish(up, lo, fold=fo, lost=lost); crumple(m, 0.07, 0.5, 3 + len(n) + len(lost)); S.add(n, aged(refine(m, 0.9), 3 + len(lost) + fo, 0.95), "artefact")
    for n, x, z, yaw, rx, rz in (("sw_a", 34, 24, 0.8, 0.12, 0.05), ("sw_c", -44, 40, 2.4, 0.1, -0.06), ("sw_b", 12, 40, 4.0, 0.12, 0.1), ("sw_d", 40, 92, 5.4, 0.1, 0.18), ("sw_c", -42, 104, 1.0, 0.16, 0.05), ("sw_b", 6, 108, 3.1, 0.1, -0.12), ("sw_a", -52, 8, 5.0, 0.3, 0.1)): S.put(n, L / 2 - z, x, -0.35, yaw, rx, rz)
    pads = keep([box(2.6, 0.1, 2.6, C["iron"]).T(e[0], -0.6, e[2]) for E in S.I.values() for e in E]); out.append(("under", pads, "loose"))
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], TT, QQ + S.list()


# ── In the spring of 1941 ────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1938); T = Things(L, lambda v: v, _q(0.0, 0), OUT); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0))); P = hull(T, r, 0.02, L, Q=Q); P = Y.waterline(Y.waterline(P[:2], WL - 0.4), WL + 0.6) + P[2:]; y = FD + 0.03
    P += [bar((0, y, zd(d)), (0, y, zd(d + 6)), 0.05, 0.4, C["white"], 2) for d in np.arange(14, 222, 12.0) if not any(h[0] - 6 < d < h[1] for h in LIFTS)] + [bar((-11.0, y + 0.05, zd(d)), (11.0, y + 0.05, zd(d)), 0.05, 0.1, C["black"], 4) for d in (190, 196, 202, 208, 214)]
    for i, d in enumerate((136.0, 150.0, 164.0)): Q.put("swordfish", d, (5.0, -5.0)[i % 2] * 0.6, y, 0.06 * (1 - 2 * (i % 2)))
    for i, d in enumerate((196.0, 208.5, 221.0)): Q.put("folded", d, 6.6, y, 0.04); Q.put("folded", d + 2, 0.0, y, -0.03); Q.put("folded", d, -6.6, y, 0.0)
    Q.put("swordfish", 30, 0.0, y, 0.0); P += steel_doors(T, C); m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)] + Q.list("fit_"); print("sailing", len(m.f)); return m, fit
