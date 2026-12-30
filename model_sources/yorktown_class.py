"""
The aircraft carriers of the Yorktown class, by code: whole (mode(True)) as in 1942, or as wrecks. Used by Q311245_ship.py (Yorktown) and Q838125_ship.py (Hornet).
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The plan follows the published dimensions and photographs of 1937-1942, not drawings: the flight deck on its girders over an open forecastle, the hangar with its
openings, three lifts on the centreline, the island to starboard with its flat funnel, the pairs of 5-inch guns at the four corners, the light guns along the edge.
Everything inside, and the exact places of the lesser fittings, are a reconstruction.
Ship coordinates as in tools/hullkit.py: d from the bow, x (+ = port), y over the keel.
"""
import math

import numpy as np

from carrierkit import Carrier, aged, gun, warbird, slab_funnel, plate, star
from hullkit import bar
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep
from warkit import crane, lamp, rangefinder, mount, P2, DARK
from wreckkit import refine
from yardkit import keep, lattice

L, B, WL, HD, FD, GD = 251.4, 25.6, 7.9, 16.4, 24.3, 21.6               # waterline, hangar deck, flight deck, the gun galleries
D0, D1, H0, H1 = 5.0, 249.6, 40.0, 208.0                                # the ends of the flight deck; the ends of the hangar
LIFTS = [(52.0, 66.6, -6.7, 6.7), (118.0, 132.6, -6.7, 6.7), (182.0, 196.6, -6.7, 6.7)]
IX = -14.7                                                              # the middle line of the island
C_NEW = dict(hull=(0.2, 0.27, 0.36), low=(0.33, 0.12, 0.1), boot=(0.09, 0.09, 0.1), deck=(0.2, 0.25, 0.31), iron=(0.3, 0.36, 0.42), sup=(0.36, 0.42, 0.48), black=(0.09, 0.1, 0.11), grey=(0.33, 0.38, 0.43), wood=(0.42, 0.32, 0.2), fun=(0.36, 0.42, 0.48), brass=(0.62, 0.48, 0.2),
             bag=(0.2, 0.2, 0.2), glass=(0.1, 0.12, 0.14), shell=(0.5, 0.45, 0.25), white=(0.8, 0.82, 0.82), patch=(0.4, 0.46, 0.52))
C_NEW["in"] = (0.75, 0.76, 0.7); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.42, 0.41, 0.38), low=(0.42, 0.32, 0.26), boot=(0.29, 0.26, 0.23), deck=(0.42, 0.36, 0.29), iron=(0.42, 0.37, 0.31), sup=(0.5, 0.49, 0.44), black=(0.31, 0.27, 0.22), grey=(0.43, 0.41, 0.36), wood=(0.38, 0.3, 0.21), fun=(0.47, 0.46, 0.41), brass=(0.5, 0.42, 0.24),
             bag=(0.3, 0.27, 0.22), glass=(0.16, 0.17, 0.17), shell=(0.44, 0.38, 0.24), white=(0.6, 0.6, 0.54), patch=(0.45, 0.44, 0.4))
C_OLD["in"] = (0.56, 0.55, 0.47); C_OLD["buff"] = C_OLD["sup"]
CFG = dict(hornet=False)


class Ship(Carrier):
    def guts(self, T, r, sp, a, b, lie=0, seed=100): return self.lose(super().guts(T, r, SPEC, a, min(b, 240.0), lie, seed) + self.hangar(r, HD, FD - 0.4, H0 + 0.3, H1 - 0.3, FIRES, BAYS, galleries=GD, wells=[], junk=80) + fo_csle(T, r))


Y = Ship(L, B, HD, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.2, 3, 7.9, 16.4, 20], [15.0, 11.0, 9.4, 7.0, 0.2, 0.0]), rise=(0.80, 0.965, 7.2), sheer=(0.0, 0.0), ent=(98, 62), entp=(1.12, 0.72), enty=(2.5, 16.4),
         run=(0.6, 2.0, 0.34, 0.42), runy=(4.0, 10.5), bilge=(3.6, 1.5), full=(1.8, 8.0), rows=[0, 1.6, 3.4, 5.2, 7.0, 8.6, 10.2, 11.8, 13.4, 15.0, 16.8], plate=7.6)
_h = Y._half; Y.half = lambda d, y=None: np.maximum(np.asarray(_h(d, y)) * np.sqrt(np.clip(1 - np.clip((np.asarray(d, float) - (L - 13)) / 13, 0, 1) ** 2, 0, 1)), 0.002)
Y.stations = Y.sterns = [L - 0.02 - 13 * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]
C, W, zd, dist, Z = Y.C, Y.W, Y.zd, Y.dist, Y.Z
UP = lambda d: HD
Y.top = lambda d: HD + 0.05


def livery(d, y):
    y = np.asarray(y); d = np.asarray(d); n = fbm(np.stack([d * 0.9, y * 1.6, 0 * d], 1), 0.075, 88, 2); up = np.where((n > 0.5)[:, None], C["patch"], C["hull"]) if CFG["hornet"] else np.tile(np.asarray(C["hull"], float), (len(y), 1))
    return np.where((y < WL - 0.4)[:, None], C["low"], np.where((y < WL + 0.6)[:, None], C["boot"], up))


Y.livery = livery
port = lambda d: float(np.interp(d, [5, 6, 30, 236, 249.6], [11.4, 12.0, 13.1, 13.1, 12.0]))
stbd = lambda d: float(np.interp(d, [5, 6, 30, 86, 89, 150, 153, 236, 249.6], [11.4, 12.0, 13.1, 13.1, 17.5, 17.5, 13.1, 13.1, 12.0]))
fy = lambda d: FD - 1.5 * float(np.clip((D0 + 5.0 - d) / 5.0, 0, 1)) ** 2 - 1.7 * float(np.clip((d - D1 + 5.5) / 5.5, 0, 1)) ** 2
side = lambda d: min(W(d, HD) - 0.1, 12.2)
BAYS = {1: [(45, 54), (60, 72), (84, 98), (106, 118), (136, 150), (160, 172), (180, 192), (198, 205)], -1: [(45, 54), (60, 72), (78, 90), (152, 164), (172, 184), (194, 204)]}
FIRES = [(77.0, 7.4), (145.0, 7.4)]
Y.fit(HD, FD, (D0, D1), port, stbd, side, (H0, H1), LIFTS, fy, GD)
SPEC = dict(top=lambda d: HD, bottom=1.5, decks=[(13.6, 8, 240), (10.8, 10, 236), (8.0, 16, 84), (8.0, 188, 230), (1.5, 24, 224)], bulks=[(d, 0.6, HD, [13.6, 10.8, 8.0, 1.5]) for d in (18, 34, 50, 66, 82, 190, 206, 222)] + [(d, 0.6, HD, [13.6, 10.8, 1.5]) for d in (98, 114, 130, 146, 160, 176)],
            longs=[(84, 176, 8.4, 1.6, 10.7)], cabins=[(18, 82, 4.2, 13.6), (178, 232, 4.2, 13.6), (30, 82, 4.0, 10.8)], mess=[(84, 176, 13.6, 2.0, 11.5), (18, 82, 13.6, 4.6, 11.5), (178, 230, 13.6, 4.6, 11.0), (30, 82, 10.8, 4.4, 10.5), (84, 176, 10.8, 2.0, 11.0)],
            boilers=[(d, x, 4.8, 5.6, 5.8) for d in (91, 106, 122) for x in (-5.6, 0, 5.6)], turbines=[(138, x, 5.4, 5.2, 9.6) for x in (-4.2, 4.2)] + [(153, x, 5.4, 5.2, 9.6) for x in (-4.2, 4.2)], shafts=[(159, 214, 3.8, 3.0), (159, 214, -3.8, 3.0)], rounds=[(d, s * 4.2, 8.0, 8, 5, 0.13, 0.9) for d in (42, 58, 198) for s in (-1, 1)])
FIVE = [(29.0, 1), (37.0, 1), (29.0, -1), (37.0, -1), (214.0, 1), (222.0, 1), (214.0, -1), (222.0, -1)]
PET = {1: [(47, 63, 4), (96, 116, 5), (136, 152, 4), (164, 184, 5)], -1: [(47, 63, 4), (68, 84, 4), (160, 180, 5)]}
PETY = FD - 1.25


def pieces(Q):
    """What repeats: guns, aeroplanes."""
    m = "metal" if Y.NEW else "steel"; Q.add("five", gun(C, "us538"), m).add("quad", gun(C, "q11"), m).add("oerlikon", gun(C, "o20"), m)
    up, lo = ((0.27, 0.36, 0.44), (0.62, 0.65, 0.66)) if Y.NEW else ((0.4, 0.44, 0.44), (0.52, 0.53, 0.5))
    for k, f in (("sbd", 0), ("tbd", 1), ("f4f", int(CFG["hornet"]))): m = warbird(k, up, lo, fold=bool(f), mark="us"); Q.add(k, m if Y.NEW else aged(refine(m, 0.9), 3 + len(Q.M if hasattr(Q, "M") else k), 0.9), "paint" if Y.NEW else "steel")
    return Q


def prism(sec, a, b, col, cell=3.0):
    """A section [(x, y)] drawn out along the ship from a to b."""
    n = len(sec); v = [(x, y, zd(d)) for d in (a, b) for x, y in sec]; f = [t for i in range(n) for j in [(i + 1) % n] for t in ((i, j, n + i), (j, n + j, n + i))] + [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)]
    m = Mesh(v, f, col); q = m.v[m.f]; bad = (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * (q.mean(1) - m.v.mean(0))).sum(1) < 0; m.f[bad] = m.f[bad][:, ::-1]; return refine(m, cell)


def fo_csle(T, r):
    """The open forecastle and the fantail under the ends of the flight deck: capstans, cables, bitts."""
    P = []; k = C["black"]
    for s in (-1, 1):
        T.put("capstan", 19.0, s * 2.4, HD, 0.0, s=1.2); T.put("bitts", 25.0, s * 7.2, HD, 0.0); T.put("bitts", 14.0, s * (W(14, HD) - 1.3), HD, 0.0); T.put("bitts", 236.0, s * (W(236, HD) - 1.4), HD, 0.0); T.put("bitts", 226.0, s * (W(226, HD) - 1.4), HD, 0.0)
        P.append(refine(tube([(s * 2.4, HD + 0.5, zd(18.0)), (s * 2.2, HD + 0.14, zd(14.0)), (s * 2.3, HD + 0.14, zd(9.0))], 0.16, k, seg=7), 1.6))
    T.put("winch", 230.0, 0.0, HD, 0.0); return P


def island(T, Q, r):
    """Island, funnel, tripod, directors, crane."""
    new, H = Y.NEW, CFG["hornet"]; g, s, k = C["grey"], C["sup"], C["black"]; w, sq = (0.5, 0.55, 1.6, 2.7), (0.85, 0.8, 1.6, 1.25); y1, y2, y3, y4 = FD + 2.7, FD + 5.3, FD + 7.9, FD + 10.4
    P, I = Y.tower(T, [(92.6, 146.0, 2.5, FD, y1, w, w), (95.0, 142.0, 2.3, y1, y2, w, sq), (96.4, 109.6, 2.3, y2, y3, sq, sq), (97.6, 107.0, 2.0, y3, y4, sq, sq)], IX, 60, r=r, inside=True)
    P += slab_funnel(Y, 121.6, IX, y2, 11.2, 2.15, 21.0, 80, rake=0.8, cap=1.4)
    P += [refine(box(4.4, 2.5, 7.6, s), 2.2).T(IX, y2, zd(138.0)), rangefinder(C, 1.6, 2.2, 2.3, 0.3).T(IX, y4 + 0.05, zd(99.6)), rangefinder(C, 1.5, 2.1, 2.3, 0.3).T(IX, y2 + 2.45, zd(138.6))] + [lamp(C, 0.42).T(IX + e * 2.4, y3 + 0.05, zd(108.2)) for e in (-1, 1)]
    top = FD + (33.0 if new else 19.0); m0 = 104.8
    P += Y.mast(m0, y4 - 0.1, top, 0.5, x=IX, tree=(12.6, 3.0) if new else None, rungs=new, seg=10) + [refine(tube([(IX + e * 1.9, y3, zd(m0 + 5.6)), (IX + e * 0.25, FD + 21.6 if new else FD + 17.5, zd(m0 + 0.4))], 0.26, s, seg=8), 3) for e in (-1, 1)]
    P += [refine(cyl(2.0, 2.0, 0.18, g, seg=16), 1.8).T(IX, FD + 15.6, zd(m0))] + Y.rail([(IX + 1.9 * math.cos(a), FD + 15.78, zd(m0) + 1.9 * math.sin(a)) for a in np.linspace(0, 6.28, 9)], 75, 0.3, post=2.0)
    if new:                                                                         # the "bedspring" of the CXAM, or the smaller SC, and the yards
        a, h = (4.4, 4.4) if not H else (4.2, 2.2); y = FD + 27.0; f = [box(a, 0.07, 0.07, k).T(0, h * i / 6, 0.45) for i in range(7)] + [box(0.07, h, 0.07, k).T(a * (i / 8 - 0.5), 0, 0.45) for i in range(9)] + [box(0.3, h, 0.3, g).T(0, 0, 0.12)]
        P += [keep(f).R(0, 0.5, 0).T(IX, y, zd(m0)), refine(cyl(1.3, 1.3, 0.14, g, seg=14), 1.6).T(IX, FD + 25.6, zd(m0)), box(6.4, 0.14, 0.14, s).T(IX, FD + 22.6, zd(m0)), tube([(IX, top - 0.1, zd(m0)), (IX, top + 3.0, zd(m0))], 0.06, g, seg=5)] + [tube([(IX + e * 3.0, FD + 22.6, zd(m0)), (IX + e * 2.2, y3 + 1.0, zd(m0 + 3))], 0.025, k, seg=3) for e in (-1, -0.6, 0.6, 1)]
    for d, y, a in ((88.4, FD, 0), (93.4, y1, 0), (144.0, y1, math.pi), (149.0, FD, math.pi)):                  # the quadruple 1.1-inch, two ahead of the island and two abaft
        Q.put("quad", d, IX, y + 0.06, a + (0 if new else r.normal(0, 0.8))); t = np.linspace(0, 2 * math.pi, 17); R = 2.1; v = [(IX + R * math.sin(q), y + h, zd(d) + R * math.cos(q)) for q in t for h in (-0.02, 1.2)]
        f = np.array([w_ for i in range(16) for c in [2 * i] for w_ in ((c, c + 2, c + 1), (c + 1, c + 2, c + 3))]); m = Mesh(v, f, s); P += [m, Mesh(m.v * [1, 1, 1] - [0, 0, 0], f[:, ::-1], s)]
    P += [prism([(-11.9, HD - 3.0), (-17.3, FD - 4.2), (-17.3, FD - 0.5), (-11.9, FD - 0.5)], 90.0, 149.0, C["hull"], 4.0)]                  # the sponson that carries it all, with the uptakes within
    P.append((crane(C, 7.6, 15.0, 0.05 if new else -0.28, 0.75).R(0, math.pi - (0 if new else 0.35), 0)).T(IX - 0.4, FD, zd(154.0)))
    P += [refine(box(4.0, 0.3, 6.0, C["iron"]), 2).T(IX + 0.4, FD - 0.35, zd(154.0)), bar((-12.0, FD - 4.6, zd(154.0)), (IX - 1.0, FD - 0.4, zd(154.0)), 0.5, 0.5, C["iron"], 3)]
    return P, I


def hull(T, r, a, b, cut=None, Q=None, wounds=(), pits=()):
    new = Y.NEW; P = Y.hull(a, min(b, L - 0.02), 0.045, 21, cut=cut, cell=3.8); k = C["iron"]; P.append(Y.transom(12))
    P.append(Y.plating(1.2, L - 1.0, UP, rot=0.03, seed=33, col=C["iron"], wounds=() if new else wounds[:2])); P += [] if new else Y.beams(6, L - 4, UP, 3.0, 0.32, n=3)
    U = Y.flight(wounds, 31, pits, shut=new) + Y.brackets(24, 246, 6.0)
    U += Y.posts([13.0, 20.0, 28.0, 36.0], lambda d: [min(W(d, HD) - 0.8, 10.6)], HD) + Y.posts([212.0, 220.0, 228.0, 236.0, 243.0], lambda d: [min(W(d, HD) - 0.8, 10.6)], HD)
    for s in (-1, 1):
        H = [(p, q, HD + 0.3, GD - 0.35) for p, q in BAYS[s]]; D = [(d, d + 0.95, HD + 0.1, HD + 2.1) for d in ((57.0, 102.0, 132.0, 176.0) if s > 0 else (57.0, 74.0, 98.0, 146.0, 168.0))]
        if s < 0: D += []
        U.append(Y.sheet(s, H0, H1, HD, FD - 0.5, H + ([] if new else D), side, C["hull"], 40 + s)); U += Y.rail(Y.edge(1.6, H0 - 0.6, UP, s, 0.15, n=9), 70 + s, 0.35, post=2.2) + Y.rail(Y.edge(H1 + 0.6, L - 2.2, UP, s, 0.15, n=10), 74 + s, 0.35, post=2.2)
        for u, v in ((22.5, 43.0), (207.5, 228.5)):                                 # the corners: two 5-inch guns abreast on one gallery
            x = lambda d: min(W(d, HD) - 0.3, 11.4); U += Y.gallery(s, u, v, x, GD - 1.0, 5.2, shield=1.0, foot=lambda d: W(d, HD - 2.6)) + [refine(plate([(s * (W(d, HD - 3) - 0.1), HD - 3, zd(d)), (s * (x(d) + 4.9), GD - 1.15, zd(d)), (s * (x(d) - 0.1), GD - 1.15, zd(d))], 0.12, C["hull"]), 2.6) for d in np.linspace(u + 0.4, v - 0.4, 5)]
        w = 2.3
        for u, v, n in PET[s]:
            U += Y.gallery(s, u, v, Y.wide[s], PETY, w, shield=1.15, petals=n, foot=side)
            for d, x in Y.petal(u, v, n, Y.wide[s], w): Q.put("oerlikon", d, s * (x + 0.1), PETY + 0.05, s * (P2 if new else P2 + r.normal(0, 0.7)))
        cat = ((66, 94), (118, 134), (154, 162), (186, 206)) if s > 0 else ((182, 206), (44, 46.5))
        for u, v in cat: U += Y.gallery(s, u, v, Y.wide[s], FD - 1.35, 1.25, shield=0, foot=side)
        T.put("anchor", 11.0, s * (W(11.0, 12.6) + 0.3), 11.2, 0.0, s=1.4)
        for y, p, q, e in ((14.9, 16, 238, 4.6), (12.1, 20, 232, 5.2)): Y.row(T, p, q, y, e, sc=0.95, s=(s,), skip=lambda d, s_: near(d, s_) or (y > 14 and (21 < d < 44.5 or 206 < d < 230)))
    U += Y.shutters(BAYS, HD, GD - 0.3, side, down=(lambda p: 0.55 if int(p) % 3 == 0 else 0.0) if new else (lambda p: {106: 0.45, -172: 0.6, 160: 0.35}.get(int(p), 0.0)))
    for d, s in FIVE: Q.put("five", d, s * (min(W(d, HD) - 0.3, 11.4) + 2.9), GD - 0.95, s * (P2 - (0.5 if d < 100 else -0.5)) if new else s * P2 + r.normal(0, 0.5))
    if CFG["hornet"]: Q.put("quad", 7.4, 0, HD + 0.05, 0.0)
    fr = [(-6.0, -1.2, HD + 0.2, HD + 3.6), (1.2, 6.0, HD + 0.2, HD + 3.6), (-side(H0) + 1, -side(H0) + 1.95, HD + 0.1, HD + 2.1), (side(H0) - 1.95, side(H0) - 1, HD + 0.1, HD + 2.1)]; U += [Y.across(H0, HD, FD - 0.5, side(H0), fr, C["hull"], 46), Y.across(H1, HD, FD - 0.5, side(H1), [(-4.6, 4.6, HD + 0.1, HD + 4.8), (-9.6, -8.6, HD + 0.1, HD + 2.1), (8.6, 9.6, HD + 0.1, HD + 2.1)], C["hull"], 47, False)]
    P += Y.bilge_keels(80, 168) + Y.twin(228.0, 4.2, 3.0, 2.2, 3) + Y.twin(212.0, 8.0, 2.8, 2.2, 3) + Y.rudder(238.0, 1.2, 7.8, 5.2, t=0.4)
    IS, In = island(T, Q, r); P = P + Y.lose(U + IS)
    global INNER; INNER = Y.lose(In); return P


INNER = []
near = lambda d, s: False


def woody():
    """The car seen in the hangar of the Yorktown in 2025: a wood-sided 1940-41 Ford, what is left of its shape."""
    c, w, k, g = (0.42, 0.42, 0.4), (0.42, 0.33, 0.22), (0.16, 0.15, 0.14), (0.2, 0.22, 0.22); P = [refine(box(1.55, 0.55, 4.7, c), 1.2).T(0, 0.45, 0), refine(lathe([(0.0, 0.75), (0.35, 0.7), (0.52, 0.3), (0.56, -0.9), (0.0, -0.9)], c, seg=12, axis="z"), 1).S(1.1, 0.8, 1).T(0, 1.0, 1.55), refine(box(1.5, 0.1, 3.0, w), 1).T(0, 1.78, -0.75)]
    P += [refine(box(0.06, 0.45, 2.9, w), 1).T(e * 0.76, 0.98, -0.75) for e in (-1, 1)] + [box(0.07, 0.42, 0.09, w).T(e * 0.74, 1.4, z) for e in (-1, 1) for z in (0.68, -0.2, -1.1, -2.15)] + [box(1.4, 0.4, 0.04, g).R(-0.35, 0, 0).T(0, 1.4, 0.7), box(1.46, 0.75, 0.07, w).T(0, 1.0, -2.2)]
    P += [lathe([(0.05, -0.1), (0.2, -0.1), (0.36, -0.11), (0.38, 0), (0.36, 0.11), (0.05, 0.1)], k, seg=14).R(0, 0, P2).T(e * 0.72, 0.38, z) for e in (-1, 1) for z in (1.55, -1.5)] + [refine(lathe([(0.0, 0.62), (0.3, 0.45), (0.42, 0), (0.3, -0.5), (0, -0.65)], c, seg=8, axis="z"), 1).S(0.55, 0.9, 1).T(e * 0.76, 0.72, z) for e in (-1, 1) for z in (1.5, -1.5)]
    P += [lathe([(0, 0.1), (0.13, 0.06), (0.14, -0.05), (0, -0.1)], (0.6, 0.6, 0.55), seg=9, axis="z").T(e * 0.55, 0.98, 2.2) for e in (-1, 1)] + [box(1.75, 0.14, 0.08, (0.55, 0.55, 0.52)).T(0, 0.45, z) for z in (2.45, -2.45)] + [box(0.5, 0.05, 0.05, (0.55, 0.55, 0.52)).T(0, 0.65 + 0.07 * i, 2.3) for i in range(5)]
    return aged(refine(keep(P), 0.7), 8, 0.8)


def chart(x, d0, d1, y, seed=5):
    """A big chart of the world painted on the inboard face of a hangar wall (starboard): seas, lands without detail, the lines of the cruises, faded and stained. The lands: from Natural Earth (public domain), 140 by 40."""
    land = """0000026ffbffffe001f0000001f00000000 00003fbfe00fffe0000001c01ffc00c0000 04002ffdfe0fffc00018030fffffffff000 3fffffffef87fc0001ffdfffffffffffffc
        7fffffffcf83e07803ffffffffffffffff3 7ffffffc0e81c0000fbffffffffffffef80 0e07fffc0fc0000187bfffffffffff81c00 0003ffffdff00003c7ffffffffffff81800
        0000fffffff80000ffffffffffffffc0000 00003fffffd800007fffffffffffff40000 00003ffffe000001fff87bfffffffe60000 00003ffffc000003e4bffdfffffff080000
        00003ffff8000001dd3fffffffff9180000 00000ffff0000001fe00ffffffff8e00000 000007ffe0000003ffffffffffffc000000 000003f02000000ffffffdffffff8000000
        000000703000000fffff7f87ffff0000000 0000007b0e00000fffffbf83f3f00000000 0000000f8000000ffffffe01c1f04000000 00000000c000000ffffff00180f86000000
        000000007fe00007ffffe400c0902000000 000000000ff80003effff80000410000000 000000001ffe000003fff00000e70000000 000000001fff000003ffe000006fc600000
        000000001ffff00003ffc0000030c3e0000 000000001ffff80001ffc000000680f1000 000000000ffff00001ffc00000000440000 0000000007ffe00001ffcc0000001e60000
        0000000003ffe00001ff980000007fe0010 0000000001ffc00001ff18000001fff8000 0000000001ff000000ff10000003fffc000 0000000003fe000000fe00000001fffc000
        0000000003fc0000007c00000001fffc000 0000000003f0000000000000000000f8000 0000000007e000000000000000000030020 000000000780000000000000000000100c0
        00000000070000000000000000000000180 00000000070000000000000000000000000 00000000070000000000000000000000000 00000000000000000000000000000000000"""
    M = np.array([[int(c) for c in format(int(r, 16), "0140b")] for r in land.split()], float); G = np.pad(M, 1, mode="edge"); M = sum(w_ * G[1 + e:41 + e, 1 + o:141 + o] for e in (-1, 0, 1) for o in (-1, 0, 1) for w_ in [(2 - abs(e)) * (2 - abs(o)) / 16]); ln, h = d1 - d0, 3.6; f = x + 0.06; n, k = 200, 58; u, w = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, k)); X, Z_ = u.ravel() * 139, (1 - w.ravel()) * 39; a, b = np.minimum(X.astype(int), 138), np.minimum(Z_.astype(int), 38); p, q = X - a, Z_ - b
    m = M[b, a] * (1 - p) * (1 - q) + M[b, a + 1] * p * (1 - q) + M[b + 1, a] * (1 - p) * q + M[b + 1, a + 1] * p * q; U, V_ = u.ravel() * ln, w.ravel() * h; g = np.stack([U, V_, 0 * U], 1); c = np.where((m > 0.5)[:, None], (0.38, 0.32, 0.22), (0.2, 0.25, 0.25)); c = np.where((np.abs(m - 0.5) < 0.2)[:, None], (0.17, 0.14, 0.1), c)
    for r in ([(.25, .57), (.27, .42), (.24, .4), (.2, .47), (.13, .52), (.08, .53), (.04, .5)], [(.98, .5), (.93, .4), (.9, .3)], [(.27, .57), (.36, .64), (.42, .78), (.34, .72), (.27, .57)], [(.17, .58), (.12, .6), (.08, .53)]):
        for (a0, b0), (a1, b1) in zip(r[:-1], r[1:]): A, D = np.array([a0 * ln, b0 * h]), np.array([(a1 - a0) * ln, (b1 - b0) * h]); t = np.clip((g[:, :2] - A) @ D / (D @ D), 0, 1); c = np.where((np.linalg.norm(g[:, :2] - A - t[:, None] * D, axis=1) < 0.04)[:, None], (0.4, 0.17, 0.1), c)
    c = c * (0.62 + 0.7 * fbm(g, 0.5, seed, 3))[:, None]; e = np.clip((fbm(g * [1.6, 0.3, 1], 0.7, seed + 4, 3) - 0.52) * 5, 0, 0.8)[:, None]; c = c * (1 - e) + np.array([0.3, 0.17, 0.09]) * e
    i, j = np.meshgrid(np.arange(k - 1), np.arange(n - 1), indexing="ij"); o = (i * n + j).ravel(); F = np.vstack([np.stack([o, o + 1, o + n + 1], 1), np.stack([o, o + n + 1, o + n], 1)]); S_ = Mesh(np.stack([np.full(len(U), f), y + V_, zd(d0) - U], 1), F); nn = np.cross(S_.v[F[0, 1]] - S_.v[F[0, 0]], S_.v[F[0, 2]] - S_.v[F[0, 0]])
    if nn[0] < 0: S_.f = S_.f[:, ::-1]
    S_.c = np.clip(c, 0, 1); fr = (0.2, 0.15, 0.1)
    return [S_] + [box(0.08, 0.12, ln + 0.2, fr).T(f + 0.0, y + q * h - 0.06, zd((d0 + d1) / 2)) for q in (0, 1)] + [box(0.08, h, 0.12, fr).T(f, y, zd(d)) for d in (d0, d1)]


def tug():
    """A small deck tractor."""
    c, k = (0.5, 0.42, 0.24), (0.16, 0.15, 0.14); return aged(refine(keep([refine(box(1.3, 0.55, 2.4, c), 1.2).T(0, 0.4, 0), refine(box(0.85, 0.5, 1.1, c), 1).T(0, 0.95, 0.55), box(0.8, 0.12, 0.6, k).T(0, 1.05, -0.5), box(0.8, 0.5, 0.1, k).T(0, 1.1, -0.85), tube([(0, 1.2, 0.05), (0, 1.55, -0.2)], 0.03, k, seg=5), lathe([(0.17, -0.02), (0.2, 0), (0.17, 0.02)], k, seg=12).R(0.5, 0, 0).T(0, 1.55, -0.2)] + [lathe([(0.05, -0.13), (0.4, -0.13), (0.43, 0), (0.4, 0.13), (0.05, 0.13)], k, seg=14).R(0, 0, P2).T(e * 0.68, 0.43, z) for e in (-1, 1) for z in (0.8, -0.8)]), 0.6), 12, 0.7)
