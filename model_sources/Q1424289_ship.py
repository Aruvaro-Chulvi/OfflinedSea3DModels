"""
The Yongala, whole (mode(True)) or as the wreck on her starboard side. Used by Q1424289_yongala.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile after photographs of the ship in port (State Library of Victoria and others): a straight stem, forecastle with a white bulwark, the long
house amidships with its promenade, the tall funnel, two masts. The wreck after the Queensland Museum and the divers of the site: the hull whole,
the bow twisted and laid over, the houses nearly gone, the plates over the engine torn away, the rudder in place without the propeller.
She is the grave of 122 people: nothing of theirs is shown. Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall
from yardkit import Yard, Lay, keep, engine, screw

L, B, MD, WL = 109.0, 13.8, 10.6, 6.5                                 # MD: the upper deck
DK, LD = 8.2, 5.8                                                   # main deck (cabins), lower deck (holds)
FCE, S0, S1, FN, FM, AM = 17.5, 35.5, 81.5, 58.0, 26.4, 91.8         # end of the forecastle, the long house, funnel, masts
HATCH = [(19.4, 24.2, 2.3), (28.4, 33.4, 2.3), (84.0, 89.0, 2.2), (94.4, 98.8, 1.9)]
CAS = (50.0, 69.5, 2.5)                                             # boiler and engine casing
C_NEW = dict(hull=(0.05, 0.05, 0.055), low=(0.34, 0.12, 0.09), deck=(0.56, 0.46, 0.32), sup=(0.88, 0.87, 0.82), buff=(0.62, 0.47, 0.29), black=(0.05, 0.05, 0.055), grey=(0.42, 0.42, 0.41), wood=(0.45, 0.3, 0.17), fun=(0.055, 0.055, 0.06), brass=(0.6, 0.48, 0.22), white=(0.88, 0.87, 0.82))
C_OLD = dict(hull=(0.53, 0.49, 0.41), low=(0.5, 0.41, 0.33), deck=(0.5, 0.43, 0.34), sup=(0.6, 0.56, 0.48), buff=(0.5, 0.44, 0.35), black=(0.47, 0.39, 0.3), grey=(0.5, 0.45, 0.37), wood=(0.38, 0.3, 0.21), fun=(0.42, 0.38, 0.32), brass=(0.4, 0.36, 0.26), white=(0.58, 0.54, 0.46))
Y = Yard(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.0, 3, 14], [4.0, 1.7, 0.7, 0.0]), rise=(0.88, 0.985, 7.6), sheer=(1.2, 0.8), ent=(33, 22), entp=(1.1, 0.72), enty=(2.0, 12.0),
         run=(0.66, 2.1, 0.32, 0.5), runy=(5.0, 10.4), bilge=(4.6, 1.8), full=(1.7, 6.0), end=6.5, rows=[0, 1.3, 2.7, 4.1, 5.5, 6.9, 8.3, 9.5, 10.7, 14.4], plate=6.0)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
md = lambda d: float(Y.deck_at(d)); fd = lambda d: md(d) + 2.3; dk = lambda d: DK + 0.8 * (md(d) - MD); ld = lambda d: LD + 0.6 * (md(d) - MD)
Y.top = lambda d: fd(d) + (0.9 if d < 8 else 0.05) if d < FCE else md(d) + 0.3
def livery(d, y):
    c = np.where((np.asarray(y) < WL - 0.2)[:, None], C["low"], C["hull"]); return np.where(((np.asarray(y) > Y.deck_at(d) + 0.35) & (np.asarray(d) < FCE + 0.1))[:, None], C["white"], c)
Y.livery = livery


def fore(T, r):
    P = [Y.level(0.5, FCE, fd, seed=31, rot=0.2)]; P.append(Z(S.cross(FCE, md(FCE), fd(FCE), [] if Y.NEW else [(-3.6, -2.7, md(17) + 0.2, fd(17) - 0.3), (2.7, 3.6, md(17) + 0.2, fd(17) - 0.3)], C["sup"]), 0.1, 32))
    T.put("windlass", 8.8, 0.0, fd(8.8), 0.0, s=0.85); T.put("capstan", 12.6, 0.0, fd(12.6), 0.0, s=0.8)
    for s in (-1, 1):
        P += Y.rail(Y.edge(8, FCE, fd, s, n=5), 34 + s, 0.6); T.put("bitts", 13.8, s * (W(13.8, 12.4) - 0.7), fd(13.8), 0.0, s=0.8); T.put("bitts", 4.0, s * (W(4.0, 12.8) - 0.5), fd(4.0), 0.0, s=0.7)
        if Y.NEW: T.put("cowl", 15.0, s * 2.2, fd(15.0), 0.0, s=0.95); T.put("anchor", 4.6, s * (W(4.6, 9.8) + 0.24), 7.9, 0.0, s=0.8)
        x = W(4.6, 10.6); P.append(F(lathe([(0.3, -0.1), (0.45, 0), (0.3, 0.12)], C["black"], seg=12)).R(0, 0, math.pi / 2).T(s * (x + 0.02), 10.9, zd(4.6)))
        P.append(tube([(s * 0.8, fd(8) + 0.5, zd(8.2)), (s * 0.9, fd(6.4) + 0.08, zd(6.4)), (s * 1.4, fd(5) + 0.05, zd(4.9))], 0.09, C["black"], seg=5))
    return P


def aft(T, r):
    k = C["low"]; P = [F(box(0.42, 6.6, 0.6, k)).T(0, 0.3, zd(99.6)), F(box(0.42, 7.9, 0.5, k)).T(0, 0.2, zd(103.6)), F(box(0.42, 0.45, 4.6, k)).T(0, 0.0, zd(101.6)), F(cyl(0.28, 0.5, 2.4, k, seg=12)).R(math.pi / 2, 0, 0).T(0, 2.7, zd(99.2))]
    ru = [(0, 0.5), (2.5, 0.5), (2.7, 2.0), (2.3, 5.4), (1.3, 6.8), (0, 7.0)]; n = len(ru); v = [(e, y_, zd(104.0) - z) for e in (-0.14, 0.14) for z, y_ in ru]; f = [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)] + [t for i in range(n) for j in [(i + 1) % n] for t in ((i, n + i, j), (j, n + i, n + j))]; P.append(F(Mesh(v, f, k)))
    P.append(screw(2.4, 4, C["brass"]).T(0, 2.7, zd(101.4)) if Y.NEW else cyl(0.22, 0.22, 1.3, k, seg=10).R(math.pi / 2, 0, 0).T(0, 2.7, zd(101.2)))      # the propeller is gone
    T.put("capstan", 104.2, 0.0, md(104.2), 0.0, s=0.8)
    for s in (-1, 1): P += Y.rail(Y.edge(S1 + 1, L - 1.8, md, s, n=14), 38 + s, 0.65); T.put("bitts", 102.0, s * (W(102, MD) - 0.7), md(102), 0.0, s=0.8); T.put("bitts", 92.0, s * (W(92, MD) - 0.8), md(92), 0.0, s=0.8)
    return P


def houses(T, r):
    """The long house: the promenade with its stanchions, the boat deck, bridge, funnel. On the wreck, stumps of its walls and a few stanchions."""
    P = []; y0 = md(58); y1, y2 = y0 + 2.4, y0 + 4.8; w1 = (0.5, 0.62, 1.4, 1.9)
    if Y.NEW:
        P += Y.house(T, S0 + 2.5, S1 - 1.5, 4.7, y0, y1, w1, (43.0, 50.0, 57.0, 64.0, 71.0, 77.0), seed=100, bdoors=(-2.4, 2.4)); P.append(S.floor(S0, S1, y1, lambda d: W(d, MD) + 0.02, [], C["deck"]))
        P += Y.house(T, S0 + 0.8, 46.0, 3.7, y1, y2, (0.6, 0.62, 1.4, 1.7), (41.0,), seed=110) + Y.house(T, 53.0, 70.0, 2.5, y1, y1 + 2.0, (0.45, 0.45, 1.2, 2.4), (56.0, 65.0), seed=114, round_=True) + Y.house(T, 73.0, 80.0, 2.9, y1, y1 + 2.2, (0.6, 0.62, 1.3, 1.6), (76.0,), seed=118)
        for a, b, x, y in ((S0 + 0.2, 46.6, 4.4, y2), (52.8, 70.2, 2.7, y1 + 2.0), (72.8, 80.2, 3.1, y1 + 2.2)): P.append(box(2 * x, 0.1, b - a, C["deck"]).T(0, y, zd((a + b) / 2)))
        P += Y.house(T, S0 + 1.2, S0 + 4.2, 1.7, y2 + 0.1, y2 + 2.3, (0.6, 0.8, 1.35, 1.0), (), (0.62, 0.8, 1.35, 0.85), (0.0,), seed=122) + [box(3.8, 0.08, 3.4, C["sup"]).T(0, y2 + 2.3, zd(S0 + 2.7)), box(2 * 6.7, 0.1, 2.2, C["deck"]).T(0, y2, zd(S0 + 1.3))]                       # wheelhouse and the wings of the bridge
        for s in (-1, 1):
            P += Y.rail([(s * 6.6, y2 + 0.1, zd(d)) for d in (S0 + 0.3, S0 + 2.3)], 0) + Y.rail([(s * 1.8, y2 + 0.1, zd(S0 + 0.25)), (s * 6.6, y2 + 0.1, zd(S0 + 0.25))], 0) + [cyl(0.05, 0.05, 2.4, C["sup"], seg=5).T(s * 6.5, y1, zd(d)) for d in (S0 + 0.4, S0 + 2.2)]
            P += Y.rail([(s * (W(d, MD) - 0.02), md(d), zd(d)) for d in np.linspace(FCE, S1 + 1, 24)], 0, wires=(0.35, 0.68, 1.0)); P += Y.rail([(s * (W(d, MD) - 0.05), y1, zd(d)) for d in np.linspace(S0 + 2.6, S1, 14)], 0)
            P += [cyl(0.045, 0.045, y1 - y0, C["sup"], seg=5).T(s * (W(d, MD) - 0.05), y0, zd(d)) for d in np.arange(S0 + 0.2, S1, 2.3)]
            for d in (50.0, 57.6, 65.2, 72.8):
                T.put("boat", d, s * 6.35, y1 + 1.45, 0.0, s=(0.88, 0.88, 0.8)); P += [tube([(s * 5.9, y1, zd(d + e)), (s * 5.95, y1 + 1.9, zd(d + e)), (s * 6.2, y1 + 2.6, zd(d + e)), (s * 6.9, y1 + 2.75, zd(d + e))], 0.07, C["sup"], seg=6) for e in (-2.4, 2.4)] + [tube([(s * 6.7, y1 + 2.72, zd(d + e)), (s * 6.5, y1 + 1.7, zd(d + e * 0.9))], 0.022, C["black"], seg=3) for e in (-2.4, 2.4)]
            for d in (47.6, 51.6, 54.0, 62.4, 66.6): T.put("cowl", d, s * 3.3, y1, 0.0, s=1.15)
            P += Y.ladder((s * 5.6, y0, zd(82.4)), (s * 5.6, y1, zd(80.6)), 0.7) + Y.ladder((s * 5.6, y0, zd(34.6)), (s * 5.6, y1, zd(36.2)), 0.7)
        P += Y.funnel(FN, y1 + 2.0, 1.45, 1.75, 13.6, 0.6); T.put("skylight", 66.6, 0.0, y1 + 2.05, 0.0, s=0.75); T.put("skylight", 76.5, 0.0, y1 + 2.25, 0.0, s=0.7); T.put("binnacle", S0 + 0.9, 0.0, y2 + 2.3, 0.0)
        return P
    stump = lambda seed, h=1.0: (lambda p: p[:, 1] - y0 - 0.5 - h * 2.6 * np.clip(fbm(p, 0.22, seed, 3) - 0.42, 0, 1) * 3)
    for s in (-1, 1): P.append(corrode(wall(*S.side(s * 4.7, S0 + 2.5, S1 - 1.5, s), y0 - 0.05, y1, [], C["sup"], 1.3), 0.16, 100 + s, cut=stump(120 + s, 1.0 if s > 0 else 0.6), fine=0.8))
    for k, d in enumerate((38.0, 46.0, 72.5, 80.0)): P.append(corrode(wall((-4.7, zd(d)), (4.7, zd(d)), y0 - 0.05, y1, [], C["sup"], 1.3), 0.16, 104 + k, cut=stump(124 + k, 0.8), fine=0.8))
    for s in (-1, 1):
        for d in np.arange(S0 + 0.6, S1, 2.3):
            if r.random() < 0.45: h = r.uniform(0.6, 2.4); P.append(F(tube([(s * (W(d, MD) - 0.1), y0 - 0.1, zd(d)), (s * (W(d, MD) - 0.1) + r.normal(0, 0.1), y0 + h * 0.6, zd(d) + r.normal(0, 0.08)), (s * (W(d, MD) - 0.1) + r.normal(0, 0.3), y0 + h, zd(d) + r.normal(0, 0.25))], 0.05, C["sup"], seg=5), 1.2))
        for d in (47.6, 55.2, 62.8, 70.4): P.append(F(tube([(s * 5.9, y0 - 0.1, zd(d)), (s * 5.95, y0 + 1.9, zd(d)), (s * 6.2, y0 + 2.6, zd(d)), (s * 6.9, y0 + 2.75, zd(d + 0.2))], 0.075, C["sup"], seg=6), 1.3))
    P += Y.rail(Y.edge(FCE, S1, md, 1, n=22), 41, 0.75)
    return P


def derrick(T, d, h):
    y = md(d); P = Y.mast(d, y, y + h, 0.36, 0.9, tree=(16.5, 1.2)); P += [F(box(3.4, 0.9, 0.8, C["grey"])).T(0, y, zd(d))]
    for s in (-1, 1):
        for e in (-1, 1): P.append(Y.boom((s * 1.1, y + 1.2, zd(d + 0.6 * e)), (s * 2.0, y + (3.2 if e * (d - 58) > 0 else 9.5), zd(d + 7.6 * e)), 0.12)); T.put("winch", d + 2.3 * e, s * 1.9, y, math.pi / 2, s=0.72)
        P += [tube([(s * 0.4, y + 16.4, zd(d + 0.5)), (s * (W(d, MD) - 0.05), y + 0.3, zd(d + q))], 0.028, C["black"], seg=3) for q in (-1.6, 0.4, 2.4)]
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
def hull(T, r):
    n = lambda p, k: 1.1 * (fbm(p, 0.4, k, 3) - 0.5); hole = lambda p, L_: np.maximum.reduce([1.0 - np.hypot((dist(p) - a) / u, (p[:, 1] - b) / w) + n(p, 12) for a, b, u, w in L_])
    P = Y.hull(0.02, L, 0.17, 21, cut=lambda p, s: hole(p, ((14.5, 9.6, 2.4, 1.5), (47.0, 9.4, 2.6, 1.1), (73.5, 9.3, 3.0, 1.2), (88.0, 6.0, 2.0, 1.4))) if s > 0 else np.full(len(p), -9.0), cell=2.4)
    P += S.frames(3.5, 103.5, lambda d: max(1.3, float(Y.keel(d)) + 0.4), lambda d: md(d) - 0.05, 0.8, C["black"], 0.24)
    big = [(57.5, 71.5, 4.2)]                                                                           # the plates over the engine have been torn away
    deck = Y.floor(FCE - 0.2, L - 0.4, md, lambda d: max(0.05, W(d, md(d)) - 0.05), HATCH + [(CAS[0], 57.5, 2.6)] + big, C["deck"], step=1.8)
    P.append(corrode(deck, 0.46, 22, fine=0.95)); P += Y.beams(4, FCE, fd, 1.5, 0.22) + Y.beams(FCE + 0.6, 104.5, md, 1.25, 0.26, holes=HATCH + [(CAS[0], 57.5, 2.6)] + big)
    for a, b, w in HATCH: P += Y.coaming(a, b, w, md((a + b) / 2), 0.85)
    P += Y.ports(20, 101, lambda d: md(d) - 1.25, 2.35, 0.16, s=(1,), skip=lambda d: 44 < d < 50 or 70 < d < 77)
    for d in (AM + 2.4, FM + 2.4): T.put("winch", d, 1.9, md(d), math.pi / 2, s=0.72)
    y = md(FM); P.append(Y._pole([(0, y + 21.5 * k, zd(FM) - 0.7 * k) for k in np.linspace(0, 1, 10)], np.linspace(0.38, 0.24, 10), C["buff"], 11)); P.append(F(box(2.2, 0.2, 0.5, C["buff"])).T(0, y + 16.5, zd(FM) - 0.5))                                                   # the foremast still reaches out over the sand
    P.append(Y._pole([(0, md(AM) + 4.6 * k, zd(AM) - 0.2 * k) for k in np.linspace(0, 1, 4)], np.linspace(0.36, 0.33, 4), C["buff"], 11))
    return P + fore(T, r) + aft(T, r) + houses(T, r)


def inside(T, r):
    P = []; k, g, low, sup = C["black"], C["grey"], C["low"], C["sup"]; H1 = [(h[0], h[1], h[2]) for h in HATCH]; CS = [(CAS[0], CAS[1], 3.6)]
    P.append(corrode(S.floor(8, 98, 1.25, lambda d: W(d, 1.4 if d < 85 else 2.3) - 0.06, [], low), 0.08, 81, fine=1.1))
    P.append(Y.level(6, 104, dk, H1 + CS, 0.26, 82)); P += Y.beams(7, 103.5, dk, 1.6, 0.24, holes=H1 + CS); P.append(Y.level(8, 35, ld, H1, 0.3, 83)); P.append(Y.level(82, 100, ld, H1, 0.3, 84)); P += Y.beams(9, 34.5, ld, 1.7, 0.24, holes=H1) + Y.beams(82.6, 99.5, ld, 1.7, 0.24, holes=H1)
    for d, hs, q in ((7.5, [], 0.05), (18.4, [(-1.3, 1.3, 2.0, 4.4)], 0.1), (35.2, [(-1.0, 1.2, 2.0, 4.6)], 0.1), (60.6, [(-5.0, -4.0, 1.5, 3.4), (2.8, 4.4, 4.6, 6.6)], 0.08), (70.4, [(-0.6, 0.7, 1.4, 3.3), (2.2, 3.8, 5.0, 7.0)], 0.07), (82.0, [(-1.1, 1.1, 3.8, 5.4)], 0.1), (99.0, [], 0.06)): P.append(corrode(S.cross(d, 1.1 + float(Y.keel(d)), md(d) - 0.05 if d < 30 or d > 80 else dk(d) - 0.05, hs, low), q, 86 + int(d), fine=1.0))
    # five boilers, their uptakes
    for d, x in ((56.6, -4.0), (56.6, 0.4), (56.6, 4.5), (49.8, -2.2), (49.8, 2.3)): x = math.copysign(min(abs(x), W(d, 3.4) - 2.35), x); T.put("boiler", d, x, 3.35, math.pi if d > 53 else 0.0, s=(0.84, 0.84, 0.88)); P += [F(box(2.8, 1.0, 0.4, k), 1.1).T(x, 1.25, zd(d + e)) for e in (-1.6, 1.6)] + [tube([(x, 5.1, zd(d + (0.9 if d < 53 else -0.9))), (x * 0.65, 7.2, zd((d + FN) / 2)), (x * 0.2, 9.8, zd(FN - 0.4))], 0.55, k, seg=9)]
    P.append(corrode(wall((-6.0, zd(43.4)), (6.0, zd(43.4)), 1.3, 5.8, [(3.0, 1.2, 1.0, 1.6), (9.0, 1.2, 1.0, 1.6)], low, 1.5), 0.14, 180))                                  # the coal bunker
    # the engine: three cylinders, their heads now in the open
    e = engine([0.72, 1.12, 1.62], 8.9, C, 8.0, 3.3); P.append(e.T(0, 1.25, zd(61.6)))
    P += [cyl(0.2, 0.2, 29.5, g, seg=10).R(math.pi / 2, 0, 0).T(0, 2.4, zd(84.4))] + [F(box(0.8, 1.1, 0.5, k)).T(0, 1.25, zd(d)) for d in (74, 80, 86, 92)] + [F(lathe([(0, -1.9), (0.8, -1.85), (0.9, -1.7), (0.9, 1.7), (0.8, 1.85), (0, 1.9)], g, seg=14, axis="z")).T(4.7, 3.0, zd(65.6)), F(box(1.4, 1.2, 0.5, k)).T(4.7, 1.25, zd(65.6))]
    for s in (-1, 1): P.append(corrode(wall(*S.side(s * 1.15, 71.0, 98.0, s), 1.25, 3.5, [], low, 1.5), 0.22, 190 + s, fine=0.9))
    P.append(corrode(S.floor(71, 98, 3.5, lambda d: 1.15, [], low), 0.22, 192, fine=0.9))
    for y, x0 in ((4.6, 2.3), (6.9, 2.5)):
        for s in (-1, 1):
            for a in np.arange(61.4, 69.8, 2.7): w = min(1.4, W(a + 1.3, y) - x0 - 0.3); P.append(Y.grating(w, 2.65).T(s * (x0 + w / 2), y - 0.02, zd(a + 1.3))); P.append(bar((s * x0, y - 0.05, zd(a)), (s * (W(a, y) - 0.05), y - 0.05, zd(a)), 0.18, 0.1, k, 2))
            P += Y.rail([(s * x0, y, zd(61.5)), (s * x0, y, zd(69.6))], 200 + s + int(y), 0.35) + Y.ladder((s * (x0 + 0.8), y - 2.3 if y > 5 else 1.3, zd(62.4)), (s * (x0 + 0.8), y, zd(64.0)), 0.55)
    P += Y.pipes(44.5, 70, ((7.2, 5.6, 0.13), (7.4, 4.8, 0.08), (7.2, -5.6, 0.13), (3.6, 6.2, 0.09)), (47.0, 63.0))
    # the passengers' deck: bulkheads with their doors, empty; two washplaces
    for s in (-1, 1):
        for a, b in ((36.5, 60.0), (60.8, 81.0)):
            al = lambda d: (b - d) if s > 0 else (d - a); P.append(corrode(wall(*S.side(s * 3.75, a, b, s), DK, MD - 0.05, [(al(d), 1.0, 0.75, 1.85) for d in np.arange(a + 1.6, b - 0.8, 3.1)], sup, 1.5), 0.12, 210 + s + int(a)))
        for i, d in enumerate(np.arange(39.6, 80.5, 3.1)):
            if 46 < d < 48 or r.random() < 0.2: continue
            p, q = (3.75, W(d, 9.2) - 0.12) if s > 0 else (-W(d, 9.2) + 0.12, -3.75); P.append(corrode(wall((p, zd(d)), (q, zd(d)), DK, MD - 0.05, [], sup, 1.4), 0.2, 230 + i + 20 * s, fine=0.9))
        for d in (72.4, 73.4): T.put("liner_basin", d, s * 4.1, DK + 0.03, s * math.pi / 2)
        T.put("liner_bath", 77.6, s * 5.2, DK + 0.03, 0.0)
    P += Y.cables(r, 26, 37, 80, 5.2, lambda d: MD - 0.25) + Y.cables(r, 14, 9, 34, 3.6, lambda d: dk(d) - 0.2) + Y.cables(r, 14, 61, 70, 4.5, lambda d: DK - 0.2)
    # silt along the low side, with the coal and what fell; the general cargo of the holds under it
    for a, b, y, h, dp in ((19, 35, 1.3, 3.0, 1.7), (36, 60, 1.3, 3.0, 1.4), (61, 70, 1.3, 3.2, 1.3), (71, 81.6, 1.3, 3.0, 1.5), (82.4, 98, 1.9, 4.4, 1.4), (9, 34.8, LD + 0.1, 6.8, 1.0), (82.4, 99, LD + 0.1, 6.8, 1.0), (36.6, 81, DK + 0.03, 9.2, 0.8), (8, 35, DK + 0.4, 9.6, 0.8), (83, 103, DK + 0.2, 9.4, 0.8)):
        w = lambda d, h=h: W(d, h) - 0.25; P.append(Y.wedge(a, b, y, w, 240 + int(a) + int(y), dp, -1))
        for _ in range(9): m = box(r.uniform(0.4, 1.9), 0.05, r.uniform(0.1, 0.8), (C["wood"], g, k)[r.integers(3)]).R(r.normal(0, 0.1), r.uniform(0, 6), 0); P.append(m.R(0, 0, -math.pi / 2 + 0.4).T(-(w((a + b) / 2) - r.uniform(0.5, 1.2)), y + r.uniform(0.35, 1.2), zd(r.uniform(a + 1, b - 1))))
    for _ in range(24):
        d = r.uniform(20, 34) if r.random() < 0.6 else r.uniform(84, 97); q = r.uniform(0.6, 1.1); c = F(box(q, q * 0.8, q * r.uniform(1, 1.5), np.array(C["wood"]) * r.uniform(0.8, 1.2)), 0.9); P.append(c.R(r.normal(0, 0.2), r.uniform(0, 6), -0.9 + r.normal(0, 0.2)).T(-(W(d, 3.2) - r.uniform(0.9, 1.9)), r.uniform(1.7, 2.7), zd(d)))
    return P


def seabed(T, r):
    """On the sand, on the side her decks face (-x): the funnel, the after mast, booms, ventilators, plates of the houses."""
    P = []; g = C["grey"]; P.append(keep(Y.funnel(L / 2, 0, 1.45, 1.75, 11.5, 0, rot=0.24)).R(0, 0, 1.52).R(0, 0.7, 0).T(-13.5, 1.0, zd(55.0)))
    w, ln = 0.35, 19.0; at = lambda t: np.array([-9.5 - t * math.cos(w), 0.42 + 0.05 * math.sin(t), zd(95) - t * math.sin(w)]); P.append(Y._pole([at(ln * i / 9) for i in range(10)], np.linspace(0.34, 0.2, 10), C["buff"], 11)); P.append(F(box(0.4, 0.2, 2.4, g)).R(0, -w, 0).T(*at(12)))
    for d, x, a, q in ((88, -14, 0.5, 8), (99, -13, -0.4, 7), (30, -15, 0.9, 8), (35, -12, 0.2, 7)): P.append(Y.boom((x - q / 2 * math.sin(a), 0.3, zd(d) - q / 2 * math.cos(a)), (x + q / 2 * math.sin(a), 0.42, zd(d) + q / 2 * math.cos(a)), 0.13))
    for d, x, a in ((44, -15.5, 0.4), (49.5, -12.8, 2.0), (63, -14.5, 4.0), (69.5, -12.6, 5.2), (74, -15.6, 1.0)): T.put("cowl", d, x, 0.4, a, rz=1.42, s=1.1)
    for d, x, a in ((92, -11.6, 0.5), (27, -12.2, 1.4)): T.put("winch", d, x, 0.1, a, rz=0.15, s=0.75)
    P += Y.scraps(r, 40, 32, 84, (-13.5, 2.8), 260, 0.42, (1.0, 3.8), ("sup", "deck", "hull"), 0.8) + Y.scraps(r, 12, 4, 30, (-13, 2.5), 320, 0.4, (0.8, 2.6), ("hull", "deck"), 0.6) + Y.scraps(r, 10, 86, 106, (-12, 2), 340, 0.4, (0.8, 2.4), ("deck", "hull"), 0.6)
    return P


OUT = ("windlass", "bitts", "winch", "cowl", "anchor", "boat", "door", "window", "capstan", "skylight", "binnacle")


class Twist(Lay):
    """She lies at 65°; the bow has been twisted over and laid flat (cyclone Yasi, 2011)."""

    def __call__(self, v):
        v = np.asarray(v, float).copy(); d = self.L / 2 - v[:, 2]; k = 1 - sstep(5.0, 21.0, d); a = -0.42 * k; y0 = 5.0; c, s = np.cos(a), np.sin(a)
        x, y = v[:, 0].copy(), v[:, 1] - y0; v[:, 0] = x * c + y * s; v[:, 1] = y0 - x * s + y * c; v = super().__call__(v); v[:, 1] -= 1.2 * k; v[:, 0] -= 1.6 * k ** 1.5; return v


def wreck():
    Y.mode(False); r = np.random.default_rng(1911); lay, sand = Twist(L, math.radians(-65), 0.0, 55, 300, warp=0.14), Lay(L, 0, 0, 55, 360, warp=0); T, Tg = Things(L, lay, lay.turn, OUT), Things(L, sand, sand.turn, OUT)
    h, i, g = keep(hull(T, r)), keep(inside(T, r)), keep(seabed(Tg, r)); lay.rest(h.v[(h.v[:, 1] < MD) & (np.abs(h.v[:, 0]) < 7)], 1.3); lay.to = (3.5, 0.0); h.v, i.v = lay(h.v), lay(i.v)
    for n, q in (("hull", h), ("inside", i), ("sand", g)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return h, i, g, (T, Tg)


# ── As she sailed ────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1903); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = Y.hull(0.02, L - 0.02, 0, 21, cell=3.0) + fore(T, r) + aft(T, r) + houses(T, r)
    P.append(Y.level(FCE, L - 0.3, md, less=0.04)); P += derrick(T, FM, 25.0) + derrick(T, AM, 23.0)
    for h in HATCH: P += Y.coaming(*h, md(h[0]) - 0.03, 0.8)
    P += Y.ports(19, 103, lambda d: md(d) - 1.25, 2.35, 0.16) + Y.ports(5, 17, lambda d: md(d) + 1.1, 2.4, 0.15) + [cyl(0.045, 0.045, 5.0, C["buff"], seg=5).T(0, md(L), zd(L - 1.0)), tube([(0, md(FM) + 24.6, zd(FM) - 0.9), (0, md(AM) + 22.6, zd(AM) - 0.9)], 0.02, C["black"], seg=3), tube([(0, md(FM) + 16.4, zd(FM) - 0.5), (0, fd(1.5), zd(1.2))], 0.028, C["black"], seg=3)]
    P += Y.house(T, 97.0 + 3.4, 103.4, 2.2, md(101), md(101) + 2.1, (0.45, 0.45, 1.3, 1.5), (101.8,), seed=126, round_=True) + [box(4.7, 0.09, 3.4, C["deck"]).T(0, md(101) + 2.1, zd(101.9))]
    for s in (-1, 1): P.append(tube([(s * (W(d, md(d)) + 0.02), md(d) + 0.02, zd(d)) for d in np.linspace(FCE, L - 0.6, 30)], 0.06, C["white"], seg=4))
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
