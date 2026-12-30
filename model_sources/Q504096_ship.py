"""
The Carpathia, whole (mode(True)) as she was in 1912, or as the wreck, upright. Used by Q504096_carpathia.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile after photographs of the ship: straight stem, long black hull with a white strake amidships, four masts, one very tall funnel, the bridge by itself abaft
the second mast, boats forward and along the boat deck. The wreck after the published reports of her finders and divers: upright, the stern on an even
keel with both screws and the rudder in view, the bow bent down and largely buried; the houses fallen in, the masts and the funnel gone, plates coming loose, many
ports whole, winches, tons of nets; the three torpedo wounds in the port side. The exact lie of the wreckage, the plan of the rooms and the size of
the wounds are a reasonable reconstruction, not a survey. Five of her crew died: nothing of theirs is shown.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall, torn_plate, bent_frame, refine
from yardkit import Yard, Lay, Fall, Nets, keep, engine, davit

L, B, WL = 170.0, 19.66, 8.9
LO, MA, UP, SH, BD, BT = 6.2, 8.9, 11.6, 14.3, 16.9, 19.5                                 # lower, main, upper, shelter decks; bridge deck; boat deck
W0, W1 = 48.0, 146.0; FUN = 92.0; MASTS = ((34.0, 46.0, 1.6), (67.0, 44.0, 2.0), (121.0, 36.0, 2.2), (148.5, 33.0, 2.2))
H1 = [(19.0, 26.0, 2.4), (37.0, 44.0, 2.6)]; HM = (56.0, 62.5, 2.5); H2 = [(127.0, 134.0, 2.6), (138.0, 143.5, 2.4)]; H3 = [(152.5, 157.5, 2.2)]
CAS = (88.0, 97.0, 2.5); ENG = (102.0, 112.0, 2.6); OPEN = [CAS, ENG, HM] + H2
BOATS = (86.0, 95.5, 105.0, 114.5); BF = (49.5, 59.0); HOLES = ((71.5, 5.2, 4.6, 3.4), (106.5, 5.4, 4.8, 3.5), (131.0, 5.6, 4.0, 3.0))               # the torpedoes
C_NEW = dict(hull=(0.05, 0.05, 0.055), low=(0.38, 0.11, 0.08), deck=(0.6, 0.5, 0.36), sup=(0.87, 0.86, 0.82), buff=(0.6, 0.44, 0.25), black=(0.05, 0.05, 0.055), grey=(0.45, 0.45, 0.43), wood=(0.45, 0.3, 0.17), fun=(0.66, 0.2, 0.09), brass=(0.62, 0.48, 0.2), white=(0.87, 0.86, 0.82))
C_OLD = dict(hull=(0.42, 0.36, 0.29), low=(0.41, 0.32, 0.25), deck=(0.42, 0.36, 0.28), sup=(0.52, 0.48, 0.4), buff=(0.46, 0.4, 0.31), black=(0.34, 0.28, 0.22), grey=(0.43, 0.38, 0.31), wood=(0.34, 0.27, 0.19), fun=(0.46, 0.34, 0.25), brass=(0.5, 0.42, 0.24), white=(0.52, 0.48, 0.4))
Y = Yard(L, B, SH, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.0, 3, 24], [4.4, 1.7, 0.5, 0.0]), rise=(0.91, 0.985, 8.6), sheer=(2.6, 1.4), ent=(42, 30), entp=(1.15, 0.72), enty=(2.5, 15.0),
         run=(0.72, 2.2, 0.24, 0.62), runy=(4.8, 12.5), bilge=(4.6, 1.8), full=(1.8, 8.0), rows=[0, 1.5, 3.2, 5.0, 6.8, 8.6, 10.4, 12.2, 13.8, 15.4, 17.2], plate=8.0)
Y.counter(14.0, 7.0, 8.5, 15.5)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(Y.deck_at(d)) - SH
up = lambda y: (lambda d: y + sh(d))
Y.top = lambda d: SH + sh(d) + (1.05 if d < 14 or d > 160 else 0.06)
wd = lambda y, less=0.05: (lambda d: max(0.05, W(d, y) - less))
hb = lambda d: max(0.05, min(W(d, SH) - 0.1, 9.75))


def ends(T, r):
    c = up(SH); P = [Y.level(0.5, W0 + 0.5, c, H1, 0.14, 31), Y.level(W1 - 0.5, L - 0.4, c, H3, 0.14, 32)]
    for a, e, w in H1 + H3: P += Y.coaming(a, e, w, c((a + e) / 2), 0.95)
    if Y.NEW: T.put("windlass", 9.0, 0, c(9), 0.0, s=1.05)
    for s in (-1, 1):
        P += Y.rail(Y.edge(14, W0, c, s, n=10), 36 + s, 0.4) + Y.rail(Y.edge(W1, 160, c, s, n=5), 38 + s, 0.4)
        for d in (11.0, 28.5, 46.0, 149.5, 163.0): T.put("bitts", d, s * (W(d, SH) - 1.0), c(d), 0.0, s=0.9)
        for d, x in ((13.5, 2.2), (165.0, 2.2)): T.put("capstan", d, s * x, c(d), 0.0, s=0.9)
        for d, x in ((31.6, 2.1), (36.2, 2.1), (150.8, 2.1)): T.put("winch", d, s * x, c(d), math.pi / 2, s=0.95)
        for d, x in ((29.6, 5.0), (45.6, 5.4), (159.0, 4.6)): T.put("cowl", d, s * x, c(d), 0.0, s=1.0) if Y.NEW or r.random() < 0.6 else None
        T.put("anchor", 6.0, s * (W(6.0, 14.0) + 0.26), 11.8, 0.0, s=0.95); P.append(F(lathe([(0.32, -0.12), (0.56, 0), (0.32, 0.14)], C["black"], seg=12)).R(0, 0, math.pi / 2).T(s * (W(6, 15.3) + 0.02), 15.3, zd(6)))
        P.append(F(tube([(s * 1.0, c(9) + 0.6, zd(9.2)), (s * 1.3, c(7) + 0.2, zd(7)), (s * 1.4, c(5.4) + 0.12, zd(5.2))], 0.15, C["black"], seg=6)))
    if Y.NEW: P += Y.house(T, 160.0, 164.0, 2.6, c(162), c(162) + 2.3, (0.6, 0.7, 1.4, 1.6), (), seed=40) + [box(5.8, 0.12, 4.4, C["deck"]).T(0, c(162) + 2.3, zd(162))]
    return P + Y.rudder(163.0, 0.8, 9.2, 4.2) + Y.twin(157.0, 4.4, 3.8, 2.6, 3)


def upper(T, r):
    """As she was in 1912."""
    P = []; w = (0.7, 0.9, 1.5, 2.3); q = lambda y: (lambda d: y + min(sh(d), 0.7))
    P += Y.strake(W0, W1, up(SH), q(BD), C["sup"]) + [Y.level(W0, W1, q(BD), [HM] + H2, 0, 50, x=hb), Y.level(82, 119.0, q(BT), [], 0, 51, x=hb)]; P += [Z(S.cross(d, up(SH)(d), q(BD)(d), [], C["sup"]), 0, 52) for d in (W0, W1)]
    for d in np.arange(W0 + 2, W1 - 1, 1.95): [T.put("porthole", d, s * (W(d, SH) + 0.05), up(SH)(d) + 1.35, s * math.pi / 2) for s in (-1, 1)]
    for a, e, h in [HM] + H2: P += Y.coaming(a, e, h, q(BD)((a + e) / 2), 0.9)
    P += Y.house(T, 70.0, 82.0, 7.4, BD, BT, w, (78,), seed=60) + Y.house(T, 83.0, 117.0, 7.0, BD, BT, w, (90, 104), seed=64) + Y.house(T, 71.0, 80.5, 5.6, BT, BT + 2.6, w, (76,), seed=68) + Y.house(T, 136.0 + 9, 146.0, 0.1, BD, BD + 0.2, None or (0.1, 0.1, 0.1, 0), (), seed=72)[:0]
    P += [box(15.4, 0.13, 12.4, C["deck"]).T(0, BT, zd(76)), box(11.6, 0.13, 10.0, C["deck"]).T(0, BT + 2.6, zd(75.8))]
    yb = BT + 2.65; P += [box(18.8, 0.14, 2.8, C["deck"]).T(0, yb, zd(72.6)), box(18.8, 1.05, 0.1, C["sup"]).T(0, yb + 0.1, zd(71.3))] + Y.house(T, 72.2, 75.6, 2.8, yb + 0.1, yb + 2.4, (0.7, 0.8, 1.5, 1.1), (), seed=76) + [box(6.2, 0.12, 4.0, C["sup"]).T(0, yb + 2.4, zd(73.9))] + [cyl(0.09, 0.09, 5.2, C["sup"], seg=6).T(s * 9.0, BD, zd(72.6)) for s in (-1, 1)]; T.put("binnacle", 74.0, 0, yb + 2.5, 0.0)
    for s in (-1, 1):
        P += Y.rail([(s * (hb(d) - 0.1), q(BD)(d), zd(d)) for d in np.linspace(W0, W1, 36)], 0) + Y.rail([(s * (hb(d) - 0.1), BT, zd(d)) for d in np.linspace(82.5, 118.5, 14)], 0) + [cyl(0.07, 0.07, BT - BD, C["sup"], seg=6).T(s * (hb(d) - 0.1), BD, zd(d)) for d in np.arange(83, 119, 3.2)]
        for d, y in [(d, BT) for d in BOATS] + [(d, q(BD)(d)) for d in BF] + [(d, BD) for d in (125.0, 141.0)]:
            x = hb(d); T.put("boat", d, s * (x + 0.3), y + 1.35, 0.0, s=(1.05, 1.0, 1.12)); P += [davit(s * (x - 0.5), y, zd(d + e), s, C["sup"], 3.6, 1.1, 0.11) for e in (-3.3, 3.3)]
        for d, x, y in ((84, 4.4, BT), (87, 3.4, BT), (98, 4.0, BT), (101, 3.2, BT), (110, 3.8, BT), (115, 3.6, BT), (124.5, 4.6, BD), (136, 4.8, BD), (65, 5.0, BD)): T.put("cowl", d, s * x, y, 0.0, s=1.1)
        for d in (54.0, 64.6, 69.2, 119.6, 123.4, 135.0, 137.2): T.put("winch", d, s * 2.1, q(BD)(d), math.pi / 2, s=0.9)
    P += Y.funnel(FUN, BT, 2.6, 2.9, 24.0, 1.6, bands=((18.5, 24.0, C["black"]), (6.0, 6.2, C["black"]), (12.2, 12.4, C["black"])), seed=80, seg=34) + [tube([(s * 2.5, BT + a, zd(FUN) + e * 1.8 - 1.2), (s * 7.6, BT + 0.2, zd(FUN) + e * 8.0)], 0.03, C["black"], seg=3) for s in (-1, 1) for e in (-1, 1) for a in (15.0, 21.0)]
    P += Y.house(T, 101.0, 113.0, 3.0, BT, BT + 1.3, (0.4, 0.4, 0.7, 2.4), (), seed=84) + [box(6.3, 0.12, 12.3, C["deck"]).T(0, BT + 1.3, zd(107))]; T.put("skylight", 107.0, 0, BT + 1.4, 0.0, s=(1.6, 1.2, 1.9))
    for i, (d, h, rk) in enumerate(MASTS):
        y = up(SH)(d) if i in (0, 3) else q(BD)(d); P += Y.mast(d, y, y + h, 0.44, rk)
        for s in (-1, 1): P += [tube([(s * 0.3, y + h * 0.64, zd(d + rk * 0.64)), (s * (W(d, SH) - 0.4), y + 0.1, zd(d + e))], 0.032, C["black"], seg=3) for e in (0.5, 2.7, 4.9)] + [Y.boom((s * 0.9, y + 2.4, zd(d - 0.6)), (s * 2.4, y + 3.8, zd(d - 11)), 0.15)] + ([Y.boom((s * 0.9, y + 2.4, zd(d + 0.6)), (s * 2.4, y + 3.8, zd(d + 11)), 0.15)] if i != 1 else [])
    P += [cyl(0.75, 0.75, 1.1, C["buff"], seg=14, caps=False).T(0, SH + 20.6, zd(35.2)), cyl(0.75, 0.75, 0.08, C["buff"], seg=14).T(0, SH + 20.6, zd(35.2))] + [tube([(x, SH + 45.0, zd(35.6)), (x, BD + 33, zd(123.2))], 0.022, C["black"], seg=3) for x in (-0.8, 0.8)] + [box(1.9, 0.1, 0.1, C["black"]).T(0, y, zd(d)) for d, y in ((35.6, SH + 45.0), (123.2, BD + 33))]
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
def hull(T, r):
    n = lambda p, k: 1.0 * (fbm(p, 0.35, k, 3) - 0.5); hole = lambda p: np.maximum.reduce([1.0 - np.hypot((dist(p) - a) / u, (p[:, 1] - b) / w) + n(p, 12) for a, b, u, w in HOLES + ((118.0, 11.8, 3.0, 1.6), (58.0, 10.6, 2.4, 1.6))])
    star = lambda p: np.maximum.reduce([1.0 - np.hypot((dist(p) - a) / u, (p[:, 1] - b) / w) + n(p, 14) for a, b, u, w in ((84.0, 11.4, 3.4, 1.7), (126.0, 10.4, 2.6, 2.0), (50.0, 11.0, 2.2, 1.6))])
    P = Y.hull(0.02, L - 0.02, 0.24, 21, cut=lambda p, s: hole(p) if s > 0 else star(p), cell=3.0, where=lambda p: 0.35 + 0.65 * sstep(8, 13, p[:, 1]))
    ok = lambda d, y, s: all(abs(d - h[0]) > h[2] + 0.8 or abs(y - h[1]) > h[3] + 0.8 for h in (HOLES + ((118.0, 11.8, 3.0, 1.6), (58.0, 10.6, 2.4, 1.6)) if s > 0 else ((84.0, 11.4, 3.4, 1.7), (126.0, 10.4, 2.6, 2.0), (50.0, 11.0, 2.2, 1.6))))
    P += S.frames(3.5, 160, lambda d: max(1.4, float(Y.keel(d)) + 0.5), lambda d: SH + sh(d) - 0.05, 1.6, C["black"], 0.28, skip=lambda d, s: s > 0 and any(abs(d - h[0]) < h[2] for h in HOLES))
    for y, a, b, e in ((12.9, 40, 162, 2.0), (10.2, 44, 158, 2.2)): Y.row(T, a, b, up(y), e, skip=lambda d, s, y=y: not ok(d, y, s) or 150.9 < d < 152.6)
    P.append(corrode(S.floor(W0, W1, up(SH), wd(SH), OPEN, C["deck"], step=2.4), 0.24, 40, cell=2.4, fine=1.1)); P += Y.beams(4, 168, up(SH), 1.6, 0.26, holes=H1 + H3 + OPEN)
    for a, e, w in [HM] + H2: P += Y.coaming(a, e, w, up(SH)((a + e) / 2), 0.95)
    # what stands of the white strake and the houses, and what of them has fallen on the deck
    st = lambda seed, h: (lambda p: p[:, 1] - SH - h - 2.2 * np.clip(fbm(p, 0.22, seed, 3) - 0.42, 0, 1) * 3)
    P.append(corrode(keep(Y.strake(W0, W1, up(SH), up(BD), C["sup"], step=1.6)), 0.2, 70, cut=st(130, 0.5), fine=1.0))
    for a, b, x in ((70, 82, 7.4), (83, 117, 7.0)):
        for s in (-1, 1): P.append(corrode(wall(*S.side(s * x, a, b, s), SH - 0.05, BD + 1.4, [((b - a) * (i + 0.5) / 6, 3.9, 0.7, 0.9) for i in range(6)], C["sup"], 1.6), 0.2, 60 + s + a, cut=st(120 + s + a, 0.9), fine=1.0))
        for d in (a, b): P.append(corrode(wall((-x, zd(d)), (x, zd(d)), SH - 0.05, BD + 1.2, [], C["sup"], 1.7), 0.22, 64 + d, cut=st(124 + d, 0.7), fine=1.0))
    for a, b, w in (CAS, ENG):
        for s in (-1, 1): P.append(corrode(wall(*S.side(s * w, a, b, s), SH - 0.05, SH + 2.2, [], C["grey"], 1.4), 0.16, 90 + int(a) + s, cut=st(140 + int(a), 0.9), fine=0.9))
        for d in (a, b): P.append(corrode(wall((-w, zd(d)), (w, zd(d)), SH - 0.05, SH + 2.2, [], C["grey"], 1.4), 0.16, 92 + int(d), cut=st(141 + int(d), 0.9), fine=0.9))
    for i in range(16):                                                                   # roofs and walls of the houses, flat on the deck
        d = r.uniform(66, 122); x = r.choice([-1, 1]) * r.uniform(3.8, 7.4); m = box(r.uniform(2.5, 5.5), 0.1, r.uniform(2.5, 6.5), C["sup"] if i % 2 else C["deck"]); P.append(corrode(refine(m, 1.0), 0.3, 700 + i, cell=1.4).R(r.normal(0, 0.12), r.uniform(-0.4, 0.4), r.normal(0, 0.16)).T(x, SH + r.uniform(0.25, 1.0), zd(d)))
    for d in BOATS + BF + (125.0, 141.0):
        for s in (-1, 1):
            if r.random() < 0.5: P.append(F(davit(s * 8.9, SH + sh(d), zd(d + 3.3), s, C["grey"], r.uniform(2.2, 3.4), 1.1, 0.12), 1.5))
    for d, h, _ in MASTS: y = up(SH)(d); P.append(Y._pole([(0, y - 0.2 + k * 0.7, zd(d)) for k in range(5)], np.linspace(0.44, 0.41, 5), C["buff"], 12))
    for d in (54.0, 64.6, 69.2, 119.6, 123.4, 136.0): [T.put("winch", d, s * 2.1, up(SH)(d), math.pi / 2 + r.normal(0, 0.08), s=0.95) for s in (-1, 1)]
    for d, x in ((86, 4.6), (100, -4.4), (114.6, 4.4)): T.put("cowl", d, x, SH, 0.0, s=1.1)
    y = SH + 0.9; T.put("liner_telegraph", 73.2, 1.6, SH + 0.05, 0.3); T.put("telemotor", 73.6, -0.8, SH + 0.02, 0.0)                     # the bridge has come down on to the deck
    return P + ends(T, r)


def inside(T, r):
    P = []; k, g, lo, sup = C["black"], C["grey"], C["low"], C["sup"]
    P.append(corrode(S.floor(8, 154, 1.5, lambda d: W(d, 1.8) - 0.1, [], lo, step=3.0), 0.03, 120, cell=3.4))
    for y, a, b, ho, rot, sd in ((UP, 5, 164, H1 + H3 + OPEN, 0.12, 1), (MA, 6, 162, H1 + H3 + OPEN, 0.12, 2), (LO, 7, 66, H1 + [HM], 0.12, 3), (LO, 123, 156, H2 + H3, 0.12, 4)):
        P.append(corrode(S.floor(a, b, up(y), wd(y), ho, C["deck"], step=2.8), rot, 121 + sd, cell=3.0, fine=1.3)); P += Y.beams(a + 0.6, min(b, 160), up(y), 1.6 if y < 7 else 2.4, 0.26, 0.12, holes=ho)
    for d, hs in ((7.0, []), (17.0, [(-0.9, 0.9, 7.2, 9.0)]), (31.0, [(-1.0, 1.2, 7.0, 8.9), (-1.3, 1.0, 12.6, 14.6)]), (47.5, [(-1.1, 1.3, 6.6, 8.7), (0.6, 2.4, 12.2, 14.2), (-1.0, 1.0, 1.7, 3.7)]), (66.5, [(-1.0, 1.0, 1.7, 3.8), (-2.4, -1.0, 9.1, 11.2)]), (99.5, [(-0.9, 0.9, 1.6, 3.7)]), (118.5, [(-0.9, 0.9, 1.6, 3.7)]), (136.0, [(-1.0, 1.0, 6.4, 8.4)]), (147.0, [])):
        P.append(corrode(S.cross(d, 1.4 + float(Y.keel(d)), (SH if d < 60 or d > 120 else UP) + sh(d) - 0.05, hs, lo, cell=2.0), 0.06, 130 + int(d), cell=2.8, fine=1.2)); P += [F(box(0.16, hs[0][3] - hs[0][2], hs[0][1] - hs[0][0], k), 1.4).T(hs[0][1] + 0.22, hs[0][2], zd(d + 0.4 + (hs[0][1] - hs[0][0]) / 2))] if hs else []
    for a, b, hw in (CAS, ENG):
        for s in (-1, 1): P.append(corrode(wall(*S.side(s * hw, a, b, s), MA, SH, [], k, 2.2), 0.1, 160 + int(a) + s, cell=3.0, fine=1.3))
        for d in (a, b): P.append(corrode(wall((-hw, zd(d)), (hw, zd(d)), MA, SH, [], k, 2.2), 0.1, 162 + int(d), cell=3.0, fine=1.3))
    P += Y.ladder((1.0, LO + sh(28), zd(26.6)), (1.0, SH + sh(28), zd(26.6)), 0.6) + Y.ladder((1.4, LO, zd(134.6)), (1.4, SH, zd(134.6)), 0.6)
    # seven single-ended boilers in two rows, the uptakes to the one funnel
    for d, xs, s in ((79.0, (-5.0, 0.0, 5.0), 1), (92.0, (-7.2, -2.4, 2.4, 7.2), 1)):
        for x in xs: T.put("boiler", d - 2.9, x, 4.3 if abs(x) < 6 else 4.6, 0.0, s=(1, 1, 0.92)); P.append(F(box(3.4, 1.0, 5.0, k), 2.4).T(x, 1.5, zd(d + 0.3))); P.append(F(tube([(x, 6.5, zd(d + 1.6)), (x * 0.7, 7.8, zd(d * 0.6 + FUN * 0.4)), (x * 0.25, 10.0, zd(FUN)), (x * 0.2, 13.0, zd(FUN))], 0.6, k, seg=8), 2.6))
    for s in (-1, 1):
        P += [engine([0.55, 0.72, 0.95, 1.25], 8.6, C, 12.6, 3.3).T(s * 4.3, 1.5, zd(101.4)), F(cyl(0.26, 0.26, 40, g, seg=10), 4).R(math.pi / 2, 0, 0).T(s * 4.3, 3.2, zd(134.0) - 20 + 0.0)] if False else [engine([0.55, 0.72, 0.95, 1.25], 8.6, C, 12.6, 3.3).T(s * 4.3, 1.5, zd(101.4)), F(cyl(0.26, 0.26, 28, g, seg=10), 4).R(math.pi / 2, 0, 0).T(s * 4.3, 3.2, zd(142.5))]
        for y in (4.8, 7.4):
            for a in np.arange(101.6, 114.0, 3.0): P.append(Y.grating(1.9, 2.95).T(s * 1.1, y, zd(a + 1.5)) if y > 6 or s > 0 else Mesh())
            P += Y.rail([(s * 2.1, y, zd(101.8)), (s * 2.1, y, zd(114.4))], 170 + s + int(y), 0.3) + (Y.ladder((s * 1.1, y - 2.6, zd(103.0)), (s * 1.1, y, zd(104.6)), 0.6) if y > 6 or s > 0 else [])
        for y, x in ((8.2, 8.4), (7.2, 8.7), (3.4, 7.8)): P += Y.pipes(100, 118, ((y, s * x, 0.18),), (106.0, 114.0))
    P.append(F(tube([(-4.62, 7.2, zd(104.0)), (-4.62, 7.25, zd(109.4))], 0.15, g, seg=8)))
    # the dining saloon forward of the bridge: tables on their feet, columns; empty cabins fore and aft
    y0 = UP; P.append(Y.drift(66.8, 86.2, up(UP), lambda d: W(d, UP) - 0.4, 178, 0.1))
    for s in (-1, 1):
        for d in (69.0, 72.6, 76.2, 79.8, 83.4):
            for x in (3.4, 6.8):
                if r.random() < 0.7: P += [F(box(1.0, 0.09, 2.4, C["wood"]), 0.9).T(s * x, y0 + 0.74, zd(d))] + [cyl(0.07, 0.07, 0.72, g, seg=7).T(s * x, y0 + 0.03, zd(d) + e * 0.8) for e in (-1, 1)]; [T.put("chair", d + e, s * x + q * 0.95, y0, q * math.pi / 2 + r.normal(0, 0.5)) for e in (-0.6, 0.6) for q in (-1, 1) if r.random() < 0.45]
        for d in (68.0, 74.4, 81.6): T.put("column", d, s * 5.1, y0, 0.0, s=(1, (SH - UP) / 2.45, 1))
        for d in (71.0, 81.0): T.put("lamp", d, s * 4.0, SH - 0.3, 0.0)
    P.append(corrode(S.cross(86.4, UP, SH, [(-5.6, -4.6, UP + 0.1, UP + 2.1), (4.6, 5.6, UP + 0.1, UP + 2.1)], sup, cell=1.5), 0.12, 176, cell=2.0))
    for y, a, b in ((UP, 32.0, 47.0), (UP, 48.5, 66.0), (UP, 119.0, 135.5), (MA, 68.0, 86.0), (MA, 119.0, 135.5)):
        for s in (-1, 1):
            xi = 3.2; al = lambda d: (b - d) if s > 0 else (d - a); y1_ = y + sh((a + b) / 2); P.append(corrode(wall(*S.side(s * xi, a, b, s), y1_, y1_ + 2.6, [(al(d), 1.05, 0.85, 2.0) for d in np.arange(a + 1.5, b - 0.8, 3.2)], sup, 1.6), 0.16, 190 + s + int(a + y)))
            for i, d in enumerate(np.arange(a + 3.1, b - 1, 3.2)):
                x = W(d, y1_ + 1.2) - 0.15
                if x > xi + 1.2: P.append(corrode(wall(*(((xi, zd(d)), (x, zd(d))) if s > 0 else ((-x, zd(d)), (-xi, zd(d)))), y1_, y1_ + 2.6, [], sup, 1.7), 0.2, 210 + i + s + int(a + y))); T.put("washstand", d - 0.3, s * (xi + 1.2), y1_ + 0.02, 0.0) if i % 2 == 0 else None
                if x > xi + 2.4: T.put("bed", d + 1.6, s * (x - 0.7), y1_ + 0.02, 0.0)
    for a, b, y, dp, ho in ((8, 17, up(LO), 0.6, []), (17.5, 30.5, up(LO), 0.5, H1), (31.5, 47, up(LO), 0.6, H1), (48, 66, lambda d: 1.55, 0.7, []), (67.5, 99, lambda d: 1.55, 0.6, []), (100, 118, lambda d: 1.55, 0.6, []), (119, 135.5, lambda d: 1.55, 0.7, []), (67.5, 86, up(UP), 0.35, []), (32, 47, up(UP), 0.4, H1), (49, 66, up(UP), 0.35, [HM]), (119, 135.5, up(UP), 0.35, H2)):
        P.append(Y.drift(a, b, y, lambda d, y=y: W(d, float(y(d)) + 0.6) - 0.15, 240 + int(a + float(y(a)) * 3), dp, ho))
    for i in range(70): d = r.uniform(18, 134); y = (UP, MA, 1.5)[i % 3] if d > 66 else (UP, LO, LO)[i % 3]; x = r.uniform(-0.8, 0.8) * W(d, y + 0.5); P.append(box(r.uniform(0.5, 2.2), 0.09, r.uniform(0.2, 0.7), (C["wood"], g, sup)[r.integers(3)]).R(r.normal(0, 0.1), r.uniform(0, 6), r.normal(0, 0.12)).T(x, y + (sh(d) if y > 2 else 0) + r.uniform(0.15, 0.4), zd(d))) if not any(a < d < b and abs(x) < w + 1.2 for a, b, w in H1 + OPEN) else None
    for _ in range(18): d = r.uniform(18.5, 27) if r.random() < 0.5 else r.uniform(127, 134); q = r.uniform(0.6, 1.0); P.append(F(box(q, q * 0.8, q * r.uniform(1, 1.6), np.array(C["wood"]) * r.uniform(0.8, 1.2)), 0.9).R(0, r.uniform(0, 6), r.normal(0, 0.12)).T(r.uniform(-0.6, 0.6) * W(d, LO), LO + sh(d) + 0.12, zd(d)))
    P += Y.cables(r, 30, 18, 64, 5.0, lambda d: SH + sh(d) - 0.25) + Y.cables(r, 26, 68, 98, 7.0, lambda d: SH - 0.25) + Y.cables(r, 24, 101, 134, 7.0, lambda d: UP - 0.25)
    for a, b, u, w in HOLES:                                                              # the plates about the wounds, bent inwards
        for i in range(12): t = r.uniform(0, 6.28); d = a + u * math.cos(t); y = max(1.8, b + w * math.sin(t)); m = F(torn_plate(r.uniform(1.4, 3.4), r.uniform(1.2, 2.6), lo, 600 + i + int(a), r.uniform(0.4, 1.1), 2), 1.6) if i % 3 else bent_frame(r.uniform(2, 4.5), r.uniform(-1.5, 1.5), k, 600 + i + int(a)); P.append(m.R(r.normal(0, 0.5), r.uniform(0, 6.2), 1.35 + r.normal(0, 0.4)).T(W(d, y) - r.uniform(0.3, 0.9), y, zd(d)))
    return P


def seabed(T, r):
    """About her: the funnel fallen to port and flattened, the masts, davits, ventilators, plates of the sides, nets."""
    P = []; g, sup = C["grey"], C["sup"]
    m = keep(Y.funnel(L / 2, 0, 2.6, 2.9, 19.0, 0, bands=((14.0, 19.0, C["black"]),), rot=0.3, seed=330, seg=30, pipe=False)).R(0, 0, -1.5); m.v[:, 1] *= 0.38; m.v[:, 1] += 0.7 * (fbm(m.v, 0.2, 340, 2) - 0.5); P.append(m.R(0, 0.35, 0).T(15.0, 0.9, zd(95)))
    for i, (d, x0, x1, dz) in enumerate(((40, -9.6, -24, 12), (66, 10.5, 27, 7), (122, -11.0, -29, -8), (149, 9.0, 24, -10))):
        at = lambda t: np.array([x0 + (x1 - x0) * t, 0.5 + 2.4 * (1 - t) ** 3, zd(d) + dz * t]); P.append(Y._pole([at(t) for t in np.linspace(0, 1, 9)], np.linspace(0.42, 0.2, 9), C["buff"], 12))
    for i in range(12): d, s, a = r.uniform(48, 145), r.choice([-1, 1]), r.uniform(0, 6); P.append(F(davit(0, 0, 0, 1, g, 3.5, 1.1, 0.12), 1.6).R(1.5, a, 0).T(s * r.uniform(11.5, 19), 0.3, zd(d)))
    for d, x, a in ((82, -14, 0.5), (101, 13.5, 2.0), (116, -15.5, 4.0), (134, 14, 1.0)): T.put("cowl", d, x, 0.35, a, rz=1.45, s=1.1)
    for i in range(9): P.append(F(lathe([(0, 0), (0.09, 0.0), (0.09, 0.42), (0.05, 0.6), (0, 0.66)], C["brass"], seg=8)).R(1.5, r.uniform(0, 6), 0).T(r.uniform(9.5, 13), 0.1, zd(r.uniform(141, 154))))
    P += Y.scraps(r, 34, 50, 150, (14.5, 3.5), 360, 0.38, (1.0, 4.4), ("sup", "hull", "low"), 0.6) + Y.scraps(r, 34, 50, 150, (-14.5, 3.5), 420, 0.38, (1.0, 4.4), ("sup", "hull", "deck"), 0.6) + Y.scraps(r, 14, 0, 40, (0, 9), 520, 0.38, (0.8, 2.6), ("hull", "deck"), 0.6)
    return P


OUT = ("bitts", "winch", "cowl", "anchor", "boat", "door", "window", "capstan", "skylight", "binnacle", "porthole", "windlass", "telemotor")


def _bend(o, d, v):
    k = np.clip((44 - d) / 44, 0, 1); v[:, 1] -= 14.5 * k ** 1.6; v[:, 0] += 1.6 * k ** 2                                     # the bow bent down into the sand
    s = sstep(62, 80, d) * (1 - sstep(116, 132, d)) * np.clip((o[:, 1] - 8.0) / 7.0, 0, 1); v[:, 1] -= s * (0.9 + 1.5 * np.clip(fbm(o, 0.08, 97, 2) - 0.4, 0, 1) * 2 + 0.6 * (fbm(o, 0.2, 98, 2) - 0.4)); return v


LAY = Fall(L, math.radians(-2.5), 0.0, 100, 300, warp=0.14); LAY.bend = _bend


def wreck():
    Y.mode(False); r = np.random.default_rng(1918); lay, sand = LAY, Lay(L, 0, 0, 85, 360, warp=0); T, Tg = Things(L, lay, lay.turn, OUT), Things(L, sand, sand.turn, OUT)
    h, i, g = keep(hull(T, r)), keep(inside(T, r)), keep(seabed(Tg, r)); lay.on = 0; lay.rest(h.v[(h.v[:, 1] < 2) & (dist(h.v) > 60)], 1.1, 5); lay.on = 1; h.v, i.v = lay(h.v), lay(i.v); print("lift", round(lay.lift, 2))
    for n, q in (("hull", h), ("inside", i), ("sand", g)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    N = Nets(h); nets = merge([N.drape(4, zd(22), 13, 13, 501), N.drape(-6, zd(60), 13, 13, 502), N.drape(5, zd(121), 14, 12, 503), N.drape(-2, zd(158), 15, 12, 504), N.drape(-8, zd(98), 9, 12, 505)] + [N.curtain((-6, zd(28)), (3, zd(42)), 6.0, 601), N.curtain((4, zd(136)), (-3, zd(152)), 6.0, 602), N.curtain((8, zd(76)), (7, zd(88)), 4.0, 603)])
    return h, i, g, nets, (T, Tg)


# ── In 1912 ──────────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1903); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = Y.waterline(Y.hull(0.02, L - 0.02, 0, 21, cell=3.4), WL - 0.2) + ends(T, r) + upper(T, r)
    Y.row(T, 7, 162, up(12.9), 1.9); Y.row(T, 12, 158, up(10.4), 2.1)
    for s in (-1, 1): P += [Y.paint(1.6, 168, WL + 0.25, WL + 0.6, s, C["white"], 0.12)] + Y.name("CARPATHIA", 16.0, up(13.3), 0.8, s, C["white"])
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
