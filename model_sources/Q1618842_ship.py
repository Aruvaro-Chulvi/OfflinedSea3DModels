"""
The Hilma Hooker: whole (mode(True)) as she lay at Bonaire in 1984, or as the wreck, on her starboard side. Used by Q1618842_hilma_hooker.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile after a photograph of her under way and the pictures of her sinking, not drawings: forecastle, a mast at its break, the bridge amidships between the two holds, the after mast, the
engine house and the funnel on the poop. The wreck after divers' accounts and photographs: almost whole, holds open, rudder and propeller in place. Colours, damage and what is inside are
approximate.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, wall
from yardkit import keep, diesel, screw, Lay
from warkit import Warship, steel_doors, lamp, P2, DARK

L, B, WL, MD = 71.8, 11.0, 3.75, 6.0
FCE, PO, FM, AM = 11.0, 53.0, 12.4, 51.4                            # break of the forecastle, front of the poop, the masts
H0, H1 = 24.6, 37.4                                                 # the house amidships
HATCH = [(14.4, 23.2, 2.7), (39.0, 49.2, 2.7)]
TT = 1.0
C_NEW = dict(hull=(0.6, 0.25, 0.1), low=(0.3, 0.12, 0.09), band=(0.84, 0.82, 0.74), deck=(0.38, 0.25, 0.18), iron=(0.4, 0.3, 0.24), sup=(0.86, 0.84, 0.76), buff=(0.58, 0.26, 0.12), black=(0.07, 0.07, 0.075), grey=(0.42, 0.42, 0.4), wood=(0.45, 0.32, 0.19), fun=(0.6, 0.25, 0.1), brass=(0.62, 0.48, 0.2),
             glass=(0.1, 0.12, 0.14), white=(0.86, 0.84, 0.76), shell=(0.5, 0.45, 0.25))
C_NEW["in"] = (0.76, 0.75, 0.68)
C_OLD = dict(hull=(0.48, 0.41, 0.34), low=(0.43, 0.32, 0.25), band=(0.54, 0.5, 0.43), deck=(0.46, 0.39, 0.31), iron=(0.41, 0.36, 0.3), sup=(0.55, 0.52, 0.45), buff=(0.46, 0.4, 0.33), black=(0.32, 0.28, 0.23), grey=(0.44, 0.41, 0.35), wood=(0.37, 0.3, 0.21), fun=(0.48, 0.41, 0.34), brass=(0.5, 0.43, 0.25),
             glass=(0.16, 0.17, 0.17), white=(0.6, 0.59, 0.53), shell=(0.44, 0.38, 0.24))
C_OLD["in"] = (0.55, 0.53, 0.45)
UPD = lambda d: float(Y.deck_at(d))
SPEC = dict(top=UPD, bottom=TT, first=4, decks=[(TT, 5, 66)], bulks=[(d, 0.3, UPD, q) for d, q in ((5.5, [3.6]), (12.0, []), (25.4, [TT]), (37.0, [TT]), (PO - 0.4, [3.6]), (65.4, []))], shafts=[(62.4, 65.0, 0.0, 1.7)], slim=0.012, web=0)


class Coaster(Warship):
    def guts(self, T, r, sp, a, b, lie=0, seed=100): return super().guts(T, r, SPEC, a, b, lie, seed) + engine_room(T, r) + rooms(T, r)


Y = Coaster(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: 5.0 * np.clip(1 - np.asarray(y, float) / 9.6, 0, 1) ** 1.05, rise=(0.86, 0.985, 4.2), sheer=(1.7, 0.7), ent=(22, 13), entp=(1.0, 0.68), enty=(1.2, 7.2),
            run=(0.66, 2.1, 0.22, 0.52), runy=(2.0, 4.8), bilge=(2.2, 1.0), full=(2.0, 7.0), end=4.6, rows=[0, 1.0, 2.0, 3.1, 4.2, 5.3, 6.5, 7.8, 10.4], plate=5.5)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
fd = lambda d: UPD(d) + 2.15                                          # forecastle and poop
raised = lambda d: d < FCE or d > PO
Y.top = lambda d: fd(d) + (0.85 if d < 7 else 0.05) if raised(d) else UPD(d) + 0.95
Y.stations = [L - 0.02 - Y.end * q for q in (1.0, 0.72, 0.48, 0.28, 0.13, 0.04)]
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.35)[:, None], C["low"], np.where((np.abs(np.asarray(y) - Y.deck_at(d) + 0.35) < 0.42)[:, None], C["band"], C["hull"]))
HOLES = ((18.0, 3.4, 1.9, 1.0, 1), (44.0, 4.4, 1.5, 0.8, 1), (58.6, 5.4, 1.2, 0.9, 1))


def cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.6, 41, 3) - 0.5; return np.max([(1 - np.hypot((d - a) / u, (y - b) / v) + 1.2 * n) * 1.5 for a, b, u, v, e in HOLES if e == s] + [np.full(len(p), -9.0)], 0)


def mast(T, d, h):
    """A mast with its cross-trees, ladder, derricks, winches; on the wreck bent down towards the sand."""
    P = []; new = Y.NEW; y = fd(d) if raised(d) else UPD(d); k = C["buff"]; bend = (lambda q: 0.0) if new else (lambda q: -0.0165 * q * q)
    at = lambda q: (bend(q), y - 0.05 + q, zd(d)); n = 9; P += [Y._pole([at(q) for q in np.linspace(0, h, n)], np.linspace(0.36, 0.2, n), k, 11)] + Y.ladder((0, y, zd(d) + 0.52), (bend(5.6), y + 5.6, zd(d) + 0.45), 0.4)
    hc = h * 0.74; c = at(hc); P += [F(box(4.4, 0.16, 0.7, k)).T(*c), F(box(4.4, 0.35, 0.12, k)).T(c[0], c[1] + 0.1, c[2] + 0.35)] + [bar((c[0] + e * 2.0, c[1], c[2]), (bend(hc - 1.7), c[1] - 1.7, c[2]), 0.14, 0.1, k, 2) for e in (-1, 1)]
    P += [refine(box(5.6, 2.1, 2.2, C["sup"]), 1.6).T(0, UPD(d) - 0.05, zd(d))] if not raised(d) else []; f = y + (2.2 if not raised(d) else 1.0)
    for e in (-1, 1):
        P += [Y.mast(d, f - 0.05, f + 3.0, 0.17, x=e * 2.1, col=C["sup"], rungs=False)[0], lathe([(0.2, 0), (0.45, 0.25), (0.48, 0.5), (0, 0.6)], C["sup"], seg=10).T(e * 2.1, f + 2.8, zd(d))]
        for g in (-1, 1):
            tgt = 18.8 if d < 30 else 44.0
            if g * (tgt - d) < 0: continue
            a = np.array([e * 1.0, f + 0.6, zd(d + 0.5 * g)]); b = np.array([e * 1.5, y + 3.6, zd(d + 10.6 * g)]) if new else np.array([-2.8 - 1.1 * (e > 0), f + 0.1 + 1.0 * (e > 0), zd(d + 9.5 * g)]); P.append(Y.boom(a, b, 0.13)); P += [tube([tuple(b), (c[0] + e * 1.6, c[1], c[2])], 0.03, C["black"], seg=3)] if new else []
            T.put("winch", d + 2.2 * g, e * 1.6, UPD(d + 2.2 * g), math.pi / 2, s=0.62) if not raised(d + 2.2 * g) else None
        if new: P += [tube([(e * 1.2, c[1], c[2]), (e * (W(d + q, 6) - 0.05), UPD(d + q) + 0.9, zd(d + q))], 0.028, C["black"], seg=3) for q in (-1.5, 1.5)]
    return P


def hull(T, r, a, b, cut=None):
    new = Y.NEW; P = Y.hull(a, b, 0.08, 21, cut=cut, cell=2.4); P += [Y.transom()] if b > L - 1 else []; g, k, s = C["grey"], C["black"], C["sup"]
    P += [Y.level(0.5, FCE, fd, seed=31, rot=0.1, col=C["deck"]), Y.level(PO, L - 0.3, fd, seed=33, rot=0.1, col=C["deck"], holes=() if new else ((57.0, 63.0, 1.7),)), Y.level(3.0, L - 2.5, UPD, HATCH + ([] if new else [(57.0, 63.4, 1.8)]), 0.1, 32)]
    if not new: P += Y.beams(2, FCE, fd, 1.3, 0.18) + Y.beams(PO + 0.5, L - 2, fd, 1.3, 0.18, holes=[(57, 63, 1.7)]) + Y.beams(4, L - 4, UPD, 1.3, 0.24, holes=HATCH + [(57.0, 63.4, 1.8)])
    for d, x in ((FCE, 2.6), (PO, 2.7)): P.append(Z(S.cross(d, UPD(d), fd(d), [] if new else [(-x - 0.45, -x + 0.45, UPD(d) + 0.15, fd(d) - 0.2), (x - 0.45, x + 0.45, UPD(d) + 0.15, fd(d) - 0.2)], s), 0.08, 34 + int(d)))
    for p, q, w in HATCH: P += Y.coaming(p, q, w, UPD((p + q) / 2) - 0.03, 1.15)
    P += [lathe([(0.55, 0), (0.55, 0.35), (0.4, 0.5), (0, 0.55)], g, seg=14).T(0, fd(8.6) - 0.02, zd(8.6))]
    T.put("capstan", 6.2, 0.0, fd(6.2), 0.0, s=0.8)
    for e in (-1, 1):
        T.put("anchor", 4.0, e * (W(4.0, 6.6) + 0.22), 5.7, 0.0, s=0.7); P.append(refine(tube([(e * 0.5, fd(6.2) + 0.35, zd(6.0)), (e * 0.9, fd(4.6) + 0.08, zd(4.6)), (e * 1.2, fd(3.6) + 0.06, zd(3.6))], 0.09, k, seg=6), 1.2))
        for d in (3.0, 9.6, 54.6, 66.6, 69.0): T.put("bitts", d, e * (W(d, fd(d) - 0.2) - 0.7), fd(d), 0.0, s=0.72)
        for d in (24.0, 38.2): T.put("bitts", d, e * (W(d, MD) - 0.6), UPD(d), 0.0, s=0.72)
        P += Y.rail(Y.edge(7.2, FCE - 0.1, fd, e, n=4), 36 + e, 0.4) + Y.rail(Y.edge(PO + 0.1, L - 1.4, fd, e, n=9), 38 + e, 0.4) + Y.ladder((e * 4.2, UPD(12), zd(12.4)), (e * 4.2, fd(FCE), zd(11.05)), 0.6) + Y.ladder((e * 4.2, UPD(52), zd(51.6)), (e * 4.2, fd(PO), zd(52.95)), 0.6)
        T.put("cowl", 10.0, e * 2.4, fd(10.0), 0.0, s=0.75)
        Y.row(T, 3.0, 10.6, lambda d: UPD(d) + 1.2, 2.1, s=(e,), sc=0.85); Y.row(T, PO + 1.2, 69.0, lambda d: UPD(d) + 1.2, 2.2, s=(e,), sc=0.85, skip=lambda d, s: s > 0 and abs(d - 58.6) < 1.8 and not Y.NEW)
    P += mast(T, FM, 15.5) + mast(T, AM, 15.0) + midship(T, r) + poop(T, r)
    kk = C["low"]; P += [F(cyl(0.24, 0.45, 2.2, kk, seg=12)).R(P2, 0, 0).T(0, 1.7, zd(65.2)), screw(1.35, 4, C["brass"]).T(0, 1.7, zd(67.0)), F(box(0.3, 2.6, 0.5, kk)).T(0, 0.8, zd(65.0)), F(box(0.3, 0.3, 4.6, kk)).T(0, 0.12, zd(66.8)), F(box(0.3, 0.8, 5.0, kk)).T(0, 0.12, zd(63.0))] + Y.rudder(68.6, 0.3, 4.2, 1.9, t=0.15)
    return P


def midship(T, r):
    """The bridge house of three storeys between the holds."""
    P = []; new = Y.NEW; g, s, k = C["grey"], C["sup"], C["black"]; y = UPD(31) - 0.05; w = (0.42, 0.42, 1.5, 2.0); rot = 0.09
    for i, (a, b, x, u, v, D, fw, ex) in enumerate(((H0, H1, 4.3, y, y + 2.35, (28.0, 34.0), w, 5.3), (25.8, 35.6, 3.6, y + 2.35, y + 4.7, (28.4, 33.4), w, 4.4), (26.4, 31.4, 3.0, y + 4.7, y + 6.95, (30.4,), (0.72, 0.72, 1.4, 1.0), 3.2))):
        P += Y.house(T, a, b, x, u, v, w if i < 2 else (0.72, 0.72, 1.4, 1.5), doors=D, fwin=fw, bdoors=(-1.2,) if i < 2 else (0.0,), rot=rot, seed=60 + 7 * i, round_=i < 2) + [Z(Y.floor(a - 0.5, b + 0.5, v, lambda d, q=ex: min(q, W(d, MD) - 0.05), () if new or i > 1 else ((33.4, 34.6, -2.2, -1.0),), C["deck"], step=1.6), 0.08, 66 + i)] + ([] if new else Y.beams(a, b, v, 1.6, 0.16, x=lambda d, x=x: x, n=2))
        for e in (-1, 1): P += Y.rail([(e * (ex - 0.08), v, zd(d)) for d in np.linspace(a - 0.4, b + 0.4, 6)], 91 + 3 * i + e, 0.4) + (Y.ladder((e * (x + 0.45), u, zd(b - 2.6)), (e * (x + 0.45), v, zd(b - 1.3)), 0.55) if i < 2 else [])
    t = y + 6.95
    for e in (-1, 1): P += [refine(box(1.9, 0.1, 2.4, C["deck"]), 1.2).T(e * 4.4, y + 4.62, zd(27.8)), refine(box(1.9, 1.0, 0.07, s), 1.1).T(e * 4.4, y + 4.7, zd(26.65)), refine(box(0.07, 1.0, 2.4, s), 1.1).T(e * 5.3, y + 4.7, zd(27.8))]
    P += [lamp(C, 0.32).T(1.4, t, zd(28.0)), tube([(0, t - 0.03, zd(29.6)), (0, t + (4.6 if new else 1.8), zd(29.8))], 0.1, C["buff"], seg=7)] + ([refine(box(1.9, 0.18, 0.18, g), 1).R(0, 0.5, 0).T(0, t + 3.2, zd(29.7))] if new else [])
    if new: T.put("binnacle", 28.0, -1.2, t + 0.02, 0.0)
    return P


def poop(T, r):
    """The engine house, funnel, boats."""
    P = []; new = Y.NEW; s = C["sup"]; y = fd(60) - 0.04; w = (0.42, 0.42, 1.4, 2.0)
    P += Y.house(T, 55.2, 64.6, 2.9, y, y + 2.2, w, doors=(57.6, 62.4), bdoors=(0.0,), rot=0.09, seed=80, round_=True) + [Z(Y.floor(54.8, 65.0, y + 2.2, lambda d: min(4.6, W(d, MD) - 0.05), () if new else ((60.4, 63.2, 1.1),), C["deck"], step=1.6), 0.08, 84)]
    P += Y.funnel(58.6, y + 2.16, 1.05, 1.7, 3.6, 0.4, bands=((1.5, 2.3, C["white"]), (3.0, 3.6, C["black"])) if new else (), rot=0.12, seed=85)
    for e in (-1, 1):
        P += Y.rail([(e * min(4.5, W(d, MD) - 0.1), y + 2.2, zd(d)) for d in np.linspace(55, 64.8, 6)], 100 + e, 0.4) + [tube([(e * 4.35, y, zd(d)), (e * 4.35, y + 2.2, zd(d))], 0.05, s, seg=5) for d in (56.0, 60.0, 64.0)] + [tube([(e * 3.7, y + 2.16, zd(61.4 + q)), (e * 3.8, y + 3.6, zd(61.4 + q)), (e * 4.0, y + 4.2, zd(61.4 + q)), (e * 4.8, y + 4.35, zd(61.4 + q))], 0.08, s, seg=6) for q in (-1.9, 1.9)]
        T.put("cowl", 56.0, e * 1.9, y + 2.2, 0.0, s=0.7)
        if new: T.put("boat", 61.4, e * 3.5, y + 3.15, 0.0, s=(0.7, 0.75, 0.62)); P += [box(0.8, 0.55, 0.14, C["grey"]).T(e * 3.5, y + 2.2, zd(61.4 + q)) for q in (-1.3, 1.3)]
    if new: T.put("skylight", 62.0, 0.0, y + 2.2, 0.0, s=0.6)
    else: P += [F(box(0.1, 0.7, 2.8, s)).T(e * 1.1, y + 2.18, zd(61.8)) for e in (-1, 1)] + [F(box(2.2, 0.7, 0.1, s)).T(0, y + 2.18, zd(d)) for d in (60.4, 63.2)]
    T.put("capstan", 67.6, 0.0, fd(67.6), 0.0, s=0.65); return P


# ── Inside ───────────────────────────────────────────────────────────────────
def engine_room(T, r):
    P = []; g, k, n = C["grey"], C["black"], C["in"]; y = 3.9
    P += [diesel(6, 4.4, 6.4, C, 1.9).T(0, TT, zd(55.4))]
    for e in (-1, 1):
        x0 = 1.9; P += [Y.grating(min(1.9, W(c, y) - x0 - 0.1), 2.3, C["iron"]).T(e * (x0 + min(1.9, W(c, y) - x0 - 0.1) / 2), y - 0.02, zd(c)) for c in np.arange(54.2, 63, 2.4)] + [bar((e * x0, y - 0.06, zd(c)), (e * (W(c, y) - 0.03), y - 0.06, zd(c)), 0.16, 0.1, k, 2) for c in np.arange(53.4, 63.6, 2.4)] + Y.rail([(e * x0, y, zd(53.4)), (e * x0, y, zd(63.0))], 150 + e, 0.3) + Y.ladder((e * 2.6, TT, zd(63.4)), (e * 2.6, y, zd(62.2)), 0.5)
        P += [refine(box(1.0, 0.4, 2.6, k), 1.3).T(e * 3.2, TT, zd(57.0)), refine(box(0.75, 1.0, 1.4, g), 1.1).T(e * 3.2, TT + 0.38, zd(56.6)), refine(lathe([(0.1, -0.5), (0.45, -0.45), (0.45, 0.4), (0.1, 0.5)], g, seg=12, axis="z"), 1.1).T(e * 3.2, TT + 0.85, zd(57.8)), refine(cyl(0.5, 0.5, 1.8, g, seg=12), 1.2).T(e * 3.3, TT, zd(61.0))]
    P += Y.pipes(PO, 65, ((5.2, 3.4, 0.1), (5.3, -3.4, 0.1), (3.0, 4.0, 0.08)), (56.0, 60.0)) + Y.cables(r, 14, PO + 0.5, 64, 3.6, lambda d: UPD(d) - 0.15) + [refine(box(2.0, 1.7, 0.3, n), 1.1).T(-2.4, y, zd(53.4))] + [cyl(0.11, 0.11, 0.08, C["brass"], seg=9).R(P2, 0, 0).T(-3.0 + 0.4 * i, y + 1.2, zd(53.4) - 0.2) for i in range(4)]
    return P


def rooms(T, r):
    """The cabins of the bridge house, galley, wheelhouse; ceiling battens and dunnage in the holds."""
    P = []; n, g, wd = C["in"], C["grey"], C["wood"]; y = UPD(31)
    for u, x, a, b, ds in ((y, 4.2, H0 + 0.2, H1 - 0.2, (28.4, 32.6)), (y + 2.32, 3.5, 26.0, 35.4, (29.0, 32.4))):
        for s in (-1, 1):
            P.append(Y.partition(a, b, 0.75, u - 0.04, 2.33, np.arange(a + 1.6, b - 1, 4.0), s, 170 + s + int(u), rot=0.06))
            for d in ds: P.append(corrode(wall((0.75, zd(d)) if s > 0 else (-x, zd(d)), (x, zd(d)) if s > 0 else (-0.75, zd(d)), u - 0.04, u + 2.28, [], n, 1.6), 0.06, 174 + int(d) + s + int(u), cell=2.4, fine=1.1))
            for d in (ds[0] - 1.6, ds[1] - 1.8, ds[1] + 1.6): T.put("bed", d, s * (x - 0.8), u + 0.03, 0.0); T.put("washstand", d + 1.0, s * 1.4, u + 0.03, s * P2)
        P += Y.cables(r, 8, a, b, x - 0.4, lambda d, u=u: u + 2.2) + [Y.wedge(a, b, u + 0.02, lambda d, x=x: x, 180 + int(u), 0.5, -1)]
    u = y + 4.66; T.put("liner_telegraph", 27.8, 1.2, u, math.pi); P += [cyl(0.2, 0.26, 0.9, g, seg=11).T(0, u, zd(27.8)), lathe([(0.42, -0.04), (0.5, 0), (0.42, 0.04)], wd, seg=16, axis="z").T(0, u + 1.05, zd(28.1)), tube([(0, u + 0.85, zd(27.8)), (0, u + 1.05, zd(28.1))], 0.06, g, seg=6), refine(box(1.4, 0.9, 0.9, wd), 1.0).T(-2.0, u, zd(30.4)), Y.wedge(26.6, 31.2, u + 0.02, lambda d: 2.95, 188, 0.4, -1)]
    for a, b in ((12.4, 25.0), (37.4, 52.4)):
        for s in (-1, 1): P += [refine(tube([(s * (W(d, h) - 0.42), h, zd(d)) for d in np.arange(a + 0.4, b - 0.2, 2.2)], 0.09, wd, seg=4), 3) for h in (2.2, 3.1, 4.0, 4.9)]
        for _ in range(26): d = r.uniform(a + 1, b - 1); u = r.uniform(1.4, 5.4); P.append(refine(box(r.uniform(0.15, 0.3), 0.08, r.uniform(1.2, 3.6), wd), 1.6).R(r.normal(0, 0.2), r.uniform(0, 6), 0).R(0, 0, -P2 + r.normal(0, 0.1)).T(-W(d, u) + r.uniform(0.35, 1.2), u, zd(d)))
        P += Y.ladder((2.9, TT, zd(a + 0.7)), (2.9, UPD(a) - 0.05, zd(a + 0.7)), 0.5)
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "winch", "cowl", "boat", "door", "window", "porthole", "binnacle", "skylight")
LAY = Lay(L, math.radians(-92), 0.0, L / 2, 300, trim=-0.012, warp=0.1); LAY.to = (6.0, 0.0)


def wreck():
    Y.mode(False); r = np.random.default_rng(1984); T, sand = Things(L, LAY, LAY.turn, OUT), Things(L, Lay(L, 0, 0, L / 2, 1, warp=0), _q(0.0, 0), OUT)
    h, i = Y.section(T, r, hull, SPEC, 0.0, L, -2, cut, ()); LAY.rest(h.v[(dist(h.v) > 12) & (dist(h.v) < 60) & (h.v[:, 1] < 6)], 0.7, 1.0); h.v, i.v = LAY(h.v), LAY(i.v); print("lift", round(LAY.lift, 2))
    g = Y.scraps(r, 10, 8, 66, (-9, 4.5), 700, 0.35, (0.8, 2.4), ("sup", "deck", "grey"), 0.7) + Y.scraps(r, 6, 8, 66, (9, 2.4), 740, 0.35, (0.8, 2.0), ("hull", "low"), 0.6)
    g += [Y.boom((-7, 0.35, zd(30)), (-14, 0.4, zd(37)), 0.13), refine(box(5.4, 0.16, 1.6, C["wood"]), 1.6).R(0, 0.5, 0.03).T(-8.5, 0.35, zd(44)), refine(box(5.4, 0.16, 1.6, C["wood"]), 1.6).R(0.04, -0.3, 0).T(-10.5, 0.35, zd(20))]
    g = keep(g); out = [("hull_section", h), ("interior", i), ("debris_field", g, "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], (T, sand)


# ── In 1984 ──────────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1983); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L - 0.02); P = Y.waterline(Y.waterline(Y.waterline(P[:3], WL - 0.35), lambda d: Y.deck_at(d) - 0.77), lambda d: Y.deck_at(d) + 0.07) + P[3:]
    P += [m for s in (-1, 1) for m in Y.name("HILMA HOOKER", 3.4, lambda d: UPD(d) + 0.95, 0.62, s, C["white"], 0.18, 0.2)]
    P += [tube([(0, fd(1) + 0.8, zd(0.9)), (0, fd(1) + 3.6, zd(0.8))], 0.05, C["grey"], seg=5), tube([(0, fd(70), zd(70.8)), (0, fd(70) + 3.2, zd(71.4))], 0.05, C["grey"], seg=5)]
    m = keep(P); m.c = np.clip(m.c * (0.93 + 0.07 * fbm(m.v, 0.12, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
