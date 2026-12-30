"""
The Antilla: whole (mode(True)) as she was in 1939, or as the wreck, in two parts on her port side off Aruba. Used by Q576959_antilla.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile after a photograph of 1939, not drawings: forecastle, five holds, the white house with the bridge at its fore end and the funnel, two masts and the light derrick posts, a low poop.
The wreck after an aerial photograph and divers' accounts: broken amidships, storms bringing down more of her every few years, the deck fallen in, the masts nearly along the seabed. Where
exactly she parted, how each part lies, the holes and all that is inside are approximate.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, wall
from yardkit import keep, screw, Fall, Lay
from warkit import Warship, steel_doors, lamp, turbines, P2, DARK

L, B, WL, MD = 121.4, 17.0, 6.9, 9.9
T1, T2, TT = 7.3, 4.5, 1.2                                          # the two 'tween decks, the ceiling of the holds
FCE, PO, H0, H1 = 14.0, 113.0, 57.0, 92.0
FM, AM = 43.0, 100.5
HATCH = [(17.0, 25.0, 2.9), (29.4, 39.0, 3.3), (46.8, 54.6, 3.2), (93.4, 98.6, 3.0), (102.6, 111.0, 2.9)]
ER = (62.0, 90.0, 3.4)
C_NEW = dict(hull=(0.05, 0.05, 0.055), low=(0.36, 0.12, 0.09), deck=(0.5, 0.41, 0.29), iron=(0.36, 0.3, 0.26), sup=(0.88, 0.87, 0.82), buff=(0.72, 0.55, 0.3), black=(0.06, 0.06, 0.065), grey=(0.45, 0.45, 0.43), wood=(0.45, 0.32, 0.19), fun=(0.78, 0.6, 0.3), brass=(0.62, 0.48, 0.2),
             glass=(0.1, 0.12, 0.14), white=(0.88, 0.87, 0.82), red=(0.65, 0.13, 0.1), shell=(0.5, 0.45, 0.25))
C_NEW["in"] = (0.8, 0.79, 0.72)
C_OLD = dict(hull=(0.45, 0.41, 0.34), low=(0.43, 0.33, 0.26), deck=(0.46, 0.4, 0.32), iron=(0.42, 0.37, 0.31), sup=(0.53, 0.5, 0.43), buff=(0.47, 0.42, 0.35), black=(0.33, 0.29, 0.24), grey=(0.45, 0.42, 0.36), wood=(0.37, 0.3, 0.21), fun=(0.47, 0.42, 0.34), brass=(0.48, 0.42, 0.26),
             glass=(0.16, 0.17, 0.17), white=(0.58, 0.56, 0.5), red=(0.46, 0.35, 0.28), shell=(0.44, 0.38, 0.24))
C_OLD["in"] = (0.54, 0.52, 0.45)
UPD = lambda d: float(Y.deck_at(d))
t1 = lambda d: T1 + 0.7 * (UPD(d) - MD); t2 = lambda d: T2
HX = [(a, b, w) for a, b, w in HATCH] + [ER]
SPEC = dict(top=UPD, bottom=TT, first=8, decks=[(t1, 7, 117), (t2, 9, 114), (TT, 13, 110)], holes=HX, bulks=[(8.5, 0.6, UPD, [t1]), (27.2, 0.6, UPD, [t1, TT]), (44.8, 0.6, UPD, [t1, TT]), (59.5, 0.6, UPD, [t1, TT]), (91.6, 0.6, UPD, [t1, TT]), (100.8, 0.6, UPD, [t1, t2]), (112.4, 0.6, UPD, [t1])],
            shafts=[(91.8, 109.0, 0.0, 2.9)], slim=0.035, web=26)


class Freighter(Warship):
    def guts(self, T, r, sp, a, b, lie=0, seed=100): return super().guts(T, r, SPEC, a, b, lie, seed) + [m for d0, d1, f in ((60, 91, machinery), (57, 92, rooms), (15, 112, holds)) if b > d0 and a < d1 for m in f(T, r, a, b)]


Y = Freighter(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: 5.6 * np.clip(1 - np.asarray(y, float) / 14.6, 0, 1) ** 1.1, rise=(0.88, 0.985, 6.4), sheer=(2.2, 0.8), ent=(34, 21), entp=(1.05, 0.68), enty=(2.0, 11.0),
              run=(0.68, 2.1, 0.22, 0.5), runy=(3.4, 7.8), bilge=(2.8, 1.4), full=(1.9, 8.0), end=6.6, rows=[0, 1.3, 2.7, 4.1, 5.5, 6.9, 8.3, 9.7, 11.3, 15.4], plate=7.0)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
fd = lambda d: UPD(d) + 2.35
raised = lambda d: d < FCE or d > PO
Y.top = lambda d: fd(d) + (0.95 if d < 9 else 0.05) if raised(d) else UPD(d) + (1.05 if d < H0 else 0.95)
Y.stations = [L - 0.02 - Y.end * q for q in (1.0, 0.72, 0.48, 0.28, 0.13, 0.04)]
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 1.2)[:, None], C["low"], np.where(((np.asarray(y) > Y.deck_at(d) + 0.6) & ((np.asarray(d) < FCE) | (np.asarray(d) > PO)))[:, None], C["white"], C["hull"]))
HOLES = ((22.0, 6.4, 2.6, 1.8, -1), (38.0, 8.0, 3.2, 1.7, -1), (52.0, 5.4, 2.4, 2.0, -1), (84.0, 7.4, 3.4, 1.9, -1), (97.0, 6.4, 2.6, 2.0, -1), (107.0, 7.8, 2.2, 1.4, -1), (30.0, 3.0, 2.4, 1.2, -1), (90.0, 2.8, 2.6, 1.2, -1))


def cut(p, s):
    """What storms and rust have opened, most of it on the side that looks up."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.4, 41, 3) - 0.5; return np.max([(1 - np.hypot((d - a) / u, (y - b) / v) + 1.6 * n) * 2 for a, b, u, v, e in HOLES if e == s] + [np.full(len(p), -9.0)], 0)


def fallen(p):
    """What is missing of the decks and houses of the wreck."""
    d = dist(p); return -1.0 + 5.2 * np.clip(fbm(p, 0.13, 57, 3) - 0.44, 0, 1) * (1 + 0.8 * sstep(6, 1.5, np.abs(d - 69))) * 3


def posts(d, h, w):
    y = UPD(d); return [m for e in (-1, 1) for m in (Y._pole([(e * w, y - 0.05 + h * q, zd(d)) for q in np.linspace(0, 1, 5)], np.linspace(0.3, 0.2, 5), C["buff"], 10), Y.boom((e * w, y + 1.0, zd(d + 0.5)), (e * (w - 0.4), y + (h * 0.75 if Y.NEW else 1.4), zd(d + 6.4)), 0.12))]


def mast(T, d, h):
    P = []; new = Y.NEW; y = UPD(d); k = C["buff"]; bend = (lambda q: 0.0) if new else (lambda q: 0.0085 * q * q); n = 10; P += [Y._pole([(bend(q), y - 0.05 + q, zd(d)) for q in np.linspace(0, h, n)], np.linspace(0.46, 0.24, n), k, 12)] + Y.ladder((0, y + 2.3, zd(d) + 0.6), (bend(9), y + 9, zd(d) + 0.52), 0.42)
    hc = 14.0; c = np.array([bend(hc), y + hc, zd(d)]); P += [F(box(5.2, 0.18, 0.9, k)).T(*c), F(box(5.2, 0.4, 0.14, k)).T(c[0], c[1] + 0.1, c[2] + 0.42)] + [bar((c[0] + e * 2.3, c[1], c[2]), (bend(hc - 2), c[1] - 2.0, c[2]), 0.16, 0.12, k, 2) for e in (-1, 1)]
    P += [refine(box(7.0, 2.3, 2.8, C["sup"]), 1.8).T(0, y - 0.05, zd(d)), refine(box(7.6, 0.2, 3.4, C["deck"]), 1.8).T(0, y + 2.16, zd(d))]
    for e in (-1, 1):
        for g in (-1, 1):
            a = np.array([e * 1.5, y + 3.0, zd(d + 0.8 * g)]); b = np.array([e * 1.9, y + 4.6, zd(d + 10.4 * g)]) if new else np.array([e * 2.0 + 1.6, y + 1.9 - 0.4 * e, zd(d + 9.6 * g)]); P.append(Y.boom(a, b, 0.17)); P += [tube([tuple(b), (c[0] + e * 1.8, c[1], c[2])], 0.03, C["black"], seg=3)] if new else []
            T.put("winch", d + 2.7 * g, e * 2.3, UPD(d + 2.7 * g), math.pi / 2, s=0.8)
        if new: P += [tube([(e * 1.0, c[1], c[2]), (e * (W(d + q, MD) - 0.05), UPD(d + q) + 0.9, zd(d + q))], 0.03, C["black"], seg=3) for q in (-2.4, 0.4, 3.0)]
    return P


def hull(T, r, a, b, cut=None):
    new = Y.NEW; P = Y.hull(a, b, 0.12, 21, cut=cut, cell=3.2); P += [Y.transom()] if b > L - 1 else []; g, k, s = C["grey"], C["black"], C["sup"]; on = lambda d, m=1.0: a + m < d < b - m; D = []
    u, v = max(3.0, a), min(L - 3, b); H = HATCH; D.append(Y.floor(u, v, UPD, lambda d: max(0.05, W(d, UPD(d)) - 0.05), H, C["deck"], step=2.4)); P += [] if new else Y.beams(u + 1, v - 1, UPD, 1.8, 0.3, holes=H)
    for p, q, w in HATCH: P += Y.coaming(p, q, w, UPD((p + q) / 2) - 0.03, 1.1) if on((p + q) / 2, 4) else []
    if a < 1:
        D.append(Y.floor(0.5, FCE, fd, lambda d: max(0.05, W(d, fd(d)) - 0.05), (), C["deck"], step=2.0)); P += [] if new else Y.beams(2, FCE, fd, 1.6, 0.2); P.append(Z(S.cross(FCE, UPD(FCE), fd(FCE), [] if new else [(-4.4, -3.5, UPD(FCE) + 0.15, fd(FCE) - 0.2), (3.5, 4.4, UPD(FCE) + 0.15, fd(FCE) - 0.2)], s), 0.12, 34))
        T.put("winch", 8.2, 0.0, fd(8.2), 0.0, s=0.9); T.put("capstan", 6.4, 1.6, fd(6.4) - (0 if new else 0.17), 0.0, s=0.85); T.put("capstan", 6.4, -1.6, fd(6.4) - (0 if new else 0.17), 0.0, s=0.85)
        for e in (-1, 1):
            T.put("anchor", 5.6, e * (W(5.6, 9.6) + 0.26), 8.2, 0.0, s=0.95); P += Y.rail(Y.edge(9.2, FCE - 0.1, fd, e, n=5), 36 + e, 0.5) + Y.ladder((e * 5.4, UPD(15), zd(15.6)), (e * 5.4, fd(FCE), zd(14.05)), 0.65) + [refine(tube([(e * 1.6, fd(6.4) + 0.5, zd(6.2)), (e * 1.7, fd(5) + 0.1, zd(4.8)), (e * 2.1, fd(4) + 0.08, zd(4.0))], 0.12, k, seg=6), 1.4)]
            for d in (3.6, 11.8): T.put("bitts", d, e * (W(d, fd(d) - 0.2) - 0.9), fd(d), 0.0, s=0.9)
            T.put("cowl", 12.6, e * 3.0, fd(12.6), 0.0, s=0.9); Y.row(T, 4.0, 13.4, lambda d: UPD(d) + 1.3, 2.3, s=(e,), sc=0.9)
    if b > L - 1:
        D.append(Y.floor(PO, L - 0.3, fd, lambda d: max(0.05, W(d, fd(d)) - 0.05), (), C["deck"], step=2.0)); P += [] if new else Y.beams(PO + 0.6, L - 2, fd, 1.6, 0.2); P.append(Z(S.cross(PO, UPD(PO), fd(PO), [] if new else [(-3.6, -2.7, UPD(PO) + 0.15, fd(PO) - 0.2), (2.7, 3.6, UPD(PO) + 0.15, fd(PO) - 0.2)], s), 0.12, 35)); T.put("capstan", 117.4, 0.0, fd(117.4), 0.0, s=0.9)
        for e in (-1, 1):
            P += Y.rail(Y.edge(PO + 0.1, L - 1.6, fd, e, n=8), 38 + e, 0.5); Y.row(T, PO + 1.2, 118.6, lambda d: UPD(d) + 1.3, 2.2, s=(e,), sc=0.9); T.put("bitts", 114.8, e * (W(114.8, fd(115) - 0.2) - 0.9), fd(114.8), 0.0, s=0.9); T.put("cowl", 114.0, e * 2.4, fd(114), 0.0, s=0.8)
        kk = C["low"]; sc = screw(2.45, 4 if new else 1, C["brass"])                         # on the wreck one blade is left
        P += [F(cyl(0.3, 0.62, 3.0, kk, seg=12)).R(P2, 0, 0).T(0, 2.9, zd(111.0)), sc.T(0, 2.9, zd(113.6)), F(box(0.45, 5.0, 0.7, kk)).T(0, 0.9, zd(111.0)), F(box(0.45, 0.45, 6.6, kk)).T(0, 0.05, zd(114.0)), F(box(0.45, 1.0, 6.0, kk)).T(0, 0.05, zd(108.5))] + Y.rudder(116.4, 0.4, 6.6, 2.9, t=0.2)
    for d in (28.0, 55.6, 92.4, 101.6):
        for e in (-1, 1): T.put("bitts", d, e * (W(d, MD) - 0.9), UPD(d), 0.0, s=0.9) if on(d, 3) else None
    for d in (16.2, 28.2, 112.2):
        for e in (-1, 1): T.put("cowl", d, e * 4.4, UPD(d), 0.0, s=0.95) if on(d, 3) else None
    P += mast(T, FM, 21.0) if on(FM, 9) else []; P += mast(T, AM, 19.5) if on(AM, 9) else []; P += posts(28.2, 9.0, 3.9) if on(28, 9) else []; P += posts(56.0, 9.5, 5.2) if on(56, 9) else []; P += posts(92.4, 9.0, 4.4) if on(92.4, 9) else []
    Y.row(T, max(a + 2, 58.0), min(b - 2, 91.0), lambda d: UPD(d) - 1.3, 2.6, sc=0.9, skip=lambda d, s: s < 0 and 79 < d < 89 and not Y.NEW)
    dk = D if new else [corrode(m, 0.16, 90 + i, cell=3.0, fine=1.2, cut=fallen) for i, m in enumerate(D)]
    return P + dk + (house(T, r, a, b) if b > H0 and a < H1 else [])


def house(T, r, a, b):
    """The white house: a long lower storey under the boat deck, the bridge at its fore end, the funnel."""
    P = []; new = Y.NEW; g, s, k = C["grey"], C["sup"], C["black"]; y = UPD(72) - 0.05; w = (0.6, 0.68, 1.45, 2.0); LV = ((57.6, 91.0, 6.7, y, y + 2.45, (62.0, 70.0, 78.0, 86.0), (56.6, 92.0, 8.4)), (59.0, 84.0, 5.9, y + 2.45, y + 4.85, (65.0, 73.0, 81.0), (58.0, 88.4, 7.6)), (59.6, 71.0, 5.2, y + 4.85, y + 7.2, (64.0, 69.0), (58.8, 72.0, 6.4)), (60.0, 67.0, 3.7, y + 7.2, y + 9.5, (65.4,), (59.4, 67.6, 4.0)))
    for i, (p, q, x, u, v, D, (e0, e1, ex)) in enumerate(LV):
        t = Things(L, T.lay, T.turn, T.outside); R = Y.house(t, p, q, x, u - 0.03, v, w if i < 3 else (0.8, 0.8, 1.45, 1.6), doors=D, fwin=w if i < 2 else (0.8, 0.8, 1.45, 1.1), bdoors=(-2.0, 2.0) if i < 2 else (0.0,), rot=0.14, seed=60 + 7 * i)
        fl = Y.floor(e0, e1, v, lambda d, ex=ex: min(ex, W(d, MD) - 0.03), () if new or i > 1 else ((ER[0] + 9, ER[1] - 8, 2.2),), C["deck"], step=2.0); R.append(fl if new else corrode(fl, 0.14, 100 + i, cell=2.6, fine=1.1, cut=fallen)); R += [] if new else Y.beams(p, q, v, 2.0, 0.18, x=lambda d, x=x: x, n=2, holes=[(ER[0] + 9, ER[1] - 8, 2.2)] if i < 2 else [])
        for e in (-1, 1): R += Y.rail([(e * (min(ex, W(d, MD)) - 0.1), v, zd(d)) for d in np.linspace(e0 + 0.2, e1 - 0.2, 10)], 91 + 3 * i + e, 0.45) + [tube([(e * (min(ex, W(d, MD)) - 0.12), u, zd(d)), (e * (min(ex, W(d, MD)) - 0.12), v, zd(d))], 0.06, s, seg=5) for d in np.arange(e0 + 0.8, e1, 3.6) if i < 3] + (Y.ladder((e * (x + 0.8), u, zd(q - 4.0)), (e * (x + 0.8), v, zd(q - 2.4)), 0.65) if i < 3 else [])
        P += R
        for n, E in t.I.items(): T.I.setdefault(n, []).extend(E)
    b2, br = y + 4.85, y + 7.2
    for e in (-1, 1):
        P += [refine(box(2.6, 0.12, 2.8, C["deck"]), 1.4).T(e * 7.4, br - 0.08, zd(61.4)), refine(box(4.6, 1.05, 0.08, s), 1.4).T(e * 6.4, br, zd(60.0)), refine(box(0.08, 1.05, 2.8, s), 1.4).T(e * 8.6, br, zd(61.4)), tube([(e * 8.4, br - 0.06, zd(62.0)), (e * 8.2, y + 2.4, zd(62.0))], 0.08, s, seg=5)]
        for d in (76.4, 83.4):
            P += [tube([(e * 6.5, b2 - 0.05, zd(d + q)), (e * 6.6, b2 + 1.8, zd(d + q)), (e * 6.9, b2 + 2.8, zd(d + q)), (e * 8.2, b2 + 3.0, zd(d + q))], 0.11, s, seg=6) for q in (-2.6, 2.6)]
            if new: T.put("boat", d, e * 6.5, b2 + 1.35, 0.0, s=0.92); P += [box(1.2, 0.8, 0.2, g).T(e * 6.5, b2, zd(d + q)) for q in (-1.9, 1.9)]
        T.put("cowl", 72.4, e * 3.2, b2, 0.0, s=1.05); T.put("cowl", 80.4, e * 3.0, b2, 0.0, s=1.0)
    if new: P += Y.funnel(75.6, b2 - 0.04, 1.85, 2.5, 8.6, 0.5, bands=((5.4, 6.2, k), (6.2, 7.0, C["white"]), (7.0, 7.8, C["red"]))); T.put("skylight", 82.0, 0.0, b2 + 0.8, 0.0, s=1.0); T.put("binnacle", 62.0, 0.0, y + 9.52, 0.0); P += [refine(box(4.4, 0.85, 5.6, s), 1.8).T(0, b2 - 0.03, zd(82.0)), tube([(0, y + 9.45, zd(64.6)), (0, y + 14.5, zd(64.8))], 0.1, C["buff"], seg=7)]
    else: P += [F(box(0.12, 0.85, 7.4, s)).T(e * 2.2, b2 - 0.03, zd(77.5)) for e in (-1, 1)] + [F(box(4.4, 0.85, 0.12, s)).T(0, b2 - 0.03, zd(d)) for d in (73.8, 81.2)]
    return P


# ── Inside ───────────────────────────────────────────────────────────────────
def pboiler(w, h, ln):
    """A high-pressure water-tube boiler: casing with its burners, the steam drum above, risers."""
    g, k = C["grey"], C["black"]; P = [refine(box(w, h * 0.72, ln, C["iron"]), 1.8).T(0, 0.3, 0), refine(cyl(0.62, 0.62, w * 0.96, g, seg=14), 1.8).R(0, 0, P2).T(w * 0.48, h * 0.86, 0), refine(box(w * 0.7, h * 0.35, ln * 0.6, g), 1.6).T(0, h * 0.72, -ln * 0.1)]
    P += [lathe([(0.5, 0), (0.5, 0.35), (0.3, 0.5), (0.12, 0.5), (0.1, 0.9), (0, 0.9)], k, seg=12, axis="z").T(x, y, ln / 2) for x in (-w * 0.28, 0, w * 0.28) for y in (h * 0.22, h * 0.45)] + [tube([(x, h * 0.86, 0.3), (x, h * 0.8, ln * 0.46), (x, h * 0.55, ln * 0.52)], 0.1, g, seg=5) for x in np.linspace(-w * 0.4, w * 0.4, 7)]
    return keep(P)


def machinery(T, r, a, b):
    """Two boilers, two turbo-generators, the electric motor on the shaft, switchgear: the plant of a turbo-electric ship."""
    P = []; g, k, n = C["grey"], C["black"], C["in"]; on = lambda d, m=1.5: a + m < d < b - m
    if on(65.0, 3): P += [pboiler(4.2, 6.6, 5.0).T(x, TT, zd(65.4)) for x in (-3.0, 3.0)]
    if on(75.6, 3): P += [turbines(C, 3.2, 3.2, 7.6).T(x, TT + 0.6, zd(76.0)) for x in (-3.8, 3.8)] + [refine(lathe([(0, -1.5), (1.15, -1.45), (1.2, 1.4), (0.8, 1.5), (0, 1.5)], g, seg=18, axis="z"), 1.8).T(x, TT + 2.0, zd(81.0)) for x in (-3.8, 3.8)] + [refine(box(2.4, 0.9, 3.0, k), 1.6).T(x, TT, zd(81.0)) for x in (-3.8, 3.8)]
    if on(87.4, 3): P += [refine(lathe([(0, -1.7), (1.9, -1.6), (2.05, -1.3), (2.05, 1.2), (1.9, 1.5), (0.5, 1.6), (0.5, 1.9), (0, 1.9)], g, seg=26, axis="z"), 1.8).T(0, 2.9, zd(87.6)), refine(box(3.4, 1.0, 3.2, k), 1.7).T(0, TT, zd(87.6))]
    for y in (4.4, 7.2):
        for e in (-1, 1):
            x0 = 4.6 if y > 5 else 5.6
            for c in np.arange(max(a + 1, 62.6), min(b - 1, 90), 3.0):
                q = min(1.9, W(c, y) - x0 - 0.15); P += [Y.grating(q, 2.95, C["iron"]).T(e * (x0 + q / 2), y - 0.02, zd(c)), bar((e * x0, y - 0.06, zd(c)), (e * (W(c, y) - 0.03), y - 0.06, zd(c)), 0.2, 0.12, k, 2)] if q > 0.5 else []
            u, v = max(a + 1, 62.4), min(b - 1, 90.2); P += Y.rail([(e * x0, y, zd(u)), (e * x0, y, zd(v))], 150 + e + int(y), 0.4) if v - u > 3 else []
    if on(83.0, 2): P += [refine(box(0.5, 2.0, 5.0, n), 1.6).T(-6.4, 4.42, zd(83.0))] + [cyl(0.14, 0.14, 0.09, C["brass"], seg=9).R(0, 0, P2).T(-6.06, 5.7 + 0.35 * (i % 2), zd(81.0 + 0.6 * i)) for i in range(8)]
    u, v = max(a + 1, 60.2), min(b - 1, 91.0); P += Y.pipes(u, v, ((8.8, 5.4, 0.16), (8.9, -5.4, 0.16), (6.2, 7.4, 0.12), (6.2, -7.4, 0.12)), ()) if v - u > 6 else []; P += Y.cables(r, int(v - u), u, v, 6.0, lambda d: UPD(d) - 0.2) if v > u else []
    return P


def rooms(T, r, a, b):
    P = []; n, g, wd = C["in"], C["grey"], C["wood"]; y = UPD(72)
    for u, x, p, q in ((y, 6.6, 58, 90.6), (y + 2.42, 5.8, 59.4, 83.6)):
        p_, q_ = max(p, a + 1.5), min(q, b - 1.5)
        if q_ - p_ < 6: continue
        for s in (-1, 1):
            m = Y.partition(p_, q_, 2.6, u - 0.04, 2.45, np.arange(p_ + 2, q_, 4.4), s, 170 + s + int(u), rot=0.16); P.append(corrode(m, 0.02, 171, cell=3.0, fine=1.3, cut=fallen))
            for d in np.arange(math.ceil(p_ / 4.4) * 4.4, q_, 4.4):
                P.append(corrode(wall((2.6, zd(d)) if s > 0 else (-x, zd(d)), (x, zd(d)) if s > 0 else (-2.6, zd(d)), u - 0.04, u + 2.4, [], n, 1.7), 0.14, 174 + int(d) + s + int(u), cell=2.6, fine=1.1, cut=fallen))
                if s > 0 or d % 8.8 < 1: T.put("bed", d + 1.4, s * (x - 0.9), u + 0.03, 0.0); T.put("washstand", d + 3.2, s * 3.2, u + 0.03, s * P2)
        P += Y.cables(r, int(q_ - p_), p_, q_, x - 0.6, lambda d, u=u: u + 2.3) + [Y.wedge(p_, q_, u + 0.02, lambda d, x=x: x, 180 + int(u), 0.8, 1)]
    if a < 60 and b > 66: u = y + 7.2; T.put("liner_telegraph", 61.6, 1.4, u, math.pi); T.put("liner_telegraph", 61.6, -1.4, u, math.pi); P += [cyl(0.24, 0.3, 0.95, g, seg=12).T(0, u, zd(61.8)), refine(box(1.8, 0.95, 1.1, wd), 1.1).T(-2.0, u, zd(65.8))]
    return P


def holds(T, r, a, b):
    """Cargo battens, ladders, fallen hatch boards and beams."""
    P = []; wd, k = C["wood"], C["black"]
    for p, q, w in HATCH:
        if not (a + 1 < p and q < b - 1): continue
        for s in (-1, 1): P += [refine(tube([(s * (W(d, h) - 0.44), h, zd(d)) for d in np.arange(p - 1, q + 1, 2.5)], 0.1, wd, seg=4), 3) for h in (2.4, 3.4, 5.4, 6.4, 8.4)]
        P += [m for y0, y1 in ((TT, T2), (T2, T1), (T1, MD)) for m in Y.ladder((w - 0.4, y0, zd(p - 0.3)), (w - 0.4, y1 + 0.1, zd(p - 0.3)), 0.5)]
        for _ in range(14): d = r.uniform(p, q); u = r.uniform(1.8, 9.0); P.append(refine(box(r.uniform(0.3, 0.6), 0.1, r.uniform(1.4, 3.4), wd if r.random() < 0.7 else k), 1.6).R(r.normal(0, 0.2), r.uniform(0, 6), 0).R(0, 0, P2 + r.normal(0, 0.15)).T(W(d, u) - r.uniform(0.35, 1.4), u, zd(d)))
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "anchor", "capstan", "winch", "cowl", "boat", "door", "window", "porthole", "binnacle", "skylight")
BR0, BR1 = 66.0, 71.0
FORE, AFT = Fall(L, math.radians(82), 0.10, 33.0, 300, trim=-0.012, warp=0.22), Fall(L, math.radians(72), -0.16, 96.0, 340, trim=0.014, warp=0.26)
FORE.to, AFT.to = (-7.0, 6.0), (-4.0, -12.0)


def _low(o, d, v): v[:, 1] = v[:, 1] * 0.86; return v


FORE.bend = AFT.bend = _low
LAY = FORE


def wreck():
    Y.mode(False); r = np.random.default_rng(1940); T = [Things(L, l, l.turn, OUT) for l in (FORE, AFT)]; sand = Things(L, Lay(L, 0, 0, L / 2, 1, warp=0), _q(0.0, 0), OUT); out = []
    for n, l, t, a, b, e in (("hull", FORE, T[0], 0.0, BR0, (BR0, 1)), ("stern", AFT, T[1], BR1, L, (BR1, -1))):
        h, i = Y.section(t, r, hull, SPEC, a, b, 2, cut, [e]); q = dist(h.v); l.rest(h.v[(q > 14) & (q < 108) & (h.v[:, 1] < 9)], 1.3, 1.2); l.on = 1; h.v, i.v = l(h.v), l(i.v); out += [(n + "_section", h), (n + "_inside", i)]
    print("lift", *[round(float(l.lift), 2) for l in (FORE, AFT)][:1]); print("lift2", round(float(AFT.lift), 2))
    g = Y.scraps(r, 30, BR0 - 7, BR1 + 9, (3, 8.0), 700, 0.5, (1.2, 5.0), ("hull", "deck", "sup"), 1.1) + Y.scraps(r, 14, 12, 58, (15, 4.0), 740, 0.4, (0.9, 3.6), ("sup", "deck", "grey"), 0.8) + Y.scraps(r, 14, 78, 112, (15, 4.0), 780, 0.4, (0.9, 3.6), ("sup", "deck", "hull"), 0.8) + Y.scraps(r, 8, 20, 110, (-17, 3.0), 820, 0.4, (0.9, 2.8), ("hull", "low"), 0.6)
    f = keep(Y.funnel(L / 2, 0, 1.85, 2.5, 7.4, 0, rot=0.24, pipe=False)); f.v[:, 0] *= 0.6; g.append(f.R(P2 - 0.08, 0, 0).R(0, 1.1, 0).T(17, 1.0, zd(74)))
    for x, d, w in ((9.0, 69.6, 0.4), (12.4, 66.4, 1.2)):                                       # the refrigerating plant: compressors with their flywheels, a coil
        m = keep([refine(box(1.3, 0.5, 2.6, C["black"]), 1.2)] + [lathe([(0.36, 0), (0.36, 1.0), (0.42, 1.05), (0.42, 1.2), (0, 1.25)], C["grey"], seg=12).T(0, 0.48, q) for q in (-0.6, 0.4)] + [lathe([(0.78, -0.1), (0.9, -0.1), (0.9, 0.1), (0.78, 0.1), (0.78, -0.1)], C["grey"], seg=20, axis="z").T(0, 0.95, 1.35)] + [bar((0, 0.95, 1.35), (0.82 * math.cos(t), 0.95 + 0.82 * math.sin(t), 1.35), 0.12, 0.1, C["grey"], 2) for t in np.linspace(0.3, 6.58, 6)[:-1]] + [cyl(0.09, 0.09, 1.2, C["grey"], seg=7).R(P2, 0, 0).T(0, 0.95, 0.3)]); g.append(m.R(0.1, w, 0.25).T(x, 0.25, zd(d)))
    out.append(("debris_field", keep(g), "loose"))
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], (*T, sand)


# ── In 1939 ──────────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1939); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L - 0.02); P = Y.waterline(Y.waterline(P[:3], WL - 1.2), lambda d: Y.deck_at(d) + 0.6) + P[3:]
    P += [m for s in (-1, 1) for m in Y.name("ANTILLA", 5.6, lambda d: UPD(d) - 1.0, 1.0, s, C["white"], 0.32, 0.2)]
    P += [tube([(0, fd(1) + 0.9, zd(1.0)), (0, fd(1) + 4.6, zd(0.8))], 0.06, C["buff"], seg=5), tube([(0, fd(120), zd(120.4)), (0, fd(120) + 4.4, zd(121.2))], 0.06, C["buff"], seg=5), tube([(0, UPD(FM) + 20.6, zd(FM)), (0, UPD(AM) + 19.2, zd(AM))], 0.025, C["black"], seg=3)]
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
