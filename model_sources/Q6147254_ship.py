"""
USS Grunion (SS-216): the wreck and the boat of 1942. Used by Q6147254_uss_grunion.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

A Gato-class fleet submarine after her published dimensions (95.0 by 8.3 m) and photographs of 1942. The wreck after the published accounts (ROV of 2007, survey of 2018): burst inwards by the pressure, some 15 m of the bow broken
off (it lies a good way off: here it is drawn close by), the guards of the screws and the limber holes in place, the stern planes still set to dive. How she lies, the exact damage and what is inside are approximate.
"""
import math

import numpy as np

import nuke as N
import uboat as U
from hullkit import corrode, bar
from meshkit import Mesh, box, cyl, lathe, tube, crumple, fbm, sstep
from subkit import Sub, ring, foil
from warkit import P2
from wreckkit import refine
from yardkit import keep, both, screw

L, B = 95.0, 8.3; NEW = dict(N.NEW); NEW.update(hull=(0.3, 0.31, 0.33), low=(0.26, 0.27, 0.29), sup=(0.33, 0.34, 0.36), deck=(0.36, 0.34, 0.31))
CY, RP = 3.05, 2.45; P_ = N.build(L, 2 * RP, 9.0, 30.0, aft=0.75, blunt=0.5, tip=0.9, wall=0.05, new=NEW); UP = CY - RP; BREAK = 15.5
dk = lambda d: 7.05 + 1.45 * np.clip(1 - np.asarray(d, float) / 34, 0, 1) ** 1.7 - 0.75 * np.clip((np.asarray(d, float) - 60) / 35, 0, 1) ** 1.4
stem = lambda y: np.interp(np.asarray(y, float), [0, 0.8, 2.0, 4.0, 6.5, 8.6], [11.0, 6.6, 3.9, 1.9, 0.7, 0.0]); keel = lambda d: 3.1 * np.clip((np.asarray(d, float) - 72) / 23, 0, 1) ** 1.6


def outer(d, y=None):
    """Half width: the round outer hull with its saddle tanks, and over it the narrow casing that carries the deck."""
    d = np.asarray(d, float); y = np.asarray(4.0 if y is None else y, float); ent = np.sin(np.clip((d - stem(y)) / 27, 0, 1) * P2) ** 0.85; run = np.sin(np.clip((L - d) / 33, 0, 1) * P2) ** 0.8; k = keel(d); top = 6.1 - 0.4 * np.clip((d - 60) / 35, 0, 1); mid = np.maximum(3.2, k + 1.2); lo = np.clip((mid - y) / (mid - k), -9, 1); hi = np.clip((y - mid) / (top - mid), -9, 1)
    e = np.where(y < mid, np.sqrt(np.clip(1 - np.clip(lo, 0, 1) ** 2.2, 0, 1)), np.sqrt(np.clip(1 - np.clip(hi, 0, 1) ** 2.0, 0, 1))); hull = B / 2 * np.minimum(ent, run) * e; ca = np.where((y > 4.2) & (y < dk(d) + 0.05), 2.45 * np.minimum(np.sin(np.clip((d - stem(y)) / 24, 0, 1) * P2) ** 0.7, np.clip((L + 1.5 - d) / 26, 0, 1) ** 0.6) * (1 - 0.09 * np.clip(y - 5.2, 0, 3)), 0); return np.maximum.reduce([hull, ca, np.full(np.broadcast(d, y).shape, 0.03)])


O = Sub(L, B, 7.3, 4.9, NEW, N.OLD, plate=5.2, rows=np.r_[0, np.linspace(0.5, 8.6, 17)], stem=stem); O.half = outer; O.keel = keel; O.top = lambda d: float(dk(d)); O.deck_at = dk; O.livery = lambda d, y: np.where((np.asarray(y) < 4.6)[:, None], O.C["low"], O.C["hull"])
SD = 39.0; MODE = [True]


def mode(new): O.mode(new); P_.mode(new); MODE[0] = new; return O.C, O.zd


def tower(C, bare=0.0, seed=9):
    """The covered fairwater of 1942: the conning tower inside, the bridge, the after gun platform, the shears."""
    new = MODE[0]; y = 7.0; P = []; s, g = C["sup"], C["grey"]; a = np.linspace(0, 2 * math.pi, 41); f = lambda q: (1.45 * np.sign(math.sin(q)) * abs(math.sin(q)) ** 0.8 * (1 - 0.12 * max(-math.cos(q), 0)), 5.6 * math.copysign(abs(math.cos(q)) ** 0.85, math.cos(q)) if math.cos(q) > 0 else 5.0 * math.copysign(abs(math.cos(q)) ** 0.85, math.cos(q)))
    w = U.bulwark([f(q) for q in a], y - 0.5, y + 3.0, 0.02, s, bend=0.62); front = lambda p: p[:, 2] > 0.6; up = U.bulwark([f(q) for q in np.linspace(-1.9, 1.9, 29)], y + 2.9, y + 4.2, 0.1, s, bend=0.5)
    if not new: cut = lambda p: (fbm(p, 0.5, seed, 3) - 0.5) * 5 - 1.4 + 2.4 * bare; w, up = (corrode(refine(q, 1.0), 0.07, seed + i, cell=1.3, fine=0.6, cut=cut, thick=0.04) for i, q in enumerate((w, up)))
    P += [w, up]; ct = lathe([(0, 0), (1.05, 0.0), (1.22, 0.25), (1.22, 4.6), (1.05, 4.85), (0, 4.85)], g, seg=22, axis="z").T(0, y + 0.95, -2.2); P.append(refine(ct, 1.2) if not new else ct)
    fl = refine(Mesh([(f(q)[0] * 0.97, y + 2.55, f(q)[1] * 0.97) for q in a[:-1]] + [(0, y + 2.55, 0)], [(40, i, (i + 1) % 40) for i in range(40)], C["deck"]), 1.4); fl = fl if fl.v[fl.f][:, :, 1].size and np.cross(fl.v[fl.f[0, 1]] - fl.v[fl.f[0, 0]], fl.v[fl.f[0, 2]] - fl.v[fl.f[0, 0]])[1] > 0 else N.flip(fl); P.append(fl if new else corrode(fl, 0.12, seed + 5, cell=1.3, fine=0.6, cut=lambda p: (fbm(p, 0.5, seed + 6, 3) - 0.5) * 5 - 1.5 + 1.4 * bare, thick=0.04))
    P += [refine(cyl(0.34, 0.2, 4.6, g, seg=12), 1.6).T(0, y + 2.4, z) for z in (0.9, -0.5)] + [refine(box(0.5, 1.6, 1.5, g), 1.2).T(0, y + 2.5, 0.2)] + [tube([(e * 0.95, y + 2.5, 0.2), (e * 0.2, y + 5.6, 0.2)], 0.07, g, seg=6) for e in (-1, 1)] + [refine(cyl(0.11, 0.09, 2.6 if new else 0.5, C["black"], seg=9), 1.4).T(0, y + 6.9, z) for z in (0.9, -0.5)]
    P += [lathe([(0.45, 0), (0.45, 0.1), (0.14, 0.25), (0.11, 1.1)], g, seg=10).T(0, y + 2.55, -3.9), U.rifle(C, 1.8, 0.02, 0.06, 0.35, seg=8).R(0, math.pi, 0).T(0, y + 3.65, -3.9)]
    if new: P += O.rail([(x * 1.36, y + 2.55, z) for x, z in ((1, -0.9), (1, -3.2), (0.6, -4.6), (-0.6, -4.6), (-1, -3.2), (-1, -0.9))], 5, 0.0, post=1.0) + [cyl(0.03, 0.02, 3.4, C["black"], seg=5).T(0.7, y + 3.2, -1.2)] + [box(0.25, 0.22, 0.05, C["black"]).T(x, y + 3.75, 5.55 - abs(x) * 0.32) for x in (-0.6, -0.2, 0.2, 0.6)]
    return keep(P)


def tail(C, zd, dive=0.0, guard=True):
    P = []; g = C["low"]; d = 86.0
    for s in (-1, 1):
        x = s * 2.35; P += [refine(tube([(s * 1.3, 2.35, zd(d - 13)), (x, 2.3, zd(d - 4)), (x, 2.3, zd(d))], 0.17, g, seg=10), 1.8), refine(tube([(x, 2.3, zd(d - 0.7)), (s * 0.7, 3.6, zd(d - 1.1))], 0.15, g, seg=7), 1.2), refine(tube([(x, 2.3, zd(d - 0.7)), (s * 0.35, 2.4, zd(d - 1.1))], 0.15, g, seg=7), 1.2), lathe([(0.26, -0.6), (0.3, 0.3), (0.16, 0.8)], g, seg=12, axis="z").T(x, 2.3, zd(d)), screw(1.25, 4, C["brass"], hub=0.26).T(x, 2.3, zd(d + 0.95))]
        if guard: P += [refine(tube([(s * float(O.half(d - 5, 4.6)), 4.6, zd(d - 5)), (s * 3.5, 4.3, zd(d - 1.0)), (s * 3.55, 4.2, zd(d + 1.0)), (s * float(O.half(91, 4.8)), 4.7, zd(d + 5))], 0.12, g, seg=7), 1.6), refine(tube([(s * 3.52, 4.25, zd(d)), (s * 2.0, 4.6, zd(d))], 0.09, g, seg=6), 1.2)]
        f = refine(foil(2.6, 1.9, 1.3, 0.24, g, 0.3, dive), 1.0); P.append((f if s > 0 else N.flip(f.S(-1, 1, 1))).T(s * 0.25, 2.75, zd(d + 4.2)))
    return P + [refine(foil(2.9, 2.0, 1.6, 0.24, g), 1.0).R(0, 0, -P2).T(0, 4.3, zd(d + 5.6)), refine(box(0.3, 1.0, 4.5, g), 1.4).T(0, 2.3, zd(d + 2.2))]


def bow_planes(C, zd, out=True):
    P = []
    for s in (-1, 1): f = refine(foil(2.5, 1.9, 1.5, 0.22, C["low"], 0.15), 1.0); f = f if s > 0 else N.flip(f.S(-1, 1, 1)); f = f if out else f.R(0, 0, s * 1.35); P.append(f.T(s * (float(O.half(9.5, 6.2)) - 0.05), 6.2, zd(8.6)))
    return P


def marks(C, zd):
    P = [O.paint(d, d + 0.62, lambda q, y=y: float(dk(q)) - y - 0.2, lambda q, y=y: float(dk(q)) - y, s, C["black"], 0.014, 0.6) for s in (-1, 1) for y, a, b, st in ((0.45, 4, 90, 1.15), (0.95, 9, 82, 1.15)) for d in np.arange(a, b, st) if not 33 < d < 45]
    return P


def outside(cut, rot, seed):
    C = O.C; new = MODE[0]; P = O.hull(0.02, L - 0.02, rot, seed, cut=cut, cell=2.4, fine=0.9); wd = lambda d: O.W(d, float(dk(d)) - 0.02); f = O.floor(0.15, L - 0.1, lambda d: float(dk(d)), wd, (), C["deck"], step=1.4)
    return P + [f if new else corrode(f, rot * 1.6, seed + 5, cell=1.8, fine=0.8, cut=(lambda p: cut(p, 1)) if cut else None, thick=0.05)]


def fitted(C, zd, new):
    y = lambda d: float(dk(d)); P = [U.gun(C, 3.9, 0.076, 0.05, h=1.0).R(0, 0 if new else 0.3, 0).T(0, y(29), zd(29))] + [cyl(0.24, 0.32, 0.5, C["grey"], seg=12).T(0, y(d), zd(d)) for d in (10, 80)] + [box(0.14, 0.2, 0.6, C["grey"]).T(s * (O.W(d, y(d) - 0.05) - 0.25), y(d), zd(d)) for s in (-1, 1) for d in (6, 16, 26, 56, 70, 84)] + [lathe([(0.52, 0), (0.52, 0.1), (0, 0.14)], C["deck"], seg=18).T(0, y(d), zd(d)) for d in (19, 31.5, 58, 66, 77)]
    return P


def wreck():
    C, zd = mode(False); r = np.random.default_rng(216); out = []; e = [(BREAK, 1)]; wide = [(27, 0.9, 2.6, 1.6), (52, -1.0, 3.4, 1.9), (69, 0.7, 2.6, 1.4), (60, 1.5, 1.8, 1.2)]
    def bits(ends, seed):
        def cut(p, s):
            d = O.dist(p); g = np.full(len(p), -9.0); row = np.floor(p[:, 1] / 1.6)
            for q, k in ends: g = np.maximum(g, k * (d - q) + 2.0 * (((np.sin(row * 12.99 + q) * 43758.5) % 1) - 0.5) + 4.2 * (fbm(p, 0.4, seed, 3) - 0.5))
            a = np.arctan2(p[:, 0], p[:, 1] - CY)
            for h, t, u, v in wide: g = np.maximum(g, (1.15 - np.hypot((d - h) / u, (a - t) * 3.4 / v) + 1.2 * (fbm(p, 0.7, 63, 3) - 0.5)) * 1.3)
            return np.maximum(g, (fbm(p, 0.24, seed + 4, 3) - 0.6 - 0.12 * (p[:, 1] < 3)) * 9)
        return cut
    crush = lambda v: np.c_[v[:, 0] * (1 + 0.07 * np.exp(-((L / 2 - v[:, 2] - 52) / 8) ** 2)), v[:, 1] - np.clip((v[:, 1] - 2.6) / 4.4, 0, 1.2) * (1.5 * np.exp(-((L / 2 - v[:, 2] - 53) / 7) ** 2) + 0.9 * np.exp(-((L / 2 - v[:, 2] - 70) / 6) ** 2) + 0.7 * np.exp(-((L / 2 - v[:, 2] - 25) / 5) ** 2)), v[:, 2]]
    # the main part, open where the bow broke off
    m = [(BREAK, -1)]; ph = N.shell(P_, BREAK - 3, 90, 41, lambda p: np.maximum(N.torn(P_, m, 43, 2.0)(p), N.spots(P_, wide, 63, 1.2)(p)), 0.02, n=36); ph.v[:, 1] += UP; decks = (1.35,)
    g = []
    for a, b, kind in ((BREAK, 24, "machinery"), (24, 38, "operations"), (38, 48, "operations"), (48, 58, "machinery"), (58, 72, "engine"), (72, 84, "machinery")): g += [N.guts(P_, r, a + 0.1, b - 0.1, kind, 1, 100 + a_, decks=decks if kind != "engine" else (0.9,), ends=m if a == BREAK else (), k=0.62) for a_ in [int(a)]] + P_.wallat(b, [(0.0, 2.3, 0.38, 0.85)], 60 + int(b), C["in"])
    # frames between the two hulls, under the casing
    rb = [tube([(s * max(O.W(d, y) - 0.08, 0.05), y, zd(d)) for y in np.linspace(5.0, float(dk(d)) - 0.05, 5)], 0.05, C["black"], seg=4) for d in np.arange(BREAK + 1, 90, 1.5) for s in (-1, 1)] + [bar((-O.W(d, float(dk(d)) - 0.1) + 0.05, float(dk(d)) - 0.12, zd(d)), (O.W(d, float(dk(d)) - 0.1) - 0.05, float(dk(d)) - 0.12, zd(d)), 0.12, 0.08, C["black"], 3) for d in np.arange(BREAK + 1, 90, 1.5)]
    g = keep(g); g.v[:, 1] += UP; h = keep(outside(bits(m, 51), 0.05, 21) + [ph, tower(C, 0.45).T(0, 0, zd(SD))] + tail(C, zd, 0.35) + [x for x in fitted(C, zd, False) if x.v[:, 2].max() < zd(BREAK + 4)] + rb); h = Mesh(h.v, h.f[h.v[h.f][:, :, 2].min(1) < zd(BREAK) + 3.2], h.c)
    lay = N.put(P_, 55, 0.22, 0.0, 0, -6, 1, trim=0.0, warp=0.12)
    for q in (h, g): q.v = crush(q.v)
    lay.rest(h.v, 1.5, 0.5); h.v, g.v = lay(h.v), lay(g.v); out += [("hull", h), ("inside", g)]
    b = [(BREAK - 0.5, 1)]; h = keep(outside(bits(b, 71), 0.05, 31) + bow_planes(C, zd, True) + [x for x in fitted(C, zd, False)[1:] if len(x.v) and x.v[:, 2].min() > zd(BREAK - 1)]); h = Mesh(h.v, h.f[h.v[h.f][:, :, 2].min(1) > zd(BREAK) - 2.5], h.c); ph = N.shell(P_, 7.0, BREAK + 2, 45, N.torn(P_, b, 47, 1.6), 0.02, n=36); ph.v[:, 1] += UP; g = keep([lathe([(0.3, 0), (0.3, 6.4)], C["grey"], seg=14, axis="z").T(x, y, zd(9.6)) for x in (0.55, -0.55) for y in (4.0, 3.0, 2.0)] + [refine(box(0.3, 0.3, 5, C["grey"]), 1.5).T(x, 1.3, zd(12)) for x in (-0.8, 0.8)]); h = keep([h, ph, g]); lay = N.put(P_, 8, -0.75, 1.0, 26, 52, 5, trim=0.0); lay.rest(h.v, 0.9, 0.8); h.v = lay(h.v); out.append(("bow_section", h))
    A = (4, 11, -48, 54); D = N.debris(P_, r, A, 46, 60, 40) + O.scraps(r, 22, 4, 90, (7, 5), 700, 0.1, (0.8, 3.2), ("hull", "deck", "low"), 0.8); out.append(("debris_field", keep(D), "loose")); return N.report(out), [], [N.rim(26, 52, 1.0, 6, 9, 0.8, 3)]


def sail():
    C, zd = mode(True); P = outside(None, 0, 1); P += [tower(C).T(0, 0, zd(SD))] + tail(C, zd) + bow_planes(C, zd) + marks(C, zd) + fitted(C, zd, True)
    P += [tube([(0, 8.6, zd(1.0)), (0, 12.6, zd(SD) + 0.9)], 0.015, C["black"], seg=3), tube([(0, 12.4, zd(SD) - 0.5), (0, float(dk(92)) + 0.2, zd(92))], 0.015, C["black"], seg=3)] + [O.paint(d, d + 0.9, y, y + 0.55, s, C["black"], 0.014, 0.6) for s in (-1, 1) for d, y in ((3.4, 4.1), (3.6, 3.0), (3.9, 1.9), (91.6, 4.6), (91.6, 3.7))]
    P += [refine(bar((x, float(dk(a)) + 0.012, zd(a)), (x, float(dk(b)) + 0.012, zd(b)), 0.02, 0.04, C["black"]), 4) for x in (-1.5, -0.9, -0.3, 0.3, 0.9, 1.5) for a, b in zip(np.arange(10, 86, 4.0), np.arange(14, 90, 4.0)) if O.W(b, float(dk(b)) - 0.05) > abs(x) + 0.1 and O.W(a, float(dk(a)) - 0.05) > abs(x) + 0.1 and not (b > 33 and a < 45)]
    return N.weathered(P)
