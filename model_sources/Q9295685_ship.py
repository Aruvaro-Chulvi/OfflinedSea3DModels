"""
Submarine I-400: whole as in 1945, or as the wreck off Oahu. Used by Q9295685_i400.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions (122 by 12 m) and the American photographs of 1945–46, not drawings: two pressure hulls side by side inside one broad outer hull, the hangar for three seaplanes on the deck, the catapult running to the bow, the
conning tower set off to port. The wreck after the published accounts of the dives of 2013 and later: the hull upright, the hangar and the conning tower torn off it. Where those pieces lie, the damage of the torpedoes and the inside are approximate.
"""
import math

import numpy as np

import nuke as N
import uboat as U
from carrierkit import gun
from hullkit import corrode, bar
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep
from subkit import Sub, foil
from warkit import P2, floatplane
from wreckkit import refine
from yardkit import keep, screw

L, B = 122.0, 12.0; NEW = dict(N.NEW); NEW.update(hull=(0.35, 0.36, 0.36), low=(0.3, 0.17, 0.14), sup=(0.37, 0.38, 0.38), deck=(0.4, 0.36, 0.3)); OLD = dict(N.OLD); [NEW.setdefault(k, v) or OLD.setdefault(k, w) for k, v, w in (("plane", (0.22, 0.3, 0.22), (0.4, 0.4, 0.36)), ("plane2", (0.55, 0.57, 0.55), (0.42, 0.42, 0.38)), ("glass", (0.1, 0.12, 0.14), (0.16, 0.17, 0.17)))]
RP, OX, UP = 2.75, 2.45, 1.05; P_ = N.build(L, 2 * RP, 14.0, 34.0, aft=0.75, blunt=0.5, tip=0.8, wall=0.05, new=NEW)
dk = lambda d: 8.3 + 1.9 * np.clip(1 - np.asarray(d, float) / 44, 0, 1) ** 1.6 - 0.9 * np.clip((np.asarray(d, float) - 82) / 40, 0, 1) ** 1.4
stem = lambda y: np.interp(np.asarray(y, float), [0, 1.0, 2.5, 5.0, 7.5, 10.4], [15.0, 9.0, 5.2, 2.6, 1.0, 0.0]); keel = lambda d: 4.0 * np.clip((np.asarray(d, float) - 92) / 30, 0, 1) ** 1.7
HA, HB, HR, HX, TD, TX = 40.0, 71.0, 2.1, -0.7, 57.0, 2.6; MODE = [True]


def outer(d, y=None):
    """Half width: the broad outer hull over the two pressure hulls, and above it the casing that carries the deck."""
    d = np.asarray(d, float); y = np.asarray(5.0 if y is None else y, float); ent = np.sin(np.clip((d - stem(y)) / 36, 0, 1) * P2) ** 0.85; run = np.sin(np.clip((L - d) / 42, 0, 1) * P2) ** 0.8; k = keel(d); top = 7.6 - 0.5 * np.clip((d - 80) / 42, 0, 1); mid = np.maximum(3.9, k + 1.2); lo = np.clip((mid - y) / (mid - k), 0, 1); hi = np.clip((y - mid) / (top - mid), 0, 1)
    hull = B / 2 * np.minimum(ent, run) * np.where(y < mid, np.sqrt(np.clip(1 - lo ** 2.9, 0, 1)), np.sqrt(np.clip(1 - hi ** 2.3, 0, 1))); ca = np.where((y > 5.4) & (y < dk(d) + 0.05), 3.5 * np.minimum(np.sin(np.clip((d - stem(y)) / 28, 0, 1) * P2) ** 0.7, np.clip((L + 1.5 - d) / 34, 0, 1) ** 0.6) * (1 - 0.08 * np.clip(y - 6.4, 0, 3)), 0); return np.maximum.reduce([hull, ca, np.full(np.broadcast(d, y).shape, 0.03)])


O = Sub(L, B, 8.6, 6.4, NEW, OLD, plate=5.6, rows=np.r_[0, np.linspace(0.6, 10.4, 19)], stem=stem); O.half = outer; O.keel = keel; O.top = lambda d: float(dk(d)); O.deck_at = dk; O.livery = lambda d, y: np.where((np.asarray(y) < 6.3)[:, None], O.C["low"], O.C["hull"])
Y0 = float(dk(TD))


def mode(new): O.mode(new); P_.mode(new); MODE[0] = new; return O.C, O.zd


def eat(m, seed, much=0.5, rot=0.05, cell=1.7, fine=0.7): return m if MODE[0] else corrode(refine(m, cell), rot, seed, cell=cell, fine=fine, cut=lambda p: (fbm(p, 0.35, seed, 3) - 0.5) * 5 - 1.7 + 1.3 * much, thick=0.04)


def hangar(C, open_=False):
    """The watertight hangar, its axis along z at the origin, the door ahead; hollow, with its ring frames, rails and racks."""
    n = HB - HA; h = n / 2; g = C["grey"]; o = lathe([(HR, h), (HR, -h + 1.4), (HR * 0.8, -h + 0.4), (HR * 0.4, -h), (0, -h - 0.05)], C["sup"], seg=34, axis="z"); q = o.v[o.f]; nn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); c = q.mean(1); o = o if (nn[:, :2] * c[:, :2]).sum() > 0 else N.flip(o); i = N.flip(Mesh(o.v * [0.965, 0.965, 0.995], o.f, np.tile(C["in"], (len(o.v), 1)))); P = [eat(o, 71, 0.55, cell=2.0), eat(i, 72, 0.55, cell=2.0)]
    P += [refine(tube([(1.03 * HR * math.cos(a), 1.03 * HR * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 29)], 0.07, C["sup"], seg=5), 2) for z in np.arange(-h + 1.6, h, 1.55)] + [lathe([(HR * 0.96, h - 0.1), (HR * 1.12, h - 0.1), (HR * 1.12, h + 0.15), (HR * 0.96, h + 0.15), (HR * 0.96, h - 0.1)], g, seg=34, axis="z")]
    door = keep([lathe([(0, 0.62), (HR * 0.6, 0.48), (HR * 0.95, 0.16), (HR * 1.1, 0), (HR * 1.1, -0.18), (0, -0.05)], C["sup"], seg=32, axis="z")]); P.append(door.R(0, -1.9, 0).T(-HR * 1.6 - 0.4, 0, h + 1.9) if open_ else door.T(0, 0, h + 0.2))
    if not MODE[0]: P += [refine(box(2.4, 0.08, n - 2, C["deck"]), 2.4).T(0, -1.55, 0)] + [refine(box(0.09, 0.12, n - 2, g), 2.5).T(x, -1.47, 0) for x in (-0.65, 0.65)] + [refine(box(0.35, 0.05, 4.0, g), 1.5).T(s * 1.45, y, z) for s in (-1, 1) for y in (-0.5, 0.5) for z in (-9, -2, 5, 11)] + [tube([(s * 0.4, 1.8, -h + 2), (s * 0.4, 1.8, h - 1)], 0.05, g, seg=5) for s in (-1, 1)]
    return keep(P)


def works(C):
    """What stands round and over the hangar: the platform with the light guns, the conning tower and bridge to port. The origin on the deck, amidships of the hangar."""
    new = MODE[0]; s, g, k = C["sup"], C["grey"], C["black"]; P = []; y = 4.35; z0 = O.zd(TD) - O.zd((HA + HB) / 2)
    ov = lambda a, l, t=1.0: (t * np.sign(math.sin(a)) * abs(math.sin(a)) ** 0.7, l * np.sign(math.cos(a)) * abs(math.cos(a)) ** 0.8); a = np.linspace(0, 2 * math.pi, 45)
    side = U.bulwark([(ov(q, 14.5, 2.7)[0] + 0.1, ov(q, 14.5, 2.7)[1] - 1.0) for q in a], -0.2, y, -0.02, s, bend=0.5); P.append(eat(side, 81, 0.6, cell=2.0)); fl = Mesh([(ov(q, 14.6, 2.75)[0] + 0.1, y, ov(q, 14.6, 2.75)[1] - 1.0) for q in a[:-1]] + [(0.1, y, -1.0)], [(44, i, (i + 1) % 44) for i in range(44)], C["deck"]); q = fl.v[fl.f[0]]; fl = fl if np.cross(q[1] - q[0], q[2] - q[0])[1] > 0 else N.flip(fl); P.append(eat(refine(fl, 1.8), 82, 0.6, cell=1.8))
    T3 = keep([m.T(x, 0, 0) for x in (-0.3, 0, 0.3) for m in [U.rifle(C, 2.4, 0.013, 0.05, 0.55, seg=6)]] + [cyl(0.5, 0.6, 0.85, g, seg=10).T(0, -1.0, 0), box(0.9, 0.35, 0.6, g).T(0, -0.25, -0.1)])
    for z, w in ((10.6, 0.1), (-8.2, math.pi), (-13.4, math.pi)): P += [T3.copy().R(0, w, 0).T(0.1, y + 1.0, z)] + (O.rail([(0.1 + 2.3 * math.cos(t), y, z + 1.7 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)], 5, 0.0, post=1.2) if new else [])
    tw = [(ov(q, 5.0, 1.5)[0] + TX, ov(q, 5.0, 1.5)[1] + z0) for q in a]; P += [eat(U.bulwark(tw, -0.2, 6.6, 0.0, s, bend=0.6), 84, 0.6, cell=1.6)]; f2 = Mesh([(x, 6.0, z) for x, z in tw[:-1]] + [(TX, 6.0, z0)], [(44, i, (i + 1) % 44) for i in range(44)], C["deck"]); q = f2.v[f2.f[0]]; f2 = f2 if np.cross(q[1] - q[0], q[2] - q[0])[1] > 0 else N.flip(f2); P.append(eat(refine(f2, 1.4), 85, 0.5, cell=1.5))
    P += [lathe([(0, -3.4), (1.0, -3.3), (1.15, -3.0), (1.15, 3.0), (1.0, 3.3), (0, 3.4)], g, seg=20, axis="z").T(TX, 4.0, z0 - 0.4), U.bulwark([(ov(q, 2.3, 1.45)[0] + TX, ov(q, 2.3, 1.45)[1] + z0 + 2.6) for q in np.linspace(-2.3, 2.3, 21)], 6.5, 8.0, 0.12, s, bend=0.5)]
    P += [refine(cyl(0.24, 0.16, (6.2 if new else 3.4) - 0.6 * i, g, seg=10), 1.6).T(TX, 6.0, z0 + 0.6 - 0.9 * i) for i in range(3)] + [box(1.1, 0.7, 0.12, k).T(TX, 9.4, z0 + 1.5), cyl(0.05, 0.05, 2.7, k, seg=6).T(TX, 6.8, z0 + 1.5), refine(tube([(TX + 0.4, 5.9, z0 - 3.4), (TX + 0.4, 8.0, z0 - 3.6), (TX + 0.4, 8.2, z0 - 4.2)], 0.3, g, seg=9), 1.4)]
    if new: P += [tube([(TX, 11.8, z0 + 0.4), (0, float(dk(6)) - Y0 + 0.4, O.zd(6) - O.zd((HA + HB) / 2))], 0.015, k, seg=3), tube([(TX, 11.4, z0 - 1), (0, float(dk(116)) - Y0 + 0.4, O.zd(116) - O.zd((HA + HB) / 2))], 0.015, k, seg=3)]
    return keep(P)


def catapult(C):
    """The rails of the catapult, rising towards the bow, and the crane folded along the port side."""
    P = []; zd = O.zd; h = lambda d: float(dk(d)) + 0.28 + 0.012 * (37 - d); g, k = C["grey"], C["black"]
    for x in (-0.62, 0.62): P.append(refine(bar((HX * 0.5 + x, h(37), zd(37)), (x, h(9), zd(9)), 0.34, 0.2, g), 3))
    P += [bar((HX * 0.5 * (d - 9) / 28 - 0.7, h(d) - 0.05, zd(d)), (HX * 0.5 * (d - 9) / 28 + 0.7, h(d) - 0.05, zd(d)), 0.18, 0.14, g) for d in np.arange(9.4, 37, 1.5)] + [box(1.6, 0.22, 1.9, g).T(-0.1, h(12), zd(12))]
    c = 2.75; P += [cyl(0.45, 0.55, 1.1, g, seg=12).T(c - 0.2, float(dk(36)) - 0.05, zd(36))]; y = lambda d: float(dk(d)) + 0.75
    for e in (-0.22, 0.22): P += [refine(tube([(c + e - 0.1, y(36), zd(36)), (min(c, O.W(25, float(dk(25)) - 0.1) - 0.4) + e, y(25), zd(25))], 0.08, g, seg=6), 2)]
    return P + [bar((c - 0.35, y(d), zd(d)), (c + 0.1, y(d + 0.8), zd(d + 0.8)), 0.06, 0.05, g) for d in np.arange(25.5, 35.5, 1.0)]


def tail(C, zd, guard=True):
    P = []; g = C["low"]; d = 111.0
    for s in (-1, 1):
        x = s * 2.7; P += [refine(tube([(s * 1.8, 2.9, zd(d - 16)), (x, 2.7, zd(d - 5)), (x, 2.7, zd(d))], 0.2, g, seg=10), 2), refine(tube([(x, 2.7, zd(d - 0.8)), (s * 0.8, 4.2, zd(d - 1.3))], 0.18, g, seg=7), 1.4), lathe([(0.3, -0.7), (0.34, 0.3), (0.18, 0.9)], g, seg=12, axis="z").T(x, 2.7, zd(d)), screw(1.4, 3, C["brass"], hub=0.26).T(x, 2.7, zd(d + 1.05))]
        f = refine(foil(3.2, 2.4, 1.6, 0.3, g, 0.4, 0.15), 1.2); P.append((f if s > 0 else N.flip(f.S(-1, 1, 1))).T(s * 0.3, 3.1, zd(d + 4.6))); f = refine(foil(2.6, 2.2, 1.7, 0.26, g, 0.2), 1.2); P.append((f if s > 0 else N.flip(f.S(-1, 1, 1))).T(s * (float(O.half(13.0, 4.6)) - 0.05), 4.6, zd(12.0)))
    return P + [refine(foil(4.0, 2.7, 2.1, 0.3, g), 1.2).R(0, 0, -P2).T(0, 5.2, zd(d + 6.6)), refine(box(0.36, 1.2, 6.0, g), 1.8).T(0, 2.8, zd(d + 2.6))]


def outside(cut, rot, seed):
    C = O.C; new = MODE[0]; P = O.hull(0.02, L - 0.02, rot, seed, cut=cut, cell=2.6, fine=1.0); f = O.floor(0.15, L - 0.1, lambda d: float(dk(d)), lambda d: O.W(d, float(dk(d)) - 0.02), (), C["deck"], step=1.5); return P + [f if new else corrode(f, rot * 1.6, seed + 5, cell=2.0, fine=0.9, cut=(lambda p: cut(p, 1)) if cut else None, thick=0.05)]


def fitted(C, zd):
    y = lambda d: float(dk(d)); return [U.gun(C, 5.6, 0.14, 0.05, h=1.15).R(0, math.pi, 0).T(0, y(82), zd(82))] + [cyl(0.28, 0.38, 0.6, C["grey"], seg=12).T(0, y(d), zd(d)) for d in (5.5, 106)] + [box(0.16, 0.22, 0.7, C["grey"]).T(s * (O.W(d, y(d) - 0.05) - 0.3), y(d), zd(d)) for s in (-1, 1) for d in (7, 18, 78, 94, 112)] + [lathe([(0.6, 0), (0.6, 0.12), (0, 0.16)], C["deck"], seg=18).T(1.6 if d < 40 else 0, y(d), zd(d)) for d in (22, 77, 90, 99)]


def wreck():
    """The hull upright; the hangar lying off her starboard side, the conning tower with its platform to port, both torn from the deck. Two holes of torpedoes."""
    C, zd = mode(False); r = np.random.default_rng(400); wide = [(47, -1.2, 5.0, 3.4), (74, -1.0, 4.4, 3.0), (30, 1.1, 1.8, 1.2)]; mid = (HA + HB) / 2; scar = [(58, 14.5, 2.0)]
    def cut(p, s):
        d = O.dist(p); g = np.full(len(p), -9.0); a = np.arctan2(p[:, 0] / 1.6, p[:, 1] - 4.2)
        for h, t, u, v in wide: g = np.maximum(g, (1.15 - np.hypot((d - h) / u, (a - t) * 5.0 / v) + 1.2 * (fbm(p, 0.6, 63, 3) - 0.5)) * 1.3)
        for h, u, w in scar: g = np.maximum(g, np.where(p[:, 1] > dk(d) - 0.5, (1 - np.hypot((d - h) / u, (p[:, 0] - 0.2) / w) + 0.9 * (fbm(p, 0.35, 67, 3) - 0.5)) * 2, -9))
        return np.maximum(g, (fbm(p, 0.22, 55, 3) - 0.63) * 9)
    ph = []; g = []
    for s in (-1, 1):
        q = N.shell(P_, 16, 104, 41 + s, lambda p, s=s: N.spots(P_, [(h, t, u * 0.8, v * 0.8) for h, t, u, v in wide if (t < 0) == (s < 0)], 63, 1.2)(p), 0.02, n=30, step=1.7, cell=2.6, fine=1.0); q.v += [s * OX, UP, 0]; ph.append(q); I = []
        for a, b, kind in ((18, 32, "machinery"), (32, 48, "operations"), (48, 62, "operations"), (62, 80, "engine"), (80, 98, "machinery")): I += [N.guts(P_, r, a + 0.1, b - 0.1, kind, 1, 100 + a, decks=(1.5,) if kind != "engine" else (1.0,), k=0.5)] + P_.wallat(b, [(0.0, 2.6, 0.38, 0.85)], 60 + b, C["in"])
        q = keep(I); q.v += [s * OX, UP, 0]; g.append(q)
    rb = [tube([(s * max(O.W(d, y) - 0.1, 0.05), y, zd(d)) for y in np.linspace(6.2, float(dk(d)) - 0.05, 5)], 0.06, C["black"], seg=4) for d in np.arange(6, 116, 1.8) for s in (-1, 1)] + [bar((-O.W(d, float(dk(d)) - 0.1) + 0.06, float(dk(d)) - 0.14, zd(d)), (O.W(d, float(dk(d)) - 0.1) - 0.06, float(dk(d)) - 0.14, zd(d)), 0.14, 0.09, C["black"], 3) for d in np.arange(6, 116, 1.8)]
    h = keep(outside(cut, 0.05, 21) + ph + tail(C, zd) + fitted(C, zd) + catapult(C) + rb); g = keep(g); lay = N.put(P_, 61, 0.09, 0.0, 0, 0, 1, trim=0.0, warp=0.12); lay.rest(h.v, 1.6, 0.5); h.v, g.v = lay(h.v), lay(g.v); out = [("hull", h), ("inside", g)]
    H = hangar(C, True); H.v[:, 1] += 0.18 * np.sin(H.v[:, 2] * 0.2); H.R(0.015, 0.42, 0.7).T(-19.0, HR - 0.5, 9.0); W = works(C); W.R(0, 0, -1.05).R(0, -0.3, 0).T(17.5, 0, -8.0); W.T(0, -np.percentile(W.v[:, 1], 1.0) - 0.5, 0); out += [("hangar", H), ("conning_tower", W)]
    D = N.debris(P_, r, (-26, 26, -56, 58), 50, 60, 40) + O.scraps(r, 26, 4, 116, (9, 6), 700, 0.1, (0.8, 3.4), ("hull", "deck", "low"), 0.8); out.append(("debris_field", keep(D), "loose")); return N.report(out), [], []


def sail():
    C, zd = mode(True); m = (HA + HB) / 2; P = outside(None, 0, 1) + tail(C, zd) + fitted(C, zd) + catapult(C) + [hangar(C).T(HX, Y0 + HR + 0.05, zd(m)), works(C).T(0, Y0, zd(m)), floatplane(C, 12.3, 10.6).T(-0.1, float(dk(24)) + 0.75, zd(24.5))]
    P += [O.paint(d, d + 1.3, lambda q, y=y: float(dk(q)) - y - 0.24, lambda q, y=y: float(dk(q)) - y, s, C["black"], 0.014, 0.6) for s in (-1, 1) for y, a, b in ((0.5, 5, 114), (1.1, 12, 104)) for d in np.arange(a, b, 2.4)]
    return N.weathered(P)
