"""
USS Monitor: the wreck and the ironclad of 1862. Used by Q857891_uss_monitor.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published sizes (54.6 by 12.6 m, turret 6.1 by 2.7 m) and wartime photographs. The wreck after NOAA's descriptions: upside down, the raft on the sand and the lower hull on top; the turret, engine, condenser and screw
recovered (1998-2002), so the stern is open; the pilot house inverted near the bow; bags of grout shoring the port side since 2000; the hull falling in. Exact damage and what is inside are approximate. Nothing of the sixteen lost is shown.
"""
import math

import numpy as np

from hullkit import corrode, bar
from meshkit import Mesh, box, cyl, lathe, tube, crumple, fbm, sstep
from warkit import Warship, P2
from wreckkit import refine, torn_plate, bent_frame
from yardkit import keep, both, screw, Lay
import nuke

L, B, HB, HT = 54.6, 12.6, 2.15, 3.65; TUR = 25.0
NEW = dict(hull=(0.16, 0.165, 0.17), low=(0.3, 0.13, 0.1), deck=(0.2, 0.205, 0.21), sup=(0.17, 0.175, 0.18), grey=(0.24, 0.24, 0.25), black=(0.07, 0.07, 0.08), iron=(0.22, 0.22, 0.23), wood=(0.42, 0.32, 0.2), brass=(0.4, 0.34, 0.22), cloth=(0.7, 0.66, 0.56)); NEW["in"] = (0.7, 0.68, 0.6)
OLD = dict(hull=(0.42, 0.36, 0.28), low=(0.43, 0.35, 0.26), deck=(0.4, 0.34, 0.26), sup=(0.42, 0.36, 0.29), grey=(0.38, 0.34, 0.28), black=(0.29, 0.24, 0.19), iron=(0.36, 0.31, 0.25), wood=(0.33, 0.26, 0.18), brass=(0.42, 0.38, 0.26), cloth=(0.5, 0.47, 0.4)); OLD["in"] = (0.42, 0.37, 0.3)
Y = Warship(L, B, HB, 3.2, NEW, OLD, rows=[0, 0.14, 0.7, 1.3, 1.8, 2.2], plate=3.4); C, zd, dist = Y.C, Y.zd, Y.dist
A0, A1 = 8.4, 47.5


def half(d, y=None):
    """The lower hull: a flat bottom, straight sloping sides, both ends sharp."""
    d = np.asarray(d, float); y = np.asarray(HB if y is None else y, float); k = np.clip(y / HB, 0, 1.05); u = np.clip((d - (A0 + 1.6 * (1 - k))) / 12.5, 0, 1); w = np.clip((A1 - 2.5 * (1 - k) - d) / 13.5, 0, 1); return np.maximum((2.75 + 2.45 * k) * np.sin(u * P2) ** 0.8 * np.sin(w * P2) ** 0.8 * np.sqrt(np.clip(y / 0.14, 0, 1)), 0.01)


Y.half = half; Y.keel = lambda d: np.zeros_like(np.asarray(d, float)); Y.deck_at = lambda d: HB + 0 * np.asarray(d, float); Y.top = lambda d: HB; Y.livery = lambda d, y: np.tile(np.asarray(C["low"], float), (len(np.atleast_1d(y)), 1)); Y.past_stem = lambda p: np.full(len(p), -9.0)
raft = lambda d: np.maximum(B / 2 * np.minimum(1 - np.clip((13.5 - np.asarray(d, float)) / 13.5, 0, 1) ** 2.1, 1 - np.clip((np.asarray(d, float) - L + 13.0) / 13.0, 0, 1) ** 2.3), 0.02); rw = lambda d: float(raft(d))


def band(y0, y1, off0, off1, col, cut=None, seed=1, inner=None, n=1):
    """A strip all round the raft between two heights; inner: the flat ring from the hull out to the side, at y0."""
    ds = np.unique(np.r_[0.02, 0.15, 0.4, np.arange(0.9, L - 0.9, 0.9), L - 0.4, L - 0.15, L - 0.02]); P = []
    for s in (-1, 1):
        v = [(s * (rw(d) + off0 + (off1 - off0) * k / n), y0 + (y1 - y0) * k / n, zd(d)) for d in ds for k in range(n + 1)] if inner is None else [(s * ((1 - k / 3) * min(float(inner(d)), rw(d)) + k / 3 * rw(d)), y0, zd(d)) for d in ds for k in range(4)]; m_ = n if inner is None else 3
        f = np.array([t for i in range(len(ds) - 1) for j in range(m_) for q in [i * (m_ + 1) + j] for t in ((q, q + m_ + 1, q + 1), (q + 1, q + m_ + 1, q + m_ + 2))]); m = Mesh(v, f if s > 0 else f[:, ::-1], col); m = m if inner is None else nuke.flip(m); P.append(m if Y.NEW else corrode(refine(m, 1.3), 0.05, seed + s, cell=1.6, fine=0.7, cut=(lambda p, s=s: cut(p, s)) if cut else None, thick=0.09))
    return P


def boat(cut=None, sk=None):
    new = Y.NEW; P = Y.hull(A0, A1, 0.09, 21, cut=sk, cell=1.8, fine=0.8); dk = lambda p: cut(p, 1) if cut else None; f = Y.floor(0.1, L - 0.1, HT, rw, (), C["deck"], step=1.6); P.append(f if new else corrode(f, 0.08, 31, cell=1.8, fine=0.8, cut=dk, thick=0.08))
    P += band(HB, HT, 0.0, 0.0, C["hull"], cut, 41, n=2) + band(HB, HB, 0, 0, C["hull"], cut, 45, inner=lambda d: half(d, HB) - 0.05)
    for i in range(1, 5): P += band(HB + 0.02, HT - 0.02, 0.02 * i, 0.02 * i, C["hull"], (lambda p, s, i=i: np.maximum(cut(p, s) if cut else -9, (fbm(p, 0.25, 50 + i, 3) - 0.62 + 0.05 * i) * 7)), 50 + i) if not new and i in (3,) else []
    P += [q for q in band(HT - 0.02, HT + 0.03, 0.06, 0.0, C["iron"], cut, 61)] if new else []
    P += [bar((s * (rw(d) - 0.02), HT - 0.08, zd(d)), (s * min(float(half(d, HB)), rw(d) - 0.3), HB + 0.1, zd(d)), 0.2, 0.1, C["black"]) for d in np.arange(3, L - 3, 1.2) for s in (-1, 1) if not new and rw(d) > 1.5 and not (cut and cut(np.array([[s * rw(d), 3.0, zd(d)]]), s)[0] > -0.6)]
    return P


def turret():
    """The turret of iron plates, its two ports and the muzzles of the Dahlgren guns; foot at y = 0, guns to +z."""
    r, h = 3.05, 2.74; k = C["black"]; P = [lathe([(r, 0), (r, h * 0.5), (r, h), (r - 0.22, h), (r - 0.22, h - 0.12), (0, h - 0.12)], C["sup"], seg=64), lathe([(r + 0.1, 0), (r + 0.1, 0.12), (r, 0.14)], C["iron"], seg=64)]
    for i in range(20):
        a = 2 * math.pi * (i + 0.5) / 20; P.append(box(0.05, h - 0.15, 0.03, k).T(0, 0.12, r).R(0, a, 0)); P += [lathe([(0.035, 0), (0.025, 0.03), (0, 0.035)], C["iron"], seg=6, axis="z").T(e * 0.13, y, r).R(0, a, 0) for e in (-1, 1) for y in np.arange(0.3, h, 0.36)]
    for x in (-0.95, 0.95):
        a = math.asin(x / r); P += [box(0.62, 0.92, 0.05, k).T(x, 0.85, math.cos(a) * r - 0.01), lathe([(0.14, 0.6), (0.27, 0.62), (0.29, 0.5), (0.25, 0.3), (0.29, -0.4)], C["iron"], seg=16, axis="z").T(x, 1.3, math.cos(a) * r - 0.15), lathe([(0.14, 0.59), (0.13, 0.2), (0, 0.2)], (0.02, 0.02, 0.02), seg=12, axis="z").T(x, 1.3, math.cos(a) * r - 0.15)]
    P += [box(0.09, 0.12, 2 * math.sqrt(max((r - 0.25) ** 2 - x * x, 0.1)), C["iron"]).T(x, h - 0.08, 0) for x in np.arange(-2.6, 2.7, 0.4)]
    q = [(1.02 * r * math.sin(a), 1.02 * r * math.cos(a)) for a in np.linspace(0, 2 * math.pi, 17)[:-1]]; P += [tube([(x, h - 0.05, z), (x, h + 2.0, z)], 0.03, C["iron"], seg=5) for x, z in q[::2]] + [tube([(q[i][0], h + e, q[i][1]), (q[(i + 1) % 16][0], h + e, q[(i + 1) % 16][1])], 0.02, C["iron"], seg=4) for i in range(16) for e in (0.55, 1.05)]
    aw = lathe([(0, h + 2.75), (r * 0.5, h + 2.42), (r + 0.1, h + 1.98)], C["cloth"], seg=16); return keep(P + [both(aw), tube([(0, h - 0.1, 0), (0, h + 2.8, 0)], 0.045, C["wood"], seg=6)])


def pilot():
    """The pilot house: bars of iron laid like logs, a slit to look through."""
    P = [box(2.0, 0.28, 0.24, C["iron"]).T(0, 0.31 * i + (0.02 if i > 2 else 0), e * 0.75) for i in range(4) for e in (-1, 1)] + [box(0.24, 0.28, 1.74, C["iron"]).T(e * 0.88, 0.31 * i + (0.02 if i > 2 else 0), 0) for i in range(4) for e in (-1, 1)]; return keep(P + [box(2.0, 0.06, 1.75, C["sup"]).T(0, 1.25, 0)])


def boiler():
    P = [refine(box(2.7, 2.35, 3.2, C["grey"]), 0.9), refine(cyl(1.35, 1.35, 3.2, C["grey"], seg=20).R(P2, 0, 0), 1.0).S(1, 0.5, 1).T(0, 2.25, -1.6)]; P += [box(0.75, 0.6, 0.06, C["black"]).T(x, y, 1.62) for x in (-0.75, 0.75) for y in (0.25, 1.15)] + [lathe([(0, 0.1), (0.12, 0.09), (0.16, 0)], C["brass"], seg=9, axis="z").T(x, 1.95, 1.6) for x in (-0.3, 0.3)] + [tube([(e * 1.36, 0.5, -1.5), (e * 1.36, 0.5, 1.5)], 0.06, C["black"], seg=6) for e in (-1, 1)]; return keep(P)


def wreck():
    Y.mode(False); r = np.random.default_rng(1862); out = []
    def gone(p, s): d = dist(p); return 3.2 * (fbm(p, 0.28, 71, 3) - 0.5) - 1.15 + (1.9 * sstep(37, 45, d) if s > 0 else 0.55 * sstep(40, 48, d)) - 0.5 * sstep(10, 0, d)
    def skin(p, s): d = dist(p); return 4.0 * (fbm(p, 0.3, 73, 3) - 0.5) - 0.75 + 2.4 * sstep(34.5, 39.5, d) + 0.55 * sstep(27, 21, d)
    h = boat(gone, skin); D = [d for d in np.arange(A0 + 1, 41, 0.92)]; P = []; k = C["black"]
    for d in D:                                                                          # the ribs, longer lived than the plates
        for s in (-1, 1):
            if float(half(d, 0.7)) < 0.4 or (d > 36 and r.random() < 0.5): continue
            w = [(s * max(float(half(d, y)) - 0.09, 0.05), y, zd(d)) for y in (0.14, 0.7, 1.4, HB)]; P += [bar(a, b, 0.17, 0.09, k) for a, b in zip(w[:-1], w[1:])]
        w = float(half(d, 0.14)) - 0.1; P += [bar((-w, 0.1, zd(d)), (w, 0.1, zd(d)), 0.2, 0.09, k, 2)] if w > 0.3 and d < 38 else []
    P += [refine(box(2 * rw(d) - 0.6, 0.34, 0.26, C["wood"]), 1.8).T(0, HT - 0.38, zd(d)) for d in np.arange(6, 47, 1.35)] + [refine(tube([(x, 0.22, zd(a)), (x, 0.22, zd(b))], 0.11, k, seg=6), 2) for x in (-1.3, 0, 1.3) for a, b in ((13, 37),)]
    P += Y.bulk(27.5, 0.12, HT - 0.4, [(-0.55, 0.55, 1.3, 3.2)], 9, C["in"], 0.1) + Y.bulk(15.0, 0.12, HT - 0.4, [(-0.5, 0.5, 1.3, 3.2)], 10, C["in"], 0.12) + [corrode(refine(box(0.05, 2.9, 11, C["in"]), 1.0), 0.16, 12 + s, cell=1.3, fine=0.6).T(s * 1.7, 0.4, zd(21.2)) for s in (-1, 1)]
    P += [boiler().R(0, 0, math.pi).T(s * 1.75, 3.2, zd(32.5 + s * 0.4)) for s in (-1, 1)] + [refine(tube([(-3.2, 2.7, zd(30.4)), (0, 2.5, zd(30.2)), (3.2, 2.7, zd(30.4))], 0.2, C["grey"], seg=9), 1.2)] + [tube([(x, 2.95, zd(a)), (x * 0.9, 2.95, zd(b))], 0.07, C["grey"], seg=6) for x in (-3.4, -2.6, 2.7, 3.5) for a, b in ((12.5, 26), (28, 38))]
    P += [refine(tube([(0, 1.0, zd(38.5)), (0, 1.0, zd(45.8))], 0.13, C["grey"], seg=9), 1.5), refine(box(0.22, 0.9, 5.2, C["low"]), 1).T(0, 0.9, zd(44.6)), Y.drift(9.5, 46, lambda d: HT - 0.12, lambda d: rw(d) - 0.7, 22, -0.32, step=1.1)] + Y.cables(r, 10, 12, 36, 3.0, lambda d: 3.2, (0.2, 0.7))
    lay = Lay(L, math.pi - 0.09, 0.0, 27, 1862, trim=0.022, warp=0.16); h, g = keep(h), keep(P); crumple(h, 0.12, 0.3, 11, sstep(L / 2 - 20, L / 2 - 42, h.v[:, 2] * 1.0)); lay.rest(h.v, 0.45, 2.0); h.v, g.v = lay(h.v), lay(g.v); out += [("hull", h), ("inside", g)]
    D = [pilot().R(0.12, 0.5, math.pi - 0.1).T(6.4, 1.15, zd(8.5))]                      # inverted, near the bow
    for i in range(46):                                                                 # the bags of grout under the port side
        q = lathe([(0, -0.52), (0.2, -0.46), (0.3, -0.2), (0.31, 0.2), (0.2, 0.46), (0, 0.52)], (0.55, 0.53, 0.47), seg=8, axis="z").S(1.25, 0.7, 1); c = i % 23; D.append(q.R(0, P2 + r.normal(0, 0.15), 0).T(-5.3 - 0.35 * (i // 23) + r.normal(0, 0.1), 0.12 + 0.36 * ((i * 7) % 3), zd(33 + c * 0.62)))
    D += [m.T(0, -0.25, 0) for m in Y.scraps(r, 40, 32, 56, (0.0, 6.5), 300, 0.35, (0.8, 2.8), ("hull", "deck", "low"), 0.9)] + Y.scraps(r, 14, 0, 32, (0.0, 11), 500, 0.12, (0.7, 2.2), ("hull", "low", "iron"), 0.8) + [refine(box(0.3, 0.3, r.uniform(1.5, 4), C["wood"]), 1).R(r.normal(0, 0.08), r.uniform(0, 6), 0).T(r.normal(0, 7), 0.02, zd(r.uniform(28, 58))) for _ in range(16)]
    out.append(("debris_field", keep(D), "loose"))
    for n, q, *_ in out: print(n, len(q.f), q.v.min(0).round(1), q.v.max(0).round(1))
    return out, [], []


def sail():
    Y.mode(True); P = boat(); y = HT; k = C["black"]; P.append(Mesh([(-2.8, 0.13, zd(A0 + 9)), (2.8, 0.13, zd(A0 + 9)), (2.8, 0.13, zd(A1 - 9)), (-2.8, 0.13, zd(A1 - 9))], [(0, 2, 1), (0, 3, 2)], C["low"]))
    for d in np.arange(2.6, L - 1.5, 2.35): P.append(refine(box(2 * rw(d) - 0.1, 0.02, 0.06, k), 2.5).T(0, y, zd(d)))                                                  # the joints between the plates of the deck and of the side
    for i, x in enumerate(np.arange(-5.4, 5.5, 0.9)): ds = [d for d in np.arange(1, L - 1, 0.5) if rw(d) > abs(x) + 0.15]; P.append(refine(box(0.06, 0.02, ds[-1] - ds[0], k), 3).T(x, y, zd((ds[0] + ds[-1]) / 2)))
    for s in (-1, 1): P += [tube([(s * (rw(d) + 0.012), HB + 0.05, zd(d)), (s * (rw(d) + 0.012), HT - 0.04, zd(d))], 0.03, k, seg=4) for d in np.arange(2, L - 1.5, 1.2)]
    P += [turret().R(0, 0.9, 0).T(0, y, zd(TUR)), pilot().T(0, y, zd(9.5)), lathe([(1.0, 0), (0.95, 0.05), (0, 0.06)], k, seg=18).T(0, y, zd(4.6)), lathe([(0.12, 0), (0.12, 0.5), (0.2, 0.55), (0.2, 0.65), (0, 0.7)], C["iron"], seg=10).T(0, y, zd(6.6))]
    P += [q for s in (-1, 1) for q in (box(0.95, 1.85, 1.1, C["sup"]).T(s * 0.85, y, zd(37.5)), box(1.05, 0.1, 1.2, C["iron"]).T(s * 0.85, y + 1.8, zd(37.5)), box(0.8, 1.3, 0.8, C["sup"]).T(s * 0.85, y, zd(42.0)), box(0.9, 0.08, 0.9, C["iron"]).T(s * 0.85, y + 1.28, zd(42.0)))]
    P += [m for d in (13.5, 16.5, 19.5, 31, 34) for s in (-1, 1) for m in (lathe([(0.24, 0), (0.24, 0.05), (0.18, 0.05), (0, 0.03)], C["iron"], seg=14).T(s * 2.3, y, zd(d)),)] + [m for d, w in ((15.0, 0.5), (32.6, 0.55)) for m in (box(2 * w, 0.07, 2 * w, C["iron"]).T(0, y, zd(d)),)]
    P += [tube([(0, y, zd(52.5)), (0, y + 4.4, zd(52.9))], 0.045, C["wood"], seg=6), tube([(0, y, zd(1.8)), (0, y + 2.6, zd(1.5))], 0.04, C["wood"], seg=6)] + [cyl(0.1, 0.13, 0.35, C["iron"], seg=9).T(s * (rw(d) - 0.7), y, zd(d)) for s in (-1, 1) for d in (6, 14, 40, 48)]
    P += [screw(1.37, 4, C["brass"], hub=0.26).T(0, 1.35, zd(48.4)), refine(tube([(0, 1.35, zd(41)), (0, 1.35, zd(48.3))], 0.15, C["low"], seg=9), 2), refine(box(0.25, 1.6, 6.0, C["low"]), 1.5).T(0, 0.6, zd(44.6)), refine(box(0.18, 2.1, 1.9, C["low"]), 1).T(0, 0.35, zd(50.3)), refine(box(0.3, 0.2, 9.0, C["low"]), 2).T(0, 0.15, zd(47)), cyl(0.09, 0.09, 1.8, C["black"], seg=8).T(0, 1.9, zd(49.6))]
    m = keep(P); m.c = np.clip(m.c * (0.93 + 0.1 * fbm(m.v, 0.12, 3)[:, None]), 0, 1); print("sailing", len(m.f)); return m
