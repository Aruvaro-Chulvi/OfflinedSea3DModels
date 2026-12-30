"""
The Mars of 1564: whole (mode(True)) under sail, or as the broken hull at 75 m north of Öland. Used by Q31357_mars.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

No plans survive: 48 m, about 13.7 m in the beam, high castles, more than a hundred guns. The wreck after the published photomosaic and descriptions: a great
piece of the side, some 35 m, with its wales and a row of square gunports, its outside upwards; the lower hull and the other side under it; beside it a heap of
hundreds of timbers, guns and carriages; the fore part blown away. How the pieces lie on one another, and the space between them, is approximate.
"""
import math

import numpy as np

from hullkit import _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, tear
from yardkit import Lay, keep
from woodkit import Copies, timber, spar, bent, crow, rope, anchor, quat, relief, P2
from sailwarkit import Warship, Heap, World, lantern, pieces

L, B, WL, MD = 48.0, 13.7, 4.6, 6.9
C_NEW = dict(hull=(0.44, 0.29, 0.15), low=(0.3, 0.22, 0.14), upper=(0.62, 0.42, 0.2), wale=(0.13, 0.1, 0.08), deck=(0.6, 0.48, 0.32), rib=(0.4, 0.28, 0.17), rail=(0.2, 0.3, 0.5), trim=(0.78, 0.6, 0.2), spar=(0.58, 0.42, 0.24), rope=(0.3, 0.25, 0.17), cloth=(0.88, 0.83, 0.7),
             iron=(0.13, 0.12, 0.12), black=(0.05, 0.045, 0.04), glass=(0.1, 0.14, 0.17), red=(0.55, 0.13, 0.08), blue=(0.14, 0.27, 0.52), gold=(0.86, 0.66, 0.2), white=(0.85, 0.82, 0.74))
C_NEW["in"] = (0.5, 0.36, 0.22)
C_OLD = dict(hull=(0.36, 0.29, 0.2), low=(0.34, 0.28, 0.2), upper=(0.37, 0.3, 0.2), wale=(0.29, 0.235, 0.16), deck=(0.4, 0.33, 0.23), rib=(0.38, 0.3, 0.19), rail=(0.38, 0.31, 0.2), trim=(0.4, 0.33, 0.22), spar=(0.4, 0.32, 0.21), rope=(0.28, 0.24, 0.17), cloth=(0.45, 0.41, 0.33),
             iron=(0.24, 0.19, 0.14), black=(0.2, 0.17, 0.13), glass=(0.13, 0.14, 0.13), red=(0.38, 0.27, 0.18), blue=(0.35, 0.3, 0.21), gold=(0.42, 0.35, 0.22), white=(0.42, 0.38, 0.3))
C_OLD["in"] = (0.37, 0.3, 0.2)
MAIN = (5.95, list(np.arange(8.6, 45, 3.3)), 0.95, 0.9, 1.15); UPPER = (8.0, list(np.arange(12.2, 30, 3.3)), 0.7, 0.68, 0.85); CASTLE = (10.4, [33.4, 36.2, 39.0, 41.8, 44.6], 0.6, 0.6, 0.7); FORE = (10.3, [3.4, 6.0, 8.6], 0.6, 0.6, 0.7)
Y = Warship(L, B, MD, WL, C_NEW, C_OLD, tiers=[(0, 10.5, MD + 2.5), (0, 6.0, MD + 4.7), (30.5, L, MD + 2.5), (37.0, L, MD + 4.8), (43.0, L, MD + 6.9)], rows=[MAIN, UPPER, CASTLE, FORE], rail=1.15,
            stem=lambda y: 5.2 * np.clip(1 - np.asarray(y, float) / 9.0, 0, 1) ** 1.7, post=lambda y: 1.9 * np.clip(1 - np.asarray(y, float) / 8.0, 0, 1), sheer=(1.1, 1.7), bow=(14.0, 9.0, 0.95, 0.55), bowy=(1.0, 6.0), stern=(16.0, 12.0, 0.04, 0.62, 1.1, 0.8), sterny=(2.6, 6.8),
            bilge=3.6, full=(1.9, 3.6), tumble=(5.6, 14.0, 0.34), rise=(0.9, 1.0, 0.3), strake=0.44, wales=((4.75, 5.1), (6.65, 7.0), (8.75, 9.05)), wale=0.13)
C, zd, dist = Y.C, Y.zd, Y.dist


def livery(d, y):
    r = Y.r_of(d, y); k = np.where((r < WL - 0.2)[:, None], C["low"], np.where((r > MD + 2.2)[:, None], C["upper"], C["hull"])); w = np.zeros(len(r), bool)
    for a, b in Y.wales: w |= (r > a) & (r < b)
    k = np.where(w[:, None], C["wale"], k)
    if Y.NEW: g = r - MD; band = ((g > 3.35) & (g < 3.62)) | ((g > 5.55) & (g < 5.85)); k = np.where((band & ((d > 30) | (d < 11)))[:, None], C["blue"], k)
    return k


Y.livery = livery


# ── In 1564 ──────────────────────────────────────────────────────────────────
def frame():
    c = C["low"] if Y.NEW else C["rib"]; return [timber([(0, float(y), zd(float(Y.stem(y)) - 0.2)) for y in np.linspace(0.0, 11.0, 14)], 0.45, 0.7, c, up=(0, 0, 1)), timber([(0, -0.2, zd(d)) for d in (5.0, 24, L - 1.9)], 0.5, 0.6, c), timber([(0, float(y), zd(L - float(Y.post(y)) + 0.16)) for y in np.linspace(-0.5, 7.4, 6)], 0.45, 0.5, c, up=(0, 0, 1))]


def stern():
    P = []; z = lambda y: zd(L - float(Y.post(y))) - 0.03; bk = lambda m: Mesh(m.v * [-1, 1, -1], m.f, m.c); g, b = C["gold"], C["blue"]; W = lambda y: float(Y.skin(L, y, 1))
    for y, n in ((9.9, 5), (12.4, 4)): P += Y.glass_(y, n, 0.62, 0.85, W(y) - 0.85, g, C["glass"], C["white"])
    P += [box(2 * W(y), 0.2, 0.22, g).T(0, y, z(y) - 0.06) for y in (8.35, 9.4, 11.6, 14.1, 16.3)] + [box(2 * W(y) - 0.3, h, 0.06, b).T(0, y, z(y) - 0.02) for y, h in ((8.6, 0.75), (11.1, 0.45), (13.6, 0.45), (14.35, 1.9))]

    def crowns(q, k):                                                 # the three crowns of Sweden
        for cx, cy in ((1.0, 0.45), (3.0, 0.45), (2.0, 1.35)):
            q.rectangle([(cx - 0.36) * k, (cy + 0.2) * k, (cx + 0.36) * k, (cy + 0.36) * k], fill=255)
            for i in (-1, 0, 1): x = cx + 0.27 * i; q.polygon([((x - 0.13) * k, (cy + 0.2) * k), ((x + 0.3 * 0.5 * i) * k, (cy - 0.24) * k), ((x + 0.13) * k, (cy + 0.2) * k)], fill=255); q.ellipse([(x + 0.13 * i - 0.08) * k, (cy - 0.36) * k, (x + 0.13 * i + 0.08) * k, (cy - 0.2) * k], fill=255)
    P.append(bk(relief(crowns, 4.0, 1.9, 0.16, g, 54)).T(0, 15.3, z(15.3) - 0.05)); P += [lantern(1.9, g, (0.8, 0.72, 0.45)).T(0, Y.top(L) + 0.05, zd(L + 0.2))]
    zz = lambda y: zd(L - float(Y.post(y)) + 0.45); P += [timber([(0, y, zz(y) - q) for y, q in ((-0.3, 0.75), (2.5, 0.65), (5.0, 0.4), (8.4, 0.2))], 0.22, [1.7, 1.5, 0.95, 0.6], C["low"], up=(0, 0, 1))]
    return P


def hull(Q):
    P = Y.shell() + [Y.close(0.05, Y.top(L) - 0.02, n=26)] + frame() + stern() + Y.ports_(C["red"], C["black"]) + Y.channels((9.4, 21.6, 36.4), 7.9, 6); wd, ir = C["rib"], C["iron"]
    P += [timber([(e * 0.9, 9.4, zd(1.0)), (e * 0.75, 9.2, zd(-2.4)), (e * 0.1, 9.7, zd(-5.4))], 0.16, [0.5, 0.4, 0.3], C["rail"]) for e in (-1, 1)] + [timber([(0, 7.0, zd(-0.3)), (0, 8.3, zd(-2.6)), (0, 9.6, zd(-5.6))], 0.32, [1.4, 1.0, 0.5], wd, up=(0, 0, 1))] + [timber([(-0.8 + 0.12 * k, 9.3, zd(-0.4 - 0.65 * k)), (0.8 - 0.12 * k, 9.3, zd(-0.4 - 0.65 * k))], 0.34, 0.08, C["deck"]) for k in range(6)]
    y = lambda d: float(Y.y_at(d, MD))
    for a, b, w in ((13.5, 16.0, 1.3), (23.4, 26.4, 1.5)): m = (a + b) / 2; P += [box(2 * w, 0.32, b - a, wd).T(0, y(m) - 0.05, zd(m))] + [box(0.07, 0.08, b - a - 0.2, ir).T(x, y(m) + 0.25, zd(m)) for x in np.arange(-w + 0.25, w - 0.1, 0.3)] + [box(2 * w - 0.2, 0.08, 0.07, ir).T(0, y(m) + 0.26, zd(m) + q) for q in np.arange(-(b - a) / 2 + 0.25, (b - a) / 2 - 0.1, 0.3)]
    P += [cyl(0.42, 0.3, 1.35, wd, seg=12).T(0, y(28), zd(28.2)), cyl(0.55, 0.55, 0.3, wd, seg=12).T(0, y(28) + 1.2, zd(28.2))] + [timber([(-1.7 * math.cos(a), y(28) + 1.2, zd(28.2) - 1.7 * math.sin(a)), (1.7 * math.cos(a), y(28) + 1.2, zd(28.2) + 1.7 * math.sin(a))], 0.1, 0.1, wd) for a in (0.2, 1.25, 2.3)]
    for (a, b, r), (_, d1, q) in zip(Y.segs[:-1], Y.segs[1:]):
        if q > r: P += [box(0.85, 1.75, 0.08, C["red"]).T(e * 1.6, float(Y.y_at(b, r)) + 0.02, zd(b) + 0.04) for e in (-1, 1)] + Y.ladder((3.1, float(Y.y_at(b, r)), zd(b - 1.4)), (3.1, float(Y.y_at(b, q)) + 0.1, zd(b) + 0.05), 0.7, wd)
        else: P += [box(0.85, 1.75, 0.08, C["red"]).T(e * 1.6, float(Y.y_at(b, q)) + 0.02, zd(b) - 0.04) for e in (-1, 1)]
    P += [anchor(4.0, ir, wd).R(0, P2, 0).R(0, 0, e * 0.1).T(e * (Y.W(5.4, 6.5) + 0.7), 5.2, zd(5.4)) for e in (-1, 1)]
    for i in range(7): d = 12.6 + 2.3 * i; [P.append(box(0.16, 0.5, 0.6, wd).T(e * (Y.W(d, y(d) + 0.4) - 0.35), y(d) + 0.3, zd(d))) for e in (-1, 1)]
    return P


def cross_flag(u, v): return C_NEW["gold"] if abs(u - 0.34) < 0.075 or abs(v - 0.5) < 0.11 else C_NEW["blue"]


def sail_(K):
    Y.mode(True); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0)), C); g = Q.kinds["gun"][0]
    from sailkit import cannon
    Q.add("gun", cannon(2.6, 0.085, True), "metal"); P = hull(Q); Y.guns_(Q, 0.95)
    M = [dict(d=8.6, top=15.0, tm=25.5, tg=31.0, yards=[(12.0, 8.2), (22.4, 5.4)], chan=7.9, foot=1.6, n=6, r=0.42), dict(d=20.6, top=21.5, tm=34.0, tg=41.0, yards=[(17.6, 10.0), (30.6, 6.6), (38.8, 4.2)], chan=7.9, foot=4.6, n=7, r=0.52, crow=1.8), dict(d=36.0, top=13.6, tm=20.0, yards=[], chan=7.9, n=5, r=0.34, crow=1.1, lateen=(11.2, 15.0, 13.0))]
    S, R, V, H = Y.rig3(M, (4.4, Y.top(4) + 0.3, 17.0, 0.52, 5.0, []), 5)
    for p, h, w in ((H[0], 31.0, 5.0), (H[1], 41.0, 6.4), (H[2], 20.0, 4.0)): V.append(Y.flag(p(h) + (0, 0.0, 0.5), w, w * 0.42, cross_flag, seed=h)); S.append(spar(p(h - 2.4) + (0, 0, 0.5), p(h + 0.15) + (0, 0, 0.5), 0.06, 0.04, C["spar"], 6))
    m = keep(P); print("sailing", len(m.f)); return [("main", m, "wood"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], Q.list("fit_")


# ── The wreck ────────────────────────────────────────────────────────────────
SLAB = Lay(L, math.radians(-73), 0.0, L / 2, 311, trim=0.012, warp=0.16); UNDER = Lay(L, math.radians(-87), 0.0, L / 2, 317, warp=0.12); BOW = Lay(L, math.radians(-52), 0.5, 5.0, 319, warp=0.12); LAY = World(L)


def cut_top(p):
    """The upper side: torn off ragged ahead, straight along the raked stern; the castles gone but for their feet."""
    d = dist(p); r = Y.r_of(d, p[:, 1]); j = Y.ragged(p, 3, 1.7); n = fbm(p, 0.3, 12, 3) - 0.5; f = 14.2 - d + 0.35 * (r - 5) + j + 3.0 * n; t = r - (9.3 + 0.9 * np.sin(d * 0.42) + 1.9 * n + 0.05 * (d - 25))
    H = [(1 - np.hypot((d - a) / u, (r - b) / v) + 0.8 * n + 0.25 * j / u) * 2 for a, b, u, v in ((24.6, 3.0, 2.2, 1.0), (37.8, 7.9, 1.5, 0.7), (17.4, 8.4, 2.4, 1.3))]; return np.max([f, t, 0.9 - r + 1.2 * n, d - 47.2 - 0.05 * j, *H], 0)


def cut_low(p):
    d = dist(p); r = Y.r_of(d, p[:, 1]); j = Y.ragged(p, 8, 1.8); n = fbm(p, 0.3, 22, 3) - 0.5; return np.max([12.6 - d + j + 4 * n, r - (10.4 + 1.6 * np.sin(d * 0.3 + 1) + 2.4 * n), d - 46.4 + 0.5 * j], 0)


def cut_bow(p, s=0):
    d = dist(p); r = Y.r_of(d, p[:, 1]); j = Y.ragged(p, 5, 1.2); n = fbm(p, 0.3, 32, 3) - 0.5; return np.max([d - 8.6 + j + 3 * n, r - (3.9 + 0.3 * j + 2.6 * n)], 0)


def wreck():
    Y.mode(False); r = np.random.default_rng(1564); g = np.random.default_rng(64); S = Copies(L, lambda v: v, _q(0.0, 0)); pieces(S, C); stub = {}
    # the upper side, outside up; under it the other side with the lower hull, inside up
    top = keep(Y.flank(1, 13.0, L - 0.4, cut_top, [5.0, MD], lambda d, q: float(0.9 + 1.1 * fbm(np.array([[d * 0.5, q, 0]]), 0.7, 5, 2)[0]), r0=0.6, seed=2, inner=lambda p: 0.7 * (fbm(p, 0.35, 41, 3) - 0.42) * 5, lids=[(MAIN[1][4], 5.95, 1.75), (MAIN[1][7], 5.95, 1.2)]))
    low = keep(Y.flank(-1, 12.0, L - 0.4, cut_low, [5.0, MD], lambda d, q: float(np.clip(5.2 * fbm(np.array([[d * 0.6, q * 2, 3]]), 0.8, 9, 2)[0] - 0.6, 0.4, 2.7)) * (0.6 + 0.4 * (q > 5.5)), r0=0.2, seed=4, inner=lambda p: 0.6 * (fbm(p, 0.3, 47, 3) - 0.55) * 5) + frame()[1:])
    v = low.v; UNDER.rest(v[np.abs(v[:, 0] + 6.4) < 0.7], 0.15, 12); low.v = UNDER(v); d = dist(top.v); SLAB.rest(top.v[d < 60], 0.35, 1.0); top.v = SLAB(top.v); print("lift", 0.0); print("under", low.v.min(0).round(1), low.v.max(0).round(1), "slab", top.v.min(0).round(1), top.v.max(0).round(1))
    bow = keep([m for m in Y.sides(0, 11, cut_bow, r0=0.0, top=lambda d: float(Y.y_at(d, 7.0)), step=1.0, fine=0.5, thick=0.24)] + [timber([(0, float(y), zd(float(Y.stem(y)) - 0.2)) for y in np.linspace(0, 5.2, 8)], 0.45, 0.7, C["rib"], up=(0, 0, 1)), timber([(0, -0.2, zd(q)) for q in (4.8, 8, 10.6)], 0.5, 0.6, C["rib"])] + Y.ribs(np.arange(3.6, 9.4, 0.8), 0.5, lambda d: 3.6 + 0.8 * math.sin(d * 3), w=0.26, h=0.26, n=5)); BOW.to = (1.5, 9.0); BOW.rest(bow.v, 0.5, 2); bow.v = BOW(bow.v)
    H = Heap(-34, 24, -34, 48, 0.12); [H.under(m) for m in (top, low, bow)]
    # the heap on the side where the decks were, thinning out all round
    N = dict(plank0=78, plank1=74, plank2=52, beam0=74, beam1=42, frame=78, knee=44, gun=26, carriage=8); K = [k for k, n in N.items() for _ in range(n)]; r.shuffle(K)
    for i, k in enumerate(K):
        for _ in range(6):
            if i % 5 == 4: x, z = r.uniform(-30, 20), r.uniform(-30, 42)
            else: x, z = -11.4 - abs(r.normal(0, 2.9)), r.normal(-1, 9.0)
            if i % 9 == 3: x, z = r.normal(-5, 4.5), r.normal(16.5, 4.5)
            if -11.2 < x < 1.5 and -24 < z < 11: continue
            if H.drop(S, k, x, z, r.uniform(0, 6.28), s=r.uniform(0.75, 1.15) if k not in ("gun", "carriage") else r.uniform(0.85, 1.15)): break
    for _ in range(60): x, z = r.normal(-5.5, 1.6), r.normal(15.5, 1.7); H.drop(S, "stone", x, z, r.uniform(0, 6), r.uniform(0.6, 1.3), 1.2)          # ballast
    for _ in range(34): H.drop(S, "ball", r.normal(-13, 3), r.normal(6, 7), 0, 1.0, 2, 0.1)
    G = Heap(-34, 24, -34, 48, 0.12); G.under(low)
    for i in range(34): G.drop(S, r.choice(["plank0", "plank1", "beam0", "knee", "gun"], p=[0.38, 0.22, 0.14, 0.14, 0.12]), r.uniform(-9.5, -3.5), r.uniform(-21, 8), r.normal(P2, 0.35), r.uniform(0.6, 0.85), 0.35)      # in the space between
    P = []; sp = C["spar"]; a, b = np.array([-16.5, 0.0, 17.0]), np.array([-22.0, 0.0, -9.0]); q = H.h[H.ij(np.linspace(a[0], b[0], 60), np.linspace(a[2], b[2], 60))].max(); P += [spar(a + (0, 0.35, 0), b + (0, 0.28, 0), 0.44, 0.34, sp, 11, 8, broken=3), spar((7.5, 0.24, 20), (12.5, 0.18, 4), 0.26, 0.12, sp, 9, 6, broken=6), timber([(-1.5, 0.2, zd(48.6)), (-6.5, 0.3, zd(50.2)), (-9.2, 0.25, zd(51.0))], 0.3, [1.6, 1.3, 0.8], C["rib"], up=(1, 0, 0.3))]
    P += [anchor(4.0, C["iron"], C["rib"], False).R(P2 - 0.04, 0, 0).R(0, y, 0).T(x, 0.14, z) for x, z, y in ((-9.0, 27.0, 0.7), (8.0, 31.0, 2.2))]
    out = [("hull_side", top), ("hull_inside", low), ("hull_bow", bow), ("hull_spars", keep(P), "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], (), S.list("loose_")
