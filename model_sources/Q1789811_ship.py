"""
The Kronan of 1672: whole (mode(True)) under sail, or as her broken side at 26 m off Öland. Used by Q1789811_kronan.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

53 x 12.9 m, three gun decks, 105-110 guns, a high stern. No plans of her survive; lines, stern and rig after the descriptions, the plan of the site and the reconstructions of the museum in Kalmar,
approximate. The wreck: some 40 m of the port side, from the stern forward, flat on the clay with its outside down, the stubs of the decks standing up from it; the sternpost and a long piece of
the keel with its frames beside it; timbers, guns and a mast around. How the loose pieces lie is approximate.
"""
import math

import numpy as np

from hullkit import _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, tear
from yardkit import Lay, keep
from woodkit import Copies, timber, spar, bent, crow, rope, anchor, quat, relief, P2
from sailwarkit import Warship, Heap, World, lantern, pieces

L, B, WL, MD = 53.0, 12.9, 6.0, 10.2                                 # MD: the upper gun deck
C_NEW = dict(hull=(0.4, 0.27, 0.14), low=(0.7, 0.67, 0.56), upper=(0.13, 0.24, 0.44), wale=(0.09, 0.08, 0.07), deck=(0.6, 0.48, 0.32), rib=(0.4, 0.28, 0.17), rail=(0.76, 0.58, 0.2), trim=(0.84, 0.64, 0.2), spar=(0.55, 0.4, 0.23), rope=(0.28, 0.23, 0.16), cloth=(0.88, 0.84, 0.72),
             iron=(0.13, 0.12, 0.12), black=(0.05, 0.045, 0.04), glass=(0.1, 0.14, 0.17), red=(0.55, 0.13, 0.08), blue=(0.12, 0.25, 0.5), gold=(0.9, 0.69, 0.22), white=(0.85, 0.82, 0.74))
C_NEW["in"] = (0.5, 0.36, 0.22)
C_OLD = dict(hull=(0.35, 0.28, 0.19), low=(0.35, 0.29, 0.2), upper=(0.35, 0.285, 0.19), wale=(0.28, 0.225, 0.15), deck=(0.4, 0.33, 0.23), rib=(0.38, 0.3, 0.19), rail=(0.38, 0.31, 0.2), trim=(0.4, 0.33, 0.22), spar=(0.35, 0.29, 0.2), rope=(0.28, 0.24, 0.17), cloth=(0.45, 0.41, 0.33),
             iron=(0.24, 0.19, 0.14), black=(0.2, 0.17, 0.13), glass=(0.13, 0.14, 0.13), red=(0.38, 0.27, 0.18), blue=(0.35, 0.3, 0.21), gold=(0.42, 0.35, 0.22), white=(0.42, 0.38, 0.3))
C_OLD["in"] = (0.37, 0.3, 0.2)
LOW = (6.95, list(np.arange(6.4, 50, 3.3)), 0.95, 0.85, 1.15); MID = (9.05, list(np.arange(5.0, 50, 3.3)), 0.88, 0.8, 1.0); UP = (11.1, [d for d in np.arange(6.4, 50, 3.3)], 0.78, 0.7, 0.85); QUA = (13.2, list(np.arange(34.6, 50, 3.0)), 0.62, 0.6, 0.65)
Y = Warship(L, B, MD, WL, C_NEW, C_OLD, tiers=[(0, 10.5, MD + 2.2), (32.0, L, MD + 2.2), (41.5, L, MD + 4.4), (47.5, L, MD + 6.2)], rows=[LOW, MID, UP, QUA], rail=1.15,
            stem=lambda y: 5.6 * np.clip(1 - np.asarray(y, float) / 11.0, 0, 1) ** 1.8, post=lambda y: 1.6 * np.clip(1 - np.asarray(y, float) / 9.0, 0, 1), sheer=(0.9, 1.9), bow=(15.0, 8.0, 0.9, 0.5), bowy=(1.4, 7.0), stern=(17.0, 13.0, 0.04, 0.66, 1.1, 0.8), sterny=(3.4, 8.0),
            bilge=4.0, full=(2.0, 3.8), tumble=(6.4, 17.0, 0.36), rise=(0.9, 1.0, 0.3), strake=0.46, wales=((5.75, 6.1), (7.8, 8.12), (9.9, 10.15), (12.1, 12.3)), wale=0.13)
C, zd, dist = Y.C, Y.zd, Y.dist


def livery(d, y):
    r = Y.r_of(d, y); k = np.where((r < WL - 0.25)[:, None], C["low"], np.where((r > MD + 2.1)[:, None], C["upper"], C["hull"])); w = np.zeros(len(r), bool)
    for a, b in Y.wales[:3]: w |= (r > a) & (r < b)
    return np.where(w[:, None], C["wale"], k)


Y.livery = livery


# ── In 1676 ──────────────────────────────────────────────────────────────────
def frame():
    c = C["low"] if Y.NEW else C["rib"]; return [timber([(0, float(y), zd(float(Y.stem(y)) - 0.2)) for y in np.linspace(0.0, 12.5, 14)], 0.45, 0.7, c, up=(0, 0, 1)), timber([(0, -0.2, zd(d)) for d in (5.2, 26, L - 1.6)], 0.5, 0.6, c), timber([(0, float(y), zd(L - float(Y.post(y)) + 0.16)) for y in np.linspace(-0.5, 8.6, 6)], 0.45, 0.5, c, up=(0, 0, 1))]


def crest(q, k):
    """The crown held up by two lions."""
    cx = 3.6; q.rectangle([(cx - 0.75) * k, 1.62 * k, (cx + 0.75) * k, 1.95 * k], fill=255); q.ellipse([(cx - 0.17) * k, 0.02 * k, (cx + 0.17) * k, 0.34 * k], fill=255)
    for i in (-2, -1, 0, 1, 2): x = cx + 0.34 * i; q.polygon([((x - 0.15) * k, 1.65 * k), ((x + 0.07 * i) * k, (0.72 + 0.05 * abs(i)) * k), ((x + 0.15) * k, 1.65 * k)], fill=255); q.ellipse([(x + 0.07 * i - 0.1) * k, (0.58 + 0.05 * abs(i)) * k, (x + 0.07 * i + 0.1) * k, (0.78 + 0.05 * abs(i)) * k], fill=255)
    for s in (-1, 1): q.line([(cx + s * 0.7) * k, 0.85 * k, (cx + s * 0.35) * k, 0.35 * k, cx * k, 0.25 * k], fill=255, width=int(0.1 * k))
    for s in (-1, 1):
        X = lambda u: (cx + s * u) * k; E = lambda u, v, a, b: q.ellipse([X(u) - a * k, (v - b) * k, X(u) + a * k, (v + b) * k], fill=255); Ln = lambda p, w: q.line([c for u, v in p for c in (X(u), v * k)], fill=255, width=int(w * k), joint="curve")
        E(1.62, 1.0, 0.36, 0.4); E(1.4, 1.1, 0.2, 0.15); E(1.95, 1.65, 0.38, 0.55); E(2.2, 2.3, 0.42, 0.4); Ln([(1.8, 1.4), (1.3, 1.45), (0.95, 1.3)], 0.2); Ln([(1.8, 1.75), (1.3, 1.95), (0.95, 1.8)], 0.2); Ln([(2.1, 2.4), (1.6, 2.6), (1.65, 2.95), (1.35, 3.0)], 0.24); Ln([(2.4, 2.4), (2.35, 2.95), (2.05, 3.0)], 0.24); Ln([(2.55, 2.3), (3.05, 2.1), (3.0, 1.5), (3.25, 1.05)], 0.13); E(3.25, 1.0, 0.14, 0.18)


def stern():
    P = []; z = lambda y: zd(L - float(Y.post(y))) - 0.03; bk = lambda m: Mesh(m.v * [-1, 1, -1], m.f, m.c); g, b = C["gold"], C["blue"]; W = lambda y: float(Y.skin(L, y, 1)); T = Y.top(L)
    for y, n in ((10.6, 7), (12.7, 7)): P += Y.glass_(y, n, 0.55, 1.1, W(y) - 0.65, g, C["glass"], C["white"]) + [timber([(x, y - 0.35, z(y) - 0.12), (x, y + 1.45, z(y) - 0.12)], 0.16, 0.2, g, up=(0, 0, 1)) for x in np.linspace(-(W(y) - 0.25), W(y) - 0.25, n + 1)]
    P += [box(2 * W(y) + 0.1, h, 0.34, g).T(0, y, z(y) - 0.1) for y, h in ((9.4, 0.22), (10.02, 0.2), (12.02, 0.24), (14.15, 0.24))] + [box(2 * W(y) - 0.2, h, 0.06, b).T(0, y, z(y) - 0.02) for y, h in ((9.62, 0.4), (10.22, 1.8), (12.26, 1.9), (14.4, T - 14.5))]
    P.append(bk(relief(crest, 7.2, 3.1, 0.3, g, 92)).T(0, 16.1, z(16.0) - 0.05)); P += [timber([(x, T + 0.1 + 0.95 * (1 - (x / W(T)) ** 2), z(T) - 0.05) for x in np.linspace(-W(T), W(T), 11)], 0.34, 0.3, g, up=(0, 0, 1)), refine(box(2 * W(T) - 0.6, 0.6, 0.12, b), 9).T(0, T - 0.1, z(T))]
    P += [lantern(h, g, (0.82, 0.74, 0.46)).T(x, T + y, z(T) - 0.3) for x, h, y in ((0, 2.6, 1.0), (-2.5, 1.9, 0.35), (2.5, 1.9, 0.35))]
    for e in (-1, 1):                                                 # the quarter galleries
        for y, h in ((10.0, 1.9), (12.05, 1.9)):
            for i, d in enumerate((47.9, 49.6, 51.3)): p, a = Y.at(d, float(Y.r_of(d, y + 0.9)), e); P += [box(0.75, h, 1.7, b).R(0, a, 0).T(p[0] + e * 0.12, y, p[2]), box(0.1, 1.05, 0.95, g).R(0, a, 0).T(p[0] + e * 0.5, y + 0.42, p[2]), box(0.1, 0.85, 0.74, C["glass"]).R(0, a, 0).T(p[0] + e * 0.54, y + 0.52, p[2]), box(0.95, 0.2, 1.75, g).R(0, a, 0).T(p[0] + e * 0.12, y - 0.1, p[2])]
        p, a = Y.at(49.6, float(Y.r_of(49.6, 14.2)), e); P += [box(0.95, 0.22, 5.2, g).R(0, a, 0).T(p[0] + e * 0.05, 13.95, p[2])]
        for d, y in ((L - 0.1, 9.6), (L - 0.1, 12.2)): P.append(relief(lambda q, k: [q.ellipse([(0.35 - w) * k, (v - h_) * k, (0.35 + w) * k, (v + h_) * k], fill=255) for v, w, h_ in ((0.25, 0.17, 0.22), (0.75, 0.3, 0.42), (1.35, 0.22, 0.6))], 0.7, 2.1, 0.22, g, 20).R(0, math.pi, 0).T(e * (W(y + 1) - 0.1), y + 1.05, z(y + 1) - 0.16))
    zz = lambda y: zd(L - float(Y.post(y)) + 0.45); P += [timber([(0, y, zz(y) - q) for y, q in ((-0.3, 0.8), (3.0, 0.65), (6.0, 0.4), (9.2, 0.2))], 0.22, [1.8, 1.5, 0.95, 0.6], C["low"], up=(0, 0, 1))]
    return P


def hull(Q):
    P = Y.shell() + [Y.close(0.05, Y.top(L) - 0.02, n=30)] + frame() + stern() + Y.ports_(C["red"], C["black"]) + Y.channels((9.4, 24.0, 40.0), 10.4, 7); wd, ir, g = C["rib"], C["iron"], C["gold"]
    for e in (-1, 1):                                                 # the beakhead with its lion
        P += [timber([(e * a, y, zd(d)) for a, y, d in q], 0.2, [0.34, 0.3, 0.26, 0.22], g) for q in (((1.9, 11.6, 1.2), (1.35, 10.4, -1.2), (0.7, 10.2, -3.6), (0.12, 11.0, -5.9)), ((1.8, 10.2, 1.2), (1.2, 9.3, -1.1), (0.6, 9.3, -3.4), (0.12, 10.2, -5.7)))] + [timber([(e * a, 9.4 + 0.1 * k, zd(d)), (e * (a + 0.06), 11.3 - 0.12 * k, zd(d))], 0.14, 0.2, C["blue"], up=(0, 0, 1)) for k, (a, d) in enumerate(((1.35, -0.3), (1.12, -1.4), (0.85, -2.5), (0.6, -3.6)))]
    P += [timber([(0, 6.6, zd(-0.4)), (0, 8.2, zd(-2.6)), (0, 9.8, zd(-5.6))], 0.36, [1.9, 1.3, 0.6], wd, up=(0, 0, 1))] + [timber([(-1.3 + 0.13 * k, 10.4, zd(-0.2 - 0.6 * k)), (1.3 - 0.13 * k, 10.4, zd(-0.2 - 0.6 * k))], 0.32, 0.08, C["deck"]) for k in range(8)]
    P += [merge([lathe([(0, -0.35), (0.28, -0.25), (0.34, 0), (0.26, 0.26), (0, 0.34)], g, seg=10).T(0, 11.9, zd(-6.3)), timber([(0, 10.3, zd(-5.2)), (0, 11.0, zd(-5.8)), (0, 11.6, zd(-6.1))], 0.42, [0.6, 0.55, 0.4], g, up=(0, 0, 1))])]
    y = lambda d: float(Y.y_at(d, MD))
    for a, b, w in ((13.0, 15.4, 1.2), (18.6, 21.2, 1.4), (27.0, 29.4, 1.4)): m = (a + b) / 2; P += [box(2 * w, 0.32, b - a, wd).T(0, y(m) - 0.05, zd(m))] + [box(0.07, 0.08, b - a - 0.2, ir).T(x, y(m) + 0.25, zd(m)) for x in np.arange(-w + 0.25, w - 0.1, 0.3)] + [box(2 * w - 0.2, 0.08, 0.07, ir).T(0, y(m) + 0.26, zd(m) + q) for q in np.arange(-(b - a) / 2 + 0.25, (b - a) / 2 - 0.1, 0.3)]
    for (a, b, r), (_, d1, q) in zip(Y.segs[:-1], Y.segs[1:]):
        k, f = (q, 1) if q > r else (r, -1); lo = min(q, r); P += [box(0.85, 1.75, 0.08, C["red"]).T(e * 1.7, float(Y.y_at(b, lo)) + 0.02, zd(b) + f * 0.04) for e in (-1, 1)] + (Y.ladder((3.2, float(Y.y_at(b, lo)), zd(b - 1.4 * f)), (3.2, float(Y.y_at(b, k)) + 0.1, zd(b) + f * 0.05), 0.7, wd) if True else [])
    P += [anchor(4.6, ir, wd).R(0, P2, 0).R(0, 0, e * 0.1).T(e * (Y.W(5.6, 9) + 0.75), 7.4, zd(5.6)) for e in (-1, 1)]
    for i, d in enumerate(np.arange(12.4, 31.5, 3.3)):
        for e in (-1, 1): x = Y.W(d, y(d) + 0.4) - 1.2; P.append(box(1.4, 0.45, 0.7, wd).T(e * x, y(d) + 0.12, zd(d)))
    return P


def triple(u, v): return C_NEW["gold"] if abs(u - 0.3) < 0.06 or abs(v - 0.5) < 0.1 else C_NEW["blue"]


def sail_(K):
    Y.mode(True); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0)), C)
    from sailkit import cannon
    Q.add("gun", cannon(2.6, 0.085, True), "metal"); P = hull(Q); Y.guns_(Q, 0.9)
    M = [dict(d=8.4, top=17.0, tm=30.0, tg=38.0, yards=[(13.8, 9.4), (26.6, 6.4), (35.6, 4.0)], chan=10.4, foot=1.6, n=7, r=0.46), dict(d=23.4, top=22.0, tm=36.5, tg=45.5, yards=[(18.2, 10.8), (32.8, 7.3), (42.8, 4.6)], chan=10.4, foot=4.2, n=8, r=0.55, crow=1.8), dict(d=39.4, top=15.0, tm=24.5, yards=[(13.6, 6.0), (22.0, 4.2)], crossjack=True, chan=10.6, n=5, r=0.36, crow=1.2, lateen=(10.4, 15.5, 12.0))]
    S, R, V, H = Y.rig3(M, (4.6, Y.top(4) + 0.2, 17.0, 0.5, 5.6, []), 5)
    for p, h, w in ((H[0], 38.0, 5.0), (H[1], 45.5, 6.0), (H[2], 24.5, 4.0)): V.append(Y.flag(p(h) + (0, 0.0, 0.8), w, w * 0.42, triple, 3, seed=h)); S.append(spar(p(h - 2.4) + (0, 0, 0.8), p(h + 0.15) + (0, 0, 0.8), 0.06, 0.04, C["spar"], 6))
    T = Y.top(L); S.append(spar((0, T - 1.0, zd(L - 1.2)), (0, T + 8.4, zd(L + 0.9)), 0.13, 0.07, C["spar"], 8)); V.append(Y.flag(np.array([0, T + 8.2, zd(L + 0.95)]), 8.0, 4.0, triple, 3, seed=2, sway=0.6))
    m = keep(P); print("sailing", len(m.f)); return [("main", m, "wood"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], Q.list("fit_")


# ── The wreck ────────────────────────────────────────────────────────────────
FLAT = Lay(L, math.radians(86), 0.0, L / 2, 411, warp=0.16); LAY = World(L)


def cut(p):
    """The port side as it lies: from the raked stern forward, the head of the side eaten away, ragged ahead."""
    d = dist(p); r = Y.r_of(d, p[:, 1]); j = Y.ragged(p, 13, 2.0); n = fbm(p, 0.28, 52, 3) - 0.5; aft = sstep(40, 50, d); f = 13.8 - d + 0.3 * (r - 6) + j + 4.0 * n; t = r - (10.6 + 3.6 * aft + 0.8 * np.sin(d * 0.36) + 2.6 * n)
    H = [(1 - np.hypot((d - a) / u, (r - b) / v) + 0.8 * n + 0.2 * j / u) * 2 for a, b, u, v in ((20.6, 5.0, 2.2, 1.1), (31.0, 9.9, 2.6, 1.2), (43.6, 4.6, 1.8, 0.9), (36.8, 7.9, 1.3, 0.8))]; return np.max([f, t, 1.3 - r + 1.6 * n + 0.2 * j, d - 52.6, *H], 0)


def wreck():
    Y.mode(False); r = np.random.default_rng(1676); S = pieces(Copies(L, lambda v: v, _q(0.0, 0)), C); q = lambda d, k: float(np.clip(5.0 * fbm(np.array([[d * 0.55, k * 1.7, 2]]), 0.8, 19, 2)[0] - 0.7, 0.35, 2.7))
    side = keep(Y.flank(1, 12.4, L - 0.2, cut, [6.1, 8.25, MD, 12.4], q, r0=0.8, seed=6, inner=lambda p: 0.6 * (fbm(p, 0.28, 57, 3) - 0.5) * 5, fine=0.45)); v = side.v; FLAT.rest(v[(np.abs(v[:, 0] - 6.0) < 0.5)], -0.5, 10); side.v = FLAT(v)
    # the keel with the ends of its floor timbers, the sternpost; the stern timbers with a window
    K = [timber([(0, 0, z) for z in np.linspace(-11.5, 11.5, 9)], 0.5, 0.5, C["rib"])]
    for i, z in enumerate(np.arange(-10.6, 11.0, 0.72)):
        a, b = (r.uniform(0.9, 3.2) if r.random() > 0.12 else 0.4 for _ in range(2)); K.append(timber([(-a, 0.42 + 0.05 * a * a, z), (-a / 2, 0.36, z + r.normal(0, 0.03)), (0, 0.34, z), (b / 2, 0.36, z), (b, 0.42 + 0.05 * b * b, z + r.normal(0, 0.05))], 0.3, 0.3, C["rib"]))
    for x in (-1.5, -1.05, 1.0, 1.42): u, w = sorted(r.uniform(-9.5, 9.5, 2)); K.append(timber([(x, 0.56, u), (x + 0.1, 0.58, max(w, u + 6))], 0.38, 0.12, C["hull"])) if w - u > 3 or True else None
    K.append(timber([(0.5, 0.62, -7), (0.35, 0.62, 0), (0.42, 0.62, 5.6)], 0.4, 0.4, C["rib"])); keel = keep(K).R(0, -0.42, 0).T(-7.2, 0.12, -9.5)
    post = keep([timber([(0, 0.25, 0), (0.05, 0.27, 4.4), (0, 0.24, 8.8)], [0.5, 0.48, 0.4], 0.5, C["rib"]), timber([(-0.5, 0.2, 0.3), (-0.45, 0.2, 5.5)], 0.35, 0.36, C["rib"])] + [timber([(-0.2, 0.5, z), (1.9, 0.42, z - 0.7)], 0.2, 0.14, C["iron"]) for z in (1.4, 3.6, 5.9)]).R(0, 0.75, 0).T(-3.4, 0.0, -28.4)
    H = Heap(-34, 38, -44, 46, 0.12); [H.under(m) for m in (side, keel, post)]
    P = [spar((16.4, 0.4, 19.0), (22.6, 0.36, 2.5), 0.5, 0.42, C["spar"], 11, 7, broken=3), spar((-14.0, 0.3, 8.0), (-19.0, 0.24, -8.0), 0.3, 0.16, C["spar"], 9, 6, broken=5), spar((9.6, 0.1, 15.6), (9.9, 2.3, 15.8), 0.44, 0.42, C["spar"], 11, 4, broken=8)]
    c = np.array([6.0, 0.0, 19.4])                                    # timbers that lean on one another, where the hull parted
    for a, s in ((0.2, 1.5), (1.9, 1.7), (3.5, 1.4), (4.9, 1.8)): P.append(timber([c + (math.cos(a) * s, -0.15, math.sin(a) * s), c + (-math.cos(a) * 0.18, 2.9 + 0.15 * s, -math.sin(a) * 0.18)], 0.3, 0.32, C["rib"], up=(0, 0, 1) if abs(math.cos(a)) > 0.5 else (1, 0, 0)))
    P += [anchor(4.6, C["iron"], C["rib"], False).R(P2 - 0.04, 0, 0).R(0, a, 0).T(x, 0.16, z) for x, z, a in ((-11.5, 17.0, 0.4), (22.0, -20.0, 2.0))]
    N = dict(plank0=56, plank1=52, plank2=34, beam0=44, beam1=24, frame=44, knee=34, gun=27, carriage=9); J = [k for k, n in N.items() for _ in range(n)]; r.shuffle(J)
    H.under(keep(P))
    for i, k in enumerate(J):
        for _ in range(8):
            u = r.random()
            if u < 0.36: x, z = r.normal(8.5, 5.0), 16.4 + r.normal(0, 3.4)                # where she broke
            elif u < 0.62: x, z = 14.6 + abs(r.normal(0, 3.4)), r.uniform(-24, 16)          # along the head of the side
            elif u < 0.76: x, z = r.uniform(1.5, 13), r.uniform(-24, 12)                    # on the side itself
            elif u < 0.88: x, z = r.normal(-8, 4), r.normal(4, 8)
            else: x, z = r.uniform(-30, 34), r.uniform(-40, 42)
            if H.drop(S, k, x, z, r.uniform(0, 6.28), s=r.uniform(0.75, 1.15) if k not in ("gun", "carriage") else r.uniform(0.95, 1.25), steep=0.5): break
    for _ in range(46): x, z = r.normal(-5.0, 2.6), r.normal(3.0, 5.5); H.drop(S, "stone", x, z, r.uniform(0, 6), r.uniform(0.6, 1.3), 1.2)
    for _ in range(50): H.drop(S, "ball", *((r.normal(9.5, 1.2), r.normal(-6, 1.4)) if r.random() < 0.6 else (r.normal(8, 6), r.normal(4, 9))), 0, 1.0, 2, 0.08)
    print("lift", 0.0); out = [("hull_side", side), ("hull_keel", keep([keel, post])), ("hull_spars", keep(P), "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], (), S.list("loose_")
