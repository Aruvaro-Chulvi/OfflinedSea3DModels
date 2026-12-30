"""
The ferry Salem Express as she sailed: model_built.glb (author: Álvaro C. Chulvi, with AI assistance; CC BY 4.0).
Used by Q1417751_salem_express.py; shapes, heights and pieces are those of Q1417751_wreck.py, whole and painted. The shape
follows photographs of the ship under her earlier names; her last colours (white, a blue S on the funnels) are approximate.
"""
import math

import numpy as np

import Q1417751_wreck as W
from Q1417751_wreck import L, WL, MD, PD, PR, ED, SD, BD, RF, F0, AFT, S, zd, half, side, fore, top_of, FN, SX, SY, SDD
from hullkit import qmul, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm
from wreckkit import wall

WHITE, BOTTOM, DECK, GREY, BLUE, BLACK, GLASS, BRONZE = (0.88, 0.88, 0.86), (0.4, 0.13, 0.1), (0.25, 0.4, 0.32), (0.55, 0.57, 0.57), (0.08, 0.2, 0.5), (0.05, 0.05, 0.06), (0.05, 0.07, 0.08), (0.62, 0.46, 0.2)


def livery(d, y): return np.where((np.asarray(y) < WL + 0.25)[:, None], BOTTOM, WHITE)


def rail(pts, h=1.05):
    p = np.asarray(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(2, int(s[-1] / 1.6) + 1)
    q = np.stack([np.interp(np.linspace(0, s[-1], n), s, p[:, k]) for k in range(3)], 1)
    return [tube([a - [0, 0.03, 0], a + [0, h, 0]], 0.03, WHITE, seg=4) for a in q] + [tube(p + [0, h * k, 0], 0.024, WHITE, seg=4) for k in (0.38, 0.7, 1.0)]


def sail(K):
    P, I = [], {}
    def put(kind, x, y, z, q=(0, 0, 0, 1), s=1.0): I.setdefault(kind, []).append(((x, y, z), np.array(q, float), np.ones(3) * s))
    win = K.part("window").v; wx, wy = np.ptp(win[:, 0]), np.ptp(win[:, 1]); wc = (win.max(0) + win.min(0)) / 2; door = K.part("door").v; dy, d0 = np.ptp(door[:, 1]), door.min(0)[1]
    def window(x, y, z, q, w, h): s = np.array([w / wx, h / wy, 1.0]); put("window", x, y - wc[1] * s[1], z, q, s)
    UP = {1: _q(math.pi / 2, 1), -1: _q(-math.pi / 2, 1), 0: _q(math.pi, 1)}
    def adoor(x, y, z, f): put("door", x, y - d0 * 2.05 / dy + 0.03, z, UP[f], 2.05 / dy)
    keep = S.skin; S.skin = lambda d, y, s: half(d, y)                                     # new plates: smooth
    try: P += S.shell(0.02, L - 0.02, top_of, livery, 0.0, 21, cut=lambda p, s: np.minimum(W.stem(p[:, 1]) - S.dist(p), 0.6), cell=3.0)
    finally: S.skin = keep
    for m in P: m.c = livery(S.dist(m.v), m.v[:, 1])
    t = S.cross(L - 0.03, float(W.yb_of(L)) + 0.05, PR + 0.25, [], WHITE); t.c = livery(np.full(len(t.v), L), t.v[:, 1]); P += [t, box(3.6, 4.2, 0.14, GREY).T(0, MD, zd(L + 0.06))] + [box(0.12, 4.0, 0.12, WHITE).T(x, MD + 0.1, zd(L + 0.17)) for x in np.linspace(-1.5, 1.5, 5)]
    # the seam of the bow visor
    for s in (-1, 1): P.append(tube([(s * (float(half(9.0, y)) + 0.01), y, zd(9.0)) for y in np.linspace(MD - 0.4, 15.6, 10)], 0.035, GREY, seg=4))
    # windows of her sides
    for ks in (W.CABINS, W.REST, W.LOUNGE):
        for d, y, w, h in ks:
            for s in (-1, 1):
                if w > 1.5: P += [Mesh([(s * (float(half(a, b)) + 0.03), b, zd(a + 0.35 * (b - y))) for b in (y - h / 2, y + h / 2) for a in (d - w / 2, d + w / 2)], [(0, 1, 2), (1, 3, 2)] if s < 0 else [(0, 2, 1), (1, 2, 3)], GLASS)]
                else: window(s * (float(half(d, y)) + 0.02), y, zd(d), S.port_at(d, y, s)[1], w, h)
    q, y, w, h = W.SIDE_DOOR; P += [box(0.05, h, w, GREY).T(s * (float(half(q, y)) + 0.0), y - h / 2, zd(q)) for s in (-1, 1)]
    # decks
    hh = lambda y: (lambda d: float(half(d, y)) - 0.04); fw = lambda d: float(fore(min(d, F0)))
    P += [S.floor(0.6, F0 + 6, fw, lambda d: float(half(d, fw(d))) - 0.04, [], DECK), S.floor(80, L - 0.04, PR, hh(PR), [], DECK), S.floor(32, AFT, ED, hh(ED), [], DECK), S.floor(31.6, 98, SD, lambda d: 8.3 if d < 43 else 8.0, [], DECK), S.floor(33, 43.5, BD, lambda d: 8.2, [], DECK), S.floor(32.4, 43.2, RF, lambda d: 8.4, [], WHITE)]
    P += [box(0.1, 0.22, 55.0, WHITE).T(s * 8.0, SD - 0.2, zd(70.5)) for s in (-1, 1)] + [box(16.0, 0.22, 0.1, WHITE).T(0, SD - 0.2, zd(98)), box(16.8, 0.22, 0.1, WHITE).T(0, RF - 0.2, zd(43.2))]
    # the bridge block
    m, _pl, face = W.front(holes=False); m.c[:] = WHITE; P.append(m)
    def on_front(x, y, w, h):
        e = 0.05; n = np.array([(float(face(x + e, y)) - float(face(x - e, y))) / (2 * e), 0.0, 1.0]); window(x + 0.03 * n[0], y, zd(float(face(x, y)) - 0.03), _q(math.atan2(n[0], 1.0), 1), w, h)
    for x in np.linspace(-7.5, 7.5, 21): on_front(x, BD + 1.55, 0.6, 0.85)
    for y in (ED + 1.5, SD + 1.5):
        for x in np.linspace(-6.4, 6.4, 7): on_front(x, y, 0.62, 0.62)
    for y in (ED, SD, BD, RF):
        X = np.linspace(-8.2, 8.2, 25); d1 = 33.2; q = [(x, y, zd(float(face(x, y)))) for x in X] + [(x, y, zd(d1)) for x in X]; P.append(Mesh(q, [t for j in range(24) for t in ((j, j + 1, j + 26), (j, j + 26, j + 25))], WHITE if y == RF else DECK))
    P.append(tube([(x, RF + 0.05, zd(float(face(x, RF)) - 0.1)) for x in np.linspace(-8.2, 8.2, 21)], 0.16, WHITE, seg=6))
    for s in (-1, 1):
        P += [wall(*side(s * 8.2, 32.4, 43, s), SD, RF, [], WHITE, 3.0), box(2.2, 0.12, 3.4, DECK).T(s * 9.3, BD - 0.06, zd(37.0)), box(0.08, 1.1, 3.4, WHITE).T(s * 10.4, BD, zd(37.0))] + [box(2.2, 1.1, 0.08, WHITE).T(s * 9.3, BD, zd(e)) for e in (35.3, 38.7)]
        for q in (34.0, 36.0, 38.6, 40.6): window(s * 8.22, BD + 1.55, zd(q), UP[s], 1.0, 0.85)
        for q in (34.6, 38.6): window(s * 8.22, SD + 1.5, zd(q), UP[s], 1.0, 0.75)
        adoor(s * 8.23, BD, zd(42.1), s)
        # the long house, the promenade, davits, boats
        P.append(wall(*side(s * 6.2, 43, 96, s), ED, SD, [], WHITE, 3.0))
        for q in np.arange(46, 94, 3.2):
            if min(abs(q - e) for e in (52.0, 68.0, 84.0)) > 0.9: window(s * 6.22, ED + 1.55, zd(q), UP[s], 0.8, 0.7)
        for q in (52.0, 68.0, 84.0): adoor(s * 6.23, ED, zd(q), s)
        P += [box(0.14, SD - ED, 0.55, WHITE).T(s * 7.85, ED, zd(q)) for q in np.arange(47, 97, 4.0)]
        P += rail([(s * (float(half(d, ED)) - 0.1), ED, zd(d)) for d in np.linspace(44, 102.8, 9)]) + rail([(s * 7.9, SD, zd(43.6)), (s * 7.9, SD, zd(97.8))]) + rail([(s * (float(half(d, PR)) - 0.1), PR + 0.2, zd(d)) for d in (AFT + 0.4, 109, L - 0.3)], 0.9)
        for d in (52.0, 76.0):
            put("boat", s * 8.5, SD + 0.75, zd(d))
            for e in (-2.7, 2.7): P += [tube([(s * 7.4, SD, zd(d + e)), (s * 7.6, SD + 2.3, zd(d + e)), (s * 7.9, SD + 2.9, zd(d + e)), (s * 8.9, SD + 3.1, zd(d + e))], 0.13, WHITE, seg=8), tube([(s * 8.6, SD + 3.05, zd(d + e)), (s * 8.5, SD + 1.5, zd(d + e))], 0.03, GREY, seg=4), box(0.9, 0.7, 0.2, WHITE).T(s * 8.1, SD, zd(d + e * 0.6))]
        for d, e in ((88.0, -4), (95.0, 4)): P.append(tube([(s * 5.4, SD, zd(d)), (s * 5.4, SD + 1.6, zd(d)), (s * 6.2, SD + 3.2, zd(d + e))], 0.16, WHITE, seg=8))
        for d in (47.0, 60.0, 65.0, 85.0): put("vent", s * 4.4, SD, zd(d))
        P += [m_ for q in (62.0, 67.0) for m_ in [cyl(0.45, 0.45, 1.5, WHITE, seg=12).R(math.pi / 2, 0, 0).T(s * 6.9, SD + 0.65, zd(q)), box(0.9, 0.3, 1.0, GREY).T(s * 6.9, SD, zd(q))]]                      # liferafts in their drums
        f = W.funnel_mesh(); f.c = np.where(np.abs(f.c - W.BLACK).sum(1)[:, None] < 0.01, BLACK, WHITE); P += [f.T(s * FN[2], SD + 0.02, zd((FN[0] + FN[1]) / 2) + 0.9), W.letter_s(BLUE, s).T(s * (FN[2] + 1.05), SD + 5.2, zd((FN[0] + FN[1]) / 2) - 0.2)]
        P += [cyl(0.3, 0.3, 0.9, BLACK, seg=10).T(s * FN[2], SD + 9.6, zd(76.1 + e) - 1.1) for e in (-0.9, 0.7)] + [box(1.9, 0.05, 3.2, BLACK).T(s * FN[2], SD + 9.55, zd(76.1) - 1.0)]
        # forecastle and after deck
        put("winch", s * 2.0, fw(11), zd(11.0), _q(0 if s > 0 else math.pi, 1)); put("winch", s * 3.6, PR, zd(109.5), _q(math.pi / 2, 1))
        for d in (5.0, 8.4, 16.5, 21.5): put("bitts", s * (float(half(d, 15)) - 0.95), fw(d), zd(d))
        for d in (105.5, 112.6): put("bitts", s * (float(half(d, PR)) - 0.8), PR, zd(d))
        put("vent", s * 2.6, fw(18.5), zd(18.5)); put("vent", s * 4.6, fw(24), zd(24))
        x = float(half(9.6, 12.4)); P += [box(0.4, 1.9, 0.3, GREY).T(s * (x + 0.12), 11.2, zd(9.6)), box(0.45, 0.4, 1.8, GREY).T(s * (x + 0.05), 10.9, zd(9.6))]
        # screws, shafts, bilge keels
        sc = W.screw(s, BRONZE); P += [sc.T(s * SX, SY, zd(SDD)), cyl(0.3, 0.38, 11.0, BOTTOM, seg=14).R(math.pi / 2, 0, 0).T(s * SX, SY, zd(SDD - 0.2)), box(0.35, 0.3, 24.0, BOTTOM).R(0, 0, s * -0.7).T(s * 7.9, 1.25, zd(58))] + [box(0.28, 2.6, 1.0, BOTTOM).R(0, 0, e * 0.42).T(s * SX + e * 0.1, SY + 0.1, zd(SDD - 1.4)) for e in (-1, 1)]
        # the awnings over the after decks
        for a, b, y0 in ((97.5, 102.5, ED), (103.5, 114.0, PR)):
            e = lambda d: float(half(d, PR)) - 0.3; P += [tube([(s * e(d), y0, zd(d)), (s * e(d), y0 + 2.5, zd(d))], 0.05, WHITE, seg=5) for d in np.arange(a, b, 3.0)]
    P += [box(0.38, 3.7, 2.6, BOTTOM).T(0, 0.5, zd(109.6)), cyl(0.24, 0.24, 1.6, BOTTOM, seg=8).T(0, 3.9, zd(109.2)), box(2.6, 0.7, 2.6, WHITE).T(0, fw(20.5), zd(20.5))]
    sk = box(0.5, 3.4, 14.0, BOTTOM); k = (sk.v[:, 2] < 0) & (sk.v[:, 1] < 1); sk.v[k, 1] += 2.6; P.append(sk.T(0, 0.5, zd(98.0)))
    for a, b, y0 in ((97.5, 102.5, ED), (103.5, 114.0, PR)):
        ds, U = np.linspace(a - 0.3, b, 6), np.linspace(-1, 1, 9); v = [(u * (float(half(d, PR)) - 0.2), y0 + 2.52 + 0.3 * (1 - u * u), zd(d)) for d in ds for u in U]
        P += [Mesh([(x, yy + o, z) for x, yy, z in v], [t if o else t[::-1] for i in range(5) for j in range(8) for q in [i * 9 + j] for t in ((q, q + 1, q + 9), (q + 1, q + 10, q + 9))], GREY) for o in (0, 0.05)]
    P += [wall((-6.2, zd(96)), (6.2, zd(96)), ED, SD, [], WHITE, 3.0), wall((-8.2, zd(43)), (8.2, zd(43)), ED, RF, [], WHITE, 3.0), box(6.4, 2.6, 13.0, WHITE).T(0, SD, zd(75.5)), box(5.0, 2.3, 8.0, WHITE).T(0, SD, zd(54.0))]
    w = float(half(AFT, PR + 1)) - 0.05; P.append(wall((-w, zd(AFT)), (w, zd(AFT)), PR, ED, [], WHITE, 3.0)); [adoor(x, PR, zd(AFT + 0.03), 0) for x in (-4.2, 4.2)]; [window(x, PR + 1.45, zd(AFT + 0.02), UP[0], 1.0, 0.75) for x in (-6.4, -2.0, 0.0, 2.0, 6.4)]
    P += rail([(-w, ED, zd(AFT - 0.1)), (w, ED, zd(AFT - 0.1))]) + rail([(-7.9, SD, zd(97.8)), (7.9, SD, zd(97.8))]) + rail([(-float(half(L, PR)) + 0.2, PR + 0.2, zd(L - 0.2)), (float(half(L, PR)) - 0.2, PR + 0.2, zd(L - 0.2))], 0.9)
    # masts and catwalk
    y = SD + 7.4; P += [tube([(-3.7, y + q, zd(77.2 + e)), (3.7, y + q, zd(77.2 + e))], 0.06, GREY, seg=5) for q in (0, 0.9) for e in (-0.5, 0.5)] + [tube([(0, y, zd(77.2)), (0, y + 6.5, zd(77.6))], 0.14, BLACK, seg=8), box(1.2, 0.1, 0.1, BLACK).T(0, y + 5.2, zd(77.5))]
    P += [lathe([(0.95, 0), (0.6, 3.5), (0.32, 9.5)], WHITE, seg=14).R(-0.14, 0, 0).T(0, RF, zd(41)), box(4.2, 0.14, 0.3, WHITE).T(0, RF + 6.6, zd(41.9)), box(2.6, 0.3, 0.25, GREY).T(0, RF + 5.0, zd(40.6)), tube([(0, RF + 9.0, zd(42.2)), (0, RF + 12.6, zd(42.7))], 0.09, WHITE, seg=6), tube([(0, fw(2.5), zd(2.5)), (0, fw(2.5) + 5.5, zd(2.5))], 0.07, WHITE, seg=6)]
    m = merge([p for p in P if p is not None and len(p.f)]); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1)
    from Q2603065_wreck import tint
    from scenekit import instances
    sh = {"boat": tint(K, K.part("boat"), (0.95, 0.42, 0.12))}
    fit = [("fittings_" + k, sh.get(k) or K.part(k), "cargo", instances(np.array([e[0] for e in E], float), rot=np.array([e[1] for e in E]), scale=np.array([e[2] for e in E]))) for k, E in I.items()]
    print("sailing", len(m.f), {k: len(v) for k, v in I.items()}); return m, fit
