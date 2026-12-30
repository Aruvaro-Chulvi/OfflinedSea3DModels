"""
MS Zenobia as she sailed in May 1980, with her lorries: model_built.glb (author: Álvaro C. Chulvi, with AI assistance;
CC BY 4.0). Used by Q2603065_zenobia.py; shapes, heights and pieces are those of Q2603065_wreck.py, whole and painted.
"""
import math

import numpy as np

import Q2603065_wreck as W
from Q2603065_wreck import L, WL, MD, UD, HD, AD, BD, RF, G0, G1, S, zd, half, pierced, side
from hullkit import qmul, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm
from wreckkit import refine, wall

BLUE, BOTTOM, WHITE, DECK, GREY, NAVY, GOLD, DARK = (0.12, 0.42, 0.6), (0.14, 0.17, 0.18), (0.86, 0.87, 0.86), (0.24, 0.4, 0.33), (0.5, 0.52, 0.52), (0.05, 0.08, 0.17), (1.0, 0.86, 0.3), (0.05, 0.06, 0.07)


def livery(d, y):
    d, y = np.asarray(d), np.asarray(y); c = np.where(((y < UD - 0.1) | (d < G0 + 0.2))[:, None], BLUE, WHITE)
    return np.where((y < WL - 0.4)[:, None], BOTTOM, c)


def rail(pts, h=1.05):
    """A white railing through (x, y, z): posts every 1.6 m, three bars."""
    p = np.asarray(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(2, int(s[-1] / 1.6) + 1)
    q = np.stack([np.interp(np.linspace(0, s[-1], n), s, p[:, k]) for k in range(3)], 1)
    return [tube([a - [0, 0.03, 0], a + [0, h, 0]], 0.03, WHITE, seg=4) for a in q] + [tube(p + [0, h * k, 0], 0.024, WHITE, seg=4) for k in (0.38, 0.7, 1.0)]


def sail(K):
    P, I = [], {}
    def put(kind, x, y, z, q=(0, 0, 0, 1), s=1.0): I.setdefault(kind, []).append(((x, y, z), np.array(q, float), np.ones(3) * s))
    UP = {"+z": _q(0, 1), "-z": _q(math.pi, 1), "+x": _q(math.pi / 2, 1), "-x": _q(-math.pi / 2, 1)}
    win = K.part("window").v; wx, wy = np.ptp(win[:, 0]), np.ptp(win[:, 1]); wc = (win.max(0) + win.min(0)) / 2; door = K.part("door").v; dy = np.ptp(door[:, 1]); d0 = door.min(0)[1]
    def window(x, y, z, face, w, h):
        s = np.array([w / wx, h / wy, 1.0]); off = np.array([0, -wc[1] * s[1], 0.0]); put("window", x, y + off[1], z, UP[face], s)
    def walls(p0, p1, y0, y1, face, doors, sz, sp, h=1.55, col=WHITE):
        ln = math.hypot(p1[0] - p0[0], p1[1] - p0[1]); P.append(wall(p0, p1, y0, y1, [], col, 3.0)); u = (np.array(p1, float) - p0) / ln; nn = {"+z": (0, 1), "-z": (0, -1), "+x": (1, 0), "-x": (-1, 0)}[face]; n = int(ln / sp) if sp else 0
        for k in range(n):
            a = ln / n * (k + 0.5)
            if any(abs(a - q) < 0.6 + sz[0] / 2 for q in doors): continue
            p = np.array(p0) + u * a; window(p[0] + nn[0] * 0.02, y0 + h, p[1] + nn[1] * 0.02, face, *sz)
        for q in doors: p = np.array(p0) + u * q; put("door", p[0] + nn[0] * 0.03, y0 - d0 * 2.05 / dy + 0.03, p[1] + nn[1] * 0.03, UP[face], 2.05 / dy)
    # hull
    cut = lambda p, s: np.minimum(W.stem(p[:, 1]) - S.dist(p), 0.6); keep = S.skin
    S.skin = lambda d, y, side: half(d, y)                                                 # new plates: smooth
    try: P += S.shell(0.02, L - 0.02, lambda d: W.top_of(d), livery, 0.0, 21, cut=cut, cell=3.2)
    finally: S.skin = keep
    for m in P: m.c = livery(S.dist(m.v), m.v[:, 1])
    b = lathe([(0, -6.5), (0.9, -6.3), (1.6, -5.3), (2.05, -3.5), (2.1, -1.0), (1.7, 3.0), (0.6, 7.0), (0, 8.0)][::-1], (0.1, 0.36, 0.5), seg=24, axis="z"); b.v[:, 1] *= 1.12; P.append(b.R(0, math.pi, 0).T(0, 3.3, zd(10.0)))
    t = S.cross(L - 0.03, float(W.yb_of(L)) + 0.05, UD + 1.0, [], BLUE); t.c = livery(np.full(len(t.v), L), t.v[:, 1]); P.append(t)
    P += [W.ramp_mesh(GREY).T(s * 4.4, MD, zd(L + 0.75)) for s in (-1, 1)] + [box(16.8, 0.3, 1.2, GREY).T(0, MD - 0.32, zd(L + 0.35))]
    hw = lambda d: float(half(d, UD)) - 0.04; hh = lambda d: float(half(max(d, G0), HD)) - 0.04
    P += [S.floor(0.4, L - 0.04, UD, hw, [], DECK), S.floor(G0 - 0.9, G1, HD, hh, [], DECK), S.floor(21, 50, AD, lambda d: float(half(d, AD)) - 0.04, [], DECK), S.floor(50, 84.4, AD, lambda d: 8.1, [], DECK), S.floor(26.4, 72.6, BD, lambda d: 7.8, [], DECK), S.floor(27.4, 38.6, RF, lambda d: 6.6, [], WHITE)]
    for a in ((50, 84.4, AD, 8.1), (26.4, 72.6, BD, 7.8), (27.4, 38.6, RF, 6.6)):                # the edges of the roofs
        d0_, d1_, y, w = a; P += [box(0.1, 0.2, d1_ - d0_, WHITE).T(s * w, y - 0.17, zd((d0_ + d1_) / 2)) for s in (-1, 1)] + [box(2 * w, 0.2, 0.1, WHITE).T(0, y - 0.17, zd(q)) for q in (d0_, d1_)]
    for s in (-1, 1):
        for x, y, w, h in ((13.0, 11.2, 2.4, 2.6),):                                             # the anchor in its dark square
            e = float(half(x, y)); _x, qo, _i = S.port_at(x, y, s); n = np.array([s, 0, 0]); m = box(w, h, 0.1, DARK).T(0, -h / 2, 0); R_ = W.turn_of(qo); m.v = m.v @ R_.T + [s * (e + 0.03), y, zd(x)]; P.append(m)
            a = merge([box(0.3, 2.2, 0.3, GREY).T(0, -1.0, 0.25), box(1.9, 0.5, 0.35, GREY).T(0, -1.2, 0.3), box(0.3, 1.2, 0.3, GREY).T(0.8, -1.1, 0.35), box(0.3, 1.2, 0.3, GREY).T(-0.8, -1.1, 0.35)]); a.v = a.v @ R_.T + [s * (e + 0.03), y, zd(x)]; P.append(a)
        for q, y, w, h in W.WIN:
            xx, qo, _i = S.port_at(q, y, s); put("window", s * (float(half(q, y)) + 0.02), y - wc[1] * h / wy, zd(q), qo, np.array([w / wx, h / wy, 1.0]))
        q, y, w, h = W.PILOT; P.append(box(0.06, h, w, (0.1, 0.36, 0.52)).T(s * (float(half(q, y)) + 0.02), y - h / 2, zd(q)))
        # forecastle and after deck: winches, bitts, vents
        put("winch", s * 2.5, UD, zd(8.6), _q(0 if s > 0 else math.pi, 1)); put("winch", s * 4.6, UD, zd(13.5), _q(0 if s > 0 else math.pi, 1)); put("winch", s * 4.0, UD, zd(160.6), _q(math.pi / 2, 1))
        for d in (4.4, 7.5, 11.8, 15.4, 96.0, 134.0, 146.0, 161.5): put("bitts", s * (hw(d) - 1.0), UD, zd(d))
        for d, x, y in ((5.6, 0.9, UD), (15.2, 6.4, UD), (85.5, 3.0, HD), (89.0, 3.0, HD), (86.5, 7.0, HD), (90.0, 7.0, HD), (52.0, 2.5, BD), (60.0, 2.5, BD), (68.0, 2.5, BD), (78.0, 3.5, AD)): put("vent", s * x, y, zd(d))
        P += rail([(s * (hw(d) - 0.08), UD + 1.1, zd(d)) for d in (G1 + 0.3, 104, FN0 - 1)], 0.6) + rail([(s * (hw(d) - 0.08), UD + 1.1, zd(d)) for d in (FN1 + 1, 145, L - 0.5)], 0.6) + rail([(s * (hh(d) - 0.05), HD + 0.9, zd(d)) for d in (50.5, 70, G1 - 0.2)], 0.4)
        P += rail([(s * (float(half(d, AD)) - 0.1), AD, zd(d)) for d in np.linspace(21.2, 49.8, 8)]) + rail([(s * 8.0, AD, zd(72.8)), (s * 8.0, AD, zd(84.2))]) + rail([(s * 7.7, BD, zd(38.8)), (s * 7.7, BD, zd(72.4))])
        # bridge wings
        m = S.floor(28.0, 31.4, BD, lambda d: 11.2, [(28.0, 31.4, -7.7, 7.7)], DECK); P.append(Mesh(m.v, m.f[m.v[m.f][:, :, 0].mean(1) * s > 0], m.c)); q = [(s * 7.8, zd(28.0)), (s * 11.2, zd(28.0)), (s * 11.2, zd(31.4)), (s * 7.8, zd(31.4))]
        P += [wall(a, b_, BD - 0.15, BD + 1.1, [], WHITE, 2.0) for a, b_ in zip(q[:-1], q[1:])] + [box(0.16, BD - AD, 0.16, WHITE).T(s * 10.6, AD, zd(e)) for e in (28.6, 30.8)]
        for d in (56.5, 65.5, 74.5):
            put("boat", s * 10.2, HD + 1.5, zd(d))
            for e in (-2.8, 2.8): P += [tube([(s * 9.0, HD, zd(d + e)), (s * 9.0, HD + 2.6, zd(d + e)), (s * 9.5, HD + 3.6, zd(d + e)), (s * 10.6, HD + 3.8, zd(d + e))], 0.14, WHITE, seg=8), tube([(s * 10.3, HD + 3.8, zd(d + e)), (s * 10.2, HD + 2.4, zd(d + e))], 0.03, GREY, seg=4), box(0.7, 0.35, 0.3, WHITE).T(s * 10.2, HD, zd(d + e))] + [box(0.12, 1.4, 0.2, WHITE).T(s * 10.2, HD + 0.2, zd(d + e))]
        # funnel, its raked cap and pipes; portal; screws, shafts, rudders
        f = W.funnel_mesh(); f.c = np.where(np.abs(f.c - W.GOLD).sum(1)[:, None] < 0.01, GOLD, NAVY); P.append(f.T(s * W.FN[2], UD - 0.02, zd(123)))
        a = np.linspace(0, 2 * math.pi, 33)[:-1]; v = [(1.75 * np.sign(math.sin(q)) * abs(math.sin(q)) ** 0.6 * (1 - 0.4 * max(0, -math.cos(q))), 0.0, 4.6 * math.cos(q) - (2.6 if math.cos(q) < -0.3 else 0) - 0.5) for q in a]; n = len(v)
        cap = Mesh(v + [(x, yy + 0.3, z) for x, yy, z in v] + [(0, 0, -1.0), (0, 0.3, -1.0)], [w for i in range(n) for j in [(i + 1) % n] for w in ((i, n + j, j), (i, n + i, n + j), (2 * n, j, i), (2 * n + 1, n + i, n + j))], NAVY); cap.v[:, 1] += 0.06 * np.maximum(0, -cap.v[:, 2] - 3); P.append(cap.T(s * W.FN[2], UD + 10.45, zd(123)))
        for k in (-2.2, -0.3, 1.6): P.append(cyl(0.42, 0.42, 1.0, DARK, seg=12).T(s * W.FN[2], UD + 10.7, zd(123 - k)))
        P.append(box(1.3, 9.0, 1.6, WHITE).T(s * 8.8, UD, zd(156.5))); P.append(tube([(s * 6.5, UD + 9.8, zd(157.4)), (s * 6.2, UD + 10.3, zd(L + 0.4))], 0.05, DARK, seg=5))
        import Q25173_wreck as TI
        sc = TI.screw(W.SR, 4, s); sc.c[:] = (0.62, 0.46, 0.2); P.append(sc.T(s * W.SX, W.SY, zd(W.SD))); P.append(cyl(0.42, 0.5, 14.0, BOTTOM, seg=14).R(math.pi / 2, 0, 0).T(s * W.SX, W.SY, zd(W.SD - 0.2)))
        for e in (-1, 1): P.append(box(0.35, 4.4, 1.3, BOTTOM).R(0, 0, e * 0.42).T(s * W.SX + e * 0.1, W.SY + 0.1, zd(W.SD - 1.6)))
        P += [box(0.42, 5.2, 3.0, BOTTOM).T(s * W.SX, 1.2, zd(W.SD + 4.6)), cyl(0.28, 0.28, 1.6, BOTTOM, seg=8).T(s * W.SX, 5.9, zd(W.SD + 4.0))]
    fin = box(0.7, 5.6, 22.0, BOTTOM); k = fin.v[:, 2] < 0; fin.v[k & (fin.v[:, 1] < 1), 1] += 3.6; P.append(fin.T(0, 0.6, zd(137.0)))
    P += [box(18.9, 1.1, 1.7, WHITE).T(0, UD + 9.0, zd(156.5))] + rail([(-9.2, UD + 10.1, zd(156.5)), (9.2, UD + 10.1, zd(156.5))])
    # the covered deck: its ribbed front, its open after end
    w = hw(G0); walls((w, zd(G0)), (-w, zd(G0)), UD, HD, "+z", (w - 8.6, w + 8.6), (1, 1), 0)
    P += [box(0.22, HD - UD - 0.5, 0.35, WHITE).T(x, UD + 0.2, zd(G0) + 0.18) for x in np.linspace(-6.4, 6.4, 7)] + [box(13.4, 0.25, 0.4, WHITE).T(0, UD + q, zd(G0) + 0.2) for q in (0.2, 4.7)]
    P.append(wall((-hw(G1), zd(G1)), (hw(G1), zd(G1)), UD, HD + 0.1, [(hw(G1), 2.3, 18.6, 4.6)], WHITE, 3.0)); P.append(S.cross(60.0, UD - 0.05, HD + 0.05, [], DARK))
    P += rail([(x, HD, zd(G0 - 0.75)) for x in (-hh(G0) + 0.2, hh(G0) - 0.2)]) + rail([(x, HD, zd(G1 - 0.2)) for x in (-hh(G1) + 0.2, hh(G1) - 0.2)]) + rail([(-8.0, AD, zd(84.2)), (8.0, AD, zd(84.2))]) + rail([(-7.7, BD, zd(72.4)), (7.7, BD, zd(72.4))])
    # houses
    w = float(half(21, HD)) - 0.05; walls((w, zd(21.0)), (-w, zd(21.0)), HD, AD, "+z", (), (1.35, 1.0), 1.75)
    for s in (-1, 1):
        f = "+x" if s > 0 else "-x"; walls(*side(s * 7.6, 50, 84, s), HD, AD, f, (14.0, 27.0) if s > 0 else (9.0, 22.0), (0.6, 0.6), 1.7); walls(*side(s * 7.4, 27, 72, s), AD, BD, f, (12.0, 33.0), (0.6, 0.6), 1.7); walls(*side(s * 6.2, 28, 38, s), BD, RF, f, (7.6,) if s > 0 else (2.4,), (1.3, 1.0), 2.4, 1.7)
    we = float(half(50, HD)) - 0.05
    walls((-we, zd(50)), (we, zd(50)), HD, AD, "-z", (1.8, 2 * we - 1.8), (0.5, 0.5), 0); walls((-7.6, zd(84)), (7.6, zd(84)), HD, AD, "-z", (4.0, 11.2), (0.6, 0.6), 2.2); walls((7.4, zd(27)), (-7.4, zd(27)), AD, BD, "+z", (7.4,), (0.7, 0.7), 1.6); walls((-7.4, zd(72)), (7.4, zd(72)), AD, BD, "-z", (3.4,), (0.6, 0.6), 2.4)
    walls((6.2, zd(28)), (-6.2, zd(28)), BD, RF, "+z", (), (1.45, 1.05), 1.75, 1.7); walls((-6.2, zd(38)), (6.2, zd(38)), BD, RF, "-z", (3.2,), (0.8, 0.8), 3.0)
    # the mast, the light mast between the funnels and the bridge that joins it to them
    P += [lathe([(1.0, 0), (0.6, 2.0), (0.42, 5.8)], WHITE, seg=14).T(0, RF, zd(35)), lathe([(0, 0), (1.1, 0.05), (1.1, 0.2), (0, 0.25)], WHITE, seg=16).T(0, RF + 5.7, zd(35)), box(4.6, 0.16, 0.3, WHITE).T(0, RF + 4.2, zd(34.8)), box(3.6, 0.35, 0.3, WHITE).T(0.1, RF + 6.4, zd(34.6)), cyl(0.2, 0.2, 0.6, GREY, seg=8).T(0.1, RF + 5.9, zd(34.6)), tube([(0, RF + 5.9, zd(35)), (0, RF + 9.6, zd(35.1))], 0.09, WHITE, seg=8), box(3.4, 0.14, 0.14, WHITE).T(0, RF + 8.2, zd(35))]
    P += [tube([(s * 1.9, RF + 4.3, zd(34.8)), (s * 1.9, RF + 5.0, zd(34.8))], 0.1, DARK, seg=8) for s in (-1, 1)] + [tube([(s * 5.6, RF, zd(36)), (s * 5.7, RF + 6.5, zd(36.4))], 0.03, WHITE, seg=4) for s in (-1, 1)]
    y = UD + 8.6; P += [tube([(-8.3, y + q, zd(119.6 + e)), (8.3, y + q, zd(119.6 + e))], 0.07, DARK, seg=5) for q in (0, 0.9) for e in (-0.45, 0.45)]
    xs = np.linspace(-8.3, 8.3, 13); P += [tube([(xs[i], y + 0.9 * (i % 2), zd(119.6 + e)), (xs[i + 1], y + 0.9 * ((i + 1) % 2), zd(119.6 + e))], 0.045, DARK, seg=4) for i in range(12) for e in (-0.45, 0.45)]
    P += [tube([(-6.6, y, zd(119.6)), (-6.6, y + 7.5, zd(119.6))], 0.16, DARK, seg=8), box(1.4, 0.1, 0.1, DARK).T(-6.6, y + 6.0, zd(119.6))]
    # the lorries on deck: four rows, chained
    r = np.random.default_rng(1980)
    for i, x in enumerate((-5.6, -1.9, 1.9, 5.6)):
        for k, d in enumerate((66.5 + i % 2, 82.0, 97.5, 113.2, 129.0, 144.2)):
            if k == 5 and i in (0, 3): continue
            put(f"lorry_{[0, 1, 2, 3, 5, 0, 2][int(r.integers(7))]}", x + r.normal(0, 0.05), UD + 0.01, zd(d - 3.0), _q(r.normal(0, 0.004), 1))
    put("lada", 8.2, UD + 0.01, zd(148), _q(0.02, 1))
    m = merge([p for p in P if p is not None and len(p.f)]); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1)
    from scenekit import instances
    sh = {f"lorry_{k}": W.lorry(K, k) for k in range(6)} | {"boat": W.tint(K, K.part("boat"), (0.95, 0.4, 0.1)), "lada": W.tint(K, K.part("lada"), (0.12, 0.25, 0.55))}
    fit = [("fittings_" + k, sh[k] if k in sh else K.part(k), "cargo", instances(np.array([e[0] for e in E], float), rot=np.array([e[1] for e in E]), scale=np.array([e[2] for e in E]))) for k, E in I.items()]
    print("sailing", len(m.f), {k: len(v) for k, v in I.items()})
    return m, fit


FN0, FN1 = W.FN[:2]
