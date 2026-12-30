"""
HMS Victoria: the wreck standing on her bow and the battleship of 1893. Used by Q1502183_hms_victoria.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published sizes (103.6 by 21.3 m) and public-domain photographs: the low forecastle, one round turret with two 16.25-inch guns, the superstructure with its rounded front, two funnels abreast, one mast. The wreck after the published
accounts of 2004: on end, some 30 m of her bow in the mud, the screws towards the surface. Exact damage, what lies at her foot and the inside are approximate. A war grave: nothing of her crew is shown.
"""
import math

import numpy as np

from hullkit import Things, corrode, qmul, _q
from meshkit import Mesh, box, cyl, lathe, tube, crumple, fbm, sstep, grid
from warkit import Warship, steel_doors, P2, DARK, rifle
from wreckkit import refine, wall
from yardkit import keep, both, gun, engine, Lay

L, B, WL, MD, SS, BD = 103.6, 21.3, 8.15, 11.2, 13.9, 16.4; TUR, FOOT = 23.5, 30.0
NEW = dict(hull=(0.09, 0.09, 0.1), low=(0.36, 0.13, 0.1), boot=(0.8, 0.78, 0.72), deck=(0.6, 0.5, 0.35), iron=(0.34, 0.35, 0.36), sup=(0.84, 0.83, 0.79), black=(0.07, 0.07, 0.08), grey=(0.36, 0.37, 0.38), wood=(0.45, 0.32, 0.19), fun=(0.78, 0.6, 0.3), buff=(0.78, 0.6, 0.3), brass=(0.62, 0.48, 0.2), glass=(0.1, 0.12, 0.14), shell=(0.5, 0.45, 0.25), white=(0.85, 0.85, 0.82), gold=(0.7, 0.55, 0.2)); NEW["in"] = (0.8, 0.8, 0.76)
OLD = dict(hull=(0.4, 0.37, 0.31), low=(0.41, 0.33, 0.25), boot=(0.4, 0.36, 0.3), deck=(0.42, 0.36, 0.27), iron=(0.37, 0.34, 0.29), sup=(0.47, 0.44, 0.37), black=(0.3, 0.25, 0.2), grey=(0.41, 0.37, 0.31), wood=(0.35, 0.28, 0.19), fun=(0.44, 0.38, 0.29), buff=(0.44, 0.38, 0.29), brass=(0.5, 0.42, 0.24), glass=(0.16, 0.17, 0.17), shell=(0.44, 0.38, 0.24), white=(0.52, 0.5, 0.44), gold=(0.5, 0.43, 0.27)); OLD["in"] = (0.5, 0.47, 0.4)


class Ship_(Warship):
    def drift(self, *a, **k): return Mesh(np.zeros((0, 3)), np.zeros((0, 3), int), (0.4, 0.4, 0.4))
    def cables(self, *a, **k): return []


Y = Ship_(L, B, MD, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4.2, 6.5, 9.0, 12.0], [9.0, 3.6, 0.0, 1.6, 3.0, 3.4]), rise=(0.79, 0.955, 6.6), sheer=(0.5, 0.3), ent=(34, 27), entp=(1.0, 0.75), enty=(2.0, 9.0), run=(0.66, 2.2, 0.34, 0.5), runy=(3.0, 8.5), bilge=(3.4, 1.6), full=(1.9, 8.0), end=7.0, rows=[0, 1.2, 2.6, 4.0, 5.4, 6.4, 7.7, 9.0, 10.3, 12.2], plate=6.0)
C, W, zd, dist, F, Z = Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z; UP = lambda d: float(Y.deck_at(d)); Y.top = lambda d: UP(d) + 0.04; Y.stations = np.r_[np.linspace(L - 7, L - 0.02, 12)]
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.35)[:, None], C["low"], np.where((np.asarray(y) < WL)[:, None], C["boot"], C["hull"]))
HATCH = [(44.0, 47.4, 1.7), (69.0, 72.0, 1.6), (84.5, 87.0, 1.4)]; LD, PF = lambda d: 8.5, lambda d: 5.9
SPEC = dict(top=UP, bottom=1.4, first=20, decks=[(LD, 20, 98), (PF, 22, 92), (1.4, 22, 84)], holes=HATCH, bulks=[(d, 0.6, UP, [LD, PF, 1.4]) for d in (34, 43, 50.5, 58.5, 66.5, 77.0, 88.0)], longs=[(43, 77, 0, 1.4, 5.8)], cabins=[(35, 43, 3.4, LD), (74, 95, 3.6, LD)], mess=[(48, 68, LD, 3.4, 9.0)], shafts=[(76, 92, s * 3.6, 3.2) for s in (-1, 1)], web=0)


def house(pts, y0, y1, win, seed, holes=(), rot=0.06, dark=True):
    """Walls along the points (x, d), seen from outside from port aft round by the bow; win: (width, height, centre, one every) round ports; holes [(point, along, centre, width, height)] stay open in both ships."""
    P = []; ww, wh, wc, st = win
    for i, ((x0, d0), (x1, d1)) in enumerate(zip(pts[:-1], pts[1:])):
        p, q = (x0, float(zd(d0))), (x1, float(zd(d1))); ln = math.hypot(q[0] - p[0], q[1] - p[1]); H = [h[1:] for h in holes if h[0] == i]; n = int((ln - 0.5) / st) if st else 0; us = [(k + 0.5) * ln / n for k in range(n)] if n else []; us = [u for u in us if all(abs(u - h[0]) > (h[2] + ww) / 2 + 0.15 for h in H)]
        P.append(Z(wall(p, q, y0, y1, list(H) + ([] if Y.NEW else [(u, wc, ww, wh) for u in us]), C["sup"], 1.3), rot, seed + i)); yaw = math.atan2(-(q[1] - p[1]), (q[0] - p[0])) + math.pi
        for u in us if Y.NEW else (): x, z = p[0] + (q[0] - p[0]) * u / ln, p[1] + (q[1] - p[1]) * u / ln; P += [cyl(ww / 2 * k_, ww / 2 * k_, 0.05 + 0.02 * j, c, seg=12).R(P2, 0, 0).R(0, yaw, 0).T(x, y0 + wc, z) for j, (k_, c) in enumerate(((1.25, C["grey"]), (1.0, C["glass"])))]
    return P


def bowed(x, a, b, ln, n=7): return [(x, b)] + [(x * math.cos(t) ** 0.8 if t < P2 - 1e-6 else 0.0, a + ln - ln * math.sin(t)) for t in np.linspace(0, P2, n)][:-1] + [(-x * math.cos(t) ** 0.8 if t < P2 - 1e-6 else 0.0, a + ln - ln * math.sin(t)) for t in np.linspace(P2, 0, n)] + [(-x, b), (x, b)]
def slab(pts, y, seed, col=None, over=0.35, holes=()):
    """The deck over a house: its outline, a little wider."""
    q = np.array(pts[:-1]); xs = lambda d: float(np.interp(d, *(lambda e: (e[:, 1], e[:, 0]))(np.array(sorted([(max(x, 0.05) + over, dd) for x, dd in q if x >= 0], key=lambda e: e[1])))))
    return Y.plating(q[:, 1].min() - over * 0.5, q[:, 1].max() + 0.2, y, holes=holes, x=xs, rot=0.08, seed=seed, col=col or C["deck"])


def six(): return gun(C, 4.6, 0.12, 0.05, shield=False, h=1.0)


def big_turret(el=0.02):
    P = [lathe([(4.75, 0), (4.75, 2.35), (4.6, 2.5), (0, 2.62)], C["sup"], seg=44)] + [lathe([(0.55, 0), (0.55, 0.5), (0.4, 0.75), (0, 0.8)], C["grey"], seg=14).T(x, 2.55, z) for x, z in ((-1.9, 1.6), (1.9, 1.6), (0, -1.6))]
    for x in (-1.35, 1.35): P += [refine(box(1.35, 1.35, 0.1, DARK), 1).T(x, 0.75, 4.45), rifle(C, 9.6, 0.206, 0.62, el, seg=18).T(x, 1.45, 3.6)]
    return keep(P)


SUP = bowed(8.9, 32.0, 92.0, 7.0); GUNS = [51.0, 57.5, 64.0, 70.5, 77.0, 83.5]


def hull(T, r, a, b, **k):
    new = Y.NEW; P = Y.hull(a, b, 0.07, 21, cell=3.0, fine=1.2, step=1.5) + [Y.transom()]; P.append(Y.plating(max(a, 0.6), L - 0.3, UP, holes=HATCH, rot=0.07, seed=31))
    for m in Y.belt(max(a, 26), 75, 6.45, 9.0, 0.16, 4.6): P.append(corrode(m, 0.03, 60, cell=2.8, fine=1.0) if not new and len(m.f) > 200 else m)
    Y.row(T, max(a + 1, 8), 98, lambda d: 10.1, 3.4, sc=1.0); Y.row(T, 74, 98, lambda d: 7.6, 3.2, sc=0.9)
    P += [refine(box(0.55, 6.2, 15.0, C["low"]), 1.8).T(0, 0.25, zd(91.8))] + Y.twin(94.4, 3.7, 3.0, 2.45, 4) + Y.rudder(100.4, 1.1, 7.4, 4.2, t=0.28) + Y.bilge_keels(38, 74)
    for s in (-1, 1):
        for q in (6, 14, 95.5, 99): T.put("bitts", q, s * (W(q, UP(q) - 0.2) - 1.3), UP(q), 0.0, s=0.9) if q > a else None
        for u, v in ((4, 31), (92.5, 101.5)):
            if v > a and u > a: P += Y.rail(Y.edge(u, v, UP, s, 0.25, n=7), 36 + s + u, 0.6, post=2.1)
        P += Y.strake(max(a, 6), 100, lambda d: UP(d) - 0.24, lambda d: UP(d) - 0.06, C["gold"], off=0.03) if new and s > 0 else []
        for q in (28.0, 88.0): P += [refine(tube([(s * (W(q, 7) + 0.1), 7.2, zd(q)), (s * (W(q, 9) + 0.12), 9.6, zd(q + 6))], 0.12, C["wood"], seg=6), 2)] if q > a and False else []
    # the stern walk of an admiral's ship
    wk = [(s * float(np.interp(k, [0, 1], [W(98.5, 9.6) + 0.9, 0.0])), 9.5, zd(98.2 + 6.4 * k ** 0.6)) for s in (1,) for k in np.linspace(0, 1, 7)]; wk = wk + [(-x, y, z) for x, y, z in wk[::-1][1:]]; inn = [(float(np.sign(x)) * max(abs(x) - 1.0, 0), y, z + (1.0 if abs(x) < 2 else 0.35)) for x, y, z in wk]; n = len(wk); m = Mesh(wk + inn, [t for i in range(n - 1) for t in ((i, i + 1, n + i), (i + 1, n + i + 1, n + i))], C["sup"]); P += [both(refine(m, 1.2))] + Y.rail(wk, 77, 0.45, post=1.3)
    return P


def upper(T, r):
    new = Y.NEW; g, s_ = C["grey"], C["sup"]; P = house(SUP, UP(60) - 0.05, SS, (0.42, 0.42, 1.55, 2.6), 100, holes=[(0, 92.0 - d, 1.45, 2.1, 1.7) for d in GUNS] + [(13, d - 39.0, 1.45, 2.1, 1.7) for d in GUNS] + [(14, 8.9, 1.1, 1.1, 2.05)]) + [slab(SUP, SS, 121, holes=HATCH)] + Y.beams(39, 91.5, lambda d: SS, 2.2, 0.2, x=lambda d: 8.85, holes=HATCH)

    for d in GUNS:
        for s in (-1, 1): P += [six().R(0, s * P2, 0).T(s * 6.7, UP(d) - 0.02, zd(d))]
    for d in (47.8, 54.2, 60.7, 67.2, 73.7, 80.2): P += [corrode(wall((e * 4.2 + (4.6 if e > 0 else 0), zd(d)), (e * 4.2 + (0 if e > 0 else -4.6), zd(d)), UP(d), SS - 0.05, [(2.3, 1.1, 0.95, 2.0)], C["in"], 1.6), 0 if new else 0.09, 140 + int(d) + e) for e in (-1, 1)] if not new else []       # the screens between the guns
    # the second storey: conning tower, chart house, the officers' cabins aft; the bridge over it
    H2 = bowed(5.6, 34.0, 45.0, 4.0, 5); P += house(H2, SS - 0.04, BD, (0.42, 0.42, 1.5, 2.0), 160) + [slab(H2, BD, 171, over=1.2)]; H3 = bowed(6.2, 73.5, 89.0, 2.0, 7); P += house(H3, SS - 0.04, BD, (0.42, 0.42, 1.5, 2.2), 180) + [slab(H3, BD, 191, over=0.5)]
    P += [refine(lathe([(1.9, 0), (1.9, 2.3), (1.75, 2.45), (0, 2.5)], s_, seg=24), 1.6).T(0, BD - 0.02, zd(36.5))] + [box(0.8, 0.14, 0.06, DARK).R(0, t, 0).T(1.9 * math.sin(t), BD + 1.75, zd(36.5) + 1.9 * math.cos(t)) for t in (-1.0, -0.4, 0.4, 1.0)]
    H4 = [(2.6, 44.0), (2.6, 40.2), (-2.6, 40.2), (-2.6, 44.0), (2.6, 44.0)]; P += house(H4, BD - 0.03, 18.7, (0.7, 0.7, 1.5, 1.15), 200) + [slab([(3.0, 44.4), (3.0, 39.8), (-3, 39.8), (-3, 44.4), (3, 44.4)], 18.7, 205, col=C["iron"], over=0.0)] + [refine(box(19.5, 0.14, 2.6, C["deck"]), 1.8).T(0, BD - 0.05, zd(42.2))] + [refine(tube([(s * 9.2, SS, zd(42.2 + e)), (s * 9.2, BD, zd(42.2 + e))], 0.09, g, seg=6), 2) for s in (-1, 1) for e in (-1.1, 1.1)]
    for s in (-1, 1):
        P += Y.rail([(s * 9.6, BD + 0.08, zd(40.9)), (s * 9.6, BD + 0.08, zd(43.5))], 210 + s, 0.4) + Y.rail([(s * 9.1, SS, zd(46)), (s * 9.1, SS, zd(91.5))], 220 + s, 0.55, post=2.3) + Y.rail([(s * 6.6, BD, zd(74)), (s * 6.6, BD, zd(89))], 224 + s, 0.5, post=2.0) + Y.ladder((s * 7.4, UP(31) - 0.02, zd(29.8)), (s * 7.0, SS, zd(32.6)), 0.8)
        P += Y.funnel(53.5, SS - 0.1, 1.0, 1.0, 1.0)[:0]
        q = Y.funnel(54.0, SS - 0.05, 1.55, 2.0, 11.5 if new else 3.6, 0.0, bands=[(10.6, 11.5, C["black"])] if new else (), rot=0.16, seed=230 + s, pipe=new); [m.T(s * 3.6, 0, 0) for m in q]; P += q
        for d, x, ln in ((49.5, 7.4, 0.9), (59.5, 7.4, 1.0), (66.0, 7.4, 1.0)): T.put("boat", d, s * x, SS + 0.55, 0.0, s=ln) if new else None; P += [refine(box(0.25, 0.6, 2.2, C["wood"]), 1.2).R(0, P2, 0).T(s * x, SS, zd(d + e)) for e in (-1.6, 1.6)]
        for d, x, y in ((38.5, 5.0, BD), (47.5, 8.3, SS), (63, 8.3, SS), (76, 6.0, BD), (86, 6.0, BD)): P += [lathe([(0.4, 0), (0.4, 0.08), (0.15, 0.25), (0.13, 0.95)], g, seg=9).T(s * x, y, zd(d)), rifle(C, 2.0, 0.028, 0.08, 0.05, seg=8).R(0, s * P2, 0).T(s * x, y + 1.15, zd(d)), box(0.8, 0.8, 0.05, s_).R(0, s * P2, 0).T(s * (x + 0.35), y + 0.8, zd(d))]
        for d in (50, 58, 68, 72): P += [refine(lathe([(0.32, 0), (0.32, 1.6), (0.45, 1.8)], C["fun"] if new else g, seg=12), 1.4).T(s * 1.7, SS - 0.03, zd(d)), refine(lathe([(0.0, -0.32), (0.35, -0.25), (0.62, 0.3), (0.58, 0.32)], C["fun"] if new else g, seg=14, axis="z"), 1).T(s * 1.7, SS + 2.0, zd(d))]
    for a_, b_, w in HATCH: P += Y.coaming(a_, b_, w, SS, 0.55)
    aft = keep([gun(C, 8.2, 0.26, 0.04, shield=True, h=1.3)]); P.append(aft.R(0, math.pi, 0).T(0, UP(94), zd(95.0)))
    if new:
        P += Y.mast(61.5, SS, 38.5, 0.48, tree=(15.0, 3.0)) + [refine(lathe([(1.5, 0), (1.7, 1.1), (1.62, 1.1), (1.4, 0.08), (0, 0.08)], s_, seg=20), 1.2).T(0, y, zd(61.5)) for y in (24.5, 31.0)] + [tube([(0, 38.0, zd(61.5)), (0, 47.0, zd(61.5))], 0.11, C["buff"], seg=7), refine(tube([(-6, 36.2, zd(61.4)), (6, 36.2, zd(61.4))], 0.1, C["buff"], seg=6), 3)] + [tube([(0, 31.0, zd(61.5)), (s * 8.7, SS, zd(61.5 + e))], 0.03, C["black"], seg=4) for s in (-1, 1) for e in (-4, 0, 4)] + [tube([(0, 45, zd(61.5)), (0, UP(1.5) + 5, zd(4.2))], 0.022, C["black"], seg=3), tube([(0, UP(4), zd(4)), (0, UP(4) + 6.5, zd(3.8))], 0.07, C["buff"], seg=6), tube([(0, UP(102), zd(102.4)), (0, UP(102) + 7, zd(103.4))], 0.07, C["buff"], seg=6)]
        P += [refine(lathe([(5.3, -0.4), (5.3, 0.75), (5.0, 0.8), (0, 0.8)], s_, seg=44), 2.5).T(0, UP(TUR), zd(TUR)), big_turret().T(0, UP(TUR) + 0.8, zd(TUR))]
        for s in (-1, 1): T.put("anchor", 8.5, s * (W(8.5, 10) + 0.3), 8.2, 0.0, s=1.1); T.put("capstan", 11.5, s * 1.9, UP(11.5), 0.0, s=1.0)
    else:
        P += Y.mast(61.5, SS - 0.05, 19.0, 0.48, rungs=False)                                                   # the stump
    return P


# ── The wreck, on end ────────────────────────────────────────────────────────
class End(Lay):
    """Standing on her bow: d = FOOT at the level of the mud, her decks towards +z, leaning a little."""

    def __init__(self, lean, side, yaw, seed, warp=0.12): super().__init__(L, 0, yaw, FOOT, seed, warp=warp); self.q = qmul(_q(yaw, 1), qmul(_q(side, 2), _q(P2 - lean, 0)))
    turn = property(lambda self: self.q)

    def __call__(self, v):
        v = np.asarray(v, float).copy(); o = v.copy()
        for c in (0, 1, 2): v[:, c] += (fbm(o, 0.12, self.seed + c, 2) - 0.5) * 2 * self.warp
        v = v - [0, 6.0, float(zd(FOOT))]; u, w = np.array(self.q[:3]), self.q[3]; t = 2 * np.cross(np.broadcast_to(u, v.shape), v); return v + w * t + np.cross(np.broadcast_to(u, v.shape), t)


LAY = End(0.05, 0.03, 0.3, 1893)


def scotch(x, d):
    """A round boiler with its furnaces."""
    q = [refine(lathe([(0, 2.6), (2.1, 2.6), (2.2, 2.45), (2.2, -2.45), (2.1, -2.6), (0, -2.6)], C["grey"], seg=26, axis="z"), 1.8)] + [lathe([(0.52, 0), (0.52, 0.16), (0.44, 0.17), (0, 0.1)], C["black"], seg=14, axis="z").T(e, -0.9 + 0.35 * abs(e), 2.58) for e in (-1.15, 0, 1.15)]; return [m.T(x, 3.7, zd(d)) for m in q]


def wreck():
    Y.mode(False); SPEC["slim"] = 0.05; r = np.random.default_rng(1893); T = Things(L, LAY, LAY.turn, ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole")); a = 25.0
    h, i = Y.section(T, r, hull, SPEC, a, L, 3, None, []); u = keep(upper(T, r)); u = Mesh(u.v, u.f, u.c)
    inn = [m for x in (-3.3, 3.3) for d in (47.0, 54.6, 62.4) for m in scotch(x, d)] + [engine((0.62, 0.95, 1.35), 5.6, C, length=8.2, bed=3.0).T(s * 3.4, 1.4, zd(67.6)) for s in (-1, 1)]; i = keep([i] + inn); crumple(u, 0.12, 0.25, 77)
    h.v, i.v, u.v = LAY(h.v), LAY(i.v), LAY(u.v); h = keep([h, u]); out = [("hull", h), ("inside", i)]
    # at her foot, on the side of the decks: the mast, the funnels, the bridge, plates
    D = []; yaw = LAY.yaw; at = lambda m, x, z: m.R(0, yaw, 0).T(x * math.cos(yaw) + z * math.sin(yaw), 0, -x * math.sin(yaw) + z * math.cos(yaw))
    for s in (-1, 1): f = keep(Y.funnel(L / 2, 0, 1.55, 2.0, 7.5, 0, rot=0.25, seed=330 + s, pipe=False)); crumple(f, 0.35, 0.3, 811 + s); D.append(at(f.R(P2 - 0.05, s * 0.9, 0).T(0, 1.4, 0), s * 7.5, 15 + 4 * s))
    D += [at(Y._pole([(0, 0.35, q) for q in np.linspace(0, 19, 8)], np.linspace(0.46, 0.26, 8), C["buff"], 10).R(0, 0.5, 0), -12, 14)] + [at(m, x, z) for m, x, z in ((lathe([(1.5, 0), (1.7, 1.1), (1.62, 1.1), (1.4, 0.08), (0, 0.08)], C["sup"], seg=20).R(1.1, 0, 0.3).T(0, 0.9, 0), -2, 24), (refine(lathe([(1.9, 0), (1.9, 2.3), (1.75, 2.45), (0, 2.5)], C["sup"], seg=22), 1.4).R(1.7, 0, 0.2).T(0, 1.2, 0), 13, 9))]
    for m in Y.scraps(r, 44, 40, 62, (0.0, 15), 300, 0.3, (1.2, 4.5), ("sup", "deck", "iron"), 0.9): D.append(at(m, 0, 13))
    out.append(("debris_field", keep(D), "loose"))
    for n, q, *_ in out: print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    mud = grid(-34, 34, -34, 34, 40, 40, lambda X, Q: 2.4 * np.exp(-((np.hypot(X, Q) - 13.5) / 6.5) ** 2) * (0.6 + 0.8 * fbm(np.stack([X.ravel(), 0 * X.ravel(), Q.ravel()], 1), 0.09, 5).reshape(X.shape)) - 0.15, (0.55, 0.52, 0.45)); return out, T, [mud]


def sail(K):
    Y.mode(True); r = np.random.default_rng(1890); T = Things(L, lambda v: v, _q(0.0, 0), ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole")); P = hull(T, r, 0.02, L - 0.02); P = Y.waterline(Y.waterline(P[:2], WL - 0.35), WL) + P[2:] + upper(T, r) + steel_doors(T, C)
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
