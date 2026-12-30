"""
Two old wooden wrecks of the collection: the Greek ship of the Black Sea (L5) and the Gribshunden (Q20819337), as they lie and as they may have sailed. Used by L5_greek_ship.py and
Q20819337_gribshunden.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

No plans survive of either: the lines follow the published lengths, descriptions, ancient pictures and other ships of their time. What is a guess is said in each driver and in the card.
"""
import math

import numpy as np

from hullkit import _q
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, tear
from yardkit import Lay, keep
from woodkit import Wooden, Copies, timber, spar, bent, crow, rope, shrouds, sail, anchor, barrel, P2
from sailwarkit import Warship, Heap, World, pieces
from Q2616711_ship import C_NEW as AN, C_OLD as AO, body

# ── The Greek ship ───────────────────────────────────────────────────────────
GN = dict(AN); GN.update(hull=(0.52, 0.35, 0.19), low=(0.13, 0.115, 0.1), upper=(0.52, 0.35, 0.19), eye=(0.9, 0.88, 0.8)); GN["in"] = (0.5, 0.36, 0.21)
GO = dict(AO); GO.update(hull=(0.4, 0.33, 0.23), low=(0.38, 0.31, 0.22), upper=(0.42, 0.35, 0.24), rib=(0.4, 0.32, 0.21), rail=(0.43, 0.35, 0.24), deck=(0.43, 0.36, 0.25)); GO["in"] = (0.4, 0.33, 0.22)
GL = 23.0; G = Wooden(GL, 6.4, 2.35, 1.35, GN, GO, stem=lambda y: 2.3 * np.clip(1 - np.asarray(y, float) / 3.0, 0, 1) ** 1.6, post=lambda y: 3.0 * np.clip(1 - np.asarray(y, float) / 3.7, 0, 1) ** 1.5, sheer=(0.75, 1.25), bow=(8.6, 6.4, 0.95, 0.68), bowy=(0.4, 2.2), stern=(9.4, 7.0, 0.02, 0.03, 1.0, 0.7), sterny=(0.5, 2.6),
                      bilge=1.9, full=(1.9, 3.0), tumble=(3.0, 5.0, 0.02), rise=(0.86, 1.0, 0.35), strake=0.24, wales=((1.55, 1.75), (2.12, 2.35)), wale=0.08)
gz, gt = G.zd, lambda d: float(G.deck_at(d)); G.top = gt
BENCH = np.arange(6.4, 17.0, 1.12); GM = 9.6


def glivery(d, y):
    r = G.r_of(d, y); C = G.C; k = np.where((r < 1.35)[:, None], C["low"], C["hull"]); return np.where((((r > 1.55) & (r < 1.75)) | ((r > 2.12) & (r < 2.4)))[:, None], C["wale"], k)


G.livery = glivery


def ghull(new):
    C = G.C; wd = C["rib"]; W = G.W; spot = ((4.8, 2.3, 1.1, 0.35, 1), (13.4, 2.4, 1.6, 0.3, -1), (19.6, 2.5, 1.0, 0.4, 1))
    def cut(p, s): d = G.dist(p); r = G.r_of(d, p[:, 1]); return np.max([(1 - np.hypot((d - a) / u, (r - b) / v) + 0.7 * (fbm(p, 0.8, 7, 3) - 0.5)) * 2 for a, b, u, v, e in spot if e == s] or [np.full(len(p), -9.0)], 0)
    P = G.sides(0, GL, None if new else cut, step=0.8, cell=1.6, fine=0.32, thick=0.09) + G.sides(0.9, GL - 1.0, None if new else lambda p, s: cut(p, s) + 0.25, inset=0.2, r0=0.35, top=lambda d: gt(d) - 0.25, col=C["in"], step=0.9, thick=0.05, cell=1.8, fine=0.4)
    P += G.ribs(np.arange(1.6, GL - 1.6, 0.5), 0.3, lambda d: 2.3, w=0.12, h=0.13, inset=0.2, n=6)                       # the frames, inside a ceiling that is mostly gone
    for a, b in ((0.0, GL),):
        for m in G.cap(a, b, 0.2, 0.1, C["rail"], n=34, top=gt): P.append(m if new else tear(refine(m, 0.5), lambda p: cut(p - [0, 0.15, 0], 1 if m.v[:, 0].mean() > 0 else -1), thick=0.05))
    P += [timber([(0, float(y), gz(float(G.stem(y)) - 0.1)) for y in np.linspace(0, 3.0, 9)] + [(0, 3.7, gz(-0.45)), (0, 4.25, gz(-0.55))], 0.2, 0.32, wd, up=(0, 0, 1)), timber([(0, -0.1, gz(d)) for d in (2.2, 11, 20.2)], 0.24, 0.3, C["low"] if new else wd)]
    P += [timber([(0, float(y), gz(GL - float(G.post(y)) + 0.1)) for y in np.linspace(0, 3.6, 9)] + [(0, 4.5, gz(GL + 0.55)), (0, 5.3, gz(GL + 0.6)), (0, 5.85, gz(GL + 0.15)), (0, 5.95, gz(GL - 0.5))][: 4 if new else 2], 0.2, [0.32] * 9 + ([0.3, 0.26, 0.2, 0.12] if new else [0.3, 0.24]), wd, up=(0, 0, 1))]
    P += [G.planks(0.6, 4.1, lambda d: gt(d) - 0.35, cut=None if new else lambda p: 3 * (fbm(p, 0.8, 21, 3) - 0.66), step=0.7, fine=0.3), G.planks(18.2, GL - 0.5, lambda d: gt(d) - 0.35, cut=None if new else lambda p: 3 * (fbm(p, 0.7, 22, 3) - 0.68), step=0.7, fine=0.3)] + G.beams_(1.4, 4.2, lambda d: gt(d) - 0.38, 0.9, w=0.13, h=0.13, knees=False, less=0.24) + G.beams_(18.3, GL - 1, lambda d: gt(d) - 0.38, 0.9, w=0.13, h=0.13, knees=False, less=0.24)
    P += [G.planks(3.4, 18.4, lambda d: 0.42, less=0.5, step=0.9, cut=None if new else lambda p: 3 * (fbm(p, 0.6, 23, 3) - 0.6), fine=0.35)]
    for d in BENCH: P += [timber([(-W(d, gt(d) - 0.5) + 0.2, gt(d) - 0.5, gz(d)), (W(d, gt(d) - 0.5) - 0.2, gt(d) - 0.5, gz(d))], 0.3, 0.07, C["deck"])] + [timber([(e * 0.9, 0.42, gz(d)), (e * 0.9, gt(d) - 0.54, gz(d))], 0.09, 0.09, wd, up=(0, 0, 1)) for e in (-1, 1)]
    P += [box(0.7, 0.26, 0.9, wd).T(0, 0.36, gz(GM)), timber([(-2.6, gt(GM) - 0.44, gz(GM + 0.22)), (2.6, gt(GM) - 0.44, gz(GM + 0.22))], 0.24, 0.16, wd)]                                                     # the mast's step and partner
    return P


def oar(ln, bl, bw, col, r=0.045): return keep([spar((0, 0, 0), (0, -ln, 0), r, r, col, 7), timber([(0, -ln + 0.1, 0), (0, -ln - bl * 0.4, 0), (0, -ln - bl, 0)], [bw * 0.5, bw, bw * 0.8], 0.04, col, up=(0, 0, 1))])


def rudder(s, new):
    """A steering oar at the quarter with its tiller."""
    C = G.C; d = 20.4; x = G.W(d, gt(d) - 0.2) + 0.22; o = keep([spar((0, 1.4, 0), (0, -1.9, 0), 0.1, 0.09, C["rib"], 9, 5), timber([(0, -1.2, 0.02), (0, -2.0, 0.06), (0, -3.1, 0.1)], [0.5, 0.95, 0.8], 0.07, C["rib"], up=(1, 0, 0)), timber([(0, 1.25, 0), (-s * 1.0, 1.35, 0.15)], 0.08, 0.08, C["rib"])]); return [o.R(0.42 if new else 0.5, 0, 0).T(s * x, gt(d) + (0.15 if new else 0.1), gz(d)), timber([(s * (x - 0.6), gt(d) + 0.06, gz(d - 0.12)), (s * (x + 0.28), gt(d) + 0.06, gz(d - 0.12))], 0.14, 0.16, C["rib"])]


def greek_sail(K):
    G.mode(True); C = G.C; P = ghull(True) + rudder(1, True) + rudder(-1, True); R, V, S = [], [], [spar((0, 0.5, gz(GM)), (0, 11.4, gz(GM + 0.1)), 0.17, 0.09, C["spar"], 10, 7)]; y = gt(GM); t = np.array([0, 10.7, gz(GM + 0.1)]); a = 0.22; ux = np.array([math.cos(a), 0, -math.sin(a)]); c = t + (0, -0.2, 0.28); w = 4.6
    S += [spar(c - ux * w, c + ux * w, 0.09, 0.04, C["spar"], 8, 9, mid=True)]; f = np.array([0, y + 1.7, gz(GM) + 0.8]); V.append(sail([c + ux * w * 0.94 - (0, 0.1, 0), c - ux * w * 0.94 - (0, 0.1, 0), f - ux * w * 0.86, f + ux * w * 0.86], C["cloth"], 0.9, 12, side=-1, seed=4))
    R += [rope([c + ux * w * (0.92 * u), f + ux * w * (0.85 * u) + (0, 0.02, 0.35)], C["rope"], 0.012, -0.3) for u in np.linspace(-1, 1, 9)] + [rope([t, (0, 4.1, gz(-0.3))], C["rope"], 0.03), rope([t, (0, 4.4, gz(GL + 0.3))], C["rope"], 0.03)] + [rope([t - (0, 0.2, 0), (e * (G.W(GM + q, gt(GM) - 0.1)), gt(GM), gz(GM + q))], C["rope"], 0.022) for e in (-1, 1) for q in (0.5, 1.3, 2.1)] + [rope([c + ux * e * w * 0.97, (e * 1.6, gt(18.6), gz(18.6))], C["rope"], 0.016, 0.3) for e in (-1, 1)] + [rope([f + ux * e * w * 0.86, (e * 2.6, gt(16), gz(16.4))], C["rope"], 0.018, 0.2) for e in (-1, 1)]
    for d in BENCH[1:-1]:
        for e in (-1, 1): P.append(oar(4.6, 0.9, 0.2, C["spar"]).T(0, 1.5, 0).R(0, 0, e * 1.0).R(0, e * 0.12, 0).T(e * (G.W(d, gt(d) - 0.1) + 0.05), gt(d) + 0.12, gz(d - 0.25)))
    for e in (-1, 1):                                                                              # the eyes the Greeks painted on their bows
        for r, col, o in ((0.3, "eye", 0.02), (0.19, "wale", 0.035), (0.09, "black", 0.05)):
            v = [(e * (float(G.skin(1.9 + r * 1.35 * math.cos(q) * k, 2.55 + r * math.sin(q) * k, e)) + o), 2.55 + r * math.sin(q) * k, gz(1.9 + r * 1.35 * math.cos(q) * k)) for k in (0.01, 1) for q in np.linspace(0, 2 * math.pi, 21)[:-1]]; m = Mesh(v, [(i, (i + 1) % 20, 20 + i) for i in range(20)] + [((i + 1) % 20, 20 + (i + 1) % 20, 20 + i) for i in range(20)], C[col]); n = np.cross(m.v[m.f[25, 1]] - m.v[m.f[25, 0]], m.v[m.f[25, 2]] - m.v[m.f[25, 0]]); P.append(m if n[0] * e > 0 else Mesh(m.v, m.f[:, ::-1], m.c))
    P += [anchor(1.7, C["rib"], C["rib"]).R(0, P2, 0).R(0, 0, 0.3).T(1.7, gt(2.6) - 0.3, gz(2.6))]
    m = keep(P); print("greek", len(m.f)); return [("main", m, "wood"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], []


def greek_wreck():
    """Upright and nearly whole, silted up to the waterline; the mast standing, one steering oar in place, the other fallen beside her."""
    G.mode(False); C = G.C; r = np.random.default_rng(400); lay = Lay(GL, math.radians(5), 0.0, GL / 2, 41, trim=0.012, warp=0.05); S = Copies(GL, lambda v: v, _q(0.0, 0)); [S.add(f"plank{i}", bent(1.7 + 0.5 * i, 0.2, 0.06, 0.06 * (i - 1), C["rib"], 70 + i, 5)) for i in range(3)]; S.add("frame", bent(1.6, 0.13, 0.13, 0.35, C["rib"], 75, 6)); S.add("oar", keep([oar(3.0, 0.8, 0.2, C["rib"])]).R(0, 0, P2).T(-1.7, 0, 0))
    m = keep(ghull(False) + rudder(1, False) + [spar((0, 0.5, gz(GM)), (0.05, 9.4, gz(GM + 0.15)), 0.17, 0.11, C["spar"], 10, 8, broken=3)]); inside = keep([G.drift(1.6, GL - 1.8, lambda d: 0.5 + 0.35 * abs(d - 11) / 11, lambda d: G.W(d, 1.0) - 0.22, 44, 0.42, step=0.8)])
    lay.rest(m.v[(m.v[:, 1] < 0.6) & (G.dist(m.v) > 5) & (G.dist(m.v) < 18)], 1.0, 1.0); m.v, inside.v = lay(m.v), lay(inside.v)
    H = Heap(-20, 20, -24, 24, 0.12); H.under(m); y = C["spar"]
    L = keep([spar((-4.2, 0.12, 7.5), (-6.4, 0.1, -1.6), 0.1, 0.05, y, 8, 8, broken=4), rudder(-1, False)[0].R(0, 0, 0).T(0, 0, 0)]); L = keep([spar((-4.2, 0.12, 7.5), (-6.4, 0.1, -1.6), 0.1, 0.05, y, 8, 8, broken=4), keep([spar((0, 0.12, 1.6), (0, 0.1, -1.6), 0.1, 0.09, C["rib"], 9, 5), timber([(0, 0.08, -1.0), (0.05, 0.07, -1.8), (0.08, 0.05, -2.9)], [0.5, 0.95, 0.8], 0.07, C["rib"])]).R(0, 0.7, 0).T(-4.4, 0.02, -9.6)])
    for i in range(46):
        k = r.choice(["plank0", "plank1", "plank2", "frame", "oar"], p=[0.28, 0.24, 0.18, 0.14, 0.16]); e = 1 if r.random() < 0.5 else -1; H.drop(S, k, e * (3.4 + abs(r.normal(0, 2.4))), r.uniform(-14, 14), r.uniform(0, 6.28), r.uniform(0.7, 1.1), 0.5, 0.05)
    print("wreck", len(m.f), m.v.min(0).round(1), m.v.max(0).round(1)); return [("main", m), ("timbers", L, "loose")], [("silt", inside, "sediment")], (), S.list("loose_")


# ── Gribshunden ──────────────────────────────────────────────────────────────
import Q31357_ship as M  # noqa: E402

SN, SO = dict(M.C_NEW), dict(M.C_OLD); SN.update(upper=(0.5, 0.33, 0.17), rail=(0.55, 0.13, 0.08), blue=(0.55, 0.13, 0.08)); SL, SB, SMD = 35.0, 10.0, 5.2
S_ = Warship(SL, SB, SMD, 3.5, SN, SO, tiers=[(0, 8.0, SMD + 2.6), (0, 4.6, SMD + 4.6), (21.5, SL, SMD + 2.3), (27.5, SL, SMD + 4.4)], rows=[], rail=1.05, stem=lambda y: 5.6 * np.clip(1 - np.asarray(y, float) / 7.5, 0, 1) ** 1.6, post=lambda y: 1.6 * np.clip(1 - np.asarray(y, float) / 6.5, 0, 1), sheer=(1.2, 1.4),
             bow=(12.0, 7.5, 0.95, 0.5), bowy=(0.8, 4.6), stern=(12.5, 9.5, 0.04, 0.6, 1.1, 0.8), sterny=(2.0, 5.2), bilge=2.9, full=(1.9, 3.3), tumble=(4.4, 10.5, 0.24), rise=(0.88, 1.0, 0.3), strake=0.36, wales=((3.3, 3.6), (4.9, 5.2), (6.7, 6.95)), wale=0.12)
sz = S_.zd


def slivery(d, y):
    C = S_.C; r = S_.r_of(d, y); k = np.where((r < 3.3)[:, None], C["low"], np.where((r > SMD + 1.6)[:, None], C["upper"], C["hull"])); w = np.zeros(len(r), bool)
    for a, b in S_.wales: w |= (r > a) & (r < b)
    k = np.where(w[:, None], C["wale"], k); g = r - SMD; return np.where((S_.NEW & (((g > 2.95) & (g < 3.2) & (d > 21.5)) | ((g > 5.1) & (g < 5.35)) | ((g > 3.0) & (g < 3.25) & (d < 8))))[:, None], C["red"], k)


S_.livery = slivery


def keelwork():
    C = S_.C; c = C["low"] if S_.NEW else C["rib"]; return [timber([(0, float(y), sz(float(S_.stem(y)) - 0.18)) for y in np.linspace(0, 9.0 if S_.NEW else 3.2, 12)], 0.4, 0.6, c, up=(0, 0, 1)), timber([(0, -0.18, sz(d)) for d in (5.4, 18, SL - 1.6)], 0.42, 0.5, c), timber([(0, float(y), sz(SL - float(S_.post(y)) + 0.15)) for y in np.linspace(-0.4, 6.2, 6)], 0.4, 0.45, c, up=(0, 0, 1))]


def monster(cell, col, seed=2):
    """The figurehead: a beast with the ears of a dog and wide jaws, a man between its teeth, at the end of a long beam (a free version, not a copy)."""
    return keep([body([((0, 0, -0.5), (0, 0.1, 0.25), 0.24, 0.27), ((0, 0.2, 0.3), (0, 0.32, 0.95), 0.2, 0.13), ((0, -0.12, 0.3), (0, -0.26, 0.85), 0.16, 0.1), ((0, 0.04, 0.62), (0, 0.02, 1.0), 0.09, 0.11)] + [((s * 0.17, 0.26, 0.1), (s * 0.27, 0.52, -0.16), 0.09, 0.04) for s in (-1, 1)] + [((s * 0.13, 0.33, 0.36), (s * 0.13, 0.34, 0.42), 0.07, 0.07) for s in (-1, 1)], cell, 0.04, 0.01, seed, col), spar((0, -0.05, -0.3), (0, -1.25, -3.1), 0.2, 0.24, col, 10, 5)])


def castle(a, b, r, h, new=True):
    """The posts and the light rail of a castle, with arches along the side as in the pictures of the time."""
    C = S_.C; P = []; y = lambda d: float(S_.y_at(d, r)) + S_.bul
    for e in (-1, 1):
        ds = np.arange(a + 0.3, b, 1.15); X = lambda d: e * (float(S_._w(S_.fair(d, y(d)), y(d))) + 0.04)
        P += [timber([(X(d), y(d) - 1.0, sz(d)), (X(d), y(d) + h, sz(d))], 0.12, 0.12, C["wale"], up=(0, 0, 1)) for d in ds] + [timber([(X(d), y(d) + h, sz(d)) for d in np.linspace(a, b - 0.1, 8)], 0.16, 0.12, C["rail"])] + [tube([(X(u + (v - u) * (1 - math.cos(q)) / 2), y((u + v) / 2) + h - 0.4 + 0.32 * math.sin(q), sz(u + (v - u) * (1 - math.cos(q)) / 2)) for q in np.linspace(0, math.pi, 7)], 0.04, C["trim"], seg=5) for u, v in zip(ds[:-1], ds[1:])]
    return P


def grib_sail(K):
    S_.mode(True); C = S_.C; Q = pieces(Copies(SL, lambda v: v, _q(0.0, 0)), C); y = lambda d: float(S_.y_at(d, S_.level(d))); wd, ir = C["rib"], C["iron"]; P = S_.shell() + [S_.close(0.05, S_.top(SL) - 0.02, n=24)] + keelwork() + castle(0.3, 4.5, SMD + 4.6, 0.9) + castle(4.8, 7.9, SMD + 2.6, 0.8) + castle(28, SL - 0.1, SMD + 4.4, 1.0) + castle(21.7, 27.3, SMD + 2.3, 0.9)
    P += S_.channels((15.8, 28.6), 6.3, 5) + S_.channels((5.4,), 6.6, 4) + [monster(0.06, C["hull"]).R(-0.42, 0, 0).T(0, 9.6, sz(-2.8))] + [timber([(e * 2.2, 8.0, sz(1.4)), (e * 0.4, 8.6, sz(-1.2))], 0.2, 0.3, wd) for e in (-1, 1)]
    P += [box(2.4, 0.3, 2.6, wd).T(0, y(12) - 0.04, sz(12))] + [box(0.06, 0.07, 2.4, ir).T(x, y(12) + 0.24, sz(12)) for x in np.arange(-1, 1.05, 0.28)] + [box(2.2, 0.07, 0.06, ir).T(0, y(12) + 0.25, sz(12) + q) for q in np.arange(-1.1, 1.15, 0.28)] + [cyl(0.36, 0.28, 1.2, wd, seg=12).T(0, y(19.6), sz(19.6)), cyl(0.48, 0.48, 0.26, wd, seg=12).T(0, y(19.6) + 1.05, sz(19.6))] + [box(0.8, 1.7, 0.08, C["wale"]).T(e * 1.5, y(21) + 0.02, sz(21.5) + 0.04) for e in (-1, 1)]
    P += [anchor(3.2, ir, wd).R(0, P2, 0).R(0, 0, e * 0.1).T(e * (S_.W(4.6, 5.4) + 0.6), 4.6, sz(4.6)) for e in (-1, 1)] + [timber([(0, q, sz(SL - float(S_.post(q)) + 0.42) - o) for q, o in ((-0.2, 0.6), (2.0, 0.5), (4.4, 0.32), (6.6, 0.18))], 0.2, [1.4, 1.2, 0.8, 0.5], C["low"], up=(0, 0, 1))]
    from Q2616711_ship import body as _b  # noqa: F401
    small = keep([box(0.2, 0.2, 1.6, wd).T(0, -0.16, 0), tube([(0, 0.06, -0.5), (0, 0.06, 1.0)], 0.055, ir, seg=8), cyl(0.05, 0.05, 0.6, wd, seg=6).T(0, -0.75, 0)])         # light guns in their wooden beds, on the rails
    for d in (22.6, 24.4, 26.2, 28.8, 30.6, 32.4, 5.6, 7.0, 10, 14.4): 
        for e in (-1, 1): q = S_.top(d) + 0.3; P.append(small.copy().R(0, e * P2, 0).T(e * (S_.W(d, S_.top(d)) - 0.1), q, sz(d)))
    MM = [dict(d=6.2, top=11.5, tm=16.5, yards=[(10.0, 5.6)], chan=6.6, foot=2.2, n=4, r=0.32, crow=1.0), dict(d=16.4, top=20.0, tm=28.0, yards=[(17.8, 9.0), (25.6, 4.2)], chan=6.3, foot=4.2, n=6, r=0.5, crow=1.6), dict(d=28.6, top=10.5, tm=15.5, yards=[], chan=6.3, n=4, r=0.28, crow=0.9, lateen=(9.0, 11.5, 10.0))]
    A, R, V, H = S_.rig3(MM, (3.6, S_.top(3) + 0.2, 11.0, 0.55, 3.2, []), 7); cross = lambda u, v: (0.9, 0.88, 0.82) if abs(u - 0.32) < 0.07 or abs(v - 0.5) < 0.11 else (0.68, 0.09, 0.09)
    for p, h, w in ((H[0], 16.5, 3.0), (H[1], 28.0, 5.0), (H[2], 15.5, 2.6)): V.append(S_.flag(p(h) + (0, 0, 0.5), w, w * 0.45, cross, seed=int(h))); A.append(spar(p(h - 1.5) + (0, 0, 0.5), p(h + 0.12) + (0, 0, 0.5), 0.05, 0.035, C["spar"], 6))
    m = keep(P); print("gribshunden", len(m.f)); return [("main", m, "wood"), ("rig", keep(A), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], Q.list("fit_")


def grib_wreck():
    """The lower hull heeled 27 degrees to starboard, the sand up to its turn; the starboard side stands higher, the frames show above the planks; the rudder and heaps of timbers beside it."""
    S_.mode(False); C = S_.C; r = np.random.default_rng(1495); lay = Lay(SL, math.radians(-27), 0.0, SL / 2, 95, trim=0.008, warp=0.1); S = pieces(Copies(SL, lambda v: v, _q(0.0, 0)), C); n_ = lambda p, k: fbm(p, 0.3, k, 3) - 0.5
    hi = lambda d, s: (np.interp(d, [2, 5, 10, 18, 26, 31, 35], [1.2, 2.2, 3.6, 4.3, 5.4, 5.9, 5.6]) if s < 0 else np.interp(d, [2, 5, 10, 18, 26, 31, 35], [1.0, 1.7, 2.4, 2.9, 3.4, 4.2, 4.6]))
    def cut(s): return lambda p: np.max([S_.r_of(S_.dist(p), p[:, 1]) - hi(S_.dist(p), s) - 1.7 * n_(p, 11 + s) - 0.35 * S_.ragged(p, 15 + s, 1.0), 2.4 - S_.dist(p) + S_.ragged(p, 13, 1.1)], 0)
    q = lambda d, k: float(np.clip(4.4 * fbm(np.array([[d * 0.6, k * 1.9, 5]]), 0.8, 29, 2)[0] - 0.8, 0.35, 2.4)); P = []
    for s in (-1, 1):
        P += S_.flank(s, 1.6, SL - 0.4, cut(s), [3.1, SMD], q, r0=0.0, seed=4 + s, inner=lambda p: 0.6 * (fbm(p, 0.32, 57, 3) - 0.55) * 5, fine=0.4, step=0.62, rib=0.22)
        P += S_.ribs(np.arange(3.4, SL - 1.2, 0.62), lambda d, s=s: hi(d, s) - 1.0, lambda d, s=s: min(hi(d, s) + 0.3 + 1.1 * float(fbm(np.array([[d * 1.7, s, 0]]), 1.0, 61, 2)[0]), 7.5), s=(s,), w=0.2, h=0.2, inset=0.03, n=5)
    P += keelwork() + [timber([(0, 0.32, sz(d)) for d in np.linspace(5.0, 31.5, 12)], 0.42, 0.36, C["rib"]), box(1.0, 0.36, 1.6, C["rib"]).T(0, 0.45, sz(16.4))] + [S_.close(0.1, 4.6, n=14)]
    h = keep(P); lay.rest(h.v[(h.v[:, 1] < 1.2) & (S_.dist(h.v) > 7)], 1.15, 1.0); si = keep([S_.drift(4.5, SL - 1.6, 0.55, lambda d: S_.W(d, 1.3) - 0.3, 49, 0.5, step=1.0)]); h.v, si.v = lay(h.v), lay(si.v)
    H = Heap(-26, 26, -32, 34, 0.12); H.under(h); g = Copies(SL, lay, lay.turn); g.add("cask", barrel(0.9, 0.32).R(0, 0, -P2)); bed = keep([box(0.34, 0.3, 2.3, C["rib"]), box(0.36, 0.16, 0.5, C["rib"]).T(0, 0.26, -0.85), box(0.3, 0.1, 0.24, C["rib"]).T(0, 0.28, 0.9)]).R(0, P2, 0); S.add("bed", bed)          # the wooden beds of the guns: their iron barrels have rusted away
    N = dict(plank0=44, plank1=38, plank2=26, beam0=26, beam1=12, frame=34, knee=20, bed=11); J = [k for k, n in N.items() for _ in range(n)]; r.shuffle(J)
    for i, k in enumerate(J):
        for _ in range(8):
            u = r.random(); x, z = ((-6.0 - abs(r.normal(0, 2.6)), r.uniform(-18, 15)) if u < 0.62 else (4.2 + abs(r.normal(0, 2.2)), r.uniform(-17, 13)) if u < 0.82 else (r.normal(0, 4), 16.5 + abs(r.normal(0, 3.0))) if u < 0.92 else (r.normal(-2, 4), -18 - abs(r.normal(0, 3))))
            if H.drop(S, k, x, z, r.uniform(0, 6.28), s=r.uniform(0.7, 1.05), steep=0.5): break
    for _ in range(40): x, z = r.normal(-1.0, 1.5), r.normal(3, 7); H.drop(S, "stone", x, z, r.uniform(0, 6), r.uniform(0.5, 1.0), 1.2)
    rud = keep([timber([(0, 0.16, 3.9), (0.02, 0.17, 0), (0, 0.15, -3.9)], [0.6, 0.95, 1.4], 0.22, C["rib"])] + [timber([(-0.6, 0.3, z), (0.55, 0.3, z)], 0.14, 0.08, C["iron"]) for z in (-2.8, 0, 2.6)]).R(0, 0.55, 0).T(-5.4, 0, -20.4)
    print("grib", len(h.f), h.v.min(0).round(1), h.v.max(0).round(1)); return [("main", h), ("rudder", rud, "loose")], [("silt", si, "sediment")], (), S.list("loose_")
