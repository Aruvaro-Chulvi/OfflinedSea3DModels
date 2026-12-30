"""
MT Haven: whole as the tanker she was, or as the wreck off Arenzano. Used by Q959696_mt_haven.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions (334 by 51 m) and photographs, not drawings. The wreck after the published surveys and the accounts of divers: the main section, some 250 m of her, upright on the bottom, its fore end torn where the bow broke off
(the bow lies elsewhere, in some 490 m, and is not here), the deck burnt and torn open over the tanks that exploded, the house aft standing. The shape of the tears, how she lies and everything inside are approximate.
"""
import math

import numpy as np

from meshkit import box, cyl, lathe, tube, fbm, sstep
from merchantkit import Merchant, palette
from wreckkit import refine

L, B, MD, WL = 334.0, 51.0, 27.4, 19.0; NEW, OLD = palette((0.09, 0.1, 0.12), (0.88, 0.87, 0.83), (0.2, 0.28, 0.42), low=(0.46, 0.14, 0.1), deck=(0.44, 0.22, 0.16), buff=(0.78, 0.64, 0.3), grey=(0.46, 0.48, 0.46), tone=(0.46, 0.41, 0.33), orange=(0.9, 0.42, 0.1)); BK = 88.0; H = [MD + 3.0 * i for i in range(7)]; F_ = (0.8, 0.8, 1.6, 2.5)
TEARS = ((112.0, 6.0, 9.0, 13.0), (150.0, -12.0, 12.0, 8.0), (196.0, 10.0, 11.0, 9.0), (228.0, -8.0, 6.0, 6.0))
_r = np.random.default_rng(411); RAGS = [(d + u * q * math.cos(t), x + v * q * math.sin(t), min(u, v) * e) for d, x, u, v in TEARS for q, t, e in [(0.0, 0.0, 0.55)] + list(zip(_r.uniform(0.35, 0.85, 7), np.arange(7) * 0.9 + _r.uniform(-0.3, 0.3, 7), _r.uniform(0.2, 0.42, 7)))]
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 3.9, 7.8, 11.7, 15.6, 19.5, 23.4, 27.4, 31], [4.0, 1.0, 0.4, 2.6, 5.4, 5.6, 4.8, 3.8, 2.6]), rise=(0.89, 0.985, 18.0), sheer=(1.0, 0.0), ent=(56, 42), entp=(0.85, 0.6), enty=(5.0, 28.0), run=(0.78, 2.2, 0.3, 0.55), runy=(11.0, 25.0), bilge=(3.0, 1.0), full=(1.9, 9.0), end=11.0, rows=[0, 3.9, 7.8, 11.7, 15.6, 19.5, 23.4, 27.4, 29.0], plate=14.0).plan(
    raised=[], bulwark=[(0, 20.0, 1.2)], hatch=[], casing=[(300.0, 314.0, 5.6, 14.0, H[2])], wounds=RAGS,
    tiers=[dict(a=274.0, b=318.0, x=19.0, y0=H[0], y1=H[1], ex=22.4, doors=(282.0, 302.0), bdoors=(-5, 5), win=F_, rooms="cabins", corridor=9.0, foot=0.25), dict(a=274.4, b=296.0, x=17.6, y0=H[1], y1=H[2], ex=19.4, doors=(292.0,), win=F_, rooms="cabins", corridor=8.0), dict(a=274.8, b=295.6, x=17.0, y0=H[2], y1=H[3], ex=18.8, doors=(291.6,), win=F_, rooms="cabins", corridor=7.6),
           dict(a=275.2, b=295.2, x=16.4, y0=H[3], y1=H[4], ex=18.2, doors=(291.2,), win=F_, rooms="cabins", corridor=7.4), dict(a=275.6, b=288.0, x=12.0, y0=H[4], y1=H[5], ex=24.6, e=291.0, doors=(286.4,), win=(1.3, 1.1, 1.4, 1.8), fwin=(1.4, 1.2, 1.4, 1.65), rooms="bridge", deck="grey", stairs=False)],
    funnels=[(307.0, H[1], 5.7, 7.1, 20.0, 0.6, ((17.6, 20.0, "black"),), 18.5)], masts=[dict(d=16.0, h=14.0, r=0.4, rake=0.0, old=0, shrouds=False, booms=False), dict(d=282.0, y=H[5], h=9.0, r=0.34, rake=0.0, old=3.0, shrouds=False, booms=False)], boats=[(299.6, 19.6, H[1])], boat_s=1.1,
    bitts=[(9.0, None), (34.0, None), (84.0, None), (140.0, None), (210.0, None), (264.0, None), (328.0, None)], windlass=15.0, windlass_s=1.9, anchor=(11.0, 22.0), anchor_s=1.9, screws=[(L - 12.0, 0, 5.6, 4.5, 5)], rudder=(L - 6.5, 1.0, 16.5, 7.6), ports=[(278, 316, lambda d: MD - 1.8, 5.0)], rot=0.05, cell=5.6, deck_rot=0.06,
    er=[dict(a=272.0, b=304.0, y=3.0, gal=[(9.0, 7.4), (14.5, 7.6), (20.0, 7.8)], walk=3.4, kit=[("turbine", -5.6, 284.0, 7.0, 6.4, 12.0), ("turbine", 5.6, 284.0, 7.0, 6.4, 12.0), ("boiler", -7.0, 297.0, 8.0, 10.0, 8.0), ("boiler", 7.0, 297.0, 8.0, 10.0, 8.0)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=0.6, first=8, cell=7.0, decks=[(21.0, 306.0, 326.0)], holes=[(300.0, 314.0, 5.6)], bulks=[(d, 0.6, lambda d: float(Y.deck_at(d)), []) for d in (26.0, 64.0, 104.0, 142.0, 182.0, 220.0, 252.0, 271.0, 305.0)], longs=[(27.0, 270.6, 10.5, 0.6, MD - 0.05)], shafts=[(302, L - 13, 0.0, 5.6)], slim=0.006, web=0))
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def cut(p, s):
    """The sides split where the tanks went up, wider near the torn fore end."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.11, 191, 3) - 0.5; k = np.full(len(p), -2.0)
    for a, b, u, v, e in ((104.0, 22.0, 7.0, 8.0, 1), (118.0, 24.0, 5.0, 5.0, -1), (152.0, 24.5, 9.0, 4.5, -1), (198.0, 25.0, 8.0, 4.0, 1)):
        if e == s: k = np.maximum(k, (1.0 - np.hypot((d - a) / u, (y - b) / v) + 1.5 * n) * 2.4)
    return k


torn = lambda d, x, q=1.0: not Y.NEW and any(np.hypot((d - a) / (u + q), (x - b) / (v + q)) < 1.05 for a, b, u, v in TEARS)


def extra(T, r):
    """The deck of the tanker: the pipes and their racks, the hatches of the tanks, the manifold amidships with its cranes, the catwalk."""
    P = []; g, k = C["grey"], C["black"]; F = Y.F; old = not Y.NEW; TK = [(d, x) for d in np.arange(34.0, 268.0, 19.0) for x in (-17.0, 0.0, 17.0)]
    P += [lathe([(1.0, -0.05), (1.0, 0.9), (1.2, 0.92), (1.2, 1.08), (0, 1.14)], g, seg=14).T(x + 3.0, md(d), zd(d)) for d, x in TK if not torn(d, x + 3.0)]
    for x, q in ((-3.6, 0.42), (-2.3, 0.42), (-1.0, 0.3), (2.2, 0.42), (3.4, 0.26)):
        ds = np.linspace(30.0, 270.0, 61); run = []
        for d in list(ds) + [None]:
            if d is not None and not torn(d, x): run.append((x, md(d) + 1.4, zd(d)))
            else: P += [tube(run, q, g, seg=8)] if len(run) > 1 else []; run = []
    P += [F(box(9.0, 1.2, 0.35, k), 2.6).T(0, md(d) - 0.03, zd(d)) for d in np.arange(31.0, 270, 8.0) if not torn(d, 0)]
    for d in (172.0, 176.0, 180.0, 184.0): P += [refine(tube([(-W(d, MD) + 3.4, md(d) + 2.0, zd(d)), (W(d, MD) - 3.4, md(d) + 2.0, zd(d))], 0.36, g, seg=9), 4)] + [cyl(0.6, 0.6, 0.2, k, seg=12).R(0, 0, math.pi / 2).T(s * (W(d, MD) - 3.4), md(d) + 2.0, zd(d)) for s in (-1, 1)] + [F(box(0.4, 2.0, 0.4, k)).T(x, md(d) - 0.03, zd(d)) for x in (-19, -11, 11, 19)]
    for s in (-1, 1): d = 167.0; P += [refine(cyl(0.95, 0.8, 13.0, C["buff"], seg=14), 3).T(s * 9.0, md(d) - 0.05, zd(d)), refine(tube([(s * 9.0, md(d) + 12.6, zd(d)), (s * 9.0, md(d) + (7.0 if old else 13.6), zd(d - 19.0))], 0.5, C["buff"], seg=8), 4)]
    ds = np.linspace(26.0, 272.0, 50)
    for u, v in zip(ds[:-1], ds[1:]):
        m = (u + v) / 2
        if torn(m, 7.0) or (old and r.random() < 0.15): continue
        P += [Y.grating(1.8, v - u, C["iron"]).T(7.0, md(m) + 3.2, zd(m))] + [tube([(7.0 + s * 0.9, md(m) - 0.03, zd(u + 0.05)), (7.0 + s * 0.9, md(m) + 4.4, zd(u + 0.05)), (7.0 + s * 0.9, md(m) + 4.4, zd(v))], 0.08, g, seg=4) for s in (-1, 1)]
    if not old: P += [m for s in (-1, 1) for m in Y.name("HAVEN", 15.0, lambda d: md(d) - 1.8, 2.4, s, C["white"], 0.18)]
    return P


Y.extra = extra


def litter(r, S): return Y.scraps(r, 42, 78, 130, (0, 34), 1910, 0.4, (2.0, 9.0), ("hull", "deck", "low"), 1.8) + Y.scraps(r, 16, 130, 260, (31, 5), 1960, 0.4, (1.6, 6.0), ("hull", "deck"), 1.2) + Y.scraps(r, 16, 130, 320, (-31, 5), 1990, 0.4, (1.6, 6.0), ("hull", "deck", "sup"), 1.2)
def wreck(): S, T = Y.sink(np.random.default_rng(1991), [dict(a=BK, b=L, roll=2.0, sink=0.6, cut=cut, ends=[(BK, -1)], name="hull")], extra=litter); return S, [], T
def sail(K): return Y.sail(K)
