"""
MV Prestige: whole as she sailed, or as the wreck on the flank of the Galicia Bank. Used by Q1977186_prestige.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings. The wreck after the published surveys: two pieces, torn where she broke, with the cracks sealed in 2003 and the fittings through which the oil was taken out in 2004. In truth they
lie some four kilometres apart, the stern 265 m higher: here one beside the other. Cracks, patches, fittings, how each piece lies and everything inside are approximate.
"""
import math

import numpy as np

from meshkit import box, cyl, lathe, tube, fbm, sstep
from merchantkit import Merchant, palette
from wreckkit import refine

L, B, MD, WL = 243.5, 34.4, 18.7, 14.0; NEW, OLD = palette((0.08, 0.08, 0.09), (0.86, 0.85, 0.8), (0.1, 0.1, 0.11), low=(0.46, 0.13, 0.09), deck=(0.42, 0.2, 0.15), buff=(0.75, 0.6, 0.2), grey=(0.42, 0.46, 0.38), tone=(0.42, 0.37, 0.3), orange=(0.9, 0.42, 0.1)); R = 2.8; BK = 114.0; H = [MD + 2.8 * i for i in range(7)]; F_ = (0.75, 0.7, 1.5, 2.2)
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 2, 6, 9, 13, 19, 24], [3.4, 1.0, 0.0, 1.0, 5.0, 3.0, 1.0]), rise=(0.89, 0.985, 13.0), sheer=(1.2, 0.0), ent=(40, 30), entp=(0.85, 0.6), enty=(4.0, 20.0), run=(0.79, 2.2, 0.32, 0.56), runy=(8.0, 17.0), bilge=(2.4, 1.0), full=(1.9, 9.0), end=9.0, rows=[0, 2.6, 5.3, 8.0, 10.7, 13.4, 16.1, 18.7, 21.5], plate=10.0).plan(
    raised=[(0, 19.0, R)], bulwark=[(0, 15.0, 1.1)], hatch=[], casing=[(224.0, 234.0, 4.4, 10.0, H[2])],
    tiers=[dict(a=204.0, b=237.0, x=13.0, y0=H[0], y1=H[1], ex=15.4, doors=(210.0, 226.0), bdoors=(-4, 4), win=F_, rooms="cabins", corridor=6.0, foot=0.2, stairs=True), dict(a=204.4, b=222.0, x=12.4, y0=H[1], y1=H[2], ex=13.8, doors=(219.0,), win=F_, rooms="cabins", corridor=5.6), dict(a=204.8, b=221.6, x=12.0, y0=H[2], y1=H[3], ex=13.4, doors=(218.6,), win=F_, rooms="cabins", corridor=5.4), dict(a=205.2, b=221.2, x=11.6, y0=H[3], y1=H[4], ex=13.0, doors=(218.2,), win=F_, rooms="cabins", corridor=5.2), dict(a=205.6, b=216.0, x=9.0, y0=H[4], y1=H[5], ex=17.0, e=218.0, doors=(214.6,), win=(1.1, 1.0, 1.35, 1.5), fwin=(1.2, 1.1, 1.35, 1.4), rooms="bridge", deck="grey", stairs=False)],
    funnels=[(229.0, H[1], 3.4, 4.4, 12.4, 0.6, ((8.4, 9.6, "white"),), 11.0)], masts=[dict(d=13.0, h=12.0, r=0.34, rake=0.0, old=9.0, shrouds=False, booms=False), dict(d=211.0, y=H[5], h=8.0, r=0.3, rake=0.0, old=4.0, shrouds=False, booms=False)], boats=[(224.6, 13.4, H[1])], boat_s=0.95, bitts=[(7.0, None), (24.0, None), (60.0, None), (108.0, None), (150.0, None), (196.0, None), (239.0, None)], capstans=[], windlass=11.0, windlass_s=1.4, anchor=(9.0, 15.0), anchor_s=1.4,
    screws=[(L - 9.0, 0, 4.4, 3.7, 4)], rudder=(L - 5.0, 0.8, 12.6, 5.4), ports=[(206, 236, lambda d: MD - 1.6, 3.2)], skylights=[], rot=0.05, cell=4.0, deck_rot=0.05,
    er=[dict(a=203.0, b=228.0, y=2.4, gal=[(7.4, 5.2), (11.0, 5.4), (14.6, 5.6)], walk=2.6, kit=[("diesel", 0.0, 215.0, 7, 9.6, 16.0, 3.8), ("diesel", -9.0, 209.0, 6, 3.0, 5.6, 1.6), ("diesel", 9.0, 209.0, 6, 3.0, 5.6, 1.6)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=0.4, first=8, cell=5.0, decks=[(12.8, 6, 19.0), (14.6, 229.0, 238.0)], holes=[(224.0, 234.0, 4.4)], bulks=[(d, 0.4, lambda d: float(Y.deck_at(d)), []) for d in (19.2, 48.0, 77.0, 101.0, 126.0, 152.0, 178.0, 198.0, 202.4, 229.0)], longs=[(19.4, 197.8, 7.6, 0.4, MD - 0.05)], shafts=[(225, L - 10, 0.0, 4.4)], slim=0.008, web=0))
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist; TK = [(d, x) for d in (24, 34, 44, 53, 63, 73, 82, 92, 98, 122, 131, 140, 157, 167, 175, 184, 193) for x in (-11.0, 0.0, 11.0)]


def cut(p, s):
    """The cracks: long and narrow, near where she broke."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.2, 191, 3) - 0.5; k = np.full(len(p), -2.0)
    for a, b, h, w, e in ((92.0, 11.0, 7.0, 0.55, 1), (84.0, 13.0, 5.0, 0.4, -1), (138.0, 12.0, 6.0, 0.5, 1), (104.0, 15.0, 5.0, 1.6, -1), (124.0, 14.0, 5.0, 1.9, -1)):
        if e == s: k = np.maximum(k, 1.4 * np.minimum(1.0 - np.abs(d - a - 3.0 * n - 0.16 * (y - b)) / w, (h - np.abs(y - b)) / 2.0))
    return k + 0.5 * n


def extra(T, r):
    P = []; g, k = C["grey"], C["black"]; F = Y.F; old = not Y.NEW
    for i, (d, x) in enumerate(TK): P.append(lathe([(0.85, -0.05), (0.85, 0.8), (1.0, 0.82), (1.0, 0.95), (0, 1.0)], g, seg=14).T(x, md(d), zd(d)))
    for x, q in ((-2.6, 0.3), (-1.7, 0.3), (-0.8, 0.22), (1.9, 0.3), (2.7, 0.18)): ds = np.linspace(26.0, 200.0, 50); P += [tube([(x, md(d) + 1.0, zd(d)) for d in ds[(ds < BK) if e else (ds > BK)]], q, g, seg=8) for e in (0, 1)]
    P += [F(box(6.4, 0.9, 0.24, k), 2).T(0, md(d) - 0.03, zd(d)) for d in np.arange(27.0, 201, 6.0) if abs(d - BK) > 2]
    for d in (106.0, 109.0, 112.0 - 0.6): P += [refine(tube([(-W(d, MD) + 2.6, md(d) + 1.5, zd(d)), (W(d, MD) - 2.6, md(d) + 1.5, zd(d))], 0.26, g, seg=9), 3)] + [cyl(0.42, 0.42, 0.14, k, seg=12).R(0, 0, math.pi / 2).T(s * (W(d, MD) - 2.6), md(d) + 1.5, zd(d)) for s in (-1, 1)] + [F(box(0.3, 1.5, 0.3, k)).T(x, md(d) - 0.03, zd(d)) for x in (-12, -7, 7, 12)]
    for s in (-1, 1): d = 102.0; P += [refine(cyl(0.7, 0.6, 9.0, C["buff"], seg=14), 2.4).T(s * 6.0, md(d) - 0.05, zd(d)), refine(tube([(s * 6.0, md(d) + 8.8, zd(d)), (s * 6.0, md(d) + (5.0 if old else 9.4), zd(d - 14.0))], 0.4, C["buff"], seg=8), 3)]
    for a, b in ((19.2, BK - 0.6), (BK + 0.6, 204.0)):
        ds = np.linspace(a, b, int((b - a) / 5.0) + 1); P += [Y.grating(1.6, ds[i + 1] - ds[i], C["iron"]).T(5.0, md((ds[i] + ds[i + 1]) / 2) + 2.6, zd((ds[i] + ds[i + 1]) / 2)) for i in range(len(ds) - 1) if not old or r.random() > 0.15]
        P += [tube([(5.0 + s * 0.8, md(d) - 0.03, zd(d)), (5.0 + s * 0.8, md(d) + 3.8, zd(d))], 0.08, g, seg=5) for s in (-1, 1) for d in ds] + [tube([(5.0 + s * 0.8, md(d) + 3.75, zd(d)) for d in ds], 0.05, g, seg=4) for s in (-1, 1)]
    if old:                                                                                               # the patches of 2003 and the fittings of 2004
        P += [F(box(2.6, 0.16, 5.4, C["buff"]), 2).T(x, md(d) + 0.06, zd(d)) for x, d in ((-9.0, 96.0), (12.4, 88.0), (-6.0, 135.0))] + [m for x, d in ((-11.0, 68.0), (0.0, 39.0), (11.0, 58.0), (-11.0, 150.0), (11.0, 162.0), (0.0, 188.0)) for m in (lathe([(1.0, 0), (1.0, 0.5), (0.55, 0.6), (0.55, 1.9), (0.8, 1.95), (0.8, 2.15), (0, 2.2)], C["buff"], seg=14).T(x + 2.6, md(d) - 0.03, zd(d)), cyl(0.3, 0.3, 0.8, C["buff"], seg=9).R(0, 0, math.pi / 2).T(x + 3.6, md(d) + 1.2, zd(d)))]
    else: P += [m for s in (-1, 1) for m in Y.name("PRESTIGE", 11.0, lambda d: md(d) - 1.2, 1.5, s, C["white"], 0.12)] + [tube([(0, H[5] + 7.0, zd(211)), (0, md(13) + R + 11.4, zd(13))], 0.03, k, seg=3)]
    return P


Y.extra = extra


def litter(r, S): return Y.scraps(r, 46, 96, 134, (24, 10), 1910, 0.4, (1.4, 6.0), ("hull", "deck", "low"), 1.6) + Y.scraps(r, 34, 90, 150, (-22, 6), 1960, 0.4, (1.2, 5.0), ("hull", "deck"), 1.4) + [refine(tube([(-20.0, 0.3, zd(80)), (-23.0, 0.5, zd(90)), (-22.0, 0.3, zd(101))], 0.3, C["grey"], seg=8), 3)]


def wreck():
    S, T = Y.sink(np.random.default_rng(2002), [dict(a=0, b=BK - 1.5, roll=4, trim=0.012, sink=5.0, to=(0.0, 0.0), cut=cut, ends=[(BK - 1.5, 1)], name="fore_section"), dict(a=BK + 1.5, b=L, roll=-6, yaw=38, trim=-0.012, sink=4.6, to=(46.0, 4.0), cut=cut, ends=[(BK + 1.5, -1)], name="aft_section")], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
