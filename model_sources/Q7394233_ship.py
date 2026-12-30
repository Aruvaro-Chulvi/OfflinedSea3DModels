"""
SS President Coolidge: whole in the grey she wore as a troopship, or as the wreck off Luganville. Used by Q7394233_president_coolidge.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings: a liner of 1931 with two broad funnels and three masts. The wreck after the accounts of divers: on her port side, whole, much of what stood on the decks slid down and lying before them,
vehicles, guns and shells in the holds, the relief of the lady and the unicorn that divers call "The Lady". In truth she lies on a slope, the bow at some 21 m and the stern at some 73 m: here on a level bottom. The holes, what has fallen and everything inside are approximate.
"""
import math

import numpy as np

from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep
from merchantkit import Merchant, palette, keep, lifeboat
from warkit import rifle
from wreckkit import refine

L, B, MD, WL = 199.4, 24.7, 15.9, 9.4; g_ = (0.45, 0.48, 0.5)
NEW, OLD = palette((0.36, 0.4, 0.44), (0.47, 0.5, 0.52), (0.42, 0.45, 0.48), low=(0.38, 0.13, 0.1), deck=(0.4, 0.34, 0.26), buff=g_, grey=(0.4, 0.42, 0.42), tone=(0.52, 0.47, 0.38), jeep=(0.32, 0.35, 0.22), robe=(0.7, 0.25, 0.2), horse=(0.9, 0.89, 0.84), gold=(0.8, 0.62, 0.25), sky=(0.3, 0.45, 0.5)); NEW["white"] = (0.55, 0.57, 0.58)
A = [MD + 0.1, MD + 2.8, MD + 5.7, MD + 8.4, MD + 11.0]; F_ = (0.75, 0.75, 1.55, 1.9); G_ = (1.5, 1.5, 1.45, 2.3); HOLD = ((22.0, 30.0, 3.0), (39.0, 47.0, 3.2), (172.0, 179.0, 2.8))
holes = lambda p: 2.6 * (fbm(p * [1, 0.6, 1], 0.09, 131, 3) - 0.63) - 2.0 * (p[:, 1] < A[0] + 0.6)
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 5.6 * np.clip(1 - np.asarray(y, float) / 20.0, 0, 1) ** 1.2, rise=(0.87, 0.985, 9.4), sheer=(2.6, 0.9), ent=(62, 44), entp=(1.15, 0.8), enty=(2.0, 17.0), run=(0.66, 2.2, 0.2, 0.6), runy=(5.0, 14.0), bilge=(3.8, 1.6), full=(1.8, 8.0), end=9.0,
             rows=[0, 1.9, 3.9, 5.9, 7.9, 9.9, 11.9, 13.9, 15.9, 17.6, 19.4], plate=8.6).plan(
    bulwark=[(0, 34.0, 1.1)], hatch=list(HOLD), casing=[(84.0, 94.0, 3.2, 3.0, A[3]), (112.0, 124.0, 3.2, 3.0, A[3])],
    tiers=[dict(a=52.0, b=168.0, x=11.2, y0=A[0], y1=A[1], ex=12.2, e=170.0, doors=(62.0, 88.0, 116.0, 146.0), win=F_, bdoors=(-3, 3), bulge=1.6, rooms="cabins", corridor=4.8, foot=0.4), dict(a=54.0, b=158.0, x=10.2, y0=A[1], y1=A[2], ex=12.1, e=161.0, doors=(64.0, 100.0, 136.0), win=G_, fwin=F_, bdoors=(-3, 3), bulge=1.6, rooms="saloon"),
           dict(a=56.0, b=140.0, x=8.8, y0=A[2], y1=A[3], ex=12.0, e=144.0, doors=(70.0, 104.0, 130.0), win=F_, bdoors=(-2, 2), bulge=1.4, rooms="cabins", corridor=3.6), dict(a=57.6, b=76.0, x=8.0, y0=A[3], y1=A[4], ex=9.0, doors=(72.0,), win=F_, fwin=(1.0, 0.9, 1.45, 1.35), bdoors=(0.0,), bulge=1.2, rooms="bridge")],
    funnels=[(89.0, A[3], 3.7, 5.6, 10.6, 1.0, (), 0.0), (118.0, A[3], 3.7, 5.6, 10.6, 1.0, (), 0.0)], masts=[dict(d=34.6, h=26.0, r=0.5, rake=0.8, tree=(12.0, 2.4), old=22.0, house=(2.4, 2.4, 2.2), reach=9.0), dict(d=168.8, h=24.0, r=0.46, rake=0.8, tree=(11.0, 2.2), old=16.0, reach=8.0, house=(2.2, 2.2, 2.0))],
    boats=[(d, 10.9, A[3]) for d in (80.0, 89.0, 98.0, 107.0, 116.0, 125.0, 134.0)], boat_s=1.1, bitts=[(10.0, None), (36.6, None), (183.0, None), (191.0, None)], capstans=[(14.0, 2.0), (187.0, 2.4)], windlass=11.0, windlass_s=1.2, winches=[(33.0, 3.4), (49.6, 3.2)], cowls=[(50.0, 5.4, None, 1.0), (80.0, 4.4, A[3], 1.0), (102.0, 4.6, A[3], 1.0), (128.0, 4.2, A[3], 1.0)], anchor=(9.4, 14.0),
    screws=[(L - 13.0, 4.8, 3.6, 2.8, 4)], rudder=(L - 7.0, 1.0, 9.4, 4.2), ports=[(8, 190, lambda d: float(Y.deck_at(d)) - 1.5, 2.4), (14, 186, lambda d: float(Y.deck_at(d)) - 4.2, 2.4), (20, 180, lambda d: float(Y.deck_at(d)) - 6.9, 3.2)], binnacle=(60.4, A[4]),
    open=[(74.0, 5.0, 7.0, 3.4, 1), (108.0, 5.4, 6.4, 3.4, -1), (66.0, 13.4, 1.6, 1.5, -1), (132.0, 13.2, 1.7, 1.4, -1), (154.0, 9.0, 2.0, 1.6, -1)], rag=0.55, wounds=[(14, 3.0, 1.2), (164.0, -4.0, 2.2)], deck_rot=0.07, house_rot=0.07, cell=3.9,
    er=[dict(a=78.0, b=102.0, y=1.6, gal=[(5.4, 7.0), (8.8, 7.2)], walk=2.4, kit=[("boiler", x, d, 5.0, 6.2, 5.6) for x in (-5.6, 5.6) for d in (83.0, 92.0)]), dict(a=104.0, b=132.0, y=1.6, gal=[(5.4, 7.0), (8.8, 7.2)], walk=2.4, kit=[("turbine", x, d, 5.0, 4.6, 9.0) for x in (-4.4, 4.4) for d in (111.0, 123.0)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.6, first=8, cell=5.4, decks=[(lambda d: 13.0 + 0.8 * (float(Y.deck_at(d)) - MD), 9, 190), (lambda d: 10.2 + 0.6 * (float(Y.deck_at(d)) - MD), 11, 77), (lambda d: 10.2, 133, 186), (6.6, 14, 77), (6.6, 134, 176)], holes=[*HOLD, (84.0, 94.0, 3.2), (112.0, 124.0, 3.2)], bulks=[(d, 1.0, lambda d: float(Y.deck_at(d)), h) for d, h in ((15.0, [13.2]), (35.0, [13.1, 10.2]), (52.0, [13.0, 10.2]), (77.4, [13.0, 1.6]), (103.0, [13.0, 1.6]), (132.6, [13.0, 1.6]), (156.0, [13.0, 10.2]), (182.0, [13.2]))],
              cabins=[(54, 76, 5.0, lambda d: 13.0), (134, 155, 4.8, lambda d: 13.0), (54, 76, 4.8, lambda d: 10.2)], mess=[(134, 154, 10.2, 1.2, 8.6)], shafts=[(130, L - 15, 4.8, 3.7), (130, L - 15, -4.8, 3.7)], slim=0.014, web=0))
Y.up_cut = holes; C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def truck(jeep=False):
    """A lorry or a jeep of the cargo, plain, standing on y = 0, its nose to +z."""
    c, k, g = C["jeep"], C["black"], C["grey"]; l, w, h = (3.3, 1.5, 0.75) if jeep else (6.0, 2.1, 1.1); t = 0.38 if jeep else 0.5; P = [Y.F(box(w, 0.35, l, c)).T(0, t, 0), Y.F(box(w * 0.8, h * 0.8, l * 0.28, c)).T(0, t + 0.3, l * 0.35), box(w * 0.9, 0.06, 0.06, k).T(0, t + h * 1.7, l * 0.18)] + [box(0.06, h * 1.0, 0.06, k).T(s * w * 0.44, t + h * 0.75, l * 0.18) for s in (-1, 1)]
    P += [lathe([(0.12, -0.12), (t, -0.13), (t * 1.02, 0), (t, 0.13), (0.12, 0.12)], k, seg=13, axis="x").T(s * w * 0.46, t, z * l) for s in (-1, 1) for z in ((-0.32, 0.34) if jeep else (-0.36, -0.18, 0.36))]
    if not jeep: P += [Y.F(box(w, 1.5, 1.3, c)).T(0, t + 0.3, l * 0.14)] + [Y.F(box(0.08, 0.7, l * 0.5, c), 1.4).T(s * w * 0.5, t + 0.3, -l * 0.22) for s in (-1, 1)]
    return keep(P)


def lady(x, y, z):
    """The relief of a lady in the dress of another age beside a white unicorn, on the wall over a hearth."""
    c = C; P = [box(1.9, 1.5, 0.08, c["sky"]), box(2.1, 0.09, 0.14, c["gold"]).T(0, -0.05, 0.02), box(2.1, 0.09, 0.14, c["gold"]).T(0, 1.46, 0.02)] + [box(0.09, 1.5, 0.14, c["gold"]).T(s * 1.0, 0, 0.02) for s in (-1, 1)]
    P += [lathe([(0.27, 0), (0.24, 0.25), (0.1, 0.62), (0.13, 0.85), (0.05, 0.93)], c["robe"], seg=12).T(-0.45, 0.12, 0.1), lathe([(0, 0), (0.08, 0.05), (0.09, 0.13), (0, 0.2)], c["horse"], seg=10).T(-0.45, 1.04, 0.1), tube([(-0.4, 0.9, 0.14), (-0.15, 0.82, 0.16), (0.1, 0.92, 0.14)], 0.035, c["robe"], seg=6)]
    P += [lathe([(0, -0.4), (0.16, -0.32), (0.19, 0), (0.17, 0.3), (0, 0.4)], c["horse"], seg=11, axis="z").R(0, math.pi / 2, 0).T(0.45, 0.58, 0.1), tube([(0.2, 0.66, 0.12), (0.12, 0.95, 0.14), (-0.02, 0.92, 0.14)], 0.075, c["horse"], seg=8), tube([(0.08, 1.02, 0.14), (-0.06, 1.36, 0.14)], 0.018, c["gold"], seg=5)] + [tube([(q, 0.5, 0.12), (q + 0.03, 0.12, 0.12)], 0.04, c["horse"], seg=6) for q in (0.2, 0.3, 0.6, 0.7)]
    return keep(P).S(1.0, 1.0, 1.0).T(x, y, z)


def extra(T, r):
    P = []; g = C["grey"]; f = keep([lathe([(1.1, 0), (1.1, 0.2), (0.6, 0.35), (0.5, 1.1)], g, seg=14), refine(box(0.9, 0.7, 1.5, g), 1.2).T(0, 1.0, -0.2), rifle(C, 4.0, 0.038, 0.14, 0.2, seg=9).T(0, 1.45, 0.3)])
    for d, x, a in ((18.6, 0.0, 0.0), (194.0, 0.0, math.pi)): P += [f.copy().R(0, a, 0).T(x, md(d) - 0.02, zd(d))]
    for s in (-1, 1): P += [box(3.0, 0.12, 2.8, C["deck"]).T(s * 9.8, A[4] - 2.62, zd(61.4)), box(3.0, 1.05, 0.08, C["sup"]).T(s * 9.8, A[4] - 2.56, zd(60.1))]
    if Y.NEW: P += [m for s in (-1, 1) for m in Y.name("PRESIDENT COOLIDGE", 13.0, lambda d: md(d) - 1.2, 0.8, s, C["white"], 0.09)] + [tube([(0, md(34.6) + 25.6, zd(35.4)), (0, md(168.8) + 23.6, zd(169.6))], 0.03, C["black"], seg=3)]
    return P


def inner(T, r):
    """The first class saloon with its hearth and the lady; the tiled pools; on the wreck, the vehicles tumbled to the lower side of the fore holds, shells."""
    y = A[1] + 0.02; w, n, t = C["wood"], C["in"], C["tile"]; q = zd(82.0); P = [Y.F(box(4.6, 2.6, 0.35, w), 1.8).T(0, y - 0.03, q), box(1.4, 1.1, 0.4, C["black"]).T(0, y, q + 0.03), lady(0, y + 1.2, q + 0.2)]
    for d, yy in ((149.0, A[1] + 0.02), (70.0, 10.2)): P += [Y.F(box(0.3, 1.0, 6.4, t)).T(s * 3.0, yy - 0.04, zd(d)) for s in (-1, 1)] + [Y.F(box(6.3, 1.0, 0.3, t)).T(0, yy - 0.04, zd(d + e * 3.2)) for e in (-1, 1)]
    if not Y.NEW:
        for i, (d, h, j) in enumerate(((24.0, 4.0, 1), (27.6, 6.5, 0), (25.4, 8.2, 1), (41.6, 3.6, 0), (44.4, 6.0, 1), (43.0, 8.6, 0), (46.0, 9.4, 1))): m = truck(bool(j)).R(0, 0.5 * i, math.pi / 2 + 0.12 * (i % 3 - 1)); P.append(m.T(W(d, h) - 1.1 - m.v[:, 0].max() * 0.55, h, zd(d)))
        P += [lathe([(0, -0.35), (0.075, -0.34), (0.075, 0.15), (0.04, 0.34), (0, 0.38)], C["brass"], seg=8, axis="z").R(0, r.uniform(0, 6), 0).T(W(d, h) - r.uniform(0.4, 1.0), h, zd(d)) for d, h in zip(r.uniform(18, 48, 50), r.uniform(3.0, 9.0, 50))]
    return P


Y.extra, Y.inner = extra, inner


def litter(r, S):
    """Before the decks, on the sand to port: the funnels, boats, plates, a mast's booms, rifles are not drawn."""
    P = []
    for d, x, a, sd in ((86.0, 33.0, 0.3, 1), (121.0, 35.0, -0.25, 2)): f = keep(Y.funnel(L / 2, 0, 3.7, 5.6, 10.6, 0, rot=0.28, seed=1330 + sd, pipe=False)).R(0, 0, -1.5); f.v[:, 1] *= 0.42; P.append(f.R(0, a, 0).T(x - 8, 0.0, zd(d))); P[-1].v[:, 1] -= np.percentile(P[-1].v[:, 1], 2) + 0.4
    for d, x, a in ((78, 31.0, 0.4), (101, 34.0, -0.8), (131, 31.5, 1.2)): P.append(Y.F(lifeboat(C), 1.4).R(0, 0, -0.5).R(0, a, 0).T(x, 0.0, zd(d)))
    return P + [truck(True).R(0, 0.7, 0.2).T(26.0, 0.0, zd(40.0)), truck().R(0.05, 2.1, 0.3).T(24.0, 0.1, zd(28.0))] + Y.scraps(r, 40, 40, 172, (31, 6), 1310, 0.4, (1.0, 4.2), ("sup", "deck", "hull"), 0.7) + Y.scraps(r, 14, 20, 180, (-14, 6), 1360, 0.3, (0.8, 2.8), ("hull", "grey"), 0.5)


def wreck(): S, T = Y.sink(np.random.default_rng(1942), [dict(lie=2, roll=84, sink=2.4, to=(-6.0, 0.0), warp=0.2)], extra=litter); return S, [], T
def sail(K): return Y.sail(K)
