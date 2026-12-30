"""
The Lancastria: whole in her peacetime colours, or as the wreck off Saint-Nazaire. Used by Q701654_lancastria.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings: a Cunard liner of the twenties with a black hull, a white house of three decks over it, one red funnel with a black top, two masts.
The wreck: published sources give the place and the 25 m of water but no survey of how she lies. She rolled over to port as she sank, so she is drawn almost keel up, her houses crushed under her and
her bottom open in places. That, the holes and everything inside are an assumption. A grave of thousands, where diving is forbidden: nothing of theirs is shown.
"""
import numpy as np

from meshkit import box, tube, fbm, sstep
from merchantkit import Merchant, palette

L, B, MD, WL = 176.0, 21.3, 13.2, 8.9
NEW, OLD = palette((0.05, 0.05, 0.055), (0.88, 0.88, 0.85), (0.72, 0.17, 0.07), low=(0.42, 0.13, 0.1), deck=(0.58, 0.46, 0.32), buff=(0.66, 0.5, 0.3), tone=(0.46, 0.43, 0.37))
A = [MD + 2.55, MD + 5.1, MD + 7.7, MD + 10.2]; F_ = (0.75, 0.8, 1.45, 1.8); BR = 2.45
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 1.4 * np.clip(1 - np.asarray(y, float) / 6.0, 0, 1) ** 2, rise=(0.89, 0.985, 8.4), sheer=(2.5, 1.5), ent=(46, 32), entp=(1.2, 0.8), enty=(2.0, 15.5), run=(0.66, 2.2, 0.28, 0.56), runy=(4.6, 13.0), bilge=(3.8, 1.6), full=(1.8, 6.0), end=6.5,
             rows=[0, 1.6, 3.2, 4.8, 6.4, 8.0, 9.6, 11.2, 13.0, 15.0, 17.0, 18.6], plate=7.6).plan(
    raised=[(0, 17.0, 2.45), (42.0, 134.0, BR), (160.0, L, 2.45)], bulwark=[(0, 15.0, 1.0)], hatch=[(20.0, 25.6, 2.7), (31.4, 37.4, 2.9), (138.4, 143.6, 2.8), (150.6, 156.0, 2.6)], coaming=0.95,
    tiers=[dict(a=45.0, b=131.0, x=8.9, y0=MD + BR + 0.25, y1=A[1] + 0.1, ex=10.55, e=134.0, doors=(52.0, 76.0, 100.0, 124.0), win=F_, bdoors=(-3, 3), bulge=1.6, rooms=None, foot=0.2, gone=True),
           dict(a=48.0, b=126.0, x=8.4, y0=A[1] + 0.1, y1=A[2] + 0.1, ex=10.5, e=129.0, doors=(56.0, 86.0, 118.0), win=(1.2, 1.2, 1.4, 1.9), fwin=F_, bdoors=(-3, 3), bulge=1.4, rooms=None, gone=True),
           dict(a=52.0, b=116.0, x=5.6, y0=A[2] + 0.1, y1=A[3], ex=6.2, doors=(60.0, 84.0, 108.0), win=F_, bdoors=(0.0,), bulge=1.2, rooms=None, gone=True),
           dict(a=53.0, b=60.0, x=4.6, y0=A[3], y1=A[3] + 2.4, ex=5.2, doors=(), win=F_, fwin=(0.9, 0.9, 1.4, 1.15), bdoors=(0.0,), bulge=1.0, rooms=None, gone=True)],
    funnels=[(87.0, A[3], 2.8, 3.9, 13.0, 1.6, ((10.4, 13.0, "black"), (4.0, 4.16, "black"), (7.0, 7.16, "black")), 0.0)],
    masts=[dict(d=28.6, h=33.0, r=0.5, rake=1.8, tree=(20.0, 1.6), old=0, house=(2.6, 2.4, 2.2), reach=8.0), dict(d=147.2, h=31.0, r=0.48, rake=1.8, tree=(19.0, 1.6), old=0, house=(2.6, 2.4, 2.2), reach=8.0)],
    boats=[(d, 9.4, A[2] + 0.1) for d in (64.0, 72.0, 80.0, 90.0, 98.0, 106.0, 114.0, 122.0)], boat_s=1.0, bitts=[(8.0, None), (40.0, None), (136.0, None), (166.0, None)], capstans=[(11.0, 2.0), (167.0, 2.2)], windlass=9.0, windlass_s=1.05, cowls=[(70.0, 3.4, A[3], 1.0), (80.0, 3.6, A[3], 1.0), (95.0, 3.6, A[3], 1.0), (30.0, 4.6, None, 0.9), (148.8, 4.6, None, 0.9)], anchor=(6.4, 13.6),
    screws=[(L - 10.0, 4.2, 3.7, 2.7, 4)], rudder=(L - 4.6, 0.8, 9.0, 3.4), ports=[(8, 168, lambda d: Y.fd(d) - 1.35, 2.0), (12, 164, lambda d: float(Y.deck_at(d)) - (1.4 if Y.rise_at(d) else 4.0), 2.0), (16, 158, lambda d: float(Y.deck_at(d)) - (4.0 if Y.rise_at(d) else 6.4), 2.4)], binnacle=(56.0, A[3] + 2.4), skylights=[(112.0, 0.0, A[3], 1.2)],
    rot=0.09, deck_rot=0.3, cell=3.2,
    er=[dict(a=99.0, b=116.0, y=1.5, gal=[(5.2, 5.6)], walk=2.0, kit=[("turbine", x, 107.0, 4.6, 2.6, 9.0) for x in (-4.2, 4.2)], cross=False), dict(a=70.0, b=98.0, y=1.5, gal=[], kit=[("scotch", x, d, 2.4, 5.4) for x in (-5.4, 0.0, 5.4) for d in (76.0, 90.0)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.5, first=7, cell=5.0, decks=[(lambda d: 10.5 + 0.8 * (float(Y.deck_at(d)) - MD), 8, 168), (lambda d: 7.8 + 0.6 * (float(Y.deck_at(d)) - MD), 10, 69), (lambda d: 7.8, 116.4, 164)], holes=[(20.0, 25.6, 2.7), (31.4, 37.4, 2.9), (138.4, 143.6, 2.8), (150.6, 156.0, 2.6)], bulks=[(d, 1.0, lambda d: float(Y.deck_at(d)), h) for d, h in ((17.6, [10.8]), (42.0, [10.6, 7.8]), (69.4, [10.5, 1.5]), (98.4, [1.5]), (116.4, [10.5, 1.5]), (135.0, [10.5, 7.8]), (159.6, [10.7]))],
              shafts=[(116, L - 11, 4.2, 3.8), (116, L - 11, -4.2, 3.8)], slim=0.016, web=0))
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist
HOLES = ((23.0, 1.0, 5.0, 4.2), (35.0, 4.0, 5.6, 4.6), (84.0, 5.4, 4.6, 3.8), (108.0, 5.0, 4.2, 3.2), (142.0, 2.6, 5.4, 4.4), (128.0, -3.6, 3.4, 3.0), (60.0, -4.8, 4.0, 3.0))          # where the bottom is open: (d, x, half length, half width)


def cut(p, s):
    h = np.max([1.6 * (1.0 - np.hypot((dist(p) - d) / u, (p[:, 0] - x) / v)) - 3.0 * np.clip(p[:, 1] - 5.0, 0, 1) for d, x, u, v in HOLES], 0)
    return np.maximum(h, 2.6 * (fbm(p, 0.11, 151, 3) - 0.72)) + 1.1 * (fbm(p, 0.3, 152, 3) - 0.5) - 0.12


def extra(T, r):
    if not Y.NEW: return []
    top = md(28) + 32.0; P = [tube([(0, top, zd(30.4)), (0, md(147) + 30.0, zd(148.9))], 0.03, C["black"], seg=3)] + [m for s in (-1, 1) for m in Y.name("LANCASTRIA", 6.0, lambda d: md(d) + 1.35, 0.9, s, C["white"], 0.1)]
    return P + [m for s in (-1, 1) for m in (box(4.6, 0.12, 2.6, C["deck"]).T(s * 7.0, A[3] + 0.0, zd(54.8)), box(4.6, 1.05, 0.08, C["sup"]).T(s * 7.0, A[3] + 0.05, zd(53.6)))]


Y.extra = extra


def litter(r, S):
    from merchantkit import keep
    f = keep(Y.funnel(L / 2, 0, 2.8, 3.9, 11.0, 0, rot=0.3, seed=1580, pipe=False)).R(0, 0, 1.5); f.v[:, 1] *= 0.4; P = [f.R(0, 0.3, 0).T(20.0, 0.8, zd(88.0))]
    P.append(Y._pole([np.array([17.0 + 0.5 * t, 0.5, zd(34) + 0.86 * t]) for t in np.linspace(0, 22, 10)], np.linspace(0.5, 0.28, 10), C["buff"], 10))
    return P + Y.scraps(r, 40, 30, 150, (17, 5), 1590, 0.45, (1.2, 4.6), ("sup", "deck", "hull"), 0.9) + Y.scraps(r, 24, 30, 150, (-15, 3.5), 1640, 0.4, (1.0, 3.6), ("sup", "hull"), 0.8)


def wreck():
    S, T = Y.sink(np.random.default_rng(1940), [dict(lie=1, roll=160, sink=1.6, cut=cut, under=MD - 0.5, gone_up=lambda p: p[:, 1] > np.where((dist(p) > 42) & (dist(p) < 134), MD + 2.0, MD + 1.2), warp=0.3)], extra=litter)
    for q in list(T[0].I): T[0].I[q] = [e for e in T[0].I[q] if q == "porthole" or e[1] < MD]; T[0].I[q] or T[0].I.pop(q)
    return S, [], T


def sail(K): return Y.sail(K)
