"""
The Steuben: whole in her grey of 1945, or as the wreck of the Baltic. Used by Q703586_steuben.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings: a liner of the twenties with a forecastle, a long house of three decks, two funnels and two masts. The wreck after the sonar study of
A. Grządziel (Geosciences, 2020): whole, on her port side at 71 m with her starboard side at some 50 m, the masts, the davits and the houses still there, the screws in place, the funnels gone, a torpedo
hole in the starboard bow. The rooms, the size of the holes and the decay are a reconstruction. A grave of thousands: nothing of theirs is shown, only the ship.
"""
import numpy as np

from meshkit import box, tube, fbm
from merchantkit import Merchant, palette, keep

L, B, MD, WL = 168.0, 19.8, 12.6, 8.2
NEW, OLD = palette((0.38, 0.4, 0.41), (0.46, 0.48, 0.49), (0.4, 0.42, 0.43), low=(0.36, 0.13, 0.1), deck=(0.44, 0.37, 0.29), buff=(0.44, 0.45, 0.45), tone=(0.43, 0.44, 0.39))
A = [MD + 0.1, MD + 2.7, MD + 5.3, MD + 7.9, MD + 10.3]; F_ = (0.75, 0.8, 1.45, 1.8); G_ = (1.2, 1.2, 1.4, 1.9)
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 1.2 * np.clip(1 - np.asarray(y, float) / 6.0, 0, 1) ** 2, rise=(0.89, 0.985, 8.2), sheer=(2.4, 1.4), ent=(44, 30), entp=(1.2, 0.8), enty=(2.0, 15.0), run=(0.66, 2.2, 0.28, 0.56), runy=(4.6, 12.4), bilge=(3.6, 1.6), full=(1.8, 6.0), end=6.0,
             rows=[0, 1.6, 3.2, 4.8, 6.4, 8.0, 9.6, 11.1, 12.6, 14.4, 16.2, 17.6], plate=7.8).plan(
    raised=[(0, 19.0, 2.45), (152.0, L, 2.45)], bulwark=[(0, 17.0, 1.0)], hatch=[(22.0, 27.4, 2.6), (32.6, 38.4, 2.8), (134.0, 139.0, 2.7), (144.4, 149.4, 2.5)], coaming=0.95, casing=[(66.0, 74.0, 2.4, 2.0, A[3]), (84.0, 92.0, 2.4, 2.0, A[3])],
    tiers=[dict(a=43.0, b=128.0, x=9.0, y0=A[0], y1=A[1], ex=9.85, e=131.0, doors=(52.0, 76.0, 100.0, 120.0), win=F_, bdoors=(-3, 3), bulge=1.6, rooms="cabins", corridor=3.8, foot=0.25),
           dict(a=46.0, b=122.0, x=8.0, y0=A[1], y1=A[2], ex=9.8, e=126.0, doors=(56.0, 86.0, 114.0), win=G_, fwin=F_, bdoors=(-3, 3), bulge=1.4, rooms="saloon"),
           dict(a=48.5, b=112.0, x=6.4, y0=A[2], y1=A[3], ex=9.6, e=117.0, doors=(60.0, 80.0, 104.0), win=F_, bdoors=(0.0,), bulge=1.2, rooms="cabins", corridor=2.4),
           dict(a=50.0, b=59.0, x=5.0, y0=A[3], y1=A[4], ex=5.8, doors=(57.0,), win=F_, fwin=(0.95, 0.9, 1.4, 1.2), bdoors=(0.0,), bulge=1.0, rooms="bridge")],
    funnels=[(70.0, A[3], 2.4, 3.2, 13.0, 1.4, (), 0.0), (88.0, A[3], 2.4, 3.2, 13.0, 1.4, (), 0.0)],
    masts=[dict(d=30.0, h=33.0, r=0.48, rake=1.8, tree=(20.0, 1.6), old=17.0, house=(2.6, 2.4, 2.2), reach=8.0), dict(d=141.6, h=31.0, r=0.46, rake=1.8, tree=(19.0, 1.6), old=15.0, house=(2.6, 2.4, 2.2), reach=8.0)],
    boats=[(d, 8.6, A[3]) for d in (64.0, 72.5, 81.0, 89.5, 98.0, 106.5)], boat_s=1.0, bitts=[(8.0, None), (41.0, None), (132.4, None), (160.0, None)], capstans=[(11.6, 2.0), (161.0, 2.2)], windlass=9.4, windlass_s=1.05, cowls=[(62.0, 3.4, A[3], 1.0), (78.0, 3.6, A[3], 1.0), (96.0, 3.6, A[3], 1.0)], anchor=(6.2, 13.0),
    screws=[(L - 9.4, 4.0, 3.6, 2.6, 4)], rudder=(L - 4.4, 0.8, 8.8, 3.2), ports=[(8, 160, lambda d: Y.fd(d) - 1.3, 2.1), (12, 156, lambda d: float(Y.deck_at(d)) - (1.4 if Y.rise_at(d) else 3.9), 2.1), (18, 150, lambda d: float(Y.deck_at(d)) - 6.2, 2.8)], port_s=0.9, binnacle=(53.0, A[4]), skylights=[(108.0, 0.0, A[3], 1.2)],
    open=[(33.0, 4.6, 5.2, 3.2, -1), (46.0, 5.0, 4.0, 2.6, -1)], rag=1.0, wounds=[(26, 2.0, 1.2), (142.0, 4.0, 1.6)], deck_rot=0.08, house_rot=0.07, cell=3.2,
    er=[dict(a=95.0, b=112.0, y=1.5, gal=[(4.8, 5.6)], walk=1.9, kit=[("steam", x, 103.0, [1.8, 1.4, 1.0, 0.7], 6.2, 10.0, 2.6) for x in (-3.6, 3.6)]), dict(a=62.0, b=94.0, y=1.5, gal=[], kit=[("scotch", x, d, 2.3, 5.4) for x in (-5.0, 0.0, 5.0) for d in (71.0, 86.0)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.5, first=7, cell=5.0, decks=[(lambda d: 9.9 + 0.8 * (float(Y.deck_at(d)) - MD), 8, 160), (lambda d: 7.2 + 0.6 * (float(Y.deck_at(d)) - MD), 10, 61.4), (7.2, 112.6, 154)], holes=[(22.0, 27.4, 2.6), (32.6, 38.4, 2.8), (66.0, 74.0, 2.4), (84.0, 92.0, 2.4), (134.0, 139.0, 2.7), (144.4, 149.4, 2.5)], bulks=[(d, 1.0, lambda d: float(Y.deck_at(d)), h) for d, h in ((19.4, [10.2]), (41.0, [10.0, 7.3]), (61.6, [9.9, 1.5]), (94.6, [9.9, 1.5]), (112.4, [9.9, 1.5]), (131.4, [9.9, 7.3]), (152.0, [10.1]))],
              cabins=[(43, 60, 4.0, lambda d: 9.9), (114, 130, 4.0, lambda d: 9.9), (43, 60, 4.0, lambda d: 7.2)], shafts=[(112, L - 11, 4.0, 3.7), (112, L - 11, -4.0, 3.7)], slim=0.015, web=0))
Y.up_cut = lambda p: 2.4 * (fbm(p * [1, 0.6, 1], 0.1, 251, 3) - 0.64) - 2.0 * (p[:, 1] < A[0] + 0.6)
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def extra(T, r):
    P = [m for s in (-1, 1) for m in (box(3.8, 0.12, 2.4, C["deck"]).T(s * 7.0, A[4] - 0.08, zd(52.4)), box(3.8, 1.05, 0.08, C["sup"]).T(s * 7.0, A[4] - 0.04, zd(51.3)), box(0.14, 2.45, 0.14, C["sup"]).T(s * 8.7, A[3] - 0.03, zd(53.2)))]
    if Y.NEW: P += [m for s in (-1, 1) for m in Y.name("STEUBEN", 7.0, lambda d: md(d) + 1.3, 0.8, s, C["black"], 0.1)] + [tube([(0, md(30) + 32.0, zd(31.8)), (0, md(141) + 30.0, zd(143.3))], 0.03, C["black"], seg=3)]
    return P


Y.extra = extra


def litter(r, S):
    P = []
    for d, x, a, sd in ((66, 34.0, 0.3, 261), (92, 37.0, -0.5, 262)): f = keep(Y.funnel(L / 2, 0, 2.4, 3.2, 10.0, 0, rot=0.3, seed=sd, pipe=False)).R(0, 0, 1.5); f.v[:, 1] *= 0.5; P.append(f.R(0, a, 0).T(x, 0.5, zd(d)))
    return P + Y.scraps(r, 34, 24, 150, (26, 5), 2010, 0.4, (1.0, 3.8), ("sup", "deck", "hull"), 0.7) + Y.scraps(r, 14, 22, 150, (-11, 4), 2060, 0.3, (0.8, 2.6), ("hull", "grey"), 0.5)


def wreck():
    S, T = Y.sink(np.random.default_rng(1923), [dict(lie=2, roll=85, sink=1.6, to=(-5.0, 0.0), warp=0.15)], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
