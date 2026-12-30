"""
SS Gairsoppa: whole as in 1941, or as the wreck of the deep Atlantic. Used by Q1041233_gairsoppa.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs of the British India steamers, not drawings; her colours are supposed. The wreck after the accounts of Odyssey Marine Exploration (2011-2013): upright and whole, the holds open, the cradles of the
boats and the skylight of the engine room still there, the torpedo's hole and the openings cut to raise the silver. Rooms, engines and the exact damage are a reconstruction. A grave of 85 men: nothing of them is shown.
"""
import math

import numpy as np

from meshkit import box, tube, fbm
from merchantkit import Merchant, palette

L, B, MD, WL = 125.6, 16.0, 9.8, 7.4; NEW, OLD = palette((0.09, 0.09, 0.095), (0.66, 0.64, 0.57), (0.08, 0.08, 0.085), low=(0.42, 0.13, 0.1), deck=(0.45, 0.38, 0.29), tone=(0.45, 0.39, 0.31)); R = 2.3; U = MD + R; A = [U, U + 2.4, U + 4.8, U + 7.1]; F_ = (0.6, 0.65, 1.45, 2.0); HO = [(15.0, 22.5, 2.7), (29.0, 39.0, 2.9), (82.0, 89.0, 2.9), (95.0, 102.0, 2.9), (106.0, 111.0, 2.6)]
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 1.0 * np.clip(1 - np.asarray(y, float) / 5.0, 0, 1) ** 2, rise=(0.9, 0.985, 6.6), sheer=(2.0, 1.1), ent=(28, 18), entp=(1.0, 0.62), enty=(2.0, 11.5), run=(0.73, 2.1, 0.28, 0.5), runy=(3.8, 9.4), bilge=(3.2, 1.4), full=(1.8, 6.0), end=5.0, rows=[0, 1.4, 2.8, 4.2, 5.6, 7.0, 8.4, 9.8, 12.1, 14.4], plate=6.4).plan(
    raised=[(0, 12.0, R), (44.0, 78.0, R), (113.0, L, R)], bulwark=[(0, 11.0, 0.9), (12.3, 43.7, 1.05), (78.3, 112.7, 1.05)], hatch=HO, coaming=1.0, casing=[(57.0, 71.0, 2.6, MD, A[1])],
    tiers=[dict(a=45.0, b=53.5, x=6.2, y0=A[0], y1=A[1], ex=7.6, doors=(51.0,), win=F_, bdoors=(-2, 2), rooms="cabins", foot=0.2), dict(a=45.4, b=52.5, x=5.2, y0=A[1], y1=A[2], ex=7.4, doors=(50.6,), win=F_, rooms="cabins", bulge=0.4), dict(a=45.8, b=50.6, x=3.6, y0=A[2], y1=A[3], ex=7.2, doors=(49.4,), win=F_, fwin=(0.8, 0.85, 1.4, 1.1), rooms="bridge", bulge=0.5), dict(a=56.0, b=76.0, x=5.6, y0=A[0], y1=A[1], ex=7.4, doors=(59.0, 73.0), win=F_, bdoors=(-2, 2), rooms="cabins", corridor=3.2, foot=0.2)],
    funnels=[(61.0, A[1], 1.5, 1.8, 12.0, 0.8, ((8.0, 8.7, "white"), (9.4, 10.1, "white")), 2.2)], masts=[dict(d=25.8, h=25.0, r=0.42, rake=0.6, tree=(15.0, 1.6), old=7.0, house=(2.4, 2.2, 2.1), reach=9.0), dict(d=92.0, h=24.0, r=0.42, rake=0.6, tree=(14.0, 1.6), old=0, house=(2.4, 2.2, 2.1), reach=8.0)],
    boats=[(65.0, 6.6, A[1]), (73.0, 6.6, A[1])], boat_s=0.9, bitts=[(6.0, None), (41.5, None), (80.0, None), (119.0, None)], capstans=[(119.6, 0.0)], windlass=7.4, cowls=[(57.8, 2.8, A[1], 0.9), (68.4, 3.0, A[1], 0.9), (27.6, 4.2, None, 0.85), (93.8, 4.2, None, 0.85)], anchor=(5.0, 10.6), anchor_s=0.9, screws=[(L - 5.8, 0, 3.0, 2.5, 4)], rudder=(L - 3.0, 0.5, 8.0, 2.4),
    ports=[(5, 11, lambda d: Y.fd(d) - 1.3, 2.2), (46, 77, lambda d: Y.fd(d) - 1.25, 2.4), (114, 122, lambda d: Y.fd(d) - 1.3, 2.2)], port_s=0.85, binnacle=(47.4, A[3]), skylights=[(72.0, 0.0, A[1], 1.2)], wounds=[(36.6, -4.6, 1.6), (99.0, 4.8, 1.4), (85.0, -5.0, 2.2)], deck_rot=0.12,
    er=[dict(a=66.0, b=77.6, y=1.4, gal=[(5.0, 3.0)], kit=[("steam", 0.0, 72.0, [1.6, 1.2, 0.8], 6.2, 8.6, 3.0)]), dict(a=54.0, b=65.6, y=1.4, gal=[], kit=[("scotch", x, 60.6, 2.25, 5.0) for x in (-4.6, 0.2, 5.0)])], cargo=[("crates", 14, 41, 1.5, 34, 0.7), ("sacks", 15, 41, 5.7, 30, 0.8), ("plates", 80, 104, 1.5, 26, 0.55), ("sacks", 81, 110, 5.7, 34, 0.8)],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.4, first=5, cell=3.6, decks=[(5.6, 6, 53.8), (5.6, 78.2, 117)], holes=HO + [(57.0, 71.0, 2.6)], bulks=[(d, 0.8, lambda d: float(Y.deck_at(d)), h) for d, h in ((12.2, [5.8]), (25.6, [5.7]), (43.8, [5.6]), (53.9, [5.6]), (65.8, []), (78.0, [5.6]), (92.0, [5.6]), (113.0, [5.8]))], shafts=[(78, L - 7, 0.0, 3.0)], slim=0.012, web=40))
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def cut(p, s):
    d, y = dist(p), p[:, 1]; k = 2.4 * (fbm(p, 0.12, 171, 3) - 0.78)
    for a, b, u, v, e in ((35.0, 4.6, 5.2, 3.6, -1), (86.0, 7.4, 2.0, 1.5, 1)): k = np.maximum(k, 1.6 * (1.0 - np.hypot((d - a) / u, (y - b) / v)) if s == e else -9.0)              # the torpedo; an opening cut into a hold
    return k + 0.9 * (fbm(p, 0.35, 172, 3) - 0.5)


Y.extra = lambda T, r: ([tube([(0, md(26) + 24.6, zd(26.4)), (0, md(92) + 23.6, zd(92.6))], 0.03, C["black"], seg=3)] + [m for s in (-1, 1) for m in Y.name("GAIRSOPPA", 3.4, lambda d: md(d) + 1.2, 0.55, s, C["white"], 0.1)]) if Y.NEW else []


def litter(r, S):
    f = Y.F; P = [m.R(0, 0, 1.5) for m in Y.funnel(L / 2, 0, 1.5, 1.8, 9.0, 0, rot=0.16, seed=1710, pipe=False)]; P = [m.R(0, 0.5, 0).T(-13.5, 0.7, zd(60.0)) for m in P]
    P.append(Y._pole([np.array([12.0 + 0.3 * t, 0.4, zd(94) - 0.95 * t]) for t in np.linspace(0, 17, 9)], np.linspace(0.42, 0.26, 9), C["buff"], 10))
    return P + Y.scraps(r, 26, 28, 46, (-13, 4), 1720, 0.4, (0.9, 3.4), ("hull", "deck"), 0.9) + Y.scraps(r, 18, 78, 104, (13, 4), 1740, 0.35, (0.9, 3.0), ("hull", "deck"), 0.8) + [box(0.5, 0.32, 0.4, C["wood"]).R(r.normal(0, 0.2), r.uniform(0, 6), r.normal(0, 0.2)).T(r.uniform(10, 17), 0.05, zd(r.uniform(78, 104))) for _ in range(22)]


def wreck():
    S, T = Y.sink(np.random.default_rng(1941), [dict(roll=-3, trim=0.006, sink=3.0, cut=cut)], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
