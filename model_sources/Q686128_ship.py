"""
The Baron Gautsch: whole as in 1914, or as the wreck off Rovinj. Used by Q686128_baron_gautsch.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and accounts, not drawings: a fast mail steamer of the Austrian Lloyd with a long house of two decks, two funnels, two masts and three screws. The wreck after
divers' accounts: upright at 40 m, her upper deck at 28 m, the wood rotten and gone from the decks, one funnel lost and the other bent over into the ship, the masts down, the three screws taken away, the
great rudder left, the hole of the mine on her port side, the engine seen through its fallen hatches. Colours, the place of each thing and the inside are a reconstruction. Many died: nothing of theirs is shown.
"""
import math

import numpy as np

from meshkit import box, cyl, lathe, tube, fbm, sstep
from merchantkit import Merchant, palette, keep

L, B, MD, WL = 84.5, 11.64, 7.4, 4.8
NEW, OLD = palette((0.055, 0.055, 0.06), (0.88, 0.87, 0.82), (0.07, 0.07, 0.075), low=(0.42, 0.13, 0.1), deck=(0.6, 0.48, 0.33), tone=(0.49, 0.45, 0.37), gold=(0.78, 0.62, 0.25))
A = [MD + 0.08, MD + 2.45, MD + 4.8, MD + 7.1]; F_ = (0.6, 0.7, 1.45, 1.6)
rot = lambda p: np.maximum(3.0 * (fbm(p * [1, 0.7, 1], 0.17, 131, 3) - 0.60 + 0.16 * sstep(A[1], A[2] + 0.5, p[:, 1])), (p[:, 1] - A[2] - 0.7 + 1.8 * (fbm(p, 0.3, 132, 2) - 0.5)) * 0.7) - 2.0 * (p[:, 1] < A[0] + 0.5)
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 1.6 * np.clip(1 - np.asarray(y, float) / 6.0, 0, 1) ** 2, rise=(0.87, 0.985, 5.0), sheer=(1.5, 0.9), ent=(32, 24), entp=(1.15, 0.8), enty=(1.8, 9.5), run=(0.62, 2.1, 0.22, 0.5), runy=(3.2, 7.4), bilge=(4.0, 1.7), full=(1.6, 4.0), end=5.0,
             rows=[0, 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 11.2], plate=5.0).plan(
    raised=[(0, 11.0, 2.2)], bulwark=[(0, 10.0, 0.9), (11.4, 22.0, 1.05)], hatch=[(14.4, 18.4, 1.7), (74.4, 77.4, 1.4)], coaming=0.8, casing=[(39.0, 52.0, 1.9, 2.0, A[2])],
    tiers=[dict(a=23.0, b=70.0, x=4.5, y0=A[0], y1=A[1], ex=5.7, f=22.0, e=72.0, doors=(27.0, 38.0, 54.0, 66.0), win=F_, bdoors=(-1.6, 1.6), bulge=1.4, rooms="cabins", corridor=2.2, foot=0.15),
           dict(a=26.0, b=64.0, x=3.9, y0=A[1], y1=A[2], ex=5.6, e=66.4, doors=(33.0, 56.0), win=(0.9, 0.95, 1.35, 1.7), fwin=F_, bdoors=(0.0,), bulge=1.2, rooms="saloon"),
           dict(a=27.6, b=33.2, x=2.6, y0=A[2], y1=A[3], ex=3.2, doors=(31.8,), win=F_, fwin=(0.7, 0.8, 1.35, 1.0), bdoors=(), bulge=0.8, rooms="bridge", cut=lambda p: p[:, 1] - A[2] - 0.8 + 1.2 * (fbm(p, 0.4, 133, 2) - 0.5))],
    funnels=[(41.6, A[2], 1.25, 1.55, 8.2, 0.9, (), 0.0), (50.0, A[2], 1.25, 1.55, 8.2, 0.9, (), 0.0)],
    masts=[dict(d=20.0, h=20.0, r=0.3, rake=1.2, tree=(13.0, 1.2), old=2.2, reach=6.0, dir=(-1,)), dict(d=72.6, h=18.0, r=0.27, rake=1.2, old=1.8, reach=5.0, dir=(1,))],
    boats=[(d, 5.0, A[2]) for d in (37.0, 43.6, 52.6, 59.0)], boat_s=0.75, bitts=[(6.0, None), (21.0, None), (73.4, None), (80.0, None)], capstans=[(80.4, 0.0)], windlass=6.4, windlass_s=0.7, cowls=[(36.4, 1.7, A[2], 0.8), (45.8, 1.9, A[2], 0.8), (12.6, 3.0, None, 0.7)], anchor=(4.6, 7.6), anchor_s=0.7,
    screws=[(L - 5.0, 0, 2.2, 1.6, 3), (L - 9.0, 2.6, 2.4, 1.5, 3)], screw_sides=(), rudder=(L - 2.7, 0.4, 6.4, 2.3), ports=[(6, 80, lambda d: float(Y.deck_at(d)) - 1.15, 1.9), (10, 74, lambda d: float(Y.deck_at(d)) - 3.0, 2.3)], port_s=0.8, binnacle=(29.6, A[3]), skylights=[(47.0, 0.0, A[2], 0.9), (58.0, 0.0, A[2], 1.0)],
    open=[(35.0, 3.0, 3.1, 2.0, 1), (61.0, 3.6, 1.4, 0.9, -1)], rag=1.1, wounds=[(46.0, 2.0, 2.2), (72.0, 1.0, 1.2), (58.0, -2.0, 1.6)], deck_rot=0.24, house_rot=0.1, cell=2.4,
    er=[dict(a=44.6, b=55.6, y=1.0, gal=[(3.4, 2.6)], walk=1.4, kit=[("steam", 0.0, 50.0, [1.15, 0.85, 0.6], 4.8, 6.4, 2.6)]), dict(a=33.4, b=44.0, y=1.0, gal=[], kit=[("scotch", x, d, 1.85, 3.2) for x, d in ((-2.2, 38.0), (2.2, 38.0), (0.0, 42.0))])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.0, first=5, cell=2.8, decks=[(lambda d: 4.9 + 0.75 * (float(Y.deck_at(d)) - MD), 5, 33.0), (4.9, 56.0, 80)], holes=[(14.4, 18.4, 1.7), (39.0, 52.0, 1.9)], bulks=[(d, 0.6, lambda d: float(Y.deck_at(d)), h) for d, h in ((10.0, [5.2]), (22.6, [4.95]), (33.0, [4.9, 1.0]), (44.4, [1.0]), (55.8, [4.9, 1.0]), (73.0, [4.9]))],
              cabins=[(24, 32.4, 1.8, 4.9), (57, 72, 1.8, 4.9)], shafts=[(55, L - 6.2, 0.0, 2.2)], slim=0.0, web=0))
Y.up_cut = rot
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def extra(T, r):
    P = [tube([(s * (W(d, md(d) - 0.3) + 0.05), md(d) - 0.3, zd(d)) for d in np.linspace(2.0, L - 1.5, 40)], 0.05, C["gold"], seg=4) for s in (-1, 1)] if Y.NEW else []
    P += [Y.F(cyl(0.22, 0.4, 3.0, C["low"], seg=10)).R(math.pi / 2, 0, 0).T(s * 2.6, 2.4, zd(L - 11.0)) for s in (-1, 1) if not Y.NEW]          # the bare shafts
    if Y.NEW:
        P += [m for s in (-1, 1) for m in Y.name("BARON GAUTSCH", 3.4, lambda d: md(d) + 0.9, 0.48, s, C["gold"], 0.09, 0.13)] + [tube([(0, md(20) + 19.5, zd(21.2)), (0, md(72) + 17.6, zd(73.7))], 0.025, C["black"], seg=3)]
        P += [m for m in [lathe([(1.7, 0), (1.5, 0.5), (0.9, 0.85), (0, 1.0)], C["glass"], seg=18).T(0, A[2] - 0.03, zd(61.6)), lathe([(1.7, 0), (1.85, 0.05), (1.7, 0.16)], C["sup"], seg=18).T(0, A[2] - 0.03, zd(61.6))]]    # the glass dome of the music room
    else: f = keep(Y.funnel(L / 2, 0, 1.25, 1.55, 7.4, 0, rot=0.22, seed=134, pipe=False)).R(-1.12, 0, 0.12); f.v[:, 0] *= 0.92; P.append(f.T(0.2, A[1] - 1.6, zd(49.0)))        # bent over, down into the casing
    return P


Y.extra = extra


def litter(r, S):
    f = keep(Y.funnel(L / 2, 0, 1.25, 1.55, 6.0, 0, rot=0.3, seed=135, pipe=False)).R(0, 0, 1.5); f.v[:, 1] *= 0.6; P = [f.R(0, 0.5, 0).T(-9.0, 0.9, zd(40.0))]
    for d, x, a, ln, rr in ((22, 9.0, 0.5, 15.0, 0.28), (74, -9.5, -0.35, 13.0, 0.25)): P.append(Y._pole([np.array([x + math.sin(a) * t, 0.35 + 0.12 * math.sin(t), zd(d) - math.cos(a) * t]) for t in np.linspace(-3, ln - 3, 9)], np.linspace(rr, rr * 0.6, 9), C["buff"], 10))
    return P + Y.scraps(r, 22, 26, 74, (9.5, 3.0), 1340, 0.35, (0.8, 2.8), ("sup", "deck", "hull"), 0.8) + Y.scraps(r, 18, 26, 74, (-9.5, 3.0), 1370, 0.35, (0.8, 2.8), ("sup", "deck"), 0.8)


def wreck():
    S, T = Y.sink(np.random.default_rng(1914), [dict(roll=2.5, sink=0.8, warp=0.12)], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
