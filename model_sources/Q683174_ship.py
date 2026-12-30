"""
The Armenia: whole as a passenger ship of the Black Sea, or as the wreck off Yalta. Used by Q683174_armenia.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings: a motor ship with a forecastle, a house of two decks and the bridge, one funnel and two masts; her sisters differed in detail. The wreck after the
Russian Geographical Society, 2020: in one piece on an even keel at some 1,500 m, two zones of damage. The holes, what has fallen of the houses and the masts, and the inside are a reconstruction. A grave of
thousands: nothing of theirs is shown, only the ship.
"""
import numpy as np

from meshkit import box, tube, fbm
from merchantkit import Merchant, palette, keep

L, B, MD, WL = 112.0, 15.5, 8.6, 5.8
NEW, OLD = palette((0.05, 0.05, 0.055), (0.88, 0.87, 0.82), (0.82, 0.8, 0.74), low=(0.42, 0.13, 0.1), deck=(0.52, 0.42, 0.29), tone=(0.46, 0.4, 0.32), red=(0.7, 0.08, 0.06))
A = [MD + 0.1, MD + 2.6, MD + 5.1, MD + 7.5]; F_ = (0.65, 0.72, 1.45, 1.75)
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 0.9 * np.clip(1 - np.asarray(y, float) / 4.5, 0, 1) ** 2, rise=(0.89, 0.985, 5.6), sheer=(2.0, 1.0), ent=(32, 21), entp=(1.1, 0.7), enty=(1.8, 11.0), run=(0.68, 2.1, 0.27, 0.56), runy=(3.6, 9.2), bilge=(2.8, 1.4), full=(1.6, 5.0), end=5.0,
             rows=[0, 1.3, 2.6, 3.9, 5.2, 6.4, 7.5, 8.6, 10.2, 11.8, 13.2], plate=6.0).plan(
    raised=[(0, 14.0, 2.4)], bulwark=[(0, 12.6, 0.95), (14.4, 32.0, 1.05)], hatch=[(17.0, 22.4, 2.2), (26.0, 31.0, 2.3), (93.0, 98.0, 2.0)], coaming=0.9, casing=[(56.0, 66.0, 2.0, 2.0, A[2])],
    tiers=[dict(a=33.0, b=89.0, x=6.9, y0=A[0], y1=A[1], ex=7.7, e=91.0, doors=(42.0, 58.0, 76.0), win=F_, bdoors=(-2, 2), bulge=1.0, rooms="cabins", corridor=2.9, foot=0.2),
           dict(a=35.0, b=83.0, x=5.8, y0=A[1], y1=A[2], ex=7.65, e=87.0, doors=(44.0, 62.0, 76.0), win=(1.0, 1.05, 1.4, 1.8), fwin=F_, bdoors=(-2, 2), bulge=0.9, rooms="saloon"),
           dict(a=36.6, b=44.0, x=4.0, y0=A[2], y1=A[3], ex=5.0, doors=(42.4,), win=F_, fwin=(0.85, 0.85, 1.35, 1.15), bdoors=(), bulge=0.7, rooms="bridge")],
    funnels=[(61.0, A[2], 1.7, 2.3, 7.6, 0.5, ((3.6, 5.6, "red"), (6.6, 7.6, "black")), 0.0)],
    masts=[dict(d=24.2, h=22.0, r=0.38, rake=1.0, tree=(14.0, 1.4), old=9.0, house=(2.2, 2.0, 2.0), reach=6.6), dict(d=91.6, h=20.0, r=0.34, rake=1.0, tree=(13.0, 1.4), old=0, reach=5.6, dir=(1,))],
    boats=[(d, 6.7, A[2]) for d in (52.0, 60.0, 68.0, 76.0)], boat_s=0.92, bitts=[(6.6, None), (32.0, None), (100.0, None), (105.0, None)], capstans=[(103.0, 1.8)], windlass=7.4, windlass_s=0.9, cowls=[(50.0, 2.4, A[2], 0.85), (70.4, 2.6, A[2], 0.85)], anchor=(5.0, 9.6), anchor_s=0.8,
    screws=[(L - 7.6, 2.9, 2.7, 2.0, 4)], rudder=(L - 3.6, 0.6, 6.6, 2.4), ports=[(5, 106, lambda d: float(Y.deck_at(d)) + (1.0 if Y.rise_at(d) else -1.25), 2.0), (10, 100, lambda d: float(Y.deck_at(d)) - (1.4 if Y.rise_at(d) else 3.6), 2.2)], port_s=0.82, binnacle=(39.0, A[3]), skylights=[(74.0, 0.0, A[2], 1.0)],
    open=[(29.0, 5.4, 5.4, 3.4, 1), (72.0, 5.6, 5.0, 3.0, -1)], rag=1.2, wounds=[(29.0, 3.0, 3.6), (72.0, -4.0, 1.6)], deck_rot=0.12, cell=2.4,
    er=[dict(a=54.0, b=72.0, y=1.3, gal=[(4.2, 4.4)], walk=1.6, kit=[("diesel", x, 63.0, 6, 5.0, 8.6, 2.0) for x in (-2.7, 2.7)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.3, first=4, cell=3.2, decks=[(lambda d: 6.0 + 0.7 * (float(Y.deck_at(d)) - MD), 5, 53.6), (6.0, 72.4, 105)], holes=[(17.0, 22.4, 2.2), (26.0, 31.0, 2.3), (56.0, 66.0, 2.0), (93.0, 98.0, 2.0)], bulks=[(d, 0.8, lambda d: float(Y.deck_at(d)), h) for d, h in ((14.2, [6.3]), (24.2, [6.1]), (33.2, [6.0]), (53.8, [6.0]), (72.2, [6.0]), (90.6, [6.0]))], cabins=[(34, 53, 3.0, lambda d: 6.0), (73, 90, 3.0, lambda d: 6.0)], shafts=[(72, L - 9, 2.9, 2.8), (72, L - 9, -2.9, 2.8)], slim=0.012, web=20))
Y.up_cut = lambda p: 2.6 * (fbm(p * [1, 0.7, 1], 0.14, 291, 3) - 0.6) - 2.0 * (p[:, 1] < A[0] + 0.4)
Y.GL = Y.GL | {"И": "0,0,0,1 0,0,1,1 1,0,1,1", "Я": "1,0,1,1 1,1,0,1 0,1,0,.5 0,.5,1,.5 .5,.5,0,0", "Р": Y.GL["P"], "А": Y.GL["A"], "М": Y.GL["M"], "Е": Y.GL["E"], "Н": Y.GL["H"]}
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def extra(T, r):
    P = [m for s in (-1, 1) for m in (box(2.8, 0.12, 1.9, C["deck"]).T(s * 6.3, A[3] - 0.08, zd(38.4)), box(2.8, 1.0, 0.08, C["sup"]).T(s * 6.3, A[3] - 0.04, zd(37.5)), box(0.12, 2.45, 0.12, C["sup"]).T(s * 7.5, A[2] - 0.03, zd(39.0)))]
    if Y.NEW: P += [m for s in (-1, 1) for m in Y.name("АРМЕНИЯ", 5.4, lambda d: md(d) + 1.35, 0.62, s, C["white"], 0.08)] + [tube([(0, md(24) + 21.4, zd(25.2)), (0, md(91) + 19.4, zd(92.6))], 0.03, C["black"], seg=3)]
    return P


Y.extra = extra


def litter(r, S):
    f = keep(Y.funnel(L / 2, 0, 1.7, 2.3, 7.0, 0, rot=0.2, seed=2901, pipe=False)).R(0, 0, 1.5); f.v[:, 1] *= 0.6; P = [f.R(0, 0.4, 0).T(-14.5, 0.4, zd(64.0))]
    P.append(Y._pole([np.array([12.0 + 0.25 * t, 0.35, zd(88) - 0.96 * t]) for t in np.linspace(0, 17, 10)], np.linspace(0.34, 0.2, 10), C["buff"], 10))
    return P + Y.scraps(r, 20, 20, 40, (13, 4), 2210, 0.35, (0.9, 3.2), ("hull", "sup"), 1.0) + Y.scraps(r, 18, 58, 88, (-13, 4), 2240, 0.35, (0.8, 3.0), ("hull", "sup", "deck"), 0.9) + Y.scraps(r, 10, 40, 100, (13, 4), 2270, 0.3, (0.7, 2.2), ("sup", "grey"), 0.5)


def wreck():
    S, T = Y.sink(np.random.default_rng(1928), [dict(roll=3, sink=2.3)], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
