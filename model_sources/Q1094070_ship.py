"""
The City of Cairo: whole in her peacetime colours, or as the wreck of the South Atlantic. Used by Q1094070_city_of_cairo.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs of the Ellerman steamers, not drawings: a cargo and passenger steamer with two masts, one tall buff funnel with a black top, a midship house of two decks
and four holds. The wreck after Deep Ocean Search, who found her in 2011 and raised most of her silver: broken in two at 5,150 m, sunk deep into the silt with mud heaped upon her. The break,
the gap, the damage by the two torpedoes and the salvage, and the inside are a reconstruction.
"""
import math

import numpy as np

from meshkit import box, tube, fbm, sstep
from merchantkit import Merchant, palette, keep

L, B, MD, WL = 137.1, 17.0, 10.4, 7.8
NEW, OLD = palette((0.06, 0.06, 0.065), (0.86, 0.85, 0.79), (0.74, 0.56, 0.32), low=(0.42, 0.13, 0.1), deck=(0.55, 0.44, 0.31), tone=(0.44, 0.39, 0.32))
A = [MD + 2.6, MD + 5.0, MD + 7.4, MD + 9.7]; F_ = (0.65, 0.72, 1.45, 1.8); BK = 76.0
rough = lambda p: np.maximum(2.6 * (fbm(p * [1, 0.7, 1], 0.13, 161, 3) - 0.62), (p[:, 1] - A[2] - 0.9 + 2.0 * (fbm(p, 0.25, 162, 2) - 0.5)) * 0.8) - 2.0 * (p[:, 1] < A[0] + 0.4) + 1.6 * sstep(9.0, 2.0, np.abs(Y.dist(p) - BK))
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 1.0 * np.clip(1 - np.asarray(y, float) / 5.0, 0, 1) ** 2, rise=(0.89, 0.985, 7.0), sheer=(2.0, 1.2), ent=(34, 22), entp=(1.05, 0.65), enty=(2.0, 12.5), run=(0.7, 2.1, 0.26, 0.5), runy=(4.0, 10.2), bilge=(3.4, 1.5), full=(1.8, 6.5), end=5.0,
             rows=[0, 1.4, 2.8, 4.2, 5.6, 7.0, 8.4, 9.8, 11.4, 13.0, 14.8], plate=6.6).plan(
    raised=[(0, 13.0, 2.4), (43.0, 96.0, 2.4), (122.0, L, 2.4)], bulwark=[(0, 12.0, 0.95), (13.4, 42.6, 1.05), (96.4, 121.6, 1.05)], hatch=[(16.4, 22.6, 2.7), (30.4, 37.8, 3.0), (99.4, 106.0, 3.0), (113.6, 119.6, 2.7)], coaming=0.95, casing=[(62.0, 72.0, 2.2, 2.0, A[2])],
    tiers=[dict(a=46.0, b=94.0, x=6.4, y0=A[0], y1=A[1], ex=8.3, doors=(52.0, 66.0, 84.0), win=F_, bdoors=(-2, 2), bulge=1.0, rooms="cabins", corridor=2.8, foot=0.3),
           dict(a=48.0, b=86.0, x=5.4, y0=A[1], y1=A[2], ex=8.2, e=90.0, doors=(54.0, 78.0), win=(0.9, 0.95, 1.4, 1.8), fwin=F_, bdoors=(-2, 2), bulge=0.9, rooms="saloon"),
           dict(a=49.4, b=57.0, x=3.6, y0=A[2], y1=A[3], ex=4.2, doors=(55.0,), win=F_, fwin=(0.8, 0.85, 1.4, 1.1), bdoors=(), bulge=0.7, rooms="bridge")],
    funnels=[(66.0, A[2], 1.75, 2.0, 12.6, 0.9, ((9.4, 12.6, "black"), (8.4, 9.0, "white")), 0.0)],
    masts=[dict(d=26.4, h=27.0, r=0.45, rake=1.0, tree=(17.0, 1.6), old=5.0, house=(2.6, 2.4, 2.1), reach=9.0), dict(d=109.8, h=26.0, r=0.43, rake=1.0, tree=(16.0, 1.6), old=0, house=(2.6, 2.4, 2.1), reach=8.0)],
    boats=[(d, 7.3, A[2]) for d in (60.0, 68.0, 76.0, 84.0)], boat_s=0.95, bitts=[(6.4, None), (41.0, None), (97.8, None), (130.0, None)], capstans=[(131.0, 0.0)], windlass=7.8, windlass_s=1.0, cowls=[(60.4, 2.8, A[2], 0.9), (73.4, 2.8, A[2], 0.9), (28.6, 4.4, None, 0.9), (111.6, 4.4, None, 0.9)], anchor=(5.2, 11.4), anchor_s=0.9,
    screws=[(L - 5.8, 0, 3.2, 2.7, 4)], rudder=(L - 3.0, 0.5, 8.6, 2.5), ports=[(5, 134, lambda d: Y.fd(d) - 1.3, 2.1), (12, 126, lambda d: float(Y.deck_at(d)) - (1.2 if Y.rise_at(d) else 3.6), 2.6)], port_s=0.85, binnacle=(52.6, A[3]), skylights=[(80.4, 0.0, A[2], 1.1)],
    wounds=[(34.0, 4.0, 1.6), (18.0, -4.0, 1.2), (116.0, 4.0, 2.4), (103.0, -4.6, 1.8)], deck_rot=0.13, cell=2.8,
    er=[dict(a=74.6, b=88.0, y=1.4, gal=[(5.0, 3.2)], walk=2.0, kit=[("steam", 0.0, 81.0, [1.7, 1.3, 0.95, 0.7], 6.6, 10.0, 3.2)]), dict(a=58.4, b=74.0, y=1.4, gal=[], kit=[("scotch", x, 66.0, 2.3, 5.6) for x in (-4.6, 0.4, 5.2)])],
    cargo=[("crates", 16, 40, 5.9, 26, 0.75), ("sacks", 15, 41, 5.9, 34, 0.8), ("crates", 99, 120, 5.9, 16, 0.75)],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.4, first=5, cell=3.6, decks=[(lambda d: 5.8 + 0.7 * (float(Y.deck_at(d)) - MD), 6, 57.6), (5.8, 88.6, 128)], holes=[(16.4, 22.6, 2.7), (30.4, 37.8, 3.0), (62.0, 72.0, 2.2), (99.4, 106.0, 3.0), (113.6, 119.6, 2.7)], bulks=[(d, 0.8, lambda d: float(Y.deck_at(d)), h) for d, h in ((13.2, [6.2]), (27.0, [6.0]), (43.0, [5.9]), (58.0, [5.8]), (88.2, [5.8]), (97.0, [5.8]), (122.0, [6.2]))], shafts=[(88, L - 7, 0.0, 3.2)], slim=0.012, web=40))
Y.up_cut = rough
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def cut(p, s):
    d, y = dist(p), p[:, 1]; k = 2.6 * (fbm(p, 0.12, 163, 3) - 0.75)
    for a, b, u, v, e in ((112.0, 5.6, 6.4, 4.0, -1), (90.0, 5.4, 4.6, 3.4, -1), (34.0, 8.4, 2.4, 1.5, 1)): k = np.maximum(k, 1.6 * (1.0 - np.hypot((d - a) / u, (y - b) / v)) if s == e else -9.0)       # the torpedoes; a way into the forward hold
    return k + 1.0 * (fbm(p, 0.35, 164, 3) - 0.5)


def extra(T, r):
    if not Y.NEW: return []
    return [tube([(0, md(26) + 26.4, zd(27.4)), (0, md(110) + 25.4, zd(110.8))], 0.03, C["black"], seg=3)] + [m for s in (-1, 1) for m in Y.name("CITY OF CAIRO", 3.4, lambda d: md(d) + 1.25, 0.6, s, C["white"], 0.1)] + [m for s in (-1, 1) for m in (box(3.6, 0.12, 2.2, C["deck"]).T(s * 6.2, A[2] + 2.3, zd(51.0)), box(3.6, 1.05, 0.08, C["sup"]).T(s * 6.2, A[2] + 2.35, zd(49.9)), box(0.12, 2.3, 0.12, C["sup"]).T(s * 7.9, A[2], zd(51.8)))]


Y.extra = extra


def litter(r, S):
    f = keep(Y.funnel(L / 2, 0, 1.75, 2.0, 10.0, 0, rot=0.16, seed=1660, pipe=False)).R(0, 0, 1.5); f.v[:, 1] *= 0.7; P = [f.R(0, -0.6, 0).T(-17.0, 0.5, zd(72.0))]
    P.append(Y._pole([np.array([13.0 + 0.4 * t, 0.4, zd(112) - 0.9 * t]) for t in np.linspace(0, 19, 10)], np.linspace(0.43, 0.26, 10), C["buff"], 10))
    return P + Y.scraps(r, 44, 66, 92, (0, 15), 1670, 0.4, (1.0, 4.2), ("hull", "sup", "deck", "low"), 1.2) + Y.scraps(r, 18, 92, 134, (-15, 4), 1720, 0.35, (1.0, 3.4), ("hull", "sup"), 0.8) + Y.scraps(r, 12, 10, 64, (14, 4), 1750, 0.35, (0.8, 2.8), ("sup", "hull"), 0.6) + [box(0.55, 0.34, 0.4, C["wood"]).R(r.normal(0, 0.2), r.uniform(0, 6), r.normal(0, 0.2)).T(r.uniform(-20, -10), 0.05, zd(r.uniform(84, 118))) for _ in range(26)]


def wreck():
    S, T = Y.sink(np.random.default_rng(1942), [dict(a=0, b=BK, roll=-7, trim=-0.03, sink=4.4, to=(0.0, 6.0), cut=cut, ends=[(BK, 1)], name="fore_section"), dict(a=BK, b=L, roll=11, yaw=16, trim=0.03, sink=4.2, to=(-6.0, -12.0), cut=cut, ends=[(BK, -1)], name="aft_section")], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
