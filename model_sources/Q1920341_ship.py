"""
SS Mendi: whole as in 1917, or as the wreck off the Isle of Wight. Used by Q1920341_mendi.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings; the colours are those of her company, supposed. The wreck after the survey by Wessex Archaeology: on her starboard side and broken down, the port side standing, the decks fallen in,
the boilers in sight. How far she has fallen in and everything inside are approximate. The grave of 646 people, most of them black South African volunteers: nothing of them is shown.
"""
import math

import numpy as np

from meshkit import tube, fbm, sstep
from merchantkit import Merchant, palette, scotch

L, B, MD, WL = 112.9, 14.1, 8.6, 6.3; NEW, OLD = palette((0.08, 0.08, 0.085), (0.84, 0.82, 0.74), (0.72, 0.55, 0.3), low=(0.42, 0.13, 0.1), deck=(0.52, 0.42, 0.3), tone=(0.5, 0.44, 0.36)); R = 2.3; U = MD + R; A = [U, U + 2.4, U + 4.7, U + 7.0]; F_ = (0.6, 0.65, 1.45, 2.0); HO = [(15.0, 21.0, 2.4), (25.0, 31.5, 2.5), (80.0, 86.5, 2.5), (91.0, 97.0, 2.4)]
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 1.0 * np.clip(1 - np.asarray(y, float) / 5.0, 0, 1) ** 2, rise=(0.89, 0.985, 5.8), sheer=(1.9, 1.1), ent=(28, 19), entp=(1.05, 0.65), enty=(2.0, 10.4), run=(0.7, 2.1, 0.28, 0.5), runy=(3.4, 8.4), bilge=(2.9, 1.4), full=(1.8, 5.6), end=4.6, rows=[0, 1.3, 2.6, 3.9, 5.2, 6.4, 7.5, 8.6, 10.9, 13.0], plate=6.0).plan(
    raised=[(0, 12.5, R), (35.0, 76.0, R), (100.0, L, R)], bulwark=[(0, 11.5, 0.9), (12.8, 34.7, 1.05), (76.3, 99.7, 1.05)], hatch=HO, coaming=0.9, casing=[(48.0, 64.0, 2.2, MD, A[2])],
    tiers=[dict(a=37.0, b=74.0, x=5.2, y0=A[0], y1=A[1], ex=6.8, doors=(41.0, 58.0, 72.0), win=F_, bdoors=(-2, 2), bulge=0.8, rooms="cabins", corridor=2.6, foot=0.2), dict(a=38.0, b=68.0, x=4.4, y0=A[1], y1=A[2], ex=6.7, e=71.0, doors=(44.0, 62.0), win=F_, bulge=0.7, rooms="saloon"), dict(a=39.0, b=44.4, x=3.2, y0=A[2], y1=A[3], ex=5.6, doors=(43.4,), win=F_, fwin=(0.8, 0.85, 1.4, 1.1), rooms="bridge", bulge=0.5)],
    funnels=[(54.0, A[2], 1.45, 1.75, 12.4, 0.9, ((10.6, 12.4, "black"),), 0.0)], masts=[dict(d=23.0, h=27.0, r=0.4, rake=1.0, tree=(13.0, 1.4), old=0, reach=8.0), dict(d=88.6, h=26.0, r=0.4, rake=1.0, tree=(12.0, 1.4), old=0, reach=8.0)], boats=[(d, 6.0, A[2]) for d in (49.0, 57.0, 65.0)], boat_s=0.88, bitts=[(6.0, None), (33.0, None), (78.0, None), (106.0, None)], capstans=[(106.8, 0.0)], windlass=7.4,
    cowls=[(47.0, 2.4, A[2], 0.85), (60.0, 2.4, A[2], 0.85), (23.8, 3.8, None, 0.8), (89.4, 3.8, None, 0.8)], anchor=(4.8, 9.6), anchor_s=0.85, screws=[(L - 5.4, 0, 2.7, 2.3, 4)], rudder=(L - 2.8, 0.5, 7.0, 2.2), ports=[(5, 109, lambda d: Y.fd(d) - 1.25 if Y.rise_at(d) else md(d) - 1.3, 2.3)], port_s=0.85, binnacle=(40.6, A[3]), skylights=[(62.0, 0.0, A[2], 1.1)], deck_rot=0.24, house_rot=0.3,
    er=[dict(a=62.0, b=74.0, y=1.3, gal=[(4.6, 2.8)], kit=[("steam", 0.0, 68.0, [1.5, 1.15, 0.75], 5.8, 8.0, 2.8)]), dict(a=44.6, b=61.0, y=1.3, gal=[], kit=[("scotch", x, d, 2.1, 4.6) for x in (-2.4, 2.4) for d in (49.0, 56.0)])], cargo=[("crates", 14, 33, 1.5, 18, 0.7), ("plates", 80, 98, 1.5, 14, 0.6)],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.3, first=5, cell=3.4, decks=[(5.0, 6, 44.0), (5.0, 74.6, 104)], holes=HO + [(48.0, 64.0, 2.2)], bulks=[(d, 0.8, lambda d: float(Y.deck_at(d)), h) for d, h in ((12.7, [5.2]), (22.9, [5.0]), (34.8, [5.0]), (44.3, [5.0]), (61.5, []), (74.4, [5.0]), (88.8, [5.0]), (100.0, [5.2]))], shafts=[(74, L - 7, 0.0, 2.7)], slim=0.03, web=40))
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist
Y.up_cut = lambda p: np.maximum((p[:, 1] - A[1] - 1.2 + 2.6 * (fbm(p, 0.2, 181, 3) - 0.5)) * 0.7, 3.0 * (fbm(p, 0.12, 182, 3) - 0.58))                                          # the houses are mostly gone


def cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.35, 183, 3) - 0.5; k = 3.2 * (fbm(p, 0.1, 184, 3) - 0.6)
    for a, b, u, v, e in ((53.0, 4.0, 8.6, 3.6, 1), (24.0, 6.4, 3.0, 2.2, 1), (84.0, 5.4, 4.6, 2.8, 1), (32.0, 4.0, 3.6, 4.4, -1)): k = np.maximum(k, 1.6 * (1.0 - np.hypot((d - a) / u, (y - b) / v)) if s == e else -9.0)      # over the boilers; plates fallen; where the Darro struck
    return k + 1.1 * n


Y.extra = lambda T, r: ([tube([(0, md(23) + 26.4, zd(24.0)), (0, md(88) + 25.4, zd(89.6))], 0.03, C["black"], seg=3)] + [m for s in (-1, 1) for m in Y.name("MENDI", 3.2, lambda d: md(d) + 1.2, 0.55, s, C["white"], 0.1)]) if Y.NEW else []


def litter(r, S):
    P = [m.R(0, 0, 1.5) for m in Y.funnel(L / 2, 0, 1.45, 1.75, 8.0, 0, rot=0.24, seed=1810, pipe=False)]; P = [m.R(0, 0.7, 0).T(-13.0, 0.6, zd(48.0)) for m in P] + [scotch(C, 2.1, 4.6).R(0, 1.1, 0).T(-11.0, -0.8, zd(62.0))]
    P.append(Y._pole([np.array([-10.0 - 0.8 * t, 0.35, zd(24) - 0.5 * t]) for t in np.linspace(0, 17, 9)], np.linspace(0.38, 0.22, 9), C["buff"], 10))
    return P + Y.scraps(r, 50, 20, 96, (-13, 5), 1820, 0.42, (0.9, 4.0), ("hull", "deck", "sup"), 0.9) + Y.scraps(r, 16, 30, 90, (9, 3), 1880, 0.4, (0.9, 2.8), ("hull", "low"), 0.8)


def wreck():
    S, T = Y.sink(np.random.default_rng(1917), [dict(lie=-2, roll=-78, sink=2.4, trim=0.003, cut=cut, warp=0.3, gone_up=lambda p: (p[:, 1] > MD + R + 0.6 - 3.0 * (fbm(p, 0.1, 186, 3) - 0.5)) & (np.abs(p[:, 0]) < 5.6))], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
