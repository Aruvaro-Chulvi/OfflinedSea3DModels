"""
USNS General Hoyt S. Vandenberg: whole as the missile-tracking ship she was, or as the wreck off Key West. Used by Q2468048_vandenberg.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings: a transport of the C4 type with her engines aft, turned in the 1960s into a ship that followed missiles, with great dishes on her decks. Sunk in 2009 as a reef: upright, square openings cut in her sides
and decks, one of the dishes fallen. The size and the place of the dishes, the openings, the lesser fittings and everything inside are approximate.
"""
import math

import numpy as np

from hullkit import bar
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep
from merchantkit import Merchant, palette, keep
from wreckkit import refine
from yardkit import lattice

L, B, MD, WL = 159.4, 21.8, 13.3, 7.6; w_ = (0.86, 0.87, 0.86)
NEW, OLD = palette(w_, w_, w_, low=(0.42, 0.13, 0.1), deck=(0.36, 0.4, 0.4), buff=w_, grey=(0.6, 0.62, 0.62), tone=(0.55, 0.51, 0.42), blue=(0.12, 0.22, 0.42), gold=(0.85, 0.66, 0.2)); A = [MD + 0.1, MD + 2.8, MD + 5.5, MD + 8.2, MD + 10.9, MD + 13.5]; F_ = (0.6, 0.6, 1.55, 2.3)
OPEN = [(d, y, 1.3, 1.15, s) for s in (-1, 1) for d, y in ((30.0, 11.4), (46.0, 8.6), (62.0, 11.4), (78.0, 8.6), (94.0, 11.4), (110.0, 8.6), (134.0, 11.4))]
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 5.0 * np.clip(1 - np.asarray(y, float) / 17.0, 0, 1) ** 1.2, rise=(0.85, 0.98, 8.6), sheer=(2.4, 0.6), ent=(50, 34), entp=(1.05, 0.74), enty=(2.0, 15.0), run=(0.66, 2.2, 0.22, 0.6), runy=(4.4, 12.0), bilge=(3.0, 1.4), full=(1.8, 7.0), end=8.0, rows=[0, 1.7, 3.5, 5.3, 7.1, 8.9, 10.9, 13.3, 15.2, 16.8], plate=8.0).plan(
    bulwark=[(0, 14.0, 1.05)], hatch=[(20.0, 26.0, 2.6), (32.0, 38.0, 2.8)], casing=[(116.0, 124.0, 2.6, 2.0, A[2])], boot=(0.5, "black"),
    tiers=[dict(a=42.0, b=134.0, x=9.4, y0=A[0], y1=A[1], ex=10.8, e=136.0, doors=(52.0, 74.0, 98.0, 122.0), win=F_, bdoors=(-3, 3), bulge=1.0, rooms="cabins", corridor=3.6, foot=0.4), dict(a=46.0, b=70.0, x=8.4, y0=A[1], y1=A[2], ex=9.8, doors=(62.0,), win=F_, bdoors=(-2, 2), bulge=0.8, rooms="cabins", corridor=3.4), dict(a=108.0, b=130.0, x=7.4, y0=A[1], y1=A[2], ex=9.2, doors=(114.0,), win=F_, bdoors=(-2, 2), rooms="mess"),
           dict(a=47.0, b=66.0, x=7.8, y0=A[2], y1=A[3], ex=9.0, doors=(60.0,), win=F_, bdoors=(0.0,), bulge=0.8, rooms="cabins", corridor=3.2), dict(a=48.0, b=61.0, x=7.2, y0=A[3], y1=A[4], ex=9.6, doors=(57.0,), win=F_, fwin=(1.0, 0.9, 1.45, 1.35), bdoors=(0.0,), bulge=0.8, rooms="bridge")],
    funnels=[(120.0, A[2], 2.7, 3.9, 9.4, 0.8, ((6.2, 7.4, "blue"), (7.4, 7.9, "gold")), 9.0)], masts=[dict(d=29.0, h=17.0, r=0.42, tree=(9.0, 2.2), old=15.0, house=(2.2, 2.2, 2.0), reach=7.5), dict(d=57.0, y=A[4], h=13.0, r=0.44, rake=0.8, tree=(8.0, 3.0), old=9.0, shrouds=False), dict(d=142.0, h=15.0, r=0.36, tree=(9.0, 2.0), old=12.0)],
    boats=[(84.0, 9.6, A[1]), (94.0, 9.6, A[1])], boat_s=0.95, bitts=[(8.0, None), (18.0, None), (138.0, None), (152.0, None)], capstans=[(12.4, 1.8), (150.0, 2.0)], windlass=10.0, winches=[(30.6, 3.0)], cowls=[(40.0, 4.4, None, 0.8), (112.0, 3.6, A[2], 0.9)], anchor=(8.4, 12.0), screws=[(L - 9.0, 0, 3.7, 3.1, 4)], rudder=(L - 4.6, 0.9, 7.6, 3.6),
    ports=[(10, 150, lambda d: float(Y.deck_at(d)) - 1.5, 2.8), (16, 146, lambda d: float(Y.deck_at(d)) - 4.3, 2.8)], binnacle=(50.0, A[4]), open=OPEN, wounds=[(140.0, -3.0, 1.2)], deck_rot=0.05, house_rot=0.05, cell=3.4,
    er=[dict(a=104.0, b=128.0, y=1.5, gal=[(4.8, 6.0), (7.6, 6.2)], walk=2.0, kit=[("turbine", 0.0, 121.5, 5.6, 4.6, 8.0), ("boiler", -3.9, 110.0, 4.6, 6.0, 5.4), ("boiler", 3.9, 110.0, 4.6, 6.0, 5.4)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.5, first=8, cell=5.0, decks=[(lambda d: 10.5 + 0.8 * (float(Y.deck_at(d)) - MD), 8, 152), (lambda d: 7.7 + 0.6 * (float(Y.deck_at(d)) - MD), 10, 103), (lambda d: 7.7, 129, 148), (4.6, 14, 102)], holes=[(20.0, 26.0, 2.6), (32.0, 38.0, 2.8), (116.0, 124.0, 2.6)], bulks=[(d, 1.0, lambda d: float(Y.deck_at(d)), h) for d, h in ((12.0, [10.6]), (29.0, [10.6, 7.8]), (41.4, [10.5, 7.7]), (62.0, [10.5, 7.7]), (83.0, [10.5, 7.7, 1.5]), (103.6, [10.5, 1.5]), (128.6, [10.5, 1.5]), (146.0, [10.5]))],
              cabins=[(43, 61, 3.8, lambda d: 10.5), (63, 82, 3.8, lambda d: 10.5), (129.4, 145, 3.6, lambda d: 10.5), (43, 61, 3.8, lambda d: 7.7)], mess=[(63, 82, 7.7, 1.0, 7.4), (84, 102, 10.5, 1.0, 8.4)], shafts=[(126, L - 11, 0.0, 3.8)], slim=0.012, web=0))
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def dish(R, up, yaw, bare=False):
    """A tracking dish on its pedestal: the bowl on its ribs, the horn on three legs; bare: some of the plates gone."""
    s, g = C["sup"], C["grey"]; f = lambda q: 0.27 * q * q / R; rr = np.linspace(0.12 * R, R, 7); n = 32; v = [(q * math.cos(t), q * math.sin(t), f(q)) for q in rr for t in np.linspace(0, 2 * math.pi, n + 1)[:-1]]
    F = np.array([t for i in range(6) for j in range(n) for a, b in [(i * n + j, i * n + (j + 1) % n)] for t in ((a, b + n, b), (a, a + n, b + n))]); keep_ = np.ones(len(F), bool)
    if bare: c = np.array(v)[F].mean(1); keep_ = fbm(c, 0.5, 61, 3) < 0.6
    m = Mesh(v, F[keep_], s); P = [m, Mesh(m.v - [0, 0, 0.05], m.f[:, ::-1], s)] + [tube([(q * math.cos(t), q * math.sin(t), f(q) - 0.12) for q in rr], 0.07, g, seg=4) for t in np.linspace(0, 2 * math.pi, 13)[:-1]] + [tube([(q * math.cos(t), q * math.sin(t), f(q) - 0.14) for t in np.linspace(0, 2 * math.pi, 25)], 0.07, g, seg=4) for q in (R * 0.55, R)]
    P += [tube([(0.75 * R * math.cos(t), 0.75 * R * math.sin(t), f(0.75 * R)), (0, 0, 0.85 * R)], 0.07, g, seg=5) for t in (0.5, 2.6, 4.7)] + [lathe([(0.3, 0), (0.24, 0.6), (0, 0.65)], g, seg=10, axis="z").T(0, 0, 0.8 * R), lathe([(0, -1.0), (0.9, -0.9), (1.0, -0.1), (0.13 * R, 0.02)], g, seg=16, axis="z")]
    h = 0.62 * R + 0.6; b = keep(P).R(-up, 0, 0).T(0, h, 0.9); ped = [lathe([(1.7, 0), (1.7, 0.25), (1.15, 0.5), (1.0, h - 1.4), (1.3, h - 1.2), (1.3, h - 0.8)], s, seg=18), Y.F(box(0.4, 1.9, 1.5, g)).T(-1.2, h - 1.0, 0), Y.F(box(0.4, 1.9, 1.5, g)).T(1.2, h - 1.0, 0), box(2.4, 0.5, 0.5, g).T(0, h - 0.3, 0)]
    return keep(ped + [b]).R(0, yaw, 0)


def extra(T, r):
    new = Y.NEW; P = [dish(4.8, 0.9 if new else 0.55, 0.5).T(0, A[1] - 0.04, zd(77.5)), *([dish(4.8, 1.0, -0.6).T(0, A[1] - 0.04, zd(101.0))] if new else []), dish(2.0, 0.7, 0.3).T(0, A[2] - 0.04, zd(128.0) + 0.0), lathe([(1.5, 0), (1.5, 0.8), (1.9, 1.2), (2.0, 2.0), (1.6, 3.1), (0.8, 3.7), (0, 3.9)], C["sup"], seg=20).T(0, A[3] - 0.04, zd(63.6))]
    if not new: P.append(keep([lathe([(1.7, 0), (1.7, 0.25), (1.15, 0.5), (1.0, 2.0)], C["sup"], seg=18)]).T(0, A[1] - 0.04, zd(101.0))); m = dish(4.8, 0.0, 0.0, True); m = Mesh(m.v, m.f, m.c); m.R(1.35, 0, 0).R(0, 0.7, 0.12); m.v[:, 1] -= np.percentile(m.v[:, 1], 6); P.append(m.T(2.0, A[1] + 0.1, zd(98.0)))
    for d in (90.0,): P += [Y.F(box(5.0, 2.4, 6.0, C["sup"]), 1.8).T(0, A[1] - 0.04, zd(d))]
    for s in (-1, 1): P += [box(2.6, 0.12, 2.6, C["deck"]).T(s * 8.6, A[4] - 2.62, zd(50.4)), box(2.6, 1.05, 0.08, C["sup"]).T(s * 8.6, A[4] - 2.56, zd(49.2))] + lattice((s * 3.2, A[3], zd(59.0)), (s * 3.2, A[3] + (9.0 if new else 6.0), zd(59.0)), 0.5, 0.3, (1, 0, 0), C["grey"], n=7, r=0.05)
    if new: P += [m for s in (-1, 1) for m in Y.name("GENERAL HOYT S VANDENBERG", 13.0, lambda d: md(d) - 1.1, 0.7, s, C["black"], 0.08)]
    else: P += [Y.F(box(0.5, 0.5, 2.0, C["iron"])).T(3.0, md(30.0), zd(39.6))]
    return P


Y.extra = extra
def litter(r, S): return Y.scraps(r, 14, 40, 140, (15, 4), 2310, 0.25, (0.8, 2.6), ("sup", "deck"), 0.5) + Y.scraps(r, 12, 30, 140, (-15, 4), 2340, 0.25, (0.8, 2.6), ("sup", "deck"), 0.5)
def wreck(): S, T = Y.sink(np.random.default_rng(2009), [dict(roll=2.0, sink=1.8)], extra=litter); return S, [], T
def sail(K): return Y.sail(K)
