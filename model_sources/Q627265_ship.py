"""
The Rainbow Warrior: whole as in July 1985, or as the wreck off the Cavalli Islands. Used by Q627265_rainbow_warrior.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After photographs of the ship, not drawings: a side trawler of 1955 with her raised bow, white houses, two masts rigged as a ketch in 1985, the green hull with the rainbow and the dove.
The wreck after divers' accounts: upright, a little over to starboard, masts and propeller taken ashore. Hatches, holes, damage and rooms are a reconstruction.
"""
import math

import numpy as np

from hullkit import corrode
from meshkit import Mesh, box, cyl, lathe, tube, fbm
from merchantkit import Merchant, palette, keep
from yardkit import Things

L, B, MD, WL = 40.2, 8.4, 5.2, 3.7
NEW, OLD = palette((0.05, 0.27, 0.16), (0.88, 0.88, 0.85), (0.05, 0.27, 0.16), low=(0.33, 0.1, 0.08), buff=(0.8, 0.8, 0.76), deck=(0.34, 0.4, 0.36), tone=(0.47, 0.45, 0.38), red=(0.75, 0.1, 0.09), orange=(0.9, 0.42, 0.07), yellow=(0.92, 0.78, 0.12), green=(0.12, 0.55, 0.2), blue=(0.1, 0.25, 0.65), violet=(0.36, 0.14, 0.5), sail=(0.87, 0.85, 0.77))
h1 = MD + 2.35; h2 = h1 + 2.25
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 2.6 * np.clip(1 - np.asarray(y, float) / 8.6, 0, 1) ** 1.1, rise=(0.84, 0.985, 2.6), sheer=(1.5, 0.7), ent=(15, 9), entp=(1.05, 0.66), enty=(1.2, 6.2), run=(0.6, 2.0, 0.2, 0.55), runy=(1.8, 4.4), bilge=(3.0, 1.1), full=(1.5, 3.4), end=4.0,
             rows=[0, 0.9, 1.8, 2.7, 3.6, 4.5, 5.4, 6.4, 7.6, 9.4], plate=4.6).plan(
    raised=[(0, 8.2, 2.0)], bulwark=[(0, 7.9, 0.85), (8.4, L, 0.9)], boot=(0.3, "white"), hatch=[(10.0, 12.6, 1.15)], coaming=0.8,
    casing=[(24.0, 28.6, 1.2, MD, h1)],
    tiers=[dict(a=14.6, b=34.0, x=2.75, y0=MD, y1=h1, ex=3.0, doors=((18.0, 1), (22.6, -1), (31.0, 1)), win=(0.42, 0.42, 1.5, 1.7), round=True, bdoors=(0.0,), rooms="cabins", corridor=0.6),
           dict(a=15.4, b=23.6, x=2.45, y0=h1, y1=h2, ex=3.0, doors=((21.8, 1), (21.8, -1)), win=(0.7, 0.75, 1.45, 1.15), fwin=(0.7, 0.75, 1.45, 0.92), bdoors=(), bulge=0.7, rooms="bridge")],
    funnels=[(27.2, h1, 0.85, 1.25, 3.4, 0.25, ((2.7, 3.4, "black"),), 2.8)],
    masts=[dict(d=11.4, h=19.0, r=0.2, rake=0.5, tree=(12.0, 1.3), old=0, dir=()), dict(d=30.6, y=h1, h=14.0, r=0.17, rake=0.4, tree=(9.0, 1.0), old=0)],
    boats=[(28.6, 3.2, h1)], boat_s=0.55, bitts=[(4.0, 1.9), (13.4, None), (36.6, 2.0)], capstans=[(37.4, 0.0)], windlass=5.2, windlass_s=0.6, winches=[(9.4, 1.2)], cowls=[(21.0, 1.7, h2, 0.6), (25.4, 2.0, h1, 0.6)], anchor=(3.4, 5.6), anchor_s=0.6,
    screws=[(L - 3.0, 0, 1.75, 1.3, 4)], screw_sides=(), rudder=(L - 1.75, 0.4, 3.7, 1.35), ports=[(9.5, 19.5, lambda d: float(Y.deck_at(d)) - 0.95, 1.9), (30, 37, lambda d: float(Y.deck_at(d)) - 0.95, 1.9)], port_s=0.7, skylights=[(32.4, 0.0, h1, 0.6)], binnacle=(18.0, h2),
    open=[(25.6, 1.9, 1.3, 1.0, -1), (35.8, 2.5, 0.8, 0.7, -1), (15.6, 4.0, 1.1, 0.7, 1), (31.8, 3.9, 0.9, 0.65, 1)], rag=0.35, wounds=[(35.4, 0.8, 0.8)], cell=2.2,
    er=[dict(a=20.0, b=30.0, y=0.8, gal=[(3.1, 1.5)], walk=1.2, kit=[("diesel", -1.05, 22.6, 6, 1.9, 4.2, 0.85), ("diesel", 1.05, 22.6, 6, 1.9, 4.2, 0.85)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=0.75, first=3, decks=[(2.75, 3.6, 19.6), (2.75, 30.6, 37.6)], bulks=[(d, 0.4, lambda d: float(Y.deck_at(d)), [2.75, 0.7]) for d in (5.4, 13.6, 20.0, 30.4)], cabins=[(6.2, 13.2, 0.6, 2.75), (14.0, 19.8, 0.7, 2.75)], shafts=[(27.2, 37.0, 0.0, 1.7)], slim=0.01, web=0))
C, W, zd, md = Y.C, Y.W, Y.zd, Y.md


def extra(T, r):
    P = []; g = C["grey"]                                                             # the radar mast on the wheelhouse, its lamp, rafts
    P += [tube([(s * 0.8, h2, zd(20.6)), (0, h2 + (3.4 if Y.NEW else 1.6), zd(20.2))], 0.07, C["sup"], seg=5) for s in (-1, 1)] + [tube([(0, h2, zd(19.2)), (0, h2 + (3.4 if Y.NEW else 1.7), zd(20.2))], 0.07, C["sup"], seg=5)]
    if not Y.NEW: return P
    P += [box(1.9, 0.22, 0.2, C["white"]).R(0, 0.4, 0).T(0, h2 + 3.5, zd(20.2)), cyl(0.2, 0.2, 0.5, C["white"], seg=10).T(0, h2 + 3.6, zd(20.2))] + [cyl(0.3, 0.3, 1.0, C["white"], seg=12).R(math.pi / 2, 0, 0).T(s * 2.3, h1 + 0.4, zd(24.8)) for s in (-1, 1)]
    for s in (-1, 1):
        # the rainbow: it springs from the water line at the bow and runs aft, falling again
        for k, c in enumerate(("red", "orange", "yellow", "green", "blue", "violet")):
            n = 26; v = []; w = 0.17
            for u in np.linspace(0, 1, n):
                d = 4.6 + 12.4 * u; y = WL + 0.35 + (3.0 - 0.17 * k) * math.sin(math.pi * min(1, 0.12 + 0.88 * u)) ** 0.8 * (1 - 0.42 * u); y = min(y, md(d) + 0.75 - 0.17 * k)
                for q in (y - w, y): v.append((s * (float(Y.skin(d, q, s)) + 0.09), q, zd(d)))
            f = np.array([t for i in range(n - 1) for t in ((2 * i, 2 * i + 2, 2 * i + 1), (2 * i + 1, 2 * i + 2, 2 * i + 3))]); P.append(Mesh(v, f if s > 0 else f[:, ::-1], C[c]))
        P += Y.name("RAINBOW WARRIOR", 1.9 + 0.6, lambda d: md(d) + 1.75, 0.46, s, C["white"], 0.12, 0.22) + Y.name("GREENPEACE", 18.0, lambda d: md(d) - 0.55, 0.95, s, C["white"], 0.12, 0.22)
        dove = [(0, 0), (0.55, 0.12), (1.0, 0.05), (1.5, -0.12), (1.1, 0.25), (1.35, 0.8), (0.75, 0.42), (0.25, 0.3), (0.05, 0.18), (-0.18, 0.12)]; v = [(s * (float(Y.skin(3.9 + a, md(4.6) + 0.35 + b, s)) + 0.1), md(4.6) + 0.35 + b, zd(3.9 + a)) for a, b in dove]; f = np.array([(6, i, (i + 1) % len(dove)) for i in range(len(dove)) if 6 not in (i, (i + 1) % len(dove))]); m = Mesh(v, f, C["white"]); P += [m, Mesh(m.v, m.f[:, ::-1], m.c)]
    P += [tube([(0, md(1) + 3.2, zd(0.9)), (0, md(11.4) + 18.0, zd(11.7))], 0.02, C["black"], seg=3), tube([(0, md(11.4) + 18.8, zd(11.8)), (0, h1 + 13.8, zd(31.0))], 0.02, C["black"], seg=3), tube([(0, h1 + 13.8, zd(31.0)), (0, md(L) + 1.0, zd(L - 0.5))], 0.02, C["black"], seg=3)]
    P += [Y.boom((0, md(11.4) + 3.4, zd(11.7)), (0, h2 + 3.9, zd(21.0)), 0.1), lathe([(0, 0), (0.17, 0.05), (0.2, 4.6), (0, 4.7)], C["sail"], seg=9, axis="z").R(0, 0, 0).T(0, 0, 0).R(-0.0, 0, 0).T(0, h1 + 2.35, zd(35.6))] + [Y.boom((0, h1 + 2.1, zd(30.9)), (0, h1 + 2.2, zd(36.4)), 0.09)]
    return P


Y.extra = extra


def litter(r, S):
    P = Y.scraps(r, 9, 8, 36, (-7.5, 2.0), 610, 0.25, (0.6, 1.8), ("sup", "hull", "deck"), 0.6) + Y.scraps(r, 5, 6, 34, (7.5, 2.0), 640, 0.25, (0.5, 1.6), ("hull", "grey"), 0.6)
    t = np.linspace(0, 1, 18); P.append(tube([(-3 - 12 * u + 0.8 * math.sin(7 * u), 0.14, zd(3 - 9 * u) + 0.7 * math.cos(6 * u)) for u in t], 0.07, C["black"], seg=5)); return P


def wreck():
    S, T = Y.sink(np.random.default_rng(1987), [dict(roll=-9, trim=0.012, sink=0.75)], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
