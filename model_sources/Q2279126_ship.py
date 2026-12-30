"""
The Shinkoku Maru: whole as a fleet oiler, or as the wreck in Chuuk Lagoon. Used by Q2279126_shinkoku_maru.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions, her class page at combinedfleet.com and divers' accounts, not drawings: a gun on the forecastle, the bridge amidships, the engine room and funnel aft, tanks
between, a catwalk over them. The wreck stands upright; the torpedo opened the port side of the engine room. Masts, posts, pipes, rooms and the exact damage are a reconstruction.
"""
import math

import numpy as np

from meshkit import box, cyl, lathe, tube, fbm
from merchantkit import Merchant, palette
from wreckkit import refine
from yardkit import gun

L, B, MD, WL = 153.4, 19.8, 11.4, 8.6
NEW, OLD = palette((0.36, 0.38, 0.38), (0.44, 0.46, 0.46), (0.42, 0.44, 0.44), low=(0.34, 0.1, 0.08), deck=(0.31, 0.27, 0.23), buff=(0.4, 0.42, 0.42), tone=(0.54, 0.48, 0.4), black=(0.07, 0.07, 0.075))
R = 2.4; B0, B1, P0 = 57.0, 77.0, 113.0; U = MD + R; HB = [U, U + 2.45, U + 4.9, U + 7.3]; HP = [U + 0.15, U + 2.6, U + 5.0]
TANKS = [(d, s * x) for d in list(np.arange(20.5, 55, 7.4)) + list(np.arange(83, 111, 7.4)) for s in (-1, 1) for x in (3.4, 7.2)]
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 7.0 * np.clip(1 - np.asarray(y, float) / 15.5, 0, 1) ** 1.15, rise=(0.89, 0.985, 7.4), sheer=(1.7, 0.7), ent=(34, 21), entp=(1.05, 0.6), enty=(2.5, 13.0), run=(0.74, 2.2, 0.28, 0.52), runy=(4.8, 10.8), bilge=(4.6, 1.8), full=(1.9, 8.5), end=8.0,
             rows=[0, 1.4, 2.9, 4.4, 5.9, 7.4, 8.9, 10.4, 11.6, 13.9, 16.4], plate=7.0).plan(
    raised=[(0, 15.5, R), (B0, B1, R), (P0, L, R)], bulwark=[(0, 12.0, 0.95)], hatch=[(16.6, 19.4, 1.6)], coaming=0.8, casing=[(123.0, 135.0, 3.1, MD, HP[2])],
    tiers=[dict(a=58.4, b=74.6, x=7.6, y0=HB[0], y1=HB[1], ex=9.3, doors=(63.0, 71.4), bdoors=(-2.4, 2.4), rooms="cabins", win=(0.5, 0.55, 1.5, 2.1), foot=0.1),
           dict(a=59.0, b=72.0, x=6.4, y0=HB[1], y1=HB[2], ex=8.9, doors=(66.0,), bdoors=(0.0,), rooms="cabins", win=(0.5, 0.55, 1.5, 2.1)),
           dict(a=59.6, b=68.0, x=5.2, y0=HB[2], y1=HB[3], ex=8.6, e=69.4, doors=(66.4,), bdoors=(), win=(0.85, 0.85, 1.45, 1.35), fwin=(0.85, 0.85, 1.45, 1.05), bulge=1.0, rooms="bridge", cut=lambda p: p[:, 1] - HB[3] + 0.9 - 3.0 * np.clip(fbm(p, 0.25, 81, 3) - 0.40, 0, 1) * 1.6),
           dict(a=116.0, b=144.0, x=7.4, y0=HP[0], y1=HP[1], ex=8.9, doors=(121.0, 137.0, 142.0), bdoors=(-2.0, 2.0), rooms="cabins", corridor=4.0, win=(0.5, 0.55, 1.5, 2.1), foot=0.12),
           dict(a=118.0, b=138.0, x=5.8, y0=HP[1], y1=HP[2], ex=7.0, e=141.0, doors=(134.0,), bdoors=(0.0,), rooms="cabins", corridor=3.6, win=(0.5, 0.55, 1.5, 2.1))],
    funnels=[(127.4, HP[2], 2.3, 3.1, 8.4, 0.9, ((7.5, 8.4, "black"),), 5.6)],
    masts=[dict(d=18.4 - 0.0 + 1.6, h=21.0, r=0.42, rake=0.0, tree=(12.0, 2.0), old=17.0), dict(d=70.4, y=HB[2], h=13.0, r=0.28, tree=(8.0, 2.2), old=6.0, shrouds=False)],
    posts=[dict(d=38.6, x=4.6, h=11.5, reach=9.0, old=1.0), dict(d=96.0, x=4.6, h=11.5, reach=9.0, old=1.0)],
    boats=[(69.0, 8.6, HB[1]), (124.0, 7.6, HP[2]), (133.0, 7.6, HP[2])], bitts=[(5.6, 2.2), (17.2, None), (53.0, None), (81.0, None), (110.4, None), (147.4, 4.0)], capstans=[(146.6, 0.0)], windlass=8.6, cowls=[(120.0, 3.6, HP[2], 1.05), (136.4, 3.4, HP[2], 1.05), (75.6, 6.0, HB[0], 0.9)], anchor=(7.4, 11.0),
    screws=[(L - 8.0, 0, 3.1, 2.6, 4)], rudder=(L - 5.0, 0.6, 7.9, 2.9), ports=[(5, 15, lambda d: float(Y.deck_at(d)) + 1.3, 2.4), (58.6, 76.6, lambda d: float(Y.deck_at(d)) + 1.25, 2.2), (115, 147, lambda d: float(Y.deck_at(d)) + 1.25, 2.2), (116, 143, lambda d: float(Y.deck_at(d)) - 1.3, 2.6)], binnacle=(63.0, HB[3]), skylights=[(132.6, 0.0, HP[2] + 0.0, 1.0)],
    open=[(129.0, 4.4, 6.2, 3.4, 1), (12.0, 4.6, 2.2, 1.7, 1)], rag=2.0, wounds=[(88.6, -4.8, 2.6), (106.0, 5.6, 1.4), (30.6, 0.4, 1.3)],
    er=[dict(a=117.6, b=139.0, y=1.4, gal=[(4.5, 3.0), (7.4, 3.0), (9.6, 3.2)], walk=2.0, kit=[("diesel", 0.0, 121.4, 8, 7.6, 13.0, 3.0), ("diesel", -6.2, 120.0, 5, 2.4, 4.6, 1.2), ("diesel", 6.2, 120.0, 5, 2.4, 4.6, 1.2)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.4, first=6, decks=[(8.7, 5, 19.6), (8.7, 139.4, 148)], bulks=[(d, 0.8, lambda d: float(Y.deck_at(d)), h) for d, h in [(9.4, [8.7]), (20.0, [])] + [(d, []) for d in (30.6, 41.2, 51.8, 62.4, 73.0, 83.6, 94.2, 104.8)] + [(P0, []), (117.0, [1.4]), (139.4, [8.7, 1.4])]], longs=[(20.2, 112.8, 4.6, 1.3, MD - 0.05)], shafts=[(134.6, 146, 0.0, 3.1)], slim=0.013, web=0))
C, W, zd, md = Y.C, Y.W, Y.zd, Y.md


def extra(T, r):
    P = []; g, k = C["grey"], C["black"]; F = Y.F
    for i, (d, x) in enumerate(TANKS):                                                                 # the domes over the tanks, their lids, some open
        y = md(d); off = not Y.NEW and i % 3 == 0; P.append(lathe([(0.75, -0.05), (0.75, 0.62), (0.85, 0.62), (0.85, 0.7), (0.68, 0.7), (0.68, 0.1), (0, 0.1)] if off else [(0.75, -0.05), (0.75, 0.62), (0.85, 0.62), (0.85, 0.74), (0, 0.8)], g, seg=14).T(x, y, zd(d)))
        if off: P.append(cyl(0.82, 0.82, 0.08, g, seg=14).R(1.25, 0, 0).T(x, y + 0.75, zd(d) + 0.98))
    for x, q in ((-1.55, 0.17), (-1.15, 0.13), (1.4, 0.2)):                                            # the pipes, on their feet; valves
        for a, b in ((20.0, B0 - 0.1), (B1 + 0.1, P0 - 0.1)): ds = np.linspace(a, b, int((b - a) / 3)); P.append(tube([(x, md(d) + 0.55, zd(d)) for d in ds], q, g, seg=7)); P += [F(box(0.16, 0.5, 0.2, k)).T(x, md(d) - 0.03, zd(d)) for d in ds[1:-1:2]]
    for d in (27.6, 48.0, 90.6, 107.4): P += [tube([(-W(d, MD) + 0.5, md(d) + 0.75, zd(d)), (W(d, MD) - 0.5, md(d) + 0.75, zd(d))], 0.16, g, seg=7)] + [lathe([(0.34, -0.03), (0.38, 0), (0.34, 0.03)], C["low"], seg=12).T(x, md(d) + 1.35, zd(d)) for x in (-6.0, -2.4, 2.4, 6.0)] + [cyl(0.05, 0.05, 0.65, k, seg=5).T(x, md(d) + 0.75, zd(d)) for x in (-6.0, -2.4, 2.4, 6.0)] + [F(box(0.2, 0.72, 0.2, k)).T(x, md(d) - 0.03, zd(d)) for x in (-7.4, -4.4, 4.4, 7.4)]
    for a, b in ((15.5, B0), (B1, P0)):                                                                # the catwalk
        n = int((b - a) / 3.0); ds = np.linspace(a, b, n + 1)
        for i in range(n):
            d = (ds[i] + ds[i + 1]) / 2
            if not Y.NEW and r.random() < 0.3: continue
            P.append(Y.grating(1.1, ds[i + 1] - ds[i], C["iron"]).T(0, md(d) + R - 0.05, zd(d)))
        P += [tube([(s * 0.55, md(d) - 0.03, zd(d)), (s * 0.55, md(d) + R - 0.02, zd(d))], 0.06, g, seg=5) for s in (-1, 1) for d in ds] + [tube([(s * 0.55, md(d) + R - 0.08, zd(d)) for d in ds], 0.06, g, seg=5) for s in (-1, 1)] + [m for s in (-1, 1) for m in Y.rail([(s * 0.55, md(d) + R, zd(d)) for d in ds], 520 + s + int(a), 0.4)]
    y = md(4.0) + R; q = 6.6; P += [F(cyl(2.6, 2.6, 0.2, g, seg=20)).T(0, md(q) + R + 1.25, zd(q - 1.4)), F(cyl(1.0, 1.2, 1.3, g, seg=14)).T(0, md(q) + R - 0.03, zd(q - 1.4)), gun(C, 5.6, 0.16, 0.16).R(0, 0 if Y.NEW else 0.35, 0).T(0, md(q) + R + 1.45, zd(q - 1.4))] + [tube([(2.1 * math.sin(a), md(q) + R - 0.03, zd(q - 1.4) + 2.1 * math.cos(a)), (2.4 * math.sin(a), md(q) + R + 1.28, zd(q - 1.4) + 2.4 * math.cos(a))], 0.07, g, seg=5) for a in np.linspace(0, 6.28, 9)[:-1]]
    if Y.NEW: P += [tube([(0, md(20) + 20.6, zd(20.0)), (0, HB[2] + 12.6, zd(70.4))], 0.025, k, seg=3), tube([(0, HB[2] + 12.6, zd(70.4)), (0, HP[2] + 8.6, zd(126.6))], 0.025, k, seg=3)]
    return P


def inner(T, r):
    """The sick bay in the after house, with the table divers know; bathroom; galley."""
    y = HP[0]; P = [refine(box(0.65, 0.09, 1.95, C["grey"]), 1).T(-5.4, y + 0.82, zd(133.0)), box(0.3, 0.8, 0.6, C["grey"]).T(-5.4, y, zd(133.0)), box(0.62, 0.07, 0.5, C["grey"]).R(-0.4, 0, 0).T(-5.4, y + 0.93, zd(131.8))]
    P += [refine(box(1.0, 0.95, 3.2, C["black"]), 1.2).T(5.6, y - 0.02, zd(119.4))]; T.put("liner_bath", 140.4, 5.6, y + 0.03, math.pi / 2)
    return P


Y.extra, Y.inner = extra, inner


def litter(r, S):
    P = Y.scraps(r, 22, 116, 142, (14.5, 3.0), 660, 0.4, (1.0, 3.6), ("hull", "low", "deck"), 0.9) + Y.scraps(r, 12, 58, 96, (-14.5, 2.5), 700, 0.4, (0.9, 3.0), ("sup", "deck"), 0.6) + Y.scraps(r, 6, 6, 20, (12.5, 2.0), 730, 0.4, (0.9, 2.6), ("hull", "low"), 0.8)
    return P + [Y.boom((-11.6, 0.35, zd(92)), (-17.5, 0.4, zd(99)), 0.17)]


def wreck():
    S, T = Y.sink(np.random.default_rng(1944), [dict(roll=-3, trim=0.004, sink=1.6)], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
