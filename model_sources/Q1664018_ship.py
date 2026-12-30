"""
The RMS Rhone: whole and under sail as in 1867, or as the wreck off Salt Island. Used by Q1664018_rms_rhone.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and engravings of the mail steamers of her time, not drawings: an iron hull with a clipper bow, two masts with square sails, one funnel, a compound engine and a bronze
screw. The wreck after divers' accounts: the bow whole on her starboard side at 24 m, open at its after end, the foremast with its top beside it, a signal gun; the stern low and broken, with the
shaft, the engine and its gearing, the screw under the rudder; boilers between. Everybody's things are left out: about 123 people died. The gaps and the exact damage are a reconstruction.
The square sails are those of the Carnatic (Q1043906_ship.py), built three years earlier.
"""
import importlib.util
import math
from pathlib import Path

import numpy as np

from hullkit import corrode
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm
from merchantkit import Merchant, palette, keep, scotch
from wreckkit import refine
from yardkit import engine, screw, gun, both

L, B, MD, WL = 94.5, 12.2, 8.4, 5.5
NEW, OLD = palette((0.05, 0.05, 0.055), (0.86, 0.84, 0.77), (0.06, 0.06, 0.065), low=(0.38, 0.16, 0.11), deck=(0.56, 0.45, 0.31), buff=(0.66, 0.5, 0.3), tone=(0.5, 0.43, 0.35), gold=(0.78, 0.62, 0.25), sail=(0.87, 0.82, 0.7))
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 2, 4, 6, 8, 10, 12], [8.6, 6.8, 5.6, 4.4, 2.8, 0.8, 0.0]), rise=(0.86, 0.985, 6.4), sheer=(1.7, 0.9), ent=(38, 26), entp=(1.2, 0.8), enty=(2.0, 10.5), run=(0.6, 2.1, 0.36, 0.46), runy=(4.0, 8.8), bilge=(5.6, 1.9), full=(1.5, 3.0), end=5.0,
             rows=[0, 1.3, 2.6, 3.9, 5.2, 6.5, 7.8, 9.0, 10.2, 11.6], plate=5.0).plan(
    bulwark=[(0, L, 1.05)], hatch=[(13.6, 17.6, 1.6), (24.0, 28.0, 1.7), (66.0, 70.0, 1.6)], coaming=0.7,
    tiers=[dict(a=33.0, b=45.0, x=2.3, y0=MD, y1=MD + 2.25, doors=((36.0, 1), (42.0, -1)), win=(0.5, 0.6, 1.4, 1.7), rooms=None, rail=False, aft_rail=False, gone=True),
           dict(a=51.0, b=62.0, x=2.5, y0=MD, y1=MD + 2.25, doors=((54.0, 1), (59.0, -1)), win=(0.5, 0.6, 1.4, 1.7), rooms=None, rail=False, aft_rail=False, gone=True), dict(a=75.0, b=86.0, x=2.9, y0=MD + 0.2, y1=MD + 2.3, doors=((78.0, 1), (78.0, -1)), win=(0.6, 0.7, 1.35, 1.5), rooms=None, gone=True)],
    funnels=[(48.0, MD, 1.05, 1.2, 10.6, 0.9, (), 0.0)], boats=[(39.0, 5.6, MD + 0.6), (56.4, 5.6, MD + 0.6), (72.4, 5.3, MD + 0.6)], boat_s=0.85, bitts=[(10.6, None), (31.0, None), (64.0, None), (89.0, None)], windlass=8.6, windlass_s=0.75, capstans=[(88.6, 0.0)], cowls=[(46.4, 2.6, None, 0.9), (49.8, 2.6, None, 0.9)],
    screws=[(82.6, 0, 2.8, 2.3, 4)], rudder=(87.0, 0.4, 7.4, 2.4), ports=[(16, 88, lambda d: float(Y.deck_at(d)) - 1.3, 2.4)], port_s=0.85, binnacle=(87.2, MD + 0.6), skylights=[(80.6, 0.0, MD + 2.3, 1.0), (31.2, 0.0, None, 0.8)], rot=0.2, deck_rot=0.5, cell=2.4,
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=0.9, first=4, cell=2.6, decks=[(lambda d: 5.7 + 0.75 * (float(Y.deck_at(d)) - MD), 4.6, 39)], bulks=[(17.9, 0.5, lambda d: 5.7, [0.9]), (30.0, 0.5, lambda d: float(Y.deck_at(d)), [5.7, 0.9])], holes=[(13.6, 17.6, 1.6), (24.0, 28.0, 1.7)], slim=0.0, web=22))
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist
FM, MM = 27.0 + 3.0, 67.0 + 5.4
sp = importlib.util.spec_from_file_location("carnatic_rig", Path(__file__).with_name("Q1043906_ship.py")); RIG = importlib.util.module_from_spec(sp); sp.loader.exec_module(RIG); RIG.C, RIG.Y, RIG.W, RIG.zd, RIG.md = C, Y, W, zd, md


def extra(T, r):
    y = md(0.5); k = C["black"]; P = [Y.F(lathe([(0.52, -0.35), (0.62, -0.35), (0.62, 0.35), (0.52, 0.35), (0.52, -0.35)], k, seg=16, axis="z")).R(-0.28, 0, 0).T(0, y + 0.75, zd(0.55)), tube([(0, 6.0, zd(4.4)), (0, 7.6, zd(2.1)), (0, 9.2, zd(0.0)), (0, 10.1, zd(-0.7))], 0.13, k, seg=7)]
    P += [Y.F(box(0.24, 0.26, 1.7, C["wood"])).R(0, s * 1.15, 0).T(s * (W(5.5, md(5)) + 0.35), md(5.5) + 0.75, zd(5.5)) for s in (-1, 1)]
    for s in (-1, 1): P.append(tube([(s * (W(d, md(d) + 1.0) - 0.02), md(d) + 1.07, zd(d)) for d in np.linspace(0.6, L - 1.0, 40)], 0.11, C["wood"], seg=5)) if Y.NEW else None
    if Y.NEW: P += [tube([(s * (W(d, md(d) - 0.25) + 0.05), md(d) - 0.25, zd(d)) for d in np.linspace(2.5, L - 1.0, 40)], 0.05, C["gold"], seg=4) for s in (-1, 1)] + [lathe([(0.62, -0.05), (0.72, 0), (0.62, 0.05)], C["wood"], seg=18, axis="z").T(0, md(88) + 0.95, zd(90.4)), box(0.2, 1.0, 0.2, C["wood"]).T(0, md(88), zd(90.6))]
    return P


def inner(T, r):
    """The shaft in its bearings, the thrust, what is left of the tunnel; planks fallen to the low side of the bow."""
    P = [cyl(0.2, 0.2, 24.5, C["grey"], seg=10).R(math.pi / 2, 0, 0).T(0, 2.8, zd(69.6))] + [Y.F(box(0.9, 1.75, 0.6, C["black"])).T(0, 1.0, zd(d)) for d in (60.0, 65.0, 70.0, 75.0)]
    for _ in range(26): d = r.uniform(5, 36); q = r.uniform(1.6, 7.6); P.append(refine(box(r.uniform(0.15, 0.5), 0.06, r.uniform(1.0, 3.0), (C["wood"], C["wood"], C["grey"])[r.integers(3)]), 1.4).R(r.normal(0, 0.06), r.uniform(-0.6, 0.6), 0).R(0, 0, math.pi / 2).T(-(W(d, q) - r.uniform(0.35, 0.8)), q, zd(d)))
    for a in np.arange(5.6, 37, 1.86):                                                             # pillars between the decks
        if not any(h[0] < a < h[1] for h in Y.g("hatch")): u = 5.7 + 0.75 * (md(a) - MD); P += [Y.F(cyl(0.06, 0.06, u - 0.95, C["black"], seg=6), 1.6).T(0.2, 0.92, zd(a)), Y.F(cyl(0.05, 0.05, md(a) - u - 0.03, C["black"], seg=6), 1.6).T(0.2, u, zd(a))] if W(a, 1.2) > 0.6 else []
    return P


Y.extra, Y.inner = extra, inner
low = lambda p, s: p[:, 1] - 2.7 - 2.2 * (fbm(p, 0.13, 61, 3) - 0.45) * 2 - 3.6 * np.clip((dist(p) - 79) / 9, 0, 1) - 1.3 * (s > 0)        # what stands of the sides aft
bow_cut = lambda p, s: 1.0 - np.hypot((dist(p) - (22.0 if s > 0 else 60)) / 2.6, (p[:, 1] - 4.6) / 1.5) + 1.2 * (fbm(p, 0.4, 62, 3) - 0.5)


def heap(r, S):
    P = []; k, g = C["black"], C["grey"]
    P.append(engine([1.25, 0.95], 5.4, C, 6.2, 2.7).R(0, 0, -0.5).T(-1.6, -0.35, zd(59.5)))                                                       # the compound engine, leaning
    P.append(Y.F(lathe([(0.5, -0.5), (1.75, -0.45), (1.8, 0.45), (0.5, 0.5)], g, seg=30, axis="z"), 1.0).R(0, 0.12, 0).T(1.4, 1.35, zd(65.0)))    # its great wheel
    P += [m for i in range(26) for a in [2 * math.pi * i / 26] for m in [box(0.16, 0.16, 0.86, g).R(0, 0, 0).T(1.85 * math.sin(a), 1.85 * math.cos(a) - 0.08, 0).R(0, 0.12, 0).T(1.4, 1.35, zd(65.0))]]
    for d, x, a, t in ((46.5, -5.2, 0.5, 0.25), (52.6, 6.0, -0.7, -0.3), (50.2, -10.6, 1.4, 0.1)): P.append(corrode(scotch(C, 1.7, 3.0), 0.05, 900 + int(d), cell=1.6, fine=0.9).R(t, 0, t * 0.7).R(0, a, 0).T(x, -0.75, zd(d)))
    # the foremast on the sand with its top, the bowsprit, the signal gun, the wrenches of the engine room
    at = lambda t: np.array([-7.0 - 21.0 * t, 0.45 + 0.1 * math.sin(6 * t), zd(27.0) - 5.0 * t]); P.append(Y._pole([at(t) for t in np.linspace(0, 1, 12)], np.linspace(0.4, 0.2, 12), C["buff"], 11)); c = at(0.62); P += [Y.F(cyl(1.0, 0.75, 0.9, k, seg=14, caps=False), 0.8).R(0, 0, 1.4).T(*c), Y.boom(c + [-2.5, 0.1, 5.5], c + [-3.2, 0.1, -5.0], 0.15)]
    P.append(lathe([(0, -0.62), (0.1, -0.6), (0.14, -0.5), (0.15, 0.0), (0.105, 0.05), (0.09, 0.72), (0.12, 0.76), (0.12, 0.84), (0.05, 0.84), (0.045, 0.4), (0, 0.4)], C["brass"], seg=14, axis="z").R(0.05, 0.9, 0).T(-7.4, 0.32, zd(11.5)))
    for i in range(6): P.append(keep([box(0.12, 0.07, 1.1 + 0.25 * i, g), lathe([(0.12, -0.05), (0.28, -0.05), (0.28, 0.05), (0.12, 0.05), (0.12, -0.05)], g, seg=6).T(0, 0.035, 0.62 + 0.125 * i)]).R(0, r.normal(0.4, 0.1), 0).T(3.0 + 0.55 * i, 0.12, zd(43.0 + 0.2 * i)))
    P.append(keep(Y.funnel(L / 2, 0, 1.05, 1.2, 7.0, 0, rot=0.24, pipe=False)).R(0, 0, 1.5).R(0, 0.4, 0).T(12.5, 0.7, zd(47.0)))
    side = [m for m in __import__("yardkit").Yard.hull(Y, 38, 62, 0.42, 950, cell=2.0)][0]; side.v = np.c_[side.v[:, 1] * 0.96 - 0.5, 0.35 + 0.3 * np.abs(np.abs(side.v[:, 0]) - B / 2) + 1.2 * np.clip(fbm(side.v, 0.12, 951, 3) - 0.38, 0, 1), side.v[:, 2]]; P.append(side)
    return P + Y.scraps(r, 30, 38, 64, (-1, 5.5), 960, 0.4, (1.0, 3.4), ("hull", "low", "grey"), 1.6) + Y.scraps(r, 16, 62, 94, (-7.5, 2.0), 1000, 0.3, (0.8, 2.6), ("hull", "low"), 1.0) + Y.scraps(r, 12, 62, 94, (7.5, 2.0), 1020, 0.3, (0.8, 2.6), ("hull", "deck"), 1.0) + Y.stow(r, 0, "bottles", 42, 90, 0.05, 40, 1.2)


def wreck():
    aft = lambda p: p[:, 1] > np.where(dist(p) > 79, 5.2, 3.3) + 1.6 * (fbm(p, 0.2, 63, 2) - 0.5)
    S, T = Y.sink(np.random.default_rng(1867), [dict(a=0, b=38, lie=-2, roll=-78, yaw=8, sink=0.7, cut=bow_cut, ends=[(38, 1)], to=(3.0, 6.0), name="fore_section"), dict(a=61, b=L, roll=5, yaw=-6, sink=0.5, cut=low, gone=aft, gone_up=lambda p: (p[:, 1] > 4.4 + 2.9 * np.clip((dist(p) - 79) / 9, 0, 1)) & ~((np.abs(p[:, 0]) < 0.6) & (dist(p) > 91.5)), ends=[(61, -1)], to=(0.0, -4.0), name="aft_section")], extra=heap)
    aftT = T[1]                                                                                     # nothing stands on a deck that is gone
    for q in list(aftT.I): aftT.I[q] = [e for e in aftT.I[q] if e[1] < 2.2]; aftT.I[q] or aftT.I.pop(q)
    return S, [], T


def sail(K):
    ship, fit = Y.sail(K); r = np.random.default_rng(1865); V, R, P = [], [], [ship]; k = C["black"]; tiers = [((2.8, 8.2), (13.4, 7.8)), ((14.2, 7.4), (23.6, 5.6)), ((24.2, 5.3), (30.8, 3.6))]
    for d, rake in ((FM, 2.6), (MM, 3.2)): p, v, q = RIG.sails(d, rake, tiers, r); P += p; V += v; R += q
    tip = np.array([0, md(0) + 4.2, zd(-12.0)]); foot = np.array([0, md(3) + 0.4, zd(5.0)]); P.append(Y._pole([foot + (tip - foot) * t for t in np.linspace(0, 1, 8)], np.linspace(0.34, 0.1, 8), C["buff"], 10)); top = np.array([0, md(FM) + 25.0, zd(FM) - 2.0]); mid = np.array([0, md(FM) + 14.8, zd(FM) - 1.0])
    for a, t in ((1.0, top), (0.62, mid + [0, 5, 0]), (0.3, mid)):
        f = foot + (tip - foot) * a; R.append(tube([f, t], 0.028, k, seg=3))
        if a > 0.5: lo = f + (t - f) * 0.06; hi = f + (t - f) * 0.74; cl = np.array([-1.6, md(18) + 2.4, zd(FM - (16.0 if a > 0.9 else 10.0))]); U = [(i / 6, j / 6) for i in range(7) for j in range(7)]; v = [(lo * (1 - i) + hi * i) * (1 - j * (1 - i)) + cl * j * (1 - i) - np.array([1.1 * math.sin(math.pi * i) * math.sin(math.pi * j), 0, 0]) for i, j in U]; V.append(both(Mesh(v, [t_ for i in range(6) for j in range(6) for q in [i * 7 + j] for t_ in ((q, q + 1, q + 7), (q + 1, q + 8, q + 7))], C["sail"])))
    R += [tube([tip, (0, 5.6, zd(4.0))], 0.03, k, seg=3), tube([(0, md(FM) + 32.5, zd(FM) - 2.3), (0, md(MM) + 25, zd(MM) - 2.0)], 0.022, k, seg=3), tube([(0, md(MM) + 14.8, zd(MM) - 1.5), (0, md(58) + 2.4, zd(58))], 0.028, k, seg=3)]
    return [("main", keep(P)), ("sails", merge(V), "rope"), ("rigging", merge(R), "rope")], fit
