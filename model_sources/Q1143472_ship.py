"""
The Mikhail Lermontov: whole as in 1986, or as the wreck of Port Gore. Used by Q1143472_mikhail_lermontov.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs of the five sisters, not drawings: a white motor liner with a long house in steps aft, the bridge well forward, one broad funnel aft of the middle with
the red band and the hammer and sickle, boats along both sides, a pool aft under a conservatory. The wreck after divers' accounts: whole, on her starboard side at some 36 m, her port side
12 m down, entered by the windows of the public rooms. The rooms (ballroom, bar, pool, cabins, bridge, engine room), the size of the hole and the decay are a reconstruction. A crewman died: nothing of anyone's is shown.
"""
import math

import numpy as np

from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep
from merchantkit import Merchant, palette, keep, lifeboat

L, B, MD, WL = 175.8, 23.6, 13.5, 7.8
NEW, OLD = palette((0.88, 0.88, 0.86), (0.9, 0.9, 0.88), (0.88, 0.88, 0.86), low=(0.45, 0.13, 0.1), deck=(0.42, 0.3, 0.22), buff=(0.86, 0.86, 0.83), tone=(0.53, 0.49, 0.41), red=(0.72, 0.08, 0.06), gold=(0.85, 0.66, 0.2), blue=(0.1, 0.25, 0.45), pool=(0.2, 0.55, 0.68))
A = [MD + 0.1, MD + 2.75, MD + 5.6, MD + 8.2, MD + 10.8]; F_ = (0.85, 0.85, 1.5, 1.75); G_ = (1.7, 1.45, 1.45, 2.1); FD = 111.0
holes = lambda p: 2.4 * (fbm(p * [1, 0.6, 1], 0.1, 121, 3) - 0.66) - 2.0 * (p[:, 1] < A[0] + 0.6)
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 10.0 * np.clip(1 - np.asarray(y, float) / 17.5, 0, 1) ** 1.25, rise=(0.89, 0.985, 8.0), sheer=(2.4, 0.5), ent=(58, 42), entp=(1.2, 0.8), enty=(2.0, 15.0), run=(0.64, 2.2, 0.25, 0.62), runy=(4.6, 12.0), bilge=(4.6, 1.9), full=(1.8, 7.0), end=8.0,
             rows=[0, 1.5, 3.1, 4.7, 6.3, 7.9, 9.5, 11.4, 13.5, 15.6, 17.6], plate=8.0).plan(
    bulwark=[(0, 26.0, 1.05)], boot=(0.45, "blue"), hatch=[(14.0, 20.6, 2.6), (25.0, 31.0, 2.9)], casing=[(105.0, 118.0, 3.0, 2.0, A[3])],
    tiers=[dict(a=36.0, b=158.0, x=10.9, y0=A[0], y1=A[1], ex=11.8, e=162.0, doors=(46.0, 76.0, 104.0, 134.0), win=F_, bdoors=(-3, 3), bulge=2.8, rooms="cabins", corridor=4.6, foot=0.3),
           dict(a=38.4, b=148.0, x=10.4, y0=A[1], y1=A[2], ex=11.7, e=152.0, doors=(50.0, 88.0, 124.0), win=G_, fwin=F_, bdoors=(-3, 3), bulge=2.6, rooms="saloon"),
           dict(a=41.0, b=138.0, x=8.4, y0=A[2], y1=A[3], ex=11.2, e=142.0, doors=(56.0, 90.0, 126.0), win=F_, bdoors=(-2, 2), bulge=2.2, rooms="cabins", corridor=3.6),
           dict(a=43.4, b=66.0, x=7.4, y0=A[3], y1=A[4], ex=8.4, doors=(60.0,), win=F_, fwin=(1.1, 0.95, 1.4, 1.3), bdoors=(0.0,), bulge=1.8, rooms="bridge")],
    funnels=[(FD, A[3], 3.4, 5.6, 9.6, 1.8, ((4.4, 7.6, "red"), (8.7, 9.6, "black")), 9.4)],
    masts=[dict(d=22.6, h=11.0, r=0.42, tree=(8.0, 2.2), old=10.0, house=(2.4, 2.2, 2.0), reach=8.0), dict(d=56.0, y=A[4], h=13.0, r=0.5, rake=2.0, tree=(7.0, 2.6), old=11.0, shrouds=False)],
    boats=[(d, 10.3, A[3]) for d in (72.0, 80.5, 89.0, 97.5, 106.0, 114.5, 123.0)], boat_s=1.05,
    bitts=[(8.4, None), (23.0, None), (165.0, None), (171.0, None)], capstans=[(11.6, 2.0), (168.0, 2.4)], windlass=9.4, windlass_s=1.1, cowls=[(34.0, 5.0, None, 0.9), (124.0, 3.8, A[3], 1.0)], anchor=(8.6, 13.4),
    screws=[(L - 11.0, 4.7, 3.6, 2.6, 4)], rudder=(L - 6.0, 0.8, 7.8, 3.6), ports=[(8, 168, lambda d: float(Y.deck_at(d)) - 1.4, 2.1), (14, 164, lambda d: float(Y.deck_at(d)) - 4.1, 2.1)], binnacle=(46.6, A[4]), skylights=[(130.0, 0.0, A[3], 1.3)],
    open=[(46.0, 4.0, 4.6, 0.55, 1), (57.0, 3.6, 2.2, 0.5, 1), (92.0, 10.6, 1.5, 1.3, 1)], rag=0.5, wounds=[(12, 2.0, 0.8), (154.0, 4.0, 2.2)], deck_rot=0.06, house_rot=0.06, cell=3.4,
    er=[dict(a=102.0, b=126.0, y=1.5, gal=[(4.8, 6.8), (7.8, 7.0)], walk=2.2, kit=[("diesel", x, 105.0, 7, 8.2, 14.0, 2.6) for x in (-4.2, 4.2)]), dict(a=84.0, b=101.0, y=1.5, gal=[(4.8, 6.4)], kit=[("diesel", x, 87.0, 6, 3.2, 7.0, 1.4) for x in (-4.6, 0.0, 4.6)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.5, first=8, cell=5.0, decks=[(lambda d: 10.7 + 0.8 * (float(Y.deck_at(d)) - MD), 9, 168), (lambda d: 7.9 + 0.6 * (float(Y.deck_at(d)) - MD), 11, 101), (lambda d: 7.9, 126.4, 164), (5.0, 14, 83)], holes=[(14.0, 20.6, 2.6), (25.0, 31.0, 2.9), (105.0, 118.0, 3.0)], bulks=[(d, 1.0, lambda d: float(Y.deck_at(d)), h) for d, h in ((12.4, [10.8]), (34.0, [10.8, 8.0]), (60.0, [10.8, 8.0]), (83.6, [10.8, 1.5]), (101.4, [10.8, 1.5]), (126.4, [10.8, 1.5]), (146.0, [10.8, 7.9]))],
              cabins=[(36, 59, 4.2, lambda d: 10.7), (62, 82, 5.0, lambda d: 10.7), (127, 145, 4.4, lambda d: 10.7), (36, 59, 4.2, lambda d: 7.9), (62, 82, 5.0, lambda d: 7.9)], mess=[(128, 145, 7.9, 1.2, 7.6)], shafts=[(124, L - 12, 4.7, 3.7), (124, L - 12, -4.7, 3.7)], slim=0.016, web=0))
Y.up_cut = holes
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def emblem(s, x, y, z, k):
    """The hammer and sickle on the red band of the funnel, on side s, k metres tall."""
    c = C["gold"]; p = lambda u, v: (x * s, y + v * k, z - u * k)
    A_ = [tube([p(0.42 * math.cos(a) - 0.02, 0.42 * math.sin(a) + 0.06) for a in np.linspace(-2.3, 1.55, 15)], 0.055 * k, c, seg=5), tube([p(-0.28, -0.24), p(-0.5, -0.46)], 0.06 * k, c, seg=5), tube([p(0.42, -0.42), p(-0.2, 0.2)], 0.05 * k, c, seg=5), tube([p(-0.36, 0.1), p(-0.1, 0.36)], 0.09 * k, c, seg=5)]
    return A_


def extra(T, r):
    P = []; c = C["tile"]; y = A[1]; d = 153.0                                                     # the pool aft, under its conservatory
    P += [Y.F(box(0.35, 1.0, 7.0, c)).T(s * 3.4, y - 0.04, zd(d + 1)) for s in (-1, 1)] + [Y.F(box(7.1, 1.0, 0.35, c)).T(0, y - 0.04, zd(d + 1 + e * 3.5)) for e in (-1, 1)] + [box(6.6, 0.1, 6.8, C["pool"]).T(0, y + (0.7 if Y.NEW else 0.0), zd(d + 1))]
    for q in np.arange(149.2, 160.4, 1.6): P.append(Y.F(tube([(5.4 * math.cos(a), y - 0.04 + 3.0 * math.sin(a), zd(q)) for a in np.linspace(0, math.pi, 10)], 0.08, C["sup"], seg=5), 1.4))
    for a in np.linspace(0.35, math.pi - 0.35, 5): P.append(Y.F(tube([(5.4 * math.cos(a), y - 0.04 + 3.0 * math.sin(a), zd(q)) for q in (149.2, 154.8, 160.4 - 0.0)], 0.06, C["sup"], seg=5), 1.6))
    for s in (-1, 1):
        P += emblem(s, 3.42, A[3] + 6.0, zd(FD + 1.1), 2.3) + [m for m in (box(3.2, 0.12, 2.6, C["deck"]).T(s * 9.4, A[4] - 2.62, zd(47.0)), box(3.2, 1.05, 0.08, C["sup"]).T(s * 9.4, A[4] - 2.56, zd(45.7)))]
        if Y.NEW: P += Y.name("MIKHAIL LERMONTOV", 11.5, lambda d: md(d) - 0.1, 0.85, s, C["blue"], 0.1) + [tube([(s * (W(d, md(d) - 2.4) + 0.05), md(d) - 2.4, zd(d)) for d in np.linspace(4, L - 5, 50)], 0.07, C["blue"], seg=4)]
    if Y.NEW: P.append(tube([(0, md(23) + 10.6, zd(22.6)), (0, A[4] + 12.6, zd(57.9))], 0.03, C["black"], seg=3))
    return P


def inner(T, r):
    """The ballroom: its round floor, the stage and the stair to the balcony; the bar by the pool; the great stairs."""
    y = A[1] + 0.02; b, w, n = C["brass"], C["wood"], C["in"]; P = [Y.F(cyl(4.4, 4.4, 0.12, w, seg=30)).T(0, y - 0.03, zd(66.0)), Y.F(lathe([(4.4, 0.0), (4.55, 0.06), (4.4, 0.14)], b, seg=30)).T(0, y, zd(66.0)), Y.F(box(8.6, 0.45, 3.2, w)).T(0, y - 0.03, zd(73.2))]
    P += [lathe([(0.25, 0.0), (0.7 * q, -0.12), (0.72 * q, -0.2), (0.2, -0.3)], b, seg=16).T(0, A[2] - 0.12 - 0.35 * i, zd(66.0)) for i, q in enumerate((2.0, 1.4, 0.8))] + [cyl(0.05, 0.05, 1.1, b, seg=6).T(0, A[2] - 1.15, zd(66.0))]
    for i in range(16): a = i * 0.36; P.append(Y.F(box(0.95, 0.07, 0.34, w)).T(0.62, 0, 0).R(0, a, 0).T(7.0, y + 0.16 * (i + 1), zd(61.0)))
    P.append(cyl(0.09, 0.09, A[2] - A[1] - 0.06, C["grey"], seg=8).T(7.0, y - 0.02, zd(61.0)))
    P += [Y.F(box(5.4, 1.05, 0.6, w)).T(-3.0, y - 0.03, zd(144.4)), Y.F(box(5.6, 0.07, 0.85, C["tile"])).T(-3.0, y + 1.0, zd(144.4))] + [Y.F(cyl(0.18, 0.18, 0.75, C["grey"], seg=9), 1).T(-5.2 + 1.1 * i, y - 0.02, zd(143.4)) for i in range(5)]
    for i in range(14): P.append(Y.F(box(2.6, 0.08, 0.32, w)).T(0, A[0] + 0.18 * (i + 1), zd(94.0 + 0.3 * i)))
    return P + [Y.F(box(0.12, 2.6, 4.4, n), 1.6).T(s * 1.36, A[0] - 0.02, zd(96.0)) for s in (-1, 1)]


Y.extra, Y.inner = extra, inner


def litter(r, S):
    P = Y.scraps(r, 30, 34, 160, (-30, 5), 1210, 0.4, (1.0, 3.6), ("sup", "deck", "hull"), 0.6) + Y.scraps(r, 12, 20, 160, (13, 6), 1260, 0.3, (0.8, 2.6), ("hull", "grey"), 0.5)
    for d, x, a in ((76, -33.0, 0.4), (98, -36.0, -0.8), (119, -32.5, 1.2)): P.append(Y.F(lifeboat(C), 1.4).R(0, 0, 0.5).R(0, a, 0).T(x, 0.0, zd(d)))
    for i in range(9): P.append(keep([box(1.5, 0.06, 0.5, C["wood"]), box(0.5, 0.5, 0.06, C["wood"]).R(-0.5, 0, 0).T(0, 0, -0.9)]).R(r.normal(0, 0.1), r.uniform(0, 6), 0).T(r.uniform(-34, -26), 0.25, zd(r.uniform(140, 164))))
    return P


def wreck():
    S, T = Y.sink(np.random.default_rng(1986), [dict(lie=-2, roll=-86, sink=2.2, to=(6.0, 0.0), warp=0.18)], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
