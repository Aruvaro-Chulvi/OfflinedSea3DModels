"""
The Goya: whole in her grey of 1945, or as the wreck of the Baltic. Used by Q700168_goya.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings: a motor cargo ship with a forecastle, five hatches with their masts and posts, the bridge and a short funnel amidships, a poop. The wreck after the
Royal Navy's survey of 2021 and the inventory dives of 2021: broken towards the bow, at some 76 m, well kept, the houses much decayed, lost nets upon her. The break, the holes of the two torpedoes, the nets and the holds are
a reconstruction. A grave of thousands, where diving is forbidden: the holds are shown empty and nothing of anyone's is there.
"""
import numpy as np

from meshkit import box, tube, fbm, sstep
from merchantkit import Merchant, palette, keep

L, B, MD, WL = 146.0, 17.4, 10.8, 7.2
NEW, OLD = palette((0.36, 0.38, 0.39), (0.46, 0.48, 0.49), (0.4, 0.42, 0.43), low=(0.36, 0.13, 0.1), deck=(0.34, 0.33, 0.31), buff=(0.44, 0.45, 0.45), tone=(0.42, 0.43, 0.37), net=(0.24, 0.3, 0.22))
A = [MD + 0.1, MD + 2.6, MD + 5.1, MD + 7.5]; F_ = (0.65, 0.72, 1.45, 1.8); BK = 28.6
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 5.0 * np.clip(1 - np.asarray(y, float) / 15.0, 0, 1) ** 1.2, rise=(0.89, 0.985, 6.6), sheer=(2.4, 1.1), ent=(38, 24), entp=(1.1, 0.65), enty=(2.0, 13.5), run=(0.7, 2.1, 0.26, 0.56), runy=(4.2, 11.0), bilge=(3.0, 1.4), full=(1.8, 5.5), end=5.5,
             rows=[0, 1.4, 2.8, 4.2, 5.6, 7.2, 9.0, 10.8, 12.6, 14.4, 16.2], plate=7.0).plan(
    raised=[(0, 14.0, 2.5), (128.0, L, 2.5)], bulwark=[(0, 13.0, 1.0), (14.4, 56.0, 1.1), (84.0, 127.6, 1.1)], hatch=[(17.4, 25.0, 3.0), (31.0, 41.0, 3.3), (46.4, 54.0, 3.3), (88.0, 97.0, 3.3), (111.0, 121.0, 3.2)], coaming=1.0, casing=[(66.0, 76.0, 2.4, 2.0, A[2])],
    tiers=[dict(a=57.0, b=83.0, x=8.0, y0=A[0], y1=A[1], ex=8.65, doors=(62.0, 78.0), win=F_, bdoors=(-3, 3), bulge=0.8, rooms="cabins", corridor=3.4, foot=0.25),
           dict(a=58.0, b=80.0, x=6.4, y0=A[1], y1=A[2], ex=8.5, e=83.0, doors=(64.0, 76.0), win=F_, bdoors=(-2, 2), bulge=0.7, rooms="cabins", corridor=2.7),
           dict(a=58.6, b=66.0, x=5.4, y0=A[2], y1=A[3], ex=6.6, doors=(64.4,), win=F_, fwin=(1.0, 0.9, 1.3, 1.25), bdoors=(), bulge=0.6, rooms="bridge")],
    funnels=[(72.0, A[2], 1.9, 2.7, 6.4, 0.5, (), 5.6)],
    masts=[dict(d=28.0, h=19.0, r=0.46, tree=(12.0, 2.0), old=0, house=(2.6, 2.2, 2.2), reach=8.6), dict(d=104.0, h=18.0, r=0.46, tree=(12.0, 2.0), old=12.6, house=(2.6, 2.2, 2.2), reach=8.6)], posts=[dict(d=43.8, x=3.6, h=11.0, r=0.42, reach=7.0, old=0.75), dict(d=85.6, x=3.6, h=10.0, r=0.42, reach=7.0, dir=(1,))],
    boats=[(d, 7.2, A[2]) for d in (72.0, 79.0)], boat_s=0.95, bitts=[(6.8, None), (15.6, None), (125.0, None), (140.0, None)], capstans=[(136.0, 1.8)], windlass=8.0, windlass_s=1.0, cowls=[(30.4, 4.6, None, 0.95), (45.4, 5.4, None, 0.9), (106.6, 4.6, None, 0.95), (69.0, 4.0, A[2], 0.9)], anchor=(6.0, 11.6), anchor_s=0.9,
    screws=[(L - 6.4, 0, 3.0, 2.5, 4)], rudder=(L - 3.4, 0.5, 8.4, 2.5), ports=[(5, 13, lambda d: Y.fd(d) - 1.3, 2.4), (58, 82, lambda d: float(Y.deck_at(d)) - 1.5, 2.2), (129, 142, lambda d: Y.fd(d) - 1.3, 2.4)], port_s=0.85, binnacle=(61.0, A[3]),
    wounds=[(20.0, 3.0, 1.4), (118.0, -4.0, 1.6)], deck_rot=0.09, cell=2.8, rot=0.05,
    er=[dict(a=62.0, b=83.0, y=1.4, gal=[(4.6, 3.8), (7.4, 4.0)], walk=1.9, kit=[("diesel", 0.0, 72.0, 7, 7.0, 12.0, 2.8)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.4, first=5, cell=3.8, decks=[(lambda d: 7.4 + 0.7 * (float(Y.deck_at(d)) - MD), 6, 61.6), (7.4, 83.6, 136)], holes=[(17.4, 25.0, 3.0), (31.0, 41.0, 3.3), (46.4, 54.0, 3.3), (66.0, 76.0, 2.4), (88.0, 97.0, 3.3), (111.0, 121.0, 3.2)], bulks=[(d, 0.8, lambda d: float(Y.deck_at(d)), h) for d, h in ((14.2, [7.8]), (28.4, [7.6]), (43.8, [7.5]), (61.8, [7.4]), (83.4, [7.4]), (127.0, [7.6]))], shafts=[(83, L - 8, 0.0, 3.0)], slim=0.012, web=30))
Y.up_cut = lambda p: np.maximum(2.6 * (fbm(p * [1, 0.7, 1], 0.13, 271, 3) - 0.68), 1.4 * (fbm(p, 0.2, 272, 2) - 0.5) * sstep(A[1], A[2], p[:, 1])) - 2.0 * (p[:, 1] < A[0] + 0.4)
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def cut(p, s):
    d, y = dist(p), p[:, 1]; k = 2.6 * (fbm(p, 0.12, 273, 3) - 0.78)
    if s > 0: k = np.max([k] + [1.5 * (1.0 - np.hypot((d - a) / u, (y - b) / v)) for a, b, u, v in ((31.0, 4.4, 5.0, 3.6), (68.0, 5.0, 4.8, 3.2))], 0)      # the two torpedoes, on the port side
    return k + 1.0 * (fbm(p, 0.35, 274, 3) - 0.5)


def extra(T, r):
    if not Y.NEW: return []
    return [tube([(0, md(28) + 18.4, zd(28)), (0, md(104) + 17.4, zd(104))], 0.03, C["black"], seg=3)] + [m for s in (-1, 1) for m in Y.name("GOYA", 6.4, lambda d: md(d) + 1.25, 0.75, s, C["black"], 0.1)] + [m for s in (-1, 1) for m in (box(2.0, 0.12, 2.0, C["deck"]).T(s * 7.5, A[3] - 0.08, zd(60.0)), box(2.0, 1.0, 0.08, C["sup"]).T(s * 7.5, A[3] - 0.04, zd(59.1)), box(0.12, 2.4, 0.12, C["sup"]).T(s * 8.3, A[2] - 0.02, zd(60.6)))]


Y.extra = extra


def net(d, ln, x0, x1, top, sd, n=15):
    """A lost trawl net hanging over the ship from x0 to x1: `top(x)` is what it lies on, up from the bottom."""
    P = []; xs = np.linspace(x0, x1, n); w = lambda x, e: top(x) + 0.35 * float(fbm(np.array([[x, 0.0, e]]), 0.7, sd, 2)[0]) + 0.1
    for e in np.linspace(-ln / 2, ln / 2, max(4, int(ln / 0.8))): P.append(tube([(x, w(x, e), zd(d) + e + 0.4 * np.sin(x * 0.9 + e)) for x in xs], 0.022, C["net"], seg=3))
    for x in xs: P.append(tube([(x, w(x, e), zd(d) + e + 0.4 * np.sin(x * 0.9 + e)) for e in np.linspace(-ln / 2, ln / 2, max(4, int(ln / 1.6)))], 0.022, C["net"], seg=3))
    return P


def litter(r, S):
    side = lambda q: lambda x: float(np.interp(abs(x), [0, W(q, MD), W(q, MD) + 1.0, W(q, MD) + 5.0], [md(q) - 0.4, md(q) - 0.4, 4.6, 0.1]))
    P = net(98.0, 9.0, 4.0, 14.0, side(98), 281) + net(52.0, 7.0, -14.0, -4.0, side(52), 282)
    P.append(Y._pole([np.array([12.0 + 0.3 * t, 0.4, zd(26) - 0.95 * t]) for t in np.linspace(0, 15, 10)], np.linspace(0.45, 0.28, 10), C["buff"], 10))
    return P + Y.scraps(r, 34, 18, 42, (0, 14), 2110, 0.4, (1.0, 4.0), ("hull", "sup", "deck"), 1.1) + Y.scraps(r, 16, 54, 88, (13, 3), 2150, 0.35, (0.8, 2.8), ("sup", "hull"), 0.7) + Y.scraps(r, 12, 54, 88, (-13, 3), 2180, 0.35, (0.8, 2.8), ("sup", "hull"), 0.6)


def wreck():
    S, T = Y.sink(np.random.default_rng(1940), [dict(a=0, b=BK, roll=-14, yaw=11, sink=1.7, to=(2.5, 5.0), cut=cut, ends=[(BK, 1)], name="fore_section"), dict(a=BK, b=L, roll=4, sink=1.9, to=(0.0, 0.0), cut=cut, ends=[(BK, -1)], name="aft_section")], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
