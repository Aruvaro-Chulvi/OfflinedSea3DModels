"""
The Wilhelm Gustloff: whole in her grey of 1945, or as the wreck of the Baltic. Used by Q155014_wilhelm_gustloff.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings: a long motor liner with four tiers of decks from the bridge to the after well, one broad funnel amidships, two masts, boats along both sides.
The wreck after the published accounts: in three parts on her port side at some 45 m, bow and stern nearly whole, the middle crushed between them with the decks peeled off. Which piece lies how, the gaps,
the holes of the torpedoes and everything inside are a reconstruction. A grave of thousands: nothing of theirs is shown, only the ship.
"""
import numpy as np

from meshkit import box, tube, fbm, sstep
from merchantkit import Merchant, palette, keep

L, B, MD, WL = 208.5, 23.6, 14.4, 6.8
NEW, OLD = palette((0.4, 0.42, 0.43), (0.47, 0.49, 0.5), (0.42, 0.44, 0.45), low=(0.36, 0.13, 0.1), deck=(0.42, 0.36, 0.29), buff=(0.44, 0.46, 0.47), tone=(0.44, 0.45, 0.4))
A = [MD + 0.1, MD + 2.7, MD + 5.4, MD + 8.1, MD + 10.7]; F_ = (0.85, 0.85, 1.5, 1.9); G_ = (1.5, 1.3, 1.4, 2.1); B1, B2 = 78.0, 136.0
ragged = lambda p: 2.4 * (fbm(p * [1, 0.6, 1], 0.1, 221, 3) - 0.66) - 2.0 * (p[:, 1] < A[0] + 0.5) + 1.8 * np.maximum(sstep(9.0, 2.0, np.abs(Y.dist(p) - B1)), sstep(9.0, 2.0, np.abs(Y.dist(p) - B2)))
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 5.5 * np.clip(1 - np.asarray(y, float) / 18.0, 0, 1) ** 1.3, rise=(0.9, 0.985, 7.0), sheer=(2.6, 0.9), ent=(62, 44), entp=(1.2, 0.8), enty=(2.0, 16.0), run=(0.66, 2.2, 0.25, 0.6), runy=(4.4, 12.6), bilge=(4.2, 1.8), full=(1.8, 7.0), end=8.0,
             rows=[0, 1.6, 3.2, 4.9, 6.6, 8.3, 10.2, 12.2, 14.4, 16.4, 18.4], plate=9.0).plan(
    bulwark=[(0, 27.0, 1.05)], hatch=[(17.0, 23.0, 2.6), (30.0, 36.0, 2.8), (186.0, 191.0, 2.2)], casing=[(98.0, 112.0, 3.0, 2.0, A[3])],
    tiers=[dict(a=42.0, b=182.0, x=10.9, y0=A[0], y1=A[1], ex=11.8, e=185.0, doors=(54.0, 88.0, 122.0, 160.0), win=F_, bdoors=(-3, 3), bulge=3.0, rooms="cabins", corridor=4.6, foot=0.3),
           dict(a=45.0, b=172.0, x=10.7, y0=A[1], y1=A[2], ex=11.8, e=177.0, doors=(60.0, 104.0, 150.0), win=G_, fwin=F_, bdoors=(-3, 3), bulge=2.8, rooms="saloon"),
           dict(a=48.0, b=160.0, x=9.2, y0=A[2], y1=A[3], ex=11.6, e=166.0, doors=(66.0, 108.0, 146.0), win=F_, bdoors=(-2, 2), bulge=2.5, rooms="cabins", corridor=3.6),
           dict(a=50.5, b=70.0, x=7.8, y0=A[3], y1=A[4], ex=8.6, doors=(64.0,), win=F_, fwin=(1.1, 0.95, 1.4, 1.35), bdoors=(0.0,), bulge=2.0, rooms="bridge"),
           dict(a=88.0, b=132.0, x=5.2, y0=A[3], y1=A[4], ex=6.2, doors=(96.0, 124.0), win=F_, bdoors=(0.0,), bulge=0.8, rooms=None)],
    funnels=[(107.0, A[4], 3.6, 6.4, 11.0, 1.4, (), 0.0)],
    masts=[dict(d=27.0, h=24.0, r=0.5, rake=2.0, tree=(14.0, 2.0), old=9.0, house=(2.6, 2.4, 2.1), reach=8.0), dict(d=172.0, y=A[2], h=20.0, r=0.45, rake=1.6, tree=(12.0, 1.6), old=0, shrouds=False)],
    boats=[(d, 10.2, A[3]) for d in (76.0, 85.0, 94.0, 103.0, 112.0, 121.0, 130.0, 139.0, 148.0)], boat_s=1.1, bitts=[(9.0, None), (26.0, None), (195.0, None), (201.0, None)], capstans=[(12.6, 2.0), (198.0, 2.4)], windlass=10.0, windlass_s=1.15, cowls=[(40.0, 5.0, None, 0.95), (152.0, 4.0, A[3], 1.0)], anchor=(7.6, 14.0),
    screws=[(L - 11.0, 4.6, 3.6, 2.7, 4)], rudder=(L - 6.4, 0.8, 8.4, 3.8), ports=[(8, 200, lambda d: float(Y.deck_at(d)) - 1.4, 2.2), (14, 196, lambda d: float(Y.deck_at(d)) - 4.1, 2.2), (22, 186, lambda d: float(Y.deck_at(d)) - 6.6, 2.8)], binnacle=(54.6, A[4]),
    wounds=[(20.0, 2.0, 2.2), (190.0, -3.0, 1.8)], deck_rot=0.09, house_rot=0.08, cell=4.0,
    er=[dict(a=112.0, b=134.0, y=1.5, gal=[(4.8, 6.8)], walk=2.2, kit=[("diesel", x, d, 7, 5.4, 8.4, 2.4) for x in (-4.2, 4.2) for d in (117.6, 128.0)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.5, first=9, cell=5.6, decks=[(lambda d: 11.6 + 0.8 * (float(Y.deck_at(d)) - MD), 10, 200), (lambda d: 8.8 + 0.6 * (float(Y.deck_at(d)) - MD), 12, 110), (8.8, 134.4, 194), (5.9, 16, 92)], holes=[(17.0, 23.0, 2.6), (30.0, 36.0, 2.8), (98.0, 112.0, 3.0), (186.0, 191.0, 2.2)], bulks=[(d, 1.0, lambda d: float(Y.deck_at(d)), h) for d, h in ((14.0, [11.8]), (39.0, [11.8, 9.0]), (62.0, [11.7, 8.9]), (92.4, [11.6]), (111.8, [1.5]), (134.4, [11.6]), (158.0, [11.6, 8.9]), (182.0, [11.7]))],
              cabins=[(41, 60, 4.2, lambda d: 11.6), (64, 78, 5.0, lambda d: 11.6), (137, 156, 5.0, lambda d: 11.6), (160, 180, 4.4, lambda d: 11.6), (41, 60, 4.2, lambda d: 8.8), (137, 156, 5.0, lambda d: 8.8)], shafts=[(134, L - 12, 4.6, 3.7), (134, L - 12, -4.6, 3.7)], slim=0.018, web=0))
Y.up_cut = ragged
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def cut(p, s):
    d, y = dist(p), p[:, 1]; k = 2.4 * (fbm(p, 0.1, 223, 3) - 0.78); t = 1.4 * (1.0 - np.hypot((d - 30.0) / 6.5, (y - 4.6) / 3.6)) if s > 0 else np.full(len(p), -9.0)          # the torpedo of the bow
    m = sstep(B1 + 1, B1 + 7, d) * sstep(B2 - 1, B2 - 7, d)                                       # the middle: burst open above the bilge
    return np.maximum(np.maximum(k, t), m * (1.5 * (fbm(p * [1, 0.7, 1], 0.09, 224, 3) - 0.5) + 0.16 * (y - 7.6)) - 9 * (1 - m)) + 1.0 * (fbm(p, 0.35, 225, 3) - 0.5)


def extra(T, r):
    P = [m for s in (-1, 1) for m in (box(3.6, 0.12, 2.8, C["deck"]).T(s * 9.6, A[4] - 2.62, zd(54.0)), box(3.6, 1.05, 0.08, C["sup"]).T(s * 9.6, A[4] - 2.56, zd(52.6)))]
    if Y.NEW: P += [m for s in (-1, 1) for m in Y.name("WILHELM GUSTLOFF", 10.5, lambda d: md(d) - 0.2, 0.8, s, C["black"], 0.1)] + [tube([(0, md(27) + 23.4, zd(28.9)), (0, A[2] + 19.4, zd(173.6))], 0.03, C["black"], seg=3)]
    return P


Y.extra = extra


def peeled(d, ln, x, y, yaw, tilt, sd):
    """A piece of the upper decks, lying on its back: the plating with its beams upwards."""
    from hullkit import corrode
    P = [corrode(Y.F(box(15.0, 0.07, ln, C["sup"]), 1.9), 0.12, sd, cut=lambda p: 2.6 * (fbm(p, 0.16, sd, 3) - 0.6), fine=1.7)] + [Y.F(box(14.4, 0.24, 0.1, C["black"]), 1.6).T(0, 0.05, z) for z in np.arange(-ln / 2 + 1, ln / 2, 1.9)]
    return [keep(P).R(tilt[0], 0, tilt[1]).R(0, yaw, 0).T(x, y, zd(d))]


def litter(r, S):
    P = peeled(96, 24.0, 21.0, 1.2, 0.2, (0.03, 0.07), 231) + peeled(121, 18.0, 23.0, 1.5, -0.5, (-0.05, 0.1), 232) + peeled(108, 14.0, -17.0, 0.9, 0.9, (0.04, -0.06), 233)
    f = keep(Y.funnel(L / 2, 0, 3.6, 6.0, 9.5, 0, rot=0.24, seed=240, pipe=False)).R(0, 0, 1.5); f.v[:, 1] *= 0.45; P.append(f.R(0, 0.5, 0).T(38.0, 0.6, zd(100)))
    P.append(Y._pole([np.array([24.0 + 0.3 * t, 0.4, zd(168) + 0.95 * t]) for t in np.linspace(0, 19, 10)], np.linspace(0.45, 0.26, 10), C["buff"], 10))
    return P + Y.scraps(r, 60, 70, 144, (6, 16), 1770, 0.45, (1.4, 5.0), ("hull", "sup", "deck", "low"), 1.1) + Y.scraps(r, 26, 14, 70, (26, 5), 1850, 0.4, (1.0, 3.6), ("sup", "hull"), 0.7) + Y.scraps(r, 24, 146, 200, (26, 5), 1890, 0.4, (1.0, 3.6), ("sup", "hull"), 0.7)


def wreck():
    high = lambda p: p[:, 1] > 8.4 + 3.0 * (fbm(p, 0.12, 226, 2) - 0.5)
    S, T = Y.sink(np.random.default_rng(1945), [dict(a=0, b=B1, lie=2, roll=84, yaw=-5, sink=2.0, to=(3.0, 9.0), cut=cut, ends=[(B1, 1)], name="fore_section", warp=0.15), dict(a=B1, b=B2, roll=24, yaw=3, sink=3.4, to=(-3.0, 0.0), cut=cut, gone=high, gone_up=lambda p: p[:, 1] > 9.4 + 3.0 * (fbm(p, 0.12, 226, 2) - 0.5), under=8.0, ends=[(B1, -1), (B2, 1)], name="mid_section"),
        dict(a=B2, b=L, lie=2, roll=80, yaw=6, sink=2.0, to=(3.0, -9.0), cut=cut, ends=[(B2, -1)], name="aft_section", warp=0.15)], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
