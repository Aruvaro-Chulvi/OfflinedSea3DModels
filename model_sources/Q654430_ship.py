"""
The Sirio: whole as in 1906, or as the wreck of the Bajo de Fuera. Used by Q654430_sirio.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and postcards of her and her sister, not drawings: a long iron steamer with a straight stem, three masts, two funnels and one screw. The wreck after published accounts: in
pieces on the flank of the shoal, the stern beside the boilers at about 40 m, the bow at about 55 m; here all on one flat bottom. How each piece lies, the gaps and the inside are a reconstruction.
Hundreds died: nothing of theirs is shown.
"""
import math

import numpy as np

from hullkit import corrode
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep
from merchantkit import Merchant, palette, keep, scotch
from yardkit import Yard, engine

L, B, MD, WL = 115.8, 12.8, 9.0, 6.3
NEW, OLD = palette((0.055, 0.055, 0.06), (0.86, 0.84, 0.77), (0.06, 0.06, 0.065), low=(0.42, 0.13, 0.1), deck=(0.56, 0.45, 0.31), tone=(0.47, 0.42, 0.34), gold=(0.78, 0.62, 0.25))
A = [MD + 0.05, MD + 2.35, MD + 4.55]; F_ = (0.55, 0.65, 1.4, 1.7); BOW, STERN = 47.0, 76.0
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 1.2 * np.clip(1 - np.asarray(y, float) / 5.0, 0, 1) ** 2, rise=(0.88, 0.988, 6.4), sheer=(1.7, 1.1), ent=(38, 26), entp=(1.2, 0.8), enty=(2.0, 11.0), run=(0.62, 2.1, 0.3, 0.5), runy=(4.0, 9.2), bilge=(4.8, 1.8), full=(1.6, 3.5), end=5.0,
             rows=[0, 1.3, 2.6, 3.9, 5.2, 6.5, 7.8, 9.1, 10.4, 13.0], plate=5.4).plan(
    raised=[(0, 13.0, 2.2)], bulwark=[(0, 12.0, 0.9), (13.4, L, 1.05)], hatch=[(16.0, 20.0, 1.7), (28.6, 33.0, 1.9), (82.0, 86.4, 1.9), (95.0, 99.0, 1.7)], coaming=0.8, casing=[(52.0, 72.0, 1.9, 2.0, A[1])],
    tiers=[dict(a=37.0, b=80.0, x=3.7, y0=A[0], y1=A[1], ex=6.1, doors=(42.0, 60.0, 74.0), win=F_, bdoors=(-1.4, 1.4), rooms="cabins", corridor=2.1, foot=0.15, gone=True),
           dict(a=39.0, b=49.6, x=2.9, y0=A[1], y1=A[2], ex=3.6, doors=(47.0,), win=F_, bdoors=(0.0,), rooms=None, gone=True),
           dict(a=101.0, b=110.0, x=3.6, y0=MD + 0.4, y1=MD + 2.6, doors=(104.0,), win=F_, bdoors=(), rooms=None, gone=True)],
    funnels=[(56.0, A[1], 1.45, 1.75, 10.4, 0.9, (), 0.0), (68.0, A[1], 1.45, 1.75, 10.4, 0.9, (), 0.0)],
    masts=[dict(d=24.4, h=28.0, r=0.4, rake=1.6, tree=(17.0, 1.2), old=0, reach=6.6), dict(d=77.8, h=27.0, r=0.38, rake=1.8, tree=(16.0, 1.2), old=0, reach=0), dict(d=91.0, h=25.0, r=0.36, rake=1.9, old=0, reach=6.6)],
    boats=[(d, 5.5, A[1]) for d in (45.0, 52.4, 60.0, 70.0, 77.0)], boat_s=0.8, bitts=[(7.0, None), (35.0, None), (88.8, None), (108.0, None)], capstans=[(111.0, 0.0)], windlass=8.0, windlass_s=0.8, cowls=[(51.0, 2.6, A[1], 0.9), (63.0, 2.6, A[1], 0.9), (26.4, 3.6, None, 0.8)], anchor=(5.0, 9.4), anchor_s=0.8,
    screws=[(L - 5.6, 0, 2.9, 2.45, 4)], rudder=(L - 2.8, 0.5, 7.8, 2.2), ports=[(8, 110, lambda d: float(Y.deck_at(d)) - 1.2, 2.0), (12, 104, lambda d: float(Y.deck_at(d)) - 3.4, 2.4)], port_s=0.8, binnacle=(41.6, A[2]), skylights=[(74.6, 0.0, A[1], 1.0)],
    deck_rot=0.42, rot=0.16, cell=2.5,
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.0, first=4, cell=2.8, decks=[(lambda d: 6.0 + 0.75 * (float(Y.deck_at(d)) - MD), 4.6, 49), (lambda d: 6.0 + 0.6 * (float(Y.deck_at(d)) - MD), 76, 109)], bulks=[(13.0, 0.6, lambda d: float(Y.deck_at(d)), [6.2]), (35.6, 0.6, lambda d: 6.0, [1.0]), (92.8, 0.6, lambda d: 6.2, [1.0])], holes=[(16.0, 20.0, 1.7), (28.6, 33.0, 1.9), (82.0, 86.4, 1.9), (95.0, 99.0, 1.7)], shafts=[(76, L - 7, 0.0, 2.9)], slim=0.0, web=26))
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def extra(T, r):
    if not Y.NEW: return []
    P = [tube([(s * (W(d, md(d) - 0.35) + 0.05), md(d) - 0.35, zd(d)) for d in np.linspace(1.6, L - 1.5, 46)], 0.05, C["gold"], seg=4) for s in (-1, 1)] + [m for s in (-1, 1) for m in Y.name("SIRIO", 5.6, lambda d: md(d) + 1.0, 0.7, s, C["gold"], 0.1)]
    k = C["black"]; F, M_, Z_ = [np.array([0, md(d) + h, zd(d + q)]) for d, h, q in ((24.4, 27.0, 1.5), (77.8, 26.0, 1.7), (91.0, 24.0, 1.8))]
    P += [tube(q, 0.028, k, seg=3) for q in ([F, (0, md(1) + 1.2, zd(0.8))], [F * [1, 0.62, 1] + [0, md(24) * 0.38, 0], (0, md(5) + 2.4, zd(5.0))], [F, M_], [M_, Z_], [Z_, (0, md(110) + 1.2, zd(113.6))])]
    for q, h in ((24.4, 17.6), (24.4, 22.4)): P.append(tube([(-6.4 + 0.02 * h, md(24) + h, zd(q + 1.0)), (0, md(24) + h, zd(q + 0.7)), (6.4 - 0.02 * h, md(24) + h, zd(q + 1.0))], 0.13, C["buff"], seg=6))       # the yards she still had
    return P


Y.extra = extra
bow_cut = lambda p, s: np.maximum(1.0 - np.hypot((dist(p) - (24.0 if s > 0 else 9)) / 3.4, (p[:, 1] - 4.4) / 2.0), 2.6 * (fbm(p, 0.13, 141, 3) - 0.70)) + 1.0 * (fbm(p, 0.4, 142, 3) - 0.5)
aft_cut = lambda p, s: np.maximum(p[:, 1] - 6.6 - 3.2 * sstep(94, 104, dist(p)) - 2.6 * (fbm(p, 0.12, 143, 3) - 0.45) * 2 - 1.0 * (s > 0), 2.4 * (fbm(p, 0.15, 144, 3) - 0.72))


def heap(r, S):
    P = []; g = C["grey"]
    for d, x, a, t in ((56.0, -4.6, 0.35, 0.2), (55.0, 3.0, -0.25, -0.15), (63.0, -2.0, 1.2, 0.1), (62.5, 6.6, 0.15, -0.35)): P.append(corrode(scotch(C, 2.1, 5.2), 0.04, 1400 + int(10 * d + x), cell=1.8, fine=1.0).R(t, 0, 0.6 * t).R(0, a, 0).T(x, -0.9, zd(d)))
    P.append(engine([1.5, 1.05, 0.7], 6.4, C, 8.2, 3.0).R(0, 0, 0.34).R(0, 0.12, 0).T(0.8, -0.6, zd(71.0)))
    side = Yard.hull(Y, 46, 78, 0.45, 1450, cell=2.2)[1]; side.v = np.c_[side.v[:, 1] * -0.95 - 6.2, 0.4 + 0.3 * np.abs(np.abs(side.v[:, 0]) - B / 2) + 1.4 * np.clip(fbm(side.v, 0.11, 1451, 3) - 0.38, 0, 1), side.v[:, 2]]; f = side.v[side.f].mean(1); P.append(Mesh(side.v, side.f[f[:, 0] < -8.0], side.c))
    for x, d, a in ((13.0, 58.0, 0.4), (-20.0, 74.0, -0.9)): q = keep(Y.funnel(L / 2, 0, 1.45, 1.75, 7.0, 0, rot=0.3, seed=1460 + int(d), pipe=False)).R(0, 0, 1.5); q.v[:, 1] *= 0.55; P.append(q.R(0, a, 0).T(x, 0.8, zd(d)))
    for d, x, a, ln, rr in ((44, 15.0, 0.3, 22.0, 0.38), (86, 12.0, -0.5, 19.0, 0.36)): P.append(Y._pole([np.array([x + math.sin(a) * t, 0.4 + 0.12 * math.sin(t), zd(d) - math.cos(a) * t]) for t in np.linspace(0, ln, 11)], np.linspace(rr, rr * 0.55, 11), C["buff"], 10))
    return P + Y.scraps(r, 46, 42, 80, (0, 11), 1470, 0.45, (1.0, 3.6), ("hull", "low", "grey", "deck"), 1.4) + Y.scraps(r, 16, 80, 116, (-11, 3), 1530, 0.35, (0.8, 2.8), ("hull", "deck"), 0.9) + Y.scraps(r, 14, 6, 44, (-15, 4), 1560, 0.35, (0.8, 2.8), ("hull", "deck"), 0.9)


def wreck():
    top = lambda p: p[:, 1] > 7.6 + 2.0 * sstep(94, 104, dist(p)) + 1.6 * (fbm(p, 0.2, 145, 2) - 0.5)
    return (lambda q: (q[0], [], q[1]))(Y.sink(np.random.default_rng(1906), [dict(a=0, b=BOW, lie=-2, roll=-62, yaw=14, sink=0.9, to=(2.0, 11.0), cut=bow_cut, ends=[(BOW, 1)], name="fore_section"), dict(a=STERN, b=L, roll=14, yaw=-9, sink=0.8, to=(-1.5, -7.0), cut=aft_cut, gone=top, gone_up=lambda p: p[:, 1] > np.where(dist(p) > 103, 30.0, 7.4), ends=[(STERN, -1)], name="aft_section")], extra=heap))


def sail(K): return Y.sail(K)
