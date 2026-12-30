"""
The Bianca C: whole as in 1961, or as the wreck off Grenada. Used by Q3273207_bianca_c.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs of her last years, not drawings: a white motor ship with a long promenade house, one broad funnel, boats along both sides and two pools aft.
The wreck after divers' accounts: on her keel at 50 m, the after third torn away in 1992, most of the starboard side fallen out onto the bottom, masts and funnel down, the screws salvaged.
How far everything has fallen in, the gap between the parts and the rooms are a reconstruction. One man died in the fire: nothing of anyone's is shown.
"""
import math

import numpy as np

from hullkit import Things, corrode, _q
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep
from merchantkit import Merchant, palette, keep
from wreckkit import refine
from yardkit import Yard

L, B, MD, WL = 180.0, 23.2, 13.0, 7.8
NEW, OLD = palette((0.87, 0.87, 0.84), (0.9, 0.9, 0.87), (0.86, 0.62, 0.14), low=(0.14, 0.27, 0.2), deck=(0.6, 0.48, 0.33), buff=(0.84, 0.82, 0.76), tone=(0.52, 0.47, 0.39), blue=(0.07, 0.13, 0.36), pool=(0.2, 0.55, 0.68))
A = [MD + 0.1, MD + 2.75, MD + 5.35, MD + 7.95, MD + 10.5]; CUT = 121.0
fell = lambda p: np.maximum((p[:, 1] - MD - 9.6 + 9.5 * np.clip(fbm(p * [1, 0.35, 1], 0.075, 91, 3) - 0.40, 0, 1) * 2 + 2.6 * sstep(-2.0, -9.0, p[:, 0]) + 2.2 * sstep(95, 122, Y.dist(p))) * 0.8,
                            1.4 * sstep(-6.5, -9.5, p[:, 0]) - 0.9 + 2.2 * (fbm(p, 0.11, 92, 3) - 0.42) - 2 * (Y.dist(p) < 50) - 2 * (p[:, 1] < MD + 0.5))
F_ = (0.75, 0.8, 1.5, 1.75)
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 8.4 * np.clip(1 - np.asarray(y, float) / 17.0, 0, 1) ** 1.2, rise=(0.89, 0.985, 7.6), sheer=(2.6, 0.9), ent=(56, 42), entp=(1.2, 0.8), enty=(2.0, 15.0), run=(0.64, 2.2, 0.2, 0.58), runy=(4.6, 12.0), bilge=(4.4, 1.8), full=(1.8, 7.0), end=8.5,
             rows=[0, 1.5, 3.1, 4.7, 6.3, 7.9, 9.5, 11.2, 13.0, 15.2, 17.4], plate=8.0).plan(
    bulwark=[(0, 27.0, 1.05)], boot=(0.45, "blue"), hatch=[(14.6, 20.6, 2.4), (25.8, 32.0, 2.8)], casing=[(80.0, 94.0, 3.2, 2.0, A[3])],
    tiers=[dict(a=35.0, b=154.0, x=10.6, y0=A[0], y1=A[1], ex=11.7, e=158.0, doors=(48.0, 74.0, 104.0, 132.0), win=F_, bdoors=(-3, 3), bulge=2.6, rooms="cabins", corridor=4.6, foot=0.3),
           dict(a=37.6, b=146.0, x=9.6, y0=A[1], y1=A[2], ex=11.5, e=149.0, doors=(52.0, 84.0, 118.0), win=(1.5, 1.35, 1.45, 2.05), fwin=F_, bdoors=(-3, 3), bulge=2.4, rooms="saloon"),
           dict(a=40.0, b=128.0, x=7.4, y0=A[2], y1=A[3], ex=10.9, e=133.0, doors=(55.0, 90.0, 120.0), win=F_, bdoors=(-2, 2), bulge=2.0, rooms="cabins", corridor=3.4),
           dict(a=42.6, b=60.0, x=6.4, y0=A[3], y1=A[4], ex=7.4, doors=(56.0,), win=F_, fwin=(0.95, 0.9, 1.45, 1.15), bdoors=(0.0,), bulge=1.6, rooms="bridge")],
    funnels=[(86.5, A[3], 3.5, 5.4, 10.2, 1.7, ((7.4, 10.2, "blue"),), 0.0)],
    masts=[dict(d=23.0, h=21.0, r=0.48, rake=1.4, tree=(13.0, 1.8), old=2.4, house=(2.6, 2.4, 2.2), reach=8.0), dict(d=54.0, y=A[4], h=11.0, r=0.34, rake=1.2, tree=(6.5, 2.4), old=0, shrouds=False)],
    posts=[dict(d=160.6, x=3.4, h=9.0, reach=7.5, old=0.4, dir=(1,))], boats=[(d, 10.0, A[3]) for d in (66.0, 74.5, 83.0, 91.5, 100.0, 108.5, 117.0)], boat_s=1.05,
    bitts=[(8.0, None), (23.6, None), (163.0, None), (172.4, None)], capstans=[(11.6, 2.0), (168.0, 2.4)], windlass=9.0, windlass_s=1.1, cowls=[(63.0, 4.0, A[3], 1.0), (98.0, 4.2, A[3], 1.0), (110.0, 4.2, A[3], 1.0), (34.0, 5.0, None, 0.9)], anchor=(8.4, 13.0),
    screws=[(L - 11.0, 4.7, 3.6, 2.5, 4)], screw_sides=(), rudder=(L - 6.0, 0.8, 7.6, 3.6), ports=[(8, 172, lambda d: float(Y.deck_at(d)) - 1.4, 2.1), (14, 168, lambda d: float(Y.deck_at(d)) - 4.0, 2.1)], binnacle=(46.0, A[4]), skylights=[(124.0, 0.0, A[3], 1.3)],
    wounds=[(12, 2.0, 0.8), (118.0, 5.0, 2.4), (166.0, -3.0, 1.8), (150.0, 2.0, 2.6)], deck_rot=0.12, house_rot=0.12, cell=3.2,
    er=[dict(a=78.0, b=101.0, y=1.5, gal=[(4.8, 6.6), (7.8, 6.8)], walk=2.2, kit=[("diesel", x, 81.0, 8, 8.0, 15.0, 2.6) for x in (-4.0, 4.0)]), dict(a=60.0, b=77.0, y=1.5, gal=[(4.8, 6.4)], kit=[("diesel", x, 63.0, 6, 3.2, 7.0, 1.4) for x in (-4.6, 0.0, 4.6)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.5, first=8, cell=5.0, decks=[(lambda d: 10.3 + 0.8 * (float(Y.deck_at(d)) - MD), 9, 172), (lambda d: 7.6 + 0.6 * (float(Y.deck_at(d)) - MD), 11, 77), (lambda d: 7.6, 101.4, 168), (4.9, 14, 59)], holes=[(14.6, 20.6, 2.4), (25.8, 32.0, 2.8), (80.0, 94.0, 3.2)], bulks=[(d, 1.0, lambda d: float(Y.deck_at(d)), h) for d, h in ((12.4, [10.5]), (34.0, [10.4, 7.7]), (59.4, [10.3, 1.5]), (77.4, [10.3, 1.5]), (101.4, [10.3, 1.5]), (132.0, [10.3, 7.6]), (156.0, [10.3, 7.6]))],
              cabins=[(36, 58, 4.0, lambda d: 10.3), (62, 76, 5.0, lambda d: 10.3), (103, 131, 4.6, lambda d: 10.3), (134, 155, 3.6, lambda d: 10.3), (36, 58, 4.0, lambda d: 7.6)], mess=[(104, 130, 7.6, 1.2, 8.0)], shafts=[(98, 168, 4.7, 3.7), (98, 168, -4.7, 3.7)], slim=0.016, web=30))
Y.up_cut = fell
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def pool(d, y, x, ln):
    c = C["tile"]; P = [Y.F(box(0.35, 1.15, ln, c)).T(s * x, y - 0.04, zd(d)) for s in (-1, 1)] + [Y.F(box(2 * x + 0.35, 1.15, 0.35, c)).T(0, y - 0.04, zd(d + e * ln / 2)) for e in (-1, 1)] + [box(2 * x - 0.2, 0.1, ln - 0.2, C["pool"]).T(0, y + (0.8 if Y.NEW else 0.0), zd(d))]
    return P + [tube([(x - 0.7, y + 0.6, zd(d + ln / 2) + e), (x - 0.7, y + 2.0, zd(d + ln / 2) + e), (x - 0.7, y + 2.0, zd(d + ln / 2) + 0.1)], 0.05, C["grey"], seg=5) for e in (-0.5, 0.5)] + [box(0.5, 0.7, 0.8, c).T(-x + 0.9, y + 1.0, zd(d - ln / 2 - 0.1))]


def extra(T, r):
    P = pool(140.0, A[2], 3.2, 6.4) + pool(153.6 + 9.0, md(162) , 2.9, 5.8)
    P += [Y.F(box(2.6, 2.0, 1.6, C["tile"])).T(0, A[2] - 0.03, zd(135.4))] if not Y.NEW else []
    if Y.NEW:
        s0 = 86.5
        for s in (-1, 1):                                                                         # the C of the funnel
            n = 15; v = [(s * 3.62, A[3] + 4.9 + q * math.sin(a), zd(s0 - 0.75 + s * 0.0) + s * 0 + q * math.cos(a) * -s * -1) for a in np.linspace(0.75, 5.53, n) for q in (0.95, 1.45)]; f = np.array([t for i in range(n - 1) for t in ((2 * i, 2 * i + 2, 2 * i + 1), (2 * i + 1, 2 * i + 2, 2 * i + 3))]); m = Mesh(v, f, C["blue"]); P += [m, Mesh(m.v, m.f[:, ::-1], m.c)]
        P += [m for s in (-1, 1) for m in Y.name("BIANCA C", 14.0, lambda d: md(d) - 0.1, 0.95, s, C["blue"], 0.1)] + [tube([(0, md(23) + 20.6, zd(24.4)), (0, A[4] + 10.6, zd(55.2)), (0, md(160) + 8.0, zd(160.6))], 0.03, C["black"], seg=3)]
        for d in (47.0,): P += [m for s in (-1, 1) for m in (box(3.4, 0.12, 2.4, C["deck"]).T(s * 9.0, A[4] - 2.6, zd(d - 1.4)), box(3.4, 1.05, 0.08, C["sup"]).T(s * 9.0, A[4] - 2.5, zd(d - 2.6)))]
    return P


Y.extra = extra


def side_gone(p, s):
    """Most of the starboard side has come away, the more the higher; what is left leans on the frames."""
    d, y = dist(p), p[:, 1]
    if s > 0: return 1.0 - np.hypot((d - 100) / 7.0, (y - 9.0) / 2.6) + 1.5 * (fbm(p, 0.25, 93, 3) - 0.5)
    k = sstep(26, 44, d) * sstep(178, 166, d); return (y - 4.4 - 3.0 * (fbm(p, 0.08, 94, 2) - 0.5) * 2) * 0.6 * k - 3.0 * (1 - k) - 9.0 * ((np.abs((d * 0.107) % 1 - 0.5) < 0.055 + 0.05 * (fbm(p, 0.2, 95, 2) - 0.5)) & (y < 11.5)).astype(float)


def heap(m, x, d, yaw, tilt, sink, flat=0.8, bend=0.7, seed=1):
    v = m.v.copy(); v[:, 1] -= v[:, 1].min(); c = (v.max(0) + v.min(0)) / 2; v[:, 0] -= c[0]; v[:, 2] -= c[2]; m = Mesh(v, m.f, m.c).R(0, 0, tilt); m.v[:, 1] = (m.v[:, 1] - m.v[:, 1].min()) * flat; m.v[:, 1] += bend * 1.6 * (fbm(m.v * [1, 0, 1], 0.12, seed, 2) - 0.45) * np.clip(m.v[:, 1], 0.2, 1); return m.R(0, yaw, 0).T(x, -sink, zd(d))


def litter(r, S):
    P = []
    side = Yard.hull(Y, 40, 116, 0.32, 777, cell=2.6)[1]; side.v = np.c_[side.v[:, 1] * -1.0 - 14.0 + 2.0 * (fbm(side.v, 0.05, 778, 2) - 0.5), 0.5 + 0.25 * np.abs(np.abs(side.v[:, 0]) - B / 2) + 1.7 * np.clip(fbm(side.v, 0.09, 779, 3) - 0.36, 0, 1), side.v[:, 2] - 2.0]; side = refine(side, 2.0); keepf = (side.v[side.f].mean(1)[:, 0] < -19.0) & (fbm(side.v[side.f].mean(1), 0.13, 780, 3) < 0.60); P.append(Mesh(side.v, side.f[keepf], side.c))      # the plates of the side flat on the sand
    N = Things(L, lambda v: v, _q(0.0, 0), ()); up = Y.up_cut; Y.up_cut = None
    for a, b, x, d, yaw, tl, sd in ((50, 70, -21.0, 62.0, 0.2, 0.35, 1), (84, 104, -23.5, 92.0, -0.15, 0.6, 2), (100, 116, -20.0, 113.0, 0.4, 0.25, 3)):
        m = keep(Y.house(N, a, b, 5.0, A[1], A[2], (1.3, 1.2, 1.45, 2.05), (a + 5,), rot=0.16, seed=790 + 10 * sd) + [corrode(Y.floor(a, b, A[2], lambda d: 6.0, (), C["deck"], step=2.0), 0.35, 795 + sd, fine=1.0)] + Y.beams(a + 0.6, b, A[2], 1.9, 0.2, x=lambda d: 5.8)); P.append(heap(m, x, d, yaw, tl, 0.6, 0.62, 0.8, 800 + sd))
    Y.up_cut = up
    f = keep(Y.funnel(L / 2, 0, 3.5, 5.4, 10.2, 0, rot=0.2, seed=330, pipe=False)).R(0, 0, 1.5); f.v[:, 1] *= 0.5; P.append(f.R(0, 0.5, 0).T(-22.0, 2.0, zd(80.0)))
    at = lambda t: np.array([-6 - 17 * t, 5.5 * (1 - t) ** 1.5 * 0 + 0.7, zd(24) + 8 * t]); P.append(Y._pole([at(t) + [-7, 0, 0] for t in np.linspace(0, 1, 9)], np.linspace(0.48, 0.26, 9), C["buff"], 11))
    P += Y.scraps(r, 34, 36, 124, (-24, 6), 810, 0.45, (1.2, 4.6), ("sup", "deck", "hull"), 0.8) + Y.scraps(r, 22, 116, 150, (-3, 9), 860, 0.5, (1.2, 4.6), ("hull", "deck", "low"), 1.1) + Y.scraps(r, 10, 40, 116, (17, 3), 900, 0.4, (1.0, 3.4), ("sup", "hull"), 0.6) + Y.scraps(r, 12, 150, 196, (15, 5), 920, 0.4, (1.0, 3.6), ("sup", "hull"), 0.6)
    for i in range(6): d, x = r.uniform(60, 120), r.uniform(-32, -19); P.append(refine(tube([(-1.1, 0, 0), (-1.1, 1.9, 0), (-0.6, 2.9, 0), (0.7, 3.2, 0)], 0.12, C["sup"], seg=6), 1.2).R(1.45, r.uniform(0, 6), 0).T(x, 0.5, zd(d)))
    S.put("cowl", 98.0, -30.0, 0.3, 0.6, rz=1.4); S.put("winch", 28.0, -16.0, 0.1, 1.0, rz=0.1); return P


def wreck():
    S, T = Y.sink(np.random.default_rng(1961), [dict(a=0, b=CUT, roll=2.5, sink=1.8, cut=side_gone, ends=[(CUT, 1)], warp=0.25, name="fore_section"), dict(a=CUT, b=L, roll=26, yaw=-14, sink=2.2, to=(7.0, -13.0), cut=side_gone, ends=[(CUT + 1.5, -1)], warp=0.25, name="aft_section")], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
