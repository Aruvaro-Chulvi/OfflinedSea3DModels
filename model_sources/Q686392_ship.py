"""
The hospital ship Centaur: whole in 1943, or as the wreck off Moreton Island. Used by Q686392_centaur.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings: a Blue Funnel motor ship with a forecastle, a house amidships and one very tall funnel, white with a broad green band broken by red crosses and
the number 47 on her bow. The step along her sides (she was a turret-deck ship) is not drawn. The wreck after the search of 2009-2010: leaning some 25 degrees to port, the bow almost severed where the torpedo
struck, the crosses and the number still to be seen. The fall of funnel and masts, the shape of the break and the inside are a reconstruction. A grave: nothing of anyone's is shown.
"""
import numpy as np

from meshkit import Mesh, box, tube, fbm, sstep
from merchantkit import Merchant, palette, keep

L, B, MD, WL = 96.0, 14.7, 8.8, 5.4
NEW, OLD = palette((0.9, 0.9, 0.88), (0.9, 0.9, 0.87), (0.85, 0.7, 0.36), low=(0.4, 0.12, 0.1), deck=(0.5, 0.42, 0.3), buff=(0.8, 0.68, 0.4), tone=(0.47, 0.43, 0.36), green=(0.05, 0.38, 0.2), red=(0.78, 0.06, 0.05))
OLD["green"], OLD["red"] = (0.3, 0.4, 0.3), (0.62, 0.2, 0.16)
A = [MD + 0.1, MD + 2.6, MD + 5.1, MD + 7.4]; F_ = (0.65, 0.72, 1.45, 1.7); BK = 27.0; G0, G1 = 6.3, 7.7
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 0.9 * np.clip(1 - np.asarray(y, float) / 4.5, 0, 1) ** 2, rise=(0.89, 0.985, 5.4), sheer=(1.8, 0.9), ent=(28, 18), entp=(1.05, 0.65), enty=(1.8, 11.0), run=(0.7, 2.1, 0.26, 0.55), runy=(3.6, 9.2), bilge=(2.7, 1.3), full=(1.6, 5.0), end=4.6,
             rows=[0, 1.3, 2.6, 3.9, 5.2, 6.3, 7.7, 8.8, 10.4, 12.0, 13.0], plate=5.6).plan(
    raised=[(0, 11.6, 2.3), (85.0, L, 2.3)], bulwark=[(0, 10.4, 0.95), (12.0, 33.4, 1.05), (66.6, 84.6, 1.05)], hatch=[(14.0, 19.4, 2.3), (24.0, 30.6, 2.5), (69.0, 74.4, 2.4), (78.2, 83.0, 2.2)], coaming=0.9, casing=[(48.0, 56.0, 1.9, 2.0, A[2])], levels=[(G0, "green"), (G1, "hull")],
    tiers=[dict(a=34.4, b=66.0, x=6.5, y0=A[0], y1=A[1], ex=7.3, doors=(40.0, 52.0, 62.0), win=F_, bdoors=(-2, 2), bulge=0.8, rooms="cabins", corridor=2.7, foot=0.2),
           dict(a=36.0, b=62.0, x=5.2, y0=A[1], y1=A[2], ex=7.2, e=65.0, doors=(42.0, 58.0), win=F_, bdoors=(-2, 2), bulge=0.7, rooms="saloon"),
           dict(a=37.0, b=43.6, x=3.7, y0=A[2], y1=A[3], ex=4.7, doors=(42.0,), win=F_, fwin=(0.8, 0.85, 1.35, 1.1), bdoors=(), bulge=0.6, rooms="bridge")],
    funnels=[(52.0, A[2], 1.75, 2.1, 11.0, 0.6, (), 0.0)],
    masts=[dict(d=21.8, h=23.0, r=0.4, rake=0.8, tree=(14.0, 1.5), old=0, house=(2.2, 2.0, 2.0), reach=7.0), dict(d=76.4, h=22.0, r=0.38, rake=0.8, tree=(14.0, 1.5), old=6.0, house=(2.2, 2.0, 2.0), reach=6.4)],
    boats=[(d, 6.3, A[2]) for d in (49.0, 57.0)], boat_s=0.95, bitts=[(5.8, None), (32.6, None), (67.6, None), (90.4, None)], capstans=[(91.0, 0.0)], windlass=6.8, windlass_s=0.9, cowls=[(46.0, 2.4, A[2], 0.85), (60.4, 2.6, A[2], 0.85), (23.0, 3.8, None, 0.85), (77.8, 3.8, None, 0.85)], anchor=(4.6, 10.0), anchor_s=0.8,
    screws=[(L - 5.0, 0, 2.7, 2.2, 4)], rudder=(L - 2.6, 0.4, 7.0, 2.1), ports=[(4.6, 92, lambda d: float(Y.deck_at(d)) + (1.0 if Y.rise_at(d) else -0.55), 2.2)], port_s=0.8, binnacle=(39.0, A[3]), skylights=[(59.6, 0.0, A[2], 0.9)],
    wounds=[(72.0, 4.0, 1.5), (17.0, -3.0, 1.2)], deck_rot=0.11, cell=2.3,
    er=[dict(a=46.0, b=62.0, y=1.3, gal=[(4.2, 3.4)], walk=1.6, kit=[("diesel", 0.0, 54.0, 6, 5.6, 9.0, 2.6)])],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.3, first=4, cell=3.2, decks=[(lambda d: 6.1 + 0.7 * (float(Y.deck_at(d)) - MD), 5, 45.6), (6.1, 62.4, 90)], holes=[(14.0, 19.4, 2.3), (24.0, 30.6, 2.5), (48.0, 56.0, 1.9), (69.0, 74.4, 2.4), (78.2, 83.0, 2.2)], bulks=[(d, 0.8, lambda d: float(Y.deck_at(d)), h) for d, h in ((11.8, [6.4]), (22.0, [6.2]), (34.2, [6.1]), (45.8, [6.1]), (62.2, [6.1]), (76.0, [6.2]))], shafts=[(62, L - 6, 0.0, 2.7)], slim=0.012, web=16))
Y.up_cut = lambda p: np.maximum(2.6 * (fbm(p * [1, 0.7, 1], 0.14, 301, 3) - 0.68), 1.5 * (fbm(p, 0.25, 302, 2) - 0.5) * sstep(A[1], A[2] + 0.6, p[:, 1])) - 2.0 * (p[:, 1] < A[0] + 0.4)
Y.GL = Y.GL | {"4": ".75,0,.75,1 .75,1,0,.35 0,.35,1,.35", "7": "0,1,1,1 1,1,.35,0"}
C, W, zd, md, dist = Y.C, Y.W, Y.zd, Y.md, Y.dist


def cut(p, s):
    d, y = dist(p), p[:, 1]; k = 2.6 * (fbm(p, 0.13, 303, 3) - 0.78)
    if s > 0: k = np.maximum(k, 1.6 * (1.0 - np.hypot((d - 29.5) / 5.4, (y - 3.6) / 3.8)))         # the torpedo, on the port side
    return k + 1.0 * (fbm(p, 0.35, 304, 3) - 0.5)


def cross(s, d, y, k):
    """A red cross painted on the side in a gap of the green band, k metres tall."""
    P = []
    for a, b, o, c in ((k * 1.5, G1 - G0 + 0.06, 0.06, C["hull"]), (k, k / 3, 0.1, C["red"]), (k / 3, k, 0.1, C["red"])):                                                         # length along the ship, height
        n, m = 6, 4; v = [(s * (W(d + (i / n - 0.5) * a, y + (j / m - 0.5) * b) + o), y + (j / m - 0.5) * b, zd(d + (i / n - 0.5) * a)) for i in range(n + 1) for j in range(m + 1)]; q = [(i * (m + 1) + j, (i + 1) * (m + 1) + j, i * (m + 1) + j + 1) for i in range(n) for j in range(m)] + [((i + 1) * (m + 1) + j, (i + 1) * (m + 1) + j + 1, i * (m + 1) + j + 1) for i in range(n) for j in range(m)]
        f = np.array(q); P.append(Mesh(v, f if s > 0 else f[:, ::-1], c))
    return P


def extra(T, r):
    P = [m for s in (-1, 1) for d in (17.0, 46.0, 76.0) for m in cross(s, d, 7.0, 3.0)] + [m for s in (-1, 1) for m in Y.name("47", 7.4, lambda d: md(d) + 0.7, 1.15, s, C["black"], 0.18, 0.2)]
    P += [m for s in (-1, 1) for m in (box(2.6, 0.12, 1.9, C["deck"]).T(s * 5.9, A[3] - 0.08, zd(38.6)), box(2.6, 1.0, 0.08, C["sup"]).T(s * 5.9, A[3] - 0.04, zd(37.7)), box(0.12, 2.35, 0.12, C["sup"]).T(s * 7.0, A[2] - 0.03, zd(39.2)))]
    if Y.NEW: P += [tube([(0, md(22) + 22.4, zd(22.6)), (0, md(76) + 21.4, zd(77.2))], 0.03, C["black"], seg=3)] + [m for s in (-1, 1) for m in (box(0.05, 0.75, 2.2, C["red"]).T(s * 1.82, A[2] + 5.0, zd(52.3)), box(0.05, 2.2, 0.75, C["red"]).T(s * 1.82, A[2] + 4.28, zd(52.3)))]
    return P


Y.extra = extra


def litter(r, S):
    f = keep(Y.funnel(L / 2, 0, 1.75, 2.1, 9.6, 0, rot=0.18, seed=3010, pipe=False)).R(0, 0, 1.5); f.v[:, 1] *= 0.65; P = [f.R(0, 0.5, 0).T(17.0, 0.4, zd(54.0))]
    P.append(Y._pole([np.array([11.0 + 0.35 * t, 0.35, zd(24) + 0.93 * t]) for t in np.linspace(0, 18, 10)], np.linspace(0.38, 0.22, 10), C["buff"], 10))
    return P + Y.scraps(r, 34, 18, 42, (6, 9), 2310, 0.35, (0.9, 3.4), ("hull", "sup", "low"), 1.1) + Y.scraps(r, 18, 42, 88, (12, 4), 2350, 0.3, (0.8, 2.6), ("sup", "hull", "deck"), 0.6)


def wreck():
    S, T = Y.sink(np.random.default_rng(1943), [dict(a=0, b=BK, roll=36, yaw=15, trim=-0.03, sink=1.7, to=(-1.0, 3.5), cut=cut, ends=[(BK, 1)], name="fore_section"), dict(a=BK, b=L, roll=25, sink=2.0, to=(0.0, 0.0), cut=cut, ends=[(BK, -1)], name="aft_section")], extra=litter); return S, [], T


def sail(K): return Y.sail(K, lines=(G0, G1))
