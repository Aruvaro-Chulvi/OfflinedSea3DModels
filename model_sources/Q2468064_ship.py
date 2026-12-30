"""
The USAT Liberty, whole as in 1941 (mode(True)) or as the wreck at Tulamben: the bow, a collapsed stretch, and the long after part, all on her starboard side.
Used by Q2468064_usat_liberty.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile and heights after the photographs of 1918, the 1920s and 1941 (NavSource); the wreck after the divers' map of 1993-97 (Tulamben Wreck
Divers): rudder uppermost, stern, engine and boilers, an open hold, the break, the bow with its gun, the masts and booms on the sand.
Ship coordinates as in tools/hullkit.py: d = metres from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall
from yardkit import Yard, Lay, keep, screw, gun

L, B, MD, WL = 125.4, 16.8, 9.6, 6.6
UD = 12.0; FCE, I0, I1, PO = 17.0, 55.0, 90.0, 108.0                  # raised decks: forecastle to 17, the long bridge deck, the poop
TW = 6.4                                                             # 'tween deck
B0, B1 = 28.0, 53.0                                                  # the collapsed stretch
HATCH = [(20.0, 28.5, 3.2), (38.0, 46.0, 3.2), (91.4, 95.0, 2.8), (98.2, 106.6, 3.2)]; FM, AM = 34.7, 96.6
C_NEW = dict(hull=(0.27, 0.29, 0.31), low=(0.3, 0.09, 0.07), deck=(0.34, 0.3, 0.25), sup=(0.66, 0.68, 0.68), buff=(0.56, 0.58, 0.58), black=(0.05, 0.05, 0.055), grey=(0.42, 0.44, 0.45), wood=(0.5, 0.4, 0.26), fun=(0.42, 0.44, 0.45), brass=(0.55, 0.43, 0.2))
C_OLD = dict(hull=(0.56, 0.52, 0.43), low=(0.52, 0.43, 0.34), deck=(0.52, 0.45, 0.36), sup=(0.62, 0.58, 0.49), buff=(0.54, 0.48, 0.38), black=(0.5, 0.42, 0.33), grey=(0.54, 0.48, 0.4), wood=(0.35, 0.28, 0.2), fun=(0.42, 0.38, 0.32), brass=(0.36, 0.33, 0.24))
Y = Yard(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.2, 4, 14], [4.2, 1.9, 0.9, 0.0]), rise=(0.885, 0.985, 7.4), sheer=(1.5, 0.8), ent=(27, 17), entp=(1.0, 0.62), enty=(2.0, 12.0),
         run=(0.74, 2.2, 0.3, 0.5), runy=(4.8, 10.0), bilge=(4.6, 1.8), full=(1.8, 8.0), end=6.0, rows=[0, 1.3, 2.8, 4.3, 5.8, 7.3, 8.7, 10.1, 11.5, 14.8], plate=6.2)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
md = lambda d: float(Y.deck_at(d))
ud = lambda d: md(d) + UD - MD
raised = lambda d: d < FCE or I0 < d < I1 or d > PO
Y.top = lambda d: ud(d) + (0.95 if d < 9 or 55 < d < 62 else 0.06) if raised(d) else md(d) + 1.05
tw = lambda d: TW + 0.6 * (md(d) - MD)


def fore(T, r):
    """Stem to the first hatch: forecastle, gun on its round platform, anchors, windlass."""
    P = [Y.level(0.5, FCE, ud, seed=31, rot=0.16)]; P.append(Z(S.cross(FCE, md(FCE), ud(FCE), [(-4.2, -3.3, md(17) + 0.3, ud(17) - 0.35), (3.3, 4.2, md(17) + 0.3, ud(17) - 0.35)] if not Y.NEW else [], C["hull"]), 0.05, 32))
    y = ud(6); P += [F(cyl(2.5, 2.5, 0.22, C["grey"], seg=22)).T(0, y + 1.0, zd(6.4)), F(cyl(1.0, 1.2, 1.0, C["grey"], seg=14)).T(0, y, zd(6.4)), gun(C, 7.4, 0.17, 0.22).T(0, y + 1.22, zd(6.4))]
    P += [m for a in np.linspace(0, 2 * math.pi, 9)[:-1] for m in [tube([(2.1 * math.sin(a), y, zd(6.4) + 2.1 * math.cos(a)), (2.3 * math.sin(a), y + 1.05, zd(6.4) + 2.3 * math.cos(a))], 0.06, C["grey"], seg=5)]]
    P += Y.rail([(2.42 * math.sin(a), y + 1.2, zd(6.4) + 2.42 * math.cos(a)) for a in np.linspace(0.6, 5.7, 12)], 33, 0.4)
    T.put("windlass", 11.6, 0.0, ud(11.6), 0.0, s=0.95)
    for s in (-1, 1):
        P += Y.rail(Y.edge(9, FCE, ud, s, n=5), 34 + s); T.put("bitts", 14.6, s * (W(14.6, UD) - 0.8), ud(14.6)); T.put("bitts", 3.4, s * (W(3.4, 13) - 0.6), ud(3.4), 0.0, s=0.8); T.put("cowl", 14.6, s * 2.6, ud(14.6), 0.0, s=0.9)
        x = W(4.4, 11.2); P += [F(lathe([(0.34, -0.1), (0.5, 0), (0.34, 0.12)], C["black"], seg=12)).R(0, 0, math.pi / 2).T(s * (x + 0.02), 11.2, zd(4.4))]
        if Y.NEW: T.put("anchor", 4.4, s * (x + 0.28), 8.1, 0.0, s=0.85)
        P.append(tube([(s * 0.9, ud(11) + 0.6, zd(10.8)), (s * 0.95, ud(8) + 0.1, zd(8.9)), (s * 1.6, ud(5.4) + 0.05, zd(5.2))], 0.1, C["black"], seg=5))
    return P


def aft(T, r):
    """The poop: gun, steering engine, rudder, stern frame."""
    P = [Y.level(PO, L - 0.3, ud, seed=36, rot=0.24, less=0.08)]; P.append(Z(S.cross(PO, md(PO), ud(PO), [(-3.8, -2.9, md(PO) + 0.3, ud(PO) - 0.35), (2.9, 3.8, md(PO) + 0.3, ud(PO) - 0.35)] if not Y.NEW else [], C["hull"]), 0.06, 37))
    y = ud(119); P += [F(cyl(2.3, 2.3, 0.2, C["grey"], seg=20)).T(0, y + 1.1, zd(118.6)), F(cyl(0.9, 1.1, 1.1, C["grey"], seg=14)).T(0, y, zd(118.6)), gun(C, 5.0, 0.12, 0.1, h=1.15).R(0, math.pi, 0).T(0, y + 1.3, zd(118.6))]
    P += [tube([(1.95 * math.sin(a), y, zd(118.6) + 1.95 * math.cos(a)), (2.1 * math.sin(a), y + 1.15, zd(118.6) + 2.1 * math.cos(a))], 0.06, C["grey"], seg=5) for a in np.linspace(0, 2 * math.pi, 8)[:-1]]
    P += Y.house(T, 109.4, 114.6, 3.0, ud(112), ud(112) + 2.3, (0.45, 0.45, 1.45, 1.9), ((112.0, 1),), seed=130, round_=True); P.append(Z(box(6.6, 0.1, 5.8, C["deck"]).T(0, ud(112) + 2.3, zd(112)), 0.1, 137))
    for s in (-1, 1):
        P += Y.rail(Y.edge(PO + 0.3, L - 2.2, ud, s, n=9), 38 + s); T.put("bitts", 116.0, s * (W(116, UD) - 0.8), ud(116)); T.put("bitts", 121.4, s * (W(121.4, UD) - 0.7), ud(121.4), 0.0, s=0.8)
    k = C["low"]; P += [F(box(0.5, 7.0, 0.7, k)).T(0, 0.3, zd(114.6)), F(box(0.5, 8.4, 0.6, k)).T(0, 0.2, zd(119.4)), F(box(0.5, 0.5, 5.6, k)).T(0, 0.0, zd(117.0)), F(cyl(0.3, 0.55, 2.6, k, seg=12)).R(math.pi / 2, 0, 0).T(0, 2.9, zd(114.2))]
    ru = [(0, 0.6), (2.9, 0.6), (3.1, 2.2), (2.7, 6.0), (1.6, 7.4), (0, 7.6)]; n = len(ru); v = [(e, y_, zd(119.9) - z) for e in (-0.16, 0.16) for z, y_ in ru]; f = [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)] + [t for i in range(n) for j in [(i + 1) % n] for t in ((i, n + i, j), (j, n + i, n + j))]; P.append(F(Mesh(v, f, k)))
    if Y.NEW: P.append(screw(2.35, 4, C["brass"]).T(0, 2.9, zd(116.6)))
    else: P.append(cyl(0.24, 0.24, 1.5, k, seg=10).R(math.pi / 2, 0, 0).T(0, 2.9, zd(117.2)))                    # the propeller was salvaged: the bare end of the shaft
    return P


def bridge(T, seed=60):
    """The bridge tower, in front of the long bridge deck."""
    P = []; a, b = 47.0, 60.0; m0 = md(50)
    P += Y.house(T, a, 55.0, 5.6, m0, ud(50), (0.5, 0.5, 1.45, 2.0), (51.5,), seed=seed, back=False, round_=True)
    for k, (y0, y1, x, p, q, w, fw) in enumerate(((ud(50), ud(50) + 2.5, 5.9, a, b, (0.5, 0.5, 1.5, 1.9), None), (ud(50) + 2.5, ud(50) + 5.0, 5.0, a + 0.8, b - 1, (0.6, 0.7, 1.5, 1.9), None), (ud(50) + 5.0, ud(50) + 7.3, 3.9, a + 1.2, a + 5.6, (0.7, 0.85, 1.45, 1.2), (0.72, 0.85, 1.45, 0.98)))):
        P += Y.house(T, p, q, x, y0, y1, w, ((p + q) / 2 + 1.0,), fw, (0.0,) if k else (), seed=seed + 9 + 9 * k, round_=k == 0); top = [(0, 0, 0)]
        P.append(Z(S.floor(p - 0.4, q + (0.4 if k else 1.2), y1, lambda d: (7.8 if d < a + 5 and k == 1 else x + 1.2 if k < 2 else x + 0.3), [(q - 2.5, q - 1.2, x - 1.6, x - 0.6)] if k < 2 and not Y.NEW else [], C["deck"]), 0.07, seed + 40 + k, fine=1.2))
        if k < 2:
            for s in (-1, 1): P += Y.rail([(s * (x + 1.1), y1, zd(d)) for d in np.linspace(a + 5.4 if k else p, q, 5)], seed + 44 + s + 3 * k); P += Y.ladder((s * (x + 0.6), y0, zd(q - 3.0)), (s * (x + 0.6), y1, zd(q - 1.4)), 0.6)
    y = ud(50) + 5.0
    for s in (-1, 1): P += [F(box(3.6, 1.0, 0.06, C["sup"])).T(s * 6.0, y, zd(a + 0.45)), F(box(0.06, 1.0, 4.4, C["sup"])).T(s * 7.75, y, zd(a + 2.6)), F(tube([(s * 7.6, y, zd(a + 4.6)), (s * 6.8, y - 2.5, zd(a + 4.6))], 0.09, C["sup"], seg=5))]
    return P


def house_aft(T, y0, y1):
    """The engineers' house, aft on the bridge deck."""
    P = Y.house(T, 72.0, 90.0, 5.7, y0, y1, (0.5, 0.5, 1.5, 1.9), (75.0, 81.0, 87.0), rot=0.1, seed=158, round_=True, bdoors=(-2.5, 2.5))
    if not Y.NEW: P.append(corrode(S.floor(71.4, 90.6, y1, lambda d: 6.6, [(74, 81, 2.4)], C["deck"]), 0.3, 42, fine=1.0)); P += [corrode(wall((-5.6, zd(d)), (5.6, zd(d)), y0, y1, [(3.0, 1.05, 0.8, 1.95), (8.4, 1.05, 0.8, 1.95)], C["sup"], 1.4), 0.14, 220 + int(d)) for d in (76.4, 82.0, 86.2)]
    return P


def ruins(T, r):
    """What is left of the bridge deck on the wreck: its edges, the ends of its beams, the bulkheads at both ends."""
    P = [corrode(Y.floor(I0, I1, ud, lambda d: W(d, UD) - 0.05, [(57.5, 88.2, 4.3)], C["deck"]), 0.4, 41, fine=1.0)]
    for d in (I0, I1): P.append(corrode(S.cross(d, md(d), ud(d), [(-5.6, -4.7, md(d) + 0.3, ud(d) - 0.35), (4.7, 5.6, md(d) + 0.3, ud(d) - 0.35)], C["sup"]), 0.2, 140 + int(d)))
    P += Y.beams(I0 + 1, I1, ud, 1.8, 0.26, holes=[(57.5, 88.2, 4.0 - 0.0)]); P += [b for k, b in enumerate(Y.beams(59, 88, ud, 3.6, 0.26)) if k % 3 != 1]
    for s in (-1, 1): P += Y.rail(Y.edge(62.2, I1, ud, s, n=9), 48 + s, 0.55)
    for d, e in ((74.0, 1), (78.6, 1), (83.4, 1)): P.append(F(tube([(e * 6.6, ud(d) - 0.1, zd(d)), (e * 6.8, ud(d) + 2.0, zd(d)), (e * 7.4, ud(d) + 3.2, zd(d + 0.3)), (e * 8.6, ud(d) + 3.4, zd(d + 0.8))], 0.11, C["sup"], seg=6), 1.4))
    return P


def amidships(T, r):
    """The long bridge deck: casing, funnel, the engineers' house, boats, ventilators."""
    P = []; y0 = ud(72); y1 = y0 + 2.5
    for d, s_ in ((I0, 1), (I1, -1)): P.append(Z(S.cross(d, md(d), ud(d), [] if Y.NEW else [(-5.6, -4.7, md(d) + 0.3, ud(d) - 0.35), (4.7, 5.6, md(d) + 0.3, ud(d) - 0.35)], C["sup"]), 0.06, 140 + int(d)))
    CAS = (66.0, 82.0, 2.7); P.append(Y.level(I0, I1, ud, [] if Y.NEW else [CAS, (61.5, 64.5, 2.0)], seed=41, rot=0.09)); P.append(Z(S.floor(64.6, 90.6, y1, lambda d: 6.7, [] if Y.NEW else [CAS], C["deck"]), 0.12, 42, fine=1.2))
    P += Y.house(T, 65.0, 72.0, 3.6, y0, y1, (0.5, 0.5, 1.5, 2.0), (70.0,), seed=150, round_=True, back=False); P += house_aft(T, y0, y1)
    P += Y.coaming(61.5, 64.5, 2.0, ud(63), 0.8)
    if Y.NEW: P += Y.funnel(68.6, y1, 1.55, 1.75, 9.6, 0.25, ((8.4, 9.6, C["black"]),))
    P += Y.house(T, 77.0, 82.0, 1.9, y1, y1 + 1.0, None or (0.5, 0.4, 0.5, 1.2), seed=166)
    if Y.NEW: P.append(box(4.0, 0.08, 5.2, C["sup"]).T(0, y1 + 1.0, zd(79.5)))
    for s in (-1, 1):
        P += Y.rail([(s * 6.6, y1, zd(d)) for d in np.linspace(65, 90.4, 9)], 46 + s) + Y.rail(Y.edge(62.2, I1, ud, s, n=9), 48 + s)
        P += [F(box(0.1, 2.5, 0.12, C["sup"])).T(s * 6.6, y0, zd(d)) for d in np.arange(66, 90.5, 3.0)]
        for d in (72.4, 75.6, 84.0): T.put("cowl", d, s * 2.9, y1, 0.0, s=1.1)
        for d in (76.0, 85.6):
            P += [F(tube([(s * 6.5, y1, zd(d + e)), (s * 6.6, y1 + 1.7, zd(d + e)), (s * 6.9, y1 + 2.6, zd(d + e)), (s * (8.4 if Y.NEW else 7.8), y1 + 2.8, zd(d + e))], 0.1, C["sup"], seg=6), 1.4) for e in (-2.5, 2.5)]
            if Y.NEW: T.put("boat", d, s * 7.7, y1 + 1.5, 0.0, s=0.92); P += [tube([(s * 8.1, y1 + 2.75, zd(d + e)), (s * 7.9, y1 + 1.8, zd(d + e * 0.9))], 0.025, C["black"], seg=3) for e in (-2.5, 2.5)]
    return P


def derricks(T, d, h, lying=False):
    """A mast with its crosstree, four booms on their crutches, winches; kingposts beside it."""
    P = Y.mast(d, md(d), md(d) + h, 0.42, 0.5, tree=(17.0, 1.9)); y = md(d)
    P += [F(box(5.4, 1.1, 0.9, C["grey"])).T(0, y, zd(d))]
    for s in (-1, 1):
        for e in (-1, 1): P.append(Y.boom((s * 1.7, y + 1.7, zd(d + 0.7 * e)), (s * 2.2, y + 13.0, zd(d + 8.6 * e)), 0.16)); P.append(tube([(s * 2.2, y + 13.0, zd(d + 8.6 * e)), (s * 0.9, y + 17.1, zd(d + 0.3))], 0.025, C["black"], seg=3)); T.put("winch", d + 2.3 * e, s * 2.4, y, math.pi / 2 if e > 0 else -math.pi / 2, s=0.9)
        P += [tube([(s * 1.8, y + 17, zd(d + 0.3)), (s * (W(d, MD) - 0.1), y + 1.0, zd(d + q))], 0.03, C["black"], seg=3) for q in (-2.4, 1.0, 3.2)]
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
def bow(T, r):
    jag = lambda p: dist(p) - B0 + 5 * (fbm(p, 0.28, 5, 3) - 0.5)
    P = Y.hull(0.02, B0 + 3, 0.22, 21, cut=lambda p, s: jag(p), cell=2.4) + fore(T, r) + S.frames(3.5, B0 - 1.5, lambda d: max(1.7, float(Y.keel(d)) + 0.5), lambda d: md(d) - 0.05, 0.85, C["black"], 0.26)
    P.append(Y.level(7, B0 - 1.2, md, [HATCH[0]], 0.16, 22)); P += Y.beams(4, FCE, ud, 1.5) + Y.beams(FCE + 0.5, B0 - 1.5, md, 1.5, 0.3, holes=HATCH[:1]) + Y.coaming(HATCH[0][0], B0 - 0.5, 3.2, md(24), 0.95, open_end=True)
    for s in (-1, 1): T.put("bitts", 18.6, s * (W(18.6, MD) - 0.9), md(18.6))
    return P


def after(T, r):
    """From the bridge deck aft: the sides, the decks and what stands on them."""
    jag = lambda p: B1 - dist(p) + 5 * (fbm(p, 0.28, 6, 3) - 0.5); n = lambda p: 0.55 * (fbm(p, 0.45, 12, 3) - 0.5) * 2                # openings in the upper side
    big = lambda p: np.maximum.reduce([1.0 - np.hypot((dist(p) - a) / u, (p[:, 1] - b) / w) + n(p) for a, b, u, w in ((100.5, 7.4, 6.0, 3.6), (60.0, 7.6, 4.2, 3.4), (76.5, 9.6, 6.5, 2.2), (87.5, 5.0, 2.6, 2.2))])
    P = Y.hull(B1 - 3, L, 0.27, 51, cut=lambda p, s: np.maximum(jag(p), big(p) * 2 if s > 0 else -9.0), cell=2.5) + aft(T, r) + ruins(T, r)
    P += S.frames(B1 + 1, 119, lambda d: max(1.4, float(Y.keel(d)) + 0.4), lambda d: md(d) - 0.05, 0.9, C["black"], 0.28)
    P.append(Y.level(I1, PO, md, HATCH[2:], 0.34, 52)); P += Y.beams(I1 + 0.8, PO, md, 1.5, 0.3, holes=HATCH[2:]) + Y.coaming(98.2, 106.6, 3.2, md(102), 0.95)
    P += Y.beams(PO + 1, 121, ud, 1.8, 0.22)
    for s in (-1, 1): T.put("winch", 94.0 + 6 * (s > 0), s * 4.4, md(96), math.pi / 2)
    y = md(AM); P += [m for m in Y.mast(AM, y, y + 5.4, 0.46, 0.2, rungs=False)]                                                     # the stump of the after mast
    P.append(Y.boom((1.6, y + 1.2, zd(94.0)), (11.5, y + 3.2, zd(84.0)), 0.17))                                                   # one boom reaches up past her upper side
    return P


def inside(T, r):
    P = []; k, g, low = C["black"], C["grey"], C["low"]
    P.append(corrode(S.floor(B1 + 2, 113, 1.25, lambda d: W(d, 1.4 if d < 100 else 2.4) - 0.06, [], low), 0.12, 81, fine=1.1)); P.append(Y.level(B1 + 1.5, 64.5, md, [(55, 63.5, 4.4)], 0.4, 82)); P.append(Y.level(84.0, I1, md, [(84, 89, 3.6)], 0.4, 83)); P.append(Y.level(PO, 121, md, [], 0.06, 84))
    P.append(Y.level(I1 + 0.5, 113, tw, [HATCH[3], HATCH[2]], 0.42, 85)); P += Y.beams(I1 + 0.6, 113, tw, 1.6, 0.26, holes=HATCH[2:]) + Y.beams(B1 + 2, 64, md, 1.6, 0.3, holes=[(56, 63, 4.4)]) + Y.beams(83, I1, md, 1.6, 0.3, holes=[(84, 89, 2.8)])
    for d, hs, q in ((64.6, [(-1.2, 1.2, 1.6, 3.8), (3.4, 5.2, 5.4, 7.4)], 0.1), (82.4, [(-5.4, -4.3, 1.5, 3.6), (1.2, 3.8, 5.6, 7.8)], 0.08), (97.0, [(-1.8, 1.8, 2.0, 5.6)], 0.22), (113.2, [(-1.0, 1.0, 3.4, 5.4)], 0.1)): P.append(corrode(S.cross(d, 1.1 + float(Y.keel(d)), md(d) if d > 90 else ud(d), hs, low), q, 86 + int(d), fine=1.0))
    # boiler room and engine room: three boilers, two turbines and their gear wheels
    for d, x in ((68.6, -4.1), (68.6, 0.6), (69.2, 4.9)): T.put("boiler", d, x * 0.96, 3.55, math.pi, s=0.88); P += [F(box(3.0, 1.0, 0.4, k), 1.1).T(x * 0.96, 1.25, zd(d + e)) for e in (-1.6, 1.6)]
    P += [tube([(x * 0.96, 5.4, zd(70.8)), (x * 0.7, 8.2, zd(70.4)), (x * 0.25, 11.4, zd(69.2)), (0, 13.6, zd(68.7))], 0.62, k, seg=10) for x in (-4.1, 0.6, 4.9)] + [tube([(x * 0.96, 5.7, zd(67.5)), (x * 0.6, 7.4, zd(72.5)), (-1.2, 7.2, zd(75.5)), (-1.5, 4.8, zd(76.4))], 0.16, g, seg=7) for x in (-4.1, 4.9)]
    P += [lathe([(0.35, -2.6), (0.75, -2.5), (0.95, -1.2), (0.95, 0.2), (1.35, 0.4), (1.55, 1.9), (1.0, 2.3), (0.35, 2.4)], g, seg=16, axis="z").T(-1.6, 3.3, zd(76.6)), lathe([(0.3, -1.9), (0.6, -1.8), (0.75, 1.5), (0.3, 1.7)], g, seg=14, axis="z").T(1.7, 3.3, zd(76.6)), F(box(4.6, 1.2, 5.4, k), 1.5).T(0, 1.25, zd(76.6)), F(box(4.4, 1.0, 3.6, k), 1.5).T(0, 1.25, zd(81.2))]
    for x, rad, w in ((0.0, 1.72, 1.3), (-1.6, 0.5, 1.5), (1.7, 0.5, 1.5)):                                       # double helical gears: teeth slanting to the middle
        n = int(26 * rad) + 10; a = np.linspace(0, 2 * math.pi, 2 * n + 1)[:-1]; zz = np.linspace(-w / 2, w / 2, 5); v = [((rad - 0.07 * (i % 2)) * math.cos(q + 0.5 * abs(z) / rad), (rad - 0.07 * (i % 2)) * math.sin(q + 0.5 * abs(z) / rad), z) for z in zz for i, q in enumerate(a)]; m = 2 * n
        P.append(Mesh(v + [(0, 0, -w / 2), (0, 0, w / 2)], [t for j in range(4) for i in range(m) for u in [(i + 1) % m] for t in ((j * m + i, j * m + u, j * m + m + u), (j * m + i, j * m + m + u, j * m + m + i))] + [(5 * m, u, i) for i in range(m) for u in [(i + 1) % m]] + [(5 * m + 1, 4 * m + i, 4 * m + u) for i in range(m) for u in [(i + 1) % m]], g).T(x, 3.3 if x else 3.0, zd(80.6)))
    P += [cyl(0.24, 0.24, 35.0, g, seg=10).R(math.pi / 2, 0, 0).T(0, 2.9, zd(98.5))] + [F(box(0.9, 1.6, 0.6, k)).T(0, 1.25, zd(d)) for d in (86, 92.5, 100, 107)] + [F(lathe([(0, -1.9), (0.85, -1.85), (0.95, -1.7), (0.95, 1.7), (0.85, 1.85), (0, 1.9)], g, seg=14, axis="z")).T(-5.2, 3.4, zd(77.6)), F(box(1.5, 1.6, 0.5, k)).T(-5.2, 1.25, zd(77.6))]
    for s in (-1, 1):                                                                                                      # the shaft tunnel, holed: a way through
        P.append(corrode(wall(*S.side(s * 1.25, 83.0, 113.0, s), 1.25, 3.7, [], low, 1.5), 0.3, 190 + s, fine=0.9))
    P.append(corrode(S.floor(83, 113, 3.7, lambda d: 1.25, [], low), 0.3, 192, fine=0.9))
    for s in (-1, 1):
        for y in (5.4, 7.6):
            for a in np.arange(73.2, 81.0, 2.5): w = W(a + 1.2, y) - 3.4 - 0.35; P.append(Y.grating(min(w, 1.5), 2.45).T(s * (3.4 + min(w, 1.5) / 2), y - 0.02, zd(a + 1.2))); P.append(bar((s * 3.4, y - 0.05, zd(a)), (s * (W(a, y) - 0.05), y - 0.05, zd(a)), 0.2, 0.1, k, 2))
            P += Y.rail([(s * 3.4, y, zd(73.4)), (s * 3.4, y, zd(80.8))], 200 + s + int(y), 0.35)
        P += Y.ladder((s * 4.0, 1.3, zd(74.6)), (s * 4.0, 5.4, zd(76.0)), 0.6)
    P += Y.pipes(66, 82, ((8.4, 6.6, 0.14), (8.6, 5.6, 0.09), (8.2, -6.4, 0.14), (4.0, 6.8, 0.1)), (68.5, 79.0))
    P += Y.cables(r, 16, 60, 88, 5.4, lambda d: ud(d) - 0.2) + Y.cables(r, 14, 98, 112, 5.0, lambda d: md(d) - 0.2)
    # silt and wreckage along the low side
    for a, b, y, h, dp in ((54, 64, 1.3, 2.8, 1.5), (65.5, 81.5, 1.3, 3.2, 1.6), (83.5, 96, 1.3, 3.0, 1.6), (98, 112, 1.5, 3.2, 1.5), (98, 112, TW + 0.05, 7.4, 1.0)):
        w = lambda d, h=h: W(d, h) - 0.3; P.append(Y.wedge(a, b, y, w, 230 + int(a), dp, -1))
        for _ in range(9): m = box(r.uniform(0.4, 1.7), 0.05, r.uniform(0.1, 0.8), (C["wood"], g, k)[r.integers(3)]).R(r.normal(0, 0.1), r.uniform(0, 6), 0); P.append(m.R(0, 0, -math.pi / 2).T(-(w((a + b) / 2) - r.uniform(0.5, 1.1)), y + r.uniform(0.4, 2.2), zd(r.uniform(a + 1, b - 1))))
    for _ in range(8): T.put("tyre", r.uniform(99, 111), -(W(105, 3) - 1.5), 2.2 + r.uniform(0, 1.6), r.uniform(0, 6), rz=-math.pi / 2)
    return P


def middle(T, r):
    """The collapsed stretch: the low side flat on the sand, the upper side fallen across it."""
    g = lambda p: np.maximum(B0 - 1 - dist(p), dist(p) - B1 + 1) + 5 * (fbm(p, 0.28, 8, 3) - 0.5)
    lo = Y.hull(B0 - 4, B1 + 4, 0.24, 61, cut=lambda p, s: g(p) if s < 0 else 0 * p[:, 0] + 1, cell=2.4)[0]; P = [lo] + [m for i, m in enumerate(S.frames(B0, B1, lambda d: 1.7, lambda d: 8.0 + 1.5 * math.sin(d * 1.3), 0.85, C["black"], 0.28)) if i % 2 == 0]
    return P


def heap(T, r):
    """On the sand (she lies on her starboard side: the decks face -x)."""
    P = []; k, g = C["black"], C["grey"]; T0 = Things(L, None, None)                          # (T0: fittings that are not kept)
    up = Y.hull(B0 + 2, B1 - 2, 0.28, 62, cut=lambda p, s: np.maximum(B0 + 5 - dist(p), dist(p) - B1 + 5) + 6 * (fbm(p, 0.25, 9, 3) - 0.5) if s > 0 else 0 * p[:, 0] + 1, cell=2.2)[1]
    v = up.v; q = v[:, 1] - 2.0; up.v = np.stack([-1.5 - q * 0.93, 1.1 + 0.36 * (8.4 - np.abs(v[:, 0])) + 0.32 * q + 0.8 * fbm(v, 0.15, 66, 2), v[:, 2]], 1); up.f = up.f[v[up.f][:, :, 1].min(1) > 1.6]; P.append(up)
    # the bridge tower, thrown down on its side with its windows open
    twr = keep(bridge(T, 60)); twr.v[:, 1] -= md(50); twr.v[:, 2] -= zd(53.5); twr.R(0, 0, 1.18).R(0, 0.42, 0).T(-9.0, 0, zd(48.0)); twr.v[:, 1] -= np.percentile(twr.v[:, 1], 1.0) + 1.2; P.append(twr)
    # the engineers' house, fallen from the deck and leaning on its own roof; its washplaces beside it
    h = keep(house_aft(T0, 0.0, 2.5)); h.v[:, 2] -= zd(81); h.v[:, 1] += (fbm(h.v, 0.2, 71, 2) - 0.5) * 1.6 * (h.v[:, 1] / 2.5); h.R(0, 0, 0.36).R(0, -0.16, 0).T(-16.2, 0, zd(81.0)); h.v[:, 1] -= np.percentile(h.v[:, 1], 1.0) + 0.5; P.append(h)
    for d, x, a in ((90.6, -16.0, 0.4), (91.4, -14.6, 1.6)): T.put("liner_bath", d, x, 0.05, a, rz=0.2)
    for d, x, a in ((73.0, -19.5, 0.4), (76.5, -20.5, 2.0), (88.0, -20.0, 4.0)): T.put("cowl", d, x, 0.35, a, rz=1.45)
    # funnel, masts, booms
    P.append(keep(Y.funnel(L / 2, 0, 1.55, 1.75, 8.2, 0, rot=0.2)).R(0, 0, 1.5).R(0, 0.45, 0).T(-15.5, 1.25, zd(66.0)))
    for d, w, ln, x0, st in ((35.5, 0.3, 27.0, -7.0, 41), (98.5, -0.32, 24.0, -11.5, 42)):
        q, p = -math.cos(w), math.sin(w); n = 12; at = lambda t, h=0.0: np.array([x0 + t * q, 0.5 + h, zd(d) + t * p]); P.append(Y._pole([at(ln * i / n, 0.06 * math.sin(2 * i)) for i in range(n + 1)], np.linspace(0.42, 0.2, n + 1), C["buff"], 11))
        c = at(ln * 0.62); P += [F(box(0.5, 0.24, 3.8, g)).R(0, w, 0).T(*c), F(box(1.6, 0.12, 1.8, g)).R(0, w, 0).T(*(c + [0, 0.2, 0]))]; P += [Y.boom(at(2.5, 0.5), at(13, -0.1) + [0, 0, s * 5.2], 0.17) for s in (-1, 1)]
    for a in (37.0, 41.5): P.append(Y.boom((-3.0, 4.6, zd(a)), (-12.5, 0.5, zd(a + 5.5)), 0.18))                      # booms leaning from the wreck to the sand
    for x, d, a in ((-9.5, 37.5, 0.5), (-13.0, 93.5, 1.2), (-15.5, 100.0, 2.4)): T.put("winch", d, x, 0.12, a, rz=0.12)
    T.put("anchor", 92.0, -17.0, 0.5, 0.6, rx=-1.45)
    P.append(tube([(-6.5, 0.7, zd(6)), (-9, 0.12, zd(4)), (-12, 0.1, zd(5.5)), (-14, 0.1, zd(2)), (-18, 0.05, zd(1))], 0.14, k, seg=6))
    P += [F(box(0.12, 1.0, ln, g)).R(0, w, t).T(x, y, zd(d)) for x, y, d, ln, w, t in ((-8, 0.3, 43, 8, 0.3, 0.4), (-11, 0.25, 32, 6, -0.6, 1.1), (-14, 0.2, 104, 7, 0.9, 0.7))]
    P += Y.scraps(r, 30, 26, 58, (-9, 4.5), 260, 0.5, (1.2, 4.2), ("hull", "deck", "sup"), 1.0) + Y.scraps(r, 24, 60, 122, (-15, 3.0), 300, 0.4, (1.0, 3.2), ("sup", "hull", "deck"), 0.7) + Y.scraps(r, 6, 4, 26, (-15, 2), 340, 0.4, (0.8, 2.2), ("hull",), 0.6)
    return P


OUT = ("windlass", "bitts", "winch", "cowl", "anchor", "boat", "door", "window", "capstan")


def wreck():
    Y.mode(False); r = np.random.default_rng(1942)
    lb, la, lm, sand = Lay(L, math.radians(-76), 0.07, 14, 300, warp=0.1), Lay(L, math.radians(-81), -0.03, 90, 320, warp=0.12), Lay(L, math.radians(-88), 0.02, 40, 340, warp=0.35), Lay(L, 0, 0, 45, 360, warp=0)
    Tb, Ta, Tm = Things(L, lb, lb.turn, OUT), Things(L, la, la.turn, OUT), Things(L, sand, sand.turn, OUT)
    b, a, i, m, h = keep(bow(Tb, r)), keep(after(Ta, r)), keep(inside(Ta, r)), keep(middle(Tm, r)), keep(heap(Tm, r))
    for q, lay, dep in ((b, lb, 1.1), (a, la, 1.1), (m, lm, 0.6)): lay.rest(q.v[(q.v[:, 1] < MD) & (np.abs(q.v[:, 0]) < 8.4)], dep)
    lb.to, la.to, lm.to = (3.4, 1.0), (4.0, 0.0), (4.6, 0.0); b.v, a.v, i.v, m.v = lb(b.v), la(a.v), la(i.v), lm(m.v)
    for n, q in (("bow", b), ("after", a), ("inside", i), ("middle", m), ("heap", h)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return b, a, i, m, h, (Tb, Ta, Tm)


# ── As in 1941 ───────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1941); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = Y.hull(0.02, L - 0.02, 0, 21, cell=3.0) + fore(T, r) + aft(T, r) + bridge(T) + amidships(T, r)
    P.append(Y.level(FCE, I0, md)); P.append(Y.level(I1, PO, md)); P += derricks(T, FM, 27.0) + derricks(T, AM, 24.0)
    for a, b, w in HATCH: P += Y.coaming(a, b, w, md((a + b) / 2), 0.95)
    P += Y.ports(5, FCE, lambda d: md(d) + 1.3, 2.6, 0.17) + Y.ports(57, 89, lambda d: md(d) + 1.2, 2.9, 0.17) + Y.ports(109.5, 121, lambda d: md(d) + 1.2, 2.4, 0.17)
    P += [cyl(0.05, 0.05, 6.0, C["buff"], seg=5).T(0, ud(1), zd(0.9)), cyl(0.05, 0.05, 4.0, C["buff"], seg=5).T(0, ud(L), zd(L - 1.4)), tube([(0, md(FM) + 26.5, zd(FM)), (0, md(AM) + 23.5, zd(AM))], 0.02, C["black"], seg=3), tube([(0, md(FM) + 17, zd(FM)), (0, ud(2), zd(1.6))], 0.03, C["black"], seg=3)]
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
