"""
The Fujikawa Maru, whole as an aircraft transport (mode(True)) or as the wreck, upright in Chuuk Lagoon. Used by Q1473175_fujikawa_maru.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile after her recognition silhouette and a wartime photograph (camouflage): masts at 29 and 106 m, goalposts at 44 and 92 m, the tall house
between; the wreck after divers' accounts and a briefing drawing. Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q, qmul
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall, tear, refine
from yardkit import Yard, Lay, keep, diesel, screw, gun

L, B, MD, WL = 132.5, 17.8, 12.0, 7.9
T1, T2 = 9.2, 6.3                                                   # the two 'tween decks
FCE, PO, H0, H1 = 16.0, 118.0, 54.0, 80.5; FM, AM, G1, G2 = 29.0, 106.0, 44.0, 91.6
HATCH = [(17.6, 25.2, 3.0), (32.0, 41.0, 3.6), (46.6, 52.6, 3.4), (83.0, 89.4, 3.4), (94.4, 103.0, 3.6), (109.0, 116.0, 3.0)]
CAS = (64.5, 79.0, 3.0)
C_NEW = dict(hull=(0.45, 0.5, 0.55), low=(0.33, 0.1, 0.08), deck=(0.36, 0.29, 0.22), sup=(0.5, 0.55, 0.6), buff=(0.46, 0.5, 0.54), black=(0.05, 0.05, 0.055), grey=(0.4, 0.43, 0.46), wood=(0.45, 0.35, 0.24), fun=(0.45, 0.5, 0.55), brass=(0.58, 0.45, 0.2), plane=(0.6, 0.61, 0.55))
C_OLD = dict(hull=(0.52, 0.47, 0.4), low=(0.46, 0.38, 0.31), deck=(0.5, 0.43, 0.35), sup=(0.58, 0.54, 0.47), buff=(0.52, 0.46, 0.38), black=(0.44, 0.36, 0.29), grey=(0.5, 0.45, 0.38), wood=(0.38, 0.3, 0.21), fun=(0.45, 0.4, 0.34), brass=(0.45, 0.4, 0.26), plane=(0.5, 0.5, 0.4))
Y = Yard(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: 6.8 * np.clip(1 - np.asarray(y, float) / 15.4, 0, 1) ** 1.25, rise=(0.89, 0.985, 8.0), sheer=(1.6, 0.8), ent=(30, 19), entp=(1.05, 0.6), enty=(2.5, 13.5),
         run=(0.72, 2.2, 0.3, 0.5), runy=(5.2, 11.6), bilge=(4.8, 1.8), full=(1.8, 8.0), end=7.0, rows=[0, 1.4, 2.9, 4.4, 5.9, 7.4, 8.9, 10.4, 11.9, 16.4], plate=6.6)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
md = lambda d: float(Y.deck_at(d)); fd = lambda d: md(d) + 2.4; t1 = lambda d: T1 + 0.7 * (md(d) - MD); t2 = lambda d: T2 + 0.5 * (md(d) - MD)
raised = lambda d: d < FCE or d > PO
Y.top = lambda d: fd(d) + (0.95 if d < 10 else 0.05) if raised(d) else md(d) + (1.1 if d < H0 - 1 or d > H1 + 12 else 0.05)
A, B2, C2, BR, TOP = 12.0, 14.6, 17.1, 19.6, 22.0                      # the levels of the house
def livery(d, y):
    p = np.stack([np.asarray(d, float), np.asarray(y, float) * 1.6, 0 * np.asarray(d, float)], 1); n = fbm(p, 0.055, 38, 2); c = np.array(C["hull"])[None] * np.where(n > 0.56, 1.45, np.where(n < 0.45, 0.5, 0.92))[:, None] if Y.NEW else np.tile(C["hull"], (len(p), 1))
    return np.where((np.asarray(y) < WL - 1.2)[:, None], C["low"], c)
Y.livery = livery


def platform(d, y, r, h, out):
    """A round gun platform on its drum, with its rail."""
    P = [F(cyl(r, r, 0.22, C["grey"], seg=24)).T(0, y + h, zd(d)), F(cyl(1.0, 1.2, h, C["grey"], seg=14)).T(0, y, zd(d))] + [tube([(0.82 * r * math.sin(a), y, zd(d) + 0.82 * r * math.cos(a)), (0.92 * r * math.sin(a), y + h, zd(d) + 0.92 * r * math.cos(a))], 0.07, C["grey"], seg=5) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
    return P + Y.rail([(0.96 * r * math.sin(a), y + h + 0.2, zd(d) + out * -0.96 * r * math.cos(a)) for a in np.linspace(-2.5, 2.5, 13)], 33 + int(d), 0.4)


def ends(T, r):
    """Forecastle and poop with the two old 6-inch guns, windlass, anchors, stern frame."""
    P = [Y.level(0.5, FCE, fd, seed=31, rot=0.07), Y.level(PO, L - 0.3, fd, seed=36, rot=0.08, less=0.08)]
    for d, x in ((FCE, 4.4), (PO, 3.6)): P.append(Z(S.cross(d, md(d), fd(d), [] if Y.NEW else [(-x, -x + 0.95, md(d) + 0.2, fd(d) - 0.3), (x - 0.95, x, md(d) + 0.2, fd(d) - 0.3)], C["hull"]), 0.07, 32 + int(d)))
    P += platform(11.8, fd(11.8), 3.0, 1.0, 1) + platform(122.0, fd(122), 2.7, 1.0, -1) + [gun(C, 7.3, 0.17, 0.09, True).R(0, 0.12 if not Y.NEW else 0, 0).T(0, fd(11.8) + 1.2, zd(11.8)), gun(C, 7.3, 0.17, 0.09, True).R(0, math.pi + (0.3 if not Y.NEW else 0), 0).T(0, fd(122) + 1.2, zd(122))]
    T.put("capstan", 6.2, 0.0, fd(6.2), 0.0, s=0.75)
    for s in (-1, 1):
        P += Y.rail(Y.edge(9.6, FCE, fd, s, n=5), 34 + s, 0.45) + Y.rail(Y.edge(PO + 0.2, L - 2.0, fd, s, n=9), 38 + s, 0.4); T.put("bitts", 4.4, s * (W(4.4, 14.5) - 0.6), fd(4.4), 0.0, s=0.8); T.put("bitts", 125.6, s * (W(125.6, 14) - 0.7), fd(125.6), 0.0, s=0.8)
        T.put("winch", 7.6, s * 1.9, fd(7.6), 0.0 if s > 0 else math.pi, s=0.7); T.put("anchor", 6.6, s * (W(6.6, 10.6) + 0.26), 8.7, 0.0, s=0.9); P.append(tube([(s * 1.9, fd(7.4) + 0.6, zd(7.2)), (s * 1.7, fd(6) + 0.1, zd(5.8)), (s * 1.9, fd(4.8) + 0.05, zd(4.8))], 0.1, C["black"], seg=5))
        P.append(F(lathe([(0.34, -0.1), (0.5, 0), (0.34, 0.12)], C["black"], seg=12)).R(0, 0, math.pi / 2).T(s * (W(6.6, 12.2) + 0.02), 12.2, zd(6.6)))
        if not Y.NEW: T.put("liner_telegraph", 14.2 if s > 0 else 119.0, s * 2.6, fd(14.2 if s > 0 else 119), 0.6 * s, s=0.9)
    k = C["low"]; P += [F(box(0.5, 7.2, 0.7, k)).T(0, 0.3, zd(120.6)), F(box(0.5, 8.6, 0.6, k)).T(0, 0.2, zd(126.0)), F(box(0.5, 0.5, 6.0, k)).T(0, 0.0, zd(123.2)), F(cyl(0.32, 0.6, 2.6, k, seg=12)).R(math.pi / 2, 0, 0).T(0, 3.1, zd(120.2)), screw(2.6, 4, C["brass"]).T(0, 3.1, zd(122.8))]
    ru = [(0, 0.6), (3.0, 0.7), (3.2, 2.4), (2.8, 6.2), (1.7, 7.7), (0, 7.9)]; n = len(ru); v = [(e, y_, zd(126.4) - z) for e in (-0.17, 0.17) for z, y_ in ru]; f = [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)] + [t for i in range(n) for j in [(i + 1) % n] for t in ((i, n + i, j), (j, n + i, n + j))]; P.append(F(Mesh(v, f, k)))
    return P


def goalpost(T, d, h, w, mast=False):
    """Kingposts joined by a beam, their house and winches, with or without the pole mast between them; four booms."""
    y = md(d); P = [F(box(2 * w + 2.0, 2.2, 3.2, C["sup"]), 1.4).T(0, y - 0.05, zd(d)), F(box(2 * w + 3.0, 0.12, 4.0, C["deck"]), 1.4).T(0, y + 2.15, zd(d))] if mast else []
    if mast: P += Y.mast(d, y + 2.1, y + 2.1 + h, 0.52, 0.0, tree=(11.0, 2.4))
    else: P += [m for s in (-1, 1) for m in [Y._pole([(s * w, y - 0.1 + (h + 0.1) * k, zd(d)) for k in np.linspace(0, 1, 7)], np.linspace(0.42, 0.34, 7), C["buff"], 11)] + Y.ladder((s * (w + 0.0), y + 0.3, zd(d) + 0.56), (s * (w + 0.0), y + h - 0.6, zd(d) + 0.5), 0.4)] + [F(box(2 * w + 0.4, 0.55, 0.6, C["buff"])).T(0, y + h - 1.0, zd(d)), F(box(2.6, 0.14, 1.2, C["buff"])).T(0, y + h - 0.4, zd(d))] + [tube([(s * w, y + h, zd(d)), (s * (w + 0.5), y + h + 0.9, zd(d))], 0.09, C["buff"], seg=5) for s in (-1, 1)]
    foot = y + (3.0 if mast else 1.4); top = y + (13.0 if mast else h - 0.5); reach = 10.5 if mast else 8.4; u = 2.1 if mast else w
    for s in (-1, 1):
        for e in (-1, 1):
            if not mast and e * (d - 67) > 0: continue
            down = not Y.NEW and (s * e > 0); a = np.array([s * u, foot, zd(d + 0.8 * e)]); b = np.array([s * (u + (1.9 if down else 0.3)), y + (1.35 if down else 2.4 if Y.NEW else 1.6), zd(d + reach * e)]); P.append(Y.boom(a, b, 0.17))
            if Y.NEW: P.append(tube([b, (s * 1.0, top, zd(d))], 0.026, C["black"], seg=3))
            T.put("winch", d + (2.8 if mast else 2.0) * e, s * (2.6 if mast else 1.9), y, math.pi / 2, s=0.92)
        if mast and Y.NEW: P += [tube([(s * 2.2, y + 13.0, zd(d)), (s * (W(d, MD) - 0.1), y + 1.0, zd(d + q))], 0.03, C["black"], seg=3) for q in (-2.6, 0.4, 3.2)]
    return P


def decks(T, r):
    P = [Y.level(FCE, PO, md, HATCH + ([] if Y.NEW else [CAS]), 0.1, 22)]
    for a, b, w in HATCH: P += Y.coaming(a, b, w, md((a + b) / 2), 1.0)
    P += goalpost(T, FM, 21.0 if Y.NEW else 15.8, 2.6, True) + goalpost(T, AM, 20.0 if Y.NEW else 14.6, 2.6, True) + goalpost(T, G1, 13.0, 3.2) + goalpost(T, G2, 13.0, 3.2)
    for s in (-1, 1):
        for d in (27.0, 55.0, 90.6, 107.6): T.put("bitts", d + (0.5 if d < 50 else 0), s * (W(d, MD) - 0.85), md(d))
        for d in (30.6, 104.4): T.put("cowl", d, s * 4.4, md(d), 0.0, s=1.05)
        if not Y.NEW: P += Y.rail([(s * (W(d, MD) - 0.1), md(d), zd(d)) for d in np.linspace(H0, H1 + 11, 9)], 41 + s, 0.55)
    return P


def curve_front(P, T, a, x, bulge, n0):
    """The front of the house, rounded: the walls and the windows already placed near it move out."""
    g = lambda q: bulge * (1 - np.clip(np.abs(q) / x, 0, 1) ** 2.2)
    for m in P: k = np.clip(1 - (dist(m.v) - a) / 3.0, 0, 1) * (dist(m.v) < a + 3.0); m.v[:, 2] += g(m.v[:, 0]) * k
    E = T.I.get("window", [])
    for i in range(n0, len(E)):
        e = E[i]
        if L / 2 - e[2] < a + 0.1 and abs(e[0]) < x - 0.05: yaw = math.atan2((float(g(e[0] - 0.1)) - float(g(e[0] + 0.1))), 0.2); E[i] = (e[0], e[1], e[2] + float(g(e[0])) + 0.02, qmul(_q(yaw, 1), e[3]), e[4])
    return P


def house(T, r):
    """Four storeys, stepped aft; on the wreck the bridge is mostly gone and the third storey torn."""
    P = []; new = Y.NEW; w = (0.6, 0.7, 1.5, 2.0); hole = [] if new else [CAS]
    up = lambda y, seed, k=1.0: (lambda p: (p[:, 1] - y) - k * 5.0 * np.clip(fbm(p, 0.2, seed, 3) - 0.36, 0, 1))
    for i, (y0, y1, x, a, b, doors) in enumerate(((A, B2, 7.2, H0, H1, (58.0, 66.0, 74.0)), (B2, C2, 6.2, H0 + 0.4, H1 - 2.5, (60.0, 71.0)), (C2, BR, 5.4, H0 + 0.8, 68.5, (63.0,)), (BR, TOP, 4.9, H0 + 1.2, 60.4, ()))):
        n0 = len(T.I.get("window", [])); Q = Y.house(T, a, b, x, y0, y1, w if i < 3 else (0.8, 0.85, 1.45, 1.25), doors, (0.62, 0.72, 1.5, 1.7) if i < 3 else (0.78, 0.9, 1.45, 1.02), (-3.0, 3.0) if i < 2 else (0.0,), rot=0.07, seed=60 + 10 * i); Q = curve_front(Q, T, a, x, 1.7, n0)
        if not new and i == 3: Q = [corrode(m, 0.1, 100 + k, cut=up(BR + 0.5, 104 + k, 0.7), fine=0.7) for k, m in enumerate(Q)]
        if not new and i == 2: Q = [corrode(m, 0.05, 110 + k, cut=lambda p: 1.2 - np.hypot((dist(p) - 56.5) / 3.4, (p[:, 1] - 19.4) / 1.8) + 0.8 * (fbm(p, 0.5, 7, 2) - 0.5) - 6 * (p[:, 0] > 1.5), fine=0.7) for k, m in enumerate(Q)]
        P += Q; ex = 8.75 if i == 0 else 7.3 if i == 1 else 6.4; e = b + (0.6 if i else 1.4)
        fl = S.floor(a - 0.3, e, y1, lambda d: min(ex, W(d, MD) - 0.02), ([CAS] if y1 < C2 + 0.1 and not new else []) + ([] if new or i > 2 else [(61.0, 63.4, -4.9, -3.7)]), C["deck"] if i < 3 else C["sup"])
        fl = curve_front([fl], T, a - 0.3, ex, 1.7, 10 ** 9)[0]
        if i == 3 and not new: continue
        P.append(corrode(fl, 0.16 if i == 2 else 0.08, 120 + i, fine=1.0) if not new else fl)
        if not new: P += Y.beams(a + 1, e - 0.5, y1, 1.7, 0.18, holes=[CAS] if y1 < C2 + 0.1 else [], x=lambda d, ex=ex: min(ex, W(d, MD)) - 0.1)
        if i < 3:
            for s in (-1, 1): P += Y.rail([(s * (ex - 0.1), y1, zd(d)) for d in np.linspace(a + 1, e - 0.2, 8)], 130 + s + 3 * i, 0.45); P += [F(box(0.1, y1 - y0, 0.12, C["sup"])).T(s * (ex - 0.12), y0, zd(d)) for d in np.arange(a + 1.4, e - 0.3, 3.2)] if i < 2 else []; P += Y.ladder((s * (x + 0.7), y0, zd(b - 4.4)), (s * (x + 0.7), y1, zd(b - 2.4)), 0.7)
    for s in (-1, 1):
        if new: P += [F(box(3.4, 1.05, 0.06, C["sup"])).T(s * 7.0, BR, zd(H0 + 1.2)), box(0.06, 1.05, 3.8, C["sup"]).T(s * 8.7, BR, zd(H0 + 3.1)), box(3.4, 0.1, 3.8, C["deck"]).T(s * 7.0, BR - 0.08, zd(H0 + 3.1)), tube([(s * 8.6, BR - 0.05, zd(H0 + 3.6)), (s * 7.2, C2 + 0.1, zd(H0 + 3.6))], 0.09, C["sup"], seg=5)]
        for d in (66.0, 74.5):
            P += [F(tube([(s * 6.9, C2, zd(d + e)), (s * 7.0, C2 + 1.8, zd(d + e)), (s * 7.4, C2 + 2.9, zd(d + e)), (s * 8.7, C2 + 3.2, zd(d + e))], 0.11, C["sup"], seg=6), 1.3) for e in (-2.7, 2.7) if new or (d + e) * (2 + s) % 5 > 1.2]
            if new: T.put("boat", d, s * 8.1, C2 + 1.75, 0.0, s=0.95); P += [tube([(s * 8.4, C2 + 3.15, zd(d + e)), (s * 8.2, C2 + 2.0, zd(d + e * 0.9))], 0.025, C["black"], seg=3) for e in (-2.7, 2.7)]
        for d in (69.6, 77.4): T.put("cowl", d, s * 3.9, C2, 0.0, s=1.1)
        P += [F(cyl(1.25, 1.25, 0.9, C["grey"], seg=16, caps=False), 1.0).T(s * 4.4, BR if new else BR - 0.02, zd(66.4)), cyl(0.12, 0.2, 1.0, C["black"], seg=8).T(s * 4.4, BR, zd(66.4)), box(0.3, 0.3, 0.9, C["black"]).T(s * 4.4, BR + 0.95, zd(66.4)), tube([(s * 4.4, BR + 1.1, zd(66.2)), (s * 4.4, BR + 2.0, zd(64.7))], 0.05, C["black"], seg=6)]                       # light AA guns near the bridge
    if new:
        P += Y.funnel(67.0, C2, 2.1, 2.7, 8.6, 0.5, ((7.6, 8.6, C["black"]),)); P += [box(2 * CAS[2], 0.1, 7.5, C["deck"]).T(0, C2 + 0.9, zd(75.0))]; T.put("skylight", 75.2, 0.0, C2 + 0.95, 0.0, s=1.05); T.put("binnacle", H0 + 3.2, 0.0, TOP + 0.05, 0.0)
        P += Y.mast(60.0, TOP, TOP + 6.5, 0.16, 0.0, tree=(4.6, 1.3), rungs=False)
    else:                                                                                                  # the foot of the funnel, the open skylight, telegraph and wheel post on the boards of the bridge
        f = keep(Y.funnel(67.0, C2, 2.1, 2.7, 3.2, 0, rot=0.2, pipe=False)); P.append(corrode(f, 0.05, 140, cut=lambda p: p[:, 1] - C2 - 1.0 - 4 * np.clip(fbm(p, 0.35, 141, 2) - 0.4, 0, 1), fine=0.7))
        P += [F(box(0.1, 0.9, CAS[1] - 71.0, C["sup"])).T(s * CAS[2], C2, zd((71 + CAS[1]) / 2)) for s in (-1, 1)] + [F(box(2 * CAS[2], 0.9, 0.1, C["sup"])).T(0, C2, zd(d)) for d in (71.0, CAS[1])] + [F(box(0.12, 0.14, CAS[1] - 71.0, C["sup"])).T(0, C2 + 0.86, zd((71 + CAS[1]) / 2))] + [box(2 * CAS[2], 0.12, 0.12, C["sup"]).T(0, C2 + 0.84, zd(d)) for d in (73.0, 75.0, 77.0)]
        T.put("liner_telegraph", 57.0, 1.7, BR + 0.02, math.pi); P += [cyl(0.13, 0.15, 1.05, C["brass"], seg=9).T(0.2, BR, zd(57.2)), F(box(1.6, 0.9, 0.7, C["wood"]), 0.9).T(-2.6, BR, zd(59.2)), F(box(0.7, 1.1, 0.7, C["grey"]), 0.8).T(0, BR, zd(59.8))]                                # and the memorial stone of 1974
    return P


# ── Inside ───────────────────────────────────────────────────────────────────
def zero(k, cut=True):
    """The body of a Zero fighter, engine and propeller off, its cockpit open; nose to +z, centre at the origin."""
    from airkit import Plane
    p = Plane(length=7.9, span=12, fus_w=1.12, fus_h=1.5, fus_y=0.0, wing_z=-2.2, root_chord=2.5, tip_chord=1.2, wing_y=-0.45, tail_z=-7.0, tail_span=4.5, tail_chord=1.35, fin_h=1.35, fin_chord=1.5, skin=C["plane"], nose=0.0, upsweep=0.45)
    st = np.array([(-0.35, 0.55, 0.58, 0.0), (-1.1, 0.57, 0.68, 0.0), (-1.75, 0.55, 0.74, 0.02), (-2.75, 0.52, 0.72, 0.03), (-3.75, 0.45, 0.66, 0.05), (-5.0, 0.32, 0.5, 0.1), (-6.4, 0.17, 0.31, 0.18), (-7.7, 0.03, 0.09, 0.24)]); n = 14; a = 2 * math.pi * np.arange(n) / n
    v = np.array([(w * math.sin(t), c + h * math.cos(t), z) for z, w, h, c in st for t in a]); f = Mesh(v, [t for i in range(len(st) - 1) for q in range(n) for u in [(q + 1) % n] for t in ((i * n + q, (i + 1) * n + q, i * n + u), (i * n + u, (i + 1) * n + q, (i + 1) * n + u))], C["plane"])
    near = lambda v: (np.abs(v[:, 2] + 2.75) < 1.3) & (v[:, 1] > 0.0); f = refine(f, 0.42, near); f = tear(f, lambda v: 1.0 - np.hypot((v[:, 2] + 2.75) / 1.05, v[:, 0] / 0.43) - 8 * (v[:, 1] < 0.12), thick=0.03)
    f = corrode(f, 0.06, 400 + k, cell=2.0, fine=0.7, thick=0.02, size=1.1); P = [f]; g = C["black"]
    P += [cyl(0.5, 0.5, 0.05, g, seg=16).R(math.pi / 2, 0, 0).T(0, 0, -0.42), box(0.44, 0.05, 0.42, C["plane"]).T(0, -0.28, -3.05), box(0.44, 0.62, 0.05, C["plane"]).R(-0.2, 0, 0).T(0, -0.26, -3.28), box(0.8, 0.42, 0.05, g).T(0, 0.02, -1.95)] + [cyl(0.06, 0.06, 0.07, C["brass"], seg=7).R(math.pi / 2, 0, 0).T(x, y, -1.99) for x in (-0.27, -0.13, 0.0, 0.13, 0.27) for y in (0.16, 0.31)] + [cyl(0.02, 0.02, 0.55, g, seg=5).T(0, -0.5, -2.5), box(0.9, 0.05, 1.9, g).T(0, -0.52, -2.7)]
    return p, None, keep(P)


def aircraft(r):
    """Hold 2: the bodies of Zeros and a Claude, wings, tails, engines, cowlings, propellers."""
    P = []; low = 1.35; pl, _, _ = zero(0); col = C["plane"]
    for k, (d, x, y, w, rz, rx) in enumerate(((36.4, -2.3, low + 0.85, 0.12, 0.2, 0.0), (36.6, 1.4, low + 0.85, math.pi - 0.2, -0.35, 0.0), (35.2, 5.0, low + 0.85, 0.35, 0.5, 0.0), (37.2, -0.4, low + 2.15, 0.5, -0.25, 0.09), (36.4, 5.6, T2 + 0.72, 0.06, 0.25, 0.0), (36.2, -5.7, T2 + 0.72, math.pi + 0.08, -0.2, 0.0))): f = zero(k)[2]; P.append(f.T(0, 0, 3.9).R(rx, 0, rz).R(0, w, 0).T(x, y, zd(d)))
    for k, (d, x, y, w, t) in enumerate(((33.4, -5.2, low + 0.3, 0.3, 0.1), (39.4, 5.0, low + 0.35, 2.6, -0.12), (34.2, 1.6, low + 1.7, 1.2, 0.3), (38.2, -5.0, low + 0.55, 1.9, 0.45))):          # wing panels, one leaning on the side
        m = pl.surface(0.0, 4.6, 0.0, 0.0, 2.4, 1.25, 0.15, 0.11, 0.35, 0.0, col, ns=7); m = corrode(m, 0.16, 430 + k, cell=1.2, fine=0.6, thick=0.02, size=1.0); m.v -= m.v.mean(0); P.append(m.R(0, w, t).T(x, y, zd(d)))
    for k in range(9):                                                                                                                    # radial engines, two rows of seven
        d, x, y = [(33.2, -1.0, low), (33.8, 0.8, low), (40.2, -2.0, low), (40.0, 2.6, low), (33.4, 4.6, T2 + 0.05), (34.8, -7.0, T2 + 0.05), (39.6, 6.6, T2 + 0.05), (40.2, -6.4, T2 + 0.05), (40.6, 0.4, low)][k]; e = [cyl(0.3, 0.3, 0.75, C["grey"], seg=12).R(math.pi / 2, 0, 0).T(0, 0, -0.37), lathe([(0.0, 0.55), (0.16, 0.5), (0.24, 0.1)], C["grey"], seg=9, axis="z")]
        for j in range(7 if k > 4 else 14): a = 2 * math.pi * j / 7 + (j >= 7) * math.pi / 7; e += [cyl(0.115, 0.1, 0.3, C["black"], seg=5).T(0, 0.27, 0.18 if j < 7 else -0.18).R(0, 0, a)]
        if k % 3 == 0: e.append(corrode(lathe([(0.56, -0.5), (0.61, -0.1), (0.6, 0.35), (0.52, 0.5)], col, seg=18, axis="z"), 0.12, 460 + k, cell=0.6, fine=0.3, thick=0.02, size=1.8))
        P.append(keep(e).R(r.uniform(-0.5, 0.2) - 0.5 * (k % 2), r.uniform(0, 6.28), 0).T(x, y + 0.55, zd(d)))
    for k in range(8): d, x, y = r.uniform(33, 40.4), r.uniform(-6.5, 6.5), low + 0.18; m = keep([m for s in (0, 1, 2) for m in [Mesh(np.array([(-0.05, 0.1, 0), (0.06, 0.1, 0.03), (0.13, 0.75, 0.02), (0.1, 1.3, 0), (0.0, 1.45, 0), (-0.09, 1.25, 0), (-0.1, 0.7, -0.02)]), [(0, 1, 2), (0, 2, 6), (6, 2, 3), (6, 3, 5), (5, 3, 4)], col).R(0, 0, s * 2.094)]]); m = merge([m, Mesh(m.v - [0, 0, 0.03], m.f[:, ::-1], m.c), cyl(0.12, 0.12, 0.26, C["grey"], seg=9).R(math.pi / 2, 0, 0)]); P.append(m.R(-math.pi / 2 + r.normal(0, 0.15), r.uniform(0, 6.28), 0).T(x, y + 0.25 * (k % 3), zd(d)))
    for k in range(10): P.append(lathe([(0.0, -1.15), (0.2, -0.95), (0.3, -0.4), (0.31, 0.3), (0.2, 0.9), (0.0, 1.15)], col, seg=10, axis="z").R(0, r.uniform(0, 6.28), 0).T(r.uniform(-6.5, 6.5), low + 0.28, zd(r.uniform(33, 40.5))))     # drop tanks
    for k in range(3): m = keep([pl.surface(0.0, s * 2.2, 0.0, 0.0, 1.35, 0.7, 0.1, 0.09, 0.3, 0.0, col, ns=5) for s in (-1, 1)] + [box(0.05, 1.1, 0.9, col).R(-0.25, 0, 0).T(0, 0.05, -0.4)]); m.v -= m.v.mean(0); P.append(m.R(0, r.uniform(0, 6), 1.2 * (k - 1)).T((-6.4, 3.6, 6.6)[k], low + (0.7, 0.75, 0.7)[k], zd((36.5, 39.4, 37.6)[k])))
    return P


def r2d2(P, x, y, d):
    """The air compressor of the workshop that divers call R2D2: a domed body, two gauges for eyes, bent pipes."""
    g, b = C["grey"], C["brass"]; Q = [lathe([(0.5, 0), (0.5, 0.1), (0.36, 0.16), (0.36, 0.55), (0.43, 0.6), (0.43, 1.05), (0.4, 1.1), (0.4, 1.3), (0.28, 1.48), (0.0, 1.55)], g, seg=18)] + [cyl(0.44, 0.44, 0.055, C["black"], seg=16).T(0, h, 0) for h in (0.7, 0.8, 0.9, 1.0)]
    for s in (-1, 1): Q += [lathe([(0.115, 0), (0.125, 0.05), (0.115, 0.17), (0.095, 0.17)], b, seg=14, axis="z").T(s * 0.15, 1.24, 0.37), cyl(0.1, 0.1, 0.06, (0.75, 0.8, 0.78), seg=14).R(math.pi / 2, 0, 0).T(s * 0.15, 1.24, 0.49), tube([(s * 0.34, 1.1, 0.2), (s * 0.55, 0.95, 0.25), (s * 0.55, 0.45, 0.25), (s * 0.35, 0.3, 0.2)], 0.055, g, seg=7)]
    Q += [cyl(0.075, 0.09, 0.34, b, seg=9).R(math.pi / 2, 0, 0).T(0, 0.98, 0.36), tube([(-0.12, 0.98, 0.6), (0.0, 0.98, 0.66), (0.2, 0.9, 0.62), (0.26, 0.6, 0.5)], 0.045, b, seg=7), lathe([(0.3, -0.05), (0.42, -0.05), (0.42, 0.05), (0.3, 0.05), (0.3, -0.05)], C["black"], seg=18, axis="x").T(-0.62, 0.62, 0), tube([(-0.4, 0.62, 0), (-0.66, 0.62, 0)], 0.05, g, seg=6)] + [tube([(-0.62, 0.62, 0), (-0.62, 0.62 + 0.36 * math.cos(a), 0.36 * math.sin(a))], 0.025, C["black"], seg=4) for a in np.linspace(0, 2 * math.pi, 5)[:-1]]
    P.append(keep(Q).R(0, 2.2, 0).T(x, y, zd(d)))


def inside(T, r):
    P = []; k, g, low, sup = C["black"], C["grey"], C["low"], C["sup"]; HX = [q for q in HATCH]; ER = (62.0, 80.0, 4.4)
    P.append(corrode(S.floor(10, 118, 1.3, lambda d: W(d, 1.5 if d < 104 else 2.6) - 0.06, [], low), 0.03, 81, fine=1.2))
    P.append(Y.level(9, 122, t1, HX + [ER], 0.07, 82)); P.append(Y.level(9, 118, t2, HX + [ER], 0.09, 83))
    P += Y.beams(FCE + 0.7, PO, md, 1.7, 0.3, holes=HX + [CAS]) + Y.beams(9.6, 121, t1, 1.8, 0.28, holes=HX + [ER]) + Y.beams(9.6, 117, t2, 1.8, 0.28, holes=HX + [ER])
    for d, hs in ((9.0, []), (30.0, [(-1.2, 1.2, 6.6, 8.8), (2.4, 4.6, 1.5, 3.6)]), (45.0, [(-1.4, 1.0, 6.6, 8.8), (-5.2, -3.4, 1.4, 3.6)]), (54.4, [(4.2, 5.2, 9.3, 11.2)]), (81.2, [(-7.0, -2.6, 2.0, 6.0), (3.6, 4.6, 9.3, 11.2)]), (92.6, [(-1.0, 1.4, 3.0, 5.6), (-1.2, 1.2, 6.6, 8.8)]), (106.4, [(-1.2, 1.2, 6.6, 8.8)]), (118.2, [(-1.0, 1.0, 9.4, 11.4)])): P.append(corrode(S.cross(d, 1.2 + float(Y.keel(d)), md(d) - 0.05, hs, low), 0.05, 86 + int(d), fine=1.1))
    P += S.frames(10, 61, lambda d: max(1.5, float(Y.keel(d)) + 0.5), lambda d: md(d) - 0.1, 0.95, k, 0.26) + S.frames(81.8, 121, lambda d: max(1.5, float(Y.keel(d)) + 0.5), lambda d: md(d) - 0.1, 0.95, k, 0.26, skip=lambda d, s: s < 0 and 82.2 < d < 89.2) + S.frames(62.4, 81, lambda d: 1.5, lambda d: md(d) - 0.1, 0.95, k, 0.24)
    P += aircraft(r)
    # ammunition of hold 1, drums and bottles of the others
    for _ in range(46): a, x = r.uniform(18, 28), r.uniform(-1, 1); y = r.choice([1.35, t2(22) + 0.05]); x *= (W(a, y + 1) - 1.0); x = math.copysign(max(abs(x), 3.4), x) if y > 5 else x; P.append(F(box(1.15, 0.32, 0.36, C["wood"]), 2).R(0, r.uniform(-0.4, 0.4), 0).T(x, y + 0.33 * r.integers(0, 2) * (abs(x) > 2), zd(a)))
    for _ in range(40): a = r.uniform(18, 28.5); x = r.uniform(-0.8, 0.8) * W(a, 2.0); P.append(lathe([(0.0, -0.32), (0.08, -0.32), (0.08, 0.05), (0.05, 0.22), (0, 0.32)], C["brass"], seg=7, axis="z").R(r.normal(0, 0.1), r.uniform(0, 6.28), 0).T(x, 1.42, zd(a)))
    for _ in range(24): a = r.choice([r.uniform(46.6, 53), r.uniform(94.5, 104.5)]); x = r.uniform(-0.85, 0.85) * W(a, 2.2); m = lathe([(0.0, 0), (0.29, 0.01), (0.31, 0.3), (0.29, 0.45), (0.31, 0.6), (0.29, 0.88), (0, 0.89)], g, seg=9); P.append((m.R(math.pi / 2, r.uniform(0, 6.28), 0).T(x, 1.62, zd(a)) if r.random() < 0.6 else m.T(x, 1.32, zd(a))))
    # engine room: the motor, three galleries, pipes, tanks, generators; the shaft and its tunnel
    P.append(diesel(6, 7.4, 11.0, C, 2.9).T(0, 1.3, zd(65.4))); P += [cyl(0.24, 0.24, 41, g, seg=10).R(math.pi / 2, 0, 0).T(0, 2.5, zd(98.8))] + [F(box(0.9, 1.2, 0.6, k)).T(0, 1.3, zd(d)) for d in np.arange(83, 117, 6.5)]
    for s in (-1, 1): P.append(corrode(wall(*S.side(s * 1.3, 81.2, 118.0, s), 1.3, 3.9, [(6.0, 1.2, 1.0, 1.9)], low, 1.7), 0.08, 190 + s))
    P.append(corrode(S.floor(81.2, 118, 3.9, lambda d: 1.3, [], low), 0.08, 192))
    for y, x0 in ((4.2, 2.4), (6.8, 2.6), (9.2, 2.9)):
        for s in (-1, 1):
            for a in np.arange(62.6, 79.5, 2.8): w = min(1.7, W(a + 1.3, y) - x0 - 0.4); P.append(Y.grating(w, 2.75).T(s * (x0 + w / 2), y - 0.02, zd(a + 1.35))); P.append(bar((s * x0, y - 0.05, zd(a)), (s * (W(a, y) - 0.05), y - 0.05, zd(a)), 0.2, 0.1, k, 2))
            P += Y.rail([(s * x0, y, zd(62.7)), (s * x0, y, zd(79.2))], 200 + s + int(y), 0.12); P += Y.ladder((s * (x0 + 0.9), (1.3, 4.2, 6.8)[int(y > 5) + int(y > 8)], zd(64.0 + 3 * (y > 5))), (s * (x0 + 0.9), y, zd(65.8 + 3 * (y > 5))), 0.65)
        P += [Y.grating(2 * x0, 1.3).T(0, y - 0.02, zd(d)) for d in (63.2, 78.9)]
    P += Y.pipes(61.5, 80, ((8.8, 6.9, 0.15), (8.9, 6.0, 0.09), (8.8, -6.9, 0.15), (6.3, -7.6, 0.1), (3.6, 7.6, 0.12), (3.7, -7.4, 0.1)), (66.0, 74.5)) + [F(lathe([(0, -1.6), (0.75, -1.55), (0.85, -1.4), (0.85, 1.4), (0.75, 1.55), (0, 1.6)], g, seg=14, axis="z")).T(x, 2.55, zd(d)) for x, d in ((6.2, 76.6), (-6.2, 76.6), (6.2, 72.6))] + [F(box(1.3, 0.6, 2.4, k)).T(x, 1.3, zd(d)) for x, d in ((6.2, 76.6), (-6.2, 76.6), (6.2, 72.6))]
    for x in (-5.4, 5.4): P += [F(box(1.3, 0.5, 4.4, k), 1.4).T(x, 1.3, zd(67.0)), F(box(0.95, 1.3, 2.4, g), 1.2).T(x, 1.8, zd(66.2)), F(lathe([(0.2, -0.75), (0.6, -0.7), (0.62, 0.6), (0.3, 0.75)], g, seg=14, axis="z")).T(x, 2.5, zd(68.4))] + [cyl(0.17, 0.17, 0.35, k, seg=9).T(x, 3.1, zd(65.3 + 0.6 * i)) for i in range(4)]
    P += [F(box(3.0, 1.9, 0.14, sup), 0.9).T(-4.6, 6.82, zd(62.5))] + [cyl(0.13, 0.13, 0.07, C["brass"], seg=11).R(math.pi / 2, 0, 0).T(-5.7 + 0.44 * i, 8.1 + 0.28 * (i % 2), zd(62.6)) for i in range(6)]                                       # the switchboard
    # the workshop, through a small door on the upper gallery (starboard): bench, vice, lathe, one bulb, and R2D2
    wy = T1; P.append(corrode(wall(*S.side(-4.9, 69.0, 77.0, 1), wy, MD - 0.05, [(3.0, 1.05, 0.85, 1.9)], sup, 1.3), 0.03, 210)); P += [corrode(wall((-W(d, 10.4) + 0.1, zd(d)), (-4.9, zd(d)), wy, MD - 0.05, [], sup, 1.4), 0.04, 211 + int(d)) for d in (69.0, 77.0)]; P.append(S.floor(69.0, 77.0, wy, lambda d: 8.6, [(69, 77, -4.9, 9)], C["deck"]))
    P += [F(box(0.8, 0.09, 5.2, C["wood"]), 1.2).T(-8.05, wy + 0.86, zd(73.4))] + [F(box(0.1, 0.86, 0.1, k)).T(-7.8, wy, zd(d)) for d in (71.0, 73.4, 75.8)] + [box(0.18, 0.2, 0.3, k).T(-7.8, wy + 0.95, zd(72.4)), tube([(-6.6, MD - 0.08, zd(73.0)), (-6.6, wy + 2.0, zd(73.0))], 0.012, k, seg=4), lathe([(0.02, 0.12), (0.05, 0.08), (0.055, 0.0), (0.03, -0.06), (0, -0.07)], (0.8, 0.8, 0.7), seg=9).T(-6.6, wy + 1.9, zd(73.0))]
    P += [box(r.uniform(0.04, 0.075), 0.06, r.uniform(0.2, 0.5), (g, C["brass"])[j % 2]).R(0, r.uniform(0, 6), 0).T(-8.05 + r.uniform(-0.25, 0.25), wy + 0.95, zd(r.uniform(71.2, 75.6))) for j in range(16)] + [F(box(0.6, 0.9, 1.9, g), 0.9).T(-5.4, wy, zd(75.6)), cyl(0.2, 0.2, 0.4, k, seg=10).R(math.pi / 2, 0, 0).T(-5.4, wy + 1.1, zd(74.9)), box(0.2, 0.3, 0.3, k).T(-5.4, wy + 0.88, zd(76.2))]; r2d2(P, -7.3, wy, 70.1)
    # the house: corridors and rooms of the first two storeys
    for y0, y1, x, a, b in ((A, B2, 7.1, 55.0, 80.0), (B2, C2, 6.1, 55.4, 77.4)):
        for s in (-1, 1):
            c = 3.9; al = lambda d: (b - d) if s > 0 else (d - a); P.append(corrode(wall(*S.side(s * c, a, b, s), y0, y1 - 0.02, [(al(d), 1.05, 0.8, 1.95) for d in np.arange(a + 2.2, b - 1, 4.4)], sup, 1.4), 0.07, 220 + s + int(y0)))
            for i, d in enumerate(np.arange(a + 4.4, b - 1, 4.4)): P.append(corrode(wall((c, zd(d)) if s > 0 else (-x, zd(d)), (x, zd(d)) if s > 0 else (-c, zd(d)), y0, y1 - 0.02, [], sup, 1.3), 0.08, 230 + i + 9 * s + int(y0)))
        P.append(corrode(wall((-CAS[2], zd(CAS[0])), (CAS[2], zd(CAS[0])), y0, y1, [], sup, 1.5), 0.05, 250 + int(y0)))
        for s in (-1, 1): P.append(corrode(wall(*S.side(s * CAS[2], CAS[0], CAS[1], s), y0, y1, [(3.0, 1.05, 0.85, 1.95)] if y0 < B2 else [], sup, 1.5), 0.06, 252 + s + int(y0)))
    for s in (-1, 1):
        for d in (57.4, 61.4): T.put("bed", d, s * 5.35, B2 + 0.03, 0.0); T.put("washstand", d + 1.4, s * 5.7, B2 + 0.03, -s * math.pi / 2)
    for d in (73.4, 75.4): T.put("liner_bath", d, 5.6, A + 0.05, math.pi / 2, s=(1.0, 1.0, 1.1)); P.append(F(box(2.2, 0.5, 1.15, (0.62, 0.62, 0.58)), 0.9).T(5.6, A, zd(d)))
    for i in range(5): d = 77.4 + 0.52 * i; P += [box(0.3, 0.75, 0.42, (0.72, 0.72, 0.68)).T(6.85, A + 0.35, zd(d)), box(0.16, 0.2, 0.34, (0.6, 0.6, 0.56)).T(6.66, A + 0.38, zd(d))]
    for i in range(4): T.put("liner_basin", 70.0 + 0.8 * i, 6.7, A + 0.03, -math.pi / 2)
    T.put("range", 70.4, -5.6, A + 0.03, math.pi / 2, s=1.15); T.put("oven", 74.6, -5.7, A + 0.03, math.pi / 2, s=0.85); P += [lathe([(0.0, 0), (0.18, 0.01), (0.19, 0.25), (0.2, 0.26)], k, seg=10).T(-5.6 + 0.3 * (i % 2), A + 1.32, zd(69.7 + 0.45 * i)) for i in range(4)] + [F(box(0.9, 0.85, 2.6, g), 1.0).T(-4.6, A, zd(77.8))]
    P += Y.cables(r, 40, 55, 80, 6.6, lambda d: B2 - 0.1) + Y.cables(r, 26, 55.5, 77, 5.6, lambda d: C2 - 0.1) + Y.cables(r, 26, 62, 80, 6.5, lambda d: MD - 0.25) + Y.cables(r, 12, 56, 67, 4.8, lambda d: BR - 0.1)
    # silt over the floors
    for a, b, y, h, dp, ho in ((10, 29.8, 1.3, 1.6, 0.5, ()), (30.2, 44.8, 1.3, 1.6, 0.1, ()), (45.2, 54.2, 1.3, 1.6, 0.6, ()), (62.2, 81, 1.3, 1.6, 0.35, ()), (81.4, 92.4, 1.3, 1.6, 0.9, ()), (92.8, 106.2, 1.3, 1.6, 0.6, ()), (106.6, 118, 1.5, 3.0, 0.6, ())): P.append(Y.drift(a, b, y, lambda d, h=h: W(d, h) - 0.1, 260 + int(a), dp, ho))
    for f, n in ((t2, 0), (t1, 1)): P += [Y.drift(a, b, f, lambda d, f=f: W(d, f(d) + 0.2) - 0.1, 280 + int(a) + n, 0.3, HX) for a, b in ((10, 29.8), (30.2, 44.8), (45.2, 54.2), (81.6, 92.4), (92.8, 106.2), (106.6, 118))]
    P += [Y.drift(55, 80, A + 0.02, lambda d: 7.0, 300, 0.16, [CAS]), Y.drift(55.4, 77.4, B2 + 0.02, lambda d: 6.0, 301, 0.14, [CAS])]
    for _ in range(60): a = r.uniform(12, 116); y = r.choice([1.35, t2(a), t1(a), A, B2]) if 56 < a < 78 else r.choice([1.35, t2(a), t1(a)]); y = 1.35 if 62 < a < 80 and y < A else y; x = r.uniform(-0.85, 0.85) * min(W(a, y + 0.6), 6.8 if y >= A else 99); bad = any(h[0] < a < h[1] and abs(x) < h[2] + 0.8 for h in HX + [CAS]) and y > 2; P.append(None if bad else box(r.uniform(0.1, 0.7), 0.08, r.uniform(0.5, 2.4), (C["wood"], g, k)[r.integers(3)]).R(r.normal(0, 0.06), r.uniform(0, 6), r.normal(0, 0.06)).T(x, y + 0.16, zd(a)))
    return P


def hull(T, r):
    """The shell with the torpedo hole on the starboard side, just abaft the house; smaller wounds from the bombs."""
    n = lambda p, s: 0.9 * (fbm(p, 0.5, s, 3) - 0.5)
    tor = lambda p: 1.0 - np.hypot((dist(p) - 85.6) / 4.6, (p[:, 1] - 4.6) / 3.4) + n(p, 11); bomb = lambda p: 1.0 - np.hypot((dist(p) - 112.0) / 2.6, (p[:, 1] - 11.0) / 1.7) + n(p, 13)
    m = Y.hull(0.02, L, 0.075, 21, cut=lambda p, s: tor(p) if s < 0 else bomb(p), cell=2.7)
    q = m[0]; d = np.hypot((dist(q.v) - 85.6) / 4.6, (q.v[:, 1] - 4.6) / 3.4); q.v[:, 0] += 1.3 * np.clip(1.75 - d, 0, 1) ** 1.6                       # the edges pushed in
    P = m + ends(T, r) + decks(T, r) + house(T, r)
    P += Y.ports(5, FCE, lambda d: md(d) + 1.3, 2.7, 0.18) + Y.ports(56, 90, lambda d: md(d) - 1.3, 2.9, 0.18, skip=lambda d: 80 < d < 91) + Y.ports(119.5, 128, lambda d: md(d) + 1.3, 2.4, 0.18)
    return P


def seabed(T, r):
    P = Y.scraps(r, 26, 74, 98, (-14, 3.0), 320, 0.4, (1.0, 3.6), ("hull", "low", "deck"), 1.0) + Y.scraps(r, 12, 50, 82, (13.5, 2.5), 360, 0.4, (0.8, 3.0), ("sup", "hull"), 0.6) + Y.scraps(r, 8, 104, 124, (12, 2), 380, 0.4, (0.8, 2.6), ("hull", "deck"), 0.6)
    P.append(keep(Y.funnel(L / 2, 0, 2.1, 2.7, 6.4, 0, rot=0.2)).R(0, 0, -1.5).R(0, 0.5, 0).T(12.5, 1.5, zd(70.0)))
    P += [Y.boom((11.5, 0.35, zd(35)), (17, 0.4, zd(43)), 0.17), Y.boom((-11.5, 0.35, zd(100)), (-18, 0.4, zd(108)), 0.17)]
    tw = keep(Y.house(Things(L, None, None), 0, 5.0, 4.8, 0, 2.4, (0.8, 0.85, 1.45, 1.25), (), (0.78, 0.9, 1.45, 1.02), seed=390, rot=0.16)); tw.v[:, 2] -= zd(2.5); tw.R(0.2, 0, 1.9).R(0, 0.4, 0).T(-15.5, 0, zd(60)); tw.v[:, 1] -= np.percentile(tw.v[:, 1], 2) + 0.7; P.append(tw)                              # what was the wheelhouse
    return P


OUT = ("windlass", "bitts", "winch", "cowl", "anchor", "boat", "door", "window", "capstan", "skylight", "binnacle", "liner_telegraph")


def wreck():
    Y.mode(False); r = np.random.default_rng(1944); lay, sand = Lay(L, math.radians(-3), 0.0, 66, 300, trim=0.004, warp=0.1), Lay(L, 0, 0, 66, 360, warp=0); T, Tg = Things(L, lay, lay.turn, OUT), Things(L, sand, sand.turn, OUT)
    h, i, g = keep(hull(T, r)), keep(inside(T, r)), keep(seabed(Tg, r)); lay.rest(h.v[h.v[:, 1] < 3], 1.4, 1.5); h.v, i.v = lay(h.v), lay(i.v)
    for n, q in (("hull", h), ("inside", i), ("sand", g)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return h, i, g, (T, Tg)


def waterline(P, y):
    """Cut the shell along a level, so the boot top ends in a clean line."""
    from wreckkit import weld
    out = []
    for m in P:
        for up in (1, -1):
            V, Fc = [], []
            for t in m.v[m.f]:
                q = []; h = [(p[1] - y) * up for p in t]
                for i in range(3):
                    j = (i + 1) % 3
                    if h[i] >= 0: q.append(t[i])
                    if h[i] * h[j] < 0: q.append(t[i] + (t[j] - t[i]) * h[i] / (h[i] - h[j]))
                if len(q) > 2: n = len(V); V += q; Fc += [(n, n + i, n + i + 1) for i in range(1, len(q) - 1)]
            if V: V = np.array(V); out.append(weld(Mesh(V, Fc, livery(dist(V), V[:, 1] + 1e-3 * up))))
    return out


# ── In service ───────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1943); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = waterline(Y.hull(0.02, L - 0.02, 0, 21, cell=1.9), WL - 1.2) + ends(T, r) + decks(T, r) + house(T, r)
    P += Y.ports(5, FCE, lambda d: md(d) + 1.3, 2.7, 0.18) + Y.ports(56, 90, lambda d: md(d) - 1.3, 2.9, 0.18) + Y.ports(119.5, 128, lambda d: md(d) + 1.3, 2.4, 0.18)
    P += [cyl(0.05, 0.05, 5.0, C["buff"], seg=5).T(0, fd(L), zd(L - 1.6)), tube([(0, md(FM) + 22.8, zd(FM)), (0, md(AM) + 21.8, zd(AM))], 0.022, C["black"], seg=3), tube([(0, md(FM) + 13, zd(FM)), (0, fd(3) + 1, zd(1.4))], 0.03, C["black"], seg=3)]
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
