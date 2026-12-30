"""
The Andrea Doria, whole (mode(True)) as she sailed, or as the wreck falling in on herself. Used by Q493798_andrea_doria.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile after photographs of the ship (at sea, and from the air on the morning she sank): black hull under a white strake as high as one deck, three curved
fronts in tiers, the bridge above, the tall mast on its roof, one oval funnel, eight boats a side on gravity davits over the glazed promenade, and the pools
of the three classes on terraces towards the stern. The wreck after the published surveys and dive reports: on her starboard side, her sides giving way;
the bow broken off forward of the bridge, a wide crack near the stern, the upper decks slid off onto the sand with the bridge, the funnel and a pool
in the heap; nets and lines everywhere; the dark way into the foyer with its hanging cables. How far each part has sunk, the gaps, the
heaps and the rooms are a reasonable reconstruction, not a survey. Forty-six people died aboard her: nothing of theirs is shown.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall, torn_plate, bent_frame, refine, tear
from yardkit import Yard, Lay, Nets, keep, screw, diesel

L, B, WL = 213.8, 27.5, 9.1
D5, D4, D3, FY, UP, PR, BT, LI, SU, TO = 5.4, 8.0, 10.6, 13.3, 16.0, 18.8, 21.6, 24.2, 26.8, 29.4      # decks over the keel: FY foyer, UP upper, PR promenade, BT boats, LI lido, SU sun
FUN = 126.0
BOATS = tuple(104.5 + 10.3 * k for k in range(8))
H1 = [(24.0, 28.5, 2.2), (47.0, 54.0, 3.0), (63.0, 69.5, 3.2)]; ENG = (131.0, 145.0, 3.2); CAS = (118.0, 129.0, 3.0); SHAFT = (96.0, 102.0, 3.0)
CUTS = ((73.0, 3.4), (184.0, 1.1))                                                        # where the bow broke off; the crack at the stern
C_NEW = dict(hull=(0.045, 0.045, 0.05), low=(0.42, 0.11, 0.08), deck=(0.62, 0.5, 0.34), sup=(0.88, 0.88, 0.85), buff=(0.85, 0.84, 0.8), black=(0.05, 0.05, 0.055), grey=(0.5, 0.5, 0.48), wood=(0.45, 0.3, 0.17), fun=(0.88, 0.88, 0.85), brass=(0.6, 0.45, 0.2), white=(0.88, 0.88, 0.85), red=(0.68, 0.08, 0.06), green=(0.06, 0.2, 0.13), pool=(0.2, 0.55, 0.66), tile=(0.72, 0.78, 0.78))
C_OLD = dict(hull=(0.42, 0.37, 0.3), low=(0.42, 0.32, 0.25), deck=(0.42, 0.36, 0.28), sup=(0.56, 0.53, 0.45), buff=(0.5, 0.46, 0.37), black=(0.33, 0.28, 0.22), grey=(0.44, 0.4, 0.33), wood=(0.34, 0.27, 0.19), fun=(0.55, 0.51, 0.43), brass=(0.48, 0.4, 0.22), white=(0.56, 0.53, 0.45), red=(0.48, 0.33, 0.26), green=(0.4, 0.42, 0.35), pool=(0.42, 0.5, 0.48), tile=(0.5, 0.54, 0.5))
Y = Yard(L, B, PR, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.0, 4, 9, 16, 24], [17.0, 12.5, 9.5, 7.2, 3.4, 0.0]), rise=(0.9, 0.985, 8.0), sheer=(3.4, 0.7), ent=(74, 62), entp=(1.3, 0.95), enty=(2.0, 19.0),
         run=(0.64, 2.3, 0.2, 0.6), runy=(4.5, 13.0), bilge=(4.0, 1.8), full=(1.8, 7.0), rows=[0, 1.6, 3.5, 5.4, 7.2, 9.0, 11.0, 13.3, 16.0, 17.4, 18.8, 22.3], plate=9.2)
Y.counter(16.0, 4.5, 6.0, 17.0)
S, C, W, zd, dist, F, Z = Y, Y.C, Y.W, Y.zd, Y.dist, Y.F, Y.Z
sh = lambda d: float(Y.deck_at(d)) - PR
up = lambda y: (lambda d: y + sh(d))
Y.top = lambda d: PR + sh(d) + (1.05 if d < 76 or d > 186 else 0.04)
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.2)[:, None], C["low"], np.where((np.asarray(y) > UP + np.asarray(Y.deck_at(d)) - PR + 0.05)[:, None], C["sup"], C["hull"]))
wd = lambda y, less=0.05: (lambda d: max(0.05, W(d, y) - less))
hb = lambda d: max(0.05, min(W(d, PR) - 0.1, 13.4))


def front(T, d0, dd, x, y0, y1, seed, win=1.45, glass=True):
    """One of the curved fronts: d0 at the middle, dd further aft at the sides."""
    P = []; n = 16; a = np.linspace(-1, 1, n); p = [(x * q, zd(d0 + dd * q * q)) for q in a]
    for i, ((xa, za), (xb, zb)) in enumerate(zip(p[:-1], p[1:])):
        w = math.hypot(xb - xa, zb - za); P.append(Z(wall((xa, za), (xb, zb), y0, y1, [] if Y.NEW else [(w / 2, win, 0.95, 0.9)], C["sup"], 1.4), 0.1, seed + i, fine=1.0))
        if Y.NEW and glass: T.put("window", L / 2 - (za + zb) / 2 - 0.03, (xa + xb) / 2, y0 + win - 0.45, -math.atan2(zb - za, xb - xa), s=(1.25, 0.95, 1.0))
    return P


def ends(T, r):
    P = [Y.level(0.6, 79, up(PR), H1, 0.2, 31), Y.level(182, L - 0.4, up(PR), [], 0.26, 32)]; b = up(PR)
    for a, e, w in H1: P += Y.coaming(a, e, w, b((a + e) / 2), 1.0)
    if Y.NEW: T.put("windlass", 13.0, 0, b(13), 0.0, s=1.2)
    for s in (-1, 1):
        for d, y in ((9.0, b), (20.0, b), (36.0, b), (58.0, b), (190.0, b), (203.0, b)): T.put("bitts", d, s * (W(d, PR) - 1.1), y(d), 0.0)
        for d, x in ((17.5, 2.2), (30.5, 3.2), (206.0, 2.6)): T.put("capstan", d, s * x, b(d), 0.0)
        for d, x in ((38.5, 2.0), (42.5, 2.0), (57.4, 2.4), (60.6, 2.4)): T.put("winch", d, s * x, b(d), math.pi / 2, s=0.95)
        P.append(F(tube([(s * 1.1, b(13) + 0.6, zd(13)), (s * 1.6, b(10) + 0.2, zd(10)), (s * 1.9, b(8) + 0.14, zd(7.6))], 0.16, C["black"], seg=6)))
        if Y.NEW or s > 0: T.put("anchor", 8.4, s * (W(8.4, 18.6) + 0.26), 16.2, 0.0, s=1.05)
        # kingposts and their derricks
        for d, x, h, k in ((40.5, 4.4, 9.5, -1), (58.8, 5.6, 9.5, 1)):
            y = b(d); ht = h if Y.NEW else h * r.uniform(0.25, 0.9); P.append(Y._pole([(s * x, y - 0.1, zd(d)), (s * x, y + ht / 2, zd(d)), (s * x, y + ht, zd(d))], [0.42, 0.4, 0.34], C["buff"], 12))
            if Y.NEW: P += [cyl(0.55, 0.55, 0.3, C["buff"], seg=12).T(s * x, y + ht, zd(d)), Y.boom((s * x, y + 1.6, zd(d) - 0.4 * k), (s * (x - 2.2), y + 2.6, zd(d) - 9.5 * k), 0.17), tube([(s * x, y + ht, zd(d)), (s * (x - 2.2), y + 2.7, zd(d) - 9.4 * k)], 0.028, C["black"], seg=3)]
            elif s > 0: P.append(Y.boom((s * x, y + 0.6, zd(d) - 0.4 * k), (s * (x - 3.0), y + 0.35, zd(d) - 7.5 * k), 0.17))
    k = C["low"]; z0 = zd(L - 8.6); ru = [(0, 0.7), (4.6, 0.9), (5.0, 3.0), (4.4, 6.6), (0, 6.9)]; n = len(ru); v = [(e, q, z0 - z) for e in (-0.35, 0.35) for z, q in ru]
    P.append(F(Mesh(v, [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)] + [t for i in range(n) for j in [(i + 1) % n] for t in ((i, n + i, j), (j, n + i, n + j))], k), 1.6)); P.append(F(box(0.8, 6.4, 1.2, k), 2).T(0, 2.2, zd(L - 9.2)))
    for s in (-1, 1):                                                                     # twin screws of three blades
        x, y, d = 5.6, 4.1, 197.0; P += [F(tube([(s * x, y, zd(d + 1.2)), (s * x, y, zd(d - 5)), (s * min(x, W(d - 17, y) + 0.4), y + 0.1, zd(d - 17))], 0.65, k, seg=10), 2.2), F(tube([(s * x, y, zd(d - 1.6)), (s * x * 0.4, y + 2.8, zd(d - 2.0))], 0.36, k, seg=6), 1.6), screw(2.9, 3, C["brass"]).T(s * x, y, zd(d))]
    return P


def pool(d, y, x, ln, surround=True):
    """An outdoor pool: its tank a step over the deck, a rail round it."""
    c = C["tile"]; P = [box(0.35, 1.0, ln, c).T(s * x, y, zd(d)) for s in (-1, 1)] + [box(2 * x + 0.35, 1.0, 0.35, c).T(0, y, zd(d + e * ln / 2)) for e in (-1, 1)]
    P.append(box(2 * x - 0.2, 0.1, ln - 0.2, C["pool"]).T(0, y + (0.72 if Y.NEW else 0.0), zd(d)))
    return P + [tube([(x - 0.7, y + 0.6, zd(d + ln / 2) + e), (x - 0.7, y + 1.9, zd(d + ln / 2) + e), (x - 0.7, y + 1.9, zd(d + ln / 2) + 0.0)], 0.05, C["grey"], seg=5) for e in (-0.5, 0.5)]


def davits(d, s, x, y, h=1.0):
    """The curved arms of a gravity davit, run out."""
    P = []
    for e in (-3.0, 3.0): P += [tube([(s * (x - 2.9), y - 0.05, zd(d + e)), (s * (x - 2.6), y + 2.0 * h, zd(d + e)), (s * (x - 1.5), y + 3.4 * h, zd(d + e)), (s * (x + 0.1), y + 3.9 * h, zd(d + e)), (s * (x + 1.2), y + 3.4 * h, zd(d + e))], 0.17, C["sup"], seg=6), tube([(s * (x - 0.3), y - 0.05, zd(d + e)), (s * (x - 0.9), y + 1.7 * h, zd(d + e)), (s * (x - 1.5), y + 3.35 * h, zd(d + e))], 0.12, C["sup"], seg=5)]
    return P


def upper(T, r):
    """As she sailed: the glazed promenade, the terraces, boats, bridge, mast, funnel, pools."""
    P = []; w = (0.95, 0.9, 1.5, 1.9); q = lambda y: (lambda d: y + min(sh(d), 0.8))
    P += [Y.level(78, 188, q(BT), [], 0, 50, x=hb), Y.level(83, 163, q(LI), [], 0, 51, x=lambda d: min(hb(d), 10.6)), Y.level(88, 145, q(SU), [], 0, 52, x=lambda d: 9.6), Y.level(76, 80, up(PR), [], 0, 53)]
    P += front(T, 76.0, 6.0, 12.6, PR, BT + 1.0, 200) + front(T, 82.0, 6.0, 12.4, BT, LI + 1.0, 220) + front(T, 88.0, 5.0, 12.4, LI, SU + 1.0, 240)
    for d0, dd, x, y in ((76.0, 6.0, 12.6, BT), (82.0, 6.0, 12.4, LI), (88.0, 5.0, 12.4, SU)):
        a = np.linspace(-1, 1, 16); P.append(Mesh([(0, y, zd(d0 + dd + 4))] + [(x * t, y, zd(d0 + dd * t * t)) for t in a], [(0, i, i + 1) for i in range(1, 16)], C["deck"]))
    for s in (-1, 1):                                                                     # the glazed promenade flush with the side; small windows forward
        ds = np.linspace(81.5, 187, 50); v = [(s * (hb(d) + 0.1), y, zd(d)) for d in ds for y in (PR + sh(d) - 0.05, (PR + BT) / 2, BT + 0.05)]; f = np.array([t for i in range(49) for j in (0, 1) for k in [3 * i + j] for t in ((k, k + 3, k + 1), (k + 1, k + 3, k + 4))]); P.append(Mesh(v, f if s > 0 else f[:, ::-1], C["sup"]))
        for d in np.arange(84, 186, 1.62): T.put("window", d, s * (hb(d) + 0.13), PR + sh(d) + 0.85, s * math.pi / 2, s=(1.75, 1.35, 1.0) if d > 100 else (1.1, 0.95, 1.0))
        P += Y.rail([(s * (hb(d) - 0.05), BT, zd(d)) for d in np.linspace(83, 188, 34)], 0) + Y.rail([(s * min(hb(d), 10.5), LI, zd(d)) for d in np.linspace(90, 163, 24)], 0) + Y.rail([(s * 9.5, SU, zd(d)) for d in np.linspace(95, 145, 16)], 0)
        P += Y.rail(Y.edge(188, L - 1.0, up(PR + 1.0), s, n=8), 0, h=0.35, wires=())
        for d in BOATS: P += davits(d, s, hb(d), BT); T.put("boat", d, s * (hb(d) + 0.75), BT + 2.1, 0.0, s=(1.18, 1.1, 1.24))
        for d in (109.0, 114.0, 137.0, 141.0): T.put("cowl", d, s * 7.6, SU, 0.0, s=0.9)
        for d in (100.0, 150.0, 158.0): T.put("bench", d, s * 6.0, LI + (SU - LI if d < 145 else 0), 0.0)
    P += Y.house(T, 88, 180.0, 9.6, BT, LI, w, (97, 121, 149, 170), seed=62) + Y.house(T, 93, 158.0, 8.4, LI, SU, w, (100, 122, 144), seed=66) + Y.house(T, 112, 141.0, 5.6, SU, SU + 2.5, w, (117, 136), seed=70)
    P += [box(11.6, 0.14, 29.4, C["sup"]).T(0, SU + 2.5, zd(126.5)), box(17.2, 0.14, 13.4, C["deck"]).T(0, SU, zd(151.6)), box(19.6, 0.14, 17.6, C["deck"]).T(0, LI, zd(171.4))]
    # the bridge from side to side, the mast on its roof
    P += front(T, 92.0, 2.6, 13.4, SU, TO, 260, 1.55) + [Mesh([(0, TO, zd(103))] + [(13.6 * t, TO, zd(91.7 + 2.6 * t * t)) for t in np.linspace(-1, 1, 16)], [(0, i, i + 1) for i in range(1, 16)], C["sup"])] + Y.house(T, 94.4, 103.0, 8.6, SU, TO, w, (99.0,), seed=74, front=False) + [box(17.6, 0.14, 8.6, C["sup"]).T(0, TO, zd(98.7))]
    T.put("binnacle", 95.5, 0.0, TO + 0.05, 0.0)
    P += Y.mast(99.5, TO, TO + 19.0, 0.5, 1.6, tree=None) + [tube([(s * 0.1, TO + 9.5, zd(100.3)), (s * 3.2, SU + 2.6, zd(112.5))], 0.26, C["buff"], seg=8) for s in (-1, 1)] + [box(3.4, 0.14, 1.8, C["buff"]).T(0, TO + 11.0, zd(100)), box(3.0, 0.4, 0.4, C["grey"]).T(0, TO + 11.7, zd(99.3)), tube([(-4.2, TO + 13.0, zd(100.6)), (4.2, TO + 13.0, zd(100.6))], 0.09, C["buff"], seg=5)]
    P += Y.mast(51.0 + 4.6, up(PR)(55), up(PR)(55) + 15.0, 0.2, 0.0, rungs=False) + [tube([(0, TO + 18.8, zd(99.6)), (0, up(PR)(55) + 14.8, zd(55.6)), (0, up(PR)(1.4) + 1.0, zd(1.4))], 0.032, C["black"], seg=3)]
    P += Y.funnel(FUN, SU + 2.4, 3.5, 5.7, 10.4, 1.9, bands=((7.4, 7.9, C["green"]), (7.9, 10.4, C["red"])), seed=80, seg=44, pipe=False)
    P += pool(152.5, SU + 0.07, 3.0, 5.2) + pool(171.0, LI + 0.07, 3.8, 7.4) + pool(197.0, up(PR)(197), 3.6, 7.2)
    for d, x, y in ((149, 8.4, SU), (158.0, 8.4, SU), (179.6, 9.6, LI)): P += Y.rail([(-x, y + 0.07, zd(d)), (0, y + 0.07, zd(d + (0.6 if d > 150 else 0))), (x, y + 0.07, zd(d))], 0)
    P += Y.rail([(-12.4, BT, zd(188)), (12.4, BT, zd(188))], 0) + Y.house(T, 183.0, 187.4, 10.4, PR + 0.1, BT, w, (), seed=78, bdoors=(-3, 3))
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
HOLES = ((97.0, 14.6, 4.4, 2.6), (60.0, 9.5, 3.4, 2.6), (119.0, 6.4, 6.5, 3.2), (138.0, 11.5, 5.0, 3.6), (160.0, 14.5, 7.5, 2.4), (171.0, 7.6, 5.0, 3.0), (36.0, 12.6, 2.6, 2.2))   # where the plates of the port side have gone


def split(m):
    """What is missing where she has parted."""
    for q, w in CUTS:
        f = lambda p: w + (5.2 if q < 100 else 2.2) * (fbm(p, 0.2, 77 + int(q), 3) - 0.5) * 2 - np.abs(dist(p) - q)
        near = np.abs(dist(m.v) - q)[m.f].min(1) < 12; a = Mesh(m.v, m.f[~near], m.c); b = Mesh(m.v, m.f[near], m.c); m = merge([a, tear(refine(b, 1.3, lambda p: np.abs(f(p)) < 0.8), f, thick=0.0)])
    return m


def hull(T, r):
    n = lambda p, k: 1.1 * (fbm(p, 0.3, k, 3) - 0.5); hole = lambda p: np.maximum.reduce([1.0 - np.hypot((dist(p) - a) / u, (p[:, 1] - b) / w) + n(p, 12) for a, b, u, w in HOLES])
    st = lambda p: np.hypot((dist(p) - 68.0) / 6.5, 0.0) * 0 + 1.0 - np.maximum(np.abs(dist(p) - 68.0) / (3.5 + 0.35 * p[:, 1]), (p[:, 1] < 3.0) * 2.0) + n(p, 15)       # the wound of the collision, on the side now underneath
    P = Y.hull(0.02, L - 0.02, 0.3, 21, cut=lambda p, s: hole(p) if s > 0 else st(p), cell=3.0, where=lambda p: 0.3 + 0.7 * sstep(40, 90, dist(p)))
    ok = lambda d, y: all(abs(d - h[0]) > h[2] + 1 or abs(y - h[1]) > h[3] + 1 for h in HOLES) and all(abs(d - c) > w + 1.5 for c, w in CUTS)
    P += S.frames(8, 200, lambda d: max(1.5, float(Y.keel(d)) + 0.5), lambda d: PR + sh(d) - 0.05, 1.7, C["black"], 0.3, skip=lambda d, s: any(abs(d - c) < w + 1 for c, w in CUTS) or (s < 0 and d > 60))
    for y, a, b, e in ((17.3, 9, 205, 2.1), (14.6, 14, 202, 2.1), (11.9, 20, 198, 2.3)): Y.row(T, a, b, up(y), e, s=(1,), skip=lambda d, _, y=y: not ok(d, y) or 188.0 < d < 197.0)
    P.append(corrode(S.floor(79, 183, up(PR), wd(PR), [CAS, ENG, SHAFT], C["deck"], step=2.4), 0.46, 40, cell=2.6, fine=1.2)); P += Y.beams(5, 79, up(PR), 1.7, 0.28, holes=H1) + Y.beams(80, 200, up(PR), 1.7, 0.28, holes=[CAS, ENG, SHAFT])
    # what stands of the promenade: the glazed side with its frames, the feet of the houses, a few davits
    st = lambda seed, h: (lambda p: p[:, 1] - PR - h - 2.4 * np.clip(fbm(p, 0.2, seed, 3) - 0.42, 0, 1) * 3)
    for a, b in ((82, 128), (130, 181)):
        al = lambda d: b - d; m = wall(*S.side(13.3, a, b, 1), PR - 0.05, BT, [(al(d), 1.55, 1.5, 1.25) for d in np.arange(a + 1.4, b - 1.0, 2.0)], C["sup"], 1.4); m.v[:, 0] = np.minimum(m.v[:, 0], [hb(d) + 0.05 for d in dist(m.v)]); P.append(corrode(m, 0.24, 60 + a, cut=st(120 + a, 0.6), fine=1.0))
        P.append(corrode(wall(*S.side(-9.6, a, b, -1), PR - 0.05, BT, [], C["sup"], 1.8), 0.25, 61 + a, cut=st(121 + a, 0.0), fine=1.0)); P.append(corrode(wall(*S.side(9.6, a, b, 1), PR - 0.05, BT, [], C["sup"], 1.8), 0.25, 62 + a, cut=st(122 + a, 0.5), fine=1.0))
    for d in BOATS:
        if r.random() < 0.55: P += [F(m, 1.4) for m in davits(d, 1, 12.6, PR + 0.4 + r.uniform(0, 1.2), r.uniform(0.55, 0.9))]
    return P + ends(T, r)


def inside(T, r):
    P = []; k, g, lo, sup = C["black"], C["grey"], C["low"], C["sup"]
    P.append(corrode(S.floor(16, 190, 1.5, lambda d: W(d, 1.8) - 0.1, [], lo, step=3.0), 0.04, 120, cell=3.4))
    op = [CAS, ENG, SHAFT]
    for y, a, b, ho, rot, sd in ((UP, 6, 204, H1 + op, 0.28, 1), (FY, 8, 202, H1 + op, 0.2, 2), (D3, 10, 198, H1 + [CAS, ENG], 0.22, 3), (D4, 12, 104, H1, 0.16, 4), (D4, 150, 194, [], 0.24, 5), (D5, 14, 92, H1, 0.14, 6)):
        P.append(corrode(S.floor(a, b, up(y), wd(y), ho, C["deck"], step=2.8), rot, 121 + sd, cell=3.0, fine=1.3, where=lambda p: 0.4 + 0.6 * sstep(45, 75, dist(p))))
        P += Y.beams(a + 0.6, min(b, 72), up(y), 1.7, 0.27, 0.12, holes=ho) + (Y.beams(80, b, up(y), 3.4, 0.27, 0.12, holes=ho) if b > 100 and y > 9 else [])
    for d, hs in ((16.0, []), (34.0, [(-1.1, 1.0, 9.2, 11.4), (-1.0, 1.2, 14.6, 16.7)]), (45.0, [(-1.2, 1.0, 8.8, 11.0), (0.6, 2.4, 14.2, 16.3), (-1.4, 1.1, 1.8, 4.4)]), (57.0, [(-1.1, 1.3, 8.4, 10.6), (-2.4, -0.6, 13.9, 16.0)]), (82.0, [(-1.0, 1.0, 1.7, 3.9), (3.0, 4.4, 13.5, 15.7)]), (104.0, [(-1.0, 1.0, 1.7, 3.9)]), (116.0, [(-1.0, 1.0, 1.7, 3.9)]), (130.5, [(-1.0, 1.0, 1.7, 3.9)]), (148.0, [(-1.0, 1.0, 1.7, 3.9)]), (166.0, []), (192.0, [])):
        P.append(corrode(S.cross(d, 1.4 + float(Y.keel(d)), (PR if d < 60 else FY) + sh(d) - 0.05, hs, lo, cell=2.0), 0.08, 130 + int(d), cell=2.8, fine=1.2))
        for x0, x1, y0, y1 in hs[:1]: P.append(F(box(0.18, y1 - y0, x1 - x0, k), 1.4).T(x1 + 0.25, y0, zd(d + 0.4 + (x1 - x0) / 2)))
    for a, b, hw in (CAS, ENG):                                                           # the casings
        for s in (-1, 1): P.append(corrode(wall(*S.side(s * hw, a, b, s), D3, PR, [], k, 2.2), 0.12, 160 + int(a) + s, cell=3.0, fine=1.3))
        for d in (a, b): P.append(corrode(wall((-hw, zd(d)), (hw, zd(d)), D3, PR, [], k, 2.2), 0.12, 162 + int(d), cell=3.0, fine=1.3))
    # machinery: generators, boilers with their drums, two sets of turbines and gears
    for x in (-7.6, -2.6, 2.6, 7.6): P.append(diesel(6, 4.4, 9.0, C, 1.9).T(x, 1.55, zd(87.5)))
    for x in (-6.0, 0.0, 6.0):
        for d in (106.5, 112.0): P += [corrode(box(4.6, 4.6, 4.4, g).T(x, 2.2, zd(d)), 0.06, 300 + int(x + d), cell=2.4), F(cyl(0.85, 0.85, 5.0, g, seg=16)).R(0, 0, math.pi / 2).T(x + 2.5, 7.4, zd(d)), F(box(4.0, 0.7, 4.0, k), 2.0).T(x, 1.5, zd(d))] + [F(tube([(x + e, 6.7, zd(d) + q), (x + e, 7.4, zd(d) + q * 0.5)], 0.16, k, seg=5)) for e in (-1.6, 0, 1.6) for q in (-0.9, 0.9)] + [F(box(1.1, 0.8, 0.14, k)).T(x + e, 3.2, zd(d) + 2.24) for e in (-1.1, 1.1)]
        P.append(F(tube([(x, 7.8, zd(110)), (x * 0.6, 10.0, zd(116)), (x * 0.25, 14.0, zd(122))], 0.8, k, seg=8), 2.6))
    for s in (-1, 1):
        for x, ra, ln, d in ((s * 7.8, 1.0, 4.4, 134.6), (s * 5.0, 1.5, 5.6, 135.2)): P += [F(lathe([(0, ln / 2 + 1.2), (0.5, ln / 2 + 1.1), (ra * 0.6, ln / 2 + 0.4), (ra * 0.8, ln / 2), (ra, -ln * 0.3), (ra, -ln / 2), (ra * 0.5, -ln / 2 - 0.6), (0, -ln / 2 - 0.9)], g, seg=18, axis="z"), 1.6).T(x, 4.2, zd(d)), F(box(ra * 1.7, 1.8, ln * 0.9, k), 2.0).T(x, 1.5, zd(d))]
        P += [F(cyl(2.5, 2.5, 1.5, g, seg=26)).R(math.pi / 2, 0, 0).T(s * 5.9, 4.4, zd(142.0)), F(box(5.4, 2.4, 2.6, g), 1.8).T(s * 5.9, 1.5, zd(141.3)), F(cyl(0.34, 0.34, 40, g, seg=10), 4).R(math.pi / 2, 0, 0).T(s * 5.7, 4.1, zd(182.0))]
        for y, x in ((9.4, 9.6), (8.6, 10.6), (3.4, 10.8)): P += Y.pipes(132, 147, ((y, s * x, 0.2),), (136.0, 143.0))
        for a in np.arange(132, 146, 3.0): P.append(Y.grating(2.4, 2.95).T(s * 1.4, 6.2, zd(a + 1.5)))
        P += Y.rail([(s * 2.7, 6.2, zd(132)), (s * 2.7, 6.2, zd(146.6))], 170 + s, 0.3)
    # the foyer: from side to side round the shaft of the stairs; counters, columns, the shop fronts without their glass
    y0, y1 = FY, UP; a0, a1, sx = SHAFT
    for d in (86.5, 91.0, 95.6, 102.4, 106.8):
        for x in (3.3, 7.8): [T.put("column", d, s * x, y0, 0.0, s=(1, (y1 - y0) / 2.45, 1)) for s in (-1, 1)]
    for s in (-1, 1):
        P += [F(box(0.7, 1.05, 5.0, C["wood"]), 1.4).T(s * 9.4, y0, zd(90.0)), F(box(1.0, 0.09, 5.3, C["wood"]), 1.4).T(s * 9.4, y0 + 1.05, zd(90.0))]
        P.append(corrode(wall(*S.side(s * 10.6, 98.0, 110.0, s), y0, y1, [(1.6 + 2.9 * i, 1.45, 2.1, 1.7) for i in range(4)], sup, 1.4), 0.12, 180 + s))
        for d in (89.0, 99.0, 107.0): T.put("lamp", d, s * 5.6, y1 - 0.3, 0.0)
    for y, t in ((D3, FY), (FY, UP), (UP, PR)):                                           # what is left of the flights in the shaft
        for s in (-1, 1): P += [F(tube([(s * 2.6 + e, t - 0.05, zd(a1 - 0.4)), (s * 2.6 + e, y + 0.3, zd(a0 + 0.8))], 0.13, C["wood"], seg=5), 1.6) for e in (-0.8, 0.8)] + [F(box(1.6, 0.07, 0.34, C["wood"])).T(s * 2.6, y + 0.3 + (t - y - 0.35) * u, zd(a0 + 0.8 + (a1 - a0 - 1.2) * u)) for u in np.arange(0.05, 1, 0.09) if r.random() < 0.7]
    # corridors with their cabins, empty; bathrooms
    for y, a, b in ((FY, 35.0, 44.4), (FY, 46.0, 56.6), (D3, 35.0, 44.4), (D3, 46.0, 56.6), (UP, 104.5, 128.0), (UP, 150.0, 165.0), (FY, 150.0, 165.0), (FY, 167.0, 181.5)):
        for s in (-1, 1):
            xi = 2.3 if a < 60 else 5.4; al = lambda d: (b - d) if s > 0 else (d - a); y0 = y + sh((a + b) / 2); y1 = y0 + 2.7; P.append(corrode(wall(*S.side(s * xi, a, b, s), y0, y1, [(al(d), 1.05, 0.85, 2.0) for d in np.arange(a + 1.5, b - 0.8, 3.2)], sup, 1.6), 0.2, 190 + s + int(a + y)))
            for i, d in enumerate(np.arange(a + 3.1, b - 1, 3.2)):
                x = W(d, y0 + 1.2) - 0.15
                if x > xi + 1: P.append(corrode(wall(*(((xi, zd(d)), (x, zd(d))) if s > 0 else ((-x, zd(d)), (-xi, zd(d)))), y0, y1, [], sup, 1.7), 0.28, 210 + i + s + int(a + y))); T.put("washstand", d - 0.3, s * (xi + 1.4), y0 + 0.02, 0.0) if i % 2 == 0 else (T.put("liner_bath", d + 1.0, s * (xi + 3.6), y0 + 0.02, math.pi / 2) if x > xi + 5 and i % 4 == 1 else None)
    # silt and what fell along the low side
    for a, b, y, h, dp in ((17, 33, D5 + 1.6, 9.0, 0.9), (35, 44, D3 + 0.9, 13.0, 0.8), (46, 56, D3 + 0.7, 12.8, 0.8), (46, 56, FY + 0.7, 15.4, 0.8), (35, 44, FY + 1.0, 15.6, 0.8), (83, 103, FY + 0.05, 14.8, 1.0), (83, 95, 1.55, 4.0, 1.6), (105, 115, 1.55, 4.0, 1.6), (131, 147, 1.55, 4.0, 1.8), (150, 165, FY + 0.1, 14.6, 0.9)):
        w = lambda d, h=h: W(d, h) - 0.3; P.append(Y.wedge(a, b, y, w, 240 + int(a + y), dp, -1))
        for _ in range(12): m = box(r.uniform(0.5, 2.2), 0.09, r.uniform(0.2, 0.8), (C["wood"], g, sup)[r.integers(3)]).R(r.normal(0, 0.1), r.uniform(0, 6), 0); P.append(m.R(0, 0, -math.pi / 2 + 0.4).T(-(w((a + b) / 2) - r.uniform(0.5, 1.3)), y + r.uniform(0.4, 1.4), zd(r.uniform(a + 1, b - 1))))
    P += Y.cables(r, 44, 84, 110, 8.6, lambda d: UP - 0.25, (0.8, 2.3)) + Y.cables(r, 26, 18, 56, 3.4, lambda d: PR + sh(d) - 0.25) + Y.cables(r, 24, 34, 56, 3.0, lambda d: FY + sh(d) - 0.25) + Y.cables(r, 24, 131, 147, 7.0, lambda d: D3 - 0.25)
    for q, w in CUTS:                                                                     # torn plates and frames where she parted
        for i in range(26):
            s = 1 if i % 2 else -1; yy = r.uniform(2, PR); x = r.uniform(-0.95, 0.95) * W(q, yy); m = F(torn_plate(r.uniform(1.6, 4.0), r.uniform(1.4, 3.2), C["hull"] if yy > WL else lo, 600 + i + int(q), r.uniform(0.4, 1.1), 2), 1.6) if i % 3 else bent_frame(r.uniform(2.5, 5.5), r.uniform(-1.5, 1.5), k, 600 + i + int(q)); P.append(m.R(r.normal(0, 0.6), r.uniform(0, 6), r.normal(0, 0.8)).T(x, yy, zd(q + s * (w + r.uniform(0.6, 2.2)))))
    return P


def heap(m, x, d, yaw, seed, flat=0.3, tilt=0.0, sink=0.3, bend=1.0):
    """A piece of the upper works lying on the sand: laid on its side towards -x, crushed to `flat` of its height, bent."""
    m = Mesh(m.v.copy(), m.f, m.c); m.v[:, 1] -= m.v[:, 1].min(); c = (m.v.max(0) + m.v.min(0)) / 2; m.v[:, 0] -= c[0]; m.v[:, 2] -= c[2]; m = m.R(0, 0, tilt); m.v[:, 1] -= m.v[:, 1].min(); m.v[:, 1] *= flat
    q = m.v.copy(); m.v[:, 1] += bend * 1.6 * (fbm(q * [1, 0, 1], 0.09, seed, 2) - 0.42) * np.clip(q[:, 1] / 1.5, 0.25, 1); m.v[:, 0] += bend * 1.6 * (fbm(q, 0.07, seed + 1, 2) - 0.5); return m.R(0, yaw, 0).T(x, -sink, zd(d))


def seabed(T, r):
    """The heap on the side her decks face (-x): the fronts and the bridge, the houses, the funnel, a pool among the wreckage, boats' davits."""
    P = []; g, sup = C["grey"], C["sup"]; N = Things(L, lambda v: v, _q(0.0, 0), OUT); w = (0.95, 0.9, 1.5, 1.9)
    P.append(heap(keep(front(N, 92.0, 2.6, 13.4, SU, TO, 260, 1.55) + Y.house(N, 94.4, 103.0, 8.6, SU, TO, w, (99.0,), seed=74, front=False) + [Z(box(17.6, 0.14, 8.6, sup).T(0, TO, zd(98.7)), 0.35, 75, cell=1.8)]), -33.0, 86.0, 0.5, 400, 0.72, 0.42, 0.7))      # the bridge
    P.append(heap(keep(front(N, 82.0, 6.0, 12.4, BT, LI + 1.0, 220) + front(N, 76.0, 6.0, 12.6, BT - 2.7, BT, 200)), -24.0, 78.0, 0.2, 410, 0.55, 0.7, 0.5))
    for a, b, x, d, y, tl, sd in ((93, 118, -27.0, 112.0, 0.25, 0.5, 430), (120, 141, -36.0, 118.0, -0.3, 0.2, 440), (142, 166, -28.0, 152.0, 0.1, 0.8, 450), (166, 180, -30.0, 178.0, 0.6, 0.35, 460)):
        P.append(heap(keep(Y.house(N, a, b, 8.4, BT, LI, w, (a + 4, b - 5), rot=0.16, seed=sd) + [corrode(Y.level(a, b, LI, [], 0.0, sd + 1, x=lambda d: 9.4), 0.5, sd + 2, cell=2.0, fine=1.0, cut=lambda p, a=a, b=b, sd=sd: 1.6 + 5.0 * (fbm(p, 0.17, sd + 5, 3) - 0.42) - np.minimum(9.4 - np.abs(p[:, 0]), np.minimum(dist(p) - a, b - dist(p))))] + Y.beams(a + 0.5, b, LI, 1.9, 0.26, x=lambda d: 9.0)), x, d, y, sd, 0.6, tl, 0.7, 2.6))
    m = keep(Y.funnel(L / 2, 0, 3.5, 5.7, 10.4, 0, bands=((7.4, 7.9, C["green"]), (7.9, 10.4, C["red"])), rot=0.22, seed=330, seg=36, pipe=False)).R(0, 0, 1.5); m.v[:, 1] *= 0.45; m.v[:, 1] += 0.9 * (fbm(m.v, 0.2, 340, 2) - 0.5); P.append(m.R(0, 0.6, 0).T(-34.0, 1.2, zd(134.0)))
    P.append(keep([F(q, 1.2) for q in pool(L / 2, 0, 3.8, 7.4)]).R(0.12, 0.4, 0.5).T(-25.0, 1.5, zd(165.0)))                                  # the pool
    at = lambda t: np.array([-22 - 20 * t, 0.6 + 2.0 * (1 - t) ** 2, zd(98) + 9 * t]); P.append(Y._pole([at(t) for t in np.linspace(0, 1, 10)], np.linspace(0.5, 0.24, 10), C["buff"], 12))                                     # the mast
    for d, x, a in ((88.0, -36.0, 0.6), (92.0, -30.0, 2.0)): T.put("liner_telegraph", d, x, 0.25, a, rx=1.42)
    for i in range(7): d, x, a = r.uniform(100, 180), r.uniform(-44, -19), r.uniform(0, 6); P += [F(q, 1.4).T(-9.7, 0, -zd(d)).R(1.45, a, 0).T(x, 0.5, zd(d)) for q in davits(d, 1, 12.6, 0, 1.0)[:2]]
    for d, x, a in ((106, -41, 0.5), (147, -38, 2.0), (172, -42, 4.0)): T.put("cowl", d, x, 0.4, a, rz=1.45)
    for d, x, a in ((41, -19, 0.4), (60, -20, 1.2)): T.put("winch", d, x, 0.1, a, rz=0.12)
    P += Y.scraps(r, 80, 70, 195, (-30, 8), 360, 0.42, (1.2, 5.0), ("sup", "deck", "sup"), 0.7) + Y.scraps(r, 24, 20, 78, (-15, 6), 440, 0.42, (1.2, 4.2), ("hull", "sup", "deck"), 0.7) + Y.scraps(r, 18, 60, 190, (17, 3.5), 520, 0.42, (1.0, 4.0), ("low", "hull"), 0.6)
    return P


OUT = ("bitts", "winch", "cowl", "anchor", "boat", "door", "window", "capstan", "skylight", "binnacle", "porthole", "windlass", "bench")


class Slump(Lay):
    """On her starboard side and falling in: how high each part still stands; the broken bow turned a little away, the stern settled by the crack."""
    sq = 0

    def __call__(self, v):
        v = np.asarray(v, float); d = self.L / 2 - v[:, 2]; o = v; v = super().__call__(v)
        if self.sq:
            s = np.interp(d, [0, 30, 70, 78, 120, 150, 182, 187, 214], [0.92, 0.86, 0.72, 0.68, 0.58, 0.55, 0.62, 0.56, 0.5]) * (0.95 + 0.1 * fbm(o * [0.3, 0.3, 1], 0.06, 93, 2)); h = np.maximum(v[:, 1], 0); v[:, 1] = np.where(v[:, 1] > 0, v[:, 1] * s, v[:, 1]); v[:, 0] -= (1 - s) * h * 0.34
            k = sstep(74, 100, d) * np.clip(h / 12, 0, 1); v[:, 1] -= k * (4.4 * np.clip(fbm(o, 0.055, 97, 2) - 0.4, 0, 1) * 2 + 1.3 * (fbm(o, 0.17, 98, 2) - 0.4))
            b = d < 73; v[:, 0] += b * ((73 - d) * 0.14 + 1.6); v[:, 2] += b * 3.0; v[:, 1] -= b * 0.035 * (73 - d); e = d > 184; v[:, 0] -= e * ((d - 184) * 0.05 + 0.5); v[:, 2] -= e * 1.0
        return v


LAY = Slump(L, math.radians(-76), 0.0, 105, 300, warp=0.25)


def wreck():
    Y.mode(False); r = np.random.default_rng(1956); lay, sand = LAY, Lay(L, 0, 0, 105, 360, warp=0); T, Tg = Things(L, lay, lay.turn, OUT), Things(L, sand, sand.turn, OUT)
    h, i, g = split(keep(hull(T, r))), split(keep(inside(T, r))), keep(seabed(Tg, r)); q = h.v[(h.v[:, 1] < PR) & (dist(h.v) > 60) & (dist(h.v) < 170)]; lay.sq = 0; lay.rest(q, 2.6); lay.sq = 1; lay.to = (6.0, 0.0); h.v, i.v = lay(h.v), lay(i.v); print("lift", round(lay.lift, 2))
    for n, q in (("hull", h), ("inside", i), ("sand", g)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    N = Nets(merge([h, g])); nets = merge([N.drape(-2, zd(24), 13, 14, 501), N.drape(-4, zd(62), 15, 12, 502), N.drape(-9, zd(114), 14, 13, 503), N.drape(-30, zd(92), 13, 12, 504), N.drape(-6, zd(178), 14, 12, 505), N.drape(-29, zd(150), 12, 12, 506)] + [N.curtain((4, zd(8)), (-4, zd(26)), 5.0, 601), N.curtain((-5, zd(84)), (-9, zd(100)), 6.0, 602), N.curtain((-4, zd(150)), (-8, zd(166)), 5.0, 603), N.curtain((-25, zd(108)), (-34, zd(120)), 4.0, 604)])
    return h, i, g, nets, (T, Tg)


# ── As she sailed ────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1953); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = Y.waterline(Y.waterline(Y.hull(0.02, L - 0.02, 0, 21, cell=3.4), lambda d: UP + Y.deck_at(d) - PR + 0.05), WL - 0.2) + ends(T, r) + upper(T, r)
    Y.row(T, 8, 205, up(17.3), 1.9); Y.row(T, 12, 204, up(14.7), 1.8); Y.row(T, 20, 200, up(12.0), 2.1)
    for s in (-1, 1): P += [Y.paint(5.4, 211, up(13.2), up(13.45), s, C["white"], 0.12)] + Y.name("ANDREA DORIA", 15.0, up(17.2), 0.95, s, C["red"])
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit
