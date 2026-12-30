"""
The wreck of the ferry Salem Express, lying on her starboard side off Safaga. Used by Q1417751_salem_express.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

A grave: officially 470 people died in her. What can be entered here are the three places published accounts describe (the
car deck, the self-service restaurant, the bridge); the cabins are shut with plates, as many openings of the real wreck
were. No luggage, no personal things and no human remains are shown, on purpose.

Shape after photographs of her sailing (faktaomfartyg.se) and accounts of the wreck (CDWS, Divernet, Wikipedia fr/en):
114.99 x 17.84 x 4.92 m, two slim funnels side by side, a curved bridge front with rows of square windows, two boats a side,
bow visor and stern door, two screws and one rudder, corrugated sheets of the awning on the sand. Heights of the decks, the
rooms, the cars and the place of each thing are a reasonable reconstruction, not a survey.

Coordinates while building: the ship upright (tools/hullkit.py), x+ = port. Down is towards x− (starboard) once she lies there.
"""
from __future__ import annotations

import math

import numpy as np

from meshkit import Mesh, merge, box, cyl, lathe, tube, sstep, fbm
from wreckkit import refine, tear, wall, torn_plate, bent_frame, railing, weld
from hullkit import Ship, Things, corrode, bar, qmul, _q

L, B, WL = 115.0, 17.84, 4.92
LIST = math.radians(89)
MD, PD, PR, ED, SD, BD, RF = 5.4, 9.6, 12.2, 14.8, 17.6, 20.6, 23.4      # car deck, cabins, promenade, boats, sun deck, bridge, its roof
F0, AFT = 26.5, 103.0                                                   # the front of the houses; where the side drops to the stern deck
WHITE, BOTTOM, DECK = (0.56, 0.55, 0.51), (0.3, 0.12, 0.09), (0.27, 0.3, 0.28)
STEEL, DARKS, CREAM, SILT, WOOD = (0.36, 0.34, 0.31), (0.17, 0.155, 0.145), (0.56, 0.54, 0.47), (0.56, 0.51, 0.42), (0.36, 0.27, 0.18)
BLUE, BLACK, SHEET = (0.12, 0.2, 0.42), (0.08, 0.08, 0.085), (0.36, 0.42, 0.4)
SX, SDD, SY, SR = 3.5, 106.0, 2.2, 1.75                                 # the screws
FN = (73.6, 78.6, 4.7)                                                  # the funnels: d, d, x


def stem(y): return np.interp(np.asarray(y, float), [0, 1.5, 4.9, 10, 17], [9.0, 6.4, 4.8, 2.7, 0.0])


def yb_of(d):
    u = np.clip((np.asarray(d, float) - 86) / 26, 0, 1); return 4.2 * u * u * (3 - 2 * u)


def half(d, y=None):
    d = np.asarray(d, float); y = np.asarray(PR if y is None else y, float); k = sstep(3.0, 14.5, y)
    E = 47 - 24 * k; u = np.clip((d - stem(y)) / E, 0, 1); w = np.sin(u * math.pi / 2) ** (1.1 - 0.42 * k)
    w = np.maximum(w * (1 - 0.13 * sstep(92, 115, d) * (1 - 0.5 * sstep(6, 12, y))), 0.0015)
    yb = yb_of(d); ref = np.maximum(6.0, yb + 2.6); q = np.clip((y - yb) / (ref - yb), 0, 1); mid = np.clip(d / 44, 0, 1) * (1 - 0.75 * sstep(80, 110, d))
    return B / 2 * w * (1 - (1 - q) ** (1.6 + 7 * mid ** 2))


ROWS = [0, 1.1, 2.4, 3.7, 5.0, 6.4, 7.9, 9.4, 10.9, 12.4, 13.9, 15.4, 16.9, 18.4]
S = Ship(L, half, lambda d: PR + 0 * np.asarray(d, float), ROWS, 7.0); S.keel = yb_of
SI = Ship(L, lambda d, y=None: np.maximum(half(d, y) - 0.04 - 0.4 * sstep(78, 98, np.asarray(d, float)) * (1 - sstep(7.5, 9.5, np.asarray(PR if y is None else y, float))), 0.002), S.deck, ROWS, 7.0)     # her inner side: clear of the plates where the stern is cut up
zd, dist = S.zd, S.dist
W = lambda d, y: float(half(d, y))


def fore(d): return ED + 1.2 * np.clip(1 - np.asarray(d, float) / F0, 0, 1) ** 1.5             # the forecastle, with its sheer


def top_of(d): return float(fore(d)) + 1.0 if d < F0 else SD if d < 43 else ED + 0.05 if d < AFT else PR + 0.25


# Windows of the ship's side: (d, y, width, height). The cabins' are plated over; the restaurant's are open.
CABINS = [(q, PD + 1.4, 0.55, 0.55) for q in np.arange(31, 100, 2.7)]
REST = [(q, PR + 1.35, 1.0, 0.75) for q in np.arange(82.5, 101, 2.3)]
LOUNGE = [(q, PR + 1.4, 2.2, 1.0) for q in (32, 36.4, 40.8, 45.2, 49.6, 54)] + [(q, PR + 1.4, 0.8, 0.7) for q in np.arange(58, 80.5, 2.4)] + [(q, ED + 1.6, 2.0, 1.0) for q in (34.6, 38.8)]
SIDE_DOOR = (62.0, MD + 1.75, 3.2, 3.1)                                                      # a loading door in the port side, gone
STERN_DOOR = (-1.7, 1.7, MD + 0.05, MD + 4.0)


# ── How she lies ─────────────────────────────────────────────────────────────
def bent(v):
    out = v.copy()
    for c in (0, 1, 2): out[:, c] += (fbm(v, 0.12, 390 + c, 2) - 0.5) * 2 * (0.1 if c != 1 else 0.06)
    return out


_LIFT = [0.0, 0.0]


def place(v):
    v = bent(np.asarray(v, float)); s, c = math.sin(LIST), math.cos(LIST); x, y = v[:, 0].copy(), v[:, 1].copy()
    v[:, 0] = x * c - y * s + _LIFT[0]; v[:, 1] = x * s + y * c + _LIFT[1]; return v


# What lies on the starboard side, now the floor: its own up is towards x+
def low(m, x, y, z, spin=0.0): return m.R(0, spin, 0).R(0, 0, -math.pi / 2).T(x, y, z)


def q_low(spin=0.0): return qmul(_q(-math.pi / 2, 2), _q(spin, 1))


def silt(d0, d1, y0, y1, w, seed, deep=0.4, step=1.0):
    m = S.silt(d0, d1, y0, y1, w, SILT, seed, deep, step); m.v[:, 0] *= -1; m.f = m.f[:, ::-1]; return m


def boards(r, d0, d1, y0, y1, w, n, cols=(CREAM, WOOD, STEEL)):
    P = []
    for _ in range(n):
        d, y, s = r.uniform(d0, d1), r.uniform(y0, y1), r.uniform(0.5, 1.9)
        P.append(low(box(s, 0.035, r.uniform(0.12, 0.8), cols[r.integers(len(cols))]).R(r.normal(0, 0.06), 0, r.normal(0, 0.06)), -w(d, y) + 0.14, y, zd(d), r.uniform(0, 6.28)))
    return P


def hanging(r, d0, d1, y0, y1, w, n, ln=(0.4, 2.0)):
    P = []
    for _ in range(n):
        d, y, q = r.uniform(d0, d1), r.uniform(y0, y1), r.uniform(*ln); a = w(d, y); u, k = r.normal(0, 0.2, 2)
        P.append(tube([(a, y, zd(d)), (a - q * 0.5, y + u * 0.4, zd(d) + k * 0.4), (a - q, y + u - 0.1 * q, zd(d) + k)], r.uniform(0.012, 0.032), DARKS, seg=4))
    return P


# ── Hull ─────────────────────────────────────────────────────────────────────
def livery(d, y): return np.where((np.asarray(y) < WL + 0.25)[:, None], BOTTOM, WHITE)


def cut_side(p, s):
    d, y = dist(p), p[:, 1]; f = np.minimum(stem(y) - d, 0.6)
    for a, b, w, h in REST: f = np.maximum(f, np.minimum(w / 2 - np.abs(d - a), h / 2 - np.abs(y - b)))
    if s > 0:
        a, b, w, h = SIDE_DOOR; f = np.maximum(f, np.minimum(w / 2 - np.abs(d - a), h / 2 - np.abs(y - b)))
    else:                                                                                      # holed on the reef, starboard bow (its place approximate)
        f = np.maximum(f, 0.6 * (1 - np.hypot((d - 17) / 3.6, (y - 4.6) / 1.5) + 0.7 * (fbm(p, 0.9, 5, 2) - 0.5)))
    return f


def panes(K, y_off=0.0, col=DARKS):
    """The plates over the windows of the cabins and lounges, a hand's breadth proud of nothing: flush, dark, framed."""
    P = []
    for d, y, w, h in K:
        for s in (-1, 1):
            nd, nh = max(1, round(w / 0.7)), 1; ds, ys = np.linspace(d - w / 2, d + w / 2, nd + 1), np.linspace(y - h / 2, y + h / 2, nh + 1)
            lean = 0.35 if w > 1.5 else 0.0
            v = [(s * (W(a, b) + 0.1), b, zd(a + lean * (b - y))) for b in ys for a in ds]; n = nd + 1
            f = [t for j in range(nd) for t in ((j, j + 1, j + n), (j + 1, j + n + 1, j + n))]; f = f if s < 0 else [t[::-1] for t in f]
            P.append(Mesh(v, f, col)); q = [v[0], v[nd], v[nd + n], v[n], v[0]]; P.append(tube([(x + s * 0.01, yy, z) for x, yy, z in q], 0.035, STEEL, seg=4))
    return P


def visor():
    """The bow visor: the shell of the stem from the car deck up, jolted a little way open."""
    ds = np.linspace(0, 8.5, 8); ys = np.linspace(MD - 0.6, 13.6, 9); P = []
    for s in (-1, 1):
        v = [(s * (W(max(d, float(stem(y)) + 0.02), y) + 0.16), y, zd(max(d, float(stem(y)) + 0.02))) for d in ds for y in ys]; n = len(ys)
        f = [t for i in range(len(ds) - 1) for j in range(n - 1) for q in [i * n + j] for t in ((q, q + n, q + 1), (q + 1, q + n, q + n + 1))]; P.append(Mesh(v, f if s > 0 else [t[::-1] for t in f], WHITE))
    return merge(P)


def screw(s, col=STEEL):
    import Q25173_wreck as TI
    m = TI.screw(SR, 4, s); m.c[:] = col; return m


def funnel_mesh():
    """Slim, 4.8 m long, 2 m wide, 10 m high, raked aft: white, a black top."""
    t = np.linspace(0, 2 * math.pi, 29)[:-1]; ys = [0, 1.4, 2.8, 4.2, 5.6, 7.0, 7.9, 7.92, 9.0, 10.0]; n = len(t); v, c = [], []
    for y in ys:
        for a in t:
            v.append((1.05 * np.sign(math.sin(a)) * abs(math.sin(a)) ** 0.5, y + (0.35 * math.cos(a) if y == 10.0 else 0), (2.5 - 0.07 * y) * np.sign(math.cos(a)) * abs(math.cos(a)) ** 0.7 - 0.2 * y)); c.append(BLACK if y > 7.91 else WHITE)
    f = [w for i in range(len(ys) - 1) for j in range(n) for q, w_ in [(i * n + j, i * n + (j + 1) % n)] for w in ((q, w_, q + n), (w_, w_ + n, q + n))]
    m = Mesh(v, f); m.c = np.array(c, float); return m


def letter_s(col, s=1):
    """The S of her owners, for the outer side of each funnel."""
    a = np.r_[np.linspace(0.5, 4.71, 11)]; up = [(0.62 * math.cos(q), 0.62 + 0.62 * math.sin(q)) for q in a]; dn = [(-x, -y) for x, y in up[::-1]]
    return tube([(0, y, -x * s) for x, y in up + dn[1:]], 0.17, col, seg=6)


def front(y0=ED, y1=RF, holes=True):
    """The curved, raked front of the bridge block with its rows of square windows."""
    w = 8.2; X = np.linspace(-w, w, 42); Y = np.arange(y0, y1 + 0.01, (y1 - y0) / 16); face = lambda x, y: F0 + 0.6 + 4.6 * (np.abs(x) / w) ** 2.4 + 0.2 * (y - y0)
    v = [(x, y, zd(float(face(x, y)))) for y in Y for x in X]; n = len(X); f = [t for i in range(len(Y) - 1) for j in range(n - 1) for q in [i * n + j] for t in ((q, q + 1, q + n), (q + 1, q + n + 1, q + n))]
    m = Mesh(v, f, WHITE); W3 = [(x, BD + 1.55, 0.27, 0.42) for x in np.linspace(-7.5, 7.5, 21)]
    if holes:
        g = lambda p: np.maximum.reduce([np.minimum(b - np.abs(p[:, 0] - a), h - np.abs(p[:, 1] - y)) for a, y, b, h in W3])
        m = tear(refine(weld(m), 0.32, lambda p: np.abs(g(p)) < 0.3), g, thick=0.06)
    pl = [box(0.62, 0.6, 0.06, DARKS).T(x, y, zd(float(face(x, y + 0.3)) - 0.05)) for y in (ED + 1.2, SD + 1.2) for x in np.linspace(-6.4, 6.4, 7)]
    return m, pl, face


def side(x, a, b, s): return ((x, zd(b)), (x, zd(a))) if s > 0 else ((x, zd(a)), (x, zd(b)))


def outside(T, r):
    P = S.shell(0.02, L - 0.02, top_of, livery, 0.07, 21, cut=cut_side, where=lambda p: sstep(9.8, 13, p[:, 1]), cell=2.6) + panes(CABINS + LOUNGE)
    P.append(visor().T(0, 0, -zd(9)).R(-0.07, 0, 0).T(0, 0.25, zd(9) + 0.45))
    P.append(corrode(S.cross(L - 0.03, float(yb_of(L)) + 0.05, PR + 0.25, [STERN_DOOR], WHITE, cell=1.0), 0.06, 24)); P.append(refine(box(3.4, 4.1, 0.12, STEEL), 1.2).R(-1.25, 0, 0).T(0, MD, zd(L + 0.1)))
    # forecastle: two windlasses, hatches, rails; anchors home in their hawses
    P.append(corrode(S.floor(0.6, F0 + 6, lambda d: float(fore(min(d, F0))), lambda d: W(d, float(fore(min(d, F0)))) - 0.05, [], DECK), 0.05, 31, fine=1.2))
    for s in (-1, 1):
        T.put("winch", 11.0, s * 2.0, float(fore(11)), 0.0 if s > 0 else math.pi); T.put("winch", 109.5, s * 3.6, PR, math.pi / 2)
        for d in (5.0, 8.4, 16.5, 21.5): T.put("bitts", d, s * (W(d, 15) - 0.95), float(fore(d)))
        for d in (105.5, 112.6): T.put("bitts", d, s * (W(d, PR) - 0.8), PR)
        T.put("vent", 18.5, s * 2.6, float(fore(18.5))); T.put("vent", 24.0, s * 4.6, float(fore(24)))
        x = W(9.6, 12.4); P += [refine(box(0.5, 1.9, 0.35, DARKS), 1.0).T(s * (x + 0.12), 11.2, zd(9.6)), refine(box(0.55, 0.4, 1.8, DARKS), 1.0).T(s * (x + 0.05), 10.9, zd(9.6))]
        P.append(railing([(s * (W(d, PR) - 0.1), PR + 0.2, zd(d)) for d in np.linspace(AFT + 0.6, L - 0.3, 6)], 50 + s, STEEL, h=0.9, gap=0.25, post=1.5))
        P.append(railing([(s * (W(d, ED) - 0.1), ED, zd(d)) for d in np.linspace(44, 101, 20)], 52 + s, STEEL, h=1.05, gap=0.3 if s > 0 else 0.6, post=1.6))
    P.append(refine(box(2.6, 0.7, 2.6, WHITE), 1.2).T(0, float(fore(20.5)), zd(20.5)))
    # decks
    hh = lambda y: (lambda d: W(d, y) - 0.05)
    P.append(corrode(S.floor(80, L - 0.05, PR, hh(PR), [], DECK), 0.05, 33, fine=1.2)); P.append(corrode(S.floor(32, AFT, ED, hh(ED), [(86.0, 89.0, -1.5, 1.5)], DECK), 0.07, 34, fine=1.1, cell=2.4))
    P.append(corrode(S.floor(31.6, 98, SD, lambda d: 8.3 if d < 43 else 8.0, [], DECK), 0.09, 35, fine=1.1, cell=2.4)); P.append(corrode(S.floor(33, 43.5, BD, lambda d: 8.2, [], DECK), 0.04, 36)); P.append(corrode(S.floor(32.4, 43.2, RF, lambda d: 8.4, [], WHITE), 0.08, 37, fine=1.0))
    m, pl, face = front(); P += [corrode(m, 0.03, 41, cell=9, fine=0.8)] + pl
    v = []                                                                                    # the roofs, from the straight edge to the curved front
    for y, d1 in ((ED, 33), (SD, 33), (BD, 33.2), (RF, 33)):
        X = np.linspace(-8.2, 8.2, 15); q = [(x, y, zd(float(face(x, y)))) for x in X] + [(x, y, zd(d1)) for x in X]; P.append(Mesh(q, [t for j in range(14) for t in ((j, j + 1, j + 15), (j + 1, j + 16, j + 15))], WHITE if y == RF else DECK))
    # block of the bridge, its sides and back
    for s in (-1, 1):
        P.append(corrode(wall(*side(s * 8.2, 32.4, 43, s), SD, BD, [], WHITE, 1.3), 0.05, 43 + s)); H = [(q, 1.55, 1.0, 0.85) for q in (2.2, 4.4)] + [(7.8 if s > 0 else 2.8, 1.1, 1.0, 2.1)]
        P.append(corrode(wall(*side(s * 8.2, 32.4, 43, s), BD, RF, H, WHITE, 1.3), 0.05, 45 + s)); P += [refine(box(0.08, 0.95, 10.6, WHITE), 1.4).T(s * 8.3, RF, zd(37.8))]
        fl = box(2.2, 0.12, 3.4, DECK); P += [refine(fl, 1.2).T(s * 9.3, BD - 0.06, zd(37.0)), refine(box(0.08, 1.1, 3.4, WHITE), 1.2).T(s * 10.4, BD, zd(37.0))] + [refine(box(2.2, 1.1, 0.08, WHITE), 1.2).T(s * 9.3, BD, zd(e)) for e in (35.3,)]
    P.append(corrode(wall((-8.2, zd(43)), (8.2, zd(43)), ED, RF, [(12.0, BD - ED + 1.05, 1.0, 2.1), (4.4, BD - ED + 1.5, 1.2, 0.9)], WHITE, 1.4), 0.05, 48))
    # the long house on the boat deck: shut; doors and windows plated; the promenade outside it, under the sun deck
    for s in (-1, 1):
        P.append(corrode(wall(*side(s * 6.2, 43, 96, s), ED, SD, [], CREAM, 1.5), 0.0, 51 + s))
        for q in np.arange(46, 94, 3.2): P.append(box(0.06, 0.7, 0.8, DARKS).T(s * 6.22, ED + 1.2, zd(q)))
        for q in (52.0, 68.0, 84.0): T.put("door", q, s * 6.24, ED, math.pi / 2 * s)
        for q in np.arange(47, 97, 4.0): P.append(refine(box(0.14, SD - ED, 0.55, WHITE), 1.3).T(s * 7.85, ED, zd(q)))
        P.append(railing([(s * 7.9, SD, zd(d)) for d in np.linspace(44, 97, 18)], 55 + s, STEEL, h=1.0, gap=0.35 if s > 0 else 0.6, post=1.6))
        for d in (52.0, 76.0):                                                                   # davits: none swung out; the boats are gone
            for e in (-2.7, 2.7): P.append(tube([(s * 7.4, SD, zd(d + e)), (s * 7.6, SD + 2.3, zd(d + e)), (s * 7.9, SD + 2.9, zd(d + e)), (s * 8.9, SD + 3.1, zd(d + e))], 0.13, STEEL, seg=6))
        for d in (88.0, 95.0): P.append(refine(tube([(s * 5.4, SD, zd(d)), (s * 5.4, SD + 1.6, zd(d)), (s * 6.2, SD + 3.2, zd(d + (-4 if d < 90 else 4)))], 0.16, WHITE, seg=6), 1.5))
        for d in (47.0, 60.0, 65.0, 85.0): T.put("vent", d, s * 4.4, SD)
        # rafts' cradles and lockers
        P += [refine(box(1.0, 0.7, 2.4, WHITE), 1.2).T(s * 6.6, SD, zd(q)) for q in (62.0, 67.0)]
        f = funnel_mesh(); f = corrode(f, 0.16, 71 + s, cell=1.3, fine=0.8, where=lambda p: sstep(3, 9, p[:, 1])); P.append(f.T(s * FN[2], SD + 0.02, zd((FN[0] + FN[1]) / 2) + 0.9))
        P.append(letter_s(np.array(BLUE) * 1.1, s).T(s * (FN[2] + 1.12), SD + 5.2, zd((FN[0] + FN[1]) / 2) - 0.2))
        P += [cyl(0.3, 0.3, 9.2, DARKS, seg=8, caps=False).R(-0.2, 0, 0).T(s * FN[2], SD, zd(76.1 + e) + 0.9) for e in (-0.9, 0.7)]
    P.append(corrode(wall((-6.2, zd(96)), (6.2, zd(96)), ED, SD, [], CREAM, 1.5), 0.0, 57)); P += [refine(box(6.4, 2.6, 13.0, WHITE), 1.8).T(0, SD, zd(75.5)), refine(box(5.0, 2.3, 8.0, WHITE), 1.8).T(0, SD, zd(54.0))]
    y = SD + 7.4; P += [tube([(-3.7, y + q, zd(77.2 + e)), (3.7, y + q, zd(77.2 + e))], 0.06, STEEL, seg=5) for q in (0, 0.9) for e in (-0.5, 0.5)] + [tube([(0, y, zd(77.2)), (0, y + 6.5, zd(77.6))], 0.14, DARKS, seg=7)]      # catwalk and light mast
    # the mast behind the bridge: a tall raked blade
    P += [refine(lathe([(0.95, 0), (0.6, 3.5), (0.32, 9.5)], WHITE, seg=9).R(0.14 * -1, 0, 0), 1.6).T(0, RF, zd(41)), refine(box(4.2, 0.14, 0.3, WHITE), 1.2).T(0, RF + 6.6, zd(41.9)), refine(box(2.6, 0.3, 0.25, DARKS), 1.2).T(0, RF + 5.0, zd(40.6)), tube([(0, RF + 9.0, zd(42.2)), (0, RF + 12.6, zd(42.7))], 0.09, WHITE, seg=6)]
    # the frame of the awning over the after decks; its sheets have gone to the sand
    for a, b, y0 in ((97.5, 102.5, ED), (103.5, 114.0, PR)):
        for s in (-1, 1):
            for d in np.arange(a, b, 3.0): P.append(tube([(s * (W(d, PR) - 0.3), y0, zd(d)), (s * (W(d, PR) - 0.3), y0 + 2.5, zd(d))], 0.05, STEEL, seg=4))
            P.append(tube([(s * (W(d, PR) - 0.3), y0 + 2.5, zd(d)) for d in np.linspace(a, b, 5)], 0.05, STEEL, seg=4))
        P += [tube([(x, y0 + 2.5 + 0.25 * (1 - (x / 8) ** 2), zd(d)) for x in np.linspace(-W(d, PR) + 0.3, W(d, PR) - 0.3, 6)], 0.045, STEEL, seg=4) for d in np.arange(a, b, 1.5) if r.random() < 0.75]
    # the after wall of the promenade deck: two doors to the restaurant, one of them open
    w = W(AFT, PR + 1) - 0.06; P.append(corrode(wall((-w, zd(AFT)), (w, zd(AFT)), PR, ED, [(w + 4.2, 1.05, 1.5, 2.1), (w - 4.2, 1.05, 1.5, 2.1)], WHITE, 1.3), 0.06, 58))
    # screws, shafts, one rudder between them
    for s in (-1, 1):
        P.append(screw(s).R(0, 0, 0.4 + s).T(s * SX, SY, zd(SDD))); P.append(cyl(0.3, 0.38, 11.0, STEEL, seg=12).R(math.pi / 2, 0, 0).T(s * SX, SY, zd(SDD - 0.2)))
        for e in (-1, 1): P.append(refine(box(0.28, 2.6, 1.0, BOTTOM), 1.2).R(0, 0, e * 0.42).T(s * SX + e * 0.1, SY + 0.1, zd(SDD - 1.4)))
        P.append(refine(box(0.35, 0.3, 24.0, BOTTOM), 2.0).R(0, 0, s * -0.7).T(s * 7.9, 1.25, zd(58)))                                                     # bilge keel
    P += [refine(box(0.38, 3.7, 2.6, BOTTOM), 1.2).T(0, 0.5, zd(109.6)), cyl(0.24, 0.24, 1.6, STEEL, seg=8).T(0, 3.9, zd(109.2))]
    sk = box(0.5, 3.4, 14.0, BOTTOM); k = (sk.v[:, 2] < 0) & (sk.v[:, 1] < 1); sk.v[k, 1] += 2.6; P.append(refine(sk, 1.6).T(0, 0.5, zd(98.0)))
    return P


# ── Inside: the car deck, the restaurant, the bridge ─────────────────────────
def inside(T, r):
    P, CP = [], []; hw = lambda y: (lambda d: float(SI.half(d, y)) - 0.02); g = lambda d, y: float(SI.half(d, y)) - 0.01
    P.append(S.floor(9.5, L - 0.05, MD, hw(MD), [], DECK)); P.append(S.floor(9.5, L - 0.05, PD, hw(PD), [], STEEL)); P.append(S.cross(9.5, MD, PD, [(-1.6, 1.6, MD + 0.05, MD + 4.0)], STEEL))
    P += [bar((-W(d, PD) + 0.1, PD - 0.03, zd(d)), (W(d, PD) - 0.1, PD - 0.03, zd(d)), 0.4, 0.14, DARKS, 4) for d in np.arange(11, 114, 2.4)] + SI.frames(11, 114, lambda d: MD + 0.05, lambda d: PD - 0.1, 1.6, DARKS, 0.28, skip=lambda d, s: s > 0 and 60.2 < d < 63.8)
    P += [refine(box(2.6, PD - MD, 22.0, STEEL), 1.9).T(0, MD, zd(57.0))]                                                                                  # the casing in the middle
    for d in np.r_[np.arange(16, 45, 7.2), np.arange(72, 112, 7.2)]: P.append(refine(box(0.3, PD - MD, 0.3, STEEL), 1.6).T(0, MD, zd(d)))
    P.append(silt(10.5, 60, MD + 0.1, PD - 0.15, g, 121, 0.45, 1.2)); P.append(silt(60, L - 0.6, MD + 0.1, PD - 0.15, g, 122, 0.45, 1.2)); P += boards(r, 14, 110, MD + 0.5, PD - 0.5, lambda d, y: W(d, y) - 0.5, 22, (WOOD, STEEL)) + hanging(r, 12, 112, MD + 1.8, PD - 0.3, lambda d, y: W(d, y) - 0.05, 90, (0.6, 3.2))
    for y, x, rad in ((PD - 0.55, 6.6, 0.12), (PD - 0.47, 3.2, 0.09), (PD - 0.55, -5.4, 0.12)):
        d = 14.0
        while d < 106:
            e = min(110, d + r.uniform(9, 20)); sag = r.choice([0, 0, 1.2, 2.2]); lim = min(W(d, y), W(e, y)) - 0.4; xx = math.copysign(min(abs(x), lim), x); P.append(tube([(xx - sag * math.sin(math.pi * t) ** 1.5, y, zd(d + (e - d) * t)) for t in np.linspace(0, 1, 7)], rad, STEEL, seg=6)); d = e + r.uniform(0.2, 2)
    # the cars, in heaps against the starboard side: across the ship's height there is room for two
    k = 0
    for d in np.arange(16, 108, 5.3):
        for lay in range(3):
            if r.random() < 0.12 + 0.3 * lay: continue
            dd = d + r.normal(0, 0.5); x = -(min(W(dd - 2, MD + 1.4), W(dd + 2, MD + 1.4)) - 0.42) + 1.42 * lay; how = r.random()
            q = q_low(r.normal(0, 0.12) + (math.pi if r.random() < 0.5 else 0)); y = MD + 1.75 + r.uniform(-0.6, 0.7)
            if how < 0.3: q = qmul(q, _q(math.pi, 2)); x += 1.4                                    # on her roof
            elif how < 0.5: q = qmul(q, _q(r.choice([-1, 1]) * r.uniform(0.2, 0.4), 2)); x += 0.35
            T.put(f"car_{k % 4}", dd, x, y, q=q); k += 1
    for d, x, h in ((31.0, -3.7, 0), (87.0, -4.4, 2)): T.put(f"lorry_{h}", d - 3, -(W(d, MD + 1.4) - 1.7), MD + 0.1, q=_q(0.03, 1))
    # the restaurant: shut forward; its tables still screwed to the deck, now a wall
    ww = lambda d, y=0: W(d, PR + 1) - 0.1; a = ww(81); P.append(corrode(wall((a, zd(81)), (-a, zd(81)), PR, ED, [], CREAM, 1.4), 0.0, 93))
    P += [refine(box(0.9, 1.05, 7.0, STEEL), 1.3).T(-1.6, PR, zd(86.0)), refine(box(0.5, 1.9, 7.0, CREAM), 1.5).T(1.6, PR, zd(86.0))]                                           # the counter and what stands behind it
    P += [bar((-ww(d), ED - 0.03, zd(d)), (ww(d), ED - 0.03, zd(d)), 0.18, 0.09, DARKS, 3) for d in np.arange(82, 102.6, 2.1)] + [refine(cyl(0.1, 0.1, ED - PR, CREAM, seg=8), 1.4).T(x, PR, zd(d)) for d in (92.0, 98.0) for x in (-2.6, 2.6)]
    m = S.floor(81.1, AFT - 0.1, PR + 0.03, lambda d: ww(d), [], (0.2, 0.17, 0.15)); CP.append(m)
    for d in (91.0, 94.0, 97.0, 100.0):
        for x in (-6.4, -3.9, -1.2, 1.4, 4.1, 6.6): T.put("table", d, x, PR + 0.05, math.pi / 2)
    for _ in range(26): T.put("seat", r.uniform(83, 102), -(ww(92) - 0.55 - abs(r.normal(0, 0.35))), r.uniform(PR + 0.5, ED - 0.6), q=qmul(q_low(r.uniform(0, 6.28)), _q(r.choice([0, 1.5, -1.5]), 0)))
    for d in (84, 90, 96):
        for x in (-5, 0, 5): T.put("lamp", d, x, ED - 0.05, 0, s=0.8)
    P.append(silt(81.3, AFT - 0.3, PR + 0.1, ED - 0.1, lambda d, y: ww(d), 101, 0.26)); P += boards(r, 82, 102, PR + 0.4, ED - 0.3, lambda d, y: ww(d) - 0.15, 16) + hanging(r, 82, 102, PR + 1.6, ED - 0.1, lambda d, y: ww(d), 14, (0.3, 1.4))
    # the bridge: consoles with few instruments left, the wheel
    for x in (-5.2, -1.9, 1.9, 5.2): T.put("console", 34.6 + 0.05 * x * x, x, BD, math.pi)
    T.put("console", 41.6, -4.0, BD, 0.0); T.put("table", 40.0, 3.6, BD, 0.0, s=(1.4, 1.1, 1.2)); P.append(refine(box(0.6, 1.0, 0.5, STEEL), 0.9).T(0, BD, zd(35.4)))
    P.append(tube([(0.3 * math.cos(q), BD + 1.15 + 0.3 * math.sin(q), zd(35.8)) for q in np.linspace(0, 6.283, 15)], 0.025, DARKS, seg=4)); P.append(silt(33.4, 42.6, BD + 0.1, RF - 0.1, lambda d, y: 8.15, 104, 0.26))
    P += boards(r, 34, 42, BD + 0.4, RF - 0.4, lambda d, y: 8.05, 8) + hanging(r, 34, 42, BD + 1.6, RF - 0.1, lambda d, y: 8.15, 10, (0.3, 1.3)) + hanging(r, 45, 95, ED + 1.8, SD - 0.1, lambda d, y: 7.7, 18, (0.3, 1.2))
    return P, CP


# ── On the sand, beside her decks ────────────────────────────────────────────
def sheet(r, n=9):
    """A corrugated sheet of the awning, 1 x 2.6 m."""
    X, Z = np.linspace(-0.5, 0.5, 21), np.linspace(-1.3, 1.3, 5); c = r.uniform(-0.12, 0.12); v = [(x, 0.03 * math.cos(x * 2 * math.pi * 5) + c * z * z + 0.04, z) for z in Z for x in X]
    return Mesh(v, [t for i in range(4) for j in range(20) for q in [i * 21 + j] for t in ((q, q + 21, q + 1), (q + 1, q + 21, q + 22))], SHEET)


def open_boat(seed):
    """A lifeboat, 7.4 m, double-ended and open: bare hull, gunwale, thwarts; white, with what is left of a red paint."""
    T, U = np.linspace(-1, 1, 25), np.linspace(0, 1, 9); P = []
    for k, w0 in ((1.0, 0.0), (0.955, 0.06)):
        v = []
        for t in T:
            b = 1.32 * k * (1 - abs(t) ** 2.6) + 0.012; top = 1.15 + 0.3 * t * t; low = 0.05 + 0.75 * abs(t) ** 4 + w0
            v += [(s * b * math.sin(u * math.pi / 2) ** 0.62, low + (top - low) * (1 - math.cos(u * math.pi / 2)) ** 0.9, 3.7 * k * t) for s, u in [(-1, u) for u in U[::-1]] + [(1, u) for u in U[1:]]]
        n = 2 * len(U) - 1; f = [t for i in range(len(T) - 1) for j in range(n - 1) for q in [i * n + j] for t in ((q, q + 1, q + n), (q + 1, q + n + 1, q + n))]
        P.append(Mesh(v, f if k == 1.0 else [t[::-1] for t in f], WHITE)); rim = [v[i * n] for i in range(len(T))], [v[i * n + n - 1] for i in range(len(T))]
        if k == 1.0: P += [tube(e, 0.06, (0.3, 0.2, 0.14), seg=6) for e in rim]
    hull = P[0]; red = (fbm(hull.v, 0.8, seed, 2) > 0.62) & (hull.v[:, 1] > 0.35); hull.c[red] = (0.42, 0.07, 0.08)
    P += [box(2 * 1.32 * (1 - abs(z / 3.7) ** 2.6) - 0.12, 0.05, 0.28, WOOD).T(0, 0.82, z) for z in (-2.1, -0.8, 0.9, 2.2)] + [box(0.12, 0.12, 6.2, WOOD).T(0, 0.1, 0)]
    return refine(merge(P), 0.7)


def seabed(r, X):
    P, E = [], []                                                        # E: the boats, kept apart so that the sand does not pile up in them
    for k, (d, x, a, z) in enumerate(((74.0, 8.0, 0.25, 0.16), (55.0, 10.5, -0.5, -0.24), (84.0, 13.0, 1.1, math.pi - 0.2))):
        m = open_boat(40 + k).R(0, 0, z).R(0, a, 0); E.append(m.T(X - x, -float(m.v[:, 1].min()) - 0.12, zd(d)))
    for k in range(58): d = r.uniform(88, 116) if k < 40 else r.uniform(45, 90); P.append(sheet(r).R(r.normal(0, 0.14), r.uniform(0, 6.28), r.normal(0, 0.17)).T(X - 2.0 - abs(r.normal(0, 6.0)), 0.2 + 0.07 * (k % 4), zd(d)))
    for k in range(16): P.append(refine(torn_plate(r.uniform(0.9, 2.6), r.uniform(0.7, 1.8), (WHITE, STEEL)[k % 2], 160 + k, r.uniform(0.2, 0.7), 1), 1.4).R(r.uniform(-0.2, 0.2), r.uniform(0, 6.28), r.uniform(-0.2, 0.2)).T(X - 2 - abs(r.normal(0, 7)), 0.12, zd(r.uniform(28, 112))))
    for k in range(14): P.append(bent_frame(r.uniform(1.5, 4), r.uniform(-1, 1), DARKS, 200 + k).R(r.uniform(-0.2, 0.2), r.uniform(0, 6.28), 0).T(X - 2 - abs(r.normal(0, 6)), 0.08, zd(r.uniform(60, 114))))
    for k in range(5): P.append(tube([(X - 1.5, 0.1, zd(48 + 11 * k)), (X - 5, 0.08, zd(49.5 + 11 * k)), (X - 9, 0.06, zd(47 + 11 * k))], 0.03, DARKS, seg=4))
    return merge(P), merge(E)


def wreck():
    r = np.random.default_rng(1991); T = Things(L, place, _q(LIST, 2), ("winch", "bitts", "vent", "door"))
    keep = lambda P: merge([p for p in P if p is not None and len(p.f)])
    out = keep(outside(T, r)); a, cp = inside(T, r); ins, cp = keep(a), keep(cp)
    v = place(out.v[out.v[:, 1] < ED]); _LIFT[1] = -np.percentile(v[:, 1], 1.0) - 0.7; _LIFT[0] = PR * 0.75
    for m in (out, ins, cp): m.v = place(m.v)
    debris, boats = seabed(r, -ED + _LIFT[0])
    print("out", len(out.f), "in", len(ins.f), "debris", len(debris.f), "lift", np.round(_LIFT, 2), "top", round(float(out.v[:, 1].max()), 1), "low", round(float(out.v[:, 1].min()), 1)); return out, ins, debris, cp, boats, T


def things(K, T):
    import cargokit as CK
    from Q2603065_wreck import tint, lorry
    C = [(0.6, 0.6, 0.57), (0.14, 0.24, 0.42), (0.5, 0.42, 0.28), (0.45, 0.1, 0.08)]
    sh = {f"car_{k}": CK.tie(tint(K, K.part("lada"), c)) for k, c in enumerate(C)} | {f"lorry_{k}": lorry(K, k) for k in (0, 2)} | {"winch": CK.tie(K.part("winch"))}
    return T.out(K, sh)
