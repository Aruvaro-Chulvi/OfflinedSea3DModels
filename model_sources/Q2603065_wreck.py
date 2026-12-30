"""
The wreck of the MS Zenobia, lying on her port side, with what is inside: three decks of lorries, the engine rooms, the
restaurant with its tartan carpet, the washrooms, the laundry, cabins and the bridge. Used by Q2603065_zenobia.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After the photographs of 1979-80 (hhvferry.com, faktaomfartyg.se), her register (165.2 x 23.04 m, two seven-cylinder
diesels) and divers' accounts: the lorries of the covered decks in a heap against the port side, one or two of the open
deck still hanging from their chains and the rest on the sand; the blue saloon car, road rollers and a fork-lift on the
middle deck; the spare propeller below; bottles that float against what is now the ceiling. The arrangement of the rooms,
the machinery and the exact place of each thing are a reasonable reconstruction, not a survey.

Coordinates while building: those of the ship upright (tools/hullkit.py). Down is towards +x (port) once she lies there.
"""
from __future__ import annotations

import math

import numpy as np

from meshkit import Mesh, merge, box, cyl, lathe, tube, sstep, fbm, crumple
from wreckkit import weld, refine, tear, eaten, wall, torn_plate, bent_frame, railing
from hullkit import Ship, Things, corrode, bar, on_side, q_side, qmul, _q

L, B, WL = 165.2, 23.04, 7.7
LIST = math.radians(90)
TT, MD, UD, HD, AD, BD, RF = 2.0, 8.6, 14.8, 20.2, 22.9, 25.6, 28.4     # tank top; middle and upper car decks; restaurant, cabins, bridge, its roof
G0, G1 = 17.0, 92.0                                                         # the covered part of the upper car deck
BLUE, BOTTOM, WHITE = (0.13, 0.27, 0.37), (0.13, 0.15, 0.15), (0.53, 0.52, 0.48)
DECK, STEEL, DARKS = (0.27, 0.3, 0.27), (0.36, 0.34, 0.31), (0.2, 0.18, 0.165)
CREAM, SILT, WOOD, NAVY, GOLD = (0.58, 0.56, 0.48), (0.56, 0.51, 0.42), (0.36, 0.27, 0.18), (0.06, 0.08, 0.13), (0.62, 0.42, 0.12)
RED, ORANGE, BRONZE = (0.4, 0.1, 0.07), (0.75, 0.3, 0.08), (0.5, 0.38, 0.18)
RAMP = (99.0, 114.0, 2.2, 6.2)                                              # the ramp between the middle and the upper deck
LOWER = (86.0, 95.0, -3.0, 1.0)                                             # the way down to the lower hold
SX, SD, SY, SR = 4.7, 152.5, 3.0, 2.55                                      # the screws
FN = (117.0, 129.0, 9.6)                                                    # the funnels: d, d, x


# ── Her shape: raked, flared bow with a bulb; the stern cut up over two screws, a broad transom ──
def stem(y):
    return 9.0 * np.clip(1 - (np.asarray(y, float) - 6.0) / 10.4, 0, 1) ** 1.15


def yb_of(d):
    u = np.clip((np.asarray(d, float) - 126) / 32, 0, 1); return 6.7 * u * u * (3 - 2 * u)


def half(d, y=None):
    d = np.asarray(d, float); y = np.asarray(UD if y is None else y, float)
    k = sstep(3.5, 15.5, y); E = 56 - 35 * k; u = np.clip((d - stem(y)) / E, 0, 1); w = np.sin(u * math.pi / 2) ** (1.05 - 0.4 * k)
    w = np.maximum(w * (1 - 0.1 * sstep(135, 165, d) * (1 - sstep(7, 12, y))), 0.0015)
    yb = yb_of(d); ref = np.maximum(9.0, yb + 3.4); q = np.clip((y - yb) / (ref - yb), 0, 1); mid = np.clip(np.minimum(d / 60, 1), 0, 1) * (1 - 0.75 * sstep(118, 158, d))
    return B / 2 * w * (1 - (1 - q) ** (1.6 + 8.5 * mid ** 2))


ROWS = [0, 1.2, 2.9, 4.6, 6.3, 7.9, 9.6, 11.3, 13.0, 14.7, 16.5, 18.4, 20.2, 21.6, 23.1, 25.0]
S = Ship(L, half, lambda d: UD + 0 * np.asarray(d, float), ROWS, 8.0); S.keel = yb_of
zd, dist = S.zd, S.dist


def top_of(d):
    """The upper edge of the side: bulwark of the forecastle, the white side up to the cabins, the rail, the open deck's bulwark."""
    return UD + 1.5 if d < G0 else HD + 1.0 if d < 22 else AD if d < 50 else HD + 0.9 if d < G1 else UD + 1.1


WIN = [(q, HD + 1.55, 1.0, 0.8) for q in np.arange(24.0, 49.5, 1.95)]                 # windows of the restaurant deck, in the ship's side
PILOT = (70.0, MD + 1.25, 1.7, 2.3)


# ── How she lies ─────────────────────────────────────────────────────────────
def bent(v):
    out = v.copy(); y = v[:, 1]
    for c in (0, 1, 2): out[:, c] += (fbm(v, 0.11, 190 + c, 2) - 0.5) * 2 * (0.14 if c != 1 else 0.08)
    out[:, 0] += 0.5 * sstep(HD + 0.4, RF, y); return out


_LIFT = [0.0, 0.0]


def place(v):
    v = bent(np.asarray(v, float)); s, c = math.sin(LIST), math.cos(LIST)
    x, y = v[:, 0].copy(), v[:, 1].copy(); v[:, 0] = x * c + y * s + _LIFT[0]; v[:, 1] = -x * s + y * c + _LIFT[1]
    return v


def boards(r, d0, d1, y0, y1, wallx, n, cols=(CREAM, WOOD, STEEL)):
    P = []
    for _ in range(n):
        d, y = r.uniform(d0, d1), r.uniform(y0, y1); s = r.uniform(0.5, 1.9); c = cols[r.integers(len(cols))]
        m = box(s, 0.035, r.uniform(0.12, 0.8), c) if r.random() < 0.7 else tube([(-s / 2, 0.05, 0), (0, 0.05 + 0.1 * r.random(), 0.05), (s / 2, 0.05, 0)], 0.035, STEEL, seg=5)
        P.append(on_side(m.R(r.normal(0, 0.06), 0, r.normal(0, 0.06)), float(wallx(d, y)) - 0.12, y, zd(d), r.uniform(0, 6.28)))
    return P


def hanging(r, d0, d1, y0, y1, x, n, ln=(0.4, 2.2)):
    P = []
    for _ in range(n):
        d, y = r.uniform(d0, d1), r.uniform(y0, y1); a = float(x(d, y)); q = r.uniform(*ln); u, w = r.normal(0, 0.2, 2)
        P.append(tube([(a, y, zd(d)), (a + q * 0.5, y + u * 0.4, zd(d) + w * 0.4), (a + q, y + u - 0.1 * q, zd(d) + w)], r.uniform(0.012, 0.035), DARKS, seg=4))
    return P


W = lambda d, y: float(half(d, y))


# ── The hull and the open decks ──────────────────────────────────────────────
def livery(d, y):
    c = np.where(((y < UD - 0.1) | (d < G0 + 0.2))[:, None], BLUE, WHITE); c = np.where((y < WL - 0.4)[:, None], BOTTOM, c)
    f = ((d > FN[0] - 1) & (d < FN[1] + 1) & (y > UD - 0.1))[:, None]; return np.where(f, np.array(NAVY) * 1.2, c)


def cut_side(p, s):
    d, y = dist(p), p[:, 1]; f = np.minimum(stem(y) - d, 0.6)
    for a, b, w, h in WIN + [PILOT]: f = np.maximum(f, np.minimum(w / 2 - np.abs(d - a), h / 2 - np.abs(y - b)))
    for a, b in ((3.0, G0 - 0.5), (G1 + 0.5, FN[0] - 1.0), (FN[1] + 1.0, L - 0.6)):               # bulwark, bitten here and there
        f = np.maximum(f, np.minimum(np.minimum(d - a, b - d), y - UD - 0.8 - 1.6 * (fbm(p, 0.3, 8 + s, 2) - 0.36)))
    return f


def ramp_mesh(col=STEEL):
    """One stern ramp, 7.7 x 16.6 m, hinged at y = 0 and folded up; its girders on the after side (−z)."""
    P = [refine(box(7.7, 16.6, 0.1, col), 2.2)]
    P += [refine(box(0.14, 16.6, 0.5, col), 2.4).T(x, 0, -0.3) for x in np.linspace(-3.75, 3.75, 6)] + [refine(box(7.6, 0.12, 0.38, col), 2.4).T(0, y, -0.25) for y in np.arange(0.3, 16.6, 1.62)]
    for s in (-1, 1):
        P += [tube([(s * 0.3, 7.9, -0.62), (s * 2.3, 7.9, -0.62), (s * 3.5, 6.6, -0.62), (s * 3.5, 2.2, -0.62), (s * 2.3, 0.9, -0.62), (s * 0.3, 0.9, -0.62)], 0.16, col, seg=4), tube([(s * 0.2, 4.4, -0.6), (s * 3.4, 7.0, -0.6)], 0.1, col, seg=4), tube([(s * 0.2, 4.4, -0.6), (s * 3.4, 1.8, -0.6)], 0.1, col, seg=4)]
    return merge(P)


def funnel_mesh(fine=0.55):
    """12 m long, 2.7 m wide, 10.5 m high: a long drop in plan, its after edge leaning; dark, with yellow bands and a cross."""
    t = np.linspace(0, 2 * math.pi, 45)[:-1]; ys = np.array([0, 0.68, 0.7, 1.35, 1.37, 2.6, 3.9, 5.2, 6.5, 7.6, 7.78, 7.8, 8.6, 8.62, 9.5, 10.5]); n = len(t); v, c = [], []
    for y in ys:
        ln = 6.0 - 0.17 * y
        for a in t:
            z = ln * math.cos(a) - 0.05 * y; x = 1.35 * np.sign(math.sin(a)) * abs(math.sin(a)) ** 0.55 * (1 - 0.35 * max(0, -math.cos(a)))
            v.append((x, y, z)); k = 0.69 < y < 1.36 or 7.79 < y < 8.61
            c.append(GOLD if k else NAVY)
    f = [w for i in range(len(ys) - 1) for j in range(n) for q, w_ in [(i * n + j, i * n + (j + 1) % n)] for w in ((q, q + n, w_), (w_, q + n, w_ + n))]
    m = Mesh(v, f); m.c = np.array(c, float); P = [m]
    for s in (-1, 1):
        for w, h in ((0.75, 2.3), (2.3, 0.75)):
            nz, ny = max(1, round(w / 0.4)), max(1, round(h / 0.4)); Q = []
            for i in range(ny + 1):
                for j in range(nz + 1):
                    y, z = 4.7 + h * (i / ny - 0.5), 0.2 + w * (j / nz - 0.5); ln = 6.0 - 0.17 * y; ca = np.clip((z + 0.05 * y) / ln, -1, 1); sa = math.sqrt(1 - ca * ca); Q.append((s * (1.35 * sa ** 0.55 * (1 - 0.35 * max(0, -ca)) + 0.02), y, z))
            P.append(Mesh(Q, [w_ for i in range(ny) for j in range(nz) for q in [i * (nz + 1) + j] for w_ in ((q, q + 1, q + nz + 1), (q + 1, q + nz + 2, q + nz + 1))], GOLD))
    return merge(P)


def outside(T, r):
    import Q25173_wreck as TI
    P = []; col = lambda d, y: livery(np.asarray(d), np.asarray(y))
    P += S.shell(0.02, L - 0.02, lambda d: top_of(d), col, 0.26, 21, cut=cut_side, where=lambda p: 0.2 + 0.8 * sstep(6, 14, p[:, 1]), cell=2.8)
    b = lathe([(0, -6.5), (0.9, -6.3), (1.6, -5.3), (2.05, -3.5), (2.1, -1.0), (1.7, 3.0), (0.6, 7.0), (0, 8.0)][::-1], BOTTOM, seg=18, axis="z"); b.v[:, 1] *= 1.12; P.append(refine(b, 1.8).R(0, math.pi, 0).T(0, 3.3, zd(10.0)))
    # the transom and its two doors; the ramps: the port one shut, the starboard one hanging open
    P.append(corrode(S.cross(L - 0.03, float(yb_of(L)) + 0.05, UD + 1.0, [(0.55, 8.2, MD + 0.05, MD + 5.0), (-8.2, -0.55, MD + 0.05, MD + 5.0)], BLUE, cell=1.2), 0.2, 24))
    P.append(corrode(ramp_mesh(), 0.12, 25, fine=1.0).R(0.02, 0, 0).T(4.4, MD, zd(L + 0.75))); P.append(corrode(ramp_mesh(), 0.12, 26, fine=1.0).R(-0.62, 0, 0).T(-4.4, MD, zd(L + 0.75)))
    P += [refine(box(16.8, 0.3, 1.2, STEEL), 1.5).T(0, MD - 0.32, zd(L + 0.35))]
    # decks open to the sea
    hw = lambda d: float(half(d, UD)) - 0.05
    ds = np.r_[np.arange(0.6, G0, 1.3)]; P.append(corrode(S.floor(0.5, G0, UD, hw, [], DECK), 0.22, 31, fine=1.2))
    P.append(corrode(S.floor(G1, L - 0.05, UD, hw, [RAMP], DECK), 0.2, 32, fine=1.2, cell=2.6))
    for a, b_ in ((G0 + 0.5, L - 0.6),):
        for d in np.arange(a, b_, 2.4):                                              # deep beams under the upper deck
            q = RAMP[0] - 0.3 < d < RAMP[1] + 0.3
            for x0, x1 in ([(-hw(d) + 0.1, RAMP[2]), (RAMP[3], hw(d) - 0.1)] if q else [(-hw(d) + 0.1, hw(d) - 0.1)]): P.append(bar((x0, UD - 0.03, zd(d)), (x1, UD - 0.03, zd(d)), 0.5, 0.16, DARKS, 5))
    # gear on the forecastle
    for s in (-1, 1):
        T.put("winch", 8.6, s * 2.5, UD, 0.0 if s > 0 else math.pi); T.put("winch", 13.5, s * 4.6, UD, 0.0 if s > 0 else math.pi)
        for d in (4.4, 7.5, 11.8, 15.4, 96.0, 134.0, 146.0, 161.5): T.put("bitts", d, s * (hw(d) - 1.0), UD)
        for d, x in ((5.6, 0.9), (15.2, 6.4)): T.put("vent", d, s * x, UD)
        T.put("winch", 160.6, s * 4.0, UD, math.pi / 2)
        P.append(railing([(s * (hw(d) - 0.1), UD + 1.1, zd(d)) for d in np.linspace(G1 + 1, FN[0] - 1, 8)], 50 + s, STEEL, h=0.5, gap=0.5, post=1.6))
    y = 11.2                                                                      # an anchor in its square recess, a dark hole on the other side
    for s in (-1, 1):
        d = 13.0; x, qo, _i = S.port_at(d, y, s); e = float(half(d, y))
        P.append(refine(box(0.9, 2.6, 2.4, DARKS), 1.2).T(s * (e - 0.38), y - 1.3, zd(d)))
    a = TI.anchor(1.0) if hasattr(TI, "anchor") else merge([box(0.35, 3.0, 0.35, DARKS), box(0.7, 0.5, 2.2, DARKS), box(0.3, 1.3, 0.3, DARKS).T(0, 0.2, 1.0), box(0.3, 1.3, 0.3, DARKS).T(0, 0.2, -1.0)])
    P.append(a.T(-(float(half(13.0, y)) + 0.25), y - 1.5, zd(13.0)))
    # the front of the covered deck: ribbed, a doorway each side (the divers' “letter box”)
    w = hw(G0)
    P.append(corrode(wall((w, zd(G0)), (-w, zd(G0)), UD, HD, [(w - 8.6, 1.1, 1.1, 2.2), (w + 8.6, 1.1, 1.1, 2.2)], WHITE, 1.4), 0.28, 41, fine=0.9))
    P += [refine(box(0.22, HD - UD - 0.5, 0.35, WHITE), 1.5).T(x, UD + 0.2, zd(G0) + 0.18) for x in np.linspace(-6.4, 6.4, 7)] + [refine(box(13.4, 0.25, 0.4, WHITE), 1.5).T(0, UD + yy, zd(G0) + 0.2) for yy in (0.2, 4.7)]
    # its after end, wide open: only a lintel and two posts
    P.append(corrode(wall((-w, zd(G1)), (w, zd(G1)), UD, HD + 0.1, [(w, 2.3, 18.6, 4.6)], WHITE, 1.4), 0.2, 42, fine=0.9))
    P.append(corrode(S.floor(G0 - 0.9, G1, HD, lambda d: float(half(max(d, G0), HD)) - 0.04, [(39.0, 43.0, -1.3, 1.3)], DECK), 0.24, 43, fine=1.1, cell=2.4))
    for d in np.arange(G0 + 1.2, G1, 2.4): P.append(bar((-W(d, HD) + 0.1, HD - 0.03, zd(d)), (W(d, HD) - 0.1, HD - 0.03, zd(d)), 0.4, 0.14, DARKS, 5))
    P.append(railing([(x, HD, zd(G0 - 0.7)) for x in np.linspace(-10, 10, 14)], 57, STEEL, h=1.05, gap=0.35, post=1.4))
    P.append(railing([(x, HD, zd(G1 - 0.3)) for x in np.linspace(-10, 10, 14)], 58, STEEL, h=1.05, gap=0.35, post=1.4))
    for s in (-1, 1):
        P.append(railing([(s * (hw(d) - 0.08), HD + 0.85, zd(d)) for d in np.linspace(51, G1 - 1, 24)], 60 + s, STEEL, h=0.4, gap=0.4, post=1.6))
        for d in (85.5, 89.0): T.put("vent", d, s * 3.0, HD); T.put("vent", d + 1, s * 7.0, HD)
    # funnels: open pipes one can look into; the port one crushed on the sand
    for s in (-1, 1):
        f = funnel_mesh(); f = corrode(f, 0.42, 71 + s, cell=1.4, fine=0.8, cut=lambda p, s=s: p[:, 1] - 9.4 - 1.3 * fbm(p, 0.7, 72 + s, 2))
        if s > 0: f.v[:, 0] *= 0.62; crumple(f, 0.35, 0.35, 73)
        P.append(f.T(s * FN[2], UD - 0.02, zd((FN[0] + FN[1]) / 2)))
        for k in (-2.6, -0.4, 1.8): P.append(refine(cyl(0.45, 0.45, 8.6 if s < 0 else 6.0, DARKS, seg=10, caps=False), 1.6).T(s * FN[2] * (1.0 if s < 0 else 1.02), UD, zd(123 - k)))
    # the portal at the stern, that held the ramps, and the light mast between the funnels (broken)
    for s in (-1, 1): P.append(refine(box(1.3, 9.0, 1.6, WHITE), 1.4).T(s * 8.8, UD, zd(156.5)))
    P.append(refine(box(18.9, 1.1, 1.7, WHITE), 1.5).T(0, UD + 9.0, zd(156.5))); P.append(railing([(x, UD + 10.1, zd(156.5)) for x in np.linspace(-9, 9, 9)], 64, STEEL, h=0.9, gap=0.3))
    for s in (-1, 1): P.append(tube([(s * 6.5, UD + 9.2, zd(157.4)), (s * 6.3, 21.6, zd(161.0)), (s * 6.0, 23.5 if s > 0 else 20.2, zd(L + (0.4 if s > 0 else 7.4)))], 0.045, DARKS, seg=4))
    P.append(tube([(-7.6, UD, zd(114.6)), (-7.6, UD + 5, zd(114.4)), (-7.4, UD + 7.6, zd(114.0))], 0.24, STEEL, seg=8)); P += [tube([(-7.6 + e * 1.1, UD, zd(114.6 + 1.0)), (-7.6, UD + 5.6, zd(114.4))], 0.09, STEEL, seg=5) for e in (-1, 1)]
    # screws, their shafts and brackets, rudders, fin
    for s in (-1, 1):
        P.append(TI.screw(SR, 4, s).R(0, 0, 0.4 + s).T(s * SX, SY, zd(SD))); P.append(cyl(0.42, 0.5, 14.0, STEEL, seg=12).R(math.pi / 2, 0, 0).T(s * SX, SY, zd(SD - 0.2)))
        for e in (-1, 1): P.append(refine(box(0.35, 4.4, 1.3, BOTTOM), 1.3).R(0, 0, e * 0.42).T(s * SX + e * 0.1, SY + 0.1, zd(SD - 1.6)))
        P.append(refine(box(0.42, 5.2, 3.0, BOTTOM), 1.4).R(0, 0.25, 0).T(s * SX, 1.2, zd(SD + 4.6))); P.append(cyl(0.28, 0.28, 1.6, STEEL, seg=8).T(s * SX, 5.9, zd(SD + 4.0)))
    fin = box(0.7, 5.6, 22.0, BOTTOM); k = fin.v[:, 2] < 0; fin.v[k & (fin.v[:, 1] < 1), 1] += 3.6; P.append(refine(fin, 1.7).T(0, 0.6, zd(137.0)))
    return P


# ── The houses over the car decks ────────────────────────────────────────────
def pierced(p0, p1, y0, y1, doors, sz, sp, col=WHITE, h=1.55, cell=1.3):
    """A wall with windows every sp and doors at the given places."""
    ln = math.hypot(p1[0] - p0[0], p1[1] - p0[1]); n = int(ln / sp) if sp else 0
    H = [(ln / n * (k + 0.5), h, *sz) for k in range(n) if not any(abs(ln / n * (k + 0.5) - q) < 0.6 + sz[0] / 2 for q in doors)] + [(q, 1.05, 1.0, 2.1) for q in doors]
    return wall(p0, p1, y0, y1, H, col, cell)


def side(x, a, b, s):
    """The ends of a wall along the ship, its outside to starboard (s < 0) or to port."""
    return ((x, zd(b)), (x, zd(a))) if s > 0 else ((x, zd(a)), (x, zd(b)))


def houses(T, r):
    P, CP = [], []; X1, X2, X3 = 7.6, 7.4, 6.2
    w = W(21, HD) - 0.1
    ext = [pierced((w, zd(21.0)), (-w, zd(21.0)), HD, AD, (), (1.35, 1.0), 1.75)]                                # restaurant deck: windows over the bow
    ext += [pierced(*side(s * X1, 50, 84, s), HD, AD, ((14.0, 27.0) if s > 0 else (9.0, 22.0)), (0.6, 0.6), 1.7) for s in (-1, 1)]
    ext += [pierced((-X1, zd(84)), (X1, zd(84)), HD, AD, (4.0, 11.2), (0.6, 0.6), 2.2), pierced((-w, zd(50)), (-X1, zd(50)), HD, AD, (1.8,), (0.5, 0.5), 9), pierced((X1, zd(50)), (w, zd(50)), HD, AD, (1.8,), (0.5, 0.5), 9)]
    ext += [pierced((X2, zd(27)), (-X2, zd(27)), AD, BD, (X2,), (0.7, 0.7), 1.6), pierced((-X2, zd(72)), (X2, zd(72)), AD, BD, (3.4,), (0.6, 0.6), 2.4)] + [pierced(*side(s * X2, 27, 72, s), AD, BD, (12.0, 33.0), (0.6, 0.6), 1.7) for s in (-1, 1)]
    ext += [pierced((X3, zd(28)), (-X3, zd(28)), BD, RF, (), (1.45, 1.05), 1.75, h=1.7), pierced((-X3, zd(38)), (X3, zd(38)), BD, RF, (3.2,), (0.8, 0.8), 3.0)] + [pierced(*side(s * X3, 28, 38, s), BD, RF, ((7.6,) if s > 0 else (2.4,)), (1.3, 1.0), 2.4, h=1.7) for s in (-1, 1)]
    P.append(corrode(merge(ext), 0.3, 81, cell=1.6, fine=0.8))
    st = [(39.0, 43.0, -1.3, 1.3)]
    P.append(corrode(S.floor(21.0, 50.4, AD, lambda d: W(d, AD) - 0.04, st, DECK), 0.26, 82, fine=1.0)); P.append(corrode(S.floor(50.4, 84.4, AD, lambda d: X1 + 0.5, [], DECK), 0.26, 83, fine=1.0))
    P.append(corrode(S.floor(26.4, 72.6, BD, lambda d: X2 + 0.4, [(34.0, 36.6, -1.3, 1.3)], DECK), 0.26, 84, fine=1.0)); P.append(corrode(S.floor(27.4, 38.6, RF, lambda d: X3 + 0.4, [], WHITE), 0.35, 85, fine=0.9))
    for s in (-1, 1):                                                               # bridge wings
        m = S.floor(28.0, 31.4, BD, lambda d: 11.2, [(28.0, 31.4, -X2 - 0.38, X2 + 0.38)], DECK); P.append(corrode(Mesh(m.v, m.f[m.v[m.f][:, :, 0].mean(1) * s > 0], m.c), 0.25, 86 + s))
        q = [(s * 7.8, BD, zd(28.0)), (s * 11.1, BD, zd(28.0)), (s * 11.1, BD, zd(31.3)), (s * 7.8, BD, zd(31.3))]
        for a, b in zip(q[:-1], q[1:]): P.append(corrode(wall((a[0], a[2]), (b[0], b[2]), BD, BD + 1.1, [], WHITE, 1.1), 0.3, 88, fine=0.8))
        P += [refine(box(0.16, BD - AD, 0.16, WHITE), 1.4).T(s * 10.6, AD, zd(e)) for e in (28.6, 30.8)]
        # boats: three a side in their davits; those to starboard now hang over the houses
        for k, d in enumerate((56.5, 65.5, 74.5)):
            for e in (-2.8, 2.8):
                P.append(tube([(s * 9.0, HD, zd(d + e)), (s * 9.0, HD + 2.6, zd(d + e)), (s * 9.5, HD + 3.6, zd(d + e)), (s * 10.6, HD + 3.8, zd(d + e))], 0.14, STEEL, seg=6))
                P.append(tube([(s * 10.4, HD + 3.8, zd(d + e)), (s * 10.35, HD + 2.7, zd(d + e))], 0.03, DARKS, seg=3))
            if s < 0 and k < 2: T.put("boat", d, s * 10.2 + 0.2 * k, HD + 1.35, r.normal(0, 0.04), 0, 0.12 * k)
    # the mast over the bridge, its yards and radar
    P += [refine(lathe([(1.0, 0), (0.6, 2.0), (0.42, 5.8)], WHITE, seg=10), 1.4).T(0, RF, zd(35)), lathe([(0, 0), (1.1, 0.05), (1.1, 0.2), (0, 0.25)], WHITE, seg=12).T(0, RF + 5.8, zd(35)), refine(box(4.6, 0.16, 0.3, WHITE), 1.2).T(0, RF + 4.2, zd(34.8)), refine(box(3.6, 0.35, 0.3, DARKS), 1.2).T(0.1, RF + 6.4, zd(34.6)), tube([(0, RF + 6.0, zd(35)), (0.05, RF + 9.6, zd(35.1))], 0.09, WHITE, seg=6), refine(box(3.4, 0.14, 0.14, WHITE), 1.2).T(0, RF + 8.2, zd(35))]
    P += [tube([(s * 1.9, RF + 4.3, zd(34.8)), (s * 1.9, RF + 5.0, zd(34.8))], 0.1, DARKS, seg=6) for s in (-1, 1)]
    for d0, d1, x, y in ((21.2, 50, 10, AD), (50, 72, X2, AD), (26.8, 72, X2, BD)): P.append(railing([(-x, y, zd(d)) for d in np.linspace(d0, d1, 12)], int(90 + d0), STEEL, h=1.0, gap=0.45, post=1.6))
    # ── inside: partitions ──
    ww = lambda d: W(d, HD + 1) - 0.12
    A = [wall((ww(35), zd(35)), (-ww(35), zd(35)), HD, AD, [(ww(35) - 5.2, 1.05, 1.6, 2.1), (ww(35) + 5.2, 1.05, 1.6, 2.1)], CREAM), wall((ww(50), zd(49.9)), (-ww(50), zd(49.9)), HD, AD, [(ww(50), 1.05, 1.2, 2.1)], CREAM)]
    A += [wall(*side(s * 2.0, 35, 49.9, s), HD, AD, [(3.0, 1.05, 1.0, 2.1), (10.6, 1.05, 1.0, 2.1)], CREAM) for s in (-1, 1)] + [wall((s * ww(42) if s > 0 else -2.0, zd(42.4)), (2.0 if s > 0 else -ww(42), zd(42.4)), HD, AD, [], CREAM) for s in (-1, 1)]
    A += [wall(*side(s * 1.0, 50.2, 84, s), HD, AD, [(q, 1.05, 0.95, 2.05) for q in np.arange(2.0, 33, 4.1)], CREAM) for s in (-1, 1)] + [wall((X1, zd(q)) if s > 0 else (-1.0, zd(q)), (1.0, zd(q)) if s > 0 else (-X1, zd(q)), HD, AD, [], CREAM) for s in (-1, 1) for q in np.arange(54.3, 83, 4.1)]
    A += [wall(*side(s * 1.0, 33.4, 72, s), AD, BD, [(q, 1.05, 0.95, 2.05) for q in np.arange(2.0, 38, 4.2)], CREAM) for s in (-1, 1)] + [wall((X2, zd(q)) if s > 0 else (-1.0, zd(q)), (1.0, zd(q)) if s > 0 else (-X2, zd(q)), AD, BD, [], CREAM) for s in (-1, 1) for q in np.arange(37.6, 71, 4.2)]
    A += [wall((X2, zd(33.4)), (-X2, zd(33.4)), AD, BD, [(X2, 1.05, 1.2, 2.1)], CREAM), wall((0.2, zd(33.4)), (0.2, zd(27.1)), AD, BD, [(1.6, 1.05, 1.0, 2.1)], CREAM)]
    P.append(corrode(merge(A), 0.36, 93, cell=1.8, fine=0.85))
    P += [bar((-W(d, AD) + 0.1, AD - 0.03, zd(d)), (W(d, AD) - 0.1, AD - 0.03, zd(d)), 0.18, 0.09, DARKS, 3) for d in np.arange(22, 50, 2.1)] + [bar((-X1, AD - 0.03, zd(d)), (X1, AD - 0.03, zd(d)), 0.16, 0.08, DARKS, 2) for d in np.arange(51, 84, 2.1)] + [bar((-X2, BD - 0.03, zd(d)), (X2, BD - 0.03, zd(d)), 0.16, 0.08, DARKS, 2) for d in np.arange(28, 72, 2.1)]
    # the restaurant: its carpet still on what is now a wall; tables screwed down; chairs on the port side
    ew = np.array([0, 0.62, 0.8, 1.42, 1.6]); ds = np.unique(np.clip(np.concatenate([21.15 + ew + 1.6 * k for k in range(9)]), 21.15, 34.9)); xs = np.unique(np.clip(np.concatenate([-11.2 + ew + 1.6 * k for k in range(14)]), -10.9, 10.9))
    v, f, c = [], [], []; br = np.random.default_rng(5)
    for i in range(len(ds) - 1):
        for j in range(len(xs) - 1):
            a = (ds[i] - 21.15) % 1.6; b = (xs[j] + 11.2) % 1.6; k = (0.6 < a < 0.79) + (a > 1.41) * 2, (0.6 < b < 0.79) + (b > 1.41) * 2; lim = ww((ds[i] + ds[i + 1]) / 2)
            if abs(xs[j]) > lim or abs(xs[j + 1]) > lim: continue
            base = np.array((0.3, 0.11, 0.09)); q = base * (0.62 if (a > 0.7) != (b > 0.7) else 1.0)
            if 1 in k: q = np.array((0.1, 0.17, 0.13)) if k != (1, 1) else np.array((0.07, 0.1, 0.08))
            elif 2 in k: q = np.array((0.38, 0.31, 0.17))
            n = len(v); v += [(xs[j], HD + 0.035, zd(ds[i])), (xs[j + 1], HD + 0.035, zd(ds[i])), (xs[j + 1], HD + 0.035, zd(ds[i + 1])), (xs[j], HD + 0.035, zd(ds[i + 1]))]; f += [(n, n + 1, n + 2), (n, n + 2, n + 3)]; c += [q * br.uniform(0.85, 1.1)] * 4
    m = Mesh(v, f); m.c = np.array(c); CP.append(m)
    for d in (23.4, 26.4, 29.4, 32.4):
        for x in (-8.2, -5.2, -2.2, 1.0, 4.0, 7.0):
            if abs(x) < ww(d) - 1.2: T.put("table", d, x, HD + 0.03, math.pi / 2)
    for k in range(34): T.put("seat", r.uniform(22, 34.3), ww(28) - 0.45 - abs(r.normal(0, 0.45)), r.uniform(HD + 0.4, AD - 0.6), q=qmul(q_side(r.uniform(0, 6.28)), _q(r.choice([0, 1.5, -1.5, 3.1]), 0)))
    P.append(refine(box(1.0, 1.05, 5.4, WOOD), 1.2).T(-3.0, HD, zd(33.2 - 1.6)).copy()) if False else None
    T.put("vending", 34.3, -8.3, HD, 0.0); T.put("vending", 34.3, 2.6, HD, 0.0)
    for x in (-7.5, -2.5, 2.5, 7.5): P.append(refine(cyl(0.12, 0.12, AD - HD, CREAM, seg=9), 1.4).T(x, HD, zd(28)))
    for d in (24, 28, 32):
        for x in (-6, 0, 6): T.put("lamp", d, x, AD - 0.05, 0, s=0.8)
    # washrooms to starboard, laundry to port, forward of the cabins
    for k in range(5): T.put("toilet", 36.2 + 1.2 * k, -9.7, HD, math.pi / 2); P.append(refine(box(1.5, 1.9, 0.05, CREAM), 1.0).T(-9.5, HD + 0.15, zd(36.8 + 1.2 * k)))
    for k in range(5): T.put("liner_basin", 36.4 + 1.2 * k, -2.5, HD, -math.pi / 2)
    for k in range(4): T.put("washer", 36.0 + 1.1 * k, 9.6, HD, -math.pi / 2)
    for k in range(3): T.put("washer", 43.4 + 1.1 * k, 9.4 - 0.4 * (k == 1), HD + 0.1 * k, -math.pi / 2 + 0.2 * (k == 1))
    P.append(refine(box(0.8, 0.9, 3.6, STEEL), 1.3).T(2.7, HD, zd(39.6))); P.append(refine(box(1.1, 0.9, 5.0, STEEL), 1.3).T(-7.0, HD, zd(46.2))); P.append(refine(box(0.8, 0.9, 5.0, STEEL), 1.3).T(-10.2, HD, zd(46.2)))
    # cabins
    for s in (-1, 1):
        for y, X, qs, dq in ((HD, X1, np.arange(50.2, 83, 4.1), 4.1), (AD, X2, np.arange(33.4, 71, 4.2), 4.2)):
            for i, q in enumerate(qs[:-1] if y == HD else qs):
                m_ = q + dq / 2; T.put("bed", m_ - 0.6, s * (X - 0.7), y, 0.0, s=(0.9, 1, 1)); T.put("bed", m_ - 0.6, s * (X - 0.7), y + 1.15, 0.0, s=(0.9, 0.55, 0.98)) if y == HD else None
                T.put("toilet", q + dq - 0.7, s * 1.7, y, 0.0); T.put("liner_basin", q + dq - 0.55, s * 2.7, y, 0.0); P.append(refine(box(1.0, 1.95, 0.6, WOOD), 1.1).T(s * 4.2, y, zd(q + dq - 0.45)))
                if r.random() < 0.7: T.put("seat", m_, (X if s > 0 else -1.05) - 0.3, y + r.uniform(0.7, 1.7), q=q_side(r.uniform(0, 6.28)))
                P.append(S.silt(q + 0.1, q + dq - 0.1, y + 0.08, y + 2.5, (lambda d, y_, X=X: X - 0.03) if s > 0 else (lambda d, y_: -1.04), SILT, 73 + i, 0.16)); P += boards(r, q + 0.4, q + dq - 0.4, y + 0.4, y + 2.1, (lambda d, y_, X=X: X - 0.1) if s > 0 else (lambda d, y_: -1.1), 3)
                if i % 2 and s < 0: T.put("lamp", m_, s * 4.0, y + 2.6, 0, s=0.8)
    T.put("bed", 29.0, -6.4, AD, 0.0); T.put("table", 30.6, -3.0, AD, 0.0); T.put("table", 30.6, 3.4, AD, 0.0); T.put("bed", 29.0, 6.4, AD, 0.0); T.put("seat", 30.0, -0.3, AD + 1.0, q=q_side(1.0)); T.put("seat", 31.0, 7.0, AD + 1.2, q=q_side(2.0))
    P.append(refine(box(0.6, 1.95, 3.0, WOOD), 1.2).T(-0.4, AD, zd(29.2)))
    # stairs up and down the well at 39–43 and to the bridge
    for y0, y1, d0 in ((HD, AD, 42.6), (AD, BD, 36.4)):
        n = 11; P += [box(1.1, 0.04, 0.26, STEEL).T(0, y0 + (y1 - y0) * (k + 1) / (n + 1), zd(d0 - 0.24 * k)) for k in range(n)] + [tube([(e * 0.57, y0, zd(d0 + 0.2)), (e * 0.57, y1, zd(d0 - 0.24 * n))], 0.05, STEEL, seg=4) for e in (-1, 1)]
    # the bridge
    for x in (-3.9, -1.3, 1.3, 3.9): T.put("console", 29.6, x, BD, math.pi)
    T.put("console", 36.4, -3.6, BD, 0.0); T.put("table", 35.0, 3.0, BD, 0.0, s=(1.5, 1.1, 1.3)); T.put("seat", 31.4, X3 - 0.5, BD + 1.0, q=q_side(0.7)); T.put("seat", 34.0, X3 - 0.5, BD + 1.6, q=q_side(2.7))
    P.append(tube([(0.28 * math.cos(q), BD + 1.15 + 0.28 * math.sin(q), zd(30.4)) for q in np.linspace(0, 6.283, 15)], 0.025, DARKS, seg=4)); P.append(tube([(0, BD + 1.15, zd(30.4)), (0, BD + 1.1, zd(29.7))], 0.05, DARKS, seg=5))
    # silt and rubbish on the port side, cables from above
    for d0, d1, y0, y1, X, sd in ((21.2, 34.8, HD, AD, ww, 101), (35.2, 42.2, HD, AD, ww, 102), (42.6, 49.6, HD, AD, ww, 103), (28.2, 37.8, BD, RF, lambda d: X3, 104), (27.2, 33.2, AD, BD, lambda d: X2, 105)):
        P.append(S.silt(d0, d1, y0 + 0.08, y1 - 0.08, lambda d, y, X=X: X(d) - 0.03, SILT, sd, 0.28)); P += boards(r, d0 + 0.4, d1 - 0.4, y0 + 0.3, y1 - 0.3, lambda d, y, X=X: X(d) - 0.2, 14); P += hanging(r, d0, d1, y0 + 1.6, y1 - 0.1, lambda d, y, X=X: -X(d) - 0.03, 10, (0.3, 1.5))
    P += hanging(r, 50, 84, HD + 2.0, AD - 0.1, lambda d, y: -X1 - 0.03, 24, (0.3, 1.2)) + hanging(r, 34, 72, AD + 2.0, BD - 0.1, lambda d, y: -X2 - 0.03, 24, (0.3, 1.2))
    return P, CP


# ── The car decks ────────────────────────────────────────────────────────────
def lorries(T, r, d0, d1, y, wallx, rows, hang=()):
    """Heaped against the port side: slid across the deck, one on another, a few turned over or thrown askew."""
    step = 15.7; k = 0
    for i, dx in enumerate((0.0, 2.62, 5.3)[:rows]):
        for d in np.arange(d0 + 3 + 4.0 * (i % 2), d1 - 12.8, step):
            if r.random() < 0.1 + 0.22 * i: continue
            X = min(float(wallx(d)), float(wallx(d + 11))) - 1.55 - dx - abs(r.normal(0, 0.12)); up = r.random(); yy = y + abs(r.normal(0, 0.18)) * (1 + i); q = _q(r.normal(0, 0.05) * (1 + 1.6 * i) + (math.pi if r.random() < 0.4 else 0), 1)
            if up < 0.2: q = qmul(q, _q(r.uniform(0.25, 0.5) * r.choice([-1, 1]), 2)); yy += 0.6; X -= 0.35
            elif up < 0.3: q = qmul(q, _q(math.pi, 2)); yy = y + 4.35
            k += 1; back = q[1] ** 2 > 0.5 or False
            T.put(f"lorry_{[0, 1, 2, 3, 4, 1, 5, 2][int(r.integers(8))]}", d + (12.8 if abs(q[1]) > 0.7 or abs(q[0]) > 0.7 and abs(q[1]) < 0.1 and False else 0), X, yy, q=q)
    for d, x, a in hang:                                                            # still chained to the deck, now a wall
        T.put(f"lorry_{int(r.integers(4))}", d, x, y + 0.05, q=_q(a, 1))


def chains(P, r, d, x, y):
    for s in (-1, 1):
        for e in (0.5, 3.4, 9.4, 12.0): P.append(tube([(x + s * 0.9, y + 0.95, zd(d + e)), (x + s * 1.9, y + 0.02, zd(d + e + r.normal(0, 0.4)))], 0.03, DARKS, seg=4))


def cardecks(T, r):
    P = []; hw = lambda y: (lambda d: W(d, y) - 0.06)
    P.append(corrode(S.floor(12.0, L - 0.05, MD, hw(MD), [LOWER, (139.0, 142.0, -9.5, -8.0)], DECK), 0.12, 111, fine=1.3, cell=2.8))
    P.append(corrode(S.floor(G0, G1, UD, hw(UD), [], DECK), 0.12, 112, fine=1.3, cell=2.8))
    P.append(corrode(S.cross(12.0, 3.5, UD, [], STEEL, cell=2.0), 0.0, 113))
    for d in np.arange(13.2, L - 0.6, 2.4):
        q = LOWER[0] - 0.3 < d < LOWER[1] + 0.3; w = W(d, MD - 0.3) - 0.1
        for x0, x1 in ([(-w, LOWER[2]), (LOWER[3], w)] if q else [(-w, w)]): P.append(bar((x0, MD - 0.03, zd(d)), (x1, MD - 0.03, zd(d)), 0.5, 0.16, DARKS, 4))
    P += S.frames(13.0, L - 0.4, lambda d: MD + 0.05, lambda d: UD - 0.1, 1.6, DARKS, 0.3) + S.frames(G0 + 0.4, G1 - 0.2, lambda d: UD + 0.05, lambda d: HD - 0.1, 1.6, DARKS, 0.3, skip=lambda d, s: False)
    # pillars and the casing (stairs) along the middle of the ship; the ramps from deck to deck
    for y0, y1, a, b in ((MD, UD, 18, 160), (UD, HD, 22, 90)):
        for d in np.arange(a, b, 9.6):
            if y0 == MD and (RAMP[0] - 1 < d < RAMP[1] + 1 or LOWER[0] - 1 < d < LOWER[1] + 1): continue
            P.append(refine(box(0.36, y1 - y0 - 0.5, 0.36, STEEL), 1.8).T(-0.6, y0, zd(d)))
    for a, b, x0, x1, y0, y1, sd in ((*RAMP, MD, UD, 114), (*LOWER, TT, MD, 115)):
        m = Mesh([(x, y0 + (y1 - y0) * u, zd(b - (b - a) * u if y0 == MD else a + (b - a) * (1 - u))) for u in np.linspace(0, 1, 7) for x in np.linspace(x0 + 0.1, x1 - 0.1, 4)], [t for i in range(6) for j in range(3) for q in [i * 4 + j] for t in ((q, q + 1, q + 4), (q + 1, q + 5, q + 4))], STEEL)
        P.append(corrode(m, 0.12, sd)); P += [tube([(x, y0 + 0.1, zd(b)), (x, y1 + 0.1, zd(a))], 0.14, DARKS, seg=5) for x in (x0 + 0.1, x1 - 0.1)]
        P += [tube([(x, y1, zd(q)), (x, y1 + 1.05, zd(q))], 0.04, STEEL, seg=4) for x in (x0, x1) for q in np.arange(a, b, 1.8)] + [tube([(x, y1 + 1.05, zd(a)), (x, y1 + 1.0, zd((a + b) / 2)), (x, y1 + 1.05, zd(b))], 0.035, STEEL, seg=4) for x in (x0, x1)]
    # the workshops along the starboard side of the middle deck, and the way down to the engine rooms
    P.append(corrode(merge([wall((-7.6, zd(136.0)), (-7.6, zd(143.4)), MD, MD + 2.9, [(1.2, 1.05, 1.0, 2.1), (5.6, 1.05, 1.0, 2.1)], CREAM), wall((-7.6, zd(136.0)), (-W(136, 10) + 0.1, zd(136.0)), MD, MD + 2.9, [], CREAM), wall((-W(143, 10) + 0.1, zd(143.4)), (-7.6, zd(143.4)), MD, MD + 2.9, [], CREAM)]), 0.15, 116, cell=1.6, fine=0.9))
    # pipes, ducts and trays under the decks and along the starboard side (now the ceiling), fallen in loops
    for y, x, rad, a, b in ((UD - 0.64, -9.8, 0.14, 14, 160), (UD - 0.61, -6.4, 0.1, 14, 160), (UD - 0.66, 6.2, 0.16, 20, 97), (HD - 0.52, -9.6, 0.14, 18, 91), (HD - 0.55, -5.0, 0.18, 18, 91), (HD - 0.5, 5.5, 0.12, 18, 91)):
        d = a
        while d < b - 4:
            e = min(b, d + r.uniform(9, 22)); n = max(3, int((e - d) / 2.2)); sag = r.choice([0.0, 0.0, 1.4, 2.6]); lim = min(W(d, y), W(e, y)) - 0.5; xx = math.copysign(min(abs(x), lim), x)
            P.append(tube([(xx + sag * math.sin(math.pi * t) ** 1.5, y - 0.12 * abs(math.sin(9 * t + d)), zd(d + (e - d) * t)) for t in np.linspace(0, 1, n)], rad, STEEL, seg=6)); d = e + r.uniform(0.1, 2.5)
    P += hanging(r, 15, 160, MD + 2.5, UD - 0.3, lambda d, y: -W(d, y) - 0.02, 110, (0.8, 4.2)) + hanging(r, 18, 91, UD + 2, HD - 0.3, lambda d, y: -W(d, y) - 0.02, 90, (0.8, 4.0))
    # the lorries
    lorries(T, r, 16, 97, MD, hw(MD + 2), 3, hang=((44.0, -8.6, 0.02), (118.5, -9.0, -0.02))); lorries(T, r, 98, 161, MD, lambda d: W(d, MD + 2) - 0.1, 2); lorries(T, r, 17.5, 91, UD, hw(UD + 2), 3, hang=((52.0, -8.4, -0.02),))
    for d, x, y in ((44.0, -8.6, MD), (118.5, -9.0, MD), (52.0, -8.4, UD)): chains(P, r, d - 2, x, y)
    lorries(T, r, 27, 86, TT, lambda d: min(W(d, TT + 1), W(d, TT + 3)) - 0.1, 2)
    # the blue saloon, the rollers, a fork-lift
    T.put("lada", 66.0, 3.35, MD + 0.95, q=qmul(q_side(0.0), _q(0.25, 1))); T.put("roller", 78.5, 2.4, MD + 1.2, q=q_side(0.6)); T.put("roller", 135.0, 6.0, MD + 1.3, q=q_side(-0.4)); T.put("roller", 82.0, 5.4, TT + 1.6, q=q_side(1.2)); T.put("forklift", 90.0, W(90, 10) - 6.2, MD + 1.4, q=qmul(_q(math.pi / 2, 2), _q(0.8, 1)))
    T.put("genset", 24.8, 3.4, UD + 1.5, q=q_side(0.1))
    # what came out of them: cartons, paint, bottles that float
    def spill(kind, n, d, y, x, sd, sy, sx=0.25):
        for _ in range(n): T.put(kind, d + r.normal(0, sd), x - abs(r.normal(0, sx)), min(max(y + r.normal(0, sy), y - 1.6), y + 2.4), q=qmul(q_side(r.uniform(0, 6.28)), _q(r.choice([0, 0, 1.57]) + r.normal(0, 0.12), 0)))
    for d, y, x in ((32.0, MD + 2.0, 6.2), (58.0, MD + 2.2, 3.3), (74.0, MD + 2.4, 3.2), (102.0, MD + 2, 5.4), (34.0, UD + 2.2, 2.8), (70.0, UD + 2.0, 2.8), (86.0, UD + 2.0, 2.8)): spill("carton", 20, d, y, x, 1.8, 0.9)
    spill("can", 46, 45.0, UD + 1.8, 2.9, 1.6, 0.9); spill("can", 20, 60.0, UD + 1.2, 10.9, 6.0, 0.6)
    for _ in range(170): d, y = 78 + r.normal(0, 4.0), UD + 2.6 + r.normal(0, 1.1); y = min(max(y, UD + 0.3), HD - 0.7); T.put("bottle", d, -float(S.skin(d, y, -1)) - 0.045 + 0.03 * r.random(), y, q=qmul(q_side(r.uniform(0, 6.28)), _q(math.pi / 2 + r.normal(0, 0.1), 0)))
    P += [on_side(tube([(-1.5, 0.12, 0), (0, 0.14 + 0.05 * (k % 3), 0.03), (1.5, 0.12, 0)], 0.13, ((0.4, 0.1, 0.09), (0.12, 0.16, 0.3), (0.42, 0.33, 0.2))[k % 3], seg=8), 4.5 - 0.22 * (k % 3), TT + 1.2 + 0.28 * (k // 2 % 8), zd(64 + r.normal(0, 0.7)), r.normal(0, 0.25)) for k in range(18)]      # rolled carpets
    for k in range(26):                                                                                                        # the bones of the load of meat
        c = r.normal(0, 1, 2); a0 = r.uniform(0, 6.28); P.append(on_side(tube([(0.42 * math.cos(a), 0.05 + 0.3 * math.sin(a), 0) for a in np.linspace(0.1, 2.9, 6)], 0.022, (0.62, 0.58, 0.48), seg=4), 2.75 - 0.05 * (k % 3), UD + 2.1 + 0.6 * c[0], zd(88.8 + 0.8 * c[1]), a0))
    # silt over the port side
    for a, b, y0, y1, sd in ((12.5, 60, MD, UD, 121), (60, 112, MD, UD, 122), (112, L - 1, MD, UD, 123), (G0 + 0.3, 55, UD, HD, 124), (55, G1 - 0.3, UD, HD, 125)):
        P.append(S.silt(a, b, y0 + 0.1, y1 - 0.15, lambda d, y: W(d, y) - 0.06, SILT, sd, 0.6, 1.3)); P += boards(r, a, b, y0 + 0.5, y1 - 0.6, lambda d, y: W(d, y) - 0.6, 14, (WOOD, STEEL, WOOD))
    return P


# ── Below: the lower hold, the auxiliary room with its control room, the main engines ──
def below(T, r):
    import Q25173_wreck as TI
    P = []; hw = lambda y: (lambda d: max(0.1, W(d, y) - 0.06))
    P.append(S.floor(26, 141, TT, hw(TT), [], DARKS)); P += S.frames(27, 140, lambda d: TT + 0.1, lambda d: MD - 0.1, 1.6, DARKS, 0.3)
    for d, hs in ((26.0, []), (97.5, [(-7.2, -6.0, TT + 0.1, TT + 2.3)]), (110.0, [(-6.6, -5.4, TT + 0.1, TT + 2.3), (3.6, 4.8, TT + 0.1, TT + 2.3)]), (141.0, [])):
        P.append(corrode(S.cross(d, max(TT, float(yb_of(d)) + 0.2) - 0.4, MD, hs, STEEL, cell=1.8), 0.0 if not hs else 0.05, 131 + int(d)))
    P.append(S.silt(26.3, 97.2, TT + 0.15, MD - 0.4, lambda d, y: W(d, y) - 0.06, SILT, 141, 0.6, 1.2)); P.append(S.silt(97.8, 109.8, TT + 0.15, MD - 0.4, lambda d, y: W(d, y) - 0.06, SILT, 142, 0.5, 1.1)); P.append(S.silt(110.2, 140.6, TT + 1.2, MD - 0.4, lambda d, y: W(d, y) - 0.06, SILT, 143, 0.6, 1.1))
    P.append(TI.screw(SR, 4, 1).R(0.1, 0, 0.3).T(-4.0, 5.2, zd(96.9)))                                                         # the spare propeller, on the bulkhead
    # generators; the control room behind its window
    for x in (-3.6, 0.4, 4.2): T.put("genset", 104.6, x, TT, 0.0)
    P.append(corrode(merge([wall((-W(98, 6) + 0.2, zd(102.2)), (-1.2, zd(102.2)), 5.3, MD, [(3.4, 1.7, 3.2, 1.0), (8.2, 1.05, 1.0, 2.1)], CREAM), wall((-1.2, zd(102.2)), (-1.2, zd(97.6)), 5.3, MD, [(2.2, 1.05, 1.1, 2.1)], CREAM)]), 0.06, 144, cell=1.4, fine=0.9)); m = S.floor(97.6, 102.2, 5.3, lambda d: W(d, 5.3) - 0.1, [(97.6, 102.2, -1.2, 40.0)], STEEL); P.append(m)
    for x in (-8.4, -5.9, -3.4): T.put("console", 100.4, x, 5.3, math.pi)
    P += [refine(box(1.0, 1.9, 0.5, (0.42, 0.45, 0.42)), 1.1).T(x, 5.3, zd(98.0)) for x in (-8.6, -7.5, -6.4, -5.3)] ; T.put("seat", 101.2, -1.5, 6.4, q=q_side(0.4))
    # the two engines, their shafts, gratings, tanks, pipes
    for s in (-1, 1):
        T.put("engine", 119.6, s * SX * 0.92, TT, 0.0); P.append(cyl(0.95, 0.95, 0.5, STEEL, seg=18).R(math.pi / 2, 0, 0).T(s * SX * 0.92, SY, zd(124.6))); P.append(tube([(s * SX * 0.92, SY, zd(124.4)), (s * SX, SY, zd(141.0))], 0.26, STEEL, seg=10))
        for d in (128.0, 133.0, 138.0): P.append(refine(box(1.0, 1.0, 0.8, DARKS), 1.2).T(s * SX * 0.96, TT, zd(d)))
        m = S.floor(111.0, 138.0, 5.35, lambda d: W(d, 5.35) - 0.1, [(111.0, 138.0, -7.0, 7.0)], STEEL); m = Mesh(m.v, m.f[m.v[m.f][:, :, 0].mean(1) * s > 0], m.c); P.append(corrode(m, 0.2, 145 + s, cell=1.6, fine=0.9))
        P += [tube([(s * 7.0, 5.35, zd(d)), (s * 7.0, 6.35, zd(d))], 0.028, STEEL, seg=4) for d in np.arange(111.2, 138, 2.0)] + [tube([(s * 7.0, 5.35 + h - 0.05 * (k % 2), zd(111.2 + 2.0 * k)) for k in range(14)], 0.024, STEEL, seg=4) for h in (0.5, 1.0)]
        P.append(tube([(s * SX * 0.92, 7.6, zd(115.0)), (s * SX * 0.92, 8.2, zd(114.0)), (s * 7.4, 8.3, zd(116.0))], 0.4, STEEL, seg=9))
    for d, x, y, R_, ln in ((130.0, 0.0, 3.4, 0.9, 4.2), (135.0, 0.2, 6.2, 0.7, 3.0), (112.8, 0.0, 4.6, 0.6, 2.2)):
        P.append(lathe([(0, -ln / 2), (R_ * 0.85, -ln / 2 + 0.05), (R_, -ln / 2 + 0.2), (R_, ln / 2 - 0.2), (R_ * 0.85, ln / 2 - 0.05), (0, ln / 2)], STEEL, seg=14, axis="z").T(x, y, zd(d))); P += [refine(box(1.2, y - TT, 0.3, DARKS), 1.2).T(x, TT, zd(d + e)) for e in (-ln * 0.3, ln * 0.3)]
    for s, y, rad in ((-1, 7.6, 0.16), (-1, 7.1, 0.09), (1, 7.7, 0.14), (-1, 4.4, 0.1)): P.append(tube([(s * (W(d, y) - 0.6), y - 0.05 * abs(math.sin(d)), zd(d)) for d in np.arange(98.5, 140, 2.6)], rad, STEEL, seg=6))
    P += boards(r, 111, 139, 3.6, 8, lambda d, y: W(d, y) - 0.5, 26, (STEEL, STEEL, WOOD)) + boards(r, 98, 109, 3, 8, lambda d, y: W(d, y) - 0.5, 9, (STEEL, DARKS)) + hanging(r, 98, 139, 4.6, 8.2, lambda d, y: -W(d, y) - 0.02, 34) + boards(r, 28, 96, 3, 8, lambda d, y: W(d, y) - 0.5, 18, (WOOD, STEEL))
    for k in range(9):
        d, y = r.uniform(112, 138), r.uniform(4, 7.6); P.append(on_side(refine(torn_plate(r.uniform(1.0, 2.4), r.uniform(0.7, 1.4), STEEL, 960 + k, 0.4, 1), 1.0), W(d, y) - 0.7, y, zd(d), r.uniform(0, 6)))
    P += [tube([(-8.75 + e * 0.22, TT + 0.2, zd(140.4)), (-8.75 + e * 0.22, MD + 0.9, zd(140.4))], 0.03, STEEL, seg=4) for e in (-1, 1)] + [tube([(-8.97, y, zd(140.4)), (-8.53, y, zd(140.4))], 0.018, STEEL, seg=4) for y in np.arange(TT + 0.6, MD + 0.9, 0.32)]
    return P


# ── On the sand: the lorries of the open deck and what fell with them ────────
def seabed(r, X):
    """X: x on the seabed of the upper deck, now a wall. -> loose mesh and the instances (kind, position, turn, scale)."""
    P, E = [], []; lie = lambda a, up=0.0: qmul(_q(a, 1), _q(math.pi / 2 + up, 2))
    for k, (d, x, a, up, y) in enumerate(((99, 4.6, 0.12, 0.05, 1.32), (101, 9.2, -0.35, 3.18, 1.3), (111, 14.6, 0.9, 0.0, 1.3), (131, 4.8, 3.2, -0.12, 1.4), (134, 9.6, 2.7, 0.1, 1.3), (146, 5.0, 0.1, 0.12, 1.4), (150, 11.2, -0.8, 3.1, 1.3), (117, 5.0, 0.0, 1.62, 0.1), (141, 15.5, 1.9, 1.57, 0.0), (104, 6.8, 0.5, 0.35, 3.9), (136, 6.6, 2.95, 0.3, 4.0), (124, 19.0, 2.2, 0.0, 1.3))):
        if abs(up - 1.6) < 0.1: up = -math.pi / 2                                       # still on its wheels
        E.append((f"lorry_{[0, 5, 2, 1, 4, 3, 0, 2, 3, 1, 5, 0][k]}", (X + x, y, zd(d)), lie(a, up), 1.0))
    E.append(("cab_1", (X + 21, 1.2, zd(108)), lie(1.0), 1.0)); E.append(("cab_3", (X + 13.5, 1.2, zd(156)), lie(4.0), 1.0))
    for d, x in ((103, 11), (113, 8), (128, 13), (139, 11), (148, 16), (152, 7)): E.append(("truck_wheel", (X + x, 0.12, zd(d)), qmul(_q(r.uniform(0, 6), 1), _q(math.pi / 2, 2)), 1.0))
    for _ in range(60): E.append(("carton", (X + 5 + abs(r.normal(0, 5)), 0.0, zd(r.choice([106, 138]) + r.normal(0, 4))), qmul(_q(r.uniform(0, 6.28), 1), _q(r.normal(0, 0.25), 0)), 1.0))
    E.append(("boat", (X + 9.0, 0.88, zd(66)), qmul(_q(0.5, 1), _q(0.5, 2)), 1.0)); E.append(("boat", (X + 14.0, 0.92, zd(80)), qmul(_q(-0.4, 1), _q(-0.3, 2)), 1.0))
    eg = [lathe([(0, 0), (0.017, 0.006), (0.0235, 0.024), (0.018, 0.045), (0, 0.055)], (0.72, 0.62, 0.5), seg=6)]                       # eggs, thousands of them once
    e = eg[0]; Q = [e.copy().R(r.uniform(0, 3), r.uniform(0, 6), 0).T(X + 12.5 + r.normal(0, 1.1), 0.05, zd(127.5) + r.normal(0, 1.4)) for _ in range(230)]
    for k in range(34): P.append(refine(torn_plate(r.uniform(1.0, 3.6), r.uniform(0.8, 2.4), (WHITE, BLUE, STEEL)[k % 3], 160 + k, r.uniform(0.2, 0.9), 1), 1.4).R(r.uniform(-0.3, 0.3), r.uniform(0, 6.28), r.uniform(-0.3, 0.3)).T(X + 3 + abs(r.normal(0, 8)), 0.15, zd(r.uniform(20, 160))))
    for k in range(20): P.append(bent_frame(r.uniform(1.5, 5), r.uniform(-1.2, 1.2), DARKS, 200 + k).R(r.uniform(-0.3, 0.3), r.uniform(0, 6.28), 0).T(X + 3 + abs(r.normal(0, 7)), 0.1, zd(r.uniform(60, 160))))
    m = merge([refine(cyl(0.26, 0.16, 11.0, STEEL, seg=8, caps=False), 2.0), refine(box(2.8, 0.18, 0.2, STEEL), 1.2).T(0, 8.4, 0)]); P.append(m.R(0, 0, -math.pi / 2 + 0.03).R(0, 0.5, 0).T(X + 4, 0.35, zd(114)))
    for k in range(6): P.append(tube([(X + 2, 0.12, zd(100 + 9 * k)), (X + 6, 0.1, zd(101 + 9 * k)), (X + 11, 0.08, zd(99 + 9 * k))], 0.035, DARKS, seg=4))
    return merge(P), merge(Q), E


def wreck():
    r = np.random.default_rng(1980); T = Things(L, place, _q(-LIST, 2), ("winch", "bitts", "vent", "boat"))
    keep = lambda P: merge([p for p in P if p is not None and len(p.f)])
    out = keep(outside(T, r)); a, cp = houses(T, r); up = keep(a); cp = keep(cp); ins = keep(cardecks(T, r) + below(T, r))
    hang = [(101.0, -8.9, 0.0), (134.5, -8.7, 0.03)]; ch = []                               # two of the open deck, still in their chains
    for d, x, q in hang: T.put("lorry_2:o" if d < 110 else "lorry_0:o", d, x, UD + 0.05, q); chains(ch, r, d - 2, x, UD)
    ins = merge([ins] + ch); v = place(out.v); _LIFT[1] = -np.percentile(v[:, 1], 0.8) - 1.2; _LIFT[0] = -UD * 0.75
    for m in (out, up, ins, cp): m.v = place(m.v)
    X = UD + _LIFT[0]; debris, eggs, E = seabed(r, X)
    print("out", len(out.f), "houses", len(up.f), "in", len(ins.f), "debris", len(debris.f), "carpet", len(cp.f), "lift", np.round(_LIFT, 2), "top", round(float(out.v[:, 1].max()), 1))
    return out, up, ins, debris, cp, eggs, T, E


# ── The baked pieces ─────────────────────────────────────────────────────────
PAINT = [((0.72, 0.7, 0.66), (0.3, 0.38, 0.5)), ((0.62, 0.14, 0.1), (0.78, 0.74, 0.64)), ((0.2, 0.36, 0.6), (0.7, 0.62, 0.42)), ((0.8, 0.5, 0.1), (0.62, 0.6, 0.55)), ((0.25, 0.42, 0.3), None), ((0.55, 0.3, 0.12), (0.46, 0.2, 0.15))]
_TEX = {}


def tint(K, m, c):
    """Give a colour to what was baked in white paint (the glass, the tyres, the chassis keep theirs)."""
    if K.path not in _TEX:
        from PIL import Image
        _TEX[K.path] = np.asarray(Image.open(str(K.path) + "_c.png").convert("RGB")).astype(float) / 255
    A = _TEX[K.path]; H, W_ = A.shape[:2]; px = A[np.clip((m.uv[:, 1] * H).astype(int), 0, H - 1), np.clip((m.uv[:, 0] * W_).astype(int), 0, W_ - 1)]
    n = np.zeros(len(m.v)); w = (px.min(1) > 0.4) & (px.max(1) - px.min(1) < 0.12); s = np.bincount(m.f.ravel(), np.repeat(w[m.f].mean(1), 3), len(m.v)) / np.maximum(np.bincount(m.f.ravel(), minlength=len(m.v)), 1)
    m = m.copy(); m.c = np.where((s > 0.45)[:, None], np.array(c) * 1.25, 1.0); return m


def tractor(K, c):
    w = K.part("truck_wheel"); Q = [tint(K, K.part("cab"), c)]
    for z, x in ((1.15, 1.05), (-2.35, 1.0)): Q += [w.copy().T(x, 0.52, z), w.mirror().T(-x, 0.52, z)]
    return Q


def lorry(K, k):
    """A whole one, front to +z; number 4 has lost its cover: bare hoops over the planks."""
    import cargokit as CK
    c, t = PAINT[k]; Q = tractor(K, c); z0 = -0.45; w = K.part("truck_wheel"); fl = K.part("flat"); Q.append(fl.copy().T(0, 0, z0))
    for z in (-9.0, -10.3): Q += [w.copy().T(1.05, 0.52, z0 + z), w.mirror().T(-1.05, 0.52, z0 + z)]
    if t: Q.append(tint(K, K.part("cover"), t).T(0, 1.24, z0))
    else:
        dk = CK._dark(fl, (0.55, 0.8, -8.0))
        for z in np.arange(0, -12.3, -1.525):
            for s in (-1, 1): Q.append(CK.strut((s * 1.2, 1.2, z0 + z), (s * 1.2, 3.8, z0 + z), 0.035, dk))
            Q.append(CK.strut((-1.2, 3.8, z0 + z), (1.2, 3.8, z0 + z), 0.03, dk))
        for s in (-1, 1): Q.append(CK.strut((s * 1.2, 3.8, z0), (s * 1.2, 3.8, z0 - 12.2), 0.03, dk))
    return CK.tie(CK.join(Q))


def turn_of(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def settle(T, sh, kinds=("carton", "can")):
    """What came out of the lorries, down (+x) onto whatever is under it: the heap, or the silt on the port side."""
    A = []
    for k, E in T.I.items():
        if k in ("lorry_%d" % i for i in range(6)):
            for x, y, z, q, s in E: A.append((sh[k].v @ turn_of(q).T * s + [x, y, z])[sh[k].f])
    A = np.concatenate(A); lo, hi = A.min(1), A.max(1); n = 0
    for k in kinds:
        for i, (x, y, z, q, s) in enumerate(T.I[k]):
            w = W(L / 2 - z, y) - 0.3; c = A[(lo[:, 1] <= y) & (hi[:, 1] >= y) & (lo[:, 2] <= z) & (hi[:, 2] >= z) & (lo[:, 0] > 0)]
            p, e1, e2 = c[:, 0, 1:], c[:, 1, 1:] - c[:, 0, 1:], c[:, 2, 1:] - c[:, 0, 1:]; D = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; g = np.abs(D) > 1e-9; c, p, e1, e2, D = c[g], p[g], e1[g], e2[g], D[g]
            r = np.array([y, z]) - p; u = (r[:, 0] * e2[:, 1] - r[:, 1] * e2[:, 0]) / D; v = (e1[:, 0] * r[:, 1] - e1[:, 1] * r[:, 0]) / D; g = (u >= 0) & (v >= 0) & (u + v <= 1)
            X = c[g, 0, 0] + u[g] * (c[g, 1, 0] - c[g, 0, 0]) + v[g] * (c[g, 2, 0] - c[g, 0, 0]); T.I[k][i] = (min([w, *X]) + 0.03, y, z, q, s); n += len(X) > 0
    print("settled on a lorry:", n)


def things(K, T, E):
    import cargokit as CK
    from scenekit import instances
    sh = {f"lorry_{k}": lorry(K, k) for k in range(6)} | {f"cab_{k}": CK.join(tractor(K, PAINT[k][0])) for k in (1, 3)}
    sh |= {"lada": tint(K, K.part("lada"), (0.14, 0.24, 0.45)), "roller": tint(K, K.part("roller"), (0.85, 0.6, 0.12)), "forklift": tint(K, K.part("forklift"), (0.8, 0.42, 0.1)), "boat": tint(K, K.part("boat"), (0.9, 0.42, 0.14)), "can": tint(K, K.part("can"), (0.8, 0.8, 0.8))}
    for k in ("engine", "genset", "winch"): sh[k] = CK.tie(K.part(k))
    for k in ("lada", "roller", "forklift", "boat", "cab_1", "cab_3"): sh[k] = CK.tie(sh[k])
    settle(T, sh); out = T.out(K, sh); by = {}
    for k, p, q, s in E: by.setdefault(k, []).append((p, q, s))
    for k, G in by.items(): out.append((f"debris_{k}", sh.get(k) if k in sh else K.part(k), instances(np.array([g[0] for g in G], float), rot=np.array([g[1] for g in G]), scale=np.array([np.ones(3) * g[2] for g in G]))))
    return out
