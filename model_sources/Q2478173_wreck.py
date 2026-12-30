"""
The wreck of the SS Umbria, lying on her port side, with what is inside: five holds with their cargo, the boiler and
engine rooms, the galley and the bakery, the saloon and the cabins of the central island. Used by Q2478173_umbria.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After the published descriptions and dive guides: the holds open and still full of bombs; tyres, cable, cement and wine
forward; the three Fiat 1100 Lunga in the 'tween deck of the hold behind the island; the engine room, the bread ovens and
a bath-tub can be visited; the funnel has fallen, davits stand on the upper side. The arrangement of the rooms,
partitions, machinery and furniture is a reasonable reconstruction for a liner of 1912, not a survey.

Coordinates while building: those of the ship upright (tools/hullkit.py). Down is towards +x (port) once she lies there,
so whatever was loose is on the port wall of its room.
"""
from __future__ import annotations

import math

import numpy as np

from meshkit import Mesh, merge, box, cyl, lathe, grid, tube, sstep, fbm, crumple
from wreckkit import weld, refine, tear, eaten, wall, house, sheet, railing, torn_plate, bent_frame, buckled
from hullkit import Ship, Things, corrode, bar, on_side, q_side, qmul, _q, facing

L, B, D = 155.0, 18.1, 11.0
FC, TW, TT, WL = 2.5, 6.6, 1.3, 7.0
LIST = math.radians(75)
HHW = 3.8
HATCHES = [(18, 28), (33, 46), (103, 113), (118, 128), (131, 140)]
HOLDS = [(15, 30.5), (30.5, 48), (101, 115.5), (115.5, 129.5), (129.5, 142)]
RAISED = [(0, 15), (48, 101), (142, L)]
BLACK, RED, WHITE = (0.1, 0.095, 0.095), (0.29, 0.12, 0.085), (0.52, 0.5, 0.44)
DECK, STEEL, DARKS = (0.36, 0.31, 0.25), (0.36, 0.33, 0.3), (0.22, 0.19, 0.17)
WOOD, SILT, CREAM, BRONZE = (0.34, 0.25, 0.16), (0.56, 0.51, 0.42), (0.6, 0.56, 0.47), (0.5, 0.38, 0.18)


def w_of(d):
    t = 1 - np.asarray(d, float) / L
    w = np.where(t > 0.78, np.sin(np.clip((1 - t) / 0.22, 0, 1) * math.pi / 2) ** 0.65, 1.0)
    return np.maximum(np.where(t < 0.25, np.minimum(w, 0.2 + 0.8 * np.sin(np.clip(t / 0.25, 0, 1) * math.pi / 2) ** 0.8), w), 0.004)


def yb_of(d):
    t = 1 - np.asarray(d, float) / L
    return np.maximum(np.where(t < 0.1, D * 0.55 * (np.maximum(0.1 - t, 0) / 0.1) ** 1.2, 0), np.where(t > 0.985, D * 0.6 * (np.maximum(t - 0.985, 0) / 0.015) ** 2, 0))


def deck_y(d):
    s = (0.5 - np.asarray(d, float) / L) * 2
    return D + np.where(s > 0, 1.8, 1.0) * s * s


def half(d, y=None):
    w = w_of(d)
    if y is None:
        return B / 2 * w
    yb = yb_of(d); u = np.clip((np.asarray(y, float) - yb) / (deck_y(d) - yb), 0, 1)
    return B / 2 * w * (1 - (1 - u) ** (2.5 + 7.0 * w ** 4))


S = Ship(L, half, deck_y, [0, 1.3, 3.0, 4.7, 6.4, 8.1, 9.7, 11.2, 12.7, 15.4], 6.8)
S.keel = yb_of
zd, dist = S.zd, S.dist
raised = lambda d: any(a <= d <= b for a, b in RAISED)
Y0 = float(deck_y(74.5)) + FC                              # the deck of the island
YB, YC = Y0 + 2.6, Y0 + 5.1                                 # the boat deck's house and its roof
AX, BX, CX, SHX = 7.6, 5.97, 3.0, 2.7                       # half widths: promenade house, boat-deck house, casing, shaft
G0, G1 = 72.0, 86.0                                          # the shaft over the engines
FD = 63.0                                                    # the shaft of the funnel (over the boilers)


# ── How she lies ─────────────────────────────────────────────────────────────
def bent(v):
    """Eighty years on her side: soft unevenness, the houses hanging a little."""
    out = v.copy(); y = v[:, 1]
    for c in (0, 1, 2):
        out[:, c] += (fbm(v, 0.13, 90 + c, 2) - 0.5) * 2 * (0.16 if c != 1 else 0.1)
    hang = sstep(Y0 + 0.3, YC + 2, y); out[:, 0] += 0.55 * hang; out[:, 1] -= 0.35 * hang
    return out


_LIFT = [0.0, 0.0]


def place(v):
    v = bent(np.asarray(v, float)); s, c = math.sin(LIST), math.cos(LIST)
    x, y = v[:, 0].copy(), v[:, 1].copy(); v[:, 0] = x * c + y * s + _LIFT[0]; v[:, 1] = -x * s + y * c + _LIFT[1]
    return v


def boards(r, d0, d1, y0, y1, wallx, n, cols=(WOOD, WOOD, STEEL)):
    """What fell on the port wall of a room."""
    P = []
    for _ in range(n):
        d, y = r.uniform(d0, d1), r.uniform(y0, y1); s = r.uniform(0.5, 1.7); c = cols[r.integers(len(cols))]
        m = box(s, 0.035, r.uniform(0.12, 0.3), c) if r.random() < 0.7 else tube([(-s / 2, 0.05, 0), (0, 0.05 + 0.1 * r.random(), 0.05), (s / 2, 0.05, 0)], 0.035, STEEL, seg=5)
        P.append(on_side(m.R(r.normal(0, 0.05), 0, r.normal(0, 0.05)), float(wallx(d, y)) - 0.12, y, zd(d), r.uniform(0, 6.28)))
    return P


def hanging(r, d0, d1, y0, y1, x, n):
    """Wires and pipes hanging from what is now the ceiling (the starboard wall)."""
    P = []
    for _ in range(n):
        d, y = r.uniform(d0, d1), r.uniform(y0, y1); a = float(x(d, y)); ln = r.uniform(0.3, 1.4); u, w = r.normal(0, 0.15, 2)
        P.append(tube([(a, y, zd(d)), (a + ln * 0.5, y + u * 0.4, zd(d) + w * 0.4), (a + ln, y + u - 0.15 * ln, zd(d) + w)], r.uniform(0.01, 0.025), DARKS, seg=4))
    return P


def ladder(x, y0, y1, d, r):
    P = [tube([(x + e * 0.21, y0, zd(d)), (x + e * 0.21, y1, zd(d))], 0.03, STEEL, seg=4) for e in (-1, 1)]
    return P + [tube([(x - 0.21, y, zd(d)), (x + 0.21, y, zd(d))], 0.016, STEEL, seg=4) for y in np.arange(y0 + 0.3, y1, 0.31) if r.random() > 0.15]


# ── The hull and the open decks ──────────────────────────────────────────────
def outside(T, r):
    P = []
    col = lambda d, y: np.where((y < WL)[:, None], RED, np.where((np.array([48 < q < 101 for q in d]) & (y > deck_y(d) + 0.3))[:, None], WHITE, BLACK))
    top = lambda d: float(deck_y(d)) + (FC + 1.0 if raised(d) else 1.1)
    def cut(p, s):
        d, y = dist(p), p[:, 1]
        f = np.full(len(p), -9.0)
        for a, b in ((15.0, 48.0), (101.0, 142.0)):                              # the bulwarks of the wells, partly gone
            f = np.maximum(f, np.minimum(np.minimum(d - a - 0.2, b - 0.2 - d), y - deck_y(d) - 0.75 - 1.0 * (fbm(p, 0.35, 8 + s, 2) - 0.4)))
        return f
    P += S.shell(0.02, L - 0.02, top, col, 0.3, 21, cut=cut, where=lambda p: 0.25 + 0.75 * sstep(6, 12, p[:, 1]))
    n = 7; w = float(half(L)); v = [(x * float(half(L, y)) / w, y, zd(L - 0.02)) for y in np.linspace(float(yb_of(L)), top(L), 5) for x in np.linspace(-w, w, n)]
    P.append(Mesh(v, [t for i in range(4) for j in range(n - 1) for c in [i * n + j] for t in ((c, c + 1, c + n), (c + 1, c + n + 1, c + n))], BLACK))
    # portholes: hull, forecastle, island and poop
    for y, a, b, sp, up in ((-1.6, 17, 140, 2.1, 0), (-4.9, 50, 100, 3.0, 0), (1.45, 4, 13.5, 2.0, 1), (1.45, 50, 100, 1.75, 1), (1.45, 144, 153, 2.0, 1)):
        for d in np.arange(a, b, sp):
            for s in (-1, 1):
                yy = float(deck_y(d)) + y; x, qo, qi = S.port_at(d, yy, s); T.put("porthole", d, x, yy, q=qo)
                if s < 0 or up: T.put("porthole:i", d, x - s * 0.05, yy, q=qi)
    hw = lambda d: float(half(d)) - 0.04
    # the wells: decks with their hatches, winches, masts
    for (a, b), hs, sd in (((15, 48), HATCHES[:2], 31), ((101, 142), HATCHES[2:], 32)):
        P.append(corrode(S.floor(a, b, deck_y, hw, [(p, q, HHW) for p, q in hs], DECK), 0.3, sd, fine=1.2))
        for p, q in hs:
            y = float(deck_y((p + q) / 2)); z0, z1 = zd(q), zd(p)
            for u, w_ in (((HHW, z1), (-HHW, z1)), ((-HHW, z1), (-HHW, z0)), ((-HHW, z0), (HHW, z0)), ((HHW, z0), (HHW, z1))):
                P.append(wall(u, w_, y - 0.35, y + 0.85, [], STEEL, 1.5)); P.append(tube([(u[0], y + 0.85, u[1]), (w_[0], y + 0.85, w_[1])], 0.06, STEEL, seg=5))
            for e in np.linspace(p, q, 5)[1:-1]:                                  # hatch beams: one still across, one hanging
                k = r.random()
                if k < 0.4: P.append(refine(box(2 * HHW, 0.34, 0.16, DARKS), 1.6).T(0, y + 0.45, zd(e)))
                elif k < 0.6: P.append(refine(box(5.6, 0.34, 0.16, DARKS), 1.4).R(0, 0.12, -0.9).T(0.9, y - 1.2, zd(e)))
        for d in np.arange(a + 0.6, b, 1.6):
            for s in (-1, 1):
                x = s * (float(half(d)) - 0.04); P.append(Mesh([(x, float(deck_y(d)) - 0.02, zd(d)), (x - s * 0.45, float(deck_y(d)) - 0.02, zd(d)), (x, float(deck_y(d)) + 0.85, zd(d))], [(0, 1, 2)], STEEL))
    for a, b in RAISED:
        yr = lambda d: float(deck_y(d)) + FC
        P.append(corrode(S.floor(a + 0.02, b - 0.02, yr, hw, [(G0, G1, CX), (FD - 2.0, FD + 2.0, 2.0)] if a == 48 else [], DECK), 0.25, 33 + int(a), fine=1.2))
        for d, sg in ((a, 1), (b, -1)):
            if 0 < d < L:
                y = float(deck_y(d)); P.append(corrode(S.cross(d, y + 0.02, y + FC, [(s * 5.6 - 0.55, s * 5.6 + 0.55, y + 0.1, y + 2.1) for s in (-1, 1)], WHITE), 0.3, 36 + int(d)))
        P += [bar((-float(half(d)) + 0.1, yr(d) - 0.03, zd(d)), (-CX if a == 48 else 0, yr(d) - 0.03, zd(d)), 0.18, 0.09, DARKS, 2) for d in np.arange(a + 1.2, b - 0.5, 1.6)]
        P += [bar((CX if a == 48 else 0, yr(d) - 0.03, zd(d)), (float(half(d)) - 0.1, yr(d) - 0.03, zd(d)), 0.18, 0.09, DARKS, 2) for d in np.arange(a + 1.2, b - 0.5, 1.6)]
        P.append(corrode(S.floor(a + 0.02, b - 0.02, deck_y, hw, [(G0, G1, CX), (FD - 2.0, FD + 2.0, 2.0)] if a == 48 else [], DARKS), 0.15 if a == 48 else 0, 39 + int(a), fine=1.4))
    y = lambda d: float(deck_y(d)) + (FC if raised(d) else 0)
    for s in (-1, 1):
        for d, k in ((16.6, 0), (31.7, 0), (115.4, 0), (129.4, 0), (141.0, 0)):
            T.put("winch", d, s * 5.5 if d not in (31.7, 129.4) else s * 2.4, y(d), 0.0 if s > 0 else math.pi)
        for d in (3.6, 10.8, 20.0, 44.0, 105.0, 136.0, 145.0, 151.0): T.put("bitts", d, s * (float(half(d)) - 1.1), y(d), 0)
        for d, x in ((7.4, 1.9), (149.0, 2.6)): T.put("capstan", d, s * x, y(d), 0.3)
        for d, x in ((13.2, 4.6), (30.6, 6.2), (102.4, 6.6), (116.6, 6.4), (143.6, 5.0)): T.put("cowl", d, s * x, y(d), r.uniform(-0.5, 0.5), s=0.85)
        for a, b in ((0.6, 14.6), (142.6, L - 0.3)):
            P.append(railing([(s * max(float(half(d)) - 0.1, 0.05), y(d) + 1.0, zd(d)) for d in np.linspace(a, b, 12)], 50 + int(a) + s, STEEL, h=0.55, gap=0.45, post=1.6))
    T.put("anchor", 6.2, -(float(half(6.2, 9.0)) + 0.3), 7.2, q=qmul(_q(0.5, 2), _q(math.pi / 2, 1)))
    for d, h in ((31.0, 5.6), (116.0, 4.8)):                                      # the masts broke off over their houses
        P.append(refine(house(-1.8, 1.8, zd(d + 1.3), zd(d - 1.3), y(d), 2.3, WHITE, windows=9, doors=()), 1.2))
        m = refine(cyl(0.44, 0.42, h, STEEL, seg=12, caps=False), 0.9).T(0, y(d), zd(d)); P.append(tear(m, lambda p, d=d, h=h: p[:, 1] - y(d) - h + 1.0 * fbm(p, 1.2, 5, 2)))
        for s in (-1, 1):                                                          # derricks, still lashed along the hatches
            for e in (-1, 1):
                P.append(tube([(s * 1.9, y(d) + 1.2, zd(d + e * 1.6)), (s * 3.0, y(d) + 1.5, zd(d + e * 6)), (s * 4.0, y(d) + 1.3, zd(d + e * 11))], 0.16, STEEL, seg=7))
    # stern: gear house, rudder, screws
    P.append(corrode(weld(house(-3.0, 3.0, zd(149.6), zd(144.8), y(147), 2.3, WHITE, windows=2.0)), 0.35, 52, fine=0.9))
    import Q25173_wreck as TI
    for s in (-1, 1):
        P.append(TI.screw(2.45, 3, 1).R(0, 0, 0.4 + s).T(s * 3.1, 2.6, zd(L - 9.4))); P.append(cyl(0.42, 0.62, 9.0, STEEL, seg=12).R(math.pi / 2, 0, 0).T(s * 3.0, 2.6, zd(L - 9.6)))
        P.append(refine(box(2.6, 0.4, 1.6, BLACK), 1.2).R(0, 0, s * 0.3).T(s * 1.8, 2.3, zd(L - 10.4)))
    P.append(refine(box(0.34, 8.6, 3.0, BLACK), 1.4).R(0, 0.3, 0).T(0.4, 0.6, zd(L - 2.4))); P.append(refine(box(0.5, 0.45, 9.0, BLACK), 1.5).T(0, 0.3, zd(L - 5.4)))
    P += [tube([(0, 6.8, zd(L - 3.9)), (0, 0.3, zd(L - 3.9))], 0.24, BLACK, seg=8)]
    return P


# ── The houses of the island ─────────────────────────────────────────────────
def houses(T, r):
    P = []
    # the promenade house (A): big windows; the saloon forward, cabins aft
    def hs(ln, doors, sz, sp, h): n = int(ln / sp); return [(ln / n * (k + 0.5), h, *sz) for k in range(n) if not any(abs(ln / n * (k + 0.5) - q) < 1.15 for q in doors)] + [(q, 1.03, 1.0, 2.05) for q in doors]
    a, b = 50.0, 99.0
    P.append(corrode(merge([wall((AX, zd(b)), (AX, zd(a)), Y0, YB, hs(b - a, (12.2, 33.4), (1.1, 1.05), 1.7, 1.5), WHITE), wall((-AX, zd(a)), (-AX, zd(b)), Y0, YB, hs(b - a, (15.6, 36.8), (1.1, 1.05), 1.7, 1.5), WHITE),
                            wall((AX, zd(a)), (-AX, zd(a)), Y0, YB, hs(2 * AX, (AX,), (1.0, 1.05), 1.6, 1.5), WHITE), wall((-AX, zd(b)), (AX, zd(b)), Y0, YB, hs(2 * AX, (3.0, 12.2), (0.8, 0.9), 2.4, 1.5), WHITE)]), 0.32, 61, fine=0.9))
    P.append(corrode(S.floor(49.2, 99.8, YB, lambda d: 9.0, [(G0, G1, CX), (FD - 2.0, FD + 2.0, 2.0)], DECK), 0.36, 62, fine=1.1))
    for d in np.arange(49.6, 99.8, 2.45):
        for s in (-1, 1): P.append(refine(box(0.14, YB - Y0, 0.14, WHITE), 1.4).T(s * 8.8, Y0, zd(d)))
    # the boat-deck house (B)
    a2, b2 = 53.0, 93.0
    P.append(corrode(merge([wall((BX, zd(b2)), (BX, zd(a2)), YB, YC, hs(b2 - a2, (10.0, 28.0), (0.5, 0.5), 1.6, 1.5), WHITE), wall((-BX, zd(a2)), (-BX, zd(b2)), YB, YC, hs(b2 - a2, (12.0, 30.0), (0.5, 0.5), 1.6, 1.5), WHITE),
                            wall((BX, zd(a2)), (-BX, zd(a2)), YB, YC, hs(2 * BX, (), (0.9, 0.8), 1.5, 1.5), WHITE), wall((-BX, zd(b2)), (BX, zd(b2)), YB, YC, hs(2 * BX, (BX,), (0.5, 0.5), 2.0, 1.5), WHITE)]), 0.32, 63, fine=0.8))
    sky = (79.4, 84.6, 1.55)
    P.append(corrode(S.floor(a2 - 0.6, b2 + 0.6, YC, lambda d: BX + 0.6, [sky, (FD - 2.35, FD + 2.35, 1.9)], DECK), 0.36, 64, fine=1.1))
    # wheelhouse, wings, skylight (its flaps fallen away), funnel stump
    P.append(corrode(merge([wall((4.5, zd(52.3)), (-4.5, zd(52.3)), YC, YC + 2.4, [(0.85 + 1.22 * k, 1.5, 0.85, 0.85) for k in range(7)], WHITE), wall((-4.5, zd(56.8)), (4.5, zd(56.8)), YC, YC + 2.4, [(4.5, 1.03, 1.0, 2.05)], WHITE),
                            wall((4.5, zd(56.8)), (4.5, zd(52.3)), YC, YC + 2.4, [(1.2, 1.03, 1.0, 2.05), (3.3, 1.5, 0.85, 0.85)], WHITE), wall((-4.5, zd(52.3)), (-4.5, zd(56.8)), YC, YC + 2.4, [(3.3, 1.03, 1.0, 2.05), (1.2, 1.5, 0.85, 0.85)], WHITE)]), 0.3, 65, fine=0.8))
    P.append(corrode(S.floor(52.0, 57.1, YC + 2.4, lambda d: 4.8, [], WHITE), 0.55, 66, fine=0.8)); P.append(corrode(S.floor(51.6, 54.9, YC - 0.02, lambda d: 9.0, [(52.4, 54.8, BX)], DECK), 0.25, 67, fine=1.0))
    P.append(railing([(x, YC, zd(51.7)) for x in np.linspace(-9, 9, 10)], 68, STEEL, h=1.05, gap=0.3, post=1.3))
    T.put("liner_telegraph", 53.2, -2.0, YC, 0.0); T.put("liner_telegraph", 53.3, 2.1, YC, 0.0)
    a_ = np.linspace(0, 2 * math.pi, 17); P.append(lathe([(0.26, 0), (0.2, 0.06), (0.14, 0.5), (0.16, 0.9), (0, 0.95)], BRONZE, seg=10).T(0, YC, zd(53.6)))
    P.append(tube([(0.52 * math.cos(q), YC + 0.95 + 0.52 * math.sin(q), zd(53.95)) for q in a_], 0.035, WOOD, seg=5)); P += [tube([(0, YC + 0.95, zd(53.95)), (0.66 * math.cos(q), YC + 0.95 + 0.66 * math.sin(q), zd(53.95))], 0.02, WOOD, seg=4) for q in np.arange(8) * math.pi / 4]
    P.append(tube([(0, YC + 0.95, zd(53.6)), (0, YC + 0.95, zd(53.97))], 0.06, BRONZE, seg=6))
    for p0, p1 in (((sky[2], zd(sky[1])), (sky[2], zd(sky[0]))), ((-sky[2], zd(sky[0])), (-sky[2], zd(sky[1]))), ((sky[2], zd(sky[0])), (-sky[2], zd(sky[0]))), ((-sky[2], zd(sky[1])), (sky[2], zd(sky[1])))):
        P.append(wall(p0, p1, YC - 0.1, YC + 1.0, [], WHITE, 1.5))
    P += [tube([(0, YC + 1.7, zd(sky[0])), (0, YC + 1.7, zd(sky[1]))], 0.07, STEEL, seg=5)] + [tube([(s * sky[2], YC + 1.0, zd(e)), (0, YC + 1.7, zd(e))], 0.045, STEEL, seg=4) for s in (-1, 1) for e in np.linspace(sky[0], sky[1], 6)]
    st = refine(cyl(2.6, 2.55, 3.2, (0.2, 0.17, 0.15), seg=26, sx=0.74, caps=False), 0.7); f = lambda p: p[:, 1] - 1.7 - 1.7 * (fbm(p, 0.6, 9, 3) - 0.45)
    P.append(tear(st, f).T(0, YC - 0.9, zd(FD)))
    for d, x in ((58.5, 4.6), (69.0, 3.8), (77.0, 4.4), (88.0, 4.2)):
        for s in (-1, 1): T.put("cowl", d, s * x, YC, r.uniform(-0.7, 0.7), s=0.95)
    for d in (62.0, 68.5, 80.0, 86.5):                                            # davits: those to starboard stand out of the wreck
        for s in (-1, 1):
            for e in (-2.7, 2.7):
                x = s * (BX + 0.35); k = r.uniform(-0.2, 0.35)
                P.append(tube([(x, YB, zd(d + e)), (x, YC + 1.2, zd(d + e)), (x + s * 0.25, YC + 2.3, zd(d + e) + k * 0.3), (x + s * 1.0, YC + 2.9, zd(d + e) + k), (x + s * 1.8, YC + 2.6, zd(d + e) + k * 1.4)], 0.12, STEEL, seg=6))
    # ── inside A: beams, the saloon, casing, corridors, cabins, bathroom ──
    hole = lambda d: G0 < d < G1 or abs(d - FD) < 2.0
    for yy, w, a, b in ((YB, 8.9, 50.4, 99.4), (YC, BX, 53.6, 92.8)):
        for d in np.arange(a, b, 1.63):
            for x0, x1 in ([(-w, -CX), (CX, w)] if hole(d) else [(-w, 0.0), (0.0, w)]): P.append(bar((x0, yy - 0.03, zd(d)), (x1, yy - 0.03, zd(d)), 0.16, 0.08, DARKS, 2))
    top = YB
    fw = [wall((AX, zd(60.6)), (-AX, zd(60.6)), Y0, top, [(4.0, 1.05, 1.2, 2.1), (11.2, 1.05, 1.2, 2.1)], CREAM)]                                     # after wall of the saloon
    fw += [wall(*(((s * CX, zd(G1 + 0.4)), (s * CX, zd(60.6))) if s > 0 else ((-CX, zd(60.6)), (-CX, zd(G1 + 0.4)))), Y0, top, [((G1 + 0.4 - 75.0) if s > 0 else (75.0 - 60.6), 1.05, 1.0, 2.05)], CREAM) for s in (-1, 1)]
    fw += [wall((-CX, zd(q)), (CX, zd(q)), Y0, top, [], CREAM) for q in (60.8 + 0.4, G1 + 0.4)]
    cabs = [60.6, 64.2, 67.8, 71.4, 75.0, 78.6, 82.2, 85.8]
    for s in (-1, 1):
        dr = [(cabs[i] + cabs[i + 1]) / 2 + (0.9 if i % 2 else -0.9) for i in range(7)] + [91.4]
        x = s * 4.25; p = ((x, zd(96.0)), (x, zd(60.6))) if s > 0 else ((x, zd(60.6)), (x, zd(96.0)))
        fw.append(wall(*p, Y0, top, [((96.0 - q) if s > 0 else (q - 60.6), 1.03, 0.95, 2.05) for q in dr], CREAM))
        fw += [wall((s * 4.25, zd(q)), (s * AX, zd(q)), Y0, top, [], CREAM) for q in cabs[1:]]
        for i in range(7):
            m = (cabs[i] + cabs[i + 1]) / 2; k = 1 if i % 2 else -1
            T.put("bed", m + 0.25 * k, s * 7.0, Y0, 0.0); T.put("bed", m + 0.25 * k, s * 7.0, Y0 + 1.15, 0.0, s=(0.9, 0.6, 0.98))
            T.put("washstand", m - k * 1.45, s * 5.4, Y0, 0.0 if k < 0 else math.pi)
            if s < 0 or i % 3: T.put("lamp", m, s * 5.8, top - 0.05, 0, s=0.85)
            P.append(refine(box(0.8, 1.9, 0.45, WOOD), 1.1).T(s * 4.75 if s > 0 else -4.8, Y0, zd(m + k * 1.5)))
            wx = AX if s > 0 else -4.25
            if r.random() < 0.8: T.put("chair", m, wx - 0.3 - (0.0), Y0 + r.uniform(0.7, 1.7), q=q_side(r.uniform(0, 6.28)))
    fw.append(wall((-AX, zd(92.9)), (AX, zd(92.9)), Y0, top, [(AX, 1.05, 1.1, 2.1)] + [(q, 1.05, 1.0, 2.1) for q in (3.9, 2 * AX - 3.9)], CREAM))
    P.append(corrode(merge(fw), 0.42, 71, cell=1.6, fine=0.8))
    for d, x in ((88.0, 6.4), (90.6, 6.4), (88.0, -6.4)): T.put("liner_bath", d, x, Y0, 0.0)            # the bath-rooms
    for d, x in ((87.0, 5.2), (92.0, 5.6), (91.6, -6.2), (90.4, -6.2)): T.put("liner_basin", d, x, Y0, 0.0 if d > 90 else math.pi)
    for s in (-1, 1):
        for d in (53.4, 57.0): P.append(refine(cyl(0.11, 0.11, top - Y0, CREAM, seg=9), 1.4).T(s * 3.7, Y0, zd(d)))
        P.append(refine(box(0.55, 0.95, 5.2, WOOD), 1.4).T(s * 6.9 if s < 0 else -0.4, Y0, zd(56.4)))                       # sideboards
    for d in (52.4, 55.2, 58.0):                                                    # saloon tables, screwed to the deck; the chairs lie to port
        for x in (-4.9, 2.1): P.append(refine(box(1.0, 0.05, 1.9, WOOD), 1.1).T(x, Y0 + 0.74, zd(d))); P += [cyl(0.06, 0.09, 0.74, STEEL, seg=6).T(x, Y0, zd(d + e)) for e in (-0.6, 0.6)]
    for k in range(15): T.put("chair", r.uniform(51, 60), AX - r.uniform(0.15, 0.55), r.uniform(Y0 + 0.5, YB - 0.5), q=qmul(q_side(r.uniform(0, 6.28)), _q(r.choice([0, 1.5, -1.5]), 0)))
    for d in (52.0, 54.8, 57.6, 59.8): T.put("lamp", d, -1.5, top - 0.05, 0, s=0.85)
    P.append(S.silt(50.3, 60.4, Y0 + 0.1, YB - 0.1, lambda d, y: AX - 0.03, SILT, 72, 0.32)); P += boards(r, 50.6, 60.2, Y0 + 0.3, YB - 0.3, lambda d, y: AX - 0.2, 18)
    for q0, q1 in list(zip(cabs[:-1], cabs[1:])) + [(85.8, 92.8), (93.0, 98.8)]:
        P.append(S.silt(q0 + 0.1, q1 - 0.1, Y0 + 0.08, YB - 0.08, lambda d, y: AX - 0.03, SILT, 73, 0.2)); P += boards(r, q0 + 0.4, q1 - 0.4, Y0 + 0.4, YB - 0.4, lambda d, y: AX - 0.15, 4)
        P.append(S.silt(q0 + 0.1, q1 - 0.1, Y0 + 0.08, YB - 0.5, lambda d, y: -4.28, SILT, 74, 0.1)); P += boards(r, q0 + 0.4, q1 - 0.4, Y0 + 0.4, YB - 0.6, lambda d, y: -4.3, 3)
    P += hanging(r, 51, 98, Y0 + 0.4, YB - 0.2, lambda d, y: -AX + 0.05, 30) + hanging(r, 61, 85, Y0 + 0.6, YB - 0.2, lambda d, y: 4.3, 22)
    # ── inside B: officers forward, the wireless; one long room aft ──
    fb = [wall((BX, zd(q)), (-BX, zd(q)), YB, YC, [(BX - 3.6, 1.05, 1.0, 2.05)] if q < 80 else [(BX + 4.2, 1.05, 1.0, 2.05)], CREAM) for q in (58.0, 60.4, 66.0, 87.0)]
    fb += [wall(*(((s * CX, zd(G1 + 0.2)), (s * CX, zd(G0 - 0.2))) if s > 0 else ((-CX, zd(G0 - 0.2)), (-CX, zd(G1 + 0.2)))), YB, YC, [(7.0, 1.05, 1.0, 2.05)], DARKS) for s in (-1, 1)] + [wall((CX, zd(G0 - 0.2)), (-CX, zd(G0 - 0.2)), YB, YC, [], DARKS)]
    fb += [wall((2.1, zd(FD + 2.1)), (2.1, zd(FD - 2.1)), Y0, YC, [], DARKS), wall((-2.1, zd(FD - 2.1)), (-2.1, zd(FD + 2.1)), Y0, YC, [], DARKS)]
    P.append(corrode(merge(fb), 0.4, 76, cell=1.6, fine=0.8))
    for d, x in ((55.5, 5.0), (55.5, -5.0), (68.5, 5.1), (68.5, -5.1), (90.0, 4.9), (90.0, -4.9)): T.put("bed", d, x, YB, 0.0); T.put("washstand", d + 1.6, x * 0.7, YB, math.pi)
    P.append(refine(box(1.8, 0.85, 0.8, WOOD), 1.0).T(-2.5, YB, zd(54.0))); P.append(S.silt(53.2, 92.8, YB + 0.08, YC - 0.08, lambda d, y: BX - 0.03, SILT, 77, 0.22)); P += boards(r, 54, 92, YB + 0.3, YC - 0.3, lambda d, y: BX - 0.2, 26)
    for d, x, sp in ((63.6, 3.6, 0.4), (90.2, 2.0, 1.2)): T.put("door", d, BX - 0.35, (YB + YC) / 2 - 0.4, q=q_side(sp))
    return P


# ── Between decks in the island: galley, bakery, crew; the casing ────────────
def galley(T, r):
    P = []; yf = lambda d: float(deck_y(d)); W = 5.4
    a, b = 48.3, 100.7
    q = [wall(*(((s * W, zd(b)), (s * W, zd(a))) if s > 0 else ((-W, zd(a)), (-W, zd(b)))), D + 0.02, D + FC + 0.1, [((b - e) if s > 0 else (e - a), 1.08, 1.0, 2.05) for e in (54.0, 60.2, 70.0, 89.0, 96.0)], CREAM) for s in (-1, 1)]
    q += [wall((W, zd(e)), (-W, zd(e)), D + 0.02, D + FC + 0.05, h, CREAM) for e, h in ((57.2, [(W - 3.8, 1.08, 1.0, 2.05)]), (66.0, []), (G0 - 0.3, []), (G1 + 0.3, [(W + 4.0, 1.08, 1.0, 2.05)]), (93.0, [(W - 1.2, 1.08, 1.1, 2.05)]))]
    q += [wall(*(((s * CX, zd(G1 + 0.3)), (s * CX, zd(G0 - 0.3))) if s > 0 else ((-CX, zd(G0 - 0.3)), (-CX, zd(G1 + 0.3)))), D + 0.02, D + FC + 0.05, [(4.0, 1.08, 1.0, 2.05)], DARKS) for s in (-1, 1)]
    P.append(corrode(merge(q), 0.32, 81, cell=1.6, fine=0.8))
    f = lambda d: yf(d) + 0.01
    T.put("range", 88.4, -1.6, f(88), 0.0); T.put("range", 88.4, 1.6, f(88), 0.0); T.put("range", 90.8, 0.0, f(90), math.pi)            # galley, 86–93
    P.append(refine(box(1.0, 0.85, 4.4, STEEL), 1.3).T(-4.6, f(90), zd(90.0))); P.append(refine(box(0.7, 0.8, 3.0, STEEL), 1.3).T(4.7, f(90), zd(90.6)))
    T.put("oven", 98.8, -2.6, f(97), 0.0); T.put("oven", 98.8, 0.1, f(97), 0.0); T.put("oven", 98.8, 2.8, f(97), 0.0)                    # bakery, 93–100: their doors look forward
    P.append(refine(box(1.2, 0.09, 3.0, WOOD), 1.2).T(-4.0, f(95) + 0.8, zd(95.6))); P += [box(0.1, 0.8, 0.1, WOOD).T(-4.0 + u, f(95), zd(95.6 + v)) for u in (-0.5, 0.5) for v in (-1.3, 1.3)]
    P.append(refine(box(0.75, 0.7, 2.2, WOOD), 1.2).T(4.8, f(95), zd(95.2)))                                                             # dough trough
    for s in (-1, 1):                                                                # crew: bunks along the sides
        for d in list(np.arange(50.6, 70, 2.6)) + [88.0, 90.6, 93.2]:
            for h in (0.0, 1.1): T.put("bed", d, s * (float(half(d)) - 0.75), f(d) + h, 0.0, s=(0.85, 0.6, 1.0))
        P += S.frames(48.8, 100.4, lambda d: deck_y(d) + 0.05, lambda d: deck_y(d) + FC - 0.05, 1.6, DARKS, 0.16)[::1]
    for d in (50.4, 53.0, 58.8, 62.0): P.append(refine(box(1.0, 0.05, 1.8, WOOD), 1.1).T(-2.4, f(d) + 0.74, zd(d))); P += [cyl(0.05, 0.07, 0.74, STEEL, seg=6).T(-2.4, f(d), zd(d + e)) for e in (-0.6, 0.6)]
    for d0, d1 in ((48.5, 57.0), (57.4, 65.8), (86.5, 92.8), (93.2, 100.5)):
        P.append(S.silt(d0, d1, lambda d: deck_y(d) + 0.08, lambda d: deck_y(d) + FC - 0.1, lambda d, y: W - 0.03, SILT, 82, 0.28)); P += boards(r, d0 + 0.4, d1 - 0.4, D + 0.5, D + 2.0, lambda d, y: W - 0.18, 8)
    P.append(S.silt(48.5, 100.5, lambda d: deck_y(d) + 0.08, lambda d: deck_y(d) + FC - 0.1, lambda d, y: float(half(d)) - 0.08, SILT, 83, 0.4, 1.1)); P += boards(r, 50, 100, D + 0.5, D + 2.0, lambda d, y: float(half(d)) - 0.35, 26)
    P += hanging(r, 49, 100, D + 0.6, D + 2.3, lambda d, y: -float(half(d)) + 0.15, 26) + hanging(r, 50, 99, D + 0.6, D + 2.3, lambda d, y: -W + 0.06, 20)
    # forecastle and poop: stores
    for a, b, sd in ((1.5, 14.8, 84), (142.2, 153.5, 85)):
        P += S.frames(a, b, lambda d: deck_y(d) + 0.05, lambda d: deck_y(d) + FC - 0.05, 1.6, DARKS, 0.16)
        P.append(S.silt(a + 0.5, b, lambda d: deck_y(d) + 0.08, lambda d: deck_y(d) + FC - 0.1, lambda d, y: float(half(d)) - 0.08, SILT, sd, 0.4, 1.1)); P += boards(r, a + 2, b - 0.5, D + 1.6, D + 3.0, lambda d, y: float(half(d)) - 0.35, 9)
        for d in np.linspace(a + 5, b - 2, 4):
            for j in range(4): P.append(on_side(tube([((0.42 + 0.02 * (j % 2)) * math.cos(q), 0.06 + 0.1 * j, (0.42 + 0.02 * (j % 2)) * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 14)], 0.055, (0.4, 0.34, 0.24), seg=5), float(half(d)) - 0.35, float(deck_y(d)) + r.uniform(0.7, 1.7), zd(d)))
    return P


# ── Boilers and engines ──────────────────────────────────────────────────────
def machinery(T, r):
    import Q25173_wreck as TI
    P = []; W = lambda d, y: float(half(d, y))
    P.append(S.floor(48.2, 100.8, TT, lambda d: W(d, TT) - 0.05, [], DARKS))
    P.append(corrode(S.cross(66.5, TT, D, [(-1.5, 1.5, TT + 0.05, TT + 2.6), (-2.5, 2.5, 6.4, 9.0)], STEEL), 0.2, 91)); P.append(corrode(S.cross(88.5, TT, D, [(-4.4, -3.3, TT + 0.1, TT + 2.2)], STEEL), 0.12, 92))
    for d in np.arange(49.4, 100.5, 1.63):
        for x0, x1 in ([(-W(d, D - .2) + 0.05, -CX), (CX, W(d, D - .2) - 0.05)] if (G0 < d < G1 or abs(d - FD) < 2) else [(-W(d, D - .2) + 0.05, 0), (0, W(d, D - .2) - 0.05)]): P.append(bar((x0, float(deck_y(d)) - 0.04, zd(d)), (x1, float(deck_y(d)) - 0.04, zd(d)), 0.24, 0.1, DARKS, 3))
    P += S.frames(48.6, 100.6, lambda d: TT + 0.1, lambda d: deck_y(d) - 0.1, 1.6, DARKS, 0.24)
    for s in (-1, 1): T.put("boiler", 60.6, s * 2.62, TT + 2.62, math.pi); T.put("boiler", 53.4, s * 2.62, TT + 2.62, 0.0)
    for s in (-1, 1):
        for d in (52.0, 58.0): P.append(refine(box(1.0, 0.7, 0.4, DARKS), 1.2).T(s * 2.62, TT, zd(d)))
        P.append(tube([(s * 2.6, TT + 5.0, zd(61.4)), (s * 2.3, 8.4, zd(62.0)), (s * 0.9, 10.2, zd(FD)), (s * 0.7, D + 1.5, zd(FD))], 0.75, DARKS, seg=10))
        P.append(tube([(s * 2.62, TT + 5.35, zd(57)), (s * 1.6, 8.6, zd(62)), (s * 1.9, 8.4, zd(67)), (s * 2.7, 8.8, zd(71))], 0.17, STEEL, seg=8))
        # the two engines
        e = merge([TI.engine(r, False)] + [bar((-3.5, y - 0.02, z), (3.5, y - 0.02, z), 0.2, 0.12, DARKS, 3) for y in (4.2, 7.1) for z in (-0.9, -2.4, -4.5, -6.6, -8.7, -10.8, -12.9, -15.0, -16.4)]); e.v *= 0.6; P.append(e.T(s * 2.75, TT, zd(70.4))); P.append(tube([(s * 3.0, 2.6, zd(80.6)), (s * 3.05, 2.6, zd(100.8))], 0.2, STEEL, seg=9))
        for d in (84.0, 90.0, 96.0): P.append(refine(box(0.9, 1.0, 0.7, DARKS), 1.2).T(s * 3.05, TT, zd(d))); P.append(lathe([(0.36, -0.1), (0.36, 0.1)], STEEL, seg=12, axis="z").T(s * 3.05, 2.6, zd(d - 1.0)))
        # gratings, rails, stairs
        for y in (5.2, 8.0):
            m = S.floor(69.6, 82.4, y, lambda d: 6.7, [(69.6, 82.4, -4.5, 4.5)], STEEL); m = Mesh(m.v, m.f[(m.v[m.f][:, :, 0].mean(1) * s > 4.5)], m.c); P.append(corrode(m, 0.35, 93 + int(y) + s, cell=1.6, fine=0.8))
            P += [tube([(s * 4.5, y, zd(d)), (s * 4.5 + r.normal(0, 0.05), y + 1.0, zd(d))], 0.028, STEEL, seg=4) for d in np.arange(69.7, 82.5, 1.6)]; P += [tube([(s * 4.5, y + h - 0.05 * (k % 2), zd(69.7 + 1.6 * k)) for k in range(9)], 0.022, STEEL, seg=4) for h in (0.5, 1.0)]
            P += [bar((s * 4.5, y - 0.02, zd(d)), (s * (W(d, y) - 0.1), y - 0.02, zd(d)), 0.16, 0.08, DARKS, 1) for d in np.arange(70.4, 82.4, 2.4)]
        for y0, dd in ((TT, 71.0), (5.2, 76.0)):
            P += [box(0.7, 0.03, 0.22, STEEL).T(s * 5.7, y0 + 0.31 * (k + 1), zd(dd + 0.26 * k)) for k in range(10)] + [tube([(s * 5.7 + e * 0.37, y0, zd(dd - 0.2)), (s * 5.7 + e * 0.37, y0 + 3.4, zd(dd + 2.7))], 0.045, STEEL, seg=4) for e in (-1, 1)]
    P.append(lathe([(0, -2.2), (0.9, -2.15), (1.05, -2.0), (1.05, 2.0), (0.9, 2.15), (0, 2.2)], STEEL, seg=16, axis="z").T(-5.0, 3.3, zd(85.4))); P.append(lathe([(0, -1.6), (0.7, -1.55), (0.8, -1.4), (0.8, 1.4), (0.7, 1.55), (0, 1.6)], STEEL, seg=14, axis="z").T(5.2, 3.2, zd(85.8)))
    for x, y in ((-5.0, 3.3), (5.2, 3.2)): P += [refine(box(1.2, y - TT, 0.35, DARKS), 1.2).T(x, TT, zd(85.6 + e)) for e in (-1.0, 1.0)]
    P.append(refine(box(3.2, 2.0, 0.12, (0.42, 0.4, 0.37)), 1.0).T(0, 5.4, zd(88.2)))                                             # switchboard, its dials
    for k in range(8): P.append(cyl(0.16, 0.16, 0.06, BRONZE, seg=12).R(math.pi / 2, 0, 0).T(-1.3 + 0.37 * k, 6.7 + 0.3 * (k % 2), zd(88.12)))
    P += [refine(box(3.4, 0.1, 0.5, DARKS), 1.2).T(0, 5.3, zd(88.2))]
    for s, y, rad in ((-1, 9.6, 0.14), (-1, 8.9, 0.08), (1, 9.4, 0.12), (1, 7.6, 0.07)):
        ds = np.arange(67, 88.4, 1.7); P.append(tube([(s * (W(d, y) - 0.5), y - 0.05 * abs(math.sin(d)), zd(d)) for d in ds], rad, STEEL, seg=6))
    for s in (-1, 1): P += ladder(s * 3.8, TT, D + 0.2, 88.2, r)
    # the casing over the engines, up to the skylight: only its corners and rungs (its walls are those of the rooms round it)
    for x in (-CX, CX):
        for d in (G0, G1): P.append(refine(box(0.16, YC - D, 0.16, DARKS), 2.0).T(x, D, zd(d)))
    P += ladder(-2.6, 8.0, YC, 78.0, r)
    # everything loose is on the port side: silt, coal, plates, tools
    P.append(S.silt(48.4, 66.3, TT + 0.2, 10.6, lambda d, y: W(d, y) - 0.1, (0.2, 0.18, 0.16), 95, 0.9, 1.0)); P.append(S.silt(66.7, 88.3, TT + 0.2, 10.6, lambda d, y: W(d, y) - 0.1, SILT, 96, 0.8, 1.0)); P.append(S.silt(88.7, 100.8, TT + 0.2, 10.6, lambda d, y: W(d, y) - 0.1, SILT, 97, 0.7, 1.1))
    P += boards(r, 67.5, 87.5, 3.5, 10, lambda d, y: W(d, y) - 0.75, 26, (STEEL, STEEL, WOOD)) + boards(r, 49, 66, 3.5, 10, lambda d, y: W(d, y) - 0.85, 14, (STEEL, DARKS))
    for k in range(9):
        d, y = r.uniform(68, 87), r.uniform(4, 9.5); p = refine(torn_plate(r.uniform(1.0, 2.4), r.uniform(0.7, 1.4), STEEL, 960 + k, 0.4, 1), 1.0); P.append(on_side(p, W(d, y) - 0.9, y, zd(d), r.uniform(0, 6)))
    P += hanging(r, 67, 88, 5, 10.5, lambda d, y: -W(d, y) + 0.25, 24)
    return P


# ── The holds and their cargo ────────────────────────────────────────────────
def holds(T, r):
    P = []; W = lambda d, y: float(half(d, y)) - 0.06
    for i, ((a, b), (h0, h1)) in enumerate(zip(HOLDS, HATCHES)):
        P.append(corrode(S.floor(a, b, TW, lambda d: W(d, TW), [(h0, h1, HHW)], DARKS), 0.2, 101 + i, fine=1.3)); P.append(S.floor(a, b, TT, lambda d: W(d, TT), [], DARKS))
        for d in np.arange(math.ceil(a / 1.6) * 1.6 + 0.01, b, 1.6):
            for yf in (float(deck_y(d)), TW):
                w = W(d, yf - 0.3)
                for x0, x1 in ([(-w, -HHW), (HHW, w)] if h0 <= d <= h1 else [(-w, 0.0), (0.0, w)]):
                    if x1 - x0 > 0.3: P.append(bar((x0, yf - 0.03, zd(d)), (x1, yf - 0.03, zd(d)), 0.24, 0.11, DARKS, 2))
        P += S.frames(a + 0.4, b - 0.2, lambda d: TT + 0.1, lambda d: deck_y(d) - 0.1, 1.6, DARKS, 0.24)
        for yf in (float(deck_y((h0 + h1) / 2)), TW):
            for s in (-1, 1): P.append(bar((s * HHW, yf - 0.02, zd(h0)), (s * HHW, yf - 0.02, zd(h1)), 0.42, 0.16 * s, DARKS, 4))
            for q in (h0, h1): P.append(bar((-HHW, yf - 0.02, zd(q)), (HHW, yf - 0.02, zd(q)), 0.38, 0.14, DARKS, 3))
        for q in (h0 + 0.1, h1 - 0.1):
            for s in (-1, 1):
                for y0, y1 in ((TT, TW - 0.3), (TW, float(deck_y(q)) - 0.35)): P.append(tube([(s * (HHW + 0.25), y0, zd(q)), (s * (HHW + 0.25) + r.normal(0, 0.05), (y0 + y1) / 2, zd(q)), (s * (HHW + 0.25), y1, zd(q))], 0.1, STEEL, seg=7))
        P += ladder(-2.6, TT, float(deck_y(h1)) + 0.7, h1 - 0.3, r)
        P.append(S.silt(a + 0.15, b - 0.15, TT + 0.15, TW - 0.12, lambda d, y: W(d, y), SILT, 111 + i, 0.75, 1.0)); P.append(S.silt(a + 0.15, b - 0.15, TW + 0.1, lambda d: deck_y(d) - 0.15, lambda d, y: W(d, y), SILT, 121 + i, 0.6, 1.0))
        P += boards(r, h0, h1, TW + 0.4, D - 0.6, lambda d, y: W(d, y) - 0.45, 12, (WOOD,)) + boards(r, h0, h1, TT + 1.5, TW - 0.5, lambda d, y: W(d, y) - 0.6, 7, (WOOD,)) + hanging(r, a + 1, b - 1, TT + 2, D - 0.4, lambda d, y: -W(d, y) + 0.2, 14)
    # bulkheads; doorways cut between the holds at both levels
    for d, hs in ((15.0, []), (30.5, [(4.6, 6.4, TW + 0.15, TW + 2.6), (-6.0, -4.6, TW + 0.15, TW + 2.4)]), (48.0, []), (101.0, []), (115.5, [(4.4, 6.6, TW + 0.15, TW + 2.7), (-6.4, -4.6, TW + 0.15, TW + 2.5)]), (129.5, [(4.2, 6.0, TW + 0.15, TW + 2.6)]), (142.0, [])):
        P.append(corrode(S.cross(d, max(TT, float(yb_of(d)) + 0.4), float(deck_y(d)), hs, STEEL), 0.12 if hs else 0, 131 + int(d), cell=2.4))
        w = W(d, D - 1)
        for x in np.arange(-w + 0.6, w - 0.3, 0.95):
            ylo = next((y for y in np.arange(TT, D, 0.3) if W(d, y) > abs(x) + 0.3), None)
            if ylo is None or any(x0 - 0.15 < x < x1 + 0.15 for x0, x1, _, _ in hs): continue
            for e in ((1,) if d in (15.0, 101.0) else (-1,) if d in (48.0, 142.0) else (-1, 1)):
                z = zd(d); P.append(Mesh([(x, ylo, z), (x, float(deck_y(d)) - 0.1, z), (x, ylo, z - e * 0.16), (x, float(deck_y(d)) - 0.1, z - e * 0.16)], [(0, 1, 3), (0, 3, 2)], DARKS))

    def bombs(d0, d1, y0, y1, x0, keep=1.0, rows=2):
        """Tier upon tier, settled against the port side: the tiers that can be seen, over those that cannot."""
        for j, y in enumerate(np.arange(y0 + 0.2, y1 - 0.12, 0.355)):
            for k, d in enumerate(np.arange(d0 + 0.8, d1 - 0.5, 1.38)):
                lim = W(d, y) - 0.25; x = x0 + 0.35 * math.sin(d * 0.5 + y) * 0.4
                if x > lim: continue
                for i in range(rows):
                    if i == 0 and r.random() > keep * 0.8: continue
                    q = qmul(_q(r.normal(0, 0.035) + (math.pi if (j + k) % 2 else 0), 1), qmul(_q(r.normal(0, 0.03), 0), _q(r.uniform(0, 6.28), 2)))
                    T.put("bomb", d + r.normal(0, 0.04), min(x + 0.35 * i + r.normal(0, 0.03), lim), y + 0.1 * (i % 2), q=q, s=1.0)
        ds = np.linspace(d0 + 0.1, d1 - 0.1, 8); ys = np.linspace(y0 + 0.02, y1 - 0.1, 5); v = [(min(x0 + 0.35 * rows + 0.02, W(d, y) - 0.05), y, zd(d)) for d in ds for y in ys]
        P.append(Mesh(v, [t for a in range(7) for c in range(4) for e in [a * 5 + c] for t in ((e, e + 1, e + 5), (e + 1, e + 6, e + 5))], (0.12, 0.11, 0.09)))
    def loose(n, d0, d1, y0, y1, depth):
        for _ in range(n):
            d, y = r.uniform(d0, d1), r.uniform(y0, y1); T.put("bomb", d, W(d, y) - depth, y, q=qmul(q_side(r.uniform(0, 6.28)), _q(r.normal(0, 0.12), 0)))
    # hold 1: tyres and coils of cable forward, bombs aft
    for k in range(16): T.put("tyre", 16.6 + 0.62 * (k % 8), W(16.6 + 0.62 * (k % 8), 9.4) - 0.75 - 0.22 * (k // 8), 8.0 + 1.1 * (k // 8) + r.normal(0, 0.1), q=qmul(q_side(r.uniform(0, 6)), _q(r.normal(0, 0.15), 0)))
    for d in np.arange(17.0, 20.4, 0.21): T.put("tyre", d, r.normal(2.4, 0.05), TT + 0.95 + 0.6, q=_q(math.pi / 2, 0))
    for k, (d, y) in enumerate(((17.6, 3.2), (19.2, 4.4), (17.4, 5.6), (22.0, 7.6), (24.6, 8.4), (27.4, 7.6), (29.2, 8.8))): T.put("reel", d, W(d, y) - 0.95, y, q=qmul(q_side(r.uniform(0, 6)), _q(r.choice([0, 1.45]), 2)))
    bombs(20.8, 30.2, TT, TW, 1.6)
    # hold 2: cement, wine, bombs
    for d0, d1, y0, y1, x0 in ((31.2, 38.5, TT + 0.3, TW - 0.4, 2.6), (34.0, 40.5, TW + 0.1, D - 0.4, 5.6)):         # sacks set hard, in the shape of their stack
        for y in np.arange(y0, y1, 0.26):
            for d in np.arange(d0, d1, 0.72):
                x = x0 + 0.5 * math.sin(d * 0.8) + 0.35 * math.sin(y * 2.1)
                for e in (0.0, 0.46):
                    if x + e < W(d, y) - 0.3 and r.random() < 0.94: T.put("cement", d + r.normal(0, 0.05), x + e, y, r.normal(math.pi / 2, 0.1), r.normal(0, 0.05), r.normal(0, 0.06), s=(1.12, 2.0, 1.06))
        ds = np.linspace(d0 - 0.3, d1, 7); ys = np.linspace(y0, y1, 5); P.append(Mesh([(min(x0 + 0.75 + 0.5 * math.sin(d * 0.8), W(d, y) - 0.05), y, zd(d)) for d in ds for y in ys], [t for a in range(6) for c in range(4) for e in [a * 5 + c] for t in ((e, e + 1, e + 5), (e + 1, e + 6, e + 5))], (0.4, 0.38, 0.34)))
    for k in range(34):
        d, y = 42.6 + r.normal(0, 1.7), 8.6 + r.normal(0, 0.8); q = q_side(r.choice([0, math.pi / 2]) + r.normal(0, 0.12)); T.put("wine", d, W(d, y) - 0.5 - 0.34 * int(r.random() < 0.35) * (abs(d - 42.6) < 1.3), min(max(y, TW + 0.4), D - 0.4), q=qmul(q, _q(r.choice([0, 0, 1.57]), 0)))
    bombs(39.4, 47.6, TT, TW, 1.9)
    # hold 3: the three cars on the starboard side of the 'tween deck, one behind another; timber and steel bars below
    for d, dx in ((103.75, 0.0), (108.3, 0.08), (112.8, -0.05)): T.put("fiat", d, -6.0 + dx, TW + 0.02, r.normal(0, 0.03), 0, r.normal(0, 0.015))
    for k in range(34): d = 108 + r.normal(0, 0.4); y = TT + 0.6 + 0.13 * k; P.append(refine(box(0.24, 0.12, r.uniform(4.5, 6.5), WOOD), 2.2).R(0, r.normal(0, 0.03), 0).T(W(d, y) - 0.75 - 0.2 * (k % 3) - 0.3 * math.sin(k * 0.5) ** 2, y, zd(d)))
    for k in range(26): P.append(tube([(3.3 + 0.1 * (k % 5) + r.normal(0, 0.03), TT + 0.5 + 0.12 * k * 0.8, zd(102.2 + r.normal(0, 0.1))), (3.3 + 0.1 * (k % 5) + r.normal(0, 0.05), TT + 0.45 + 0.12 * k * 0.8, zd(105.0))], 0.035, STEEL, seg=4))
    for k in range(60): d, y = 112.6 + r.normal(0, 1.1), 3.6 + r.normal(0, 0.9); T.put("cement", d, W(d, y) - 0.7 - 0.25 * r.random(), y, q=qmul(q_side(r.uniform(0, 6.28)), _q(r.normal(0, 0.2), 0)))
    # holds 4 and 5: bombs in both levels
    bombs(116.0, 129.0, TT, TW, 1.4); bombs(116.0, 128.6, TW, D - 0.5, 5.4); bombs(130.0, 141.0, TT + 1.2, TW, 1.2); bombs(130.2, 141.0, TW, D - 0.4, 4.6)
    loose(9, 104, 114, TW + 0.6, D - 0.5, 0.85); loose(10, 118, 128, TW + 0.5, D - 0.6, 0.0 + 3.9); loose(8, 22, 29, TW + 0.6, D, 0.8)
    return P


# ── On the sand: the funnel, masts, boats and what the holds spilled ─────────
def seabed(T, r, side):
    """side: x on the seabed from which it is clear of the ship (her decks face +x). -> loose mesh (seabed coordinates)."""
    P = []
    f = refine(cyl(2.6, 2.5, 11.0, (0.2, 0.17, 0.15), seg=26, sx=0.74, caps=False), 0.9); g = lambda p: np.maximum(eaten(p, 141, 0.55) * 6, np.maximum(p[:, 1] - 10.2, 0.5 - p[:, 1]) + 1.5 * (fbm(p, 0.6, 142, 3) - 0.5))
    crumple(f, 0.5, 0.25, 51); f.v[:, 0] *= 0.8; f = tear(f, g); fl = [f] + [tear(refine(lathe([(2.0, 0), (2.09, 0.08), (2.0, 0.16)], STEEL, seg=26), 0.9).T(0, y, 0), lambda p: eaten(p, 143, 0.5) * 6) for y in ()]
    P.append(merge(fl).R(0, 0, -math.pi / 2).R(0, 0.25, 0).T(side + 0.8, 1.5, zd(66.5)))
    for k, (d, ln) in enumerate(((31.0, 21.0), (116.0, 19.0))):                    # masts, with their tops and crosstrees
        m = merge([refine(cyl(0.42, 0.22, ln, STEEL, seg=10, caps=False), 2.0), lathe([(0.7, 0), (0.72, 0.05), (0.72, 0.9), (0.68, 0.9), (0.68, 0.05), (0, 0.05)], STEEL, seg=12).T(0, ln * 0.55, 0), refine(box(3.4, 0.22, 0.3, STEEL), 1.2).T(0, ln * 0.62, 0)])
        crumple(m, 0.12, 0.4, 60 + k); P.append(m.R(0, 0, -math.pi / 2 + 0.05).R(0, 0.2 * (1 - 2 * k), 0).T(side - 3.0, 0.7, zd(d)))
        for s in (-1, 1): P.append(tube([(side - 1.5, 1.2, zd(d + s * 2)), (side + 6, 0.2 + 0.1, zd(d + s * 4)), (side + 13, 0.08, zd(d + s * 3))], 0.03, DARKS, seg=4))
    for k, (d, dx, yaw) in enumerate(((122.0, 9.0, 0.5), (131.0, 14.0, -0.3))):    # two lifeboats: open shells with their ribs and thwarts
        n = 15; t = np.linspace(-1, 1, n); bt = []
        a = np.linspace(-math.pi / 2, math.pi / 2, 11); v = [(1.25 * (1 - abs(u) ** 2.6) ** 0.7 * math.sin(q), 1.0 - 1.0 * math.cos(q) ** 0.8 * (1 - 0.5 * abs(u) ** 3) + 0.25 * u * u, 4.1 * u) for u in t for q in a]
        m = Mesh(v, [w for i in range(n - 1) for j in range(10) for c in [i * 11 + j] for w in ((c, c + 1, c + 11), (c + 1, c + 12, c + 11))], (0.5, 0.45, 0.36)); bt.append(tear(refine(m, 0.7), lambda p: eaten(p, 151 + k, 0.4, 0.8) * 6, crumbs=0.3))
        bt += [tube([(1.2 * (1 - abs(u) ** 2.6) ** 0.7 * math.sin(q), 1.03 - 0.96 * math.cos(q) ** 0.8 + 0.25 * u * u, 4.1 * u) for q in a[::2]], 0.03, WOOD, seg=4) for u in np.linspace(-0.85, 0.85, 9)] + [box(2.1 * (1 - abs(u) ** 2.6) ** 0.7, 0.05, 0.25, WOOD).T(0, 0.85, 4.1 * u) for u in (-0.6, -0.25, 0.15, 0.55)]
        P.append(merge(bt).R(0, 0, 0.35 * (1 - 2 * k)).R(0, yaw, 0).T(side + dx, -0.1, zd(d)))
    for k in range(34):
        p = refine(torn_plate(r.uniform(1.0, 3.8), r.uniform(0.8, 2.5), WHITE if r.random() < 0.6 else BLACK, 160 + k, r.uniform(0.2, 0.9), 1), 1.4); P.append(p.R(r.uniform(-0.3, 0.3), r.uniform(0, 6.28), r.uniform(-0.3, 0.3)).T(side + abs(r.normal(0, 7)), 0.15, zd(r.uniform(50, 100) if k < 24 else r.uniform(10, 150))))
    for k in range(22): P.append(bent_frame(r.uniform(1.5, 5), r.uniform(-1.2, 1.2), DARKS, 200 + k).R(r.uniform(-0.3, 0.3), r.uniform(0, 6.28), 0).T(side + abs(r.normal(0, 7)), 0.1, zd(r.uniform(12, 145))))
    for k in range(30): P.append(box(r.uniform(1.0, 2.6), 0.07, 0.3, WOOD).R(r.normal(0, 0.06), r.uniform(0, 6.28), r.normal(0, 0.06)).T(side + abs(r.normal(0, 5)), 0.1, zd(r.choice([23, 40, 108, 123, 135]) + r.normal(0, 4))))
    hp = place(np.array([[float(half(3.2, 9.5)) + 0.1, 9.2, zd(3.2)]]))[0]         # the port chain, out of its hawse to the sand ahead
    import Q25173_wreck as TI
    P.append(TI.chain([hp, hp + [0.8, -hp[1] * 0.6, 1.5], [hp[0] + 1.6, 0.16, hp[2] + 4.0], [hp[0] + 2.5, 0.12, hp[2] + 14.0], [hp[0] + 1.0, 0.12, hp[2] + 24.0]]))
    return merge(P)


def spill(r, side):
    """Bombs, cases, tyres that fell out of the holds: (kind, position on the seabed, turn, scale)."""
    E = []
    for _ in range(70):
        d = r.choice([22.0, 40.0, 123.0, 123.0, 135.0, 135.0]) + r.normal(0, 3.2); E.append(("bomb", (side + abs(r.normal(0, 3.6)) - 0.6, 0.13, zd(d)), qmul(_q(r.uniform(0, 6.28), 1), _q(r.normal(0, 0.14), 0)), 1.0))
    for _ in range(12): E.append(("wine", (side + abs(r.normal(0, 3)), 0.0, zd(40 + r.normal(0, 3))), qmul(_q(r.uniform(0, 6.28), 1), _q(r.choice([0, 0.2, 1.6]), 0)), 1.0))
    for _ in range(9): E.append(("tyre", (side + abs(r.normal(0, 3)), 0.08, zd(20 + r.normal(0, 3))), qmul(_q(r.uniform(0, 6.28), 1), _q(r.normal(0, 0.15), 0)), 1.0))
    for _ in range(26): E.append(("cement", (side + abs(r.normal(0, 2.4)), 0.0, zd(37 + r.normal(0, 3))), qmul(_q(r.uniform(0, 6.28), 1), _q(r.normal(0, 0.15), 0)), 1.0))
    for d, x in ((92.0, 6.0), (57.0, 10.0)): E.append(("cowl", (side + x, 0.3, zd(d)), qmul(_q(r.uniform(0, 6.28), 1), _q(1.5, 0)), 0.95))
    return E


def wreck():
    """-> hull, inside, on the seabed (meshes, already lying there), the instanced things (call .out)."""
    r = np.random.default_rng(1940); T = Things(L, place, _q(-LIST, 2), ("winch", "anchor", "capstan", "bitts", "cowl", "porthole"))
    keep = lambda P: merge([p for p in P if p is not None and len(p.f)])
    out = keep(outside(T, r)); up = keep(houses(T, r)); ins = keep(galley(T, r) + machinery(T, r) + holds(T, r))
    v = place(out.v); _LIFT[1] = -np.percentile(v[:, 1], 0.6) - 1.3; _LIFT[0] = -0.5 * (v[:, 0].min() + v[:, 0].max())
    for m in (out, up, ins): m.v = place(m.v)
    side = float(place(np.array([[AX * 0.6, YC, zd(74)]]))[0][0]) + 1.5
    debris = seabed(T, r, side); E = spill(r, side)
    print("out", len(out.f), "houses", len(up.f), "in", len(ins.f), "debris", len(debris.f), "side", round(side, 1), "lift", np.round(_LIFT, 2))
    return out, up, ins, debris, T, E


def fiat(K):
    """The car on its wheels."""
    import cargokit as CK
    w = K.part("car_wheel"); Q = [K.part("fiat")]
    for z in (1.42, -1.42): Q += [w.copy().T(0.62, 0.34, z), w.mirror().T(-0.62, 0.34, z)]
    return CK.join(Q)


def things(K, T, E):
    from scenekit import instances
    out = T.out(K, {"fiat": fiat(K)}); by = {}
    for k, p, q, s in E: by.setdefault(k, []).append((p, q, s))
    for k, G in by.items(): out.append((f"debris_{k}", K.part(k), instances(np.array([g[0] for g in G], float), rot=np.array([g[1] for g in G]), scale=np.array([np.ones(3) * g[2] for g in G]))))
    return out
