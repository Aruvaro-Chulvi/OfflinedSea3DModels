"""
The bow section of the RMS Titanic as it lies today: plated hull, decks eaten by rust, officers' quarters, and the
rooms round the shaft of the forward grand staircase (boat deck to D deck), which can be explored. Used by
Q25173_titanic.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After the published descriptions of the wreck: the staircase itself has gone and its shaft is open from the dome down
to D deck; carved columns, some panelling, leaded windows and light fittings remain in the reception room; the outer
wall of the captain's quarters has fallen and his bath is in view; the telemotor stands alone on the bridge; the foremast
lies back over the well deck; the decks have collapsed on each other towards the break, where boilers can be seen.
The deck heights follow the published ones (keel to C deck 19.6 m, B 22.3, A 25.0, boat deck 27.9). The cabins, their
furniture, pipes and the exact place of each thing are a reasonable reconstruction, not a survey.

Coordinates while building: d = metres from the stem, x (+ = port), y over the keel; place() lays it on the seabed.
"""
from __future__ import annotations

import math

import numpy as np

from meshkit import Mesh, merge, box, cyl, lathe, grid, tube, sstep, fbm, noise3, crumple
from wreckkit import weld, refine, tear, strakes, eaten, wall, house, sheet, railing, rng_hash, torn_plate, bent_frame
import cargokit as CK

L, B, WL = 269.1, 28.2, 10.5
C_, B_, A_, BOAT = 19.6, 22.3, 25.0, 27.9                  # decks over the keel
D_, E_, F_, G_, TT = 16.6, 13.9, 11.2, 8.4, 1.6
BREAK = 141.0
DROP, TIP = math.atan(13.5 / 143.0), -15.5                 # how the bow points down, and how deep the keel is under its stem
BLACK, RED, WHITE = (0.09, 0.085, 0.085), (0.4, 0.12, 0.08), (0.6, 0.56, 0.48)
DECK, STEEL, DARKS = (0.36, 0.31, 0.25), (0.36, 0.33, 0.3), (0.22, 0.19, 0.17)
WOOD, SILT, CREAM, BRONZE = (0.34, 0.24, 0.15), (0.52, 0.48, 0.4), (0.62, 0.57, 0.47), (0.55, 0.42, 0.2)

ZA, ZB = 78.5, 104.0                                       # the rooms that can be explored: from 78.5 to 104 m from the stem
SX, S0, S1 = 3.5, 87.2, 94.6                               # the shaft of the staircase
LX, L0, L1 = 6.6, 84.6, 97.2                               # its landings
DOOR = (1, 88.4, 2.0, 2.25)                                # the open gangway door on D deck: (side, d, width, height)

zd = lambda d: L / 2 - d
dist = lambda p: L / 2 - p[:, 2]
sheer = lambda d: C_ * 0.03 * (1 - 2 * np.asarray(d, float) / L) ** 2
_q = lambda a, i: np.array([math.sin(a / 2) if k == i else 0.0 for k in range(3)] + [math.cos(a / 2)])


def qmul(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


# ── The shape of the hull ────────────────────────────────────────────────────
def w_of(d):
    u = np.clip(np.asarray(d, float) / L / 0.22, 0, 1)
    return np.maximum(np.sin(u * math.pi / 2) ** 1.25, 0.004)


def rise_of(d):
    """The forefoot: an upright stem, rounded only at its foot."""
    return np.where(np.asarray(d) < 2.2, 9.0 * ((2.2 - np.minimum(d, 2.2)) / 2.2) ** 5, 0.0)


def half(d, y=None):
    """Half width at the height y (at the deck if None). The bow flares: the lower, the finer."""
    w = w_of(d)
    if y is None:
        return B / 2 * w
    yb = rise_of(d)
    u = np.clip((np.asarray(y, float) - yb) / (C_ + sheer(d) - yb), 0, 1)
    return B / 2 * w * (1 - (1 - u) ** (2.2 + 6.0 * w ** 3))


ROWS = np.array([0, 1.4, 3.2, 5.1, 7.0, 8.9, 10.8, 12.7, 14.6, 16.4, 18.1, 19.6, 21.0, 22.3])       # the edges of the plate rows
PL = 9.1                                                    # length of a plate


def skin(d, y, side):
    """Half width of the shell at each point, plate by plate: laps, dents."""
    d, y, side = np.broadcast_arrays(np.asarray(d, float), np.asarray(y, float), np.asarray(side, float))
    y0 = y - sheer(d)
    row = np.clip(np.searchsorted(ROWS, y0, "right") - 1, 0, len(ROWS) - 2)
    u = np.clip((y0 - ROWS[row]) / (ROWS[row + 1] - ROWS[row]), 0, 1); q = (d + PL / 2 * (row % 2)) / PL
    n = np.floor(q).astype(np.int64); h = rng_hash(row, n, side.astype(np.int64))
    belly = np.sin(u * math.pi) * np.sin((q - n) * math.pi)
    frame = np.sin(d / 0.91 * math.pi) ** 2
    o = 0.075 * (row % 2) + 0.05 * (h - 0.5) - 0.3 * belly * np.maximum(0, h - 0.4) - 0.045 * frame * belly
    x = half(d, np.minimum(y, C_ + sheer(d)))
    return x + o * np.minimum(1, x / 1.5)


def past(p):
    """How far beyond the break each point is (m): the decks are pulled back more than the bottom."""
    y = p[:, 1]
    return dist(p) - BREAK + 7.0 * sstep(9, 24, y) + strakes(p, 4, amp=2.8) + 1.4 * np.sin(p[:, 0] * 0.45 + y * 0.3)


def sagging(v):
    """What the collapse did, for any point: the decks pressed together towards the break, the soft unevenness everywhere."""
    d, y = L / 2 - v[:, 2], v[:, 1]
    k = sstep(108, 139, d)
    out = v.copy()
    out[:, 1] -= k * np.maximum(y - 9.0, 0) * (0.40 + 0.10 * np.sin(v[:, 0] * 0.25 + d * 0.2))
    edge = np.clip(np.abs(v[:, 0]) / (B / 2), 0, 1.05)
    out[:, 0] += np.sign(v[:, 0]) * k * sstep(9, 24, y) * edge ** 3 * 1.7                                   # the sides pushed out
    w = (0.12 + 1.0 * k + 1.2 * sstep(132, 141, d)) * np.where((d > ZA - 4) & (d < ZB + 2), 0.4, 1.0)
    for c in (0, 1, 2):
        out[:, c] += (fbm(v, 0.13, 60 + c, 2) - 0.5) * 2 * w * (0.5 if c == 1 else 0.8)
    return out


def place(v):
    """Ship coordinates -> where it lies: centred, the stem ploughed into the mud."""
    v = np.asarray(v, float).copy(); v[:, 2] -= zd(71.5)
    s, c = math.sin(DROP), math.cos(DROP)
    y, z = v[:, 1].copy(), v[:, 2].copy()
    v[:, 1] = y * c - z * s + TIP + 71.5 * s; v[:, 2] = y * s + z * c
    return v


def corrode(m, rot, seed, cell=2.4, fine=1.0, thick=0.05, cut=None, where=None, brk=True, size=0.55, edge=0.5):
    """A skin of steel with its rust holes, cut by `cut` (fields: positive = away) and by the break."""
    m = weld(m)
    if not len(m.f):
        return m
    much = lambda p: rot * (where(p) if where else 1.0)
    hole = lambda p: eaten(p, seed, much(p), size) * 6 if rot else np.full(len(p), -9.0)
    far = brk and dist(m.v).max() > 124
    f = lambda p: np.maximum.reduce([hole(p)] + ([past(p)] if far else []) + ([cut(p)] if cut else []))
    m = refine(m, cell)
    m = refine(m, fine, lambda p: np.abs(f(p)) < 0.45)
    if cut and edge < 1:
        m = refine(m, fine * edge, lambda p: np.abs(cut(p)) < 0.3)
    return tear(m, f, thick=thick)


def rect(d0, d1, x0, x1):
    """A field: positive inside the rectangle (seen from above)."""
    return lambda p: np.minimum(np.minimum(dist(p) - d0, d1 - dist(p)), np.minimum(p[:, 0] - x0, x1 - p[:, 0]))


def both_(*fs):
    return lambda p: np.maximum.reduce([f(p) for f in fs])


def floor(a, b, y, hw, holes=(), col=DECK):
    """A deck from a to b with exact square holes [(d0, d1, half width)]; y a number (over the keel, sheer added)."""
    ds = sorted({a, b} | {q for h in holes for q in h[:2] if a < q < b})
    st = [ds[0]]
    for p, q in zip(ds[:-1], ds[1:]):
        n = max(1, round((q - p) / 2.4)); st += [p + (q - p) * (k + 1) / n for k in range(n)]
    ws = sorted({h[2] for h in holes})
    cols = [-9e9] + [-w for w in ws[::-1]] + ws + [9e9] if ws else [-9e9, 0.0, 9e9]
    v, f = [], []
    for d in st:
        h = float(hw(d)); v += [(max(-h, min(h, x)), y + float(sheer(d)), zd(d)) for x in cols]
    n = len(cols)
    for i in range(len(st) - 1):
        for j in range(n - 1):
            dm, xm = (st[i] + st[i + 1]) / 2, (max(cols[j], -50) + min(cols[j + 1], 50)) / 2
            if any(h[0] < dm < h[1] and abs(xm) < h[2] for h in holes):
                continue
            q = i * n + j; f += [(q, q + 1, q + n), (q + 1, q + n + 1, q + n)]
    return Mesh(v, f, col)


def bar(a, b, h, w, col, n=1):
    """An angle bar from a to b: a web h deep and a flange w wide along the bottom."""
    a, b = np.asarray(a, float), np.asarray(b, float); t = np.linspace(0, 1, n + 1)[:, None]; p = a + (b - a) * t
    s = np.cross(b - a, [0, 1, 0]); s /= np.linalg.norm(s); m = n + 1; i = np.arange(n)
    v = np.vstack([p, p - [0, h, 0], p - [0, h, 0] + s * w])
    return Mesh(v, np.vstack([np.stack([i, i + 1, m + i + 1], 1), np.stack([i, m + i + 1, m + i], 1), np.stack([m + i, m + i + 1, 2 * m + i + 1], 1), np.stack([m + i, 2 * m + i + 1, 2 * m + i], 1)]), col)


def cross(d, y0, y1, holes=(), col=STEEL, hw=None, cell=1.6):
    """A bulkhead across the ship at d, between two heights, reaching the sides."""
    ys = np.linspace(y0, y1, max(2, round((y1 - y0) / cell) + 1)); v, f = [], []; n = 11
    for y in ys:
        h = float(half(d, y)) - 0.05 if hw is None else hw
        v += [(x, y, zd(d)) for x in np.linspace(-h, h, n)]
    for i in range(len(ys) - 1):
        for j in range(n - 1):
            q = i * n + j; f += [(q, q + 1, q + n), (q + 1, q + n + 1, q + n)]
    m = Mesh(v, f, col)
    if holes:
        g = lambda p: np.maximum.reduce([np.minimum(np.minimum(p[:, 0] - x0, x1 - p[:, 0]), np.minimum(p[:, 1] - a, b - p[:, 1])) for x0, x1, a, b in holes])
        m = tear(refine(m, 0.45, lambda p: np.abs(g(p)) < 0.4), g, thick=0.05)
    return m


class Things:
    """The repeated pieces with baked detail (cargokit.LINER), in ship coordinates."""

    def __init__(self, lay=None, turn=None):
        self.I = {}; self.lay = lay or (lambda p: place(sagging(p))); self.turn = _q(DROP, 0) if turn is None else turn

    def put(self, kind, d, x, y, yaw=0.0, rx=0.0, rz=0.0, s=1.0, bend=True, q=None):
        q = qmul(_q(yaw, 1), qmul(_q(rx, 0), _q(rz, 2))) if q is None else q
        self.I.setdefault(kind, []).append((x, y, zd(d), q, s, bend))

    def out(self, K):
        from scenekit import instances
        tilt = self.turn; res = []
        for k, E in self.I.items():
            p = np.array([e[:3] for e in E]); p = self.lay(p)
            base, _, side = k.partition(":")
            part = K.part(base)
            sc = np.array([np.ones(3) * e[4] if np.isscalar(e[4]) else e[4] for e in E], float)
            res.append((("fittings_" if base in OUTSIDE else "cargo_") + base, part, instances(p, rot=np.array([qmul(tilt, e[3]) for e in E]), scale=sc)))
            print(base, len(E), "x", len(part.f))
        return res


OUTSIDE = {"boiler", "crane", "winch", "anchor", "capstan", "bitts", "cowl", "telemotor", "porthole", "window"}       # seen from afar


def facing(n):
    """The turn that takes +z to the direction n, keeping upright."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    return qmul(_q(math.atan2(n[0], n[2]), 1), _q(-math.asin(np.clip(n[1], -1, 1)), 0))


def shell(T):
    """Both sides up to B deck, with the well deck's gap, the open gangway door and its portholes."""
    ds = np.r_[np.arange(0.02, 40, 1.15), np.arange(40, 146.1, 1.52)]
    ys = [0.0]
    for a, b in zip(ROWS[:-1], ROWS[1:]):
        ys += [a + 0.02, b - 0.02] if b < 9 else [a + 0.02, (a + b) / 2, b - 0.02]
    ys = np.array(ys[1:]); n = len(ys); P = []
    for s in (-1, 1):
        D_g, Y = np.meshgrid(ds, ys, indexing="ij"); Y = Y + sheer(D_g)
        rise = rise_of(D_g); Y = np.maximum(Y, rise)
        X = skin(D_g, Y, s) * s
        v = np.stack([X.ravel(), Y.ravel(), zd(D_g).ravel()], 1)
        i, j = np.meshgrid(np.arange(len(ds) - 1), np.arange(n - 1), indexing="ij"); q = (i * n + j).ravel()
        f = np.vstack([np.stack([q, q + n, q + 1], 1), np.stack([q + 1, q + n, q + n + 1], 1)]) if s > 0 else np.vstack([np.stack([q, q + 1, q + n], 1), np.stack([q + 1, q + n + 1, q + n], 1)])
        m = Mesh(v, f)
        dv, yv = D_g.ravel(), (Y - sheer(D_g)).ravel()
        row = np.clip(np.searchsorted(ROWS, yv, "right") - 1, 0, len(ROWS) - 2); pn = np.floor((dv + PL / 2 * (row % 2)) / PL).astype(np.int64)
        base = np.where((yv < WL)[:, None], RED, np.where((yv > 19.7)[:, None], np.array(WHITE) * 0.8, BLACK))
        h = rng_hash(pn, row, np.full(len(row), s + 7)); m.c = base * (0.78 + 0.45 * h)[:, None] * np.where((h > 0.78)[:, None], (1.25, 0.95, 0.75), 1.0)
        well = lambda p: np.minimum(np.minimum(dist(p) - 39.2, 58.0 - dist(p)), p[:, 1] - sheer(dist(p)) - C_ - 1.1 - 0.18 * (fbm(p, 0.8, 9, 2) - 0.5))
        cuts = [well]
        if s == DOOR[0]:
            cuts.append(lambda p: np.minimum(DOOR[2] / 2 - np.abs(dist(p) - DOOR[1]), np.minimum(p[:, 1] - D_ - sheer(DOOR[1]) - 0.03, D_ + sheer(DOOR[1]) + DOOR[3] - p[:, 1])))
        P.append(corrode(m, 0.5, 31 + s, cell=2.8, fine=1.0, cut=both_(*cuts), where=lambda p: sstep(8.0, 13.0, p[:, 1]) * (0.35 + 0.65 * sstep(100, 138, dist(p)))))
    # portholes, row by row
    for y, a, b, sp in ((12.3, 30, 132, 2.6), (15.1, 18, 130, 1.95), (17.8, 12, 128, 1.75), (C_ + 1.35, 5, 38, 2.2), (C_ + 1.35, 59.5, 126, 1.7)):
        for d in np.arange(a, b, sp):
            yy = y + float(sheer(d))
            for s in (-1, 1):
                if s == DOOR[0] and abs(d - DOOR[1]) < 1.6 and abs(y - 17.8) < 1:
                    continue
                e = 0.4; x = float(skin(d, yy, s)); nx = np.array([1.0, -(float(half(d, yy + e)) - float(half(d, yy - e))) / (2 * e), (float(half(d + e, yy)) - float(half(d - e, yy))) / (2 * e)])
                T.put("porthole", d, s * (x + 0.02), yy, q=facing(nx * [s, 1, 1]))
                if ZA < d < ZB and y > 14.9:
                    T.put("porthole", d, s * (x - 0.06), yy, q=facing([-s, 0, 0]))
    return P


def forecastle(T, r):
    P = []
    top = B_
    hold = (23.3, 28.7, 3.0)
    P.append(corrode(floor(0.4, 39.3, top, lambda d: half(d) - 0.03, [hold]), 0.22, 41, cell=2.4))
    P.append(corrode(cross(39.3, C_ + 0.02, B_ + 0.05, [(-6.3, -5.4, C_, C_ + 2.0), (5.4, 6.3, C_, C_ + 2.0)], WHITE), 0.35, 42))
    y = lambda d: top + float(sheer(d))
    # behind those doors: a closed lobby
    P.append(cross(36.6, C_ + 0.02, B_, (), DARKS)); P.append(floor(36.5, 39.3, C_ + 0.02, half, col=DECK))
    for d, wd, ln, yy in ((26.0, 3.0, 5.4, B_), (45.0, 3.1, 5.0, C_), (52.8, 3.1, 5.0, C_)):             # hatches: open, silt a few metres down
        z0, z1, h = zd(d + ln / 2), zd(d - ln / 2), yy + float(sheer(d))
        for a, b in (((wd, z1), (-wd, z1)), ((-wd, z1), (-wd, z0)), ((-wd, z0), (wd, z0)), ((wd, z0), (wd, z1))):
            P.append(wall(a, b, h - 3.0, h + 0.75, [], STEEL, 1.3))
            P.append(tube([(a[0], h + 0.75, a[1]), (b[0], h + 0.75, b[1])], 0.07, STEEL, seg=5))
        g = grid(-wd, wd, z0, z1, 9, 8, lambda X, Z: h - 2.7 + 0.9 * (fbm(np.stack([X.ravel(), 0 * X.ravel(), Z.ravel()], 1), 0.35, 5 + int(d), 3).reshape(X.shape) - 0.3) + 0.12 * np.abs(X), SILT)
        P.append(g)
        for k in range(2):
            u = r.uniform(-1.6, 1.6); P.append(refine(box(0.2, 0.34, 2 * wd * 1.05, DARKS), 1.2).R(0, math.pi / 2 + r.normal(0, 0.25), 0).R(0, 0, r.choice([-1, 1]) * 0.35).T(0, h - 1.7, zd(d + u)))
        for k in range(7):
            P.append(refine(box(r.uniform(1.0, 2.4), 0.07, 0.3, WOOD), 0.9).R(r.normal(0, 0.2), r.uniform(0, 6.28), r.normal(0, 0.2)).T(r.uniform(-2, 2), h - 2.15 + r.uniform(0, 0.25), zd(d + r.uniform(-1.7, 1.7))))
    # breakwater, chains, windlass gear, bitts, vents
    for s in (-1, 1):
        P.append(corrode(wall((s * 0.2, zd(18.2)), (s * (float(half(21.5)) - 1.5), zd(21.8)), y(20), y(20) + 0.85, [], STEEL), 0.35, 44 + s))
        for d, x in ((9.6, 2.0), (16.6, 3.4)):
            T.put("capstan", d, s * x, y(d), r.uniform(0, 6))
        T.put("winch", 21.6 + 0.5, s * 2.9, y(22), math.pi / 2 if s > 0 else -math.pi / 2)
        links = [(s * 2.0, y(9) + 0.45, zd(8.9)), (s * 2.35, y(8) + 0.12, zd(8.0)), (s * 2.75, y(6.5) + 0.12, zd(6.4)), (s * (float(half(5)) - 0.55), y(5) + 0.1, zd(4.9))]
        P.append(chain(links)); P.append(lathe([(0.42, 0), (0.36, 0.14), (0.22, 0.12), (0.2, 0.02)], STEEL, seg=12).T(s * (float(half(5)) - 0.55), y(5), zd(4.75)))
        P.append(chain([(s * 2.0, y(9) + 0.45, zd(10.2)), (s * 1.4, y(11) + 0.1, zd(11.4)), (s * 1.1, y(12) + 0.1, zd(12.3))]))
        for d in (6.9, 13.4, 19.0, 31.0, 36.5):
            T.put("bitts", d, s * (float(half(d)) - 1.15), y(d), -s * math.atan(float(half(d + 1) - half(d - 1)) / 2))
        for d, x in ((33.2, 4.8), (37.3, 2.6)):
            T.put("cowl", d, s * x, y(d), r.uniform(-0.6, 0.6), s=0.9)
        # the anchors in their hawse pipes, tight against the hull
        d = 8.6; yy = 16.4; x = float(skin(d, yy + 1.0, s)); sl = math.atan(float(half(d, yy + 2.4) - half(d, yy)) / 2.4); fl = math.atan(float(half(d + 1, yy + 1) - half(d - 1, yy + 1)) / 2)
        T.put("anchor", d, s * (x + 0.25), yy - 1.6, q=qmul(_q(-s * sl, 2), _q((0 if s > 0 else math.pi) - s * fl * (-1 if s > 0 else -1) * -1, 1)))
    for d0, d1, s in ((0.9, 9.5, -1), (6.6, 9.5, 1), (10.5, 38.8, 1), (10.5, 38.8, -1)):          # 4.5 m of the rail at the port bow fell in 2022-24
        if d1 < 10:
            P.append(bow_rail(d0, d1, s, y, r)); continue
        P.append(railing([(s * max(float(half(d)) - 0.18, 0.05), y(d), zd(d)) for d in np.linspace(d0, d1, 14)], 70 + int(d0) + s, STEEL, h=1.1, gap=0.12 if d0 < 9 else 0.24, post=1.3))
    P.append(tube([(0, y(0.6) + 1.05, zd(0.35)), (-0.35, y(1) + 1.05, zd(0.9))], 0.03, STEEL, seg=4))
    P += [cyl(0.42, 0.34, 1.6, STEEL, seg=12).T(0, y(4.6), zd(4.6)), tube([(0, y(4.6) + 1.5, zd(4.6)), (0.15, y(6) + 2.3, zd(7.4)), (0.3, y(8) + 2.75, zd(11.0))], 0.2, STEEL, seg=8), tube([(0.3, y(8) + 2.75, zd(11.0)), (0.12, y(4.6) + 1.7, zd(5.2))], 0.05, STEEL, seg=4)]   # the anchor crane, jib aft
    P.append(corrode(weld(house(-1.4, 1.4, zd(35.2), zd(32.2), y(33.7), 2.1, WHITE, windows=3.0, doors=())), 0.4, 46, fine=0.8))
    for x in (-0.7, 0.7):                                                                        # skylight, coamings
        P.append(refine(box(1.1, 0.6, 1.7, STEEL), 0.9).T(x * 3.1, y(30.8), zd(30.8)))
    return P


BOW_ICE = []                                                # where rusticles hang from the bow: (place, length)


def bow_rail(d0, d1, s, y, r):
    """The rail of the bow still stands: posts and four bars, hung with rusticles."""
    ds = np.arange(d0, d1 + 0.01, 1.22); e = lambda d: s * max(float(half(d)) - 0.16, 0.04); lean = r.normal(0, 0.035, (len(ds), 2)); P = []
    at = lambda i, h: np.array([e(ds[i]) + lean[i, 0] * h, y(ds[i]) + h, zd(ds[i]) + lean[i, 1] * h])
    for i in range(len(ds)):
        P.append(tube([at(i, -0.05), at(i, 0.55), at(i, 1.12)], 0.05, STEEL, seg=5))
    for h, rad in ((1.1, 0.05), (0.82, 0.03), (0.54, 0.03), (0.27, 0.03)):
        for i in range(len(ds) - 1):
            if rad < 0.04 and r.random() < 0.12:
                continue
            a, b = at(i, h), at(i + 1, h); P.append(tube([a, (a + b) / 2 - [0, r.uniform(0, 0.03), 0], b], rad, STEEL, seg=4))
            for u in np.arange(r.uniform(0, 0.3), 1, 0.2 if rad > 0.04 else 0.36):
                if r.random() < 0.75: BOW_ICE.append((a + (b - a) * u - [0, rad * 0.5, 0], r.uniform(0.18, 0.8) if rad > 0.04 else r.uniform(0.1, 0.3)))
    return merge(P)


def bow_ice():
    """Those of the rail and the long ones down from the edge of the deck -> places on the seabed, lengths."""
    r = np.random.default_rng(1985); E = list(BOW_ICE)
    for s in (-1, 1):
        for d in np.arange(0.15, 36, 0.24):
            if r.random() < (0.9 if d < 14 else 0.45):
                yy = B_ + float(sheer(d)) - r.choice([0.05, 0.1, 1.3, 2.7], p=[0.45, 0.25, 0.2, 0.1]); E.append((np.array([s * (float(skin(d, yy, s)) + 0.03), yy, zd(d)]), r.uniform(0.25, 1.0) ** 1.7 * (3.2 if d < 14 else 2.0) + 0.2))
    return place(sagging(np.array([p for p, _ in E]))), np.array([l for _, l in E])


def chain(pts, step=0.36):
    """Stud-link chain along the points: links by turns flat and on edge."""
    pts = np.asarray(pts, float); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]; P = []
    for k, u in enumerate(np.arange(0.1, s[-1], step)):
        p = np.array([np.interp(u, s, pts[:, c]) for c in range(3)]); q = np.array([np.interp(min(u + 0.1, s[-1]), s, pts[:, c]) for c in range(3)]); t = q - p; t /= max(np.linalg.norm(t), 1e-6)
        side = np.cross(t, [0, 1, 0]); side /= np.linalg.norm(side); up = np.cross(side, t); e = side if k % 2 else up * 0.8 + side * 0.3
        a = np.linspace(0, 2 * math.pi, 9); P.append(tube([p + t * 0.27 * math.cos(w) + e * 0.15 * math.sin(w) for w in a], 0.055, (0.24, 0.17, 0.12), seg=4))
    return merge(P)


def welldeck(T, r):
    P = [corrode(floor(39.3, 58.2, C_, lambda d: half(d) - 0.03, [(42.5, 47.5, 3.1), (50.3, 55.3, 3.1)]), 0.24, 51)]
    y = lambda d: C_ + float(sheer(d))
    for s in (-1, 1):
        for d in np.arange(40.2, 57.8, 1.8):                                       # stays of the bulwark
            x = s * (float(half(d)) - 0.05); P.append(Mesh([(x, y(d) - 0.02, zd(d)), (x - s * 0.5, y(d) - 0.02, zd(d)), (x, y(d) + 1.0, zd(d))], [(0, 1, 2)], STEEL))
        for d, yaw, fall in ((42.0, 0.4, 0.0), (56.0, 2.8, 0.12)):
            x = s * (float(half(d)) - 3.6); T.put("crane", d, x, y(d), s * yaw)
            a = s * yaw; tip = np.array([x + 7.2 * math.sin(a), y(d) + (1.6 if fall else 3.4), zd(d) + 7.2 * math.cos(a)]); root = np.array([x + 0.8 * math.sin(a), y(d) + 1.7, zd(d) + 0.8 * math.cos(a)])
            P.append(jib(root, tip))
        T.put("winch", 49.0, s * 6.0, y(49), 0.0 if s > 0 else math.pi)
        for d in (41.0, 48.6):
            T.put("bitts", d, s * (float(half(d)) - 1.0), y(d), 0)
        for k in range(8):                                                          # ladder to the forecastle
            P.append(box(0.75, 0.03, 0.2, STEEL).T(s * 8.2, y(39.4) + 0.33 * (k + 1), zd(41.7 - 0.27 * k)))
        for e in (-0.4, 0.4):
            P.append(tube([(s * 8.2 + e, y(39.4), zd(42.0)), (s * 8.2 + e, y(39.4) + 2.75, zd(39.6))], 0.05, STEEL, seg=4))
    # the foremast, fallen back from its foot over the front of the bridge, broken
    P.append(tube([(0.2, y(48.9) - 0.3, zd(48.9)), (0.3, y(49) + 1.1, zd(50.2)), (0.55, B_ + 3.0, zd(55.6)), (0.8, BOAT + 0.7, zd(60.3)), (1.0, BOAT + 3.0, zd(66.5)), (1.1, BOAT + 3.6, zd(70.5))], 0.42, STEEL, seg=12))
    P.append(lathe([(0.5, -0.1), (0.5, 0.1)], STEEL, seg=12).R(1.2, 0, 0).T(0.6, B_ + 3.4, zd(56.4)))
    P.append(tube([(0.9, BOAT + 1.7, zd(63)), (2.4, BOAT + 0.6, zd(64)), (4.8, B_ + 1.0, zd(57.5)), (6.0, y(52) + 0.05, zd(51.5))], 0.03, DARKS, seg=4))
    P.append(tube([(0.4, B_ + 1.2, zd(53)), (-2.2, C_ + 1.6, zd(52)), (-5.0, y(47) + 0.05, zd(47))], 0.03, DARKS, seg=4))
    return P


def jib(a, b):
    """A lattice jib from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float); t = b - a; ln = np.linalg.norm(t); t = t / ln; s = np.cross(t, [0, 1, 0]); s /= np.linalg.norm(s); P = []
    for k in (-1, 1):
        P.append(tube([a + s * k * 0.42, (a + b) / 2 + s * k * 0.32, b + s * k * 0.1], 0.06, STEEL, seg=4))
    n = 9
    for i in range(n):
        u, w = (i + 0.1) / n, (i + 1) / n; wa, wb = 0.42 - 0.32 * u, 0.42 - 0.32 * w; k = 1 if i % 2 else -1
        P.append(tube([a + t * ln * u + s * k * wa, a + t * ln * w - s * k * wb], 0.03, STEEL, seg=3))
    P.append(tube([b + s * 0.12, b - s * 0.12], 0.16, STEEL, seg=8))
    return merge(P)


def superstructure(T, r):
    """From the bridge front to the break: B deck flush with the sides, A deck's promenade, the boat deck and its houses."""
    P = []
    zone = [(S0, S1, SX)]
    hwa = lambda d: np.minimum(half(d) - 0.1, 13.35)
    ina = 9.7                                                                       # the inner wall of A deck
    sh = float(sheer(90))
    # ── the plating of B deck's sides, its windows ──
    for s in (-1, 1):
        a, b = (s * 1, 58.0), (s * 1, 146.0); ds = np.arange(58.0, 146.1, 1.5)
        v = [(s * (float(half(d)) + (0.0 if k else 0.03)), B_ + float(sheer(d)) + (A_ - B_) * k / 2, zd(d)) for d in ds for k in (0, 1, 2)]
        f = []
        for i in range(len(ds) - 1):
            for k in (0, 1):
                q = 3 * i + k; f += [(q, q + 3, q + 1), (q + 1, q + 3, q + 4)] if s > 0 else [(q, q + 1, q + 3), (q + 1, q + 4, q + 3)]
        P.append(corrode(Mesh(v, f, WHITE), 0.5, 101 + s, cell=2.2, where=lambda p: 0.5 + 0.5 * sstep(98, 130, dist(p))))
        for d in np.arange(60.2, 124, 1.75):
            if (int(d * 4) % 7) != 0:
                T.put("window", d, s * (float(half(d)) + 0.03), B_ + float(sheer(d)) + 0.95, s * math.pi / 2)
    # ── the front, facing the well deck: C/B plating with windows, A deck's open screen ──
    w = float(half(58.1))
    P.append(corrode(cross(58.1, C_ + float(sheer(58)), B_ + 2.75 + float(sheer(58)), [(-7.6, -6.7, C_, C_ + 2.15), (6.7, 7.6, C_, C_ + 2.15)], WHITE, hw=w), 0.3, 103))
    P.append(cross(61.0, C_ + 0.05, B_ + 0.2, (), DARKS, hw=w)); P.append(floor(58.1, 61.0, C_ + 0.03, half))
    for x in np.arange(-10.8, 11, 1.8):
        T.put("window", 58.05, x, B_ + sh + 0.95 + 0.1, 0.0)
        if abs(abs(x) - 7.2) > 0.9:
            T.put("porthole", 58.05, x, C_ + 1.6 + sh, 0.0)
    hs = [(1.0 + 1.5 * k, 1.7, 1.05, 1.15) for k in range(16)]
    P.append(corrode(wall((12.2, zd(58.4)), (-12.2, zd(58.4)), A_, BOAT, hs, WHITE), 0.35, 104))
    # ── B deck (roofed), A deck, the boat deck, with the staircase's shaft; the funnels' casings pass through ──
    P.append(corrode(floor(58.1, ZA, B_, lambda d: half(d) - 0.05), 0.2, 105)); P.append(corrode(floor(ZB, 146, B_, lambda d: half(d) - 0.05), 0.45, 106, fine=1.5, size=0.42))
    P.append(corrode(floor(58.1, ZA, A_, hwa), 0.32, 107)); P.append(corrode(floor(ZB, 146, A_, hwa), 0.55, 108, fine=1.4, size=0.42, where=lambda p: 0.6 + 0.4 * sstep(106, 126, dist(p))))
    bd = lambda p: 0.55 + 0.3 * sstep(100, 122, dist(p)) + 0.25 * (np.abs(p[:, 0]) > 7.6)
    P.append(corrode(floor(56.6, 146, BOAT, hwa, [(S0, S1, SX), (73.6, 80.4, 2.9), (99.6, 106.4, 2.9), (125.6, 132.4, 2.9)]), 0.62, 109, where=bd, fine=1.5, size=0.5, edge=0.6, cut=lambda p: np.minimum(np.abs(dist(p) - 82.1) * -1 + 0.09, 9.0)))     # (the gap: the expansion joint)
    for d in np.arange(57.5, 138, 1.83):                                            # deck beams, under the boat deck and under A deck
        for y in (BOAT, A_):
            if y == A_ and ZA < d < ZB:
                continue
            w = float(hwa(d)) - 0.15; in_s = S0 - 0.2 < d < S1 + 0.2
            cs = [(-w, -SX - 0.05), (SX + 0.05, w)] if in_s else [(-w, 0.0), (0.0, w)]
            for a, b in cs:
                P.append(bar((a, y + sh - 0.03, zd(d)), (b, y + sh - 0.03, zd(d)), 0.24, 0.1, DARKS, 3))
    # ── A deck: the screened promenade forward, open aft; the inner wall ──
    for s in (-1, 1):
        ln = 104 - 58.6; hs = [(0.9 + 1.52 * k, 1.75, 1.15, 1.25) for k in range(int(ln / 1.52))]
        a, b = (s * 13.3, zd(58.6)), (s * 13.3, zd(104))
        m = wall(*((b, a) if s > 0 else (a, b)), A_, BOAT, hs, WHITE)
        m.v[:, 0] = s * np.minimum(np.abs(m.v[:, 0]), hwa(dist(m.v)))
        P.append(corrode(m, 0.42, 110 + s, fine=0.9))
        m = wall(*(((s * 13.3, zd(145)), (s * 13.3, zd(104))) if s > 0 else ((s * 13.3, zd(104)), (s * 13.3, zd(145)))), A_, A_ + 1.1, [], WHITE)
        P.append(corrode(m, 0.5, 112 + s, fine=0.9))
        for d in np.arange(105.5, 134, 3.0):
            P.append(refine(box(0.2, BOAT - A_, 0.2, WHITE), 1.4).T(s * 13.2, A_, zd(d)))
        for a, b in ((61.5, ZA), (ZB, 137)):
            m = wall(*(((s * ina, zd(b)), (s * ina, zd(a))) if s > 0 else ((s * ina, zd(a)), (s * ina, zd(b)))), A_, BOAT, [], WHITE)
            P.append(corrode(m, 0.3, 114 + s))
            for d in np.arange(a + 1.4, min(b, 122) - 0.8, 2.3):
                T.put("window", d, s * (ina + 0.02), A_ + 0.95, s * math.pi / 2)
    P.append(corrode(wall((ina, zd(61.5)), (-ina, zd(61.5)), A_, BOAT, [], WHITE), 0.25, 117))
    for x in np.arange(-8.6, 8.7, 1.9):
        T.put("window", 61.45, x, A_ + 0.95, 0.0)
    # ── the houses of the boat deck ──
    P += officers(T, r)
    for a, b, wd, h, rot, sd in ((99.0, 107.6, 5.6, 2.5, 0.5, 121), (109.5, 120.5, 6.2, 2.0, 0.7, 122), (123.5, 134.5, 5.6, 2.3, 0.75, 123)):
        P.append(corrode(weld(house(-wd, wd, zd(b), zd(a), BOAT, h, WHITE, windows=2.1, size=(0.75, 0.95))), rot, sd, fine=0.9))
    for d in np.arange(100.2, 107, 2.2):
        for s in (-1, 1):
            P.append(refine(box(0.08, 2.4, 0.1, DARKS), 1.4).T(s * 5.5, BOAT, zd(d)))
    # the entrance of the staircase: a house round the open shaft, its roof with the hole of the dome
    hx, y0 = 6.7, BOAT
    hs = lambda n, ln, dr=(): [(ln / n * (k + 0.5), 1.45, 0.8, 1.1) for k in range(n) if not any(abs(ln / n * (k + 0.5) - q) < 1.1 for q in dr)] + [(q, 1.03, 1.0, 2.05) for q in dr]
    ew = [wall((hx, zd(98.2)), (hx, zd(83.4)), y0, y0 + 2.75, hs(7, 14.8, (4.3,)), WHITE), wall((-hx, zd(83.4)), (-hx, zd(98.2)), y0, y0 + 2.75, hs(7, 14.8, (10.5,)), WHITE),
          wall((hx, zd(83.4)), (-hx, zd(83.4)), y0, y0 + 2.75, hs(6, 13.4), WHITE), wall((-hx, zd(98.2)), (hx, zd(98.2)), y0, y0 + 2.75, hs(6, 13.4), WHITE)]
    P.append(corrode(merge(ew), 0.36, 124, fine=0.8))
    roof = floor(83.2, 98.4, y0 + 2.75 - sh, lambda d: hx + 0.15)
    dome = lambda p: 1.0 + 0.35 * (fbm(p, 0.6, 77, 3) - 0.5) - np.hypot(p[:, 0] / 3.4, (dist(p) - 90.9) / 4.1)
    P.append(corrode(roof, 0.42, 125, cut=lambda p: 3 * dome(p)))
    for k in range(20):                                                              # what is left of the dome's frame
        a = 2 * math.pi * k / 20
        if r.random() < 0.55:
            p0 = np.array([3.5 * math.cos(a), y0 + 2.7, zd(90.9) + 4.2 * math.sin(a)]); q = r.uniform(0.2, 0.5)
            P.append(tube([p0, p0 * [1 - q * 0.5, 1, 1] + [0, 0.35 - q, -4.2 * math.sin(a) * q * 0.5], p0 * [1 - q, 1, 1] + [0, 0.2 - 2.2 * q, -4.2 * math.sin(a) * q]], 0.045, STEEL, seg=4))
    for y in (2.72,):
        P.append(tube([(3.5 * math.cos(a), y0 + y, zd(90.9) + 4.2 * math.sin(a)) for a in np.linspace(0.3, 5.6, 26)], 0.09, STEEL, seg=5))
    # ── funnels: only the torn foot of the first two, a hole for the third ──
    for d, h in ((77.0, 1.7), (103.0, 1.1), (129.0, 0.6)):
        base = BOAT + (2.55 if d < 80 else 2.45 if d < 110 else 0.2)
        n = 40; ph = np.linspace(0, 2 * math.pi, n + 1); ys = np.linspace(-1.6, h + 1.0, 6)
        v = [(3.62 * 0.79 * math.cos(a), base + q, zd(d) + 3.62 * math.sin(a)) for q in ys for a in ph]; f = []
        for i in range(5):
            for j in range(n):
                q = i * (n + 1) + j; f += [(q, q + n + 1, q + 1), (q + 1, q + n + 1, q + n + 2)]
        m = Mesh(v, f, (0.5, 0.4, 0.26)); P.append(corrode(m, 0.4, 130 + int(d), cell=1.6, fine=0.7, edge=0.7, cut=lambda p, b=base, h=h: p[:, 1] - b - h * (0.55 + 1.1 * (fbm(p, 0.45, 5 + int(d), 3) - 0.35)), brk=False))
        P.append(cyl(3.6, 3.6, 0.05, DARKS, seg=24, sx=0.79).T(0, base - 1.5, zd(d)))
        for k in range(3):
            P.append(refine(torn_plate(2.0, 1.4, STEEL, 40 + k + int(d), 0.8, 1), 1.2).R(r.normal(0, 0.4), r.uniform(0, 6), r.normal(0, 0.4)).T(r.uniform(-1.3, 1.3), base - 1.0, zd(d + r.uniform(-1.6, 1.6))))
    # ── the edge of the boat deck: davits, rails, vents, fallen things ──
    for d in list(np.arange(61.5, 80, 5.6)) + [88.0, 113.0]:
        for s in (-1, 1):
            if d > 80 and s > 0 or (d == 61.5 and s > 0):
                continue
            x = s * 12.9; lean = r.normal(0, 0.12)
            P.append(refine(box(0.9, 0.35, 0.8, STEEL), 1.0).T(x - s * 0.3, BOAT + sh, zd(d)))
            P.append(tube([(x, BOAT + 0.2, zd(d)), (x + lean, BOAT + 1.9, zd(d)), (x + s * 0.35 + lean, BOAT + 3.0, zd(d)), (x + s * 1.1, BOAT + 3.5, zd(d)), (x + s * 1.75, BOAT + 3.15, zd(d) + 0.1)], 0.13, STEEL, seg=7))
            P.append(tube([(x + s * 1.7, BOAT + 3.15, zd(d)), (x + s * 1.72, BOAT + 2.6 - r.random(), zd(d))], 0.05, STEEL, seg=4))
    for s in (-1, 1):
        P.append(railing([(s * (float(hwa(d)) - 0.1), BOAT + sh, zd(d)) for d in np.linspace(62, 118, 40)], 90 + s, STEEL, h=1.05, gap=0.45, post=1.6))
    for d, x, yaw, fall in ((70.5, 9.4, 0.2, 0), (84.5, 9.6, 0.5, 0), (84.7, -9.4, -0.4, 0), (100.4, 8.6, 2.6, 0), (100.8, -8.8, 0.3, 1.45), (108.3, 5.0, 0.1, 0), (108.4, -4.6, 3.0, 0), (97.0, 9.9, 1.0, 1.5)):
        T.put("cowl", d, x, BOAT + sh + (0.4 if fall else -0.02), yaw, rx=fall)
    for d, x, w_, h_ in ((87.5, 9.6, 1.5, 1.3), (93.0, -9.6, 1.6, 1.2), (95.0, 9.2, 1.2, 1.0), (111.0, -8.8, 1.8, 1.1), (71.0, -9.7, 1.4, 1.2)):      # fan housings, lockers
        P.append(corrode(box(w_, h_, w_ * 1.4, STEEL).T(x, BOAT + sh - 0.02, zd(d)), 0.35, 140 + int(d), fine=0.5, cell=0.9))
    # ── the bridge: only its floor, the foot of the wheelhouse and the telemotor ──
    P.append(corrode(refine(box(8.6, 0.16, 0.12, WOOD), 1.0).T(0, BOAT + sh, zd(57.6)), 0.3, 150, fine=0.5)); P.append(refine(box(0.12, 0.16, 2.6, WOOD), 1.0).T(-4.3, BOAT + sh, zd(58.9))); P.append(refine(box(0.12, 0.16, 1.7, WOOD), 1.0).T(4.3, BOAT + sh, zd(58.4)))
    T.put("telemotor", 58.9, 0.0, BOAT + float(sheer(58.9)) - 0.02, 0.0)
    T.put("liner_telegraph:o", 57.9, 9.5, BOAT + 0.25, 1.0, rx=1.5)
    return P


def officers(T, r):
    """The officers' quarters, abaft the bridge: walls with their windows, the roof partly fallen, the captain's side open."""
    P = []; y0 = BOAT + float(sheer(68)); h = 2.5; hx, a, b = 7.4, 60.9, 81.4
    def hs(ln, doors):
        n = int(ln / 2.05); return [(ln / n * (k + 0.5), 1.5, 0.62, 0.8) for k in range(n) if not any(abs(ln / n * (k + 0.5) - q) < 1.0 for q in doors)] + [(q, 1.0, 0.95, 2.0) for q in doors]
    fallen = lambda p: np.minimum(np.minimum(dist(p) - 65.2, 71.6 - dist(p)), (p[:, 1] - y0 - 0.15) * 2) + 0.9 * (fbm(p, 0.7, 8, 3) - 0.5)
    P.append(corrode(wall((hx, zd(b)), (hx, zd(a)), y0, y0 + h, hs(b - a, (5.5, 15.8)), WHITE), 0.34, 151, fine=0.8))
    P.append(corrode(wall((-hx, zd(a)), (-hx, zd(b)), y0, y0 + h, hs(b - a, (12.9,)), WHITE), 0.34, 152, fine=0.8, cut=fallen))
    P.append(corrode(merge([wall((hx, zd(a)), (-hx, zd(a)), y0, y0 + h, hs(2 * hx, (7.4,)), WHITE), wall((-hx, zd(b)), (hx, zd(b)), y0, y0 + h, hs(2 * hx, ()), WHITE)]), 0.34, 153, fine=0.8))
    # partitions: a corridor down the middle, the captain's three rooms to starboard, the officers' cabins to port
    cw = [wall((s * 1.05, zd(73.0)), (s * 1.05, zd(a + 0.1)), y0, y0 + h, [(q, 1.0, 0.85, 2.0) for q in qs], CREAM) for s, qs in ((-1, (2.4, 5.6, 9.6)), (1, (1.7, 4.6, 7.6, 10.4)))]
    cw += [wall((-hx, zd(d)), (-1.05, zd(d)), y0, y0 + h, [(4.6, 1.0, 0.8, 2.0)], CREAM) for d in (65.2, 69.6)] + [wall((1.05, zd(d)), (hx, zd(d)), y0, y0 + h, [], CREAM) for d in (63.9, 66.9, 69.9)]
    P.append(corrode(merge(cw), 0.52, 154, cell=1.3, fine=0.7))
    P.append(wall((-hx, zd(73.0)), (hx, zd(73.0)), y0, y0 + h, [], DARKS))              # the casing of the first funnel
    roof = refine(floor(a - 0.2, b + 0.2, y0 + h - float(sheer(68)), lambda d: hx + 0.15, [(73.6, 80.4, 2.9)]), 1.1)
    k = np.exp(-((dist(roof.v) - 67.6) / 4.2) ** 2) * sstep(1.2, -4.2, roof.v[:, 0]); roof.v[:, 1] -= 2.15 * k
    P.append(corrode(roof, 0.6, 155, fine=0.8, where=lambda p: 0.55 + 0.45 * np.exp(-((dist(p) - 67) / 5) ** 2), cut=lambda p: np.minimum(np.minimum(dist(p) - 66.1, 70.8 - dist(p)), -3.1 - p[:, 0]) + 1.4 * (fbm(p, 0.6, 9, 3) - 0.5)))
    P.append(refine(torn_plate(4.6, 2.2, WHITE, 61, 0.35, 2), 1.2).R(0.05, 1.5, -0.12).T(-9.7, y0 + 0.2, zd(68.4)))          # the wall that fell out, lying on the deck
    f = y0 + 0.01
    T.put("liner_bath", 70.9, -4.9, f, math.pi / 2); T.put("liner_basin", 72.6, -2.6, f, 0.0); T.put("bed", 67.4, -5.6, f, 0.05); T.put("washstand", 69.35, -2.6, f, 0.0)
    P.append(refine(box(1.5, 0.05, 0.75, WOOD), 0.8).T(-5.2, f + 0.75, zd(62.6)))
    for q in (-0.68, 0.68):
        P.append(box(0.06, 0.75, 0.6, WOOD).T(-5.2 + q, f, zd(62.6)))
    T.put("chair", 63.7, -5.0, f, 2.6)
    for d in (62.4, 65.4, 68.4, 71.4):
        T.put("bed", d, 6.55, f, 0.0 if d != 65.4 else 0.1); T.put("washstand", d - 1.0 if d > 62.5 else 62.0, 2.2 if d > 62.5 else 1.35, f, 0.0 if d > 62.5 else math.pi / 2)
        T.put("lamp", d, 3.8, y0 + h - 0.05, 0)
        P.append(refine(box(0.75, 1.85, 0.42, WOOD), 1.0).R(r.normal(0, 0.03), 0, r.normal(0, 0.04)).T(4.2, f, zd(d + 1.05)))
    P += clutter(r, 62, 72.5, -6.6, 6.6, f, 26) + cables(r, 62, 72.5, -6.5, 6.5, y0 + h - 0.05, 16, lambda x, d: x < -1.5 and 63.5 < d < 72)
    return P


def clutter(r, d0, d1, x0, x1, y, n, skip=None):
    """What fell and stayed on a floor: boards, plates, bits of pipe."""
    P = []
    for _ in range(n):
        d, x = r.uniform(d0, d1), r.uniform(x0, x1); k = r.random(); s = r.uniform(0.5, 1.6)
        if skip and skip(x, d):
            continue
        if k < 0.55: m = box(s, 0.035, r.uniform(0.12, 0.3), WOOD)
        elif k < 0.8: m = box(s * 0.8, 0.02, s * 0.5, STEEL)
        else: m = tube([(-s / 2, 0.05, 0), (0, 0.05 + 0.1 * r.random(), 0.05), (s / 2, 0.05, 0)], 0.04, STEEL, seg=5)
        P.append(m.R(r.normal(0, 0.06), r.uniform(0, 6.28), r.normal(0, 0.05)).T(x, y + 0.01, zd(d)))
    return P


def cables(r, d0, d1, x0, x1, y, n, skip=None):
    """Wires and pipes that hang from a ceiling."""
    P = []
    for _ in range(n):
        d, x = r.uniform(d0, d1), r.uniform(x0, x1)
        if skip and skip(x, d):
            continue
        ln = r.uniform(0.3, 1.5); a, b = r.normal(0, 0.18, 2)
        P.append(tube([(x, y, zd(d)), (x + a * 0.3, y - ln * 0.5, zd(d) + b * 0.3), (x + a, y - ln, zd(d) + b)], r.uniform(0.01, 0.024), DARKS, seg=4))
    return P


def staircase(T, r):
    """What is round the shaft: A, B and C decks with their landings, corridors and cabins, and D deck's reception room."""
    P, sh = [], float(sheer(91)); hull = lambda d, y: float(half(d, y)) - 0.12
    lifts = [(-3.3, -1.25), (-1.0, 1.0), (1.25, 3.3)]
    for y, sd in ((A_, 1), (B_, 2), (C_, 3)):
        hw = (lambda d: np.minimum(half(d) - 0.1, 13.35)) if y == A_ else (lambda d: half(d) - 0.06)
        P.append(corrode(floor(ZA, ZB, y, hw, [(S0, S1, SX)]), 0.36, 160 + sd, cell=2.6, fine=1.0, edge=0.8, cut=lambda p, k=sd: 0.7 + 2.0 * (fbm(p, 0.5, 170 + k, 3) - 0.5) - np.maximum(np.abs(p[:, 0]) - SX, np.maximum(S0 - dist(p), dist(p) - S1)) - 0.55))
    P.append(corrode(floor(ZA, ZB, D_, lambda d: half(d, D_) - 0.06), 0, 164))
    # beams under B and C deck's floors (the ceilings of C and D), pillars of the shaft
    for y in (A_, B_, C_):
        for d in np.arange(ZA + 0.7, ZB, 1.83):
            w = hull(d, y - 0.3) - 0.05
            if y == A_: w = min(w, 13.2)
            for a, b in ([(-w, -SX - 0.05), (SX + 0.05, w)] if S0 - 0.2 < d < S1 + 0.2 else [(-w, 0), (0, w)]):
                P.append(bar((a, y + sh - 0.03, zd(d)), (b, y + sh - 0.03, zd(d)), 0.26, 0.1, DARKS, 3))
    for d in (S0, S1):
        for s in (-1, 1):
            P.append(refine(box(0.2, BOAT - D_, 0.2, STEEL), 2.0).T(s * (SX + 0.12), D_ + sh, zd(d + (-0.12 if d == S0 else 0.12))))
    for y in (A_, B_, C_):                                                            # the edge of the opening, with the ends of the stringers of the stairs
        for a, b in (((SX, S0), (SX, S1)), ((-SX, S0), (-SX, S1)), ((-SX, S0), (SX, S0)), ((-SX, S1), (SX, S1))):
            P.append(bar((a[0], y + sh, zd(a[1])), (b[0], y + sh, zd(b[1])), 0.38, 0.12, STEEL, 4))
        for x in (-1.3, 1.3):
            ln = r.uniform(0.5, 1.6); P.append(refine(box(0.09, 0.3, ln, STEEL), 0.8).T(0, 0, ln / 2).R(0.55, 0, 0).T(x, y + sh - 0.35, zd(S1 - 0.02)))
    # ── walls of A, B and C ──
    for y, nx, sd in ((A_, B_ + 2.7, 1), (B_, A_, 2), (C_, B_, 3)):
        top = {1: BOAT, 2: A_, 3: B_}[sd] + sh; y0 = y + sh; ox = 9.7 if sd == 1 else None
        cab = [ZA, 82.1, 85.8, 89.4, 93.0, 96.6, 100.2, ZB]
        for s in (-1, 1):
            drs = [(cab[i] + cab[i + 1]) / 2 + (0.9 if i % 2 else -0.9) for i in range(7)]
            if sd == 1:
                drs = [88.6, 94.6]
            w0, w1 = zd(ZB), zd(ZA); hs = [((ZB - q) if s > 0 else (q - ZA), 1.0, 0.95, 2.0) for q in drs]
            m = wall(*(((s * LX, w0), (s * LX, w1)) if s > 0 else ((s * LX, w1), (s * LX, w0))), y0, top, hs, CREAM)
            P.append(corrode(m, 0.42, 180 + sd * 2 + s, cell=1.5, fine=0.7))
            for k, q in enumerate(drs):                                                # the doors, standing open or fallen
                if r.random() < 0.62:
                    T.put("door", q - 0.44, s * (LX + 0.05), y0 + 0.01, math.pi / 2 - s * r.uniform(0.9, 1.7) if s > 0 else math.pi / 2 + r.uniform(0.9, 1.7))
                elif r.random() < 0.7:
                    T.put("door", q + r.normal(0, 0.3), s * (LX + 1.0), y0 + 0.06, r.uniform(0, 6), rx=-math.pi / 2 + 0.03)
            for d in np.arange(L0 + 0.75, L1 - 0.4, 1.24):                              # panelling on the landing's walls
                if min(abs(d - q) for q in drs) > 1.12 and r.random() < 0.8:
                    T.put("panel", d, s * (LX - 0.05), y0, -s * math.pi / 2, rx=r.normal(0, 0.012), s=(1.0, (top - y0 - 0.2) / 2.35, 1.0))
            if sd == 1:                                                                # A deck: outer wall of the house, glazed; the promenade outside
                q = [((ZB - d) if s > 0 else (d - ZA), 1.5, 0.8, 1.1) for d in np.arange(80, 103.5, 2.3) if abs(d - 91.5) > 1.5] + [((ZB - 91.5) if s > 0 else (91.5 - ZA), 1.03, 1.05, 2.05)]
                m = wall(*(((s * ox, w0), (s * ox, w1)) if s > 0 else ((s * ox, w1), (s * ox, w0))), y0, top, q, WHITE)
                P.append(corrode(m, 0.35, 190 + s, cell=1.6, fine=0.8))
            for i, d in enumerate(cab[1:-1]):                                          # partitions between cabins
                xo = ox if sd == 1 else hull(d, y0 + 0.4)
                a, b = (LX, zd(d)), (xo, zd(d)); q = [(1.6, 1.0, 0.85, 2.0)] if i % 3 == 1 else []
                m = wall((s * a[0], a[1]), (s * b[0], b[1]), y0, top, q, CREAM); P.append(corrode(m, 0.56, 200 + sd * 20 + i * 2 + s, cell=1.4, fine=0.7))
                for x in np.arange(LX + 0.7, xo - 0.2, 0.75):                          # their studs
                    P.append(Mesh([(s * x - 0.03, y0, zd(d) + 0.035), (s * x + 0.03, y0, zd(d) + 0.035), (s * x + 0.03, y0, zd(d) - 0.035), (s * x - 0.03, y0, zd(d) - 0.035)] + [(s * x + a, top, zd(d) + b) for a, b in ((-0.03, 0.035), (0.03, 0.035), (0.03, -0.035), (-0.03, -0.035))], [t for k in range(4) for t in ((k, (k + 1) % 4, 4 + (k + 1) % 4), (k, 4 + (k + 1) % 4, 4 + k))], DARKS))
            for i in range(7):                                                         # what is in each cabin
                d0, d1 = cab[i], cab[i + 1]; dm = (d0 + d1) / 2; f = y0 + 0.01
                if sd == 1:
                    if i % 2 == 0: T.put("bed", d1 - 0.75, s * 8.3, f, math.pi / 2)
                    continue
                xo = hull(dm, y0 + 0.5); T.put("bed", dm + r.normal(0, 0.1), s * (xo - 0.85), f, r.normal(0, 0.05))
                if i % 2: T.put("bed", d1 - 0.75, s * (xo - 3.6), f, math.pi / 2 + r.normal(0, 0.04))
                T.put("washstand", d1 - 0.28, s * (LX + 1.0 + (2.4 if i % 3 == 1 else 0)), f, 0.0)
                if i in (0, 3, 5): T.put("liner_bath", d0 + 0.75, s * (LX + 2.2), f, math.pi / 2); T.put("liner_basin", d0 + 0.42, s * (LX + 4.1), f, math.pi)
                if i in (2, 4, 6): T.put("fireplace", d0 + 0.2, s * (LX + 3.6), f, math.pi)
                if r.random() < 0.8: T.put("chair", dm - 0.6, s * (LX + 2.6 + r.uniform(0, 1.5)), f + (0.25 if i % 2 else 0), r.uniform(0, 6), rx=1.35 if i % 2 else 0)
                P.append(refine(box(1.1, 1.75, 0.45, WOOD), 0.9).R(r.normal(0, 0.05), 0, r.normal(0, 0.05)).T(s * (xo - 2.6), y0, zd(d0 + 0.4)))
                T.put("lamp", dm, s * (LX + 3.4), top - 0.24, 0)
        # across: the ends of the landing, the lifts, the casings of the funnels
        for d, hole in ((L0, lifts), (L1, [])):
            n = [(x0 + LX, 1.0, x1 - x0, 2.05) for x0, x1 in hole]; n = [((a0 + (x1 - x0) / 2), b_, c_, e_) for (a0, b_, c_, e_), (x0, x1) in zip(n, hole)]
            n += [(q, 1.03, 1.35, 2.05) for q in (1.0, 2 * LX - 1.0)]
            m = wall((-LX, zd(d)), (LX, zd(d)), y0, top, n, CREAM); P.append(corrode(m, 0.3, 230 + sd + int(d), cell=1.4, fine=0.7))
        for a, b in ((ZA, L0 - 1.75), (L1, ZB)):
            for s in (-1, 1):
                P.append(wall((s * 4.5, zd(a)), (s * 4.5, zd(b)), y0, top, [], CREAM if a > 90 else DARKS, 2.0))
        for x in (-3.4, 0, 3.4):
            T.put("lamp", 86.0, x, top - 0.24, 0)
        for s in (-1, 1):
            for d in (80.5, 99.0, 102.0):
                T.put("lamp", d, s * 5.55, top - 0.24, 0)
        lvl = lambda x, d, y=y: abs(x) < SX + 0.6 and S0 - 0.6 < d < S1 + 0.6
        lim = 9.3 if sd == 1 else 12.6
        P += clutter(r, ZA + 0.5, ZB - 0.5, -lim, lim, y0, 70, lambda x, d: lvl(x, d) or (abs(x) < 4.6 and (d < L0 or d > L1))) + cables(r, ZA + 0.5, ZB - 0.5, -lim, lim, top - 0.05, 60, lambda x, d: lvl(x, d) or (abs(x) < 4.6 and (d < L0 or d > L1)))
        for s in (-1, 1):                                                              # pipes along the corridors' ceilings
            for x, rad in ((5.1, 0.07), (6.2, 0.05)):
                q = [(s * x, top - 0.34 - 0.05 * math.sin(d * 0.8), zd(d)) for d in np.arange(ZA + 0.2, ZB, 1.4)]; cut = r.integers(5, len(q) - 5); q2 = q[:cut]; q2[-1] = (q2[-1][0], q2[-1][1] - 0.6, q2[-1][2])
                P += [tube(q2, rad, STEEL, seg=6), tube(q[cut + 1:], rad, STEEL, seg=6)]
    # ── the lifts: three shafts from A to D deck, their gates half gone ──
    for x0, x1 in lifts:
        pass
    y0, y1 = D_ + sh, BOAT + sh
    P.append(corrode(wall((-3.45, zd(L0 - 1.75)), (3.45, zd(L0 - 1.75)), y0, y1, [], DARKS, 2.2), 0.15, 240))
    for x in (-3.45, -1.12, 1.12, 3.45):
        P.append(corrode(wall((x, zd(L0 - 1.75)), (x, zd(L0)), y0, y1, [], DARKS, 2.0), 0.2, 241 + int(x)))
    for y in (A_, B_, C_, D_):
        for x0, x1 in lifts:
            if r.random() < 0.3:
                continue
            u1 = x0 + (x1 - x0) * r.uniform(0.45, 1.0)
            for x in np.arange(x0 + 0.06, u1, 0.17):                                  # the gate, wrought iron
                P.append(tube([(x, y + sh, zd(L0 + 0.04)), (x + r.normal(0, 0.01), y + sh + 2.0, zd(L0 + 0.04))], 0.011, BRONZE, seg=3))
            for h in (0.12, 1.0, 1.9):
                P.append(tube([(x0, y + sh + h, zd(L0 + 0.04)), (u1, y + sh + h, zd(L0 + 0.04))], 0.018, BRONZE, seg=4))
    # ── D deck: the reception room, from side to side ──
    y0, top = D_ + sh, C_ + sh
    P.append(corrode(wall((-LX, zd(L0)), (LX, zd(L0)), y0, top, [(x0 + (x1 - x0) / 2 + LX, 1.0, x1 - x0, 2.05) for x0, x1 in lifts], CREAM), 0.2, 250, cell=1.4, fine=0.7))
    for s in (-1, 1):
        P.append(wall((s * 4.5, zd(ZA)), (s * 4.5, zd(L0)), y0, top, [], DARKS, 2.0))
        P.append(corrode(wall(*(((LX, zd(L0)), (hull(L0, y0 + 1), zd(L0))) if s > 0 else ((-hull(L0, y0 + 1), zd(L0)), (-LX, zd(L0)))), y0, top, [(3.4, 1.03, 1.5, 2.05)], CREAM), 0.4, 252 + s, cell=1.4, fine=0.7))
        for d in (85.9, 90.9, 95.9, 100.9):
            for x in (4.7, 8.6):
                T.put("column", d, s * x, y0 - 0.01, 0, rz=r.normal(0, 0.012), s=(1, (top - y0 - 0.02) / 2.45, 1))
        for d in np.arange(92.4 if s == DOOR[0] else 86.4, 103.5, 1.95):
            if r.random() < 0.86:
                T.put("leaded", d, s * (hull(d, y0 + 1.2) - 0.75), y0 + 0.28, -s * math.pi / 2, rx=r.normal(0, 0.02))
                P.append(refine(box(0.16, 0.34, 1.86, CREAM), 1.2).T(s * (hull(d, y0 + 1.2) - 0.75), y0, zd(d)))      # its sill
            P.append(refine(box(0.12, top - y0, 0.14, CREAM), 1.5).T(s * (hull(d, y0 + 1.2) - 0.76), y0, zd(d + 0.97)))
        for d in np.arange(85.6, 103.5, 1.24):
            if r.random() < 0.0:
                pass
        for d in (88.4, 93.4, 98.4, 102.6):
            for x in (6.7, 10.6):
                T.put("lamp", d, s * x, top - 0.25, 0)
        P.append(refine(floor(L0, ZB, D_ + 0.02, lambda d: 0.5), 9) if False else Mesh())
    P.append(corrode(cross(ZB - 0.1, y0, top, [(-5.2, -3.4, y0 + 0.02, y0 + 2.1), (3.4, 5.2, y0 + 0.02, y0 + 2.1)], CREAM), 0.3, 256, cell=1.8, fine=0.8))      # towards the dining saloon: blocked
    P.append(cross(ZB + 1.6, y0 - 0.2, top + 0.2, (), DARKS)); P.append(floor(ZB - 0.2, ZB + 1.6, D_, lambda d: half(d, D_) - 0.06, col=SILT)); P.append(floor(ZB - 0.2, ZB + 1.6, C_, lambda d: half(d) - 0.06, col=DARKS))
    for x in np.arange(-11.8, 11.9, 1.24):
        if abs(abs(x) - 4.3) > 1.6 and r.random() < 0.85:
            T.put("panel", ZB - 0.16, x, y0, 0.0, s=(1.0, (top - y0 - 0.1) / 2.35, 1.0))
    for x, rz in ((-3.4, 0.3), (5.2, -0.25), (3.9, 0.0)):
        T.put("door", ZB + 0.6, x, y0 + 0.1, r.uniform(-0.4, 0.4), rx=0.5, rz=rz)
    for d, x in ((95.4, -7.2), (97.6, 6.5), (99.8, -10.3), (87.0, -10.8), (100.5, 1.5), (98.0, -2.4)):
        T.put("chair", d, x, y0 + 0.24, r.uniform(0, 6), rx=r.choice([1.4, -1.45])); T.put("chair", d + 0.7, x + 0.9, y0, r.uniform(0, 6))
    for d, x in ((92.8, 1.2), (89.4, -2.0), (96.4, -5.8)):
        T.put("lamp:f", d, x, y0 + 0.62 - (0.36 if d > 96 else 0), r.uniform(0, 6), rx=math.pi - 0.2)
    P += cables(r, L0 + 0.5, ZB - 0.5, -12.5, 12.5, top - 0.05, 46, lambda x, d: abs(x) < SX + 0.4 and S0 - 0.4 < d < S1 + 0.4)
    # the heap at the foot of the shaft: silt, boards, pieces of the balustrade
    def heap(X, Z):
        p = np.stack([X.ravel(), 0 * X.ravel(), Z.ravel()], 1); d = L / 2 - Z; m = np.hypot(X / 4.0, (d - 90.9) / 4.4)
        ed = np.exp(-np.minimum(d - L0, ZB - d) / 0.8) * 0.25; w = np.array([[hull(q, y0 + 0.2) for q in row] for row in d]); side = np.exp(-np.maximum(w - np.abs(X), 0) / 0.9) * 0.45
        return y0 - 0.06 + 0.85 * np.exp(-m ** 2 * 1.3) + ed + side + 0.28 * (fbm(p, 0.5, 33, 4).reshape(X.shape) - 0.42)
    g = grid(-13.4, 13.4, zd(ZB - 0.1), zd(L0 + 0.02), 40, 32, heap, SILT); w = np.array([hull(d, y0 + 0.2) for d in dist(g.v)]); g.v[:, 0] = np.clip(g.v[:, 0], -w, w); P.append(g)
    P += [m.T(0, 0.55, 0) for m in clutter(r, 88.2, 93.6, -2.6, 2.6, y0, 42)] + clutter(r, 86, 103, -11, 11, y0 + 0.08, 60)
    for _ in range(9):                                                                 # wrought-iron scrolls of the balustrade
        a = np.linspace(0, 2 * math.pi, 13); x, d = r.uniform(-2.4, 2.4), r.uniform(88.6, 93.2); m = merge([tube([(0.16 * math.cos(q) + 0.2 * k, 0.16 * math.sin(q), 0) for q in a], 0.016, BRONZE, seg=4) for k in range(3)] + [tube([(-0.25, s * 0.2, 0), (0.65, s * 0.2, 0)], 0.02, BRONZE, seg=4) for s in (-1, 1)])
        P.append(m.R(r.normal(-1.3, 0.3), 0, r.normal(0, 0.3)).R(0, r.uniform(0, 6), 0).T(x, y0 + 0.75 - 0.05 * abs(x), zd(d)))
    # the gangway door: its leaves swung in, a lobby with an iron grille
    s, d0, wd, ht = DOOR; xh = float(skin(d0, y0 + 1, s))
    for e in (-1, 1):
        P.append(refine(box(0.06, ht - 0.05, wd / 2, STEEL), 0.8).T(0, 0, -e * wd / 4).R(0, -e * s * (1.25 if e > 0 else 1.0), 0).T(s * (xh - 0.36), y0 + 0.03, zd(d0 - e * wd / 2)))
        P.append(refine(box(0.4, ht, 0.12, DARKS), 1.0).T(s * (xh - 0.42), y0, zd(d0 + e * (wd / 2 + 0.06))))
    P.append(refine(box(0.4, 0.12, wd + 0.2, DARKS), 1.0).T(s * (xh - 0.42), y0 + ht - 0.02, zd(d0)))
    # ── everything is closed at both ends; bed of silt in the corridors ──
    P.append(cross(ZA, D_ - 0.2, BOAT, (), DARKS, hw=None)); P.append(cross(ZB, C_, BOAT, (), CREAM))
    m = merge([p for p in P if len(p.v)])
    out = np.abs(m.v[:, 0]) - (half(dist(m.v), np.minimum(m.v[:, 1], C_)) - 0.04)
    m.v[:, 0] -= np.sign(m.v[:, 0]) * np.where(m.v[:, 1] < A_ - 0.1, np.maximum(out, 0), 0)
    return [m]


def torn_end(T, r):
    """Where she broke: the decks one on another, the boilers of the last stokehold in view."""
    P = []; cs = [(124.0, 139.0, 4.6)]
    P.append(cross(121.0, TT, BOAT - 0.5, (), DARKS))
    for y, hol, sd in ((C_, [], 1), (D_, cs, 2), (E_, cs, 3), (F_, cs, 4), (G_, cs, 5), (TT, [], 6)):
        P.append(corrode(floor(121.0, 148, y - float(sheer(130)), lambda d, y=y: half(d, y) - 0.08, hol, DARKS), 0.5 if y > 2 else 0, 260 + sd, cell=3.0, fine=1.5, size=0.42))
        if y > 2:
            for d in np.arange(122, 139, 1.83):
                w = float(half(d, y)) - 0.15; c = 4.65 if hol else 0.0
                for a, b in ((-w, -c), (c, w)):
                    P.append(tear(refine(bar((a, y - 0.03, zd(d)), (b, y - 0.03, zd(d)), 0.26, 0.1, DARKS, 5), 1.5), past, thick=0))
    for s in (-1, 1):
        for d in np.arange(121.9, 143, 0.91 * 2):                                       # frames of the hull
            ys = np.linspace(TT, C_, 12); x = np.array([float(half(d, q)) for q in ys]) - 0.05
            v = np.vstack([np.c_[s * x, ys, 0 * x + zd(d)], np.c_[s * (x - 0.26), ys, 0 * x + zd(d)]]); i = np.arange(11)
            m = Mesh(v, np.vstack([np.stack([i, i + 1, i + 13], 1), np.stack([i, i + 13, i + 12], 1)]), DARKS); P.append(tear(m, lambda p: past(p) - 1.2, thick=0, crumbs=0.2))
        m = wall((s * 4.6, zd(124)), (s * 4.6, zd(140)), G_, C_, [], DARKS, 2.0); P.append(corrode(m, 0.4, 270 + s))
    for k in range(5):
        T.put("boiler", 141.6 + 0.5 * math.sin(k * 2.1), -9.9 + 4.95 * k, TT + 2.75, math.pi, rz=0.05 * math.sin(k * 3))
    for k in range(5):
        x = -9.9 + 4.95 * k; P.append(refine(box(3.4, 0.55, 5.2, DARKS), 2.0).T(x, TT, zd(138.6)))
        P.append(tube([(x + 0.5, TT + 5.0, zd(140.4)), (x + 0.6, 7.9, zd(139.9)), (x * 0.7, 8.7, zd(138)), (x * 0.4, 10.4, zd(133))], 0.17, STEEL, seg=8))
    for i in range(34):                                                                 # torn plates standing out
        y = r.uniform(3, BOAT - 1); x = r.uniform(-1, 1) * (float(half(138, y)) if y < C_ else 12.5); w = 3.5 * float(sstep(9, 24, y)) * 2
        p = refine(torn_plate(r.uniform(1.6, 4.5), r.uniform(1.5, 4.5), (np.array(BLACK) * 1.8) if y < C_ else WHITE, 300 + i, r.uniform(0.3, 1.0), 1), 2.2)
        P.append(p.R(r.uniform(-0.7, 0.7), r.uniform(-0.4, 0.4), r.uniform(-0.9, 0.9)).T(x, y, zd(BREAK - w + r.uniform(-2.0, 0.4))))
    for i in range(26):
        y = r.uniform(5, BOAT - 2); x = r.uniform(-1, 1) * 12; w = 7.0 * float(sstep(9, 24, y))
        P.append(bent_frame(r.uniform(2.5, 6), r.uniform(-1.4, 1.4), DARKS, 340 + i).R(0, math.pi / 2 + r.normal(0, 0.5), r.normal(0, 0.4)).T(x, y, zd(BREAK - w - 1)))
    P += [refine(m, 1.5) for m in cables(r, 126, 134, -11, 11, C_, 30)]
    return P


# ── The stern: fallen in on itself, 600 m away ───────────────────────────────
S_A, S_Z = 161.0, L - 0.05


def half_s(d, y=None):
    """Half width of the after body: full, with the counter over the screws."""
    t = 1 - np.asarray(d, float) / L; w = np.where(t < 0.12, 0.32 + 0.68 * np.sin(np.clip(t, 0, 0.12) / 0.12 * math.pi / 2), 1.0)
    if y is None:
        return B / 2 * w
    yb = np.where(t < 0.07, C_ * 0.55 * (np.maximum(0.07 - t, 0) / 0.07) ** 1.6, 0.0); u = np.clip((np.asarray(y, float) - yb) / (C_ + sheer(d) - yb), 0, 1)
    return B / 2 * w * (1 - (1 - u) ** (2.2 + 6.0 * w ** 3))


def crushed(v):
    """The decks fell on each other, the sides opened out like a peel; the poop kept some of its shape."""
    d, y, x = L / 2 - v[:, 2], v[:, 1], v[:, 0]; aft = sstep(228, 250, d); fwd = sstep(196, S_A, d)
    keep = 0.34 + 0.34 * aft; out = v.copy()
    out[:, 1] = np.where(y > 7, 7 + (y - 7) * (keep + 0.05 * np.sin(d * 0.31 + x * 0.2)), y)
    edge = np.clip(np.abs(x) / (B / 2), 0, 1.05); up = sstep(5, 22, y)
    out[:, 0] += np.sign(x) * edge ** 3 * up * (4.5 * (1 - aft) + 3.5 * fwd) * (0.7 + 0.6 * noise3(np.stack([d, 0 * d, np.sign(x) * 9], 1), 0.09, 3)); out[:, 1] -= edge ** 4 * up * (3.2 * (1 - aft))
    w = (1.0 + 1.0 * fwd) * (1 - 0.6 * aft)
    for c in (0, 1, 2):
        out[:, c] += (fbm(v, 0.12, 80 + c, 3) - 0.5) * 2 * w * (1.0 if c == 1 else 1.3)
    return out


def place_s(v):
    v = np.asarray(v, float).copy(); v[:, 2] -= (zd(160.0) + zd(L)) / 2
    m = Mesh(v).R(0, math.pi, 0.1).T(14, -4.8, -600)
    return m.v


def engine(r, broken):
    """One of the two four-cylinder steam engines, 12 m high, on its bed; forward end at z = 0, going aft (-z)."""
    P = [box(5.2, 1.0, 17.5, DARKS).T(0, 0, -8.75)]
    for k, (z, rad) in enumerate(((-2.4, 1.23), (-6.6, 0.75), (-10.8, 1.07), (-15.0, 1.23))):
        for s in (-1, 1):                                                            # the columns
            P.append(refine(box(0.75, 6.6, 1.0, STEEL), 1.6).T(0, -3.3, 0).R(0, 0, s * 0.2).T(s * 1.75, 4.2, z)); P.append(box(0.3, 0.3, 3.4, STEEL).T(s * 1.45, 4.6, z + 2.1))
        P.append(cyl(0.16, 0.16, 5.0, STEEL, seg=8).T(0, 2.6, z)); P.append(cyl(0.9, 0.9, 0.35, STEEL, seg=14).R(math.pi / 2, 0, 0).T(0, 1.9, z)); P.append(refine(box(0.5, 1.3, 0.6, STEEL), 1.0).T(0.3 * (k % 2), 1.4, z))
        if broken and k == 0:
            continue
        h = 3.4; q = rad + 0.35
        P.append(lathe([(q + 0.15, 0), (q + 0.15, 0.2), (q, 0.24), (q, 1.2), (q + 0.06, 1.25), (q + 0.06, 1.4), (q, 1.45), (q, h - 0.4), (q + 0.18, h - 0.36), (q + 0.18, h - 0.1), (q - 0.1, h), (0, h + 0.12)], STEEL, seg=18).T(0, 7.3, z))
        P += [cyl(0.09, 0.09, 0.12, DARKS, seg=6).T((q + 0.05) * math.cos(a), 7.3 + h - 0.1, z + (q + 0.05) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 15)[:-1]]
        P.append(refine(box(1.0, 2.4, 1.1, STEEL), 1.3).T(q + 0.4, 7.6, z))
        P.append(tube([(q + 0.5, 9.9, z), (q + 0.6, 10.9, z - 0.8), (q + 0.4, 10.6, z - 2.6)], 0.24, STEEL, seg=8))
    P.append(cyl(0.3, 0.3, 17.0, STEEL, seg=10).R(-math.pi / 2, 0, 0).T(0, 1.9, -0.2))
    for y in (4.2, 7.1):                                                              # gratings and their rails
        for s in (-1, 1):
            P.append(corrode(sheet(0.9, 16.5, 1.4, STEEL).T(s * 3.0, y, -8.6), 0.6, 300 + int(y) + s, brk=False, cell=1.4, fine=0.8))
            P += [tube([(s * 3.4, y, -1 - 1.9 * k), (s * 3.4 + r.normal(0, 0.1), y + 1.0, -1 - 1.9 * k)], 0.035, STEEL, seg=4) for k in range(9)]; P.append(tube([(s * 3.4, y + 1.0 - 0.1 * (k % 2), -1 - 1.9 * k) for k in range(9)], 0.03, STEEL, seg=4))
    return merge(P)


def screw(rr, n, seed):
    """A propeller, axis along z."""
    P = [lathe([(0.2, 0.9), (0.62, 0.6), (0.7, 0), (0.62, -0.6), (0, -0.62)], BRONZE, seg=14, axis="z")]
    u = np.linspace(0, 1, 7); q = np.linspace(-1, 1, 5)
    for k in range(n):
        v = []
        for a in u:
            w = 0.42 * rr * math.sin(math.pi * (0.16 + 0.80 * a)) ** 0.8; tw = 1.0 - 0.62 * a
            for b in q:
                v.append((b * w * math.cos(tw), 0.5 + a * (rr - 0.5), b * w * math.sin(tw) + 0.1 * (1 - b * b)))
        f = [t for i in range(6) for j in range(4) for c in [i * 5 + j] for t in ((c, c + 5, c + 1), (c + 1, c + 5, c + 6))]
        back = np.array(v) - [0, 0, 0.09]; P += [Mesh(v, f, BRONZE).R(0, 0, 2 * math.pi * k / n), Mesh(back, [t[::-1] for t in f], BRONZE).R(0, 0, 2 * math.pi * k / n)]
    return merge(P)


def stern():
    r = np.random.default_rng(2912); T = Things(lambda p: place_s(crushed(p)), qmul(_q(math.pi, 1), _q(0.1, 2))); P, Q = [], []
    torn = lambda p: S_A + 3 * strakes(p, 14, amp=2.0) + 6.0 * sstep(6, 22, p[:, 1]) - dist(p)
    # the shell, plate by plate, more hole than steel along the middle
    ds = np.r_[np.arange(156, 262, 1.6), np.arange(262, S_Z, 0.8), S_Z]; ys = np.array([0.02, 1.4, 3.2, 5.1, 7.0, 8.9, 9.9, 10.8, 11.8, 12.7, 13.7, 14.6, 15.5, 16.4, 17.3, 18.1, 19.6, 21.0, 22.3]); n = len(ys)
    for s in (-1, 1):
        D_g, Y = np.meshgrid(ds, ys, indexing="ij"); t = 1 - D_g / L; yb = np.where(t < 0.07, C_ * 0.55 * (np.maximum(0.07 - t, 0) / 0.07) ** 1.6, 0); Y = np.maximum(Y + sheer(D_g), yb)
        X = half_s(D_g, np.minimum(Y, C_ + sheer(D_g))); row = np.searchsorted(ROWS, Y - sheer(D_g) + 0.01) ; X = X + 0.08 * (row % 2)
        i, j = np.meshgrid(np.arange(len(ds) - 1), np.arange(n - 1), indexing="ij"); q = (i * n + j).ravel(); f = np.vstack([np.stack([q, q + n, q + 1], 1), np.stack([q + 1, q + n, q + n + 1], 1)])
        m = Mesh(np.stack([(s * X).ravel(), Y.ravel(), zd(D_g).ravel()], 1), f if s > 0 else f[:, ::-1]); h = rng_hash(np.floor(D_g / PL).ravel().astype(int), row.ravel(), 0 * row.ravel() + s + 3)
        m.c = np.where((Y.ravel() < WL)[:, None], RED, np.where((Y.ravel() > 20)[:, None], np.array(WHITE) * 0.8, BLACK)) * (0.75 + 0.5 * h)[:, None]
        P.append(corrode(m, 0.85, 401 + s, cell=4.0, fine=2.2, brk=False, size=0.26, cut=torn, edge=1, where=lambda p: sstep(5, 10, p[:, 1]) * (0.75 - 0.4 * sstep(232, 250, dist(p)))))
    xe = np.linspace(-float(half_s(S_Z)), float(half_s(S_Z)), 7); ye = [C_ * 0.55, 15.0, 19.6, 22.6]; v = [(x * float(half_s(S_Z, y)) / float(half_s(S_Z)), y, zd(S_Z)) for y in ye for x in xe]
    P.append(Mesh(v, [t for i in range(3) for j in range(6) for c in [i * 7 + j] for t in ((c, c + 1, c + 7), (c + 1, c + 8, c + 7))], BLACK))
    # what is left of the decks, one on another
    hw = lambda d: half_s(d) - 0.05
    for y, a, b, rot, sd in ((D_, 160, 262, 0.55, 1), (C_, 160, 268, 0.7, 2), (B_, 160, 208, 0.85, 3), (B_, 226.5, S_Z, 0.34, 4), (A_, 164, 203, 0.95, 5), (BOAT, 168, 200, 1.0, 6)):
        hol = [(214, 220, 3.2)] if y == C_ else [(237.3, 242.7, 3.0)] if sd == 4 else []
        P.append(corrode(floor(a, b, y, hw, hol), rot, 410 + sd, cell=4.0, fine=2.3, brk=False, size=0.24, cut=torn, edge=1))
        for d in np.arange(max(a, 166), min(b, 262), 2.75):
            if r.random() < 0.7: w = float(half_s(d)) - 0.3; P.append(refine(bar((-w, y - 0.04, zd(d)), (w, y - 0.04, zd(d)), 0.26, 0.12, DARKS, 5), 3.0))
    P.append(corrode(cross(226.6, C_, B_ + 0.3, [(-4.6, -3.6, C_, C_ + 2.0), (3.6, 4.6, C_, C_ + 2.0)], WHITE, hw=13.2), 0.5, 420, brk=False)); P.append(cross(229.5, C_ - 0.2, B_, (), DARKS, hw=13.2))
    for y, sd in ((B_, 1), (A_, 2)):
        for s in (-1, 1):
            hs = [(1.2 + 2.3 * k, 1.5, 0.9, 1.1) for k in range(15)]; P.append(corrode(wall(*(((s * 11, zd(203)), (s * 11, zd(167))) if s > 0 else ((s * 11, zd(167)), (s * 11, zd(203)))), y, y + 2.6, hs, WHITE), 0.85, 425 + sd * 2 + s, brk=False, fine=1.4, size=0.35))
    # poop: hatch, docking bridge, cranes, bitts, rails; the mainmast lying over
    yp = lambda d: B_ + float(sheer(d))
    for a, b in (((3, 237.3), (-3, 237.3)), ((-3, 237.3), (-3, 242.7)), ((-3, 242.7), (3, 242.7)), ((3, 242.7), (3, 237.3))):
        P.append(wall((a[0], zd(a[1])), (b[0], zd(b[1])), yp(240) - 1.5, yp(240) + 0.75, [], STEEL))
    P.append(sheet(6, 5.4, 1.5, SILT).T(0, yp(240) - 1.2, zd(240)))
    for s in (-1, 1):
        T.put("crane", 246.5, s * 5.4, yp(246), s * 0.7); P.append(jib((s * 5.9, yp(246) + 1.7, zd(245.9)), (s * 9.5, yp(246) + 0.4, zd(240.4)))); T.put("crane", 222.5, s * 5.2, C_ + 0.2, s * 2.4); T.put("winch", 234.5, s * 4.6, yp(234), 0.0 if s > 0 else math.pi)
        T.put("capstan", 254.5, s * 4.4, yp(254), 0.4); T.put("cowl", 231.5, s * 6.5, yp(231), 2.6)
        for d in (233.0, 250.0, 259.5): T.put("bitts", d, s * (float(half_s(d)) - 1.2), yp(d), 0)
        P.append(railing([(s * (float(half_s(d)) - 0.15), yp(d), zd(d)) for d in np.linspace(229, S_Z, 26)], 430 + s, STEEL, h=1.1, gap=0.38, post=1.5)); P.append(tube([(s * 3.0, yp(258), zd(258)), (s * 3.0, yp(258) + 2.6, zd(258))], 0.12, STEEL, seg=6))
    P.append(corrode(sheet(17, 2.0, 1.5, STEEL).T(0, yp(258) + 2.6, zd(258)), 0.5, 435, brk=False, fine=0.8))
    P.append(tube([(0.4, C_ + 0.4, zd(222)), (1.6, B_ + 2.4, zd(231)), (3.6, B_ + 1.2, zd(243)), (5.4, B_ + 0.9, zd(255))], 0.4, STEEL, seg=10))
    for i in range(60):                                                              # plates bent up and thrown over the heap and round it
        d = r.uniform(S_A, 232); s = r.choice([-1, 1]); lie = r.random() < 0.5; y = r.uniform(12, 23); x = r.uniform(-11, 11) if lie else s * r.uniform(10, 14)
        p = refine(torn_plate(r.uniform(2, 6), r.uniform(1.5, 4.5), (np.array(BLACK) * 1.8) if r.random() < 0.6 else WHITE, 500 + i, r.uniform(0.3, 1.0), 1), 2.4)
        P.append((p.R(r.normal(0, 0.35), 0, r.normal(0, 0.35)) if lie else p.R(0, 0, s * r.uniform(0.9, 1.7))).R(0, r.uniform(0, 6.28) if lie else r.normal(0, 0.4), 0).T(x, y, zd(d)))
    for i in range(40):
        P.append(bent_frame(r.uniform(2.5, 7), r.uniform(-1.5, 1.5), DARKS, 600 + i).R(r.normal(0, 0.3), r.uniform(0, 6.28), r.normal(0, 0.6)).T(r.uniform(-12, 12), r.uniform(12, 24), zd(r.uniform(S_A, 225))))
    # what kept its shape: the engines at the torn end, the shafts, the screws and the rudder
    for s in (-1, 1):
        Q.append(engine(r, s > 0).T(s * 4.3, 1.2, zd(163.5 + 0.8 * s)))
        Q.append(screw(3.55, 3, 1).R(0, 0, 0.5 + s).T(s * 7.5, 6.4, zd(256.8))); Q.append(cyl(0.55, 0.75, 9.5, BLACK, seg=12).R(math.pi / 2, 0, 0).T(s * 7.4, 6.4, zd(256.6))); Q.append(refine(box(5.2, 0.6, 3.2, BLACK), 1.4).R(0, 0, s * 0.25).T(s * 4.8, 5.6, zd(254)))
    Q.append(screw(2.55, 4, 2).R(0, 0, 0.3).T(0, 6.0, zd(261.5))); Q.append(cyl(0.7, 0.9, 6, BLACK, seg=12).R(math.pi / 2, 0, 0).T(0, 6.0, zd(261.3)))
    rud = refine(box(0.45, 16.5, 4.4, BLACK), 1.5); Q.append(rud.R(0, 0.35, 0).T(0.5, 1.0, zd(266.0)))
    Q.append(crumple(refine(box(1.2, 11.5, 1.6, BLACK), 1.5), 0.15, 0.4, 8) or Mesh())
    Q[-1] = refine(box(1.1, 11.0, 1.5, BLACK), 1.5).T(0, 1.0, zd(263.2))
    m = merge([p for p in P if p is not None and len(p.v)]); m.v = crushed(m.v); m = merge([m] + Q); m.v = place_s(m.v)
    print("stern", len(m.f))
    return m, T


def bow():
    """-> (outside, inside, the pieces with baked detail): meshes laid on the seabed; the last, a Things."""
    r = np.random.default_rng(1912); T = Things()
    out = shell(T) + forecastle(T, r) + welldeck(T, r) + superstructure(T, r) + torn_end(T, r)
    ins = staircase(T, r)
    res = []
    for n, P in (("out", out), ("in", ins)):
        m = merge([p for p in P if p is not None and len(p.v)])
        m.v = place(sagging(m.v)); res.append(m); print(n, len(m.f))
    return res[0], res[1], T


if __name__ == "__main__":
    bow()
