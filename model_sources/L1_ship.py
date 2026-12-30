"""
B-17F «Black Jack»: whole as in 1943, or as the wreck off Cape Vogel. Used by L1_black_jack.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After the published dimensions and photographs of the B-17F, not drawings: a hollow fuselage with its frames, the bays inside with what stood in them, wings, engines, turrets. The wreck after divers' accounts: upright on the sand, almost
whole, the nose crumpled, the propellers twisted, the guns in their turrets. Which panels are missing and the inside in detail are approximate. All the crew got ashore.
"""
import math

import numpy as np

from hullkit import corrode
from meshkit import Mesh, merge, box, cyl, lathe, tube, crumple, fbm, sstep
from sailkit import lettering, FONT5x7
from wreckkit import refine

L = 22.7; P2 = math.pi / 2; zd = lambda d: L / 2 - d                                        # d = metres from the nose; x + = port; y over the axis of the fuselage
NEWC = dict(od=(0.29, 0.29, 0.2), low=(0.52, 0.53, 0.52), dark=(0.09, 0.09, 0.1), glass=(0.16, 0.21, 0.25), frame=(0.42, 0.45, 0.33), metal=(0.55, 0.55, 0.53), seat=(0.3, 0.3, 0.22), tyre=(0.06, 0.06, 0.06), blue=(0.1, 0.14, 0.32), white=(0.88, 0.88, 0.86), yellow=(0.85, 0.7, 0.15), wood=(0.45, 0.34, 0.2), bottle=(0.7, 0.62, 0.2))
OLDC = dict(od=(0.44, 0.45, 0.38), low=(0.5, 0.51, 0.47), dark=(0.27, 0.26, 0.23), glass=(0.3, 0.34, 0.33), frame=(0.45, 0.46, 0.38), metal=(0.5, 0.5, 0.45), seat=(0.4, 0.38, 0.32), tyre=(0.24, 0.23, 0.21), blue=(0.33, 0.37, 0.42), white=(0.62, 0.62, 0.57), yellow=(0.6, 0.56, 0.36), wood=(0.38, 0.32, 0.23), bottle=(0.5, 0.47, 0.32))
ST = np.array([(0.0, 0.42, 0.45, -0.1), (0.25, 0.6, 0.64, -0.08), (0.7, 0.78, 0.84, -0.05), (1.5, 0.96, 1.05, -0.02), (2.8, 1.09, 1.26, 0.0), (4.4, 1.15, 1.36, 0.0), (7.0, 1.16, 1.36, 0.0), (9.6, 1.14, 1.3, 0.0), (12.0, 1.06, 1.18, 0.02), (14.4, 0.93, 1.03, 0.1), (17.0, 0.74, 0.86, 0.22), (19.5, 0.54, 0.7, 0.35), (21.4, 0.42, 0.6, 0.45), (22.7, 0.36, 0.52, 0.5)])
sec = lambda d: tuple(np.interp(d, ST[:, 0], ST[:, k]) for k in (1, 2, 3)); keep = lambda P: merge([m for m in P if m is not None and len(m.f)]); FLOOR = -0.62


def flip(m, t=0.0): return Mesh(m.v, m.f[:, ::-1], m.c)


def loft(R, col, closed=True, ends=()):
    """Rings of points -> skin; ends: which rings are closed with a cap."""
    n = len(R[0]); v = [p for r in R for p in r]; f = [q for i in range(len(R) - 1) for j in range(n if closed else n - 1) for a in [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n)] for q in ((a[0], a[2], a[1]), (a[1], a[2], a[3]))]
    for e in ends: b = (e % len(R)) * n; v.append(tuple(np.mean(R[e], 0))); c = len(v) - 1; f += [(c, b + j, b + (j + 1) % n) if e == 0 else (c, b + (j + 1) % n, b + j) for j in range(n)]
    return Mesh(v, f, col)


def out(m, c):
    """Triangles turned to face away from the axis c(vertices)."""
    t = m.v[m.f]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); g = t.mean(1); w = (n * (g - c(g))).sum(1) < 0; m.f = np.where(w[:, None], m.f[:, ::-1], m.f); return m


def tone(m, C, y0=lambda v: -0.35): k = sstep(-0.12, 0.12, m.v[:, 1] - y0(m.v))[:, None]; m.c = np.array(C["low"])[None] * (1 - k) + np.array(C["od"])[None] * k; return m


# ── fuselage ──────────────────────────────────────────────────────────────────────────────────────
def openings(p):
    """What is open on the wreck: the nose, the windows of the cockpit, the hatch of the radio room, the waist, the door, the tail gunner's panes."""
    d, x, y = L / 2 - p[:, 2], p[:, 0], p[:, 1]; b = lambda a, e, lo, hi: np.minimum(np.minimum(d - a, e - d), np.minimum(y - lo, hi - y)); top = lambda a, e, w: np.minimum(np.minimum(d - a, e - d), np.minimum(w - np.abs(x), y - 0.6)); n = 0.3 * (fbm(p, 0.9, 5, 3) - 0.5)
    q = [0.75 - d + 1.2 * n, b(1.5, 2.1, 0.0, 0.5), b(3.35, 3.95, 0.98, 1.6), np.where(x > 0, b(4.05, 4.6, 0.98, 1.36), b(4.05, 4.75, 0.98, 1.36)), top(9.5, 10.7, 0.55), b(13.0, 14.3, -0.08, 0.72), np.where(x < 0, b(16.0, 16.8, -0.5, 0.75), -9), top(6.15, 7.05, 0.45), b(21.6, 22.3, 0.62, 0.95), np.where(y < -0.9, np.minimum(np.minimum(d - 11.5, 12.6 - d), 0.55 - np.abs(x)), -9)]
    return np.max(q, 0) * 3.0


def fuselage(C, new):
    ds = np.unique(np.r_[ST[:, 0], np.linspace(0.5, L, 46)]); a = np.linspace(0, 2 * math.pi, 33)[:-1]; hump = lambda d: 0.52 * math.exp(-(max(0, d - 4.6) / 3.6) ** 2) * float(sstep(2.6, 3.9, np.array(d)))          # the cockpit's roof, running back into the spine
    R = []
    for d in ds: w, h, c = sec(d); k = hump(d); R.append([(w * math.cos(q) * (1 - 0.3 * k * max(0, math.sin(q)) ** 2), c + h * math.sin(q) + k * max(0.0, math.sin(q)) ** 1.6, zd(d)) for q in a])
    m = out(loft(R, C["od"], ends=(-1,) if not new else (0, -1)), lambda g: np.c_[0 * g[:, 0], sec(L / 2 - g[:, 2])[2], g[:, 2]]); P = []
    if new: P.append(tone(refine(m, 0.8), C))
    else:
        t = tone(corrode(m, 0.015, 3, cell=0.9, fine=0.32, cut=lambda p: np.maximum(openings(p), 3.4 * (fbm(p, 0.55, 9, 3) - 0.74)), size=0.7, thick=0.02), C); i = Mesh(t.v.copy(), t.f[:, ::-1], np.tile(C["frame"], (len(t.v), 1))); w, h, c = sec(L / 2 - i.v[:, 2]); i.v[:, 0] *= 1 - 0.03 / w; i.v[:, 1] = c + (i.v[:, 1] - c) * (1 - 0.03 / h); P += [t, i]
    ring = lambda d, s=0.955: [(s * w * math.cos(q) * (1 - 0.3 * hump(d) * max(0, math.sin(q)) ** 2), c + s * (h * math.sin(q) + hump(d) * max(0.0, math.sin(q)) ** 1.6), zd(d)) for w, h, c in [sec(d)] for q in np.linspace(0, 2 * math.pi, 25)]
    if new: return P
    P += [tube(ring(d), 0.032, C["frame"], seg=4) for d in np.arange(1.3, 21.8, 0.72)]                                                                                                                                   # frames and stringers
    for q in np.linspace(0, 2 * math.pi, 15)[:-1]: P.append(tube([(0.965 * w * math.cos(q) * (1 - 0.3 * hump(d) * max(0, math.sin(q)) ** 2), c + 0.965 * (h * math.sin(q) + hump(d) * max(0.0, math.sin(q)) ** 1.6), zd(d)) for d in np.linspace(1.0, 21.6, 30) for w, h, c in [sec(d)]], 0.018, C["frame"], seg=3))
    return P


def bulkhead(C, d, door=(0.36, -0.6, 0.85), solid=True):
    """A bulkhead across the fuselage with its doorway."""
    w, h, c = sec(d); w, h = 0.95 * w, 0.95 * h; q = np.linspace(0, 2 * math.pi, 41); o = [(w * math.cos(e), c + h * math.sin(e)) for e in q]; x, y0, y1 = door; i = [(np.clip(a * 3, -x, x), np.clip(c + (b - c) * 3, y0, y1)) for a, b in o]
    return keep([Mesh([(a, b, zd(d) + e) for a, b in o] + [(a, b, zd(d) + e) for a, b in i], [t for j in range(40) for t in (((j, j + 1, j + 41), (j + 1, j + 42, j + 41)) if e > 0 else ((j, j + 41, j + 1), (j + 1, j + 41, j + 42)))], C["frame"]) for e in (-0.02, 0.02)] + [tube([(a, b, zd(d)) for a, b in ((x, y0), (x, y1), (-x, y1), (-x, y0))], 0.03, C["metal"], seg=5)])


def seat(C, s=1.0): return keep([box(0.5 * s, 0.09, 0.5 * s, C["seat"]).T(0, 0.38, 0), box(0.5 * s, 0.72, 0.08, C["seat"]).R(-0.12, 0, 0).T(0, 0.44, -0.24 * s)] + [tube([(a * 0.2, 0, b * 0.2), (a * 0.2, 0.4, b * 0.2)], 0.025, C["metal"], seg=5) for a in (-1, 1) for b in (-1, 1)])


def gun50(C, ln=1.45): return keep([box(0.11, 0.17, 0.7, C["dark"]).T(0, -0.085, -0.35), tube([(0, 0, 0), (0, 0, 0.75)], 0.042, C["dark"], seg=8), tube([(0, 0, 0.7), (0, 0, ln)], 0.022, C["dark"], seg=6), box(0.05, 0.12, 0.05, C["dark"]).T(0, -0.05, -0.78)])


def inside(C):
    """Nose, cockpit, bomb bay, radio room, waist and tail."""
    f = lambda a, b, y=FLOOR, k=0.8: keep([refine(box(2 * k * min(sec(a)[0], sec(b)[0]), 0.05, b - a, C["wood"]), 0.8).T(0, y, zd((a + b) / 2))]); P = [f(0.95, 3.2, -0.55, 0.72), f(3.3, 7.0, 0.02, 0.86), f(3.3, 7.0, -0.86, 0.7), f(9.4, 11.4), f(12.7, 17.6, -0.6, 0.72)]
    P += [bulkhead(C, 3.25, (0.32, -0.75, 0.0)), bulkhead(C, 7.05, (0.3, -0.62, 0.75)), bulkhead(C, 9.35, (0.3, -0.62, 0.8)), bulkhead(C, 11.4, (0.32, -0.6, 0.82)), bulkhead(C, 17.6, (0.26, -0.4, 0.75))]
    P += [seat(C, 0.8).T(0.15, -0.5, zd(1.5)), refine(box(0.55, 0.05, 1.0, C["wood"]), 0.6).T(0.55, 0.0, zd(2.5)), lathe([(0.09, 0), (0.12, 0.25), (0.08, 0.5), (0, 0.55)], C["dark"], seg=10).T(0, -0.5, zd(0.95))]                       # the bombardier's seat and sight, the navigator's table
    for s in (-1, 1): P += [seat(C).T(s * 0.52, 0.05, zd(4.6)), tube([(s * 0.45, 0.05, zd(4.05)), (s * 0.45, 0.62, zd(4.15))], 0.03, C["metal"], seg=6), tube([(s * 0.45 + 0.17 * math.cos(q), 0.72 + 0.14 * math.sin(q), zd(4.15)) for q in np.linspace(-3.9, 0.76, 12)], 0.018, C["dark"], seg=5)] + [box(0.12, 0.05, 0.24, C["metal"]).T(s * 0.52 + e * 0.16, 0.2, zd(3.75)) for e in (-1, 1)]
    P += [refine(box(1.7, 0.46, 0.12, C["dark"]), 0.7).T(0, 0.52, zd(3.62)), box(0.26, 0.5, 0.5, C["dark"]).T(0, 0.05, zd(4.0))] + [cyl(0.055, 0.055, 0.03, C["metal"], seg=10).R(P2, 0, 0).T(x, y, zd(3.62) - 0.08) for x in np.linspace(-0.7, 0.7, 9) for y in (0.64, 0.84)] + [tube([(x, 0.5, zd(4.0)), (x, 0.7, zd(4.1))], 0.015, C["metal"], seg=4) for x in (-0.09, -0.03, 0.03, 0.09)]
    P += [tube([(0, FLOOR, zd(7.1)), (0, FLOOR, zd(9.3))], 0.09, C["metal"], seg=8), refine(box(0.24, 0.04, 2.2, C["metal"]), 0.8).T(0, FLOOR + 0.08, zd(8.2))] + [tube([(s * 0.3, y, zd(d)) for y in (-0.6, 1.0)], 0.035, C["frame"], seg=5) for s in (-1, 1) for d in (7.4, 8.2, 9.0)] + [tube([(s * 0.3, y, zd(7.4)), (s * 0.3, y, zd(9.0))], 0.025, C["frame"], seg=4) for s in (-1, 1) for y in (-0.35, 0.05, 0.45, 0.8)]     # the catwalk and the racks, empty
    P += [refine(box(0.6, 0.05, 1.3, C["wood"]), 0.7).T(0.62, 0.0, zd(10.2)), seat(C, 0.85).T(0.3, FLOOR + 0.03, zd(10.9)), box(0.36, 0.34, 0.6, C["dark"]).T(0.74, 0.05, zd(10.0)), box(0.36, 0.26, 0.4, C["dark"]).T(-0.72, FLOOR + 0.04, zd(10.6)), box(0.3, 0.26, 0.36, C["dark"]).T(0.72, 0.05, zd(10.6))]
    P += [tube([(0, -1.0, zd(12.05)), (0, 1.05, zd(12.05))], 0.06, C["metal"], seg=8), tube([(0.62 * math.cos(q), -0.72, zd(12.05) + 0.62 * math.sin(q)) for q in np.linspace(0, 6.283, 25)], 0.05, C["metal"], seg=6), tube([(0.55 * math.cos(q), 0.5, zd(6.6) + 0.42 * math.sin(q)) for q in np.linspace(0, 6.283, 21)], 0.04, C["metal"], seg=6), cyl(0.12, 0.12, 0.5, C["metal"], seg=10).T(0, 0.05, zd(6.6))]       # the ball turret's column, the top turret's ring
    P += [lathe([(0, 0), (0.1, 0.03), (0.13, 0.12), (0.13, 0.5), (0.1, 0.6), (0, 0.64)], C["bottle"], seg=9, axis="z").T(s * 0.72, y, zd(d)) for s, y, d in ((1, -0.35, 5.6), (1, -0.35, 6.4), (-1, -0.35, 5.6), (-1, 0.62, 11.0), (1, 0.55, 15.2), (-1, 0.55, 15.2))] + [refine(box(0.3, 0.45, 0.9, C["wood"]), 0.7).T(s * 0.5, -0.56, zd(d)) for s, d in ((1, 15.3), (-1, 14.9))]
    return P + [tube([(s * 0.1, 0.55 + 0.02 * d, zd(d)) for d in np.linspace(12, 21, 9)], 0.012, C["metal"], seg=3) for s in (-1, 1)] + [seat(C, 0.7).T(0, -0.05, zd(20.9))]


# ── wings and tail ────────────────────────────────────────────────────────────────────────────────
def foil(c, t, n=11): u = (1 - np.cos(np.linspace(0, math.pi, n))) / 2; y = 5 * t * (0.2969 * np.sqrt(u) - 0.126 * u - 0.3516 * u ** 2 + 0.2843 * u ** 3 - 0.1036 * u ** 4); k = 0.025 * np.sin(math.pi * u); return np.vstack([np.c_[u, k + y], np.c_[u, k - y][::-1][1:-1]]) * c


def panel(st, col, rot, seed, new, vertical=False, cell=1.0):
    """A wing: stations (span, leading edge d, height, chord, thickness)."""
    R = [[((e * y + 0) if vertical else x, (x if vertical else h + y), zd(d + u)) for u, y in foil(c, t) for e in (1,)] for x, d, h, c, t in st]; m = loft(R, col, ends=(0, -1)); mid = lambda g: np.c_[(0 * g[:, 0], g[:, 1], g[:, 2]) if vertical else (g[:, 0], np.interp(np.abs(g[:, 0]), [abs(q[0]) for q in st], [q[2] + 0.02 for q in st]), g[:, 2])]; m = out(m, mid)
    return refine(m, cell) if new else corrode(m, rot, seed, cell=cell, fine=0.4, cut=lambda p: 3.0 * (fbm(p, 0.5, seed + 1, 3) - 0.76), thick=0.02)


WY = lambda x: -0.72 + 0.085 * (abs(x) - 1.0); LE = lambda x: 6.1 + 0.155 * (abs(x) - 1.0); CH = lambda x: 5.75 - 0.24 * (abs(x) - 1.0)


def wings(C, new):
    P = []
    for s in (-1, 1):
        st = [(s * x, LE(x), WY(x), CH(x), 0.18 - 0.0055 * x) for x in np.linspace(0.75, 14.6, 13)] + [(s * 15.2, LE(15.2) + 0.25, WY(15.2), 1.75, 0.08), (s * 15.75, LE(15.75) + 1.0, WY(15.75), 0.7, 0.05)]; w = panel(st, C["od"], 0.012, 20 + s, new, cell=1.1); P.append(tone(w, C, lambda v: WY(v[:, 0]) + 0.02))
        P += [tube([(s * a, WY(a) + 0.02 * CH(a) + 0.05, zd(LE(a) + 0.76 * CH(a))), (s * b, WY(b) + 0.02 * CH(b) + 0.05, zd(LE(b) + 0.76 * CH(b)))], 0.02, C["dark"], seg=4) for a, b in ((1.4, 8.4), (8.6, 14.4))]                       # the hinge lines of flaps and ailerons
        P.append(tone(panel([(s * x, 17.75 + 0.2 * x, 0.72, 3.5 - 0.27 * x, 0.11) for x in np.linspace(0.3, 6.1, 7)] + [(s * 6.55, 19.6, 0.72, 0.9, 0.06)], C["od"], 0.012, 30 + s, new), C, lambda v: 0.72 + 0 * v[:, 0]))
    fin = [(0.55, 12.2, 0, 10.2, 0.03), (0.95, 13.6, 0, 8.9, 0.04), (1.4, 15.4, 0, 7.15, 0.055), (1.9, 16.9, 0, 5.65, 0.07), (2.5, 17.9, 0, 4.65, 0.08), (3.2, 18.7, 0, 3.8, 0.085), (3.9, 19.35, 0, 3.0, 0.085), (4.3, 19.9, 0, 2.2, 0.075), (4.5, 20.5, 0, 1.2, 0.06)]; m = panel(fin, C["od"], 0.012, 40, new, True); return P + [m, tube([(0.0, 0.9, zd(21.0)), (0.0, 4.2, zd(21.15))], 0.05, C["dark"], seg=5)]


# ── engines ───────────────────────────────────────────────────────────────────────────────────────
def blade(C, bend, tip=True):
    n = 9; R = []
    for i in range(n): u = i / (n - 1); r = 0.16 + 1.6 * u; w = 0.1 + 0.075 * math.sin(math.pi * min(1, u * 1.15)) - 0.09 * max(0, u - 0.85) / 0.15; a = 1.0 - 0.75 * u; b = bend * max(0.0, u - 0.2) ** 1.7; q = [(-w, 0.0), (0, 0.022), (w, 0.0), (0, -0.022)]; R.append([(x * math.cos(a) - y * math.sin(a), r * (1 - 0.12 * abs(b) * u), x * math.sin(a) + y * math.cos(a) - b) for x, y in q])
    m = loft(R, C["dark"], ends=(0, -1)); m.c = np.where((m.v[:, 1] > 1.62)[:, None] & tip, C["yellow"], C["dark"]); return m


def engine(C, new, bend, seed):
    """The origin at the propeller's hub, the shaft along +z."""
    r = np.random.default_rng(seed); P = [lathe([(0.52, -0.42), (0.6, -0.34), (0.69, -0.5), (0.72, -0.9), (0.7, -1.3)], C["od"], seg=26, axis="z"), flip(lathe([(0.5, -0.42), (0.58, -0.5), (0.66, -0.9), (0.66, -1.3)], C["dark"], seg=26, axis="z")), lathe([(0, -0.38), (0.24, -0.4), (0.3, -0.62), (0.3, -1.0), (0, -1.02)], C["metal"], seg=16, axis="z"), lathe([(0, 0.24), (0.1, 0.18), (0.14, 0.02), (0.13, -0.2), (0.08, -0.4)], C["metal"], seg=12, axis="z"), lathe([(0.66, -1.3), (0.1, -1.32)], C["dark"], seg=20, axis="z")]
    P += [m for i in range(9) for m in (cyl(0.105, 0.105, 0.36, C["metal"], seg=8).T(0, 0.27, -0.78).R(0, 0, i * 2 * math.pi / 9), tube([(0.07, 0.28, -0.55), (0.07, 0.6, -0.68)], 0.016, C["dark"], seg=4).R(0, 0, i * 2 * math.pi / 9))]
    return P + [blade(C, bend * r.uniform(0.6, 1.3) if not new else 0.0).R(0, 0, i * 2 * math.pi / 3 + r.uniform(0, 1)).T(0, 0, 0.02) for i in range(3)]


def engines(C, new):
    P = []
    for i, x in enumerate((-7.4, -3.6, 3.6, 7.4)):
        d, y = LE(x) - (2.0 if abs(x) < 5 else 1.7), WY(x) + 0.12; P += [m.T(x, y, zd(d)) for m in engine(C, new, 1.15, 50 + i)]; e = LE(x) + 0.42 * CH(x)
        R = [[(x + r * math.cos(q), y - 0.02 * k + r * f * math.sin(q), zd(a)) for q in np.linspace(0, 2 * math.pi, 23)[:-1]] for k, (a, r, f) in enumerate(((d + 1.28, 0.7, 1.0), (d + 1.9, 0.7, 1.0), (LE(x) + 0.5, 0.66, 1.0), (LE(x) + 1.6, 0.56, 0.95), (e, 0.36, 0.85), (e + 1.1, 0.06, 0.6)))]
        m = out(loft(R, C["od"], ends=(-1,)), lambda g, x=x, y=y: np.c_[0 * g[:, 0] + x, 0 * g[:, 0] + y, g[:, 2]]); P.append(tone(refine(m, 0.8), C, lambda v, y=y: y - 0.05 + 0 * v[:, 0])); P += [cyl(0.24, 0.24, 0.1, C["dark"], seg=14).T(x, y - 0.68, zd(LE(x) + 1.3))]
    return P


# ── turrets, guns, glass ──────────────────────────────────────────────────────────────────────────
def hoop(r, n, C, y0=0.0, squash=1.0): return [tube([(r * math.sin(q) * math.cos(a), y0 + squash * r * math.cos(q), r * math.sin(q) * math.sin(a)) for q in np.linspace(0, P2, 8)], 0.02, C["frame"], seg=4) for a in np.linspace(0, 2 * math.pi, n + 1)[:-1]]


def armament(C, new):
    pane = lambda *a: [box(*a[:3], C["glass"]).T(*a[3:])] if new else []; dome = lambda r, k: [lathe([(r * math.cos(q), k * r * math.sin(q)) for q in np.linspace(0, P2 - 0.01, 8)], C["glass"], seg=18)] if new else []
    P = [m.T(0, 1.62, zd(6.6)) for m in dome(0.52, 0.95) + hoop(0.53, 8, C, squash=0.95) + [cyl(0.56, 0.56, 0.12, C["od"], seg=20).T(0, -0.1, 0)] + [gun50(C).R(-0.12, 0, 0).T(s * 0.2, 0.26, 0.35) for s in (-1, 1)]]
    ball = [lathe([(0.57 * math.cos(q), 0.57 * math.sin(q)) for q in np.linspace(-P2 + 0.01, P2 - 0.01, 13)], C["low"], seg=20), cyl(0.2, 0.2, 0.04, C["glass"], seg=12).R(P2, 0, 0).T(0, -0.05, 0.56)] + [gun50(C).R(0.05, 0, 0).T(s * 0.34, 0.06, 0.3) for s in (-1, 1)]; P += [m.T(0, -1.38 if new else -1.12, zd(12.05)) for m in ball]
    w, h, c = sec(13.6); P += [m for s in (-1, 1) for m in [gun50(C, 1.5).R(0.12 if s > 0 else -0.05, s * 1.35, 0).T(s * (w - 0.22), 0.3, zd(13.65)), tube([(s * (w - 0.1), -0.1, zd(13.65)), (s * (w - 0.2), 0.24, zd(13.65))], 0.03, C["metal"], seg=5)] + pane(0.05, 0.8, 1.3, s * (w - 0.01), -0.08, zd(13.65))]
    w, h, c = sec(22.4); P += [gun50(C, 1.35).R(0, math.pi + 0.05 * s, 0).T(s * 0.13, c + 0.02, zd(22.6)) for s in (-1, 1)] + pane(0.6, 0.3, 0.6, 0, 0.72, zd(21.9)) + [m for s in (-1, 1) for m in pane(0.06, 0.34, 0.5, s * sec(1.8)[0], 0.08, zd(1.8)) + pane(0.06, 0.32, 0.5, s * (sec(4.3)[0] * 0.86), 1.0, zd(4.35))]
    if new:                                                                                                                                                                        # the glazed nose with its frames, the windscreen
        P += [lathe([(0.02, 0.28), (0.3, 0.2), (0.5, 0.02), (0.64, -0.3), (0.78, -0.7)], C["glass"], seg=24, axis="z").T(0, -0.08, zd(0.0))] + [tube([(r * math.cos(a), r * 1.05 * math.sin(a) - 0.08, zd(d)) for d, r in ((-0.26, 0.1), (-0.1, 0.42), (0.15, 0.59), (0.7, 0.8))], 0.016, C["od"], seg=4) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
        P += [refine(box(0.62, 0.4, 0.05, C["glass"]), 1).R(-0.75, 0, 0).T(s * 0.34, 1.14, zd(3.35)) for s in (-1, 1)]
    P += [gun50(C, 1.2).R(0.05, s * 0.5, 0).T(s * 0.62, 0.22, zd(1.6)) for s in (-1, 1)] + [tube([(0, 1.75, zd(8.6)), (0, 2.3, zd(8.7))], 0.02, C["dark"], seg=4), tube([(0, 2.3, zd(8.7)), (0, 4.3, zd(20.6))], 0.008, C["dark"], seg=3)][: 2 if new else 1]
    P += [lathe([(0.17 * math.cos(q), 0.34 * math.sin(q)) for q in np.linspace(-P2, P2, 9)], C["dark"], seg=12, axis="z").T(0, -1.52, zd(5.6))] if new else []
    return P


def star(C, r):
    v = [(0, 0.014, 0)] + [((r * 0.95 if k % 2 == 0 else r * 0.37) * math.cos(P2 + k * math.pi / 5), 0.014, -(r * 0.95 if k % 2 == 0 else r * 0.37) * math.sin(P2 + k * math.pi / 5)) for k in range(10)]; return keep([cyl(r, r, 0.012, C["blue"], seg=26), Mesh(v, [(0, 1 + k, 1 + (k + 1) % 10) for k in range(10)], C["white"])])


FONT5x7.update({"1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."], "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"], "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."], "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."]})


def marks(C):
    a = 0.085; P = [star(C, 1.1).R(0, 0, a).T(11.2, WY(11.2) + 0.1 * CH(11.2) - 0.02, zd(LE(11.2) + 1.35)), star(C, 1.1).R(math.pi, 0, 0).R(0, 0, a).T(-11.2, WY(11.2) - 0.075 * CH(11.2), zd(LE(11.2) + 1.35))]
    for s in (-1, 1): w = sec(16.0 if s > 0 else 15.2)[0]; P += [star(C, 0.6).R(math.pi / 2, 0, 0).R(0, s * P2 + s * 0.08, 0).T(s * (w + 0.035), 0.2, zd(16.0 if s > 0 else 15.2)), lettering("124521", 0.38, C["yellow"], depth=0.02).R(0, s * P2, 0).T(s * 0.19, 2.25, zd(20.2))]
    return P


def gear(C):
    w = lambda r, t: lathe([(0.0, -t * 0.7), (r * 0.5, -t * 0.7), (r * 0.6, -t), (r * 0.92, -t), (r, -t * 0.5), (r, t * 0.5), (r * 0.92, t), (r * 0.6, t), (r * 0.5, t * 0.7), (0, t * 0.7)], C["tyre"], seg=26).R(0, 0, P2); P = []
    for s in (-1, 1): z = zd(7.0); P += [w(0.7, 0.24).T(s * 3.6, -2.55, z), tube([(s * 3.95, -0.9, z), (s * 3.95, -2.5, z), (s * 3.6, -2.55, z)], 0.09, C["metal"], seg=8), tube([(s * 3.95, -1.9, z), (s * 3.75, -0.8, zd(8.6))], 0.05, C["metal"], seg=6)]
    return P + [w(0.32, 0.12).T(0, -0.75, zd(18.9)), tube([(0, -0.1, zd(18.6)), (0, -0.7, zd(18.9))], 0.06, C["metal"], seg=6)]


def plane(new): C = NEWC if new else OLDC; return fuselage(C, new), ([] if new else inside(C)), wings(C, new) + engines(C, new) + armament(C, new) + marks(C) + (gear(C) if new else [])


def wreck():
    F, I, W = plane(False); H = keep(F + W); I = keep(I)
    for m in (H, I):                                                                                                                                                                # the nose pushed in and down, the tail a little twisted
        d = L / 2 - m.v[:, 2]; k = sstep(3.0, 0.0, d) * (np.abs(m.v[:, 0]) < 1.6); m.v[:, 2] -= 0.9 * k; m.v[:, 1] -= 0.4 * k * k; crumple(m, 0.24, 0.9, 7, k); crumple(m, 0.09, 0.3, 9, sstep(13, 22, d)); m.R(math.radians(1.0), 0, 0).R(0, 0, math.radians(-3))
    h = 1.36 - 0.12
    for m in (H, I): m.T(0, h, 0)
    r = np.random.default_rng(1943); D = []
    for i in range(22): m = refine(box(r.uniform(0.3, 1.5), 0.02, r.uniform(0.3, 1.1), OLDC["od"] if i % 2 else OLDC["low"]), 0.4); crumple(m, 0.1, 1.0, 60 + i); s = 1 if r.random() < 0.5 else -1; D.append(m.R(r.normal(0, 0.12), r.uniform(0, 6.28), r.normal(0, 0.12)).T(s * r.uniform(1.8, 7), 0.05, zd(r.uniform(-3, 21))))
    print("wreck", len(H.f), len(I.f), "lo", H.v.min(0).round(2), "hi", H.v.max(0).round(2)); return [("main", H), ("interior", I), ("debris_field", keep(D), "loose")]


def sail():
    F, _, W = plane(True); m = keep(F + W); m.R(0.095, 0, 0); m.T(0, -m.v[:, 1].min(), 0); print("flying", len(m.f)); return m
