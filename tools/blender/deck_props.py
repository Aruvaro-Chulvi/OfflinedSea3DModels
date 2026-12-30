"""
What stands on the decks of a ship as she sailed, clean, with its detail baked (Blender; author: Álvaro C. Chulvi, with
AI assistance; CC BY 4.0). Used by the «as built» models (tools/outfitkit.py).

    blender -b --factory-startup --python tools/blender/deck_props.py      (ONLY=boat,rail … OUT=… to bake them apart)
    -> model_sources/baked/deck.npz (light meshes), deck_n.png and deck_c.png (atlas; places in cargokit.DECK)

Everything that a ship paints is white here: each model gives it its own colour (Baked.textures(tint)).
Typical shapes and sizes of 1910-1940 after photographs; not measured from any ship. Out/forward is +z (davits: +x), up +y.
"""
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import liner_props as LP  # noqa: E402
from bakekit import Part, bake, box, cyl, lathe, tube, merge, Mesh  # noqa: E402
from war_cargo import prism  # noqa: E402
from cargokit import DECK  # noqa: E402
import numpy as np  # noqa: E402

PI = math.pi
W, BLK, STL, BRS, TEAK, GLS = (0.8, 0.79, 0.75), (0.1, 0.1, 0.105), (0.42, 0.42, 0.41), (0.66, 0.5, 0.2), (0.5, 0.33, 0.18), (0.05, 0.08, 0.09)
CANVAS, ROPE, TARP, REDP = (0.6, 0.56, 0.44), (0.5, 0.42, 0.28), (0.27, 0.28, 0.22), (0.62, 0.1, 0.07)
LP.WHT, LP.CRM, LP.MAH, LP.STL = W, W, (0.42, 0.22, 0.11), W                        # clean paint, varnished doors
ring = LP.ring


def sheet(P, c):
    """A grid of points (rows, columns, 3) -> a surface."""
    n, m = P.shape[:2]; i = np.arange(n * m).reshape(n, m); a, b, d, e = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return Mesh(P.reshape(-1, 3), np.vstack([np.stack([a, b, d], 1), np.stack([a, d, e], 1)]), c)


def boat(rect):
    """Clinker lifeboat, 7.2 m, under its laced canvas cover; y = 0 at the sheer amidships, stem to +z. (half)"""
    p = Part("boat", rect, half=True, ray=0.11)
    br = lambda t: 1.12 * np.maximum(1 - np.abs(t) ** 2.7, 0) ** 0.75 + 0.02
    sheer = lambda t: 0.34 * t ** 2
    keel = lambda t: -1.02 + 0.5 * np.clip(np.abs(t) - 0.55, 0, 1) ** 1.6 * 2.2
    def hull(nt, na, step=0.0):
        t = np.sin(np.linspace(-1, 1, nt) * PI / 2); a = np.linspace(-PI / 2, PI / 2, na)
        T, A = np.meshgrid(t, a, indexing="ij"); s = np.abs(np.sin(A)) ** 0.72 * np.sign(np.sin(A)); c = 1 - np.abs(np.cos(A)) ** 1.35
        o = 1.0 + step * (((1 - np.abs(A) / (PI / 2)) * 11) % 1.0)
        return np.stack([br(T) * s * o, sheer(T) + (keel(T) - sheer(T)) * (1 - c), 3.6 * T], 2)
    p.lo(sheet(hull(11, 11), W)); p.hi(sheet(hull(60, 300, 0.026), W), 0, 0, True)
    def cover(nt, na, folds=0.0):
        t = np.sin(np.linspace(-1, 1, nt) * PI / 2) * 0.995; u = np.linspace(-1, 1, na)
        T, U = np.meshgrid(t, u, indexing="ij"); h = 0.5 * np.maximum(1 - np.abs(T) ** 4, 0) + 0.02
        y = sheer(T) + h * (1 - np.abs(U) ** 1.25) - folds * np.abs(np.sin(T * PI * 4.5)) ** 0.5 * np.sin(np.abs(U) * PI) - 0.02
        return np.stack([br(T) * 1.03 * U, y, 3.6 * T], 2)
    p.lo(sheet(cover(9, 5)[:, ::-1], CANVAS)); p.hi(sheet(cover(180, 40, 0.07)[:, ::-1], CANVAS), 0, 0, True)
    z = np.linspace(-0.97, 0.97, 60)
    for s in (-1, 1):
        rim = [(s * br(t) * 1.03, sheer(t) - 0.07, 3.6 * t) for t in z]
        p.hi(tube(rim, 0.04, TEAK, seg=8), 0, 0, True)                                      # rubbing strake
        loops = [(s * (br(t) * 1.03 + 0.02), sheer(t) - 0.12 - 0.17 * abs(math.sin(t * PI * 5)), 3.6 * t) for t in np.linspace(-0.85, 0.85, 120)]
        p.hi(tube(loops, 0.012, ROPE, seg=6), 0, 0, True)                                   # the grab line
        for t in np.linspace(-0.93, 0.93, 26): p.hi(tube([(s * br(t) * 1.01, sheer(t) + 0.06, 3.6 * t), (s * br(t) * 1.05, sheer(t) - 0.12, 3.6 * t + 0.07)], 0.009, ROPE, seg=5))
    kp = [(0, float(keel(t)) - 0.03, 3.6 * t) for t in np.linspace(-0.97, 0.97, 9)]
    p.lo(tube(kp, 0.06, TEAK, seg=4)); p.hi(tube(kp, 0.055, TEAK, seg=10))
    return p


def falls(p, x, y0, y1):
    """The tackle: two blocks and its ropes."""
    p.lo(tube([(x, y0, 0), (x, y1, 0)], 0.035, ROPE, seg=3))
    for dx in (-0.035, 0, 0.035): p.hi(tube([(x + dx, y0, 0), (x + dx, y1, 0)], 0.011, ROPE, seg=6))
    for y in (y0 - 0.16, y1 + 0.12): p.box(0.13, 0.24, 0.16, TEAK, (x, y - 0.12, 0), bevel=0.03)


def davit(rect):
    """Radial davit, the boat to +x; y = 0 on the deck."""
    p = Part("davit", rect, ray=0.04)
    P = [(0, -0.4, 0), (0, 1.9, 0), (0.07, 2.5, 0), (0.33, 2.95, 0), (0.75, 3.14, 0), (1.15, 3.08, 0)]
    fine = np.array(P)[[0]].tolist() + [(0, y, 0) for y in (0.5, 1.2, 1.9)] + [(1.05 - 1.05 * math.cos(a), 1.95 + 1.18 * math.sin(a), 0) for a in np.linspace(0.1, PI / 2 + 0.1, 14)]
    p.lo(tube(P, 0.085, W, seg=5)); p.hi(tube(fine, 0.08, W, seg=18), 0, 0, True)
    p.cyl(0.15, 0.12, 0.34, W, seg=7, bevel=0.02); p.hi(cyl(0.2, 0.2, 0.05, W, seg=30), 0.01); p.hi(cyl(0.11, 0.11, 0.06, W, seg=30).T(0, 1.05, 0), 0.01)
    p.hi(box(0.05, 0.05, 0.36, STL).T(0.1, 1.0, 0), 0.01)                                    # cleat
    falls(p, 1.13, 3.0, 0.75)
    return p


def welin(rect):
    """Welin quadrant davit (the Titanic's), one arm on its frame, the boat to +x."""
    p = Part("welin", rect, ray=0.05)
    for s in (-1, 1):
        p.both(prism([(-0.75, 0), (0.75, 0), (0.62, 0.55), (0.12, 1.0), (-0.12, 1.0), (-0.62, 0.55)], 0.06, W, 0).R(0, PI / 2, 0).T(0, 0, s * 0.3), 0.012)
    p.box(1.7, 0.1, 0.8, W, bevel=0.015)
    P = [(-0.35, 0.25, 0), (-0.12, 1.1, 0), (-0.1, 2.3, 0), (0.12, 3.25, 0), (0.6, 3.85, 0), (1.15, 3.95, 0), (1.5, 3.8, 0)]
    p.lo(tube(P, 0.13, W, seg=5)); q = np.array(P); u = np.linspace(0, 6, 25); p.hi(tube(np.stack([np.interp(u, range(7), q[:, k]) for k in range(3)], 1), 0.125, W, seg=18), 0, 0, True)
    p.both(prism([(-0.62, 0.12), (0.45, 0.12), (0.3, 0.5), (-0.1, 0.8), (-0.45, 0.62)], 0.14, W).R(0, PI / 2, 0), 0.015)       # the quadrant and its rack
    for k in range(18): p.hi(box(0.03, 0.05, 0.12, STL).T(-0.55 + k * 0.055, 0.1, 0))
    p.tube([(-0.95, 0.75, 0), (0.6, 0.75, 0)], 0.035, STL, seg=4); p.hi(tube(ring(0.17, 24), 0.018, BRS).R(0, 0, PI / 2).T(-0.95, 0.75, 0), 0, 0, True)
    falls(p, 1.45, 3.72, 1.1)
    return p


def hatch(rect):
    """Cargo hatch, 8 x 10 m: steel coaming, boards under the tarpaulin, battens and wedges. (half)"""
    p = Part("hatch", rect, half=True, ray=0.12)
    for s in (-1, 1): p.box(0.14, 0.95, 10.14, W, (s * 4.0, 0, 0), bevel=0.02); p.box(8.14, 0.95, 0.14, W, (0, 0, s * 5.0), bevel=0.02)
    for s in (-1, 1):
        p.hi(box(0.2, 0.07, 10.4, W).T(s * 4.12, 0.55, 0), 0.01); p.hi(box(8.5, 0.07, 0.2, W).T(0, 0.55, s * 5.12), 0.01)
        for z in np.arange(-4.5, 4.6, 0.9): p.hi(prism([(0, 0), (0.2, 0), (0, 0.55)], 0.05, W).R(0, PI / 2, 0).T(s * 4.08, 0, z) if s > 0 else prism([(-0.2, 0), (0, 0), (0, 0.55)], 0.05, W).R(0, PI / 2, 0).T(s * 4.08, 0, z), 0.006)
        for x in np.arange(-3.6, 3.7, 0.9): p.hi(box(0.05, 0.5, 0.2, W).T(x, 0, s * 5.12), 0.006)
    def top(n, m, f=0.0):
        x, z = np.linspace(-1, 1, n), np.linspace(-1, 1, m); X, Z = np.meshgrid(x, z, indexing="ij")
        y = 1.02 + 0.16 * (1 - X ** 2) - f * np.abs(np.sin(X * PI * 6)) ** 6 - f * 0.8 * np.abs(np.sin(Z * PI * 2.5)) ** 14 + f * 0.6 * np.sin(X * 7 + Z * 3) * np.sin(Z * 11 - X * 4)
        P = np.stack([4.1 * X, y, 5.1 * Z], 2); return P[:, ::-1]
    p.lo(sheet(top(5, 3), TARP)); p.hi(sheet(top(200, 200, 0.035), TARP), 0, 0, True)
    for s in (-1, 1):
        q = np.array([(s * 4.1, 1.03), (s * 4.13, 0.62)]); p.lo(sheet(np.array([[(x, y, z) for z in (-5.1, 5.1)] for x, y in (q if s > 0 else q[::-1])]), TARP)); p.hi(sheet(np.array([[(x + 0.02 * s * math.sin(z * 9), y, z) for z in np.linspace(-5.1, 5.1, 160)] for x, y in (q if s > 0 else q[::-1])]), TARP), 0, 0, True)
        a = np.array([(1.03, s * 5.1), (0.62, s * 5.13)]); a = a if s < 0 else a[::-1]; p.lo(sheet(np.array([[(x, y, z) for x in (-4.1, 4.1)] for y, z in a]), TARP)); p.hi(sheet(np.array([[(x, y, z + 0.02 * s * math.sin(x * 9)) for x in np.linspace(-4.1, 4.1, 130)] for y, z in a]), TARP), 0, 0, True)
        p.hi(box(0.03, 0.09, 10.0, STL).T(s * 4.17, 0.72, 0), 0.006); p.hi(box(8.0, 0.09, 0.03, STL).T(0, 0.72, s * 5.17), 0.006)
        for z in np.arange(-4.6, 4.7, 0.6): p.hi(box(0.1, 0.13, 0.12, TEAK).T(s * 4.2, 0.7, z), 0.01)
        for x in np.arange(-3.7, 3.8, 0.6): p.hi(box(0.12, 0.13, 0.1, TEAK).T(x, 0.7, s * 5.2), 0.01)
    for z in (-2.6, 0, 2.6): p.hi(box(8.3, 0.03, 0.12, STL).T(0, 1.16, z), 0.006)              # the locking bars
    return p


def skylight(rect):
    """Engine-room skylight, 3 x 5 m: glazed flaps with their brass bars. (half)"""
    p = Part("skylight", rect, half=True, ray=0.08)
    p.box(3.0, 0.75, 5.0, W, bevel=0.02); p.hi(box(3.12, 0.07, 5.12, W).T(0, 0.7, 0), 0.01)
    g = [(-1.55, 0.75), (1.55, 0.75), (0, 1.45)]
    v = np.array([(x, y, z) for z in (-2.55, 2.55) for x, y in g]); f = [(0, 2, 1), (3, 4, 5), (1, 2, 5), (1, 5, 4), (2, 0, 3), (2, 3, 5)]
    p.lo(Mesh(v, f, W)); p.hi(Mesh(v * [0.98, 1, 0.99], f, W))
    t = math.atan2(0.7, 1.55)
    for s in (-1, 1):
        for k in range(5):
            z = -2 + k * 1.0; F = [box(1.45, 0.05, 0.86, W).T(0, 0, 0), box(1.2, 0.06, 0.62, GLS)] + [box(1.25, 0.09, 0.018, BRS).T(0, 0, q) for q in np.linspace(-0.26, 0.26, 6)]
            for m, b in zip(F, (0.012, 0, 0, 0, 0, 0, 0, 0)): p.hi(m.R(0, 0, -s * t).T(s * 0.78, 1.08, z), b)
    p.hi(tube([(0, 1.47, -2.6), (0, 1.47, 2.6)], 0.05, W, seg=12))
    return p


def windlass(rect):
    """Steam anchor windlass, 4.4 m wide: chain wheels, warping ends, gears; the bow is to +z. (half)"""
    p = Part("windlass", rect, half=True, ray=0.06)
    p.box(3.4, 0.16, 1.9, BLK, bevel=0.03)
    for s in (-1, 1):
        for x in (0.45, 1.35): p.both(prism([(-0.75, 0.16), (0.75, 0.16), (0.3, 1.0), (0.12, 1.22), (-0.2, 1.22), (-0.4, 0.95)], 0.12, W, s * x), 0.02)
        p.lathe([(0.5, 0), (0.52, 0.06), (0.36, 0.14), (0.36, 0.3), (0.52, 0.38), (0.5, 0.44)], STL, (s * 0.9 - 0.22, 0.95, 0), (0, 0, -PI / 2), seg=12)                       # the gypsy
        for k in range(7): p.hi(box(0.2, 0.07, 0.14, STL).T(0, 0.4, 0).R(2 * PI * k / 7, 0, 0).T(s * 0.9, 0.95, 0), 0.015)
        p.lathe([(0.14, 0), (0.36, 0.04), (0.24, 0.22), (0.24, 0.42), (0.36, 0.62), (0.1, 0.66), (0, 0.66)], STL, (s * 1.5, 0.95, 0), (0, 0, -s * PI / 2), seg=11)
        p.cyl(0.17, 0.17, 0.7, W, (s * 0.7, 0.45, -0.85), (PI / 2 - 0.15, 0, 0), seg=9, bevel=0.02)
        for a in range(40): p.hi(box(0.1, 0.06, 0.05, STL).T(0, 0.66, 0).R(2 * PI * a / 40, 0, 0).T(s * 0.58, 0.95, 0))
        p.cyl(0.66, 0.66, 0.08, W, (s * 0.58 + 0.04, 0.95, 0), (0, 0, PI / 2), seg=16)
    p.cyl(0.09, 0.09, 3.2, STL, (1.6, 0.95, 0), (0, 0, PI / 2), seg=7); p.box(0.7, 0.8, 0.9, W, (0, 0.16, -0.2), bevel=0.04)
    p.rivets([(x, 0.16, z) for x in np.arange(-1.6, 1.7, 0.2) for z in (-0.88, 0.88)], (0, 1, 0), 0.025, STL)
    return p


def rail(rect):
    """Two metres of railing along +z, its stanchion at z = 0; four rails."""
    p = Part("rail", rect, ray=0.03)
    p.lo(cyl(0.032, 0.026, 1.08, W, seg=4, caps=False)); p.hi(cyl(0.026, 0.02, 1.08, W, seg=16), 0, 0, True)
    for y, r in ((1.09, 0.03), (0.8, 0.014), (0.53, 0.014), (0.26, 0.014)):
        c = TEAK if y > 1 else W
        p.lo(tube([(0, y, 0), (0, y, 2.0)], r * 1.15, c, seg=4 if y > 1 else 3)); p.hi(tube([(0, y, 0), (0, y, 2.0)], r, c, seg=12), 0, 0, True)
    return p


def buoy(rect):
    """Lifebuoy in its rack, facing +z, 0.76 m."""
    p = Part("buoy", rect, ray=0.03); n = lambda k, m: tube([(0.3 * math.cos(a), 0.3 * math.sin(a), 0.07) for a in np.linspace(0, 2 * PI, k)], 0.075, W, seg=m)
    p.lo(n(11, 5)); m = n(65, 18); a = np.degrees(np.arctan2(m.v[:, 1], m.v[:, 0])) % 90; m.c = np.where((np.abs(a - 45) < 11)[:, None], REDP, W); p.hi(m, 0, 0, True)
    p.hi(tube([(0.4 * (1 - 0.05 * abs(math.sin(2 * a))) * math.cos(a), 0.4 * math.sin(a), 0.07) for a in np.linspace(0, 2 * PI, 60)], 0.01, ROPE, seg=6))
    return p


def bench(rect):
    """Teak deck bench with iron ends, 1.8 m, facing +z."""
    p = Part("bench", rect, ray=0.03)
    p.lo(box(1.8, 0.05, 0.46, TEAK).T(0, 0.42, 0.05)); p.lo(box(1.8, 0.46, 0.04, TEAK).R(-0.2, 0, 0).T(0, 0.46, -0.2))
    for k in range(6): p.hi(box(1.8, 0.035, 0.06, TEAK).T(0, 0.43, -0.15 + k * 0.08), 0.008)
    for k in range(5): p.hi(box(1.8, 0.065, 0.03, TEAK).T(0, 0.05 + k * 0.09, 0).R(-0.2, 0, 0).T(0, 0.46, -0.2), 0.008)
    for s in (-0.8, 0, 0.8): p.both(prism([(-0.28, 0), (-0.2, 0), (0, 0.38), (0.2, 0), (0.28, 0), (0.24, 0.42), (-0.2, 0.42)], 0.05, BLK, s), 0.008)
    return p


def raft(rect):
    """Carley float, 3 x 1.5 m, lying flat."""
    p = Part("raft", rect, ray=0.05)
    P = lambda n: [(0.55 * np.sign(math.cos(a)) * abs(math.cos(a)) ** 0.6, 0.2, 1.3 * np.sign(math.sin(a)) * abs(math.sin(a)) ** 0.6) for a in np.linspace(0, 2 * PI, n)]
    p.lo(tube(P(13), 0.2, W, seg=6)); p.hi(tube(P(97), 0.19, W, seg=20), 0, 0, True); p.box(0.9, 0.04, 2.3, TEAK, (0, 0.1, 0), bevel=0.0)
    for x in np.arange(-0.4, 0.45, 0.1): p.hi(box(0.07, 0.04, 2.3, TEAK).T(x, 0.13, 0), 0.008)
    for k in range(4, 97, 8): q = P(97)[k]; p.hi(tube([(q[0], 0.41 - 0.0, q[2]), (q[0] * 1.36, 0.2, q[2] * 1.15), (q[0], 0.0, q[2])], 0.012, ROPE, seg=6))
    return p


def block(rect):
    """Cargo block, 0.5 m, hanging from y = 0."""
    p = Part("block", rect, ray=0.03)
    p.lo(lathe([(0.0, -0.09), (0.2, -0.08), (0.2, 0.08), (0, 0.09)], STL, seg=8, axis="x").T(0, -0.32, 0)); p.hi(cyl(0.19, 0.19, 0.05, STL, seg=30).R(0, 0, PI / 2).T(0.09, -0.32, 0), 0.01); p.hi(cyl(0.19, 0.19, 0.05, STL, seg=30).R(0, 0, PI / 2).T(-0.04, -0.32, 0), 0.01)
    p.hi(cyl(0.15, 0.15, 0.09, BLK, seg=30).R(0, 0, PI / 2).T(0.045, -0.32, 0)); p.tube([(0, 0.02, 0), (0, -0.15, 0)], 0.03, STL, seg=4)
    return p


def binnacle(rect):
    p = Part("binnacle", rect, ray=0.03)
    p.lathe([(0.24, 0), (0.17, 0.12), (0.15, 0.85), (0.2, 0.95), (0.19, 1.15), (0.1, 1.32), (0, 1.36)], TEAK, seg=9, fine=[(0.24, 0), (0.24, 0.06), (0.17, 0.1), (0.155, 0.85), (0.2, 0.9)])
    p.hi(lathe([(0.2, 0.9), (0.21, 0.95), (0.19, 1.13), (0.16, 1.24), (0.08, 1.31), (0.05, 1.37), (0, 1.38)], BRS, seg=48), 0, 0, True)
    for s in (-1, 1): p.lathe([(0, -0.12), (0.1, -0.06), (0.1, 0.06), (0, 0.12)], STL, (s * 0.31, 0.95, 0), seg=7); p.hi(box(0.2, 0.03, 0.06, BRS).T(s * 0.22, 0.93, 0), 0.006)
    return p


SHAPES = dict(boat=boat, davit=davit, welin=welin, hatch=hatch, skylight=skylight, windlass=windlass, rail=rail, buoy=buoy, bench=bench, raft=raft, block=block, binnacle=binnacle,
              crane=LP.crane, winch=LP.winch, anchor=LP.anchor, capstan=LP.capstan, bitts=LP.bitts, cowl=LP.cowl, door=LP.door, porthole=LP.porthole, window=LP.window)

if __name__ == "__main__":
    only = [n for n in os.environ.get("ONLY", "").split(",") if n] or list(SHAPES)
    out = Path(os.environ.get("OUT", Path(__file__).resolve().parent.parent.parent / "model_sources" / "baked" / "deck"))
    out.parent.mkdir(parents=True, exist_ok=True)
    bake([SHAPES[n](DECK[n]) for n in only], int(os.environ.get("ATLAS", 2048)), out, rust=float(os.environ.get("RUST", -0.25)))
