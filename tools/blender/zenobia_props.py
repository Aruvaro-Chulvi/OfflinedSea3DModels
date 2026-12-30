"""
What is in the MS Zenobia, with its detail baked (Blender; author: Álvaro C. Chulvi, with AI assistance; CC BY 4.0).
Used by model_sources/Q2603065_wreck.py.

    blender -b --factory-startup --python tools/blender/zenobia_props.py      (ONLY=cab,lada … OUT=… to bake them apart)
    -> model_sources/baked/zenobia.npz (light meshes), zenobia_n.png and zenobia_c.png (atlas; places in cargokit.ZENOBIA)

An articulated lorry of the 1970s in pieces (tractor, flat trailer, its tarpaulin cover, wheel), a small saloon car, a
road roller, a fork-lift, a two-stroke marine diesel of seven cylinders, a generator, and what cabins, restaurant,
laundry and bridge had. Typical shapes of the time, without makers' names; not measured on the wreck. The paint is baked
nearly white: the script that places a piece gives it its colour. Forward/out is +z, standing on y = 0.
"""
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bakekit import Part, bake, box, cyl, lathe, tube, merge, Mesh  # noqa: E402
from war_cargo import prism, arc_plate  # noqa: E402
import liner_props as LP  # noqa: E402
import deck_props as DP  # noqa: E402
from umbria_props import skin  # noqa: E402
from cargokit import ZENOBIA  # noqa: E402
import numpy as np  # noqa: E402

PI = math.pi
PNT, DK, STL, RUB, GLS, CHR = (0.8, 0.8, 0.78), (0.07, 0.07, 0.075), (0.33, 0.33, 0.33), (0.075, 0.075, 0.08), (0.05, 0.075, 0.08), (0.55, 0.55, 0.55)
WD, RED, YEL, GRN, CRD = (0.45, 0.36, 0.25), (0.5, 0.08, 0.05), (0.75, 0.52, 0.08), (0.32, 0.42, 0.36), (0.55, 0.43, 0.28)


def cab(rect):
    """The tractor: a flat-fronted cab over its engine, frame, tank, fifth wheel. Front axle z = 1.15, rear z = -2.35."""
    p = Part("cab", rect, half=True, ray=0.04)
    prof = [(0.05, 0.95), (2.12, 0.95), (2.2, 1.15), (2.2, 1.95), (1.98, 2.92), (1.85, 3.04), (0.12, 3.04), (0.0, 2.95), (0.0, 1.0)]
    p.both(prism(prof, 2.44, PNT), 0.05, 0.008)
    p.box(2.46, 0.4, 0.22, PNT, (0, 0.5, 2.1), bevel=0.04, dent=0.01)                       # bumper, lamps in it
    p.lathe([(0.115, 0), (0.12, 0.03), (0.1, 0.05), (0, 0.06)], CHR, (0.92, 0.72, 2.2), axis="z", seg=9, fine=[(0.125, 0), (0.125, 0.035), (0.11, 0.045), (0.105, 0.02), (0.06, 0.045), (0, 0.055)])
    # the windscreen in two halves, side window, grille
    a = math.atan2(0.22, 0.97)
    p.hi(box(1.12, 0.8, 0.02, GLS).R(-a, 0, 0).T(0.58, 2.06, 2.185), 0.03); p.hi(tube([(0.03, 2.05, 2.2), (0.03, 2.86, 2.02), (1.13, 2.86, 2.02), (1.13, 2.05, 2.2), (0.03, 2.05, 2.2)], 0.022, DK))
    for x in (0.35, 0.9): p.hi(tube([(x, 2.03, 2.22), (x - 0.3, 2.45, 2.13)], 0.009, DK))
    for z0, z1 in ((0.95, 1.85), (0.2, 0.8)):
        p.hi(box(0.02, 0.74, z1 - z0, GLS).T(1.216, 2.08, (z0 + z1) / 2), 0.03); p.hi(tube([(1.225, 2.06, z0), (1.225, 2.84, z0), (1.225, 2.84, z1 - 0.12), (1.225, 2.06, z1), (1.225, 2.06, z0)], 0.018, DK))
    p.hi(tube([(1.225, 1.05, 0.9), (1.225, 2.92, 0.9), (1.225, 2.92, 1.82), (1.225, 2.0, 2.0), (1.225, 1.3, 2.0), (1.225, 1.05, 1.7), (1.225, 1.05, 0.9)], 0.008, DK))
    p.hi(box(0.03, 0.035, 0.16, DK).T(1.235, 1.86, 1.05), 0.006); p.hi(box(1.02, 0.62, 0.02, DK).T(0.52, 1.5, 2.2), 0.01)
    for y in np.arange(1.24, 1.8, 0.075): p.hi(box(1.0, 0.028, 0.05, CHR).T(0.52, y, 2.215), 0.006)
    p.hi(box(0.36, 0.3, 0.03, CHR).T(0, 1.42, 2.24), 0.01)
    p.tube([(1.2, 2.75, 1.98), (1.5, 2.7, 2.1), (1.5, 2.1, 2.14), (1.2, 2.0, 2.16)], 0.014, DK, seg=3); p.box(0.16, 0.36, 0.04, DK, (1.5, 2.25, 2.12))
    for k, y in enumerate((0.42, 0.72)): p.box(0.3, 0.05, 0.34, STL, (1.08, y, 1.85 - 0.05 * k))
    for lo_, n in ((True, 5), (False, 24)):
        for r, z, a0, a1, x, w in ((0.6, 1.15, -1.45, 1.45, 1.03, 0.42), (0.6, -2.35, -1.25, 1.25, 0.92, 0.64)):
            m = arc_plate(r, w, a0, a1, DK, n).T(x, 0.52, z); p.lo(m) if lo_ else p.hi(m, 0.01, 0, True)
    p.both(prism([(-3.3, 0.7), (1.9, 0.7), (1.9, 0.95), (-3.3, 0.95)], 0.09, STL, 0.42), 0.01); p.box(1.0, 0.2, 0.1, STL, (0, 0.72, -3.25)); p.box(1.9, 0.16, 0.16, STL, (0, 0.44, 1.15)); p.box(1.6, 0.2, 0.2, STL, (0, 0.42, -2.35))
    p.cyl(0.33, 0.33, 1.2, CHR, (0.98, 0.72, -1.2), (PI / 2, 0, 0), seg=9); p.hi(tube([(0.98, 0.72 + 0.34 * math.cos(q), -0.9 + 0.0 * q) if False else (0.98 + 0.34 * math.sin(q), 0.72 + 0.34 * math.cos(q), -0.9) for q in np.linspace(0, 2 * PI, 25)], 0.014, DK))
    p.lathe([(0, 0.0), (0.46, 0.0), (0.46, 0.06), (0, 0.06)], STL, (0, 1.0, -2.2), seg=12); p.box(1.0, 0.09, 1.1, STL, (0, 0.93, -2.2))
    p.box(0.95, 0.9, 0.7, DK, (0, 0.62, 0.35)); p.box(2.3, 0.03, 0.6, STL, (0, 0.98, -0.45))
    for k in range(3): p.hi(tube([(0.1 + 0.1 * k, 1.0, -0.8), (0.15 + 0.1 * k, 1.5, -0.4), (0.1 + 0.1 * k, 1.9, -0.02)], 0.014, (RED, YEL, DK)[k]))
    return p


def truck_wheel(rect):
    """A pair of lorry tyres seen from outside: 1.04 m across, axle along x, its outer face at +x."""
    p = Part("truck_wheel", rect, ray=0.04); R, w = 0.52, 0.28
    p.lo(lathe([(0.3, -w / 2), (0.47, -w / 2), (R, -w * 0.32), (R, w * 0.32), (0.47, w / 2), (0.31, w * 0.42), (0.26, w * 0.0), (0.12, w * 0.05), (0.1, w * 0.4), (0, w * 0.42)], RUB, seg=16).R(0, 0, -PI / 2))
    p.hi(lathe([(0.3, -w / 2), (0.38, -w * 0.54), (0.47, -w / 2), (R, -w * 0.34), (R, w * 0.34), (0.47, w / 2), (0.38, w * 0.54), (0.315, w * 0.46)], RUB, seg=64).R(0, 0, -PI / 2), 0, 0, True)
    p.hi(lathe([(0.32, w * 0.47), (0.31, w * 0.38), (0.285, w * 0.3), (0.26, w * 0.02), (0.13, w * 0.06), (0.11, w * 0.4), (0, w * 0.45)], PNT, seg=56).R(0, 0, -PI / 2), 0, 0, True)
    for k in range(10):
        a = 2 * PI * k / 10; p.hi(cyl(0.02, 0.02, 0.05, STL, seg=8).R(0, 0, -PI / 2).T(w * 0.03, 0.185 * math.cos(a), 0.185 * math.sin(a)))
    for k in range(48):
        for x, t in ((-0.06, 0.4), (0.06, -0.4)): p.hi(box(0.1, 0.02, 0.028, RUB).R(0, t, 0).T(x, R - 0.004, 0).R(2 * PI * (k + (x > 0) * 0.5) / 48, 0, 0), 0.003)
    return p


def flat(rect):
    """The trailer without its cover: planks on two girders, legs, axles' box. z from 0 (front) to -12.2; floor at 1.25."""
    p = Part("flat", rect, half=True, ray=0.05); Ln = 12.2
    p.lo(box(2.46, 0.12, Ln, STL).T(0, 1.13, -Ln / 2)); p.hi(box(2.46, 0.1, Ln, STL).T(0, 1.13, -Ln / 2), 0.012, 0.02)
    for x in np.arange(-1.15, 1.2, 0.165): p.hi(box(0.158, 0.03, Ln - 0.06, WD).T(x, 1.225, -Ln / 2), 0.005, 0.01)
    p.both(prism([(-0.4, 1.13), (-0.4, 1.0), (-2.6, 0.98), (-3.4, 0.72), (-Ln + 0.2, 0.72), (-Ln + 0.2, 1.13)], 0.12, STL, 0.55), 0.012)
    for z in np.arange(-0.6, -Ln, -0.6): p.hi(box(2.4, 0.09, 0.06, STL).T(0, 1.05, z), 0.008)
    for z in np.arange(-0.4, -Ln, -0.75): p.hi(box(0.03, 0.05, 0.1, DK).T(1.235, 1.16, z), 0.006)
    p.box(0.12, 0.85, 0.12, STL, (0.75, 0.28, -3.0)); p.box(0.3, 0.04, 0.3, STL, (0.75, 0.26, -3.0)); p.box(1.5, 0.08, 0.08, STL, (0, 0.6, -3.0))
    for z in (-9.0, -10.3): p.box(1.7, 0.16, 0.16, STL, (0, 0.44, z)); p.both(prism([(z - 0.5, 0.66), (z + 0.5, 0.66), (z + 0.1, 0.5), (z - 0.1, 0.5)], 0.09, STL, 0.55), 0.01)
    p.box(2.3, 0.14, 0.08, STL, (0, 0.55, -Ln + 0.1)); p.box(0.36, 0.12, 0.04, RED, (0.95, 0.7, -Ln + 0.06)); p.box(0.08, 0.35, 0.08, STL, (0.55, 0.6, -Ln + 0.2))
    p.box(0.5, 0.34, 0.8, DK, (0.95, 0.72, -5.2)); p.cyl(0.36, 0.36, 0.3, RUB, (0.0, 0.6, -5.4), seg=10)
    return p


def cover(rect):
    """The tarpaulin over its boards and hoops: 2.5 x 2.65 x 12.2 m, standing on the floor of the trailer (y = 0 there)."""
    p = Part("cover", rect, half=True, ray=0.09); Ln, h, w = 12.2, 2.6, 1.24
    def shell(nz, ny, amp):
        zs = np.linspace(0, -Ln, nz); prof = [(w, 0.0)] + [(w, q) for q in np.linspace(0.62, h - 0.12, ny)] + [(w - 0.1, h), (w * 0.5, h + 0.03), (0, h + 0.04)]
        out = []
        for z in zs:
            rib = math.sin(z / 1.525 * PI) ** 2; r2 = math.sin(z * 9.0) * 0.5 + math.sin(z * 21 + 1) * 0.25
            out.append((z, [(x - amp * rib * (0.07 if y > 0.62 else 0) * (1 if x > w * 0.9 else 0) + amp * 0.012 * r2 * (y > 0.62), y - amp * 0.09 * rib * (x < w * 0.9) + amp * 0.01 * r2 * (x < w * 0.9)) for x, y in prof]))
        return skin(out, PNT)
    p.lo(shell(9, 2, 1.0)); p.hi(shell(260, 24, 1.0), 0, 0, True)
    for z, s in ((0.0, 1), (-Ln, -1)):
        q = [(-w, 0, z), (w, 0, z), (w, h, z), (-w, h, z)]; f = [(0, 1, 2), (0, 2, 3)] if s > 0 else [(0, 2, 1), (0, 3, 2)]
        p.lo(Mesh(q, f, PNT)); p.hi(box(2 * w, h, 0.02, PNT).T(0, 0, z), 0.0, 0.03)
    for z in np.arange(-0.76, -Ln, -1.525): p.hi(box(0.05, 0.6, 1.46, WD).T(w - 0.012, 0.02, z), 0.012, 0.01)                         # the boards
    for z in np.arange(0, -Ln - 0.1, -1.525): p.hi(box(0.07, 0.64, 0.07, STL).T(w - 0.015, 0, z), 0.008)
    for z in np.arange(-0.2, -Ln, -0.3): p.hi(tube([(w + 0.008, 0.72, z), (w + 0.025, 0.45, z - 0.03), (w + 0.03, 0.2, z)], 0.009, DK))
    p.hi(tube([(w + 0.03, 0.5 + 0.05 * math.sin(z * 11), z) for z in np.linspace(-0.05, -Ln + 0.05, 120)], 0.012, WD))
    for x in (0.02, 0.62, 1.2): p.hi(box(0.03, h - 0.1, 0.03, STL).T(x, 0.05, -Ln - 0.02), 0.006)
    p.hi(tube([(0.5, 0.1, -Ln - 0.06), (0.5, h - 0.15, -Ln - 0.06)], 0.02, STL)); p.hi(box(0.3, 0.05, 0.03, STL).T(0.4, 1.0, -Ln - 0.07), 0.006)
    return p


def lada(rect):
    """A square little saloon of the 1970s, 4.05 m. Windows open."""
    p = Part("lada", rect, half=True, ray=0.035)
    S = [(-2.0, 0.7, 0.42, 0.86), (-1.9, 0.76, 0.36, 0.95), (-1.3, 0.8, 0.3, 0.96), (0.0, 0.81, 0.28, 0.95), (0.75, 0.8, 0.3, 0.94), (1.8, 0.76, 0.36, 0.86), (1.96, 0.72, 0.42, 0.8)]
    def sec(w, a, b, n): return [(w * (0.95 + 0.05 * math.sin(q * PI)), a + (b - a) * q) for q in np.linspace(0, 1, n)] + [(w - 0.09, b + 0.03), (0, b + 0.05)]
    g = lambda z, k: float(np.interp(z, [q[0] for q in S], [q[k] for q in S]))
    p.lo(skin([(z, sec(a, b, c, 3)) for z, a, b, c in S], PNT)); p.hi(skin([(z, sec(g(z, 1), g(z, 2), g(z, 3), 10)) for z in np.linspace(-2.0, 1.96, 50)], PNT), 0, 0.005, True)
    R = [(-1.1, 0.5, 1.34), (-0.85, 0.6, 1.41), (0.0, 0.62, 1.43), (0.25, 0.58, 1.39)]; rs = lambda w, y, n: [(w, y - 0.05), (w - 0.04, y - 0.01)] + [(w * q, y + 0.015) for q in np.linspace(0.75, 0, n)]
    p.lo(skin([(z, rs(w, y, 2)) for z, w, y in R], PNT)); p.hi(skin([(z, rs(float(np.interp(z, [q[0] for q in R], [q[1] for q in R])), float(np.interp(z, [q[0] for q in R], [q[2] for q in R])), 6)) for z in np.linspace(-1.1, 0.25, 18)], PNT), 0, 0, True)
    for z0, z1, x1, y1 in ((0.78, 0.26, 0.57, 1.38), (-0.32, -0.32, 0.62, 1.41), (-1.45, -1.08, 0.5, 1.34)): p.tube([(0.73, 0.95, z0), (x1, y1, z1)], 0.03, PNT, seg=4)
    for e, z, y in ((1, 1.98, 0.62), (-1, -2.02, 0.68)): p.hi(box(1.4, 0.22, 0.03, DK).T(0, y - 0.1, z), 0.01); p.box(1.6, 0.09, 0.08, CHR, (0, 0.42, z + e * 0.07))
    p.lathe([(0.1, 0), (0.1, 0.03), (0, 0.045)], CHR, (0.55, 0.65, 1.97), axis="z", seg=9); p.hi(box(0.16, 0.16, 0.02, RED).T(0.6, 0.6, -2.03), 0.01)
    for x in np.arange(0, 0.42, 0.04): p.hi(box(0.014, 0.17, 0.03, CHR).T(x, 0.545, 1.995), 0.002)
    for z in (0.72, -0.32, -1.2): p.hi(box(0.012, 0.58, 0.012, DK).T(0.812, 0.36, z), 0)
    for z in (-0.12, -1.02): p.hi(box(0.03, 0.025, 0.13, CHR).T(0.815, 0.82, z), 0.004)
    p.hi(tube([(0.815, 0.62, z) for z in (-1.9, 0, 1.85)], 0.012, CHR))
    for z in (1.25, -1.18): p.hi(cyl(0.34, 0.34, 0.04, DK, seg=36).R(0, 0, PI / 2).T(0.815, 0.3, z)); p.lathe([(0.29, -0.08), (0.3, 0.06), (0.17, 0.09), (0.16, 0.05), (0, 0.06)], RUB, (0.72, 0.29, z), (0, 0, -PI / 2), seg=11, fine=[(0.27, -0.09), (0.3, -0.05), (0.3, 0.05), (0.27, 0.08), (0.18, 0.09), (0.17, 0.05), (0.06, 0.06), (0.05, 0.08), (0, 0.08)])
    p.box(1.55, 0.03, 3.4, DK, (0, 0.27, -0.1))
    for z in (0.0, -0.85): p.box(1.3, 0.2, 0.5, DK, (0, 0.35, z), bevel=0.04); p.box(1.3, 0.55, 0.1, DK, (0, 0.55, z - 0.28), (-0.2, 0, 0), bevel=0.04)
    p.box(1.36, 0.16, 0.25, DK, (0, 0.82, 0.62))
    return p


def roller(rect):
    """A road roller with two smooth drums, 3 m."""
    p = Part("roller", rect, half=True, ray=0.04)
    for z in (1.0, -1.0): p.cyl(0.52, 0.52, 1.44, STL, (0.72, 0.52, z), (0, 0, PI / 2), seg=16); p.hi(cyl(0.42, 0.42, 0.03, DK, seg=40).R(0, 0, PI / 2).T(0.735, 0.52, z)); p.hi(cyl(0.12, 0.12, 0.08, PNT, seg=30).R(0, 0, PI / 2).T(0.75, 0.52, z))
    p.both(prism([(-1.6, 0.5), (-1.55, 0.72), (1.55, 0.72), (1.6, 0.5), (1.0, 0.42), (-1.0, 0.42)], 0.09, PNT, 0.82), 0.015); p.both(prism([(-1.7, 0.72), (-1.6, 1.35), (-0.2, 1.35), (-0.1, 1.1), (0.5, 1.1), (0.6, 1.25), (1.55, 1.2), (1.7, 0.72)], 1.7, PNT), 0.03, 0.01)
    for k in range(9): p.hi(box(0.03, 0.3, 0.035, DK).T(0.855, 0.88, -1.4 + 0.1 * k), 0.004)
    p.box(0.55, 0.14, 0.5, DK, (0, 1.12, 0.12), bevel=0.04); p.box(0.55, 0.5, 0.12, DK, (0, 1.22, -0.16), bevel=0.04); p.tube([(0, 1.2, 0.95), (0, 1.62, 0.72)], 0.04, DK, seg=5); p.lathe([(0.2, -0.02), (0.22, 0), (0.2, 0.02), (0.18, 0)], DK, (0, 1.64, 0.7), (0.6, 0, 0), seg=10)
    p.tube([(0.78, 1.2, -0.55), (0.78, 2.1, -0.45), (0.0, 2.14, -0.45)], 0.04, PNT, seg=5); p.lathe([(0.09, 0), (0.1, 0.05), (0, 0.07)], CHR, (0.6, 0.98, 1.66), axis="z", seg=8)
    return p


def forklift(rect):
    p = Part("forklift", rect, half=True, ray=0.04)
    p.both(prism([(-1.35, 0.35), (-1.45, 0.6), (-1.4, 1.15), (-0.55, 1.2), (-0.45, 0.72), (0.35, 0.72), (0.5, 1.2), (0.75, 1.15), (0.8, 0.35)], 1.12, PNT), 0.04, 0.01)
    p.box(0.5, 0.12, 0.45, DK, (0, 1.2, -0.75), bevel=0.04); p.box(0.5, 0.42, 0.1, DK, (0, 1.28, -1.02), bevel=0.04); p.lathe([(0.17, -0.02), (0.19, 0), (0.17, 0.02), (0.15, 0)], DK, (0, 1.35, 0.35), (0.6, 0, 0), seg=10); p.tube([(0, 1.1, 0.55), (0, 1.35, 0.36)], 0.03, DK, seg=4)
    for z, r in ((0.55, 0.34), (-1.0, 0.27)): p.lathe([(r * 0.9, -0.1), (r, -0.06), (r, 0.06), (r * 0.6, 0.1), (r * 0.55, 0.05), (0, 0.06)], RUB, (0.55, r, z), (0, 0, -PI / 2), seg=12)
    p.tube([(0.5, 1.15, 0.6), (0.48, 2.1, 0.4), (0.46, 2.1, -0.9), (0.5, 1.15, -1.3)], 0.035, PNT, seg=4)
    for x in np.arange(0, 0.5, 0.11): p.tube([(x, 2.1, 0.4), (x, 2.1, -0.9)], 0.016, PNT, seg=3)
    p.box(0.09, 2.1, 0.13, STL, (0.32, 0.12, 0.95)); p.box(0.64, 0.09, 0.1, STL, (0, 2.1, 0.95)); p.box(0.9, 0.12, 0.05, STL, (0, 0.3, 1.05)); p.box(0.9, 0.12, 0.05, STL, (0, 0.65, 1.05)); p.box(0.11, 0.7, 0.05, STL, (0.28, 0.1, 1.1)); p.box(0.11, 0.05, 1.05, STL, (0.28, 0.1, 1.6))
    p.cyl(0.05, 0.05, 1.7, CHR, (0, 0.2, 0.95), seg=6); p.hi(box(0.02, 0.3, 0.5, DK).T(0.565, 0.7, -1.05), 0.01)
    return p


def engine(rect):
    """Half (+x) of a big two-stroke diesel: seven cylinders along z, 9 m; 6.3 m high."""
    p = Part("engine", rect, half=True, ray=0.09); zs = np.linspace(-3.45, 3.45, 7)
    p.box(3.3, 0.9, 9.0, GRN, (0, 0, 0), bevel=0.05, dent=0.01); p.both(Mesh([(x, y, z) for z in (-4.3, 4.3) for x, y in ((0, 0.9), (1.45, 0.9), (1.1, 3.4), (0, 3.4))], [(1, 5, 2), (5, 6, 2), (2, 6, 3), (6, 7, 3), (0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)], GRN), 0.04, 0.01)
    p.box(2.3, 1.3, 8.7, GRN, (0, 3.4, 0), bevel=0.05); p.box(3.9, 0.07, 9.4, STL, (0, 3.36, 0))
    for z in zs:                                                             # doors of the crankcase, liners, covers, valves
        p.hi(box(0.05, 1.5, 0.9, GRN).R(0, 0, 0.139).T(1.36, 1.35, z), 0.03); p.hi(box(0.05, 0.5, 0.7, GRN).T(1.66, 0.2, z), 0.02)
        for a in np.arange(12) * PI / 6: p.hi(cyl(0.03, 0.03, 0.06, STL, seg=8).R(0, 0, -PI / 2 + 0.139).T(1.30 - 0.09 * math.sin(a) + 0.06, 2.08 + 0.66 * math.sin(a), z + 0.4 * math.cos(a)))
        p.cyl(0.5, 0.48, 0.75, STL, (0, 4.7, z), seg=10); p.cyl(0.58, 0.58, 0.24, GRN, (0, 5.4, z), seg=10); p.cyl(0.2, 0.17, 0.5, STL, (0, 5.62, z), seg=8)
        for a in np.arange(8) * PI / 4: p.hi(cyl(0.05, 0.05, 0.16, CHR, seg=6).T(0.46 * math.cos(a), 5.64, z + 0.46 * math.sin(a)))
        p.tube([(0.2, 5.85, z), (0.75, 5.95, z), (1.0, 5.2, z)], 0.045, (0.42, 0.3, 0.14), seg=4); p.tube([(0.45, 5.0, z), (1.35, 4.95, z)], 0.17, STL, seg=7); p.box(0.28, 0.5, 0.35, GRN, (1.12, 4.7, z))
    p.cyl(0.42, 0.42, 8.6, STL, (1.62, 4.95, -4.3), (PI / 2, 0, 0), seg=11); p.tube([(1.12, 4.65, -4.3), (1.12, 4.65, 4.3)], 0.09, (0.42, 0.3, 0.14), seg=5)
    for y in (0.95, 1.15): p.tube([(1.75, y, -4.4), (1.75, y, 4.4)], 0.05, STL, seg=4)
    for z in np.linspace(-4.6, 4.6, 8):
        p.tube([(1.93, 3.42, z), (1.93, 4.4, z)], 0.02, STL, seg=3); p.both(Mesh([(1.1, 2.5, z), (1.9, 3.36, z), (1.05, 3.36, z)], [(0, 1, 2)], STL), 0)
    for y in (3.9, 4.4): p.tube([(1.93, y, -4.6), (1.93, y, 4.6)], 0.02, STL, seg=3)
    return p


def genset(rect):
    p = Part("genset", rect, ray=0.05)
    p.box(1.3, 0.25, 5.0, STL, (0, 0, 0)); p.box(1.1, 1.2, 2.7, GRN, (0, 0.25, 0.9), bevel=0.04, dent=0.01); p.box(0.75, 0.4, 2.5, GRN, (0, 1.45, 0.9), bevel=0.03)
    p.cyl(0.68, 0.68, 1.5, PNT, (0, 0.98, -2.2), (PI / 2, 0, 0), seg=13); p.cyl(0.3, 0.3, 0.6, STL, (0, 0.98, -0.75), (PI / 2, 0, 0), seg=9)
    for k in range(6):
        z = -0.15 + 0.42 * k; p.hi(box(0.06, 0.55, 0.32, GRN).T(0.56, 0.5, z), 0.02); p.hi(box(0.06, 0.55, 0.32, GRN).T(-0.56, 0.5, z), 0.02); p.hi(box(0.6, 0.12, 0.3, STL).T(0, 1.83, z), 0.03); p.hi(tube([(0.2, 1.9, z), (0.5, 1.95, z), (0.56, 1.3, z)], 0.02, CHR))
    p.tube([(-0.5, 1.75, -0.3), (-0.5, 1.75, 2.1)], 0.13, STL, seg=7); p.lathe([(0.2, 0), (0.36, 0.1), (0.36, 0.3), (0.2, 0.42), (0, 0.42)], GRN, (-0.2, 2.0, 2.1), axis="z", seg=9); p.box(0.7, 0.8, 0.3, PNT, (0.0, 1.55, -1.9))
    for k in range(9): p.hi(box(1.0, 0.02, 0.05, DK).T(0, 0.7 + 0.07 * k, -2.24), 0.002)
    return p


def console(rect):
    p = Part("console", rect, ray=0.04); G = (0.5, 0.55, 0.52)
    p.both(prism([(-0.35, 0.0), (-0.4, 1.35), (-0.2, 1.4), (0.0, 0.98), (0.45, 0.85), (0.45, 0.78), (0.3, 0.7), (0.3, 0.0)], 2.4, G), 0.02)
    a = math.atan2(0.42, 0.2); rr = np.random.default_rng(5)
    for i in range(9):
        for j in range(2):
            x = -1.05 + 0.262 * i; t = 0.28 + 0.44 * j; m = lathe([(0.085, 0), (0.09, 0.012), (0.075, 0.014), (0.072, 0.004), (0, 0.004)], CHR if (i + j) % 3 else DK, seg=26).R(a, 0, 0).T(x, 1.4 - 0.42 * t, -0.2 + 0.2 * t); p.hi(m, 0, 0, True)
        for k in range(5): p.hi(cyl(0.017, 0.015, 0.02, (RED, YEL, CHR, (0.1, 0.35, 0.12), DK)[rr.integers(5)], seg=10).R(0.28, 0, 0).T(-1.05 + 0.262 * i + rr.uniform(-0.05, 0.05), 0.96 - 0.028 * k, 0.07 + 0.08 * k))
    for x in (-0.8, 0.0, 0.8): p.hi(box(0.76, 0.6, 0.02, G).T(x, 0.06, 0.3), 0.01)
    p.box(0.05, 0.16, 0.05, DK, (0.3, 0.92, 0.2)); p.box(0.05, 0.16, 0.05, DK, (0.42, 0.92, 0.2)); p.tube([(-1.15, 0.82, 0.5), (1.15, 0.82, 0.5)], 0.02, CHR, seg=4)
    return p


def washer(rect):
    p = Part("washer", rect, ray=0.04)
    p.box(0.85, 1.35, 0.8, PNT, bevel=0.03, dent=0.008); p.lathe([(0.29, 0), (0.29, 0.05), (0.22, 0.06), (0.2, 0.01), (0, 0.01)], CHR, (0, 0.68, 0.4), axis="z", seg=14, fine=[(0.3, 0), (0.3, 0.045), (0.22, 0.06), (0.2, 0.02), (0.19, -0.02)]); p.hi(cyl(0.2, 0.2, 0.01, GLS, seg=40).R(PI / 2, 0, 0).T(0, 0.68, 0.42))
    p.hi(box(0.75, 0.16, 0.03, DK).T(0, 1.12, 0.4), 0.01); p.hi(box(0.06, 0.1, 0.05, CHR).T(0.3, 0.63, 0.45), 0.01)
    for k in range(4): p.hi(cyl(0.03, 0.03, 0.04, CHR, seg=18).R(PI / 2, 0, 0).T(-0.25 + 0.15 * k, 1.2, 0.45))
    p.hi(box(0.7, 0.16, 0.02, STL).T(0, 0.08, 0.4), 0.01)
    return p


def vending(rect):
    p = Part("vending", rect, ray=0.04)
    p.box(0.9, 1.85, 0.7, PNT, bevel=0.03, dent=0.01); p.hi(box(0.58, 1.0, 0.02, GLS).T(-0.1, 0.7, 0.35), 0.01); p.hi(box(0.6, 0.18, 0.05, DK).T(-0.1, 0.28, 0.335), 0.01); p.hi(box(0.13, 0.5, 0.03, CHR).T(0.33, 0.9, 0.35), 0.01)
    for y in np.arange(0.78, 1.65, 0.2):
        p.hi(box(0.56, 0.015, 0.04, CHR).T(-0.1, y, 0.365), 0.002)
        for k in range(6): p.hi(box(0.06, 0.1, 0.03, ((0.6, 0.15, 0.1), (0.7, 0.55, 0.15), (0.2, 0.35, 0.5))[k % 3]).T(-0.34 + 0.095 * k, y + 0.02, 0.365), 0.006)
    return p


def table(rect):
    p = Part("table", rect, ray=0.04); p.box(1.15, 0.05, 0.75, WD, (0, 0.7, 0), bevel=0.015); p.hi(tube([(-0.58, 0.72, 0.38), (0.58, 0.72, 0.38)], 0.012, CHR)); p.cyl(0.05, 0.05, 0.68, CHR, (0, 0.02, 0), seg=7); p.lathe([(0.27, 0), (0.25, 0.03), (0.05, 0.06)], CHR, seg=10); p.box(0.8, 0.03, 0.08, STL, (0, 0.67, 0))
    return p


def seat(rect):
    p = Part("seat", rect, ray=0.04); C = (0.42, 0.2, 0.1)
    p.box(0.48, 0.09, 0.46, C, (0, 0.4, 0.02), bevel=0.03, dent=0.02); p.box(0.48, 0.45, 0.08, C, (0, 0.5, -0.22), (-0.15, 0, 0), bevel=0.03, dent=0.02)
    for s in (-1, 1): p.tube([(s * 0.21, 0.0, 0.22), (s * 0.21, 0.42, 0.2), (s * 0.21, 0.42, -0.2), (s * 0.21, 0.0, -0.26)], 0.014, CHR, seg=4)
    return p


def toilet(rect):
    p = Part("toilet", rect, ray=0.04); W = (0.75, 0.74, 0.7)
    p.lathe([(0.14, 0), (0.12, 0.15), (0.2, 0.36), (0.21, 0.4), (0.16, 0.4), (0.12, 0.25), (0, 0.2)], W, (0, 0, 0.1), seg=11); p.box(0.4, 0.36, 0.17, W, (0, 0.42, -0.2), bevel=0.03); p.box(0.18, 0.3, 0.2, W, (0, 0.08, -0.12)); p.hi(cyl(0.03, 0.03, 0.03, CHR, seg=16).T(0, 0.78, -0.2))
    p.box(0.38, 0.38, 0.025, DK, (0, 0.43, -0.09), (-0.12, 0, 0), bevel=0.01)
    return p


def carton(rect):
    p = Part("carton", rect, ray=0.03); p.box(0.6, 0.36, 0.4, CRD, bevel=0.01, dent=0.05); p.hi(box(0.07, 0.004, 0.42, (0.62, 0.55, 0.42)).T(0, 0.36, 0)); p.hi(box(0.3, 0.12, 0.004, (0.3, 0.12, 0.08)).T(0, 0.12, 0.2)); p.hi(box(0.6, 0.004, 0.006, DK).T(0, 0.363, 0))
    return p


def can(rect):
    p = Part("can", rect, ray=0.02); p.lathe([(0, 0), (0.15, 0), (0.15, 0.34), (0.11, 0.35), (0, 0.33)], PNT, seg=10, fine=[(0, 0.01), (0.14, 0.01), (0.153, 0), (0.153, 0.012), (0.148, 0.018), (0.148, 0.325), (0.154, 0.33), (0.154, 0.342), (0.135, 0.345), (0.13, 0.33), (0.12, 0.33), (0.115, 0.34), (0, 0.34)])
    p.hi(tube([(0.152 * math.cos(a), 0.29 - 0.14 * math.sin(a), 0.152 * math.sin(a)) for a in np.linspace(0, PI, 20)], 0.004, STL)); p.hi(cyl(0.1492, 0.1492, 0.2, (0.6, 0.56, 0.4), seg=48, caps=False).T(0, 0.07, 0))
    return p


def bottle(rect):
    p = Part("bottle", rect, ray=0.012); p.lathe([(0, 0), (0.042, 0), (0.043, 0.16), (0.016, 0.215), (0.016, 0.27), (0, 0.27)], (0.06, 0.2, 0.55), seg=6); p.hi(cyl(0.0445, 0.0445, 0.08, (0.6, 0.6, 0.55), seg=24, caps=False).T(0, 0.05, 0)); p.hi(cyl(0.018, 0.018, 0.03, (0.65, 0.65, 0.62), seg=16).T(0, 0.245, 0))
    return p


def vent(rect):
    """A mushroom ventilator, 1.1 m."""
    p = Part("vent", rect, ray=0.04); p.cyl(0.32, 0.32, 0.75, PNT, seg=11, caps=False); p.lathe([(0.52, 0.62), (0.55, 0.78), (0.4, 0.95), (0, 1.02)], PNT, seg=12); p.lo(lathe([(0.32, 0.64), (0.52, 0.62)], DK, seg=12)); p.hi(lathe([(0.32, 0.64), (0.52, 0.62)], DK, seg=48)); p.lathe([(0.42, 0), (0.42, 0.04), (0.32, 0.05)], STL, seg=11)
    p.hi(tube([(0.13 * math.cos(a), 1.12, 0.13 * math.sin(a)) for a in np.linspace(0, 2 * PI, 30)], 0.014, RED)); p.rivets([(0.38 * math.cos(a), 0.045, 0.38 * math.sin(a)) for a in np.arange(12) * PI / 6], (0, 1, 0), 0.016)
    return p


SHAPES = dict(cab=cab, truck_wheel=truck_wheel, flat=flat, cover=cover, lada=lada, roller=roller, forklift=forklift, engine=engine, genset=genset, console=console, washer=washer, vending=vending, table=table, seat=seat,
              toilet=toilet, carton=carton, can=can, bottle=bottle, vent=vent)
SHAPES.update({k: f for k, f in {**DP.SHAPES, **LP.SHAPES}.items() if k in ZENOBIA and k not in SHAPES})

if __name__ == "__main__":
    only = [n for n in os.environ.get("ONLY", "").split(",") if n] or list(SHAPES)
    out = Path(os.environ.get("OUT", Path(__file__).resolve().parent.parent.parent / "model_sources" / "baked" / "zenobia"))
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [SHAPES[n](ZENOBIA[n]) for n in only]
    for p in parts: p.rust = dict(cover=-0.2, carton=-0.25, bottle=-0.3, boat=-0.1, toilet=-0.1, seat=-0.1, table=0.0, bed=0.1, lada=0.25, washer=0.2, vending=0.25, liner_basin=-0.05).get(p.name)
    bake(parts, int(os.environ.get("ATLAS", 2048)), out, rust=float(os.environ.get("RUST", 0.38)))
