"""
The war cargo of the SS Thistlegorm, with its detail baked (Blender; author: Álvaro C. Chulvi, with AI assistance; CC BY 4.0).

    blender -b --factory-startup --python tools/blender/war_cargo.py
    -> model_sources/baked/war_cargo.npz (light meshes), war_cargo_n.png and war_cargo_c.png (atlas)

Bedford OY 3-ton lorry (6.2 x 2.2 m), Norton 16H motorcycle (2.2 m), Universal carrier (3.7 x 2.1 m), ammunition boots,
rifle crates, an aircraft wing panel; and from the ship: a bath, a basin and the engine telegraph. Sizes after the
makers' published dimensions; small parts simplified. Forward is +z, up is +y, standing on y = 0.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bakekit import Part, bake, box, cyl, lathe, tube, merge, Mesh  # noqa: E402
import numpy as np  # noqa: E402

PI = math.pi
KH, KD, RUB, STL, WOOD, LEA, DK = (0.34, 0.35, 0.25), (0.26, 0.27, 0.2), (0.075, 0.075, 0.08), (0.36, 0.35, 0.34), (0.42, 0.33, 0.22), (0.2, 0.13, 0.08), (0.1, 0.1, 0.1)
AL, WHT, BRS = (0.5, 0.52, 0.52), (0.72, 0.72, 0.68), (0.5, 0.38, 0.17)


def arc_plate(r, w, a0, a1, c, n, t=0.012, x=0.0):
    """A mudguard: a strip bent round the x axis, from angle a0 to a1 (0 = up, + = forward)."""
    v, f = [], []
    for k in range(n + 1):
        a = a0 + (a1 - a0) * k / n
        for q in (r, r + t):
            for s in (-1, 1):
                v.append((x + s * w / 2, q * math.cos(a), q * math.sin(a)))
    for k in range(n):
        i, j = 4 * k, 4 * (k + 1)
        for a, b, cc, d in ((0, 1, 1, 0), (3, 2, 2, 3), (2, 0, 0, 2), (1, 3, 3, 1)):
            f += [(i + a, i + b, j + cc), (i + a, j + cc, j + d)]
    f += [(0, 2, 3), (0, 3, 1), (4 * n, 4 * n + 1, 4 * n + 3), (4 * n, 4 * n + 3, 4 * n + 2)]
    return Mesh(v, f, c)


def prism(pts, w, c, x=0.0):
    """A flat outline [(z, y)] made w wide along x."""
    P = np.array(pts, float); n = len(P); cen = P.mean(0)
    v = [(x - w / 2, y, z) for z, y in P] + [(x + w / 2, y, z) for z, y in P] + [(x - w / 2, cen[1], cen[0]), (x + w / 2, cen[1], cen[0])]
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    m = Mesh(v, f, c)
    a = np.roll(P, -1, 0); area = (P[:, 0] * a[:, 1] - a[:, 0] * P[:, 1]).sum()
    if area > 0:
        m.f = m.f[:, ::-1]
    return m


# ── Bedford OY ───────────────────────────────────────────────────────────────
def lorry_wheel(rect):
    p = Part("lorry_wheel", rect, ray=0.035)                                # centred, axle along x, outside to +x
    R, w = 0.47, 0.25
    prof = [(0.27, -w * 0.42), (0.34, -w / 2), (0.43, -w * 0.46), (R, -w * 0.3), (R, w * 0.3), (0.43, w * 0.46), (0.34, w / 2), (0.27, w * 0.42), (0.25, w * 0.2), (0.12, w * 0.12), (0.09, w * 0.3), (0, w * 0.3)]
    p.lo(lathe(prof, RUB, seg=16).R(0, 0, -PI / 2)); p.lo(cyl(0.26, 0.26, 0.02, STL, seg=12).R(0, 0, -PI / 2).T(-w * 0.3, 0, 0))
    p.hi(lathe([(0.27, -w * 0.42), (0.3, -w * 0.47), (0.34, -w / 2), (0.39, -w * 0.5), (0.43, -w * 0.46), (R - 0.02, -w * 0.32), (R - 0.02, w * 0.32), (0.43, w * 0.46), (0.39, w * 0.5), (0.34, w / 2), (0.3, w * 0.47), (0.27, w * 0.42)], RUB, seg=64).R(0, 0, -PI / 2), 0, 0, True)
    p.hi(lathe([(0.275, w * 0.45), (0.285, w * 0.45), (0.28, w * 0.38), (0.25, w * 0.34), (0.245, w * 0.16), (0.17, w * 0.2), (0.12, w * 0.12), (0.095, w * 0.12), (0.09, w * 0.3), (0.05, w * 0.34), (0, w * 0.34)], KD, seg=48).R(0, 0, -PI / 2), 0, 0, True)
    p.hi(cyl(0.26, 0.26, 0.02, STL, seg=32).R(0, 0, -PI / 2).T(-w * 0.3, 0, 0))
    for k in range(30):                                                    # the tread: staggered blocks
        a = 2 * PI * k / 30
        for s in (-1, 1):
            p.hi(box(0.095, 0.03, 0.062, RUB).T(s * 0.055, R - 0.028, 0).R(a + (s > 0) * PI / 30, 0, 0), 0.006)
    for k in range(6):
        a = 2 * PI * k / 6
        p.hi(cyl(0.018, 0.018, 0.03, STL, seg=6).R(0, 0, -PI / 2).T(w * 0.17, 0.15 * math.cos(a), 0.15 * math.sin(a)))
        p.hi(cyl(0.035, 0.035, 0.03, (0.03, 0.03, 0.03), seg=16).R(0, 0, -PI / 2).T(w * 0.145, 0.21 * math.cos(a + 0.5), 0.21 * math.sin(a + 0.5)))
    return p


def lorry(rect):
    p = Part("lorry", rect, half=True, ray=0.03)
    # chassis, axles, springs, bumper
    p.box(0.09, 0.2, 5.9, DK, (0.42, 0.62, -0.05)); p.box(1.5, 0.1, 0.1, DK, (0, 0.42, 2.15)); p.box(1.5, 0.14, 0.14, DK, (0, 0.4, -1.75))
    p.cyl(0.2, 0.2, 0.3, DK, (0, 0.47, -1.9), (PI / 2, 0, 0), seg=8)
    for z in (2.15, -1.75):
        p.lo(prism([(z - 0.6, 0.62), (z, 0.46), (z + 0.6, 0.62), (z, 0.56)], 0.07, STL, 0.56))
        for k in range(5):
            q = 0.6 - 0.1 * k; p.hi(prism([(z - q, 0.60 - 0.028 * k + 0.02), (z, 0.55 - 0.028 * k), (z + q, 0.60 - 0.028 * k + 0.02), (z + q, 0.62 - 0.028 * k + 0.02), (z, 0.57 - 0.028 * k), (z - q, 0.62 - 0.028 * k + 0.02)], 0.07, STL, 0.56))
    p.box(2.0, 0.16, 0.06, KD, (0, 0.6, 3.08), dent=0.03)
    # bonnet: the flat sloping front of the war model
    p.both(prism([(1.55, 0.95), (2.86, 0.95), (2.86, 1.42), (1.55, 1.68)], 1.36, KH), 0.03, 0.03)
    p.box(1.3, 0.62, 0.03, DK, (0, 0.78, 2.87), bevel=0)
    for x in np.arange(0, 0.62, 0.075): p.hi(box(0.022, 0.62, 0.03, KD).T(x, 0.78, 2.9), 0.006)
    for y in (0.78, 1.08, 1.38): p.hi(box(1.34, 0.03, 0.045, KD).T(0, y, 2.9), 0.006)
    for k in range(9): p.hi(box(0.03, 0.03, 0.11, KD).R(0.0, 0, 0.5).T(0.685, 1.08 + (k % 1), 1.75 + 0.115 * k), 0.004); p.hi(box(0.03, 0.24, 0.05, DK).T(0.675, 1.1, 1.75 + 0.115 * k), 0)
    p.hi(box(0.015, 0.02, 1.25, KD).R(0.195, 0, 0).T(0.0, 1.565, 2.2), 0.004)
    # mudguards, headlamps, running board
    for lo_, n in ((True, 5), (False, 24)):
        m = arc_plate(0.6, 0.34, -1.25, 0.95, KH, n).T(0.86, 0.5, 2.15)
        p.lo(m) if lo_ else p.hi(m, 0.004, 0, True)
    p.box(0.36, 0.03, 0.62, KH, (0.86, 1.03, 2.62), (0.25, 0, 0)); p.box(0.34, 0.05, 1.0, KD, (0.88, 0.58, 1.02))
    for k in range(9): p.hi(box(0.3, 0.012, 0.02, KD).T(0.88, 0.63, 0.6 + k * 0.1), 0.003)
    p.lathe([(0.03, -0.12), (0.11, -0.06), (0.125, 0.0), (0.105, 0.02), (0, 0.035)], KH, (0.8, 1.2, 2.86), axis="z", seg=8, fine=[(0.03, -0.12), (0.09, -0.09), (0.115, -0.03), (0.13, 0.0), (0.13, 0.015), (0.112, 0.02), (0.105, 0.0), (0.06, 0.02), (0, 0.03)])
    # cab: panels with a real inside
    p.box(1.9, 0.75, 0.05, KH, (0, 0.92, 1.55), dent=0.02)                                  # firewall
    p.box(0.05, 0.62, 1.2, KH, (0.95, 0.92, 0.95), dent=0.05)                               # door, its lower half
    p.box(0.055, 0.8, 0.09, KH, (0.93, 1.52, 1.5), (-0.1, 0, 0)); p.box(0.055, 0.8, 0.09, KH, (0.94, 1.52, 0.38))   # pillars
    p.box(1.94, 1.38, 0.05, KH, (0, 0.94, 0.33), dent=0.05); p.hi(box(0.62, 0.3, 0.02, DK).T(0, 1.75, 0.365), 0.01)
    p.lo(prism([(0.28, 2.3), (0.9, 2.38), (1.5, 2.3), (1.5, 2.26), (0.28, 2.26)], 1.96, KH)); p.hi(prism([(0.28, 2.3), (0.55, 2.355), (0.9, 2.38), (1.25, 2.355), (1.5, 2.3), (1.5, 2.26), (0.28, 2.26)], 1.96, KH), 0.03, 0.06)
    p.box(1.86, 0.06, 0.06, KD, (0, 1.64, 1.54)); p.box(0.05, 0.62, 0.05, KD, (0, 1.68, 1.5), (-0.08, 0, 0)); p.box(1.86, 0.05, 0.05, KD, (0, 2.22, 1.48))   # windscreen frame
    p.hi(box(0.02, 0.03, 0.14, STL).T(0.985, 1.36, 0.55), 0.006); p.hi(box(0.012, 0.52, 0.012, DK).T(0.977, 0.97, 0.4), 0); p.hi(box(0.012, 0.52, 0.012, DK).T(0.977, 0.97, 1.5), 0)
    for y in (1.05, 1.4): p.hi(cyl(0.014, 0.014, 0.09, STL, seg=12).T(0.985, y, 1.5))
    p.box(1.75, 0.3, 0.5, LEA, (0, 0.98, 0.68), bevel=0.05, dent=0.05); p.box(1.75, 0.45, 0.12, LEA, (0, 1.28, 0.42), bevel=0.04, dent=0.05)
    p.box(1.8, 0.04, 1.2, DK, (0, 0.9, 0.95)); p.box(1.8, 0.22, 0.05, KD, (0, 1.42, 1.5))                         # floor, dash
    # the bed: planks on bearers, sides of three boards, irons
    p.lo(box(2.16, 0.07, 3.72, WOOD).T(0, 1.08, -1.6))
    for k in range(10): p.hi(box(0.206, 0.07, 3.72, tuple(np.array(WOOD) * (0.8 + 0.4 * ((k * 0.618) % 1)))).T(-0.972 + 0.216 * k, 1.08, -1.6), 0.008, 0.012)
    for z in np.arange(-3.3, 0.2, 0.7): p.box(2.0, 0.13, 0.08, DK, (0, 0.95, z), lo=z in (-3.3,))
    def side(w, at, rot=0.0):
        p.lo(box(0.045, 0.56, w, WOOD).R(0, rot, 0).T(*at))
        for j in range(3): p.hi(box(0.045, 0.178, w, tuple(np.array(WOOD) * (0.85 + 0.3 * ((j * 0.618 + w) % 1)))).T(0, 0.19 * j, 0).R(0, rot, 0).T(*at), 0.008, 0.012)
        for u in np.linspace(-w / 2 + 0.12, w / 2 - 0.12, max(2, int(w / 0.62))):
            p.hi(box(0.014, 0.58, 0.06, STL).T(0.027, -0.02, u).R(0, rot, 0).T(*at), 0.004)
            c, s = math.cos(rot), math.sin(rot)
            p.rivets([(at[0] + 0.035 * c + u * s, at[1] + y, at[2] - 0.035 * s + u * c) for y in (0.06, 0.14, 0.25, 0.33, 0.44, 0.52)], (c, 0, -s), 0.013)
    side(3.72, (1.09, 1.14, -1.6)); side(2.16, (0, 1.14, -3.44), PI / 2); side(2.16, (0, 1.14, 0.24), -PI / 2)
    p.box(0.3, 0.32, 0.7, KD, (0.75, 0.62, -0.35), bevel=0.04, dent=0.02)                                         # petrol tank
    for lo_, n in ((True, 4), (False, 16)):
        m = arc_plate(0.56, 0.3, -0.8, 0.8, KD, n).T(0.86, 0.47, -1.75)
        p.lo(m) if lo_ else p.hi(m, 0.004, 0, True)
    return p


def steering(rect):
    p = Part("steering", rect)
    a = np.linspace(0, 2 * PI, 9); b = np.linspace(0, 2 * PI, 33)
    p.lo(tube([(0.2 * math.cos(t), 0, 0.2 * math.sin(t)) for t in a], 0.016, DK, seg=4)); p.hi(tube([(0.2 * math.cos(t), 0, 0.2 * math.sin(t)) for t in b], 0.014, DK, seg=10), 0, 0, True)
    for t in (0.3, 2.4, 4.5): p.tube([(0, 0, 0), (0.2 * math.cos(t), 0, 0.2 * math.sin(t))], 0.01, STL, seg=3)
    p.tube([(0, 0.02, 0), (0, -0.7, 0)], 0.022, STL, seg=5)
    return p


# ── Norton 16H ───────────────────────────────────────────────────────────────
def moto_wheel(rect):
    p = Part("moto_wheel", rect, ray=0.02)
    R = 0.335
    ring = lambda r, seg, ts: Mesh(*_torus(R - r, r, seg, ts), RUB)
    p.lo(ring(0.045, 14, 5)); p.hi(ring(0.043, 64, 18), 0, 0, True)
    p.lo(lathe([(0.27, -0.03), (0.252, 0), (0.27, 0.03)], STL, seg=14).R(0, 0, -PI / 2)); p.hi(lathe([(0.285, -0.03), (0.27, -0.032), (0.255, -0.012), (0.255, 0.012), (0.27, 0.032), (0.285, 0.03)], STL, seg=64).R(0, 0, -PI / 2), 0, 0, True)
    p.lathe([(0, -0.055), (0.075, -0.055), (0.08, -0.02), (0.035, -0.015), (0.035, 0.05), (0, 0.05)], STL, (0, 0, 0), (0, 0, -PI / 2), seg=8)
    for k in range(44): p.hi(box(0.05, 0.008, 0.02, RUB).T(0, R - 0.004, 0).R(2 * PI * k / 44, 0, 0), 0.003)
    for k in range(12):
        a = 2 * PI * k / 12; s = 0.03 if k % 2 else -0.03; q = a + (0.35 if k % 4 < 2 else -0.35)
        A, B = (s, 0.035 * math.cos(a), 0.035 * math.sin(a)), (0, 0.262 * math.cos(q), 0.262 * math.sin(q))
        p.lo(tube([A, B], 0.0055, STL, seg=3)); p.hi(tube([A, B], 0.004, STL, seg=8), 0, 0, True)
    return p


def _torus(R, r, n, m):
    v = [((r * math.sin(b)), (R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a)) for a in np.linspace(0, 2 * PI, n, endpoint=False) for b in np.linspace(0, 2 * PI, m, endpoint=False)]
    f = []
    for i in range(n):
        for j in range(m):
            a, b, c, d = i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m
            f += [(a, b, c), (a, c, d)]
    return v, f


def moto(rect):
    p = Part("moto", rect, ray=0.022)
    F, Rr = 0.69, -0.68                                                     # axles
    # frame, girder fork, handlebar
    p.tube([(0, 0.86, 0.36), (0, 0.42, 0.30), (0, 0.2, 0.22), (0, 0.2, -0.22), (0.06, 0.335, Rr)], 0.018, DK); p.tube([(0, 0.2, -0.22), (-0.06, 0.335, Rr)], 0.015, DK)
    p.tube([(0, 0.84, 0.36), (0, 0.74, -0.18), (0, 0.24, -0.18)], 0.017, DK)
    for s in (-1, 1):
        p.tube([(s * 0.06, 0.62, -0.17), (s * 0.075, 0.335, Rr)], 0.012, DK, seg=4)
        p.tube([(s * 0.075, 0.95, 0.42), (s * 0.085, 0.62, 0.55), (s * 0.075, 0.335, F)], 0.014, DK, seg=4)
        p.tube([(s * 0.03, 0.98, 0.40), (s * 0.2, 1.04, 0.40), (s * 0.36, 1.02, 0.24)], 0.013, DK, seg=4); p.tube([(s * 0.29, 1.03, 0.31), (s * 0.375, 1.02, 0.225)], 0.019, RUB, seg=5)
        p.tube([(s * 0.02, 0.22, -0.02), (s * 0.24, 0.22, -0.02)], 0.018, RUB, seg=4)                               # footrests
    p.box(0.13, 0.03, 0.05, DK, (0, 0.92, 0.41)); p.cyl(0.028, 0.028, 0.2, STL, (0, 0.72, 0.47), seg=5)              # the spring of the fork
    for k in range(7): p.hi(cyl(0.036, 0.036, 0.012, STL, seg=20).T(0, 0.735 + 0.026 * k, 0.47))
    # headlamp, tank, saddle
    p.lathe([(0, -0.1), (0.06, -0.075), (0.085, 0), (0.07, 0.015), (0, 0.022)], DK, (0, 0.86, 0.6), axis="z", seg=8)
    tl = [(-0.1, 0.70), (-0.09, 0.8), (0.05, 0.865), (0.22, 0.87), (0.31, 0.80), (0.32, 0.715)]
    p.lo(prism(tl, 0.25, KH)); p.hi(prism(tl, 0.27, KH), 0.055, 0.01); p.cyl(0.03, 0.03, 0.03, STL, (0.05, 0.855, 0.12), seg=6)
    p.hi(box(0.275, 0.09, 0.2, RUB).T(0, 0.73, 0.02), 0.02)
    sd = [(-0.4, 0.755), (-0.39, 0.815), (-0.27, 0.785), (-0.12, 0.79), (-0.12, 0.75)]
    p.lo(prism(sd, 0.22, LEA)); p.hi(prism(sd, 0.25, LEA), 0.035, 0.01)
    for s in (-1, 1): p.cyl(0.022, 0.022, 0.13, STL, (s * 0.075, 0.63, -0.36), seg=4)
    # engine: crankcase, finned barrel and head, magneto, gearbox, primary case, exhaust
    p.cyl(0.115, 0.115, 0.13, STL, (-0.065, 0.31, 0.06), (0, 0, -PI / 2), seg=9); p.cyl(0.07, 0.07, 0.15, STL, (-0.075, 0.33, -0.14), (0, 0, -PI / 2), seg=7)
    p.lo(cyl(0.082, 0.078, 0.29, STL, seg=8).R(0.05, 0, 0).T(0, 0.39, 0.07))
    p.hi(cyl(0.055, 0.055, 0.29, STL, seg=24).R(0.05, 0, 0).T(0, 0.39, 0.07))
    for k in range(13): p.hi(cyl(0.086, 0.086, 0.007, STL, seg=32).R(0.05, 0, 0).T(0, 0.42 + 0.02 * k, 0.071 + 0.001 * k))
    p.box(0.07, 0.07, 0.12, DK, (0.02, 0.42, -0.07), bevel=0.02); p.lo(prism([(-0.2, 0.25), (0.12, 0.22), (0.15, 0.31), (0.11, 0.39), (-0.16, 0.41), (-0.21, 0.33)], 0.04, STL, -0.1)); p.hi(prism([(-0.2, 0.25), (-0.1, 0.22), (0.1, 0.21), (0.15, 0.26), (0.155, 0.34), (0.11, 0.4), (-0.12, 0.42), (-0.19, 0.39), (-0.215, 0.32)], 0.044, STL, -0.1), 0.014)
    p.tube([(0.05, 0.63, 0.13), (0.09, 0.6, 0.24), (0.11, 0.4, 0.28), (0.12, 0.25, 0.12), (0.12, 0.25, -0.3)], 0.021, STL, seg=5); p.cyl(0.042, 0.036, 0.5, STL, (0.12, 0.25, -0.3), (-PI / 2, 0, 0), seg=7)
    p.box(0.05, 0.16, 0.2, KD, (0.12, 0.5, -0.3), bevel=0.015)
    for r, a0, a1, z in ((0.375, -1.35, 0.75, F), (0.375, -2.0, 0.75, Rr)):                                       # mudguards
        p.lo(arc_plate(r, 0.11, a0, a1, KH, 6, 0.006).T(0, 0.335, z)); p.hi(arc_plate(r, 0.12, a0, a1, KH, 30, 0.006).T(0, 0.335, z), 0.002, 0, True)
        for a in (a0 + 0.25,):
            for s in (-1, 1): p.tube([(s * 0.06, 0.335 + r * math.cos(a), z + r * math.sin(a)), (s * 0.07, 0.335, z)], 0.007, DK, seg=3)
    p.box(0.26, 0.02, 0.34, DK, (0, 0.735, -0.78)); p.tube([(0.1, 0.2, 0.0), (0.22, 0.02, -0.12)], 0.012, STL, seg=3)      # rack, stand
    p.box(0.012, 0.035, 0.6, DK, (-0.07, 0.38, -0.42), (-0.03, 0, 0)); p.box(0.012, 0.03, 0.6, DK, (-0.07, 0.27, -0.42), (0.05, 0, 0))     # chain
    return p


# ── Universal carrier ────────────────────────────────────────────────────────
def carrier(rect):
    p = Part("carrier", rect, half=True, ray=0.03)
    t = 0.03
    pl = lambda w, h, d, at, rot=(0, 0, 0), dent=0.02, c=KH: p.box(w, h, d, c, at, rot, 0.006, dent)
    pl(1.5, t, 3.2, (0, 0.32, 0)); pl(t, 0.62, 3.1, (0.75, 0.34, -0.05)); pl(0.36, t, 3.3, (0.9, 0.95, 0.0)); pl(t, 0.42, 2.7, (1.03, 0.97, -0.25))      # floor, inner sides, guards, upper sides
    pl(2.06, 0.5, t, (0, 0.95, -1.6)); pl(1.5, 0.66, t, (0, 0.32, -1.6))
    pl(1.5, 0.55, t, (0, 0.33, 1.72), (-0.35, 0, 0)); pl(2.06, 0.62, t, (0, 0.86, 1.55), (-0.62, 0, 0)); pl(2.06, 0.42, t, (0, 1.12, 1.02), (-0.18, 0, 0))   # nose, glacis, front plate
    p.hi(box(0.5, 0.06, 0.02, (0.02, 0.02, 0.02)).T(0.45, 1.36, 1.06), 0.01)
    pl(0.62, 0.72, 1.9, (0, 0.34, -0.55), dent=0.03, c=KD)                                                      # the engine, amidships
    for k in range(9): p.hi(box(0.5, 0.012, 0.05, DK).T(0, 1.06, -1.3 + 0.16 * k), 0.003)
    pl(0.5, 0.12, 0.45, (0.5, 0.55, 0.45), c=LEA); p.box(0.42, 0.32, 0.12, LEA, (0.5, 0.64, 0.22), bevel=0.03)
    p.tube([(0.9, 0.98, -1.55), (0.9, 0.98, -0.3)], 0.045, STL, seg=6)
    for z in np.arange(-1.5, 1.2, 0.18): p.rivets([(1.047, y, z) for y in (1.0, 1.34)], (1, 0, 0), 0.014)
    for x in np.arange(0.05, 1.0, 0.16): p.rivets([(x, 0.9 + 0.36 * math.cos(0.62), 1.60 - 0.36 * math.sin(0.62) + 0.0)], (0, 0.58, 0.81), 0.014)
    p.lathe([(0.03, -0.1), (0.08, -0.05), (0.09, 0), (0, 0.02)], KD, (0.86, 1.0, 1.72), axis="z", seg=7)
    # the track round its wheels
    path = []
    for (zc, yc, r), a0, a1 in (((1.42, 0.45, 0.27), 1.7, -1.2), ((0.78, 0.31, 0.27), -1.5, -1.65), ((-0.75, 0.31, 0.27), -1.5, -1.65), ((-1.42, 0.5, 0.27), -1.95, -4.6)):
        for a in np.linspace(a0, a1, 7 if abs(a1 - a0) > 1 else 2): path.append((zc + r * math.cos(a), yc + r * math.sin(a)))
    P = np.array(path); c = np.vstack([P, P[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    def band(n, h):
        u = np.linspace(0, s[-1], n, endpoint=False); z, y = np.interp(u, s, c[:, 0]), np.interp(u, s, c[:, 1]); mz, my = z.mean(), 0.42
        d = np.stack([np.roll(z, -1) - np.roll(z, 1), np.roll(y, -1) - np.roll(y, 1)], 1); d /= np.linalg.norm(d, axis=1, keepdims=True); nn = np.stack([-d[:, 1], d[:, 0]], 1)
        nn *= np.sign(((np.stack([z - mz, y - my], 1)) * nn).sum(1))[:, None]
        return z, y, d, nn
    z, y, d, nn = band(26, 0)
    v, f = [], []
    for i in range(26):
        for q in (0.0, 0.05):
            for sx in (0.775, 1.035): v.append((sx, y[i] + nn[i, 1] * q, z[i] + nn[i, 0] * q))
    for i in range(26):
        j = (i + 1) % 26; a, b = 4 * i, 4 * j
        for q, r_, g in ((0, 1, 0), (2, 3, 1), (0, 2, 1), (1, 3, 0)):
            t1 = [(a + q, a + r_, b + r_), (a + q, b + r_, b + q)]; f += [x[::-1] for x in t1] if g else t1
    p.lo(Mesh(v, f, DK))
    n = 84; z, y, d, nn = band(n, 0)
    for i in range(n):
        a = math.atan2(d[i, 1], d[i, 0])
        p.hi(box(0.26, 0.03, 0.062, DK).T(0, 0.0, 0).R(-a if nn[i, 1] > 0 else -a + PI, 0, 0).T(0.905, y[i] + nn[i, 1] * 0.012, z[i] + nn[i, 0] * 0.012), 0.006)
        p.hi(box(0.2, 0.03, 0.022, STL).R(-a if nn[i, 1] > 0 else -a + PI, 0, 0).T(0.905, y[i] + nn[i, 1] * 0.03, z[i] + nn[i, 0] * 0.03), 0.004)
    for zc, yc, r in ((1.42, 0.45, 0.25), (0.78, 0.31, 0.25), (0.1, 0.31, 0.25), (-0.75, 0.31, 0.25), (-1.42, 0.5, 0.25)):
        p.lathe([(r, -0.05), (r, 0.05), (r * 0.8, 0.055), (r * 0.7, 0.02), (r * 0.3, 0.02), (r * 0.25, 0.07), (0, 0.07)], DK, (0.93, yc, zc), (0, 0, -PI / 2), seg=12)
        for k in range(8): p.hi(box(0.012, r * 0.42, 0.03, STL).T(0, r * 0.27, 0).R(2 * PI * k / 8, 0, 0).T(0.958, yc, zc), 0.004)
    return p


# ── Small things ─────────────────────────────────────────────────────────────
def boot(rect):
    p = Part("boot", rect, ray=0.02)
    B = (0.13, 0.09, 0.065)
    sole = [(-0.13, 0), (-0.135, 0.035), (0.13, 0.035), (0.155, 0.02), (0.14, 0)]
    up = [(-0.13, 0.03), (-0.135, 0.12), (-0.12, 0.25), (0.0, 0.25), (0.02, 0.15), (0.09, 0.1), (0.15, 0.07), (0.15, 0.03)]
    p.lo(prism(up, 0.095, B)); p.hi(prism(up, 0.095, B), 0.03, 0.01); p.both(prism(sole, 0.105, RUB), 0.01)
    for k in range(5): p.hi(tube([(-0.03, 0.12 + 0.026 * k, 0.045 - 0.01 * k), (0.03, 0.13 + 0.026 * k, 0.04 - 0.01 * k)], 0.005, WOOD, seg=6))
    return p


def crate(rect):
    p = Part("crate", rect, ray=0.03)                                       # a rifle chest, 1.2 x 0.42 x 0.36
    p.lo(box(1.2, 0.36, 0.42, WOOD)); W = np.array(WOOD)
    for s in (-1, 1):
        for j in range(3): p.hi(box(1.2, 0.114, 0.025, tuple(W * (0.8 + 0.12 * j))).T(0, 0.004 + 0.12 * j, s * 0.1975), 0.006, 0.01)
        for x in (-0.45, 0.45): p.hi(box(0.08, 0.36, 0.02, tuple(W * 0.8)).T(x, 0, s * 0.214), 0.006); p.rivets([(x, y, s * 0.226) for y in (0.05, 0.18, 0.31)], (0, 0, s), 0.01)
        p.hi(box(0.025, 0.36, 0.42, tuple(W * 0.85)).T(s * 0.5875, 0, 0), 0.006); p.hi(tube([(s * 0.61, 0.24, -0.08), (s * 0.635, 0.2, 0), (s * 0.61, 0.24, 0.08)], 0.01, LEA, seg=8))
    for j in range(3): p.hi(box(1.2, 0.025, 0.134, tuple(W * (0.95 - 0.1 * j))).T(0, 0.335, -0.14 + 0.14 * j), 0.006, 0.01)
    p.hi(box(1.18, 0.33, 0.38, (0.03, 0.03, 0.03)).T(0, 0.01, 0), 0)
    return p


def wing(rect):
    p = Part("wing", rect, ray=0.04)                                       # 4.2 x 1.7 m, lying flat, the leading edge to +z
    pr = [(-0.85, 0.0), (-0.2, 0.09), (0.45, 0.13), (0.78, 0.07), (0.85, 0.0), (0.7, -0.045), (0.2, -0.06)]
    p.lo(prism(pr, 4.2, AL))
    q = np.array(pr + pr[:1]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    fine = [(np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])) for u in np.linspace(0, s[-1], 60)[:-1]]
    p.hi(prism(fine, 4.2, AL), 0, 0, True)
    for k in range(8):                                                    # ribs seen through the skin, with their rivets
        x = -2.0 + 4.0 * k / 7
        p.hi(prism([(z, y * 1.03 + (0.004 if y > 0 else -0.004)) for z, y in fine], 0.03, AL, x), 0, 0, True)
        p.rivets([(x + 0.03, 0.007 + np.interp(z, [-0.85, -0.2, 0.45, 0.78], [0, 0.09, 0.13, 0.07]), z) for z in np.arange(-0.75, 0.75, 0.06)], (0, 1, 0), 0.007, AL)
    for z, y in ((-0.35, 0.075), (0.4, 0.13)): p.hi(box(4.2, 0.008, 0.03, AL).T(0, y, z), 0.002)
    return p


def bath(rect):
    p = Part("bath", rect, ray=0.03)
    def shell(n, m, off, pr):
        v, f = [], []
        for (rr, y) in pr:
            for a in np.linspace(0, 2 * PI, n, endpoint=False):
                c, s = math.cos(a), math.sin(a)
                v.append((np.sign(c) * abs(c) ** 0.75 * rr * 0.36, y, np.sign(s) * abs(s) ** 0.6 * (0.45 + rr * 0.4)))
        for i in range(len(pr) - 1):
            for j in range(n):
                k = (j + 1) % n; a, b = i * n + j, i * n + k
                f += [(a, a + n, b + n), (a, b + n, b)]
        o = len(v); v.append((0, pr[-1][1], 0)); f += [((len(pr) - 1) * n + j, o, (len(pr) - 1) * n + (j + 1) % n) for j in range(n)]
        o = len(v); v.append((0, pr[0][1], 0)); f += [(j, (j + 1) % n, o) for j in range(n)]
        return Mesh(v, f, WHT)
    pr = [(0.6, 0.1), (0.9, 0.3), (0.96, 0.55), (1.06, 0.57), (1.04, 0.6), (0.92, 0.585), (0.82, 0.3), (0.55, 0.16)]
    p.lo(shell(16, 0, 0, pr)); p.hi(shell(72, 0, 0, pr), 0, 0, True)
    for x in (-0.2, 0.2):
        for z in (-0.5, 0.5): p.cyl(0.03, 0.05, 0.12, STL, (x, 0, z), seg=5)
    p.tube([(0.08, 0.5, 0.86), (0.08, 0.74, 0.84), (0.08, 0.76, 0.74)], 0.018, BRS); p.tube([(-0.08, 0.5, 0.86), (-0.08, 0.74, 0.84), (-0.08, 0.76, 0.74)], 0.018, BRS)
    return p


def basin(rect):
    p = Part("basin", rect, ray=0.03)
    p.lathe([(0.12, 0.6), (0.24, 0.72), (0.29, 0.86), (0.31, 0.88), (0.27, 0.89), (0.2, 0.76), (0, 0.72)], WHT, seg=12); p.box(0.62, 0.3, 0.05, WHT, (0, 0.8, -0.29), bevel=0.02); p.cyl(0.05, 0.05, 0.62, STL, (0, 0, 0), seg=6)
    for s in (-1, 1): p.tube([(s * 0.12, 0.88, -0.24), (s * 0.12, 0.97, -0.22), (s * 0.12, 0.96, -0.14)], 0.014, BRS)
    return p


def telegraph(rect):
    p = Part("telegraph", rect, ray=0.02)
    p.lathe([(0.19, 0), (0.17, 0.04), (0.08, 0.1), (0.055, 0.3), (0.055, 0.8), (0.09, 0.88), (0, 0.9)], BRS, seg=9)
    p.cyl(0.2, 0.2, 0.18, BRS, (0, 1.08, -0.09), (PI / 2, 0, 0), seg=14, bevel=0.02); p.hi(cyl(0.165, 0.165, 0.012, WHT, seg=48).R(PI / 2, 0, 0).T(0, 1.08, 0.088))
    for k in range(9):
        a = -2.2 + 4.4 * k / 8; p.hi(box(0.006, 0.05, 0.006, DK).T(0, 0.105, 0).R(0, 0, a).T(0, 1.08, 0.102), 0)
    p.tube([(0.22, 1.08, 0), (0.24, 1.2, 0), (0.25, 1.4, 0.02)], 0.014, BRS, seg=4); p.cyl(0.025, 0.02, 0.1, WOOD, (0.25, 1.38, 0.02), seg=5)
    return p


if __name__ == "__main__":
    import os  # noqa: E402
    SIZE = int(os.environ.get("ATLAS", 2048))
    R = lambda x, y, w, h: (x / 64, y / 64, w / 64, h / 64)
    PARTS = [lorry(R(0, 0, 40, 40)), carrier(R(40, 0, 24, 28)), moto(R(40, 28, 24, 24)), lorry_wheel(R(0, 40, 12, 12)), moto_wheel(R(12, 40, 10, 10)), wing(R(0, 52, 22, 12)),
             crate(R(22, 40, 9, 9)), boot(R(31, 40, 6, 6)), bath(R(22, 52, 12, 12)), basin(R(34, 54, 8, 10)), telegraph(R(42, 54, 8, 10)), steering(R(50, 54, 6, 6))]
    only = os.environ.get("ONLY")
    if only:
        PARTS = [p for p in PARTS if p.name in only.split(",")]
    OUT = Path(os.environ.get("OUT", Path(__file__).resolve().parent.parent.parent / "model_sources" / "baked" / "war_cargo"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    bake(PARTS, SIZE, OUT, rust=float(os.environ.get("RUST", 0.72)))
