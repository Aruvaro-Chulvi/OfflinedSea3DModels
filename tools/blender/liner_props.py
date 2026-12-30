"""
The fittings of an ocean liner of 1912, with their detail baked (Blender; author: Álvaro C. Chulvi, with AI
assistance; CC BY 4.0). Used by the RMS Titanic (model_sources/Q25173_wreck.py).

    blender -b --factory-startup --python tools/blender/liner_props.py      (ONLY=bed,door … OUT=… to bake them apart)
    -> model_sources/baked/liner.npz (light meshes), liner_n.png and liner_c.png (atlas; places in cargokit.LINER)

Deck: boiler front, electric cargo crane, winch, anchor, capstan, bitts, ventilation cowl, telemotor. Inside: brass bed,
washstand, panelled door, wall panel, carved column, ceiling lamp, leaded window, fireplace, chair, porthole, window.
Typical shapes and sizes of the period after photographs; not measured from the ship. Forward/out is +z, up is +y.
"""
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bakekit import Part, bake, box, cyl, lathe, tube, merge, Mesh  # noqa: E402
from war_cargo import prism, bath, basin, telegraph  # noqa: E402
from cargokit import LINER  # noqa: E402
import numpy as np  # noqa: E402

PI = math.pi
BLK, STL, WHT, CRM = (0.09, 0.09, 0.095), (0.34, 0.32, 0.3), (0.66, 0.64, 0.58), (0.6, 0.56, 0.47)
BRS, MAH, OAK, GLS, MAR = (0.62, 0.46, 0.18), (0.3, 0.14, 0.075), (0.42, 0.29, 0.16), (0.05, 0.07, 0.07), (0.6, 0.57, 0.53)
ring = lambda r, n, y=0.0: [(r * math.cos(2 * PI * k / n), y, r * math.sin(2 * PI * k / n)) for k in range(n + 1)]


def boiler(rect):
    """The front of a double-ended boiler, 4.8 m wide: three furnaces with their doors, the smoke-box doors over them. Centre at y = 0, front to +z."""
    p = Part("boiler", rect, ray=0.09); R = 2.4
    p.lo(cyl(R * 1.01, R * 1.01, 6.0, STL, seg=20).R(PI / 2, 0, 0).T(0, 0, -6.0)); p.hi(cyl(R, R, 6.0, STL, seg=96).R(PI / 2, 0, 0).T(0, 0, -6.0), 0.03, 0, True)
    for z in (-0.12, -2.0, -4.0, -5.88): p.hi(cyl(R + 0.025, R + 0.025, 0.16, STL, seg=96).R(PI / 2, 0, 0).T(0, 0, z - 0.08), 0.008, 0, True)
    for z in (-0.18, -0.06, -1.94, -2.06, -3.94, -4.06): p.rivets([((R + 0.025) * math.cos(a), (R + 0.025) * math.sin(a), z) for a in np.linspace(0, 2 * PI, 96)[:-1]], (0, 0.01, 1), 0.03, STL)
    p.rivets([(2.25 * math.cos(a), 2.25 * math.sin(a), 0.0) for a in np.linspace(0, 2 * PI, 80)[:-1]], (0, 0, 1), 0.03, STL)
    for x, y in ((-1.35, -0.75), (0, -1.3), (1.35, -0.75)):
        p.cyl(0.62, 0.62, 0.16, BLK, (x, y, 0), (PI / 2, 0, 0), seg=14, bevel=0.03)
        p.hi(cyl(0.52, 0.52, 0.02, (0.03, 0.03, 0.03), seg=48).R(PI / 2, 0, 0).T(x, y, 0.155)); p.hi(box(0.62, 0.42, 0.05, STL).T(x, y - 0.02, 0.17), 0.03, 0.02)
        for k in range(6): p.hi(box(0.05, 0.3, 0.03, BLK).T(x - 0.25 + 0.1 * k, y + 0.04, 0.2), 0.008)
        for s in (-1, 1): p.hi(cyl(0.03, 0.03, 0.5, STL, seg=12).T(x + s * 0.34, y - 0.06, 0.19))
        p.hi(box(0.7, 0.2, 0.06, BLK).T(x, y - 0.42, 0.16), 0.02); p.hi(tube([(x - 0.12, y + 0.1, 0.22), (x, y + 0.1, 0.27), (x + 0.12, y + 0.1, 0.22)], 0.018, STL))
        p.rivets([(x + 0.57 * math.cos(a), y + 0.57 * math.sin(a), 0.16) for a in np.linspace(0, 2 * PI, 25)[:-1]], (0, 0, 1), 0.02, STL)
    for x in (-1.25, 0, 1.25):                                               # smoke-box doors
        p.box(1.12, 1.15, 0.12, BLK, (x, 0.35 if x else 0.2, 0.05), bevel=0.04, dent=0.03)
        for y in (0.6, 0.95, 1.25): p.hi(box(1.0, 0.05, 0.04, STL).T(x, y, 0.12), 0.01)
        for s in (-1, 1): p.hi(cyl(0.035, 0.035, 0.1, STL, seg=12).T(x + s * 0.52, 0.55, 0.13)); p.hi(cyl(0.035, 0.035, 0.1, STL, seg=12).T(x + s * 0.52, 1.1, 0.13))
    p.tube([(-0.5, 1.75, 0.02), (-0.5, 1.8, 0.3), (-0.5, 2.6, 0.32)], 0.09, STL, seg=6); p.tube([(0.6, 1.7, 0.02), (0.6, 1.75, 0.22), (1.5, 1.6, 0.24)], 0.06, STL, seg=5)
    p.cyl(0.16, 0.16, 0.08, BRS, (0.1, 1.95, 0.02), (PI / 2, 0, 0), seg=10)
    return p


def crane(rect):
    """Electric cargo crane, without its jib: pedestal, turning platform, motor housing, drum and wheels. 2.6 m high."""
    p = Part("crane", rect, ray=0.05)
    p.lathe([(0.95, 0), (0.95, 0.08), (0.72, 0.14), (0.66, 1.0), (0.86, 1.08), (0.9, 1.22), (0, 1.22)], CRM, seg=14, fine=[(0.95, 0), (0.95, 0.07), (0.78, 0.09), (0.7, 0.16), (0.66, 0.9), (0.72, 0.98), (0.88, 1.03), (0.92, 1.1), (0.9, 1.2), (0, 1.22)])
    p.rivets([(0.87 * math.cos(a), 0.08, 0.87 * math.sin(a)) for a in np.linspace(0, 2 * PI, 17)[:-1]], (0, 1, 0), 0.035, STL)
    for k in range(40): a = 2 * PI * k / 40; p.hi(box(0.05, 0.1, 0.06, STL).T(0, 1.06, 0.92).R(0, a, 0), 0.008)
    for s in (-1, 1):                                                        # cheeks
        p.both(prism([(-0.95, 1.22), (0.85, 1.22), (0.95, 1.6), (0.35, 2.55), (-0.1, 2.6), (-0.95, 1.75)], 0.05, CRM, s * 0.5), 0.012, 0.03)
        p.rivets([(s * 0.53, 1.3, z) for z in np.arange(-0.85, 0.85, 0.12)], (s, 0, 0), 0.016, STL); p.rivets([(s * 0.53, y, -0.88 + (y - 1.3) * 0.02) for y in np.arange(1.38, 1.74, 0.1)], (s, 0, 0), 0.016, STL)
    p.cyl(0.24, 0.24, 1.0, STL, (0.5, 1.75, 0.35), (0, 0, PI / 2), seg=10)
    for x in np.arange(-0.44, 0.46, 0.055): p.hi(tube(ring(0.25, 40), 0.02, (0.2, 0.16, 0.12)).R(0, 0, PI / 2).T(x, 1.75, 0.35), 0, 0, True)
    p.cyl(0.42, 0.42, 0.1, STL, (0.66, 1.75, 0.35), (0, 0, PI / 2), seg=14); p.hi(cyl(0.33, 0.33, 0.02, BLK, seg=48).R(0, 0, PI / 2).T(0.665, 1.75, 0.35))
    for k in range(6): a = PI * k / 3; p.hi(box(0.03, 0.3, 0.07, STL).T(0, 0.02, 0).R(a, 0, 0).T(0.66, 1.75, 0.35), 0.008)
    for k in range(48): p.hi(box(0.1, 0.035, 0.03, STL).T(0, 0.41, 0).R(2 * PI * k / 48, 0, 0).T(0.61, 1.75, 0.35), 0.004)
    p.box(0.86, 0.55, 0.75, CRM, (0, 1.24, -0.5), bevel=0.06, dent=0.02); p.hi(cyl(0.26, 0.26, 0.9, STL, seg=40).R(0, 0, PI / 2).T(0.45, 1.85, -0.5), 0.02, 0, True); p.lo(cyl(0.27, 0.27, 0.9, STL, seg=9).R(0, 0, PI / 2).T(0.45, 1.85, -0.5))
    p.tube([(-0.72, 1.22, -0.2), (-0.72, 1.95, -0.2)], 0.035, STL); p.cyl(0.2, 0.2, 0.03, BRS, (-0.72, 1.95, -0.2), seg=9)
    p.cyl(0.2, 0.2, 1.1, STL, (0.55, 2.42, 0.12), (0, 0, PI / 2), seg=9)
    return p


def winch(rect):
    """Steam winch, 2.6 m wide: bed, two cylinders, barrel, gear wheels, warping ends."""
    p = Part("winch", rect, ray=0.05)
    for z in (-0.6, 0.6): p.box(2.0, 0.16, 0.16, BLK, (0, 0, z), bevel=0.015)
    for s in (-1, 1):
        p.both(prism([(-0.7, 0.16), (0.7, 0.16), (0.42, 0.75), (0.25, 1.0), (-0.1, 1.0), (-0.5, 0.6)], 0.08, STL, s * 0.75), 0.015)
        p.hi(prism([(-0.4, 0.3), (0.4, 0.3), (0.2, 0.65), (-0.2, 0.6)], 0.1, BLK, s * 0.75), 0.02)
        p.cyl(0.19, 0.19, 0.55, STL, (s * 0.98, 0.42, -0.75), (PI / 2 - 0.25, 0, 0), seg=10, bevel=0.02); p.hi(cyl(0.23, 0.23, 0.05, STL, seg=40).R(PI / 2 - 0.25, 0, 0).T(s * 0.98, 0.42, -0.75), 0.01)
        p.tube([(s * 0.98, 0.55, -0.2), (s * 0.98, 0.72, 0.3)], 0.04, STL, seg=5)
        p.lathe([(0.12, 0), (0.27, 0.03), (0.19, 0.2), (0.27, 0.4), (0.12, 0.43), (0, 0.43)], STL, (s * 1.08 - (0.43 if s < 0 else 0), 0.86, 0.1), (0, 0, -PI / 2), seg=10)
    p.cyl(0.26, 0.26, 1.42, STL, (0.71, 0.62, 0.2), (0, 0, PI / 2), seg=12)
    for x in np.arange(-0.62, 0.64, 0.045): p.hi(tube(ring(0.265, 40), 0.018, (0.22, 0.17, 0.11)).R(0, 0, PI / 2 + 0.01).T(x, 0.62, 0.2), 0, 0, True)
    p.cyl(0.52, 0.52, 0.08, STL, (0.66, 0.62, 0.2), (0, 0, PI / 2), seg=16); p.hi(cyl(0.42, 0.42, 0.02, BLK, seg=48).R(0, 0, PI / 2).T(0.67, 0.62, 0.2))
    for k in range(56): p.hi(box(0.08, 0.04, 0.03, STL).T(0, 0.51, 0).R(2 * PI * k / 56, 0, 0).T(0.62, 0.62, 0.2), 0.004)
    for k in range(6): p.hi(box(0.03, 0.42, 0.08, STL).R(PI * k / 3, 0, 0).T(0.665, 0.62, 0.2), 0.01)
    p.cyl(0.07, 0.07, 2.3, STL, (1.15, 0.86, 0.1), (0, 0, PI / 2), seg=6)
    p.tube([(-0.4, 0.16, 0.62), (-0.4, 0.75, 0.75)], 0.022, STL, seg=4); p.tube([(0.1, 0.16, 0.62), (0.1, 0.72, 0.78)], 0.022, STL, seg=4)
    return p


def anchor(rect):
    """Hall's side anchor: shank 3.2 m, head with two flukes; hanging, the head down. Flat against x = 0, out to +x."""
    p = Part("anchor", rect, ray=0.05)
    p.both(prism([(-0.22, 0.5), (0.22, 0.5), (0.16, 3.2), (-0.16, 3.2)], 0.3, BLK), 0.04, 0.02)
    p.box(0.55, 0.62, 2.1, BLK, (0, 0.2, 0), bevel=0.08, dent=0.03)
    for s in (-1, 1): p.both(prism([(s * 0.55, 0.3), (s * 1.05, 0.25), (s * 1.12, 0.9), (s * 0.85, 2.0), (s * 0.62, 1.1)], 0.22, BLK, 0.1), 0.03, 0.03)
    p.tube([(0, 3.05, -0.2), (0, 3.45, -0.2), (0, 3.62, 0), (0, 3.45, 0.2), (0, 3.05, 0.2)], 0.075, STL, seg=5)
    return p


def capstan(rect):
    p = Part("capstan", rect, ray=0.04)
    p.lathe([(0.85, 0), (0.85, 0.1), (0.62, 0.18), (0.42, 0.45), (0.42, 0.7), (0.6, 0.98), (0.64, 1.08), (0.6, 1.2), (0.3, 1.26), (0, 1.27)], STL, seg=16,
            fine=[(0.85, 0), (0.85, 0.08), (0.8, 0.12), (0.64, 0.15), (0.52, 0.26), (0.43, 0.42), (0.41, 0.58), (0.45, 0.78), (0.56, 0.95), (0.64, 1.0), (0.65, 1.08), (0.62, 1.17), (0.5, 1.22), (0.32, 1.25), (0, 1.27)])
    for k in range(8): a = 2 * PI * k / 8; p.hi(prism([(0.42, 0.2), (0.62, 0.16), (0.49, 0.45), (0.49, 0.72), (0.62, 0.96), (0.42, 0.96)], 0.07, STL).R(0, a, 0), 0.02)
    p.hi(cyl(0.44, 0.44, 0.03, BRS, seg=64).T(0, 1.24, 0), 0.01); p.rivets([(0.75 * math.cos(a), 0.09, 0.75 * math.sin(a)) for a in np.linspace(0, 2 * PI, 17)[:-1]], (0, 1, 0), 0.03, STL)
    for k in range(8): a = 2 * PI * (k + 0.5) / 8; p.hi(box(0.1, 0.09, 0.06, (0.03, 0.03, 0.03)).T(0, 1.05, 0.63).R(0, a, 0))
    return p


def bitts(rect):
    p = Part("bitts", rect, ray=0.04)
    p.box(0.75, 0.12, 2.1, BLK, bevel=0.03)
    for s in (-1, 1): p.lathe([(0.24, 0.1), (0.22, 0.65), (0.29, 0.7), (0.29, 0.8), (0.1, 0.86), (0, 0.86)], BLK, (0, 0, s * 0.6), seg=11)
    p.rivets([(x, 0.12, z) for x in (-0.3, 0.3) for z in np.arange(-0.95, 1, 0.19)], (0, 1, 0), 0.025, STL)
    return p


def cowl(rect):
    """Ventilation cowl, 2.6 m high, the mouth to +z."""
    p = Part("cowl", rect, ray=0.13)
    for lo_, n, m in ((True, 10, 5), (False, 40, 24)):
        P = [(0, 0.0, 0), (0, 0.8, 0), (0, 1.5, 0)] + [(0, 1.5 + 0.62 * math.sin(a), 0.62 * (1 - math.cos(a))) for a in np.linspace(0, PI / 2, m)[1:]]
        rad = [0.42, 0.42, 0.44] + list(np.linspace(0.46, 0.74, m - 1))
        v, f = [], []
        for k, (q, r) in enumerate(zip(P, rad)):
            t = 0 if k < 3 else PI / 2 * (k - 2) / (m - 1)
            for j in range(n):
                a = 2 * PI * j / n; v.append((r * math.cos(a), q[1] - r * math.sin(a) * math.sin(t) * 1.0, q[2] + r * math.sin(a) * math.cos(t)))
        for k in range(len(P) - 1):
            for j in range(n):
                a, b = k * n + j, k * n + (j + 1) % n; f += [(a, a + n, b + n), (a, b + n, b)]
        s = Mesh(v, f, CRM); c = v[-n:]; o = len(v); inner = Mesh(np.array(c) * 0.93 + np.array([0, np.mean([q[1] for q in c]) * 0.07, P[-1][2] * 0.07 - 0.25]), [(j, (j + 1) % n, k) for j in range(n) for k in [(j + 2) % n]], BLK)
        disc = Mesh(np.vstack([np.array(c) * [0.94, 1, 1] - [0, 0, 0.2], [np.mean(np.array(c), 0) - [0, 0, 0.3]]]), [(j, n, (j + 1) % n) for j in range(n)] + [((j + 1) % n, n, j) for j in range(n)], (0.03, 0.03, 0.03))
        (p.lo if lo_ else lambda x: p.hi(x, 0, 0, True))(s); (p.lo if lo_ else lambda x: p.hi(x))(disc)
    p.hi(tube(ring(0.75, 64), 0.03, CRM).R(PI / 2, 0, 0).T(0, 2.12, 0.62), 0, 0, True); p.hi(cyl(0.56, 0.56, 0.05, CRM, seg=48), 0.01); p.rivets([(0.5 * math.cos(a), 0.05, 0.5 * math.sin(a)) for a in np.linspace(0, 2 * PI, 17)[:-1]], (0, 1, 0), 0.02)
    p.hi(tube(ring(0.43, 48), 0.02, CRM).T(0, 1.3, 0), 0, 0, True); p.hi(tube([(0.45, 0.9, 0), (0.55, 0.95, 0), (0.55, 1.1, 0), (0.45, 1.15, 0)], 0.016, STL))
    return p


def telemotor(rect):
    """The steering telemotor of the bridge, bronze, 1.3 m."""
    p = Part("telemotor", rect, ray=0.03); B = (0.42, 0.3, 0.14)
    p.lathe([(0.34, 0), (0.34, 0.06), (0.24, 0.12), (0.17, 0.4), (0.17, 0.75), (0.23, 0.82), (0, 0.84)], B, seg=12, fine=[(0.34, 0), (0.34, 0.05), (0.29, 0.07), (0.25, 0.12), (0.2, 0.2), (0.17, 0.4), (0.165, 0.7), (0.2, 0.75), (0.235, 0.8), (0.2, 0.84), (0, 0.84)])
    p.cyl(0.2, 0.2, 0.36, B, (0, 1.02, -0.16), (PI / 2, 0, 0), seg=12, bevel=0.03); p.hi(cyl(0.24, 0.24, 0.04, B, seg=48).R(PI / 2, 0, 0).T(0, 1.02, 0.12), 0.01)
    p.cyl(0.05, 0.05, 0.34, B, (0, 1.02, 0.14), (PI / 2, 0, 0), seg=7)
    for s in (-1, 1): p.cyl(0.055, 0.055, 0.6, B, (s * 0.23, 0.12, -0.02), seg=7); p.hi(cyl(0.08, 0.08, 0.05, B, seg=24).T(s * 0.23, 0.68, -0.02), 0.01)
    p.rivets([(0.29 * math.cos(a), 0.06, 0.29 * math.sin(a)) for a in np.linspace(0, 2 * PI, 9)[:-1]], (0, 1, 0), 0.025, B)
    return p


def bed(rect):
    """Brass bed, 1.05 x 2.0 m: head to -z. The mattress has gone: the wire base sags."""
    p = Part("bed", rect, half=True, ray=0.03)
    for z, h in ((-0.98, 1.3), (0.98, 0.9)):
        p.tube([(0.5, 0, z), (0.5, h, z)], 0.026, BRS, seg=6); p.hi(lathe([(0, 0.1), (0.035, 0.08), (0.045, 0.045), (0.03, 0.01), (0.034, 0)], BRS, seg=24).T(0.5, h, z), 0, 0, True); p.lo(lathe([(0, 0.1), (0.045, 0.045), (0.03, 0)], BRS, seg=6).T(0.5, h, z))
        p.tube([(-0.5, h - 0.05, z), (0.5, h - 0.05, z)], 0.02, BRS, seg=5); p.tube([(-0.5, 0.45, z), (0.5, 0.45, z)], 0.017, BRS, seg=5)
        for x in (0.125, 0.25, 0.375): p.tube([(x, 0.45, z), (x, h - 0.05, z)], 0.01, BRS, seg=4); p.hi(lathe([(0.01, -0.04), (0.024, 0), (0.01, 0.04)], BRS, seg=16).T(x, h * 0.72, z), 0, 0, True)
        p.tube([(0, 0.45, z), (0, h - 0.05, z)], 0.01, BRS, seg=4)
    p.box(0.035, 0.09, 1.94, STL, (0.49, 0.3, 0), bevel=0.006)
    n = 5; X, Z = np.meshgrid(np.linspace(-0.48, 0.48, n), np.linspace(-0.96, 0.96, n)); Y = 0.36 - 0.13 * (1 - (X / 0.48) ** 2) * (1 - (Z / 0.96) ** 2)
    f = [t for i in range(n - 1) for j in range(n - 1) for a in [i * n + j] for t in ((a, a + n, a + 1), (a + 1, a + n, a + n + 1))]
    p.lo(Mesh(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1), f, (0.3, 0.24, 0.17))); p.hi(Mesh(np.stack([X.ravel(), Y.ravel() - 0.012, Z.ravel()], 1), f, (0.2, 0.15, 0.1)), 0, 0, True)
    for u in np.arange(-0.46, 0.47, 0.04): z = np.linspace(-0.96, 0.96, 14); p.hi(tube([(u, 0.36 - 0.13 * (1 - (u / 0.48) ** 2) * (1 - (q / 0.96) ** 2), q) for q in z], 0.009, STL))
    for u in np.arange(-0.94, 0.95, 0.06): x = np.linspace(-0.48, 0.48, 9); p.hi(tube([(q, 0.362 - 0.13 * (1 - (q / 0.48) ** 2) * (1 - (u / 0.96) ** 2), u) for q in x], 0.008, STL))
    return p


def moulding(p, x0, x1, y0, y1, z, c, w=0.03, d=0.02):
    """A raised frame on a flat board."""
    for a, b, cx, cy in ((x1 - x0, w, (x0 + x1) / 2, y0), (x1 - x0, w, (x0 + x1) / 2, y1 - w)): p.hi(box(a, b, d, c).T(cx, cy, z), 0.008)
    for x in (x0 + w / 2, x1 - w / 2): p.hi(box(w, y1 - y0, d, c).T(x, y0, z), 0.008)


def washstand(rect):
    """Mahogany washstand with a folding porcelain basin, marble top and mirror; 0.62 m wide, back to -z."""
    p = Part("washstand", rect, ray=0.03)
    p.box(0.62, 0.8, 0.42, MAH, (0, 0, 0), bevel=0.01); p.box(0.68, 0.035, 0.46, MAR, (0, 0.8, 0.01), bevel=0.008)
    for s in (-1, 1): moulding(p, s * 0.15 - 0.13, s * 0.15 + 0.13, 0.08, 0.7, 0.21, MAH); p.hi(lathe([(0, 0.03), (0.016, 0.02), (0.008, 0)], BRS, seg=16).R(PI / 2, 0, 0).T(s * 0.03, 0.42, 0.21), 0, 0, True)
    p.lathe([(0.22, 0.02), (0.2, 0.03), (0.0, 0.03)], WHT, (0, 0.82, 0.03), seg=12, fine=[(0.23, 0.0), (0.225, 0.03), (0.2, 0.03), (0.17, 0.01), (0.1, -0.0), (0, -0.0)]); p.hi(cyl(0.03, 0.03, 0.01, BRS, seg=16).T(0, 0.835, 0.03))
    for s in (-1, 1): p.tube([(s * 0.1, 0.83, -0.17), (s * 0.1, 0.95, -0.17), (s * 0.08, 0.95, -0.07)], 0.013, BRS, seg=4)
    p.box(0.6, 0.85, 0.06, MAH, (0, 0.95, -0.19), bevel=0.01); p.hi(box(0.46, 0.6, 0.012, (0.16, 0.18, 0.18)).T(0, 1.05, -0.158)); moulding(p, -0.25, 0.25, 1.02, 1.68, -0.155, MAH)
    p.box(0.56, 0.02, 0.11, MAH, (0, 0.98, -0.12))
    return p


def door(rect):
    """Panelled cabin door, 0.86 x 2.05 m, with an ornate bronze ventilation grille; hinge at x = 0, along +x."""
    p = Part("door", rect, ray=0.025)
    p.lo(box(0.86, 2.05, 0.05, MAH).T(0.43, 0, 0)); p.hi(box(0.86, 2.05, 0.036, MAH).T(0.43, 0, 0), 0.006)
    for s in (-1, 1):
        for x in (0.05, 0.43, 0.81): p.hi(box(0.1, 2.05, 0.014, MAH).T(x, 0, s * 0.022), 0.005)
        for y, h in ((0, 0.2), (0.82, 0.14), (1.55, 0.1), (1.93, 0.12)): p.hi(box(0.86, h, 0.014, MAH).T(0.43, y, s * 0.022), 0.005)
        for x0, x1 in ((0.1, 0.38), (0.48, 0.76)):
            for y0, y1 in ((0.2, 0.82), (0.96, 1.55)): moulding(p, x0 + 0.02, x1 - 0.02, y0 + 0.02, y1 - 0.02, s * 0.022, MAH, 0.025, 0.02); p.hi(box(x1 - x0 - 0.14, y1 - y0 - 0.14, 0.012, MAH).T((x0 + x1) / 2, y0 + 0.07, s * 0.02), 0.01)
        p.hi(box(0.62, 0.26, 0.01, (0.06, 0.05, 0.04)).T(0.43, 1.66, s * 0.022))
        for k in range(7): p.hi(tube([(0.17 + 0.085 * k + 0.035 * math.cos(a), 1.79 + 0.1 * math.sin(a), s * 0.03) for a in np.linspace(0, 2 * PI, 17)], 0.008, BRS), 0, 0, True)
        p.hi(box(0.05, 0.22, 0.01, BRS).T(0.8, 0.95, s * 0.032), 0.004); p.hi(lathe([(0.012, 0), (0.012, 0.04), (0.03, 0.055), (0.028, 0.08), (0, 0.09)], BRS, seg=24).R(s * PI / 2, 0, 0).T(0.8, 1.08, s * 0.03), 0, 0, True)
        p.lo(lathe([(0.02, 0), (0.03, 0.06), (0, 0.09)], BRS, seg=6).R(s * PI / 2, 0, 0).T(0.8, 1.08, s * 0.025))
    return p


def panel(rect):
    """A stretch of carved wall panelling, 1.2 x 2.35 m, facing +z."""
    p = Part("panel", rect, ray=0.04)
    p.lo(box(1.2, 2.35, 0.06, OAK)); p.hi(box(1.2, 2.35, 0.04, OAK).T(0, 0, -0.01), 0.004)
    p.box(1.2, 0.2, 0.09, OAK, (0, 0, 0.01), bevel=0.012); p.box(1.22, 0.1, 0.13, OAK, (0, 2.25, 0.03), bevel=0.02); p.hi(box(1.2, 0.05, 0.05, OAK).T(0, 0.86, 0.025), 0.012)
    for x in np.arange(-0.57, 0.6, 0.06): p.hi(box(0.035, 0.05, 0.03, OAK).T(x, 2.18, 0.03), 0.004)
    for x in (-0.56, 0.56): p.hi(box(0.08, 2.0, 0.03, OAK).T(x, 0.2, 0.02), 0.008)
    moulding(p, -0.46, 0.46, 0.28, 0.8, 0.015, OAK, 0.045, 0.035); p.hi(box(0.68, 0.32, 0.02, OAK).T(0, 0.38, 0.012), 0.015)
    moulding(p, -0.46, 0.46, 0.98, 2.1, 0.015, OAK, 0.05, 0.04); moulding(p, -0.36, 0.36, 1.08, 2.0, 0.012, OAK, 0.018, 0.02)
    a = np.linspace(0, 2 * PI, 40); p.hi(tube([(0.2 * math.cos(t), 1.54 + 0.27 * math.sin(t), 0.02) for t in a], 0.018, OAK), 0, 0, True)
    for s in (-1, 1):                                                        # carved garlands
        for y0, q in ((1.95, -1), (1.13, 1)):
            t = np.linspace(0, 1, 18); p.hi(tube([(s * (0.04 + 0.26 * u), y0 + q * 0.09 * math.sin(u * PI * 1.5), 0.02) for u in t], 0.014, OAK), 0, 0, True)
            for u in (0.25, 0.5, 0.75, 1.0): p.hi(lathe([(0, 0.035), (0.03, 0.02), (0.035, 0)], OAK, seg=14).R(PI / 2, 0, 0).T(s * (0.04 + 0.26 * u), y0 + q * 0.09 * math.sin(u * PI * 1.5), 0.01), 0, 0, True)
    p.hi(lathe([(0, 0.05), (0.05, 0.04), (0.08, 0.015), (0.1, 0)], OAK, seg=24).R(PI / 2, 0, 0).T(0, 1.54, 0.01), 0, 0, True)
    return p


def column(rect):
    """A column of the reception room, 2.45 m: square shaft cased in white carved wood, base and capital."""
    p = Part("column", rect, ray=0.04)
    p.lo(box(0.34, 2.45, 0.34, WHT)); p.hi(box(0.33, 2.45, 0.33, WHT), 0.02)
    p.box(0.46, 0.22, 0.46, WHT, bevel=0.02); p.hi(box(0.4, 0.08, 0.4, WHT).T(0, 0.22, 0), 0.025); p.box(0.5, 0.1, 0.5, WHT, (0, 2.35, 0), bevel=0.02); p.box(0.42, 0.2, 0.42, WHT, (0, 2.13, 0), bevel=0.05)
    for k in range(4):
        q = Part("q", rect); moulding(q, -0.12, 0.12, 0.4, 1.95, 0.165, WHT, 0.025, 0.02)
        for x in (-0.05, 0.0, 0.05): q.hi(box(0.018, 1.3, 0.016, WHT).T(x, 0.5, 0.165), 0.006)
        for x in (-0.12, 0, 0.12): q.hi(tube([(x + 0.04 * math.cos(a) * a / 7, 2.24 + 0.045 * math.sin(a) * a / 7, 0.215) for a in np.linspace(0.5, 7, 26)], 0.012, WHT), 0, 0, True)
        for m, b, d, s in q.H: p.hi(m.R(0, PI / 2 * k, 0), b, d, s)
    return p


def lamp(rect):
    """A ceiling light: gilt ring and a bowl of cut-glass beads, hanging from y = 0, 0.6 m wide."""
    p = Part("lamp", rect, ray=0.03); G = (0.5, 0.5, 0.46)
    p.lathe([(0, -0.34), (0.16, -0.3), (0.28, -0.17), (0.3, -0.06)], G, seg=12, fine=[(0, -0.33), (0.1, -0.32), (0.18, -0.27), (0.26, -0.17), (0.29, -0.06)]); p.lathe([(0.32, -0.09), (0.34, -0.03), (0.22, 0.0), (0, 0)], BRS, seg=12)
    for k in range(7):
        t = k / 7; r = 0.29 * math.cos(t * 1.35) + 0.01; y = -0.07 - 0.25 * math.sin(t * 1.35); n = max(6, int(r * 95))
        for j in range(n): a = 2 * PI * (j + 0.5 * (k % 2)) / n; p.hi(lathe([(0, 0.02), (0.017, 0), (0, -0.02)], (0.62, 0.62, 0.57), seg=6).T(r * math.cos(a), y, r * math.sin(a)))
    p.hi(tube(ring(0.33, 48), 0.02, BRS).T(0, -0.06, 0), 0, 0, True)
    return p


def leaded(rect):
    """A leaded-glass window of the reception room, 1.2 x 1.9 m, some panes gone dark; facing +z."""
    p = Part("leaded", rect, ray=0.03)
    p.lo(box(1.2, 1.9, 0.06, STL)); p.hi(box(1.2, 1.9, 0.02, GLS).T(0, 0, -0.012))
    moulding(p, -0.6, 0.6, 0, 1.9, 0.0, BRS, 0.07, 0.05); p.hi(box(0.045, 1.9, 0.04, BRS), 0.008); p.hi(box(1.2, 0.05, 0.04, BRS).T(0, 1.3, 0), 0.008)
    for s in (-1, 1):
        for x in (0.16, 0.28, 0.4): p.hi(box(0.012, 1.3, 0.016, STL).T(s * x, 0.02, 0.004))
        for y in np.arange(0.15, 1.3, 0.165): p.hi(box(0.52, 0.012, 0.016, STL).T(s * 0.29, y, 0.004))
        for rr in (0.1, 0.18, 0.25): p.hi(tube([(s * 0.29 + rr * math.cos(a), 1.36 + rr * 1.8 * math.sin(a), 0.006) for a in np.linspace(0, PI, 24)], 0.009, STL))
        r = np.random.default_rng(7 + s)
        for x in np.arange(0.1, 0.5, 0.12):
            for y in np.arange(0.07, 1.2, 0.165):
                if r.random() < 0.6: p.hi(box(0.108, 0.15, 0.004, [(0.32, 0.34, 0.3), (0.42, 0.38, 0.24), (0.24, 0.3, 0.3)][r.integers(3)]).T(s * (x), y + 0.085, 0.001))
    return p


def fireplace(rect):
    """Marble and wood mantelpiece with a gilt clock and a mirror over it; 1.5 x 2.2 m, back to -z."""
    p = Part("fireplace", rect, ray=0.04)
    p.box(1.5, 1.05, 0.22, MAR, (0, 0, 0), bevel=0.012); p.box(1.7, 0.07, 0.36, MAR, (0, 1.05, 0.05), bevel=0.02); p.hi(box(0.78, 0.74, 0.02, (0.03, 0.03, 0.03)).T(0, 0.06, 0.112)); moulding(p, -0.45, 0.45, 0.02, 0.86, 0.115, BRS, 0.05, 0.03)
    for k in range(7): p.hi(cyl(0.012, 0.012, 0.3, BRS, seg=12).T(-0.3 + 0.1 * k, 0.1, 0.13))
    for s in (-1, 1): p.box(0.17, 0.98, 0.07, MAR, (s * 0.62, 0.05, 0.13), bevel=0.02); p.hi(tube([(s * 0.62 + 0.045 * math.cos(a) * a / 8, 0.9 + 0.05 * math.sin(a) * a / 8, 0.17) for a in np.linspace(0.5, 8, 30)], 0.012, MAR), 0, 0, True)
    p.box(1.5, 1.1, 0.08, OAK, (0, 1.12, -0.07), bevel=0.01); p.hi(box(1.0, 0.8, 0.01, (0.15, 0.17, 0.17)).T(0, 1.26, -0.028)); moulding(p, -0.55, 0.55, 1.22, 2.1, -0.025, BRS, 0.05, 0.04)
    p.lathe([(0.12, 0), (0.12, 0.04), (0.07, 0.07), (0.1, 0.16), (0.1, 0.24), (0.05, 0.33), (0, 0.37)], BRS, (0, 1.12, 0.08), seg=8); p.hi(cyl(0.075, 0.075, 0.02, WHT, seg=32).R(PI / 2, 0, 0).T(0, 1.32, 0.175))
    return p


def chair(rect):
    """The iron and wood frame of a dining chair, 0.95 m."""
    p = Part("chair", rect, half=True, ray=0.02)
    p.box(0.44, 0.05, 0.44, OAK, (0, 0.43, 0), bevel=0.012); p.box(0.045, 0.43, 0.045, OAK, (0.19, 0, 0.18), bevel=0.01); p.box(0.045, 0.95, 0.045, OAK, (0.19, 0, -0.2), (-0.06, 0, 0), bevel=0.01)
    p.box(0.42, 0.09, 0.03, OAK, (0, 0.84, -0.25), bevel=0.012); p.box(0.42, 0.04, 0.03, OAK, (0, 0.58, -0.235)); p.box(0.13, 0.28, 0.02, OAK, (0, 0.6, -0.24)); p.box(0.03, 0.03, 0.36, OAK, (0.19, 0.18, -0.01))
    return p


def porthole(rect):
    """0.46 m, bronze rim with its bolts and dark glass; facing +z."""
    p = Part("porthole", rect, ray=0.03)
    p.lo(lathe([(0.27, -0.02), (0.25, 0.035), (0, 0.02)], BRS, seg=10).R(PI / 2, 0, 0))
    p.hi(lathe([(0.27, -0.02), (0.265, 0.02), (0.24, 0.035), (0.2, 0.035), (0.185, 0.01), (0, 0.006)], BRS, seg=48).R(PI / 2, 0, 0), 0, 0, True); p.hi(cyl(0.186, 0.186, 0.004, (0.035, 0.05, 0.05), seg=40).R(PI / 2, 0, 0).T(0, 0, 0.009))
    p.rivets([(0.225 * math.cos(a), 0.225 * math.sin(a), 0.035) for a in np.linspace(0, 2 * PI, 9)[:-1]], (0, 0, 1), 0.016, BRS)
    return p


def window(rect):
    """A sash window of the superstructure, 0.8 x 1.1 m, facing +z."""
    p = Part("window", rect, ray=0.03)
    p.lo(box(0.8, 1.1, 0.07, BRS)); p.hi(box(0.8, 1.1, 0.02, (0.035, 0.05, 0.05))); moulding(p, -0.4, 0.4, 0, 1.1, 0.015, WHT, 0.07, 0.05); p.hi(box(0.7, 0.05, 0.04, BRS).T(0, 0.62, 0.01), 0.008); moulding(p, -0.33, 0.33, 0.06, 1.04, 0.012, BRS, 0.022, 0.03)
    return p


def renamed(f, n):
    def g(rect):
        p = f(rect); p.name = n; return p
    return g


SHAPES = dict(boiler=boiler, crane=crane, winch=winch, anchor=anchor, capstan=capstan, bitts=bitts, cowl=cowl, telemotor=telemotor, bed=bed, washstand=washstand, door=door, panel=panel, column=column, lamp=lamp,
              leaded=leaded, fireplace=fireplace, chair=chair, porthole=porthole, window=window, liner_bath=renamed(bath, "liner_bath"), liner_basin=renamed(basin, "liner_basin"), liner_telegraph=renamed(telegraph, "liner_telegraph"))

if __name__ == "__main__":
    only = [n for n in os.environ.get("ONLY", "").split(",") if n] or list(SHAPES)
    out = Path(os.environ.get("OUT", Path(__file__).resolve().parent.parent.parent / "model_sources" / "baked" / "liner"))
    out.parent.mkdir(parents=True, exist_ok=True)
    bake([SHAPES[n](LINER[n]) for n in only], int(os.environ.get("ATLAS", 2048)), out, rust=float(os.environ.get("RUST", 0.5)))
