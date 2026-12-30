"""
The cargo and fittings of the SS Umbria, with their detail baked (Blender; author: Álvaro C. Chulvi, with AI
assistance; CC BY 4.0). Used by model_sources/Q2478173_wreck.py.

    blender -b --factory-startup --python tools/blender/umbria_props.py      (ONLY=bomb,fiat … OUT=… to bake them apart)
    -> model_sources/baked/umbria.npz (light meshes), umbria_n.png and umbria_c.png (atlas; places in cargokit.UMBRIA)

An aircraft bomb with its box tail (1.3 m), a Fiat 1100 'Lunga' saloon (4.5 m) and its wheel, a sack of cement set hard,
a case of wine, a cable drum, a tyre; the bread oven and the range of the galley. Typical shapes of the time after
photographs, not measured on the wreck. The ship's own fittings are the liner's (liner_props.py). Forward/out is +z.
"""
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bakekit import Part, bake, box, cyl, lathe, tube, merge, Mesh  # noqa: E402
from war_cargo import prism, arc_plate  # noqa: E402
import liner_props as LP  # noqa: E402
from cargokit import UMBRIA  # noqa: E402
import numpy as np  # noqa: E402

PI = math.pi
BLK, STL, BRK, BRS, WOOD = (0.09, 0.09, 0.095), (0.34, 0.32, 0.3), (0.42, 0.26, 0.19), (0.5, 0.38, 0.17), (0.42, 0.33, 0.22)
CAR, DK, RUB, KH, CEM, GLS = (0.13, 0.15, 0.17), (0.05, 0.05, 0.05), (0.075, 0.075, 0.08), (0.3, 0.32, 0.25), (0.62, 0.6, 0.55), (0.05, 0.1, 0.06)


def bomb(rect):
    p = Part("bomb", rect, ray=0.03); r = 0.17
    p.lathe([(0, 0.68), (0.1, 0.6), (0.158, 0.4), (r, 0.04), (0.125, -0.4), (0.04, -0.62)][::-1], KH, seg=7, axis="z",
            fine=[(0, 0.68), (0.035, 0.675), (0.04, 0.63), (0.07, 0.625), (0.11, 0.57), (0.15, 0.45), (r, 0.28), (r, 0.12), (r + 0.006, 0.115), (r + 0.006, 0.08), (r, 0.075), (r, -0.12), (0.15, -0.28), (0.1, -0.48), (0.05, -0.62), (0, -0.62)][::-1])
    for a in range(4):
        m = box(0.012, 0.17, 0.3, KH, bottom=True).T(0, 0.03, -0.52).R(0, 0, a * PI / 2 + PI / 4); p.hi(m, 0.002)
        p.lo(Mesh([(0, 0.03, -0.67), (0, 0.2, -0.67), (0, 0.2, -0.37), (0, 0.03, -0.37)], [(0, 1, 2), (0, 2, 3)], KH).R(0, 0, a * PI / 2 + PI / 4))          # (thin: one face)
    for s in range(4):
        m = box(0.27, 0.01, 0.16, KH).T(0, 0.135, -0.6).R(0, 0, s * PI / 2); p.hi(m, 0.002)
        p.lo(Mesh([(-0.135, 0.145, -0.68), (0.135, 0.145, -0.68), (0.135, 0.145, -0.52), (-0.135, 0.145, -0.52)], [(0, 2, 1), (0, 3, 2)], KH).R(0, 0, s * PI / 2))
    p.hi(tube([(0, r, -0.05), (0, r + 0.03, 0.0), (0, r, 0.05)], 0.012, STL))
    return p


def car_wheel(rect):
    p = Part("car_wheel", rect, ray=0.03); R, w = 0.34, 0.15
    prof = [(0.2, -w / 2), (0.3, -w / 2), (R, -w * 0.3), (R, w * 0.3), (0.3, w / 2), (0.2, w * 0.42), (0.17, w * 0.15), (0.08, w * 0.35), (0, w * 0.4)]
    p.lo(lathe(prof, RUB, seg=14).R(0, 0, -PI / 2)); p.hi(lathe([(0.2, -w / 2), (0.24, -w * 0.52), (0.3, -w / 2), (R, -w * 0.3), (R, w * 0.3), (0.3, w / 2), (0.24, w * 0.52), (0.2, w * 0.44)], RUB, seg=56).R(0, 0, -PI / 2), 0, 0, True)
    p.hi(lathe([(0.205, w * 0.44), (0.2, w * 0.36), (0.18, w * 0.2), (0.11, w * 0.14), (0.085, w * 0.36), (0, w * 0.42)], STL, seg=48).R(0, 0, -PI / 2), 0, 0, True)
    for k in range(10):
        a = 2 * PI * k / 10; p.hi(cyl(0.018, 0.018, 0.02, DK, seg=14).R(0, 0, -PI / 2).T(w * 0.14, 0.15 * math.cos(a), 0.15 * math.sin(a)))
    for k in range(36):
        a = 2 * PI * k / 36; p.hi(box(0.08, 0.012, 0.03, RUB).T(0, R - 0.004, 0).R(a, 0, 0), 0.003)
    return p


def skin(secs, c):
    """A body through sections [(z, [(x, y) …])], only the +x side; each section with as many points."""
    n = len(secs[0][1]); v = [(x, y, z) for z, s in secs for x, y in s]; f = []
    for i in range(len(secs) - 1):
        for j in range(n - 1):
            q = i * n + j; f += [(q, q + 1, q + n), (q + 1, q + n + 1, q + n)]
    m = Mesh(v, f, c)
    a, b, d = (m.v[m.f[:, k]] for k in range(3)); nn = np.cross(b - a, d - a); cen = (a + b + d) / 3
    if (nn * (cen - [0, 0.8, 0]) * [1, 1, 0]).sum() < 0:
        m.f = m.f[:, ::-1]
    return m


def fiat(rect):
    """Standing on y = 0; bonnet to +z. The windows are open: their glass has gone; the seats can be seen."""
    p = Part("fiat", rect, half=True, ray=0.035)
    lower = [(-2.2, 0.3, 0.55, 0.62), (-2.05, 0.52, 0.42, 0.95), (-1.5, 0.66, 0.36, 1.08), (-0.6, 0.71, 0.34, 1.05), (0.6, 0.7, 0.34, 1.04), (0.95, 0.6, 0.36, 1.04), (1.5, 0.4, 0.45, 1.0), (1.95, 0.27, 0.5, 0.94), (2.02, 0.14, 0.52, 0.86)]
    def sec(w, y0, y1, fine):
        t = np.linspace(0, 1, 9 if fine else 4)
        return [(w * (0.94 + 0.06 * math.sin(q * PI)) if q < 0.75 else w * (1 - 0.18 * ((q - 0.75) / 0.25) ** 2), y0 + (y1 - y0) * q) for q in t] + [(0.0, y1 + 0.03)]
    def lin(k, z): return float(np.interp(z, [q[0] for q in lower], [q[k] for q in lower]))
    p.lo(skin([(z, sec(w, a, b, False)) for z, w, a, b in lower], CAR))
    p.hi(skin([(z, sec(lin(1, z), lin(2, z), lin(3, z), True)) for z in np.linspace(-2.2, 2.02, 40)], CAR), 0, 0.01, True)
    # the cabin: roof, pillars (three windows a side)
    roof = [(-1.62, 0.4, 1.34), (-1.3, 0.56, 1.5), (-0.6, 0.61, 1.56), (0.1, 0.6, 1.54), (0.42, 0.55, 1.47)]
    rs = lambda w, y, n: [(w, y - 0.11)] + [(w * math.cos(a), y - 0.11 + 0.13 * math.sin(a)) for a in np.linspace(0.3, PI / 2, n)]
    p.lo(skin([(z, rs(w, y, 3)) for z, w, y in roof], CAR)); zz = np.linspace(-1.62, 0.42, 20); p.hi(skin([(z, rs(float(np.interp(z, [q[0] for q in roof], [q[1] for q in roof])), float(np.interp(z, [q[0] for q in roof], [q[2] for q in roof])), 8)) for z in zz], CAR), 0, 0, True)
    for z0, z1, x0, x1, y1 in ((0.66, 0.4, 0.66, 0.55, 1.38), (0.05, 0.03, 0.69, 0.6, 1.45), (-0.62, -0.62, 0.69, 0.61, 1.46), (-1.3, -1.28, 0.68, 0.55, 1.42)):
        p.tube([(x0, 1.04, z0), (x1, y1, z1)], 0.032, CAR, seg=4)
    p.both(skin([(-1.95, [(0.5, 1.0), (0.25, 1.02), (0, 1.03)]), (-1.6, [(0.42, 1.24), (0.25, 1.33), (0, 1.35)])], CAR), 0, 0, True)                                  # the sloping back
    # mudguards, running board, lamps, grille, bumpers
    for z, r0, a0, a1 in ((1.42, 0.46, -1.35, 1.35), (-1.42, 0.45, -1.3, 1.45)):
        for lo_, n in ((True, 6), (False, 26)):
            m = arc_plate(r0, 0.3, a0, a1, CAR, n).T(0.62, 0.36, z); p.lo(m) if lo_ else p.hi(m, 0.01, 0, True)
    p.box(0.26, 0.04, 1.75, BLK, (0.72, 0.3, 0.0)); p.box(1.44, 0.03, 3.1, DK, (0, 0.33, -0.3))
    p.lathe([(0, -0.16), (0.07, -0.12), (0.1, 0.0), (0.085, 0.03), (0, 0.04)], CAR, (0.44, 0.8, 1.72), axis="z", seg=8)
    p.lo(box(0.42, 0.46, 0.04, BLK).T(0, 0.5, 2.0))
    for x in np.arange(0, 0.2, 0.028): p.hi(box(0.011, 0.44, 0.03, STL).T(x, 0.51, 2.03), 0.003)
    p.box(1.4, 0.08, 0.04, STL, (0, 0.42, 2.2)); p.box(1.4, 0.08, 0.04, STL, (0, 0.42, -2.3)); p.box(0.05, 0.05, 0.4, STL, (0.35, 0.43, 2.0), lo=True); p.box(0.05, 0.05, 0.4, STL, (0.35, 0.43, -2.1))
    for z in (0.62, 0.02, -0.63): p.hi(box(0.012, 0.6, 0.012, DK).T(0.705, 0.42, z), 0)
    for z in (0.12, -0.53): p.hi(box(0.03, 0.02, 0.1, STL).T(0.72, 0.9, z), 0.004)
    for k in range(7): p.hi(box(0.02, 0.16, 0.03, DK).R(-0.1, 0, 0).T(0.47, 0.75, 0.95 + 0.07 * k), 0.003)
    # inside: two bare benches, the wheel
    for z in (0.02, -0.95):
        p.box(1.2, 0.2, 0.48, (0.2, 0.13, 0.08), (0, 0.42, z), bevel=0.04, dent=0.05); p.box(1.2, 0.5, 0.1, (0.2, 0.13, 0.08), (0, 0.6, z - 0.27), (-0.15, 0, 0), bevel=0.04, dent=0.05)
    p.box(1.25, 0.18, 0.04, CAR, (0, 0.92, 0.64))
    return p


def cement(rect):
    p = Part("cement", rect, ray=0.04)
    def sack(nx, nz, ny):
        v, f = [], []
        for s in (1, -1):
            for i in range(nx + 1):
                for j in range(nz + 1):
                    x, z = 2 * i / nx - 1, 2 * j / nz - 1; h = 0.085 * ((1 - x ** 4) * (1 - z ** 4)) ** 0.4; v.append((x * 0.36 * (1 - 0.05 * z * z), 0.085 + s * h, z * 0.24 * (1 - 0.07 * x * x)))
        k = (nx + 1) * (nz + 1)
        for i in range(nx):
            for j in range(nz):
                q = i * (nz + 1) + j; f += [(q, q + 1, q + nz + 1), (q + 1, q + nz + 2, q + nz + 1), (k + q, k + q + nz + 1, k + q + 1), (k + q + 1, k + q + nz + 1, k + q + nz + 2)]
        return Mesh(v, f, CEM)
    p.lo(sack(4, 3, 1)); m = sack(48, 32, 1)
    m.v[:, 1] += 0.006 * np.sin(m.v[:, 0] * 60 + 3 * np.sin(m.v[:, 2] * 25)) + 0.004 * np.sin(m.v[:, 2] * 90); p.hi(m, 0, 0.03, True)
    return p


def wine(rect):
    """An open case with twelve bottles, their necks up; the lid has gone."""
    p = Part("wine", rect, ray=0.03)
    for x, w, d, z in ((0, 0.5, 0.02, 0.18), (0, 0.5, 0.02, -0.18)): p.box(w, 0.24, d, WOOD, (x, 0, z), bevel=0.004)
    for x in (-0.24, 0.24): p.box(0.02, 0.24, 0.34, WOOD, (x, 0, 0), bevel=0.004)
    p.box(0.46, 0.02, 0.34, WOOD)
    for i in range(4):
        for j in range(3):
            x, z = -0.17 + 0.113 * i, -0.11 + 0.11 * j
            p.lathe([(0.042, 0.02), (0.042, 0.19), (0.015, 0.25), (0.016, 0.31)], GLS, (x, 0, z), seg=5, fine=[(0.042, 0.02), (0.042, 0.18), (0.034, 0.21), (0.016, 0.245), (0.014, 0.29), (0.018, 0.295), (0.018, 0.31), (0.01, 0.31), (0.01, 0.28), (0, 0.28)])
    return p


def reel(rect):
    p = Part("reel", rect, ray=0.03)                                        # axle along x
    for s in (-1, 1):
        p.lathe([(0.1, s * 0.3), (0.55, s * 0.3), (0.55, s * 0.34), (0.1, s * 0.34)][::s], WOOD, rot=(0, 0, -PI / 2), seg=14)
        for k in range(6):
            a = PI * k / 6; p.hi(box(0.02, 1.06, 0.07, WOOD).R(a, 0, 0).T(s * 0.35, 0.53 * (1 - 1) - 0.53 * math.cos(a), -0.53 * math.sin(a)), 0.004)
    p.lo(cyl(0.42, 0.42, 0.62, BLK, seg=12, caps=False).R(0, 0, -PI / 2).T(-0.31, 0, 0))
    for k in range(13): p.hi(lathe([(0.4 + 0.025 * math.cos(b), 0.025 * math.sin(b)) for b in np.linspace(0, 2 * PI, 9)], (0.3, 0.2, 0.12), seg=48).R(0, 0, -PI / 2).T(-0.288 + 0.048 * k, 0, 0), 0, 0, True)
    return p


def tyre(rect):
    p = Part("tyre", rect, ray=0.03); q = lambda n: [(0.38 + 0.115 * math.cos(a), 0.09 * math.sin(a)) for a in np.linspace(-PI * 0.8, PI * 0.8, n)]
    p.lathe(q(6), RUB, seg=14, fine=q(18))
    for k in range(44):
        a = 2 * PI * k / 44; p.hi(box(0.012, 0.1, 0.03, RUB).T(0.488, -0.05, 0).R(0, a, 0), 0.003)
    return p


def oven(rect):
    """Bread oven: brick cased in iron, three decks of two doors, 2.2 m wide; its front to +z."""
    p = Part("oven", rect, ray=0.05); W, H, D = 2.2, 2.05, 1.8
    p.lo(box(W, H, D, BRK).T(0, 0, -D / 2)); p.hi(box(W - 0.02, H, D, STL).T(0, 0, -D / 2), 0.02, 0.02)
    for x in (-1.09, 0, 1.09): p.hi(box(0.08, H, 0.03, BLK).T(x, 0, 0.01), 0.008); p.rivets([(x, y, 0.025) for y in np.arange(0.06, H, 0.13)], (0, 0, 1), 0.014)
    for k, y in enumerate((0.22, 0.82, 1.42)):
        p.hi(box(W, 0.06, 0.05, BLK).T(0, y - 0.12, 0.01), 0.008)
        for x in (-0.54, 0.54):
            a = -1.1 if (k, x > 0) == (1, True) else 0.0                      # one of them hangs open
            p.hi(box(0.86, 0.36, 0.012, (0.02, 0.02, 0.02)).T(x, y, 0.005))
            m = box(0.84, 0.36, 0.04, BLK); m = m.R(-a, 0, 0).T(x, y, 0.03); p.both(m, 0.015, 0.02)
            if a == 0:
                p.hi(tube([(x - 0.14, y + 0.28, 0.07), (x - 0.12, y + 0.28, 0.12), (x + 0.12, y + 0.28, 0.12), (x + 0.14, y + 0.28, 0.07)], 0.014, BRS)); p.hi(cyl(0.05, 0.05, 0.02, BRS, seg=30).R(PI / 2, 0, 0).T(x + 0.3, y + 0.2, 0.09), 0.004)
    p.cyl(0.12, 0.12, 0.5, STL, (0.7, H, -0.7), seg=8)
    return p


def range_(rect):
    """The coal range of the galley, 2 m: plates, ovens, a rail round the top."""
    p = Part("range", rect, ray=0.04)
    p.box(2.0, 0.82, 0.95, BLK, (0, 0.06, 0), bevel=0.015, dent=0.02); p.hi(box(2.06, 0.05, 1.0, BLK).T(0, 0.86, 0), 0.01, 0.02)
    for x in (-0.66, 0.0, 0.66):
        for z in (-0.22, 0.22):
            for r in (0.17, 0.12, 0.06): p.hi(lathe([(r, 0.0), (r, 0.012), (r - 0.012, 0.012), (r - 0.012, 0)], STL, seg=36).T(x, 0.91, z), 0, 0, True)
        p.hi(box(0.5, 0.4, 0.04, BLK).T(x, 0.3, 0.485), 0.015, 0.02); p.hi(tube([(x - 0.16, 0.62, 0.52), (x - 0.15, 0.62, 0.56), (x + 0.15, 0.62, 0.56), (x + 0.16, 0.62, 0.52)], 0.012, BRS))
        p.hi(box(0.4, 0.09, 0.03, STL).T(x, 0.14, 0.49), 0.01)
    p.tube([(-1.0, 0.98, 0.58), (1.0, 0.98, 0.58)], 0.018, BRS, seg=4)
    for x in (-0.98, 0.98): p.tube([(x, 0.98, 0.58), (x, 0.9, 0.46)], 0.016, BRS, seg=3)
    p.cyl(0.14, 0.13, 0.06, STL, (0.66, 0.92, -0.2), seg=8); p.lathe([(0.15, 0), (0.17, 0.02), (0.17, 0.2), (0.15, 0.2), (0.15, 0.03), (0, 0.03)], STL, (-0.6, 0.91, 0.15), seg=9)
    return p


SHAPES = dict(bomb=bomb, fiat=fiat, car_wheel=car_wheel, cement=cement, wine=wine, reel=reel, tyre=tyre, oven=oven, range=range_)
SHAPES.update({k: f for k, f in LP.SHAPES.items() if k in UMBRIA})

if __name__ == "__main__":
    only = [n for n in os.environ.get("ONLY", "").split(",") if n] or list(SHAPES)
    out = Path(os.environ.get("OUT", Path(__file__).resolve().parent.parent.parent / "model_sources" / "baked" / "umbria"))
    out.parent.mkdir(parents=True, exist_ok=True)
    bake([SHAPES[n](UMBRIA[n]) for n in only], int(os.environ.get("ATLAS", 2048)), out, rust=float(os.environ.get("RUST", 0.45)))
