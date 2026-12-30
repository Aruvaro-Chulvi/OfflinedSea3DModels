"""
Aquarius Reef Base (Florida Keys, 1993 here): the last undersea laboratory at work. A steel cylinder 13 m long on its heavy baseplate,
hollow: one comes up through the moon pool of the wet porch and goes by the lock to the galley and the six bunks. By it, the gazebo
(an air refuge) and Conch Reef. The inner fittings and the spread of the reef are approximate.

    python model_sources/Q623183_aquarius_reef_base.py   -> models/item/Q623183/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403
import hollowkit as H  # noqa: E402

S = Site(1993); r = S.r; W, ST, Y, IN = (0.66, 0.66, 0.62), (0.3, 0.3, 0.3), H.C["yellow"], (0.62, 0.63, 0.6); R, YH, L = 1.42, 5.3, 12.6; B, D, E = [], [], []
# the hull: windows on both sides, doors through the bulkheads, the big window at the end
win = [(e, z, 0.24) for e in (-1, 1) for z in (-1.7, 0.6, 2.6, 4.6)]; a0 = 1.36; dr = 0.4
def ok(a, z):
    k = np.ones(len(a), bool)
    for e, c, q in win: k &= ~((np.abs(a - e * a0) < q / R * 1.0) & (np.abs(z - c) < q))
    return k & ~((np.abs(np.abs(a) - math.pi) < 0.46) & (z > -6.0) & (z < -4.7))
def skin(m):                                                           # only the outside: the lining makes the inside
    a = m.v[m.f]; c = a.mean(1) - [0, YH, 0]; n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); c[:, 2] = np.sign(c[:, 2]) * np.maximum(0, np.abs(c[:, 2]) - L / 2 + 0.02); m.f = m.f[np.einsum("ij,ij->i", n, c) > -0.25 * np.linalg.norm(n, axis=1) * np.linalg.norm(c, axis=1)]; return m
B.append(skin(H.barrel(R, L, ok, 0.06, W, IN, 0.16, 0.42, [s * (a0 + q * 0.24 / R) for s in (-1, 1) for q in (-1, 1)] + [math.pi - 0.46, 0.46 - math.pi], [c + s * 0.24 for _, c, _ in win for s in (-1, 1)] + [-6.0, -4.7]).T(0, YH, 0))); D.append(H.barrel(R - 0.075, L, ok, 0.01, IN, IN, 0.16, 0.42, [s * (a0 + q * 0.24 / R) for s in (-1, 1) for q in (-1, 1)] + [math.pi - 0.46, 0.46 - math.pi], [c + s * 0.24 for _, c, _ in win for s in (-1, 1)] + [-6.0, -4.7]).T(0, YH, 0))   # the hull and its clean lining
def bulk(z, hole, dish, face):                                        # a wall across, flat or dished, with a round hole
    f = lambda a, q: np.c_[q * np.sin(a) * face, YH + (q * np.cos(a)) + 0 * a, z + face * dish * np.sqrt(np.clip(1 - (q / R) ** 2, 0, 1))]; return H.sheet(f, H.steps(-math.pi, math.pi, 0.2), H.steps(hole, R, 0.24), None, 0.05, W, IN)
B += [skin(bulk(L / 2, 0.48, 0.75, 1)), skin(bulk(-L / 2, 0.02, 0.6, -1))] + [H.lathe([(R - 0.02, -0.09), (R + 0.09, -0.09), (R + 0.09, 0.09), (R - 0.02, 0.09), (R - 0.02, -0.09)], W, seg=36).R(P2, 0, 0).T(0, YH, z) for z in (-L / 2, -3.9, -2.8, -0.55, 1.6, 3.6, L / 2)]
for z in (-4.3, -2.3):                                                # the two inner walls, a door in each
    k = lambda x, y: (x * x + (y - YH) ** 2 < (R - 0.03) ** 2) & ~((np.abs(x) < dr) & (y > YH - 0.72) & (y < YH + 0.95)); D.append(H.sheet(lambda x, y, z=z: np.c_[x, y, 0 * x + z], np.r_[H.steps(-R, R, 0.12), -dr, dr], np.r_[H.steps(YH - R, YH + R, 0.12), YH - 0.72, YH + 0.95], k, 0.05, IN)); D.append(H.box_(0.8, 1.6, 0.06, IN, 0.4, 0, 0).R(0, 1.9, 0).T(-dr, YH - 0.7, z + 0.06))
for e, z, q in win: D += [H.port(0.215, (0.5, 0.5, 0.47), k > 0).R(0, k * e * -P2, 0).R(0, 0, -e * (a0 - P2)).T(-e * (R + k * 0.05 - 0.04) * math.sin(a0), YH + (R + k * 0.05 - 0.04) * math.cos(a0), z) for k in (1, -1)]
D += [H.flipped(bulk(L / 2 - 0.07, 0.48, 0.75, 1), -1), H.flipped(bulk(-L / 2 + 0.07, 0.02, 0.6, -1), -1)]; D.append(H.port(0.44, (0.5, 0.5, 0.47)).T(0, YH, L / 2 + 0.72)); FL = YH - 0.78; D += [H.box_(2.2, 0.05, 8.1, (0.36, 0.38, 0.38), 0, FL - 0.05, 1.75), H.box_(2.0, 0.05, 1.9, (0.36, 0.38, 0.38), 0, FL - 0.05, -3.3)]
for e in (-1, 1):                                                     # six bunks, three high on each side, at the far end
    for i in range(3): D += [H.box_(0.62, 0.05, 1.95, ST, e * 0.88, FL + 0.22 + 0.58 * i, 5.1), H.box_(0.56, 0.12, 1.85, (0.24, 0.3, 0.38), e * 0.88, FL + 0.27 + 0.58 * i, 5.1), H.box_(0.42, 0.09, 0.3, (0.7, 0.69, 0.64), e * 0.88, FL + 0.39 + 0.58 * i, 5.85)]
    D += [H.rod((e * 0.58, FL, z), (e * 0.58, FL + 1.75, z), 0.025, ST, 6) for z in (4.12, 6.05)]
D += [H.box_(0.6, 0.06, 1.1, (0.55, 0.5, 0.4), 0.85, FL + 0.7, 0.6), H.box_(0.3, 0.42, 0.45, ST, 1.0, FL, 1.5), H.box_(0.3, 0.42, 0.45, ST, 1.0, FL, -0.3), H.box_(0.5, 0.86, 2.2, IN, -0.98, FL, 1.3), H.box_(0.52, 0.04, 2.24, ST, -0.96, FL + 0.86, 1.3), H.box_(0.32, 0.3, 0.45, (0.2, 0.2, 0.2), -1.0, FL + 0.9, 2.0), H.box_(0.3, 0.55, 2.4, IN, -0.98, FL + 1.35, 1.3), H.box_(0.35, 1.5, 1.2, (0.3, 0.32, 0.33), 0.98, FL, -1.4)] + [H.box_(0.03, 0.18, 0.26, (0.08, 0.1, 0.11), 0.79, FL + 0.95 + 0.27 * (i // 3), -1.75 + 0.34 * (i % 3)) for i in range(6)] + [H.rod((x, YH + 1.22, -2), (x, YH + 1.22, 6.1), 0.045, c, 7) for x, c in ((-0.3, W), (0.0, Y), (0.3, ST))]
# the wet porch: a room open below, where the air holds the water back
zp = -5.35; B += [H.cabin(-1.25, 1.25, zp - 1.35, zp + 1.35, 3.0, YH - 1.12, [("-z", 0.0, 0.5, 3.4, 3.8)], 0.05, W, IN, None, 0.4), H.flipped(H.sheet(lambda x, z: np.c_[x, 0 * x + YH - 1.13, z], np.r_[H.steps(-1.25, 1.25, 0.4), -0.6, 0.6], np.r_[H.steps(zp - 1.35, zp + 1.35, 0.4), -6.0, -4.7], lambda x, z: ~((np.abs(x) < 0.6) & (z > -6.0) & (z < -4.7)), -0.04, W, IN), -1)] + [H.box_(0.14, 0.14, 2.8, ST, e * 1.25, 2.92, zp) for e in (-1, 1)] + [H.box_(2.6, 0.14, 0.14, ST, 0, 2.92, zp + e * 1.35) for e in (-1, 1)]
D += [H.rod((e * 0.26, 0.9, zp + 0.95), (e * 0.26, YH - 0.75, zp + 0.75), 0.025, Y, 6) for e in (-1, 1)] + [H.rod((-0.26, 0.9 + 0.3 * i, zp + 0.95 - 0.017 * i), (0.26, 0.9 + 0.3 * i, zp + 0.95 - 0.017 * i), 0.018, Y, 5) for i in range(12)] + [H.box_(0.5, 0.05, 1.9, ST, e * 0.95, 3.05, zp) for e in (-1, 1)]
# the baseplate: two deep girders between four legs, trays of lead
for e in (-1, 1):
    B += [H.bar((e * 1.75, 2.62, -8), (e * 1.75, 2.62, 8), 0.09, 0.8, ST)] + [H.bar((e * 1.75, y, -8), (e * 1.75, y, 8), 0.42, 0.06, ST) for y in (2.24, 3.03)] + [H.box_(0.4, 0.74, 0.03, ST, e * 1.75, 2.25, z) for z in np.arange(-7.6, 7.7, 1.27)]
    for q in (-1, 1): x, z = e * 1.75, q * 7.1; B += [H.box_(0.55, 3.1, 0.55, ST, x, 0.35, z), cyl(0.15, 0.15, 0.9, (0.4, 0.4, 0.38), seg=12).T(x, 3.4, z), H.disc(0.28, 0.12, ST).T(x, 3.95, z), H.box_(1.9, 0.4, 1.9, H.C["conc"], x, -0.05, z), H.rod((x, 0.7, z - q * 0.2), (x, 2.3, z - q * 2.0), 0.1, ST), H.rod((x - e * 0.2, 0.7, z), (e * 0.1, 2.3, z), 0.09, ST)]
B += [H.box_(3.4, 0.5, 0.2, ST, 0, 2.35, z) for z in (-7.4, -3.3, -1.3, 0.8, 2.9, 5.0, 7.4)] + [H.box_(3.2, 0.25, 1.5, (0.24, 0.24, 0.25), 0, 2.62, z) for z in (-0.25, 1.85, 3.95)]
for z in (-3.3, 0.6, 4.6): a = np.linspace(-0.85, 0.85, 9); B += [H.hull([(x, y, z + e * 0.14) for x, y in [(R * 1.0 * math.sin(t), YH - (R + 0.02) * math.cos(t)) for t in a[i:i + 2]] + [(R * math.sin(t), 2.95) for t in a[i:i + 2]] for e in (-1, 1)], ST, 0.8) for i in range(8)]
# outside: rails, bottles in their racks, boxes, lamps, the bundle of hoses that comes down from the buoy
for e in (-1, 1):
    for t in (0.45, 1.0): x, y = e * (R + 0.24) * math.sin(t), YH + (R + 0.24) * math.cos(t); E.append(H.rod((x, y, -5.6), (x, y, 5.6), 0.03, Y, 7)); E += [H.rod((x * 0.86, YH + (y - YH) * 0.86, z), (x, y, z), 0.022, Y, 5) for z in np.arange(-5.4, 5.5, 1.8)]
    for i in range(6): E.append(H.lathe([(0, 0), (0.115, 0.02), (0.12, 0.08), (0.12, 1.25), (0.08, 1.4), (0.035, 1.46), (0.035, 1.56), (0, 1.56)], (0.24, 0.36, 0.28) if e > 0 else (0.6, 0.58, 0.5), seg=14).T(e * 2.02, 3.06, -2.9 + 0.29 * i))
    E += [H.box_(0.34, 0.05, 1.9, ST, e * 2.02, 3.04, -2.18)] + [H.box_(0.05, 0.05, 1.9, ST, e * 2.17, y, -2.18) for y in (3.5, 4.1)] + [H.lamp(0.13).R(0, e * 0.8, 0).T(e * 0.35, YH + R + 1.0, 5.2)]
E += [H.box_(0.95, 0.5, 2.3, Y, 0, YH + R - 0.04, 1.4), H.box_(0.6, 0.4, 0.8, ST, 0.15, YH + R - 0.06, -1.7), H.rod((0, YH + R - 0.1, 5.1), (0, YH + R + 1.15, 5.1), 0.045, ST), H.rod((-0.4, YH + R + 1.05, 5.1), (0.4, YH + R + 1.05, 5.1), 0.03, ST, 6)]
U = np.array([(0.1, YH + R + 0.3, -1.7), (0.3, YH + R + 0.75, -2.3), (0.55, YH + R + 1.9, -3.1), (0.9, YH + R + 4.2, -3.7), (1.2, 13.4, -4.1)]); E += [tube(U + [0.09 * math.cos(a), 0, 0.09 * math.sin(a)], 0.05, c, seg=6) for a, c in ((0, (0.1, 0.1, 0.1)), (2.1, Y), (4.2, (0.35, 0.36, 0.36)))]
S.add("main", B + E, "paint").add("interior", D, "dry"); S.lay("interior_lights", [H.box_(0.12, 0.04, 0.9, (1, 1, 0.95), 0.18, YH + 1.14, z) for z in (-3.3, -1.2, 1.0, 3.2, 5.2)] + [H.box_(0.5, 0.04, 0.1, (1, 1, 0.95), 0, YH - 1.2, -4.6)], "lamp")
# the gazebo: a dome of air on four legs
g = [H.shell([(1.5, 0), (1.52, 0.5), (1.3, 1.15), (0.8, 1.6), (0.03, 1.78)], lambda a, u: ~((np.abs(a) < 0.2) & (u > 0.6) & (u < 1.05)), 0.05, Y, IN, 0.2, 0.3, (-0.2, 0.2), (0.6, 1.05)).T(0, 1.55, 0), H.lathe([(1.48, -0.08), (1.62, -0.08), (1.62, 0.08), (1.48, 0.08), (1.48, -0.08)], ST, seg=30).T(0, 1.55, 0), H.port(0.24, ST).R(-0.35, 0, 0).T(0, 2.42, 1.44)] + [q for a in (0.785, 2.356, 3.927, 5.498) for q in (H.rod((1.55 * math.cos(a), 0.2, 1.55 * math.sin(a)), (1.5 * math.cos(a), 1.55, 1.5 * math.sin(a)), 0.07, ST), H.box_(0.75, 0.35, 0.75, H.C["conc"], 1.6 * math.cos(a), -0.05, 1.6 * math.sin(a)))] + [H.box_(0.3, 0.05, 1.4, ST, e * 0.9, 1.5, 0) for e in (-1, 1)]
S.add("gazebo", keep(g).R(0, -0.6, 0).T(11.5, 0, 9.5), "paint"); S.lay("hose", [tube([(1.7, 3.2, 5.2), (2.6, 1.6, 6.0), (4.2, 0.12, 6.9), (6.6, 0.08, 6.6), (8.8, 0.08, 8.6), (10.2, 0.6, 9.3), (10.6, 1.4, 9.4)], 0.055, (0.1, 0.1, 0.1), seg=7)], "paint")
# Conch Reef: ridges of old coral rock with channels of sand between them
for i in range(6): S.shape(f"reef_rocks_{i}", crag(r.uniform(0.9, 1.6), C["reef"], 20 + i, r.uniform(0.6, 0.95), 0.19), "rock")
for i in range(5): z = -27 + 13 * i; S.add("reef", [crag(r.uniform(2.4, 3.6), C["reef"], 80 + 7 * i + k, 0.62, 0.36).T(-14 - 5.0 * k, -0.4, z + 2.4 * math.sin(k + i)) for k in range(4)], "rock"); [S.put(f"reef_rocks_{r.integers(6)}", -11 - 21 * r.random(), z + r.normal(0, 1.7), r.uniform(-0.2, 1.0), None, r.normal(0, 0.3), r.normal(0, 0.3), r.uniform(0.4, 1.3)) for _ in range(26)]
for _ in range(26): a = r.uniform(-1.6, 1.6); S.put(f"reef_rocks_{r.integers(6)}", 9 + 14 * r.random() * math.cos(a) + 4, 26 * math.sin(a), -0.15, None, 0, 0, r.uniform(0.15, 0.5))
from scenekit import material  # noqa: E402
S.write(ROOT / "models" / "item" / "Q623183" / "model.glb", -14, 0.12, mats={"dry": material(rough=0.6), "lamp": material(rough=0.4)})
