"""Port Royal (Q685357) — the part of the 17th-century port town that sank in the 1692 earthquake, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The place, after the published descriptions (Wikipedia, the Institute of Nautical Archaeology and Texas A&M
University, the Jamaica National Heritage Trust, ICOMOS): at the end of the Palisadoes spit guarding Kingston
Harbour, Port Royal was the busiest English port in the Caribbean and a haven of privateers and pirates. On 7 June
1692 an earthquake liquefied the sand it was built on and about two thirds of the town slid and sank into the
harbour; some 2,000 people died at once. Robert Marx dug some twenty to thirty buildings in 1965-1968, and the
Institute of Nautical Archaeology and Texas A&M, with the Jamaica National Heritage Trust, excavated from 1981 to
1990 around the corner of Queen Street and High Street: brick buildings standing where they fell, their walls
collapsed outwards, the timber floors and posts, and the things of daily life — pewter, bottles, clay pipes, a
pocket watch stopped at 11:43. It is an underwater archaeological preserve, closed to divers without a permit.
Here some
houses at that street corner are drawn, about 60 m across; the layout and the heights of the walls are approximate.

    python model_sources/Q685357_port_royal.py   -> models/item/Q685357/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(1692); r = S.r; bc, wood = C["brick"], C["wood"]; T, F = [], []
def floor(x0, x1, z0, z1, s, kind):
    if kind == "brick": return [bricks((x0, 0.05, z1), (1, 0, 0), (0, 0, -1), x1 - x0, z1 - z0, s, size=(0.23, 0.115), bond="run", keep_=lambda u, v: fbm(np.c_[x0 + u, 0 * u, z1 - v], 0.35, s, 3) > 0.42)]
    return [box(x1 - x0 - 0.1, 0.05, 0.26, tuple(np.array(wood) * r.uniform(0.7, 1.1))).R(0, r.normal(0, 0.01), 0).T((x0 + x1) / 2, 0.02 + 0.01 * r.random(), z) for z in np.arange(z0 + 0.2, z1 - 0.1, 0.29) if r.random() > 0.3]
for k, c in enumerate((0.75, 0.95, 1.2)): S.shape(f"loose_bricks_{k}", box(0.11, 0.062, 0.225, tuple(np.array(bc) * c)), "brick")
def loose(n, x, z, sx, sz, high):
    for i in range(n): u, v = r.normal(0, 0.5, 2); S.put(f"loose_bricks_{i % 3}", x + sx * u, z + sz * v, high * math.exp(-2 * (u * u + v * v)) * r.random() - 0.01, None, r.normal(0, 0.35), r.normal(0, 0.35))
def house(x, z, w, d, s, h, kind, door=1, fell=None):
    c = [(x, z), (x + w, z), (x + w, z + d), (x, z + d)]; th = 0.36
    for j in range(4): a, b = c[j], c[(j + 1) % 4]; L = math.dist(a, b); o = [(L * 0.45, L * 0.45 + 1.1, 0, 3)] if j == door else [(L * 0.3, L * 0.3 + 1.0, 0.9, 2.2)] if L > 6 else []; T.append(brick_shell(a, b, (h if fell != j else 0.45) * r.uniform(0.8, 1.15), th, s * 10 + j, 0.62, openings=o))
    T.append(brick_shell((x + 0.2, z + d * 0.55), (x + w - 0.2, z + d * 0.55), h * 0.6, 0.24, s * 10 + 5, 0.6, openings=[(w * 0.3, w * 0.3 + 0.9, 0, 3)]))
    F.extend(floor(x + 0.2, x + w - 0.2, z + 0.2, z + d * 0.55 - 0.13, s * 7, kind)); F.extend(floor(x + 0.2, x + w - 0.2, z + d * 0.55 + 0.13, z + d - 0.2, s * 7 + 1, "wood" if kind == "brick" else "brick"))
    T.append(brick_shell((x + w * 0.35, z + d - 0.55), (x + w * 0.65, z + d - 0.55), h * 1.1, 0.7, s * 10 + 7, 0.3, openings=[(w * 0.06, w * 0.24, 0, 0.95)]))                          # the hearth and its chimney
    if fell is not None:                                                                                                                                                              # a wall lying flat in the street, still in one piece
        a, b = np.array(c[fell], float), np.array(c[(fell + 1) % 4], float); L = np.linalg.norm(b - a); u = (b - a) / L; n = np.array([u[1], -u[0]]); q = a + n * 0.6; f = lambda p, t: (p < L - 0.3) & (t < 2.6 - 1.1 * fbm(np.c_[p, t, 0 * p], 0.6, s, 3)) & ~((p > L * 0.4) & (p < L * 0.4 + 1.0) & (t > 1.0) & (t < 2.1))
        for y in (0.24,): T.append(bricks((q[0], y, q[1]), (u[0], 0.0, u[1]), (n[0], -0.03, n[1]), L, 2.6, s + 90, keep_=f, lost=0.1, jit=0.02))
        g = np.stack(np.meshgrid(np.arange(0.2, L - 0.4, 0.4), np.arange(0.2, 2.5, 0.4)), -1).reshape(-1, 2); g = g[f(g[:, 0], g[:, 1])]; F.extend(box(0.42, 0.22, 0.42, tuple(np.array(C["mortar"]) * 0.7)).R(0, math.atan2(u[0], u[1]), 0).T(*(q + u * i + n * j)[[0]], 0.0 - 0.012 * j, *(q + u * i + n * j)[[1]]) for i, j in g[:: 1])
    loose(110, x + w / 2, z + d / 2, w * 0.75, d * 0.7, 0.2); loose(60, x + w * r.choice([0, 1]), z + d / 2, 1.6, d * 0.6, 0.45)
house(-22, -20, 8.5, 12, 1, 1.5, "brick", 1, 3); house(-22, -6.5, 8.5, 11, 2, 1.9, "wood", 1); house(-22, 6, 8.5, 12.5, 3, 1.2, "brick", 1, 1)
house(1, -20, 9, 11, 4, 1.7, "wood", 3, 0); house(12, -20, 8.5, 11, 5, 1.3, "brick", 0); house(1, 7, 10, 12, 6, 2.1, "brick", 3, 2)
F += [box(0.22, r.uniform(0.6, 1.6), 0.22, wood).R(r.normal(0, 0.08), r.uniform(0, 3), r.normal(0, 0.08)).T(x, -0.2, z) for x, z in [(r.uniform(-24, 22), r.uniform(-22, 20)) for _ in range(26)]]
B_ = [box(0.2, 0.16, r.uniform(2, 5), tuple(np.array(wood) * r.uniform(0.7, 1.1))).R(r.normal(0, 0.05), r.uniform(0, 6.28), r.normal(0, 0.3)).T(r.uniform(-24, 23), 0.05, r.uniform(-22, 20)) for _ in range(38)]
S.add("main", T, "brick"); bw = [m for m in F if m.c[0, 0] < 0.42 and m.c[0, 2] < 0.22]; ids = {id(m) for m in bw}; S.add("timbers", bw + B_, "wood"); S.add("bricks", [m for m in F if id(m) not in ids], "brick")
S.add("ship", [boat(17, 6.0, 5).R(0, 1.25, -0.12).T(17, -0.05, 8)], "wood")                                                                                                        # a ship was thrown through one of the houses
from woodkit import barrel  # noqa: E402
gl = (0.13, 0.17, 0.09); S.shape("barrels", barrel(col=wood), "wood"); S.shape("bottles", lathe([(0, 0.012), (0.05, 0), (0.075, 0.02), (0.08, 0.06), (0.06, 0.105), (0.024, 0.13), (0.017, 0.18), (0.02, 0.185), (0.017, 0.2), (0, 0.2)], gl, seg=14), "glass"); S.shape("plates", lathe([(0, 0.004), (0.075, 0.004), (0.09, 0.018), (0.13, 0.024), (0.132, 0.02), (0.092, 0.01), (0.078, 0), (0, 0)], (0.42, 0.42, 0.4), seg=20), "artefact"); S.shape("pipes", keep([tube([(0, 0.015, 0), (0.27, 0.012, 0)], 0.0045, (0.78, 0.76, 0.7), seg=6), lathe([(0, 0), (0.009, 0.002), (0.013, 0.02), (0.011, 0.042), (0.007, 0.042), (0.007, 0.01)], (0.78, 0.76, 0.7), seg=9).R(0, 0, 0.35).T(0, 0.012, 0)]), "artefact"); S.shape("mugs", keep([lathe([(0, 0), (0.05, 0), (0.055, 0.02), (0.05, 0.1), (0.054, 0.125), (0.047, 0.125), (0.044, 0.03), (0, 0.02)], (0.5, 0.42, 0.32), seg=14), tube([(0.05, 0.1, 0), (0.09, 0.09, 0), (0.09, 0.04, 0), (0.052, 0.03, 0)], 0.007, (0.5, 0.42, 0.32), seg=5)]), "artefact")
for x, z, up in ((-20, -9.5, 1), (-19, -8.7, 1), (2.6, -17, 1), (3.6, -16.4, 0), (9, 16.5, 1), (-15, 16, 0), (24, 2, 0), (13.5, -11.5, 1)): S.put("barrels", x, z, 0.02 if up else 0.3, None, 0 if up else P2)
for i in range(150):
    k = ("bottles", "bottles", "plates", "pipes", "mugs")[i % 5]; hx, hz = ((-18, -14), (-18, -1), (-18, 12), (5.5, -15), (16, -15), (6, 13), (-9, 0))[r.integers(7)]; S.put(k, hx + r.normal(0, 2.6), hz + r.normal(0, 3.2), 0.075 if k == "bottles" and i % 10 else 0.05 if k == "mugs" else 0.01, None, P2 if k == "bottles" and i % 10 or k == "mugs" and i % 2 else r.normal(0, 0.12), 0, 1.15)
S.write(ROOT / "models" / "item" / "Q685357" / "model.glb", -6, 0.07, lighten=0)
