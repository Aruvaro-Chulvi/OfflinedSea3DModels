"""Atlit Yam (Q2896085) — the drowned Neolithic village off the Carmel coast, Israel, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The place, after the published descriptions (Wikipedia, Galili et al. in the Journal of Field Archaeology, the Tel
Aviv University, Atlas Obscura): a village of farmers, herders and fishermen of about 6900-6300 BC, drowned by the
rising sea. Ehud Galili found it in 1984 while surveying for shipwrecks; it lies 200-400 m offshore at 8-11 m and
covers about 40,000 m², usually under sand that winter storms sometimes strip away. Its remains: the stone
foundations of rectangular houses, stone-lined wells (one about 5.5 m deep), hearths, burials, and a semicircle of
seven megaliths of about 600 kg each, some with cup marks, set round a freshwater spring. Here the heart of the
village is drawn, about 90 m across; the layout is approximate.

    python model_sources/Q2896085_atlit_yam.py   -> models/item/Q2896085/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(1984); r = S.r; lime, reef = C["lime"], C["reef"]
def w(a, b, h, s, th=0.6): drystone(S, a, b, h, s, lime, th, 0.38)
def house(x, z, a, b, yaw, h, s, door):
    c, k = math.cos(yaw), math.sin(yaw); T = lambda u, v: (x + u * c + v * k, z - u * k + v * c); P = [(0, 0), (a, 0), (a, b), (0, b)]
    for j in range(4):
        p, q = np.array(P[j], float), np.array(P[(j + 1) % 4], float)
        if j == door: m = p + (q - p) * 0.4; d = (q - p) / np.linalg.norm(q - p) * 0.5; w(T(*p), T(*(m - d)), h, s + j); w(T(*(m + d)), T(*q), h, s + j + 9)
        else: w(T(*p), T(*q), h, s + j)
# the half circle of standing stones round the spring, with their cup marks
M = []
for i, a in enumerate(np.linspace(-1.35, 1.35, 7)):
    h = (1.4, 1.9, 2.1, 1.7, 2.0, 1.5, 1.2)[i]; g = np.random.default_rng(i); cups = [ball((g.uniform(-0.22, 0.22), g.uniform(0.5, 1) * h, 0.24), 0.09) for _ in range(4)]; f0 = worn(slab((0, h / 2 - 0.2, 0), (0.42, h / 2 + 0.2, 0.22), 0.16, (0, 0, g.normal(0, 0.05))), 0.1, 1.1, i + 2); f = cut(lambda p, f0=f0, h=h: f0(p * np.c_[1 + 0.3 * np.clip(p[:, 1] / h, 0, 1), np.ones(len(p)), np.ones(len(p))]), *cups); f.size = ((-0.7, -0.4, -0.5), (0.7, h + 0.2, 0.5)); m = carve(f, 0.065, reef, 0.35, i)
    if i == 5: m.R(P2 - 0.1, 0, 0).T(0, 0.15, 0)
    M.append(m.R(0, a + math.pi, 0).T(3.0 * math.sin(a), 0, 3.0 * math.cos(a)))
S.add("main", M + [boulder(r.uniform(0.18, 0.4), reef, 60 + i, 0.6, 0.09).T(1.0 * math.cos(a), 0.0, 1.0 * math.sin(a)) for i, a in enumerate(np.linspace(0, 6.1, 11))])
# the wells: rings of stone round a shaft; one is open for some metres
def well(x, z, R, up, s):
    n = int(2 * math.pi * R / 0.36)
    for c in range(up):
        for i in range(n): a = 6.283 * (i + 0.5 * (c % 2)) / n; q = R * (1 + 0.03 * c) + r.normal(0, 0.03); S.put(f"fieldstones_{r.integers(6)}", x + q * math.cos(a), z + q * math.sin(a), 0.18 * c - 0.02, -a + r.normal(0, 0.2), 0, 0, 0.42 * r.uniform(0.85, 1.15))
    P.append(cyl(R - 0.1, R - 0.1, 0.02, (0.05, 0.05, 0.05), seg=18).T(x, 0.03, z))
house(-19, -17, 9, 6.5, 0.15, 0.5, 100, 2); house(-6, -21, 11, 7, 0.0, 0.65, 130, 2); house(9, -19, 8, 8, -0.2, 0.45, 160, 3); house(-23, -4, 8, 7, 0.3, 0.55, 190, 1); house(12, -3, 10, 7, -0.1, 0.6, 220, 3); house(-20, 10, 10, 7, -0.15, 0.5, 250, 1); house(7, 11, 9, 8, 0.2, 0.55, 280, 0); w((-4, 15), (4, 21), 0.45, 310); w((-26, 6), (-13, 7), 0.35, 311, 0.9); w((-6, -10), (7, -11), 0.35, 312, 0.9)
P = []; well(-8.5, 5.5, 0.85, 4, 1); well(9, 6.5, 0.7, 3, 2); well(-3, -14.5, 0.0 + 0.75, 3, 3)
# hearths: rings with black earth; paved patches; bowls and grinding stones of the village
for x, z in ((-14.5, -13), (0, -17), (16.5, 0.5), (-15, 13.5), (11.5, 15), (6, -6), (-11, -2)):
    P.append(lathe([(0, 0.05), (0.3, 0.04), (0.5, 0.0), (0.55, -0.05)], (0.09, 0.08, 0.075), seg=16).T(x, 0.02, z))
    for i in range(9): a = 6.283 * i / 9; S.put(f"fieldstones_{i % 6}", x + 0.58 * math.cos(a), z + 0.58 * math.sin(a), 0.0, None, 0, 0, 0.24)
S.lay("hearths", P, "dark")
S.add("paving", [boulder(r.uniform(0.25, 0.45), lime, 400 + i, 0.3, 0.12).T(x + r.normal(0, 1.1), -0.02, z + r.normal(0, 1.1)) for i in range(46) for x, z in (((-1, 6.5), (15, 4), (-13, 4))[i % 3],)])
S.shape("querns", carve(sized(roman(), lambda p: np.maximum(np.linalg.norm(p / [0.24, 0.12, 0.42], axis=1) * 0.12 - 0.12, -(np.linalg.norm((p - [0, 0.17, 0]) / [0.17, 0.12, 0.34], axis=1) * 0.12 - 0.12))), 0.035, C["basalt"], lo=(-0.26, -0.14, -0.44), hi=(0.26, 0.16, 0.44))); S.shape("bowls", carve(sized(roman(), lambda p: np.maximum(np.linalg.norm(p / [0.2, 0.14, 0.2], axis=1) * 0.14 - 0.14, -(np.linalg.norm((p - [0, 0.13, 0]) / [0.15, 0.13, 0.15], axis=1) * 0.13 - 0.13)) if 1 else 0), 0.03, lime, lo=(-0.22, -0.16, -0.22), hi=(0.22, 0.1, 0.22)))
for i in range(26): S.put("querns" if i % 2 else "bowls", r.uniform(-22, 22), r.uniform(-19, 18), 0.06, None, r.normal(0, 0.2), r.normal(0, 0.2))
S.write(ROOT / "models" / "item" / "Q2896085" / "model.glb", -10, 0.1)
