"""Heracleion (Q1607758) — Thonis-Heracleion, the sunken port of Egypt in Aboukir Bay, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The place, after the published descriptions (Wikipedia, the European Institute for Underwater Archaeology of Franck
Goddio, Atlas Obscura, Divernet, The National): Egypt's great port on the Mediterranean before Alexandria, at the
mouth of the Canopic branch of the Nile, with the temple of Amun-Gereb where pharaohs were confirmed in their power.
Earthquakes, floods and the liquefaction of the clay it stood on brought it down into the sea from the 2nd century
BC; Goddio's team found it in 2000 some 6.5 km off the coast, under about 10 m of water and silt. The temple
collapsed into a canal beside it; around it lie granite and limestone blocks, the fallen pieces of colossal statues,
naoi and stelae, more than 700 ancient anchors and the remains of some 70 ships. The great finds — the 5.4 m statue
of Hapy, the colossi of a king and a queen, the stela of Thonis-Heracleion — have been raised and are in museums;
the excavation goes on (in 2023 the temples of Amun and of Aphrodite). Here the temple area is drawn, about 110 m
across, with the statues lying as when they were found; the layout and the shapes are approximate.

    python model_sources/Q1607758_heracleion.py   -> models/item/Q1607758/model.glb
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(2000); r = S.r; P2 = math.pi / 2; red, grey, lime = C["red"], C["grey"], C["lime"]
# the temple of Amun-Gereb: the lowest courses of its enclosure and of the inner rooms, fallen towards the canal (+x)
T = []
for a, b, h, s in (((-15, -24), (-15, 24), 2.2, 1), ((-15, 24), (13, 24), 1.6, 1), ((-15, -24), (13, -24), 1.8, -1), ((13, -24), (13, -5), 1.1, 1), ((13, 6), (13, 24), 1.0, 1), ((-7, -13), (-7, 13), 1.7, 1), ((-7, -13), (6, -13), 1.4, 1), ((-7, 13), (6, 13), 1.3, -1), ((6, -13), (6, -3), 0.9, 1), ((-7, -4), (3, -4), 1.0, 1)): T += wall(a, b, h, 1.15, lime, int(abs(a[0] * 31 + a[1] * 7 + b[0] * 3 + b[1])) + 5, (1.1, 2.0), 0.55, 0.55, 0.5, s)
S.add("main", T + paving(-6, 5.5, -12.4, 12.4, (1.3, 0.9), (lime, tuple(np.array(lime) * 0.85)), 7, 0.22) + heap(70, 19, 0, 7, 22, 1.25, lime, 11, 1.1) + heap(16, 17, 4, 6, 10, 1.5, red, 12, 0.8))
# the statues as the archaeologists found them (today they are in museums): Hapy, a king and a queen, each in pieces
H, K, Q = king(5.4, "plumes", True), king(5.0), queen(4.9); go = lambda f, h, col, s, *a, **k: laid(carve(f, h, col, 0.3, s), *a, **k)
S.add("statues", [go(broken(H, 1.5, 1, 0.1), 0.07, red, 1, 0.5, 20.5, 20.5), go(sized(H, snap(broken(H, 1.65, 2, 0.1, False), (0, 4.0, 0), (0.15, 1, 0.1), 3, 0.08)), 0.065, red, 2, 0.7, 18.5, 17.2, 0.12), go(broken(H, 4.05, 4, 0.08, False), 0.05, red, 3, 1.0, 16.4, 14.6, -0.25, 0.08),
                  go(broken(K, 2.1, 5, 0.1), 0.065, red, 4, 2.4, 9, 31), go(broken(K, 2.3, 6, 0.1, False), 0.055, red, 5, 2.1, 7.2, 28.2, 0.12), go(broken(Q, 3.95, 7, 0.08), 0.06, red, 6, -0.7, -1, 31, -0.15), go(broken(Q, 4.1, 8, 0.06, False), 0.045, red, 7, -0.3, 0.6, 28.4, 0.3, 0.06)])
S.add("shrine", [carve(sized(naos(), worn(naos(), 0.02, 3)), 0.07, red, 0.3, 8).R(0.09, 0.5, 0.12).T(-1, -0.12, 1.5), carve(stela(), 0.03, grey, 0.2, 9).R(-P2 + 0.12, 0.9, 0).T(-20, 0.22, -4), stone(1.9, 0.9, 2.4, grey, 3, 0.05).R(0.05, 0.3, 0.1).T(9.5, 0, -0.5), stone(1.5, 0.75, 1.5, red, 4, 0.05).T(16, -0.1, 27), stone(1.5, 0.75, 1.5, red, 5, 0.05).R(0, 0.2, 0.15).T(5, -0.1, 28)])
L = []
for i in range(11): q = r.uniform(0.38, 0.5); L.append(lie(shaft_(q, r.uniform(2, 5.2), grey if i % 3 else red, 40 + i), q, r.uniform(0, 6.28), r.uniform(-12, 27), r.uniform(-32, 30), 0, r.normal(0, 0.03)))
S.add("columns", L + [shaft_(0.45, h, grey, 60 + i, both_ends=False).T(x, 0, z) for i, (x, z, h) in enumerate(((9.6, -9, 1.9), (9.6, 9, 1.1)))] + [capital_(0.42, lime, "papyrus").R(1.2, k, 0.3).T(x, 0.45, z) for k, (x, z) in enumerate(((23, -8), (15.5, -14), (-11, 28)))])
# the harbour: buried ships and hundreds of anchors
S.add("wrecks", [boat(l, l * 0.3, 20 + i).R(0, y, rz).T(x, -0.55, z) for i, (l, x, z, y, rz) in enumerate(((24, 40, -8, 0.12, 0.1), (19, 37, 27, -0.5, -0.08), (21, -34, 18, 0.9, 0.12), (17, -30, -26, 2.2, -0.1)))], "wood")
for k, (h, g) in enumerate(((1, lime), (3, grey), (1, C["black"]))): S.shape(f"anchors_{k}", anchor_(1.0, g, h))
for i in range(95): a = r.uniform(0, 6.28); d = 18 + 38 * math.sqrt(r.random()); S.put(f"anchors_{i % 3}", d * math.cos(a), d * math.sin(a), -0.02, None, r.normal(0, 0.12), r.normal(0, 0.12), r.uniform(0.55, 1.15))
for k in ("greek", "egypt"): S.shape("jars_" + k, jar(k), "artefact"); S.shape("sherds_" + k, jar(k, broken_=0.5, seed=4), "artefact")
for x, z in ((40, -6), (37, 26), (-33, 16), (26, -18), (-19, 8), (3, -30)):
    for i in range(16): S.put(("jars_" if i % 3 else "sherds_") + ("greek", "egypt")[i % 2], x + r.normal(0, 2.8), z + r.normal(0, 2.8), -0.03, None, r.normal(0, 0.15), r.normal(0, 0.2), r.uniform(0.85, 1.15))
S.write(ROOT / "models" / "item" / "Q1607758" / "model.glb", -10, 0.12)
