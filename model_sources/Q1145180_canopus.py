"""Canopus (Q1145180) — the sunken city at the mouth of the Canopic Nile in Aboukir Bay, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The place, after the published descriptions (Wikipedia, the European Institute for Underwater Archaeology of Franck
Goddio, Archaeology magazine, The Art Newspaper): a city famous in antiquity for its temple of Serapis and its
festivals, west of Thonis-Heracleion; like it, it slid into the sea after earthquakes and the liquefaction of the
Nile clay. Goddio's team identified its submerged eastern part in 1999, in shallow, murky water a little off Abu Qir:
the foundations of a great building almost certainly the Serapeum — a masonry wall about 103 m long and 3 m wide —
with columns, capitals and the fragments of statues around it. The great pieces (a marble head of Serapis, sphinxes)
have been raised; in August 2025 the Egyptian authorities lifted more statues from the bay. Here the Serapeum area is
drawn, about 110 m across, with the statues as when they were found; the layout, the sizes and the depth are approximate.

    python model_sources/Q1145180_canopus.py   -> models/item/Q1145180/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(1999); r = S.r; red, grey, lime, marble = C["red"], C["grey"], C["lime"], C["marble"]
go = lambda f, h, col, s, *a, **k: laid(carve(f, h, col, 0.3, s), *a, **k)
# the long wall, some 103 m by 3 m, and the rooms leaning on it
T = wall((-8, -51), (-8, 51), 1.9, 2.6, lime, 1, (1.2, 2.0), 0.6, 0.5, 0.35, 1)
for z, x1, h in ((-34, 17, 1.2), (-12, 20, 1.6), (10, 20, 1.4), (33, 15, 1.1)): T += wall((-6.5, z), (x1, z), h, 0.95, lime, int(abs(z)) + 3, (0.9, 1.5), 0.45, 0.55, 0.4)
T += wall((20, -12), (20, 10), 1.2, 0.95, lime, 77, (0.9, 1.5), 0.45, 0.6, 0.4) + paving(-6.4, 19.3, -11.3, 9.3, (1.05, 1.05), (marble, lime, tuple(np.array(marble) * 0.8)), 5, 0.24)
S.add("main", T + heap(45, 4, 22, 9, 9, 1.0, lime, 21, 0.7) + heap(35, 8, -23, 9, 8, 1.0, lime, 22, 0.6))
# two rows of columns in the great room: some still standing, the others on the floor
L = []
for i, z in enumerate((-8.5, -3.5, 1.5, 6.5)):
    for j, x in enumerate((-1.0, 13.0)):
        L.append(base_(0.42, marble).T(x, -0.12, z)); k = (i * 2 + j * 3) % 4
        if k == 0: L.append(shaft_(0.42, 4.6, grey, i * 9 + j, 0, 0.1, both_ends=False).T(x, 0.36, z)); L.append(capital_(0.38, marble).T(x, 4.92, z))
        elif k == 1: L.append(shaft_(0.42, 2.3, red, i * 9 + j, both_ends=False).T(x, 0.36, z))
        else: L.append(lie(shaft_(0.42, r.uniform(2.6, 4.4), red if k == 2 else grey, i * 9 + j), 0.42, (-1) ** j * 1.3 + r.normal(0, 0.3), x + (3 if j == 0 else -3.2), z + r.normal(0, 0.6)))
for i in range(9): q = r.uniform(0.34, 0.5); L.append(lie(shaft_(q, r.uniform(1.6, 4), (grey, red, marble)[i % 3], 90 + i, 20 if i % 3 == 2 else 0), q, r.uniform(0, 6.28), r.uniform(-22, 26), r.uniform(-46, 46)))
for i, (x, z) in enumerate(((5, 3.5), (9.5, -6.5), (3, 18), (15, -20), (-15, 6))): L.append(capital_(0.42, marble).R(r.uniform(0.6, 1.7), r.uniform(0, 6), 0.2).T(x, 0.45, z))
S.add("columns", L)
head = face((0, 0.75, 0), 1.0, False, "beard"); head.size = ((-0.7, -0.35, -0.75), (0.7, 1.95, 0.85)); sx = sphinx(2.6)
S.add("statues", [carve(head, 0.021, marble, 0.3, 1).R(0.12, -0.45, 0.14).T(4.5, 0.02, -2.0), carve(sx, 0.045, grey, 0.3, 2).R(0.05, 0.7, 0.1).T(16, -0.1, 3), carve(broken(sx, 1.05, 3, 0.05), 0.045, red, 0.3, 3).R(0, 2.6, 0.12).T(15.5, -0.1, -7), go(broken(queen(3.2), 2.2, 4, 0.06), 0.045, C["black"], 4, -0.6, 8, 5.5, -0.2), go(broken(king(3.4), 1.4, 5, 0.06, False), 0.045, grey, 5, 2.0, 1.5, -23.5, 0.2)])
S.shape("anchors", anchor_(1.0, lime, 3)); S.shape("jars", jar("roman"), "artefact"); S.shape("jars_greek", jar("greek"), "artefact"); S.shape("sherds", jar("roman", broken_=0.55, seed=4), "artefact")
for i in range(34): a = r.uniform(0, 6.28); d = 24 + 30 * r.random(); S.put("anchors", d * math.cos(a) * 0.8, d * math.sin(a), -0.02, None, r.normal(0, 0.12), r.normal(0, 0.12), r.uniform(0.5, 1.05))
for x, z in ((25, -2), (12, 26), (-15, -20), (-16, 30), (24, -30)):
    for i in range(15): S.put(("jars", "jars_greek", "sherds")[i % 3], x + r.normal(0, 2.4), z + r.normal(0, 2.4), -0.03, None, r.normal(0, 0.15), r.normal(0, 0.2), r.uniform(0.85, 1.15))
S.write(ROOT / "models" / "item" / "Q1145180" / "model.glb", -6, 0.12, lighten=0.003)
