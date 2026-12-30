"""Antirhodos (Q583052) — the sunken royal island in the eastern harbour of Alexandria, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The place, after the published descriptions (Wikipedia, the European Institute for Underwater Archaeology of Franck
Goddio, the Oxford Centre for Maritime Archaeology, Discovery): a small island in the Portus Magnus, the great
eastern harbour of Ptolemaic Alexandria, with a palace and a temple of Isis; it sank with the royal quarter of the
city after earthquakes and tsunamis from the 4th century AD. Goddio's team has surveyed and excavated it since 1996:
the island's outline, its jetties, a palace of modest size, about 90 by 30 m, with a paved floor, granite columns,
and the remains of the temple of Isis. The statues found here — two sphinxes, one probably of Ptolemy XII, Cleopatra's
father, a statue of a priest of Isis, a colossal head thought to be of Caesarion — have been lifted for study and
exhibition. Here the palace area is drawn, about 110 m across, with the statues as when they were found; the layout, the sizes and the depth are approximate.

    python model_sources/Q583052_antirhodos.py   -> models/item/Q583052/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(1996); r = S.r; red, grey, lime, marble = C["red"], C["grey"], C["lime"], C["marble"]
go = lambda f, h, col, s, *a, **k: laid(carve(f, h, col, 0.3, s), *a, **k)
# the esplanade of the palace, about 90 by 30 m: its edge of big blocks and what is left of its paving
T = []
for a, b, h, s in (((-15, -45), (15, -45), 1.0, -1), ((15, -45), (15, 6), 1.3, 1), ((15, 16), (15, 45), 1.1, 1), ((15, 45), (-15, 45), 0.9, 1), ((-15, 45), (-15, -45), 1.4, -1)): T += wall(a, b, h, 1.2, lime, int(abs(a[0] * 3 + a[1] + b[1] * 5)) + 1, (1.1, 1.9), 0.5, 0.5, 0.4, s)
T += paving(-14, 14, -38, 38, (1.5, 1.5), (lime, tuple(np.array(lime) * 0.82), marble), 6, 0.3, 0.0, 0.03)
T += wall((15.5, 9), (42, 14), 1.3, 1.5, lime, 50, (1.4, 2.2), 0.55, 0.35, 0.4) + wall((15.0, 13), (41.5, 18), 1.1, 1.5, lime, 51, (1.4, 2.2), 0.55, 0.45, 0.4)                  # the jetty: two faces of blocks and its filling
T += heap(60, 28, 13.5, 16, 2.6, 0.9, lime, 52, 0.7) + heap(40, 22, -32, 9, 10, 1.3, lime, 60, 0.6) + heap(40, -24, 28, 8, 12, 1.3, lime, 61, 0.6)
S.add("main", T)
# the colonnade: great shafts of red granite
L = []
for i, z in enumerate(np.arange(-33, 35, 11.0)):
    for j, x in enumerate((-8.0, 8.0)):
        k = (i * 5 + j * 3 + 1) % 5; L.append(base_(0.5, grey if i % 2 else marble).T(x, -0.1, z)); q = 0.5
        if k == 0: L.append(shaft_(q, 4.4, red, i * 9 + j, both_ends=False).T(x, 0.47, z))
        elif k == 1: L.append(shaft_(q, 1.7, grey, i * 9 + j, both_ends=False).T(x, 0.47, z))
        elif k != 4: L.append(lie(shaft_(q, r.uniform(3.4, 6.2), red, i * 9 + j), q, r.normal(0.2, 0.7) + (math.pi if j else 0), x + (1.6 if j else -1.6), z + 1.2, 0.02, 0.02))
for i in range(6): q = r.uniform(0.35, 0.5); L.append(lie(shaft_(q, r.uniform(1.8, 4), (grey, marble)[i % 2], 90 + i, 24 * (i % 2)), q, r.uniform(0, 6.28), r.uniform(-28, 30), r.uniform(-40, 40)))
for i, (x, z) in enumerate(((-4, -16), (5, 7), (10.5, 27), (-11, 20), (3, -30))): L.append(capital_(0.46, marble).R(r.uniform(0.6, 1.9), r.uniform(0, 6), 0.2).T(x, 0.5, z))
S.add("columns", L)
# the little temple of Isis: its walls, and before it the priest with the jar of Osiris between his two sphinxes
S.add("temple", [m for a, b, h, s in (((-40, -12), (-27, -12), 1.7, 1), ((-40, -12), (-40, 0), 1.5, 2), ((-40, 0), (-27, 0), 1.3, 3), ((-27, -12), (-27, -8.4), 1.0, 4), ((-27, -3.6), (-27, 0), 0.9, 5)) for m in wall(a, b, h, 0.95, lime, 70 + s, (0.8, 1.4), 0.45, 0.45, 0.4)] + paving(-39.2, -27.6, -11.4, -0.6, (0.9, 0.9), (marble, lime), 8, 0.22) + heap(18, -34, -9, 3, 2, 0.8, red, 72, 0.4))
sx = sphinx(2.9); S.add("statues", [carve(sx, 0.045, C["black"], 0.3, 2).R(0, 1.45, 0.04).T(-23.6, 0.03, -8.6), carve(sx, 0.045, grey, 0.3, 3).R(0.03, 1.7, -0.05).T(-23.6, 0.03, -3.4), carve(queen(2.1, True), 0.035, C["black"], 0.3, 4).R(0, P2, 0.05).T(-23.9, -0.08, -6)])
h = face((0, 0.75, 0), 1.0, True); h.size = ((-0.65, -0.4, -0.7), (0.65, 1.45, 0.7)); K = king(5.0)
S.add("colossus", [go(h, 0.03, grey, 5, 0.7, 4.5, 14, 0.15, 0.1, pitch=0.2), go(broken(K, 2.2, 6, 0.1), 0.06, grey, 6, 2.0, 1.5, 21.5, 0.1), stone(1.3, 1.7, 1.3, red, 7, 0.04).R(0.1, 0.4, 0.06).T(-3, -0.2, 3)])
S.add("wreck", [boat(25, 7.5, 11).R(0, 0.35, 0.1).T(33, -0.55, 36)], "wood")
for k in ("greek", "roman"): S.shape("jars_" + k, jar(k), "artefact"); S.shape("sherds_" + k, jar(k, broken_=0.5, seed=4), "artefact")
for x, z in ((33, 34), (24, 4), (-21, -20), (-31, 8), (20, -20)):
    for i in range(16): S.put(("jars_" if i % 3 else "sherds_") + ("greek", "roman")[i % 2], x + r.normal(0, 2.6), z + r.normal(0, 2.6), -0.03, None, r.normal(0, 0.15), r.normal(0, 0.2), r.uniform(0.85, 1.15))
S.write(ROOT / "models" / "item" / "Q583052" / "model.glb", -6, 0.12, lighten=0.003)
