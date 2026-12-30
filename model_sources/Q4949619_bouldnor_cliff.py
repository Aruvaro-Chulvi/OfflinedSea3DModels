"""Bouldnor Cliff (Q4949619) — the drowned Mesolithic landscape off the Isle of Wight, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The place, after the published descriptions (Wikipedia, the Maritime Archaeology Trust, Smithsonian, Current
Archaeology): about 8,000 years ago the Solent was a river valley; as the sea rose after the Ice Age it drowned the
forest and the camps on its banks. Off Bouldnor, 1 km east of Yarmouth, an underwater cliff of peat and clay at about
11 m is the edge of that old land surface, eroding year by year: the trunks and stumps of oaks stick out of it, and
the Trust's divers have found worked flints (the first in 1999, thrown out of its burrow by a lobster), hearths,
worked wood and, in 2019, a platform of more than 60 split and trimmed timbers — possibly where log boats were built —
which was lifted for conservation because the site is wearing away. Here a stretch of the drowned cliff is drawn,
about 80 m long; its shape is approximate.

    python model_sources/Q4949619_bouldnor_cliff.py   -> models/item/Q4949619/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(1999); r = S.r; peat, clay_, oak = (0.24, 0.19, 0.14), (0.44, 0.44, 0.4), (0.3, 0.23, 0.16)
# the cliff: 80 m long, some 5 m high, layers of peat and clay that stick out or are worn back; behind, it slopes away
def cliff(p):
    x, y, z = p.T; e = 4.5 * (fbm(np.c_[x, 0 * x, 0 * x], 0.06, 3, 3) - 0.5) + 1.6 * (fbm(np.c_[x, 0 * x, 0 * x], 0.35, 5, 2) - 0.5); lay = 0.55 * np.sin(y * 2.6 + 0.8 * np.sin(x * 0.12)) + 1.2 * sstep(2.6, 3.3, y) - 0.9 * sstep(1.2, 1.9, y) * sstep(2.9, 2.5, y); face = z - (e + lay + 0.34 * (4.6 - y)) + 2.3 * (fbm(p * [1, 1.5, 1], 0.42, 7, 5) - 0.5) + 0.55 * np.abs(fbm(np.c_[x, 0.25 * y, 0 * z], 0.9, 12, 3) - 0.5) * 2 - 0.16 * (np.sin(y * 11 + 3 * fbm(p, 0.3, 4, 2)) > 0.35); top = y - (4.7 - 0.0085 * np.clip(-z, 0, 99) ** 2) - 0.5 * (fbm(np.c_[x, 0 * y, z], 0.25, 9, 3) - 0.5) + 5 * sstep(28, 42, np.abs(x)) ** 2
    return np.maximum(face * 0.8, top * 0.8)
m = sculpt(cliff, (-43, -0.9, -24.5), (43, 5.9, 8.5), 0.27); y = m.v[:, 1] + 0.25 * np.sin(m.v[:, 0] * 0.2); k = (sstep(2.45, 2.65, y) * sstep(3.75, 3.5, y))[:, None]; m.c = np.array(clay_) * (1 - k) + np.array(peat) * k; k2 = (sstep(0.9, 1.0, y) * sstep(1.35, 1.25, y))[:, None]; m.c = m.c * (1 - k2) + np.array(peat) * 1.3 * k2; tint(m, 0.4, 0.7)
S.add("main", m, "rock"); S.add("fallen", [stone(q, q * r.uniform(0.5, 0.9), q * r.uniform(0.7, 1.4), clay_ if i % 2 else peat, 40 + i, 0.07 * q, 0.09 * q).R(r.normal(0, 0.35), r.uniform(0, 6), r.normal(0, 0.35)).T(r.uniform(-32, 32), -0.12 * q, 5.6 + abs(r.normal(0, 2.0))) for i in range(60) for q in (r.uniform(0.35, 1.5),)], "rock")
# the oaks: trunks that lie at the foot, stick out of the peat or stand as stumps on the ledge
T = [tree(9.5, 0.42, oak, 1).R(0.0, 1.9, 0).T(-16, 0.1, 9.5), tree(7, 0.34, oak, 2).R(0, -1.2, 0).T(12, 0.1, 9.0), tree(8, 0.36, oak, 3, False, 6).R(0.06, 0.35, 0).T(3, 2.75, -2.5), tree(6, 0.3, oak, 4, False, 4).R(0.16, -0.5, 0).T(-9, 2.8, -1.8), tree(6.5, 0.28, oak, 5, False, 4).R(0.1, 0.2, 0).T(18, 2.7, -2.0), tree(11, 0.45, oak, 6).R(0, 1.45, 0).T(20, 0.1, 13), tree(5, 0.26, oak, 7, False, 5).R(0.3, 0.9, 0).T(-24, 2.6, -1.0)]
T += [tree(1.0, 0.42, oak, 20 + i, True, 0).R(-P2, 0, 0).T(x, y0, z) for i, (x, y0, z) in enumerate(((-4, 4.2, -5), (8, 4.3, -6.5), (-19, 4.1, -7), (24, 3.9, -5), (-12, 0.3, 7), (6, 0.3, 11)))]
S.add("trees", T, "wood")
# the platform of split timbers, trimmed by people some 8,000 years ago; the hearth and the flints beside it
W = [stone(r.uniform(0.22, 0.42), 0.09, r.uniform(1.6, 3.4), tuple(np.array(oak) * r.uniform(0.8, 1.3)), 200 + i, 0.02, 0.05).R(r.normal(0, 0.03), P2 * (i % 3 == 0) + r.normal(0, 0.12), r.normal(0, 0.05)).T(-1.5 + 0.33 * (i % 13) + r.normal(0, 0.1), 0.05 + 0.09 * (i % 3 == 0) + 0.05 * (i // 13 % 2), 7.6 + 1.7 * (i // 13) + r.normal(0, 0.2)) for i in range(39)] + [stone(0.09, 0.8, 0.09, oak, 300 + i, 0.01, 0.02).R(r.normal(0, 0.15), 0, r.normal(0, 0.15)).T(-2.3 + 0.9 * i, -0.2, 6.5 + 5.4 * (i % 2)) for i in range(7)]
S.add("platform", W, "wood"); S.lay("hearth", [lathe([(0, 0.06), (0.35, 0.05), (0.6, 0.0), (0.66, -0.05)], (0.1, 0.085, 0.075), seg=18).T(5.2, 0.02, 9.2)], "dark")
S.shape("burnt_stones", boulder(0.11, (0.5, 0.42, 0.37), 5, 0.7, 0.05)); S.shape("flints", Mesh([(-0.018, 0, -0.05), (0.018, 0, -0.045), (0.024, 0.0, 0.01), (0.004, 0, 0.06), (-0.02, 0, 0.012), (0.0, 0.011, -0.04), (0.002, 0.012, 0.03)], [(0, 5, 1), (1, 5, 6), (1, 6, 2), (2, 6, 3), (3, 6, 4), (4, 6, 5), (4, 5, 0), (0, 1, 2), (0, 2, 4), (2, 3, 4)], (0.2, 0.2, 0.22)), "artefact")
for i in range(16): a = 6.283 * i / 16; S.put("burnt_stones", 5.2 + 0.62 * math.cos(a) * r.uniform(0.85, 1.15), 9.2 + 0.62 * math.sin(a), 0.02)
for i in range(90): S.put("flints", r.normal(2, 4), 9.5 + r.normal(0, 1.6), 0.012, None, 0, r.normal(0, 0.2), r.uniform(0.8, 1.9))
S.turn(math.pi); S.write(ROOT / "models" / "item" / "Q4949619" / "model.glb", -11, 0.12, lighten=0.03)
