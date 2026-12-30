"""
Dean's Blue Hole (Long Island, Bahamas): a round mouth 25-35 m across in a few metres of water, a funnel of sand spilling over its lip,
and from 20 m down a chamber some 100 m wide that falls to 202 m. A cliff of limestone rings it on the landward side. The shape of the
chamber and of the cliff is approximate.

    python model_sources/Q1181185_deans_blue_hole.py   -> models/item/Q1181185/model.glb
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403
from reliefkit import *  # noqa: E402,F403

OUT = ROOT / "models" / "item" / "Q1181185"
def meta(**k): f = OUT / "meta.json"; m = json.loads(f.read_text("utf8")); m.update(k); f.write_bytes(json.dumps(m, ensure_ascii=False, indent=1).encode("utf8"))

S = Site(1181); r = S.r
PROF = [(21, 0.25), (16.5, -0.6), (15, -3), (14.6, -8), (15.5, -13), (17, -16.5), (22, -19), (31, -21.5), (40, -25), (46, -31), (49, -42), (50, -58), (49, -85), (50, -110), (47, -140), (48, -165), (44, -185), (38, -198), (34, -202.5)]
S.add("main", well(PROF, 11, 1.75, (0.6, 0.57, 0.49), lobes=0.07, ribs=2.0, beds=1.6), "rock"); S.add("hole_floor", floor_(44, -201.8, 5, 2.6, (0.62, 0.58, 0.49), 2.0), "rock")
# the foot of the cliff on the landward side: a wall of eaten limestone, drawn only up to just below the surface
def cliff(p): a = np.arctan2(p[:, 0], -p[:, 2]); R = np.hypot(p[:, 0], p[:, 2]); top = 2.7 * (1 - (np.abs(a) / 1.5) ** 3) + 1.6 * (fbm(p, 0.09, 4, 3) - 0.5); d = np.maximum(np.abs(R - 29) - 5.5 + 0.12 * np.maximum(p[:, 1], -1), p[:, 1] - top); return np.maximum(d, (np.abs(a) - 1.45) * 18) - 3.4 * (fbm(p, 0.16, 5, 4) - 0.5) - 1.2 * (0.5 - np.abs(noise3(p, 0.35, 6) * 2 - 1)) + 0.7 * np.exp(-((p[:, 1] - 1.2) / 0.8) ** 2)
S.add("cliff", tint(sculpt(cliff, (-38, -1.5, -38), (38, 8.5, 9), 0.6, (0.55, 0.52, 0.45)), 0.5, 0.5, 6), "rock")
for k in range(3): S.shape(f"blocks_{k}", block((1.8, 1.1, 0.6)[k], (0.55, 0.52, 0.45), 60 + k, 0.7), "rock")
for k in range(70): a = 3.14 + r.normal(0, 0.8); R = r.uniform(19, 25); S.put(f"blocks_{r.integers(3)}", R * math.sin(a), R * math.cos(a), 0.2, rx=r.normal(0, 0.3), s=r.uniform(0.5, 1.2))
for k in range(130): a, R = r.uniform(0, 6.283), 36 * math.sqrt(r.random()); S.put(f"blocks_{r.integers(3)}", R * math.sin(a), R * math.cos(a), -201.5, rx=r.normal(0, 0.3), s=r.uniform(0.7, 1.9), on=False)
def sand(x, z): R = np.hypot(x, z); return 0.55 - 1.3 * sstep(22, 16, R) - 0.85 * sstep(44, 62, R) + 0.25 * (fbm(np.c_[x, 0 * x, z], 0.12, 8, 3) - 0.5)
g = np.linspace(-70, 70, 90); lid = mound(sand, 70, 1.4, (0.8, 0.75, 0.62), edge=5); c = lid.v[lid.f].mean(1); R = np.hypot(c[:, 0], c[:, 2]); lid.f = lid.f[(R > 17) & (R < 69)]; S.lay("sediment", lid, "sediment")
S.write(OUT / "model.glb", -5, sand=False, lighten=0.04); meta(hole={"r": 53, "floor": -202})
