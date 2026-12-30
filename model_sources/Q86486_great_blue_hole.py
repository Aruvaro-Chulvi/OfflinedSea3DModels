"""
Great Blue Hole (Belize): 318 m across and about 124 m deep in the lagoon of Lighthouse Reef. Sheer walls of limestone in beds, the
cavern under the ledge at 33-48 m with its great stalactites, some leaning a few degrees, the ledges at 21, 49 and 91 m and the floor of
silt and fallen blocks. The shape of the walls and the place of each stalactite are approximate.

    python model_sources/Q86486_great_blue_hole.py   -> models/item/Q86486/model.glb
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

OUT = ROOT / "models" / "item" / "Q86486"
def meta(**k): f = OUT / "meta.json"; m = json.loads(f.read_text("utf8")); m.update(k); f.write_bytes(json.dumps(m, ensure_ascii=False, indent=1).encode("utf8"))

S = Site(1971); r = S.r
PROF = [(178, -1.2), (168, 0.5), (161, 0.9), (155, -0.6), (151, -6), (149, -14), (150, -20.5), (145, -21.5), (143, -27), (143, -33.5), (149, -35), (156, -36.5), (160, -39), (161, -44), (158, -47.5), (149, -49), (142, -50), (139, -56), (133, -66), (123, -80), (116, -90), (109, -91.5), (104, -100), (93, -112), (82, -121), (74, -124.5)]
S.add("main", well(PROF, 7, 2.25), "rock"); S.add("hole_floor", floor_(84, -123.8, 3, 3.4), "rock")
for k in range(4): S.shape(f"stalactites_{k}", stalactites((0.75, 0.6, 0.5, 0.35)[k], (9.5, 7.0, 5.0, 3.0)[k], 20 + k, n=(4, 5, 5, 6)[k]), "rock")
for a in np.r_[r.uniform(0, 6.283, 150), np.concatenate([c + r.normal(0, 0.09, 14) for c in np.arange(8) * 0.785 + 0.2])]:
    R = r.uniform(147, 156.5); k = int(r.choice(4, p=(0.16, 0.24, 0.3, 0.3))); y = np.interp(R, (143, 149, 156, 160), (-33.5, -35, -36.5, -39)); S.put(f"stalactites_{k}", R * math.sin(a), R * math.cos(a), y + 0.9, rx=math.radians(5) + r.normal(0, 0.02), yaw=0.6, s=r.uniform(0.7, 1.15), on=False)
for k in range(3): S.shape(f"reef_rocks_{k}", crag((1.9, 1.3, 0.8)[k], (0.52, 0.47, 0.38), 40 + k, 0.6), "rock"); S.shape(f"fallen_blocks_{k}", block((2.6, 1.6, 0.9)[k], (0.5, 0.47, 0.4), 50 + k, 0.7), "rock")
for a in r.uniform(0, 6.283, 330): R = 163 + abs(r.normal(0, 6)); S.put(f"reef_rocks_{r.integers(3)}", R * math.sin(a), R * math.cos(a), 0.3, s=r.uniform(0.6, 1.5), on=False)
for a in r.uniform(0, 6.283, 150): R = r.uniform(52, 84); S.put(f"fallen_blocks_{r.integers(3)}", R * math.sin(a), R * math.cos(a), -123.6 + max(0, R - 74) * 0.3, rx=r.normal(0, 0.3), s=r.uniform(0.6, 1.4), on=False)
for a in r.uniform(0, 6.283, 90): R = r.uniform(150, 157); S.put(f"fallen_blocks_{1 + r.integers(2)}", R * math.sin(a), R * math.cos(a), -47.9, s=r.uniform(0.4, 0.9), on=False)
S.write(OUT / "model.glb", -5, sand=False, lighten=0.04); meta(hole={"r": 163, "floor": -125})
