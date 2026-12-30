"""
Kick 'em Jenny (off Grenada): the summit crater of the most active submarine volcano of the Caribbean, about 330 m across and 80 m deep.
Walls of lava and scree, spurs and a notched rim, blocks of lava, and on the floor low mounds stained by iron and sulphur where gas and
warm water seep out. The relief of the walls and the place of each vent are approximate.

    python model_sources/Q1740807_kick_em_jenny.py   -> models/item/Q1740807/model.glb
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

OUT = ROOT / "models" / "item" / "Q1740807"
def meta(**k): f = OUT / "meta.json"; m = json.loads(f.read_text("utf8")); m.update(k); f.write_bytes(json.dumps(m, ensure_ascii=False, indent=1).encode("utf8"))

S = Site(1939); r = S.r; LAVA, ASH = (0.27, 0.24, 0.22), (0.4, 0.36, 0.3)
rim = lambda a: 5.5 * np.sin(a + 0.6) + 3.0 * np.sin(3 * a + 2) - 9 * np.exp(-((np.mod(a - 1.1 + 3.14, 6.283) - 3.14) / 0.28) ** 2)
def bend(a, R, y): return R * (1 + 0.035 * np.sin(2 * a + 1) + 0.03 * np.sin(5 * a)), y + rim(a) * sstep(-70, -5, y) * sstep(205, 175, R)
PROF = [(206, -1.5), (190, 3), (176, 7.5), (168, 8.5), (162, 4), (156, -8), (147, -16), (134, -27), (122, -38), (112, -52), (98, -64), (84, -73), (70, -78.5)]
W = well(PROF, 19, 2.35, LAVA, lobes=0.06, ribs=7.0, beds=2.2, rough=2.6, bend=bend); S.add("main", stained(W, 20, [ASH, (0.42, 0.24, 0.12), (0.5, 0.42, 0.2)], 0.022, ((0.45, 0.62), (0.63, 0.74), (0.7, 0.78))), "rock")
F = floor_(80, -78.2, 21, 2.5, ASH, 3.0); S.add("crater_floor", stained(F, 22, [LAVA, (0.55, 0.3, 0.12), (0.72, 0.68, 0.56)], 0.03), "rock")
for k in range(4): S.shape(f"lava_blocks_{k}", block((3.4, 2.2, 1.3, 0.7)[k], (0.3, 0.27, 0.24), 80 + k, 0.75, (0.48, 0.33, 0.21, 0.13)[k]), "rock")
Yf = lambda x, z: float(F.v[np.argmin((F.v[:, 0] - x) ** 2 + (F.v[:, 2] - z) ** 2), 1])
for k in range(520):
    a = r.uniform(0, 6.283); q = r.random(); R = r.uniform(5, 78) if q < 0.4 else r.uniform(80, 150) if q < 0.7 else r.uniform(163, 185); x, z = R * math.sin(a), R * math.cos(a); d = np.argmin((W.v[:, 0] - x) ** 2 + (W.v[:, 2] - z) ** 2); S.put(f"lava_blocks_{int(r.choice(4, p=(0.1, 0.2, 0.3, 0.4)))}", x, z, Yf(x, z) if R < 78 else W.v[d, 1], rx=r.normal(0, 0.4), rz=r.normal(0, 0.4), s=r.uniform(0.6, 1.5), on=False)
V = []
for k in range(3): m, _ = chimney((1.6, 1.1, 0.8)[k], (0.8, 0.6, 0.45)[k], "sulphide", 90 + k, (0.07, 0.06, 0.05)[k], 6, 0.12); m.c = np.clip(m.c * 1.25 + (0.06, 0.03, 0), 0, 1); S.shape(f"vents_{k}", m, "rock")
for cx, cz, n, s in ((-22, 18, 16, 7), (30, -12, 13, 6), (4, -42, 10, 5), (-44, -20, 8, 4)):
    for k in range(n): x, z = cx + r.normal(0, s), cz + r.normal(0, s); y = Yf(x, z); q = r.uniform(0.8, 1.7); S.put(f"vents_{r.integers(3)}", x, z, y - 0.05, s=q, on=False); V.append([round(float(x), 1), round(y + 1.2 * q, 1), round(float(z), 1)])
S.write(OUT / "model.glb", -185, sand=False, lighten=0.05); meta(hole={"r": 172, "floor": -80}, vents={"at": V[::2][:24], "white": True, "scale": 14})
