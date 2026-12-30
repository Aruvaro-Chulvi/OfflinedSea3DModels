"""
Loki's Castle (Arctic mid-ocean ridge): one of its two mounds of sulphides, some 180 m across and 25 m high, with four black smokers up to
13 m tall in full flow, dead and fallen chimneys, crusts of rust and pale mats, and low chimneys of barite on its flank. The shape of the
mound and of each chimney is approximate.

    python model_sources/Q6668666_lokis_castle.py   -> models/item/Q6668666/model.glb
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

OUT = ROOT / "models" / "item" / "Q6668666"
def meta(**k): f = OUT / "meta.json"; m = json.loads(f.read_text("utf8")); m.update(k); f.write_bytes(json.dumps(m, ensure_ascii=False, indent=1).encode("utf8"))

S = Site(6668); r = S.r
def hill(x, z): p = np.c_[x, 0 * x, z]; R = np.hypot(x * 0.9, z * 1.08); return 23 * np.exp(-(R / 37) ** 2.2) + 5 * np.exp(-((x + 40) ** 2 + (z - 24) ** 2) / 320) + (5.0 * (fbm(p, 0.045, 5, 4) - 0.45) + 1.4 * (0.5 - np.abs(noise3(p, 0.13, 6) * 2 - 1))) * sstep(94, 62, R) - 0.5 * sstep(78, 98, R)
M = mound(hill, 104, 1.25, (0.27, 0.23, 0.2)); S.add("mound", stained(M, 7, [(0.42, 0.26, 0.14), (0.55, 0.4, 0.2), (0.72, 0.71, 0.66)], 0.05, ((0.45, 0.6), (0.6, 0.7), (0.66, 0.73))), "rock")
y0 = lambda x, z: float(hill(np.array([float(x)]), np.array([float(z)]))[0]); V = []; T = ((2, 0, 13.0, 1.7, 7), (-7.5, 6, 9.5, 1.4, 6), (9, 8.5, 8.0, 1.2, 5), (-3, -11, 11.0, 1.5, 6))
for i, (x, z, h, R, n) in enumerate(T): m, t = chimney(h, R, "sulphide", 11 + i, h / 88, n, 0.045); b = y0(x, z) - 0.35; m.T(x, b, z); S.add("main" if i == 0 else f"smoker_{i}", m, "rock"); V += [[round(float(q), 2) for q in p + (x, b, z)] for p in t[:3 if i == 0 else 2]]
for k in range(4): S.shape(f"chimneys_{k}", chimney((5.0, 3.4, 2.2, 1.3)[k], (0.75, 0.6, 0.45, 0.32)[k], "sulphide", 30 + k, (0.15, 0.11, 0.085, 0.06)[k], 4, 0.08)[0], "rock")
for k in range(3): m = chimney((0.9, 0.65, 0.4)[k], (0.16, 0.13, 0.1)[k], "carbonate", 50 + k, (0.03, 0.025, 0.018)[k], 3, 0.08)[0]; m.c = m.c * (1.0, 0.96, 0.86); S.shape(f"barite_chimneys_{k}", m, "rock"); S.shape(f"sulphide_blocks_{k}", block((1.5, 0.8, 0.45)[k], (0.3, 0.22, 0.16), 60 + k, 0.75), "rock")
for k in range(130): a, R = r.uniform(0, 6.283), abs(r.normal(0, 21)) + 4; x, z = R * math.sin(a), R * math.cos(a); down = r.random() < 0.28; S.put(f"chimneys_{int(r.choice(4, p=(0.16, 0.24, 0.3, 0.3)))}", x, z, y0(x, z) + (0.35 if down else -0.12), rx=1.45 if down else r.normal(0, 0.06), s=r.uniform(0.6, 1.3), on=False)
for k in range(110): x, z = 52 + r.normal(0, 7), -14 + r.normal(0, 7); S.put(f"barite_chimneys_{r.integers(3)}", x, z, y0(x, z) - 0.03, s=r.uniform(0.7, 1.4), on=False)
for k in range(520): a, R = r.uniform(0, 6.283), 84 * math.sqrt(r.random()); x, z = R * math.sin(a), R * math.cos(a); S.put(f"sulphide_blocks_{int(r.choice(3, p=(0.2, 0.35, 0.45)))}", x, z, y0(x, z), rx=r.normal(0, 0.4), s=r.uniform(0.5, 1.5), on=False)
S.write(OUT / "model.glb", -2350, sand=False, lighten=0.04); meta(vents={"at": V, "white": False, "scale": 55})
