"""
Aqaba Underwater Military Museum (Jordan, 2019): nineteen army machines sunk whole on purpose, set out on the sand beside the
coral as if they were on the march. Chieftain tanks lead; behind them come Scorpion light tanks, Ferret scout cars, two M42
anti-aircraft tanks, troop carriers with their ramp down, a Samaritan ambulance, a crane lorry, a lorry and two Cobra helicopters.
The kinds are the ones that divers' accounts name; how many there are of each and their exact places are approximate.

    python model_sources/L2_aqaba_military_museum.py   -> models/item/L2/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403
import hollowkit as H  # noqa: E402

S = Site(2019); r = S.r; sand, olive = (0.5, 0.43, 0.31), (0.29, 0.31, 0.2)
for n, m in (("tanks", H.chieftain(sand, 0.12)), ("light_tanks", H.cvrt("scorpion", sand, -0.3)), ("scout_cars", H.ferret(sand, 0.4)), ("ambulance", H.cvrt("samaritan", (0.55, 0.5, 0.4))), ("anti_aircraft", H.duster(olive, 0.35)), ("troop_carriers", H.m113(olive)), ("crane_lorry", H.lorry((0.42, 0.38, 0.27))), ("lorry", H.lorry(sand, False)), ("main", H.cobra())): S.shape(n, m, "metal")
P = [("tanks", -11, 52, 0.12), ("tanks", 2, 58, -0.05), ("tanks", 15, 51, -0.16), ("tanks", -18, 36, 0.05), ("light_tanks", -5, 40, 0.1), ("light_tanks", 9, 38, -0.12), ("tanks", 21, 33, -0.05), ("scout_cars", 1.5, 27, 0.25), ("scout_cars", -14, 20, -0.2), ("anti_aircraft", -6, 14, 0.18), ("anti_aircraft", 17, 13, -0.3), ("main", 5, 2, 0.35), ("troop_carriers", -15, 1, 0.05), ("troop_carriers", 19, -7, -0.14), ("ambulance", -5, -14, 0.22), ("crane_lorry", 9, -23, -0.1), ("lorry", -14, -26, 0.15), ("light_tanks", 20, -33, 0.3), ("main", -3, -42, -0.5)]
SIZE = dict(tanks=(1.9, 3.7), light_tanks=(1.2, 2.4), scout_cars=(1.0, 1.8), ambulance=(1.2, 2.5), anti_aircraft=(1.7, 2.9), troop_carriers=(1.5, 2.7), crane_lorry=(1.6, 3.7), lorry=(1.4, 3.7), main=(1.1, 1.6))
def ground(x, z):
    """A gentle slope with ripples, and the drift that the current leaves against each machine."""
    x, z = np.asarray(x, float), np.asarray(z, float); p = np.c_[x.ravel(), 0 * x.ravel(), z.ravel()]; y = 0.05 + 0.5 * (fbm(p, 0.05, 5, 3).reshape(x.shape) - 0.35)
    for n, a, b, w in P: u, v = (x - a) * math.cos(w) - (z - b) * math.sin(w), (x - a) * math.sin(w) + (z - b) * math.cos(w); hx, hz = SIZE[n]; d = np.hypot(np.maximum(np.abs(u) - hx, 0), np.maximum(np.abs(v) - hz, 0)); y = y + 0.24 * np.exp(-(d / 1.1) ** 2) * (0.6 + 0.8 * fbm(p, 0.4, 9, 2).reshape(x.shape))
    return y * sstep(82, 60, np.hypot(x * 1.7, z)) - 0.12 * sstep(60, 84, np.hypot(x * 1.7, z))
for n, x, z, w in P: S.put(n, x, z, -0.27, w, r.normal(0, 0.025), r.normal(0, 0.03))
# the heads of old coral that stand round about, thicker towards the reef on one side
K = [crag(r.uniform(0.7, 1.5), C["reef"], 30 + i, r.uniform(0.6, 0.95), 0.17) for i in range(6)]
for i, k in enumerate(K): S.shape(f"coral_rocks_{i}", k, "rock")
n = 0
while n < 90:
    x, z = r.uniform(-34, 34), r.uniform(-62, 66)
    if min(math.hypot(x - q[1], z - q[2]) for q in P) < 6.5 or r.random() > 0.15 + 0.85 * sstep(8, 30, x): continue
    S.put(f"coral_rocks_{r.integers(6)}", x, z, -0.15, None, r.normal(0, 0.2), r.normal(0, 0.2), r.uniform(0.3, 1.25)); n += 1
S.add("reef", [crag(r.uniform(1.8, 2.8), C["reef"], 60 + i, 0.75, 0.55).T(29 + r.normal(0, 3), -0.3, -48 + 13.5 * i) for i in range(8)], "rock")
S.write(ROOT / "models" / "item" / "L2" / "model.glb", -22, 0.1, ground=ground)
