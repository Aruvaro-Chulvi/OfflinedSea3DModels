"""Maldive Victory (Q1255918) — the wreck of the cargo ship sunk off Hulhulé, Maldives, in 1981, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a general cargo ship built in the early 1970s, about 83 m long: a forecastle, three holds forward with
their hatches and derrick posts, the engine room and a four-deck accommodation block aft with the wheelhouse on top
and a single funnel.

The wreck, after the published descriptions and dive guides (PADI, Divernet, Dive Against Debris): carrying supplies
for the resorts, she struck the reef off the airport island of Hulhulé on the night of 13 February 1981 and sank, her
hull breached above the cargo holds. She sits upright, slightly tilted, in about 35 m, parallel to the house reef,
one of the best-known dives of the Maldives; anchors dropped by vessels working on the bridge to Hulhulé damaged her
wheelhouse and cabins, and sediment from the works settled on her. The exact tilt and heading are approximate.

    python model_sources/Q1255918_maldive_victory.py   -> models/item/Q1255918/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q1255918_ship as G  # noqa: E402

publish(ROOT, "Q1255918", G.wreck, G.sail, depth=-35, seed=1981)
