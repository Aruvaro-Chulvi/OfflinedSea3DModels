"""Shinkoku Maru (Q2279126) — the wreck of the Japanese tanker sunk in Chuuk (Truk) Lagoon in 1944, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a fast tanker completed in 1940, about 152 m long and 20 m in the beam, taken over by the Imperial Japanese
Navy as a fleet oiler: a forecastle with a gun, the long low tank deck with its catwalk, the bridge island amidships,
and the engine room under the poop aft with the funnel, the lifeboats and a gun on the stern.

The wreck, after the published descriptions and dive guides (Divernet, Scuba Diving, Pacific Wrecks, Dive3D): she
was sunk by US carrier aircraft in Operation Hailstone, 17-18 February 1944. She sits upright on the bottom of the
lagoon at about 38-39 m near the propeller, her deck at some 15-20 m and the top of the bridge at about 11 m; her
masts and superstructure are thickly covered with soft corals and anemones (the model is left bare: Offlined draws
the life), and her engine room is one of the most famous in the lagoon. The exact list, damage and heading are
approximate.

    python model_sources/Q2279126_shinkoku_maru.py   -> models/item/Q2279126/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q2279126_ship as G  # noqa: E402

publish(ROOT, "Q2279126", G.wreck, G.sail, depth=-38, seed=1944)
