"""
Aichi E13A1 «Jake» (L3, an own catalog entry) — the Japanese floatplane in the lagoon of Palau, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The aircraft: a three-seat reconnaissance floatplane of the Imperial Japanese Navy, 11.3 m long, 14.5 m of span, a Kinsei radial engine, two floats.
The wreck (dive guides, Pacific Wrecks): found in 1994 between Koror and the lagoon's edge, 12–15 m deep, upright on a coral head, almost whole: the starboard wing bent
down, the engine fallen forward with its blades straight, the port float in place, the tail and the other float a few metres to the north; radios, ammunition and a small bomb.
Approximate: how the tail broke off (accounts disagree), the inside in detail, the colours. The published position falls on deeper water in the relief used by
Offlined, so the pin stands about 1 km away, where the lagoon has its depth.

    python model_sources/L3_jake.py      -> models/item/L3/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dresskit import dress_wreck, dress_built  # noqa: E402
import aero_ships as G  # noqa: E402

out = ROOT / "models" / "item" / "L3" / "model.glb"; out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    S, D, R = G.jake_wreck(); dress_wreck(out, [{"steel": S + D, "plain": R}], depth=-14, kind="aircraft", seed=1944, wood="alu", life="tropical", drift=0.8)
if os.environ.get("ONLY") != "wreck":
    dress_built(out.with_name("model_built.glb"), [("airframe", G.jake_sail(), "paint")])
