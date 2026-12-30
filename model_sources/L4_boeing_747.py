"""
Boeing 747-236B of Dive Bahrain (L4, an own catalog entry) — the jumbo sunk as a dive site, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The aircraft: a Boeing 747-200, 70.6 m long, 59.6 m of span, retired and stripped (engines, landing gear, seats) and sunk on purpose in June 2019 about 30 km north
of Amwaj, Bahrain, on a flat sandy bottom at 20–24 m, for divers.
NOT KNOWN: its exact position is not published, and neither is its present state. In November 2020 members of Bahrain's parliament said that it had broken into pieces;
no survey has been published. This model shows it parted in three with the starboard wing off its root: how it is broken here is a guess.
Also approximate: the inside, which windows and panels are missing.

    python model_sources/L4_boeing_747.py      -> models/item/L4/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dresskit import dress_wreck, dress_built  # noqa: E402
import aero_ships as G  # noqa: E402

out = ROOT / "models" / "item" / "L4" / "model.glb"; out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    S, D = G.jumbo_wreck(); dress_wreck(out, [{"steel": S + D}], depth=-22, kind="aircraft", seed=2019, wood="alu", life="tropical", drift=0.08)
if os.environ.get("ONLY") != "wreck":
    dress_built(out.with_name("model_built.glb"), [("airframe", G.jumbo_sail(), "paint")])
