"""
USNS General Hoyt S. Vandenberg (Q2468048) — the ship that followed missiles, and her wreck off Key West, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

A transport of 1943 of 159.4 m, turned into a missile-tracking ship; sunk on 27 May 2009 as an artificial reef in some 43 m, upright, her upper works reaching to some 12-15 m.
Approximate: the size and place of the dishes, the openings cut before she was sunk, the inside. Hurricanes have moved and broken parts since; the present state of each dish is not known for certain.

    python model_sources/Q2468048_vandenberg.py      -> models/item/Q2468048/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q2468048_ship as G  # noqa: E402

publish(ROOT, "Q2468048", G.wreck, G.sail, depth=-43, seed=2009, life="tropical")
