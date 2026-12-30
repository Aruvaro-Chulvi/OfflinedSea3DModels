"""
USAT Liberty (Q2468064) — the wreck of the US Army cargo ship at Tulamben, Bali, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a steel cargo ship built by the Federal Shipbuilding Co. in New Jersey in 1918, 125.4 m long and 16.8 m in the beam,
with three boilers and a geared steam turbine; one 6-inch and one 3-inch gun.

The wreck: torpedoed in the Lombok Strait in January 1942 and beached at Tulamben; in 1963, during the eruption of Mount Agung,
she slid off the beach. She lies on her starboard side along the slope, from about 5 to 30 m: the after part long and hollow,
with the engine and boilers in sight, then the break, and the bow with its gun. See Q2468064_ship.py for what is a reconstruction.

    python model_sources/Q2468064_usat_liberty.py   -> models/item/Q2468064/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, UMBRIA, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q2468064_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q2468064" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "umbria")
    b, a, i, m, h, TT = G.wreck()
    for T in TT: T.I.pop("windlass", None)                                  # not in the atlas of the wreck
    dress_wreck(out, [{"steel": [("bow_section", b), ("stern_section", a), ("interior", i), ("debris_side", m, "loose"), ("debris_field", h, "loose")], "mud": [], "plain": [], "cargo": things(K, TT, ("winch",))}],
                depth=-24, kind="cargo", seed=1942, life="tropical", atlas=K.textures({k: (0.78, 0.74, 0.64) for k in ("bitts", "winch", "cowl", "anchor", "boiler", "bed")}, UMBRIA), lighten=0.015, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], instanced=fit, atlas=KD.textures(None, DECK))
