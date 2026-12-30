"""
SS Yongala (Q1424289) — the wreck off Queensland, on the Great Barrier Reef lagoon, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a passenger and cargo steamer of the Adelaide Steamship Company, built by Armstrong, Whitworth & Co. in 1903, 106.7 m
long and 13.8 m in the beam; one screw, a triple-expansion engine and five boilers.

The wreck: lost in a cyclone on 23 March 1911 with the 122 people aboard, found in 1958. The hull lies whole on its starboard
side (60-70 degrees), bow on 347 degrees, on sand at some 30 m, its upper side at 14-16 m. Cyclone Yasi (2011) twisted the bow and
tore the plates over the engine. A protected site and a grave: divers may not go in. See Q1424289_ship.py for what is a reconstruction.

    python model_sources/Q1424289_yongala.py   -> models/item/Q1424289/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q1424289_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q1424289" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "umbria")
    h, i, g, TT = G.wreck()
    for T in TT: T.I.pop("windlass", None)                                  # not in the atlas of the wreck
    dress_wreck(out, [{"steel": [("hull_section", h), ("interior", i), ("debris_field", g, "loose")], "mud": [], "plain": [], "cargo": things(K, TT, ("winch",))}],
                depth=-30, kind="cargo", seed=1911, life="tropical", atlas=K.textures({k: (0.8, 0.76, 0.66) for k in ("bitts", "winch", "cowl", "capstan", "boiler")}, UMBRIA), lighten=0.015, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures(None, DECK))
