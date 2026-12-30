"""
RMS Empress of Ireland (Q1339472) — the wreck of the Canadian Pacific liner in the St Lawrence, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: Fairfield, Glasgow, 1906: 173.7 m long, 20 m in the beam, two funnels, two masts, twin screws, quadruple-expansion engines.

The wreck: rammed by the collier Storstad in fog off Pointe-au-Père on 29 May 1914, she sank in fourteen minutes and 1,012 people died. She lies on her starboard side in about 40 m
of cold, dark water; her upper side is some 26 m down. A national historic site and a grave: nothing may be taken. See Q1339472_ship.py for what is a reconstruction.

    python model_sources/Q1339472_empress_of_ireland.py   -> models/item/Q1339472/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q1339472_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q1339472" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    h, i, g, nets, TT = G.wreck()
    dull = {k: (0.72, 0.66, 0.55) for k in ("bitts", "winch", "cowl", "capstan", "anchor", "boiler", "porthole")} | {k: (0.78, 0.72, 0.6) for k in ("door", "column", "washstand", "chair", "bed")}
    dress_wreck(out, [{"steel": [("hull_section", h), ("interior", i), ("debris_field", g, "loose")], "mud": [], "plain": [("nets", nets, "net")], "cargo": things(K, TT, ("winch",))}],
                depth=-40, kind="cargo", seed=1914, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures(None, DECK))
