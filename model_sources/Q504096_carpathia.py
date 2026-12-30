"""
RMS Carpathia (Q504096) — the wreck of the Cunard liner that rescued the survivors of the Titanic, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: Cunard liner of 1903, 170 m long over all and 19.7 m in the beam, four masts, one funnel, two quadruple-expansion engines, seven single-ended boilers, twin screws.

The wreck: torpedoed three times by U-55 on 17 July 1918 west of Ireland, five dead; found in 2000 at between 150 and 170 m (the sources differ), upright. See Q504096_ship.py for what is a
reconstruction.

    python model_sources/Q504096_carpathia.py   -> models/item/Q504096/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q504096_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q504096" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    h, i, g, nets, TT = G.wreck()
    dull = {k: (0.72, 0.66, 0.55) for k in ("bitts", "winch", "cowl", "capstan", "anchor", "boiler", "porthole")} | {k: (0.78, 0.72, 0.6) for k in ("door", "column", "washstand", "chair", "bed", "telemotor", "liner_telegraph")}
    dress_wreck(out, [{"steel": [("hull_section", h), ("interior", i), ("debris_field", g, "loose")], "mud": [], "plain": [("nets", nets, "net")], "cargo": things(K, TT, ("winch",))}],
                depth=-157, kind="cargo", seed=1918, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures(None, DECK))
