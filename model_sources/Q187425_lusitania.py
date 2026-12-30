"""
RMS Lusitania (Q187425) — the wreck off the Old Head of Kinsale, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: Cunard four-funnel liner of 1907, 239.9 m long and 26.8 m in the beam, 43.9 m from the keel to the top of the funnels; steam turbines, four screws.
She is shown as she sailed for Cunard before the war; in May 1915 her funnels had probably been repainted dark.

The wreck: torpedoed on 7 May 1915; 93 m of water, on her starboard side (30-40 degrees in the published descriptions), bow to the north-east, collapsed to about half her beam and
some 14 m high, in two parts. See Q187425_ship.py for what is a reconstruction. A protected wreck and a grave.

    python model_sources/Q187425_lusitania.py   -> models/item/Q187425/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q187425_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q187425" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    h, i, g, nets, TT = G.wreck()
    dull = {k: (0.72, 0.66, 0.55) for k in ("bitts", "winch", "cowl", "capstan", "anchor", "boiler", "porthole")} | {k: (0.8, 0.74, 0.62) for k in ("door", "column", "washstand", "telemotor", "liner_telegraph", "liner_bath")}
    dress_wreck(out, [{"steel": [("hull_section", h), ("interior", i), ("debris_field", g, "loose")], "mud": [], "plain": [("nets", nets, "net")], "cargo": things(K, TT, ("winch",))}],
                depth=-93, kind="cargo", seed=1915, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures(None, DECK))
