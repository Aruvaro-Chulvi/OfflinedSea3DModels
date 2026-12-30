"""
SS Andrea Doria (Q493798) — the wreck of the Italian liner south of Nantucket, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: Italian Line liner in service from 1953, 213.8 m long, 27.5 m in the beam, 9.1 m draught, twin screws, three outdoor pools, sixteen boats.

The wreck: rammed by the Stockholm on 25 July 1956, sunk the next morning; about 73 m of water, on her starboard side, bow to the north, the top now some 58 m down: the hull is falling
in on itself, the upper decks lie on the sand beside her, the bow has broken off forward of the bridge and there is a wide crack at the stern. The wound of the collision is on the
side underneath. See Q493798_ship.py for what is a reconstruction.

    python model_sources/Q493798_andrea_doria.py   -> models/item/Q493798/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q493798_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q493798" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    h, i, g, nets, TT = G.wreck()
    dull = {k: (0.74, 0.69, 0.58) for k in ("bitts", "winch", "cowl", "capstan", "anchor", "boiler", "porthole")} | {k: (0.8, 0.75, 0.64) for k in ("door", "column", "washstand", "liner_telegraph", "liner_bath")}
    dress_wreck(out, [{"steel": [("hull_section", h), ("interior", i), ("debris_field", g, "loose")], "mud": [], "plain": [("nets", nets, "net")], "cargo": things(K, TT, ("winch",))}],
                depth=-73, kind="cargo", seed=1956, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures(None, DECK))
