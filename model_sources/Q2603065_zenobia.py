"""
MS Zenobia (Q2603065) — the wreck of the ro-ro ferry off Larnaca, Cyprus, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: the first of three roll-on/roll-off ferries built by Kockums in Malmö in 1979, 165.2 m long and 23.04 m in beam
after her register (guides give 172 or 178 m and 28 m), twin screws, two seven-cylinder diesels; three decks of lorries,
the upper one covered forward and open aft; restaurant, cabins and bridge over it; a dark funnel with yellow bands and a
cross on each side; two great ramps folded up at the stern.

The wreck: a fault in her computerised ballast gave her a list to port; she was towed out of Larnaca and sank on 7 June
1980 with over a hundred lorries; nobody died. She lies whole on her port side in 42 m, her starboard side some 16-18 m
under the surface. See Q2603065_wreck.py for the sources and what is a reconstruction. The heading is not published: 0.

    python model_sources/Q2603065_zenobia.py   -> models/item/Q2603065/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, ZENOBIA  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
import Q2603065_wreck as W  # noqa: E402

out = ROOT / "models" / "item" / "Q2603065" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "zenobia")                # made in Blender: tools/blender/zenobia_props.py
    AGED = {k: (0.8, 0.76, 0.68) for k in ("cab", "cover", "winch", "bitts", "vent", "door", "bed", "washer", "vending", "genset", "engine", "toilet", "liner_basin", "table", "seat", "lamp")} | {"vent": (0.42, 0.38, 0.3), "winch": (0.55, 0.5, 0.42)}
    hull_w, houses, inside, debris, carpet, eggs, TH, SPILL = W.wreck()
    sites = [{"steel": [("hull_section", hull_w), ("houses", houses), ("interior", inside), ("debris_field", debris, "loose")],
              "mud": [], "plain": [("interior_carpet", carpet, "net"), ("eggs", eggs, "china")], "cargo": W.things(K, TH, SPILL)}]
    dress_wreck(out, sites, depth=-42, kind="cargo", seed=1980, atlas=K.textures(AGED, ZENOBIA), lighten=0.015, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    import Q2603065_sailing as A
    KC = Baked(ROOT / "model_sources" / "baked" / "zenobia_new")           # the same pieces, freshly painted
    ship, fit = A.sail(KC)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], instanced=fit, atlas=KC.textures(None, ZENOBIA))
