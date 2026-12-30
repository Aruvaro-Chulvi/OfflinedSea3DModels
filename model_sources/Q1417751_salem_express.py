"""MV Salem Express (Q1417751) — the wreck of the Red Sea ferry lost off Safaga in 1991, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a roll-on/roll-off ferry built at La Seyne (France) as Fred Scamaroni, launched on 30 November 1964: 114.99 m
long, 17.84 m in the beam, a bow visor and a stern door for the car deck, two slim funnels side by side, two screws.

The wreck: on the night of 14 to 15 December 1991, coming from Jeddah, she struck the Hyndman reef off Safaga; the bow
visor was forced open, the car deck flooded and she sank within minutes; officially 470 people died, perhaps many more.
She lies whole on her starboard side in about 30-32 m, her port side 10-12 m under the surface. She is a grave: see
Q1417751_wreck.py for what is shown, what is left out on purpose and what is a reconstruction. The heading is not
published: 0.

    python model_sources/Q1417751_salem_express.py   -> models/item/Q1417751/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, ZENOBIA  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
import Q1417751_wreck as W  # noqa: E402

out = ROOT / "models" / "item" / "Q1417751" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "zenobia")                # the pieces baked for the Zenobia serve her too
    AGED = {k: (0.8, 0.76, 0.68) for k in ("cab", "cover", "winch", "bitts", "door", "table", "seat", "lamp", "console")} | {"vent": (0.42, 0.38, 0.3), "winch": (0.55, 0.5, 0.42)}
    hull, inside, debris, floor, boats, TH = W.wreck()
    dress_wreck(out, [{"steel": [("hull_section", hull), ("interior", inside), ("debris_field", debris, "loose")], "mud": [], "plain": [("interior_floor", floor, "net"), ("debris_boats", boats, "steel")], "cargo": W.things(K, TH)}],
                depth=-30, kind="cargo", seed=1991, memorial=False, atlas=K.textures(AGED, ZENOBIA), lighten=0.015, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    import Q1417751_sailing as A
    KC = Baked(ROOT / "model_sources" / "baked" / "zenobia_new")
    ship, fit = A.sail(KC)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], instanced=fit, atlas=KC.textures(None, ZENOBIA))
