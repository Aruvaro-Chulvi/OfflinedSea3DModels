"""
Giannis D (Q20181784) — the wreck of the Greek cargo ship on Sha'ab Abu Nuhas, Red Sea, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a general cargo ship built at Imabari (Japan) in 1969 as the Shoyo Maru, later Markos: 99.5 m long, 16 m in the
beam, 2,932 GRT, two holds forward, engines and bridge aft, a six-cylinder diesel, a funnel with a large D.

The wreck: loaded with sawn timber, she ran onto the north-west corner of Sha'ab Abu Nuhas on 19 April 1983; nobody died.
She lies in three pieces: the bow on its port side with its mast stretched out parallel to the sand; amidships fallen open;
the stern leaning some 45 degrees to port in 24 to 28 m, the engine room and bridge open to divers. The goalpost in front of
the bridge stood until about 2021; it is shown standing. See Q20181784_ship.py for what is a reconstruction.

    python model_sources/Q20181784_giannis_d.py   -> models/item/Q20181784/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, ZENOBIA  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
import Q20181784_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q20181784" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "zenobia")                # the pieces baked for the Zenobia serve her too
    AGED = {k: (0.8, 0.76, 0.68) for k in ("bitts", "door", "table", "seat", "lamp", "console", "bed", "genset", "engine", "toilet", "liner_basin")} | {"vent": (0.42, 0.38, 0.3), "winch": (0.55, 0.5, 0.42)}
    b, s, i, m, timber, TT = G.wreck()
    dress_wreck(out, [{"steel": [("bow_section", b), ("stern_section", s), ("interior", i), ("debris_field", m, "loose")], "mud": [], "plain": [("timber", timber, "artefact")], "cargo": G.things(K, TT)}],
                depth=-25, kind="cargo", seed=1983, life="tropical", atlas=K.textures(AGED, ZENOBIA), lighten=0.015, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KC = Baked(ROOT / "model_sources" / "baked" / "zenobia_new")
    ship, fit = G.sail(KC)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], instanced=fit, atlas=KC.textures(None, ZENOBIA))
