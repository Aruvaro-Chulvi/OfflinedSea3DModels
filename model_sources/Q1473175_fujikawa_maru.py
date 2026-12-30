"""
Fujikawa Maru (Q1473175) — the wreck of the Japanese aircraft transport in Chuuk Lagoon, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: built by Mitsubishi at Nagasaki in 1938, 6,938 GRT, 133 m long and 17.8 m in the beam; from 1940 a transport of
aircraft for the Japanese navy, with an old 6-inch gun at each end.

The wreck: sunk at anchor in Chuuk (Truk) Lagoon in February 1944, during Operation Hailstone, by a torpedo amidships. She
sits upright on some 34 m, the deck at about 18 m, her masts close to the surface; in her holds the bodies of Zero fighters,
wings, engines and propellers; in the engine room, the compressor that divers call R2D2. See Q1473175_ship.py for what is a
reconstruction.

    python model_sources/Q1473175_fujikawa_maru.py   -> models/item/Q1473175/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q1473175_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q1473175" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "umbria")
    h, i, g, TT = G.wreck()
    dress_wreck(out, [{"steel": [("hull_section", h), ("interior", i), ("debris_field", g, "loose")], "mud": [], "plain": [], "cargo": things(K, TT, ("winch",))}],
                depth=-34, kind="cargo", seed=1944, life="tropical", atlas=K.textures({k: (0.78, 0.74, 0.65) for k in ("bitts", "winch", "cowl", "capstan", "anchor", "bed", "range", "oven")} | {"liner_telegraph": (0.5, 0.46, 0.36)}, UMBRIA), lighten=0.015, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], instanced=fit, atlas=KD.textures(None, DECK))
