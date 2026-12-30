"""Scharnhorst (Q155222) — the wreck of the German battleship sunk at the Battle of the North Cape in 1943, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Scharnhorst-class battleship completed in 1939: about 235 m long, beam 30 m, nine 28 cm guns in three
triple turrets (Anton and Bruno forward, Caesar aft), 15 cm guns in twin turrets along the sides, 10.5 cm
anti-aircraft guns in twin mounts, a tower bridge, a single funnel with a raked cap, a mainmast aft, three screws
and twin rudders.

The wreck, after the published descriptions: sunk on 26 December 1943 by HMS Duke of York and her escorts after many
hits by 14-inch shells and some eleven torpedoes; only 36 of her 1,968 men survived. Her wreck was found in
September 2000 by a Norwegian expedition at about 290 m north of the North Cape. She lies upside down; her bow,
torn off forward of the first turret (probably by the explosion of a magazine or of torpedoes), lies apart nearby,
and a field of wreckage spreads about her. The exact layout, angle and heading are approximate.

See Q155222_ship.py for what is a reconstruction.

    python model_sources/Q155222_scharnhorst.py   -> models/item/Q155222/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q155222_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q155222" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, TT = G.wreck()
    dull = {k: (0.72, 0.68, 0.58) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp")}
    dress_wreck(out, [{"steel": steel, "mud": getattr(G, "muds", list)(), "plain": [], "cargo": things(K, TT)}], depth=-290, kind="cargo", seed=1943, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
