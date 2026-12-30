"""
Musashi (Q1127368) — the wreck of the battleship in the Sibuyan Sea, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: the second Yamato-class battleship, the Yamato's sister — the same hull and guns (length 263 m, beam
38.9 m, three triple 46 cm turrets, two triple 15.5 cm turrets on the centreline, the tower bridge, one funnel,
two catapults); the hull, superstructure and guns come from Q215010_yamato.py. As she sailed in October 1944
(the light anti-aircraft fit is the Yamato's of 1945, a little heavier than hers).
She sank on 24 October 1944 after some 19 torpedo and 17 bomb hits. The wreck was found by Paul Allen's
expedition in March 2015 at about 1,000 m: two magazine explosions sheared off the bow and the stern and
destroyed the whole middle of the ship; the bow section lies upright, the stern section upside down; the gun
turrets, the catapults and a propeller were broken off and lie in a debris field of about 800 × 500 m; torpedo
holes are visible in the bow.
Headings, the length of each section and the places of the turrets and the debris are approximate.

See Q1127368_ship.py for what is a reconstruction.

    python model_sources/Q1127368_musashi.py   -> models/item/Q1127368/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q1127368_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q1127368" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, TT = G.wreck()
    dull = {k: (0.72, 0.68, 0.58) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp")}
    dress_wreck(out, [{"steel": steel, "mud": getattr(G, "muds", list)(), "plain": [], "cargo": things(K, TT)}], depth=-1000, kind="cargo", seed=1944, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
