"""
USS Oriskany (Q562053) — the aircraft carrier sunk as an artificial reef off Pensacola, Florida, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: an Essex-class carrier (CV-34) completed in 1950 and rebuilt in the 1950s with an angled flight deck, an
enclosed hurricane bow, deck-edge lifts and a new island with its stack and mast: about 271 m long, beam 30.9 m.
Veteran of Korea and Vietnam (the 1966 fire), decommissioned in 1976.

The reef, after the published descriptions: stripped of her armament, fuels and hazardous materials, she was
scuttled on 17 May 2006 some 24 miles off Pensacola, the largest ship ever sunk as an artificial reef. She rests
upright on the sand, bow to the south, the bottom at about 212 ft (65 m), the flight deck at about 145 ft
(44 m) since Hurricane Gustav settled her some 10 ft deeper in 2008, the top of the island at about 84 ft (26 m). The layout of the island and of the lifts is approximate.

    python model_sources/Q562053_uss_oriskany.py   -> models/item/Q562053/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q562053_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q562053" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT = G.wreck()
    dull = {k: (0.74, 0.7, 0.6) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand")}
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": things(K, TT)}], depth=-65, kind="cargo", seed=2006, life="tropical", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
