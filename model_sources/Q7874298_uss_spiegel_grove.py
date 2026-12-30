"""USS Spiegel Grove (Q7874298) — the former US Navy dock landing ship sunk as an artificial reef off Key Largo, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Thomaston-class dock landing ship (LSD-32) commissioned in 1956: about 155 m long, beam 25.6 m, a tall
superstructure forward with the bridge, two funnels out of line behind it, and aft the long well deck between high
wing walls, which could be flooded to float landing craft in and out through the stern gate; two big cranes on the
wing walls and a removable helicopter deck over the well.

The wreck, after the published descriptions (Florida Keys tourism, PADI, DAN, NBC News, Wikipedia): sunk as an
artificial reef in the Florida Keys National Marine Sanctuary six miles off Key Largo, she went down prematurely on
17 May 2002 and settled upside down with her bow above the surface; she was rolled onto her starboard side some
weeks later, and in July 2005 the currents and waves raised by Hurricane Dennis turned her upright on the bottom in
about 130 ft (40 m), as intended. One of the largest ships ever sunk as a reef, her superstructure rises to within
about 60 ft of the surface. The heading and the state of the cranes are approximate.

    python model_sources/Q7874298_uss_spiegel_grove.py   -> models/item/Q7874298/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q7874298_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q7874298" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT = G.wreck()
    dull = {k: (0.74, 0.7, 0.6) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand")}
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": things(K, TT)}], depth=-40, kind="cargo", seed=2002, life="tropical", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
