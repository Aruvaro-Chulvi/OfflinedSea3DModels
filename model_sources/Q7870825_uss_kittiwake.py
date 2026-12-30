"""USS Kittiwake (Q7870825) — the former US Navy submarine rescue ship sunk as an artificial reef off Grand Cayman, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Chanticleer-class submarine rescue ship (ASR-13) commissioned in 1946: about 76.6 m long, beam 13 m, a
long two-deck superstructure forward and amidships with the bridge, a funnel, two masts, and a working deck aft
where she carried the McCann rescue chamber and her diving gear; she served until 1994.

The wreck, after the published descriptions and dive guides (Wikipedia, Scuba Diving, Divernet, DAN): cleaned and
sunk upright as an artificial reef off Seven Mile Beach on 5 January 2011, from 15 ft (her top) to some 65 ft (the
sand); a storm in November 2011 already shifted her 60 ft. In October 2017 Tropical Storm Nate broke her anchor
chains, moved her some 18-20 m towards the neighbouring site Sand Chute and rolled her onto her port side on the
sand next to the reef, about 6 m deeper, where she lies now (most of the dive at 15 m, the sand at about 21 m). The
heading is approximate.

    python model_sources/Q7870825_uss_kittiwake.py   -> models/item/Q7870825/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q7870825_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q7870825" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT = G.wreck()
    dull = {k: (0.74, 0.7, 0.6) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand")}
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": things(K, TT)}], depth=-21, kind="cargo", seed=2011, life="tropical", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
