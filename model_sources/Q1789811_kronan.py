"""
Kronan (Q1789811) — the Swedish royal ship lost off Öland in 1676, and her wreck site, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: the Royal Swedish ship Kronan, built in 1668-1672 by Francis Sheldon, one of the largest warships of her
day: about 53 m long and 13 m in the beam, three gun decks with more than a hundred guns, a high carved stern,
three masts and a bowsprit.

She was lost at the Battle of Öland on 1 June 1676: turning too sharply under full sail in a strong wind, she heeled
over, her gunpowder magazine exploded and blew away the bow and much of her starboard side, and she sank; some 800
men died. Her wreck was found in 1980 about 3.2 nautical miles east of Hulterstad, in 26 m, and the Kalmar County
Museum has surveyed and excavated it every year since (more than 30,000 finds, among them bronze guns). The part
that holds together is two thirds of her port side, from the stern forward, some 40 by 20 m, lying flat on the clay
with its outside to the bottom, the inner side and the stubs of the gun decks upward; around it lie timbers,
guns, anchors and the rest of the ship broken up. The exact layout of the scattered remains is approximate.

    python model_sources/Q1789811_kronan.py   -> models/item/Q1789811/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q1789811_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q1789811" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT, copies = G.wreck()
    dull = {k: (0.72, 0.6, 0.46) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand", "boiler")}
    cargo = things(K, TT) if TT else []
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": cargo, "copies": copies}], depth=-26, kind="cargo", seed=1676, wood=True, life="baltic", atlas=K.textures(dull, LINER) if cargo else None, lighten=0.02, rust=0, scraps=1.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    parts, fit = G.sail_(KD)
    atlas = KD.textures({"capstan": (0.4, 0.34, 0.26), "bitts": (0.4, 0.34, 0.26)}, DECK) if any(e[2] == "cargo" for e in fit) else None
    dress_built(out.with_name("model_built.glb"), parts, deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=atlas)
