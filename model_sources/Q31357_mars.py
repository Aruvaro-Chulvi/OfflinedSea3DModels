"""
Mars (Q31357) — the Swedish warship of 1564 and her wreck off Öland, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: flagship of Erik XIV's navy, one of the largest warships of her day: about 48 m on deck and some
13.7 m in the beam; a high aftercastle in two tiers and a forecastle, three masts (fore and main square-rigged,
a lateen mizzen), a bowsprit with its spritsail, and over a hundred guns, many of them bronze, in two tiers of
ports along the sides and in the castles. The hull lines, the castles and the rig are drawn after the
illustrations of the period and the reconstructions of the wreck; they are approximate (no plans survive).
She caught fire and blew up on 31 May 1564, in the first battle of Öland, against the Danish and Lübeck fleets;
some 800–900 men died with her. The wreck was found in 2011 north of Öland, at about 75 m, and lies in the
brackish water of the Baltic, where the shipworm cannot live: the wood is remarkably well kept. The explosion
broke the hull: a great piece of the side, some 35 m, lies with its outside upwards over the lower hull and the
other side; beside it there is a heap of hundreds of timbers and guns; the fore part was blown apart, and a piece
of the lower bow is shown ahead; bronze guns, timbers and planks lie all about.
The heading and the places of the pieces are approximate.

    python model_sources/Q31357_mars.py      -> models/item/Q31357/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q31357_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q31357" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT, copies = G.wreck()
    dull = {k: (0.72, 0.6, 0.46) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand", "boiler")}
    cargo = things(K, TT) if TT else []
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": cargo, "copies": copies}], depth=-75, kind="cargo", seed=1564, wood=True, life="baltic", atlas=K.textures(dull, LINER) if cargo else None, lighten=0.02, rust=0, scraps=1.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    parts, fit = G.sail_(KD)
    atlas = KD.textures({"capstan": (0.4, 0.34, 0.26), "bitts": (0.4, 0.34, 0.26)}, DECK) if any(e[2] == "cargo" for e in fit) else None
    dress_built(out.with_name("model_built.glb"), parts, deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=atlas)
