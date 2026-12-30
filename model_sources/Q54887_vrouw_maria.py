"""
Vrouw Maria (Q54887) — the Dutch merchant snow wrecked in the Finnish archipelago in 1771, and her wreck, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Dutch two-masted merchant snow, about 26 m long and 7 m in the beam: bluff bows, a raised quarterdeck,
a square-rigged foremast and mainmast with the small trysail mast of a snow just aft of the mainmast, a bowsprit.
On her way from Amsterdam to St Petersburg in 1771 she carried, among sugar, dyes, zinc and cloth, works of art
bought for Catherine the Great.

She struck a rock off Jurmo, lost her rudder and sank on 9 October 1771; her crew were saved. The Pro Vrouw Maria
society found her in 1999 with side-scan sonar at about 41 m. The cold, brackish Baltic water, without shipworm,
kept her well: she sits upright on her keel on the clay, leaning a little to starboard, bow to the south-south-west
(156°), most of her 26 by 7 m hull in excellent condition; her lower masts still stand, rising to 22-24 m below the
surface, but the upper masts and the rigging are gone; the rudder is not by the wreck. The exact lean and the depth
she has sunk into the clay are approximate.

    python model_sources/Q54887_vrouw_maria.py   -> models/item/Q54887/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q54887_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q54887" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT, copies = G.wreck()
    dull = {k: (0.72, 0.6, 0.46) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand", "boiler")}
    cargo = things(K, TT) if TT else []
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": cargo, "copies": copies}], depth=-41, kind="cargo", seed=1771, wood=True, life="baltic", atlas=K.textures(dull, LINER) if cargo else None, lighten=0.02, rust=0, scraps=1.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    parts, fit = G.sail_(KD)
    atlas = KD.textures({"capstan": (0.4, 0.34, 0.26), "bitts": (0.4, 0.34, 0.26)}, DECK) if any(e[2] == "cargo" for e in fit) else None
    dress_built(out.with_name("model_built.glb"), parts, deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=atlas)
