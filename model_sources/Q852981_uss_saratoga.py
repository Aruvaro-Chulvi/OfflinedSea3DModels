"""
The USS Saratoga (CV-3) as she lies upright in the lagoon of Bikini, some 52 m deep, and as she was moored there in July 1946.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

See Q852981_ship.py for the sources, and for what is approximate or a reconstruction.

    python model_sources/Q852981_uss_saratoga.py      -> models/item/Q852981/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q852981_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q852981" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT, copies = G.wreck()
    dull = {k: (0.72, 0.68, 0.58) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch")}
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": things(K, TT), "copies": copies}], depth=-52, kind="cargo", seed=1946, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C["deck"]], instanced=fit, atlas=KD.textures({"capstan": (0.5, 0.52, 0.54), "bitts": (0.5, 0.52, 0.54)}, DECK))
