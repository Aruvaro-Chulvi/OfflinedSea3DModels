"""
Graf Zeppelin (Q156962) — the German aircraft carrier that was never finished, and her wreck in the Baltic, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

262.5 m long, launched in 1938 and never commissioned; taken by the Soviet Union after the war and sunk in August 1947 in weapon trials. Found in July 2006 by a ship of the oil company Petrobaltic, some 87 m down.
Approximate: how far she leans, each hole, what is left of the island, the inside. No emblem of the time is drawn.

    python model_sources/Q156962_graf_zeppelin.py      -> models/item/Q156962/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q156962_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q156962" / "model.glb"; out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner"); steel, plain, TT, copies = G.wreck(); dull = {k: (0.72, 0.68, 0.58) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp")}
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": things(K, TT)}], depth=-87, kind="cargo", seed=1947, life="baltic", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck"); ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[], instanced=fit, atlas=KD.textures({"capstan": (0.5, 0.52, 0.54), "bitts": (0.5, 0.52, 0.54)}, DECK))
