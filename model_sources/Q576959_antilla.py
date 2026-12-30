"""
ES Antilla (Q576959) — the wreck of the German freighter scuttled off Aruba, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a HAPAG turbo-electric cargo ship (Elektroschiff) completed in 1939, about 121 m long, with a raised
forecastle, holds fore and aft of the white house with the bridge and the funnel, two masts and a poop.

The wreck, after the published descriptions and dive guides: caught in the Caribbean at the start of the war, she
was scuttled by her captain off Aruba on 10 May 1940 as Dutch troops came to seize her. She lies on her port side
in 16-18 m of water off Malmok, broken in two parts that make two dives, the largest wreck in the Caribbean,
covered in tube sponges and corals. Where exactly she broke, the gap between the parts, the heading (not
published: 0), the colours and the layout are approximate.

    python model_sources/Q576959_antilla.py   -> models/item/Q576959/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q576959_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q576959" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT = G.wreck()
    dull = {k: (0.74, 0.7, 0.6) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand")}
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": things(K, TT)}], depth=-17, kind="cargo", seed=1940, life="tropical", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
