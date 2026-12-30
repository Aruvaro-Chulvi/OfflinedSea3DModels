"""Hilma Hooker (Q1618842) — the wreck of the small cargo ship that sank off Bonaire in 1984, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a small cargo ship built in the Netherlands in 1951, renamed several times: about 72 m long and 11 m in
the beam, a forecastle, the bridge house amidships between two holds with their derrick masts, the engine house aft
with a short funnel, one screw.

The wreck, after the published descriptions (Wikipedia, the Dutch Cultural Heritage Agency, Scuba Diving, Infobonaire):
in 1984 she put into Kralendijk with engine trouble; her cargo hid some 11 tonnes of marijuana, her owners never came
for her and, moved to an anchorage off Angel City, she took on water and on the morning of 12 September 1984 rolled
over on her starboard side and sank in about two minutes. She lies on her starboard side on a sandy plateau at about
30 m between two coral reefs, the bow to the south and the stern, with its rudder and propeller, to the north; her
port side is at about 18 m. A favourite dive of the Bonaire National Marine Park.

    python model_sources/Q1618842_hilma_hooker.py   -> models/item/Q1618842/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q1618842_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q1618842" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT = G.wreck()
    dull = {k: (0.74, 0.7, 0.6) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand")}
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": things(K, TT)}], depth=-30, kind="cargo", seed=1984, life="tropical", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
