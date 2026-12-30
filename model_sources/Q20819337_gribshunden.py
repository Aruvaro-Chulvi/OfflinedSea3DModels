"""
Gribshunden (Q20819337) — the warship of King Hans of Denmark and her wreck off Ronneby, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

One of the first ships built to carry guns, in the king's hands from 1486; she burned and sank at anchor in 1495 north of Stora Ekön, in the Blekinge archipelago. The wreck lies about 10 m
deep in the brackish Baltic, where the shipworm does not live: the best kept hull of a ship of the time of Columbus. She heels some 27 degrees to starboard, with that side standing higher, frames
rising from the sand, heaps of timbers, the wooden beds of the guns (their iron has rusted away). Her figurehead, a beast with a man in its jaws, was raised in 2015 and is not on the wreck.
NOT KNOWN: her plans and her exact size. The ship under sail is a reconstruction after others of her time; on the wreck, which planks survive and where each loose timber lies are approximate.

    python model_sources/Q20819337_gribshunden.py      -> models/item/Q20819337/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from timberkit import publish  # noqa: E402
import old_ships as G  # noqa: E402

publish(ROOT, "Q20819337", G.grib_wreck, G.grib_sail, depth=-10, seed=1495, life="baltic", deck=G.SN["deck"], drift=0.7)
