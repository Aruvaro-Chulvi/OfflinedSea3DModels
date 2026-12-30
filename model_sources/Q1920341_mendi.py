"""SS Mendi (Q1920341) — the wreck of the troopship lost off the Isle of Wight in 1917, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a passenger-cargo steamer built in 1905 for the Elder Dempster West Africa service: about 111 m long and
14.7 m in the beam, a forecastle, a long midship house with the bridge and the boats, a single funnel, a poop aft,
two masts, one screw.

The wreck, after the published descriptions and the Wessex Archaeology survey for Historic England (2007-2008, with
multibeam bathymetry): carrying 823 men of the South African Native Labour Corps to France, she was rammed in thick fog
by the SS Darro on 21 February 1917 some 11 nautical miles south of St Catherine's Point and sank in about 20
minutes; 646 died, most of them black South African volunteers. She lies in about 40 m, roughly east-west with her
bow to the west, on her starboard side and broken down: the port side stands up from the seabed, the decks have
fallen in and her boilers lie exposed. She is a protected place under the Protection of Military Remains Act. The
amount of collapse is approximate.

    python model_sources/Q1920341_mendi.py   -> models/item/Q1920341/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q1920341_ship as G  # noqa: E402

publish(ROOT, "Q1920341", G.wreck, G.sail, depth=-37, seed=1917, life="normal")
