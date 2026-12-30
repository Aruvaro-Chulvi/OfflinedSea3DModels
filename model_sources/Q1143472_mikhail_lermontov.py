"""
MS Mikhail Lermontov (Q1143472) — the wreck of the Soviet cruise liner in Port Gore, New Zealand, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: the last of the five Ivan Franko-class liners, built at Wismar (East Germany) in 1972 for the Baltic
Shipping Company: about 176 m long, beam 23.6 m, twin screws, a long white superstructure of several decks, the
bridge forward, one broad funnel aft with the red band and the hammer and sickle, cargo hatches forward and aft.

The wreck, after the published descriptions and dive guides: on 16 February 1986, on a cruise round the
Marlborough Sounds, she struck rocks off Cape Jackson and sank in Port Gore; one crewman died. She lies whole on
her starboard side in 36-37 m, her port side 12 m under the surface, the funnel with its hammer and sickle still
in place; the interior is open to technical divers. Cold-water life: anemones, sponges, kelp-fish. The heading
(not published: 0), the colours and the exact layout of the decks are approximate.

    python model_sources/Q1143472_mikhail_lermontov.py   -> models/item/Q1143472/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q1143472_ship as G  # noqa: E402

publish(ROOT, "Q1143472", G.wreck, G.sail, depth=-33, seed=1986, life="normal")
