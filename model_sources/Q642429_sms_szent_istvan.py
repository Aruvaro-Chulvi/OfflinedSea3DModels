"""
SMS Szent István (Q642429) — the wreck of the Austro-Hungarian battleship off Premuda, Croatia, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: the last Tegetthoff-class dreadnought, completed at Fiume in 1915: about 152 m long, beam 28 m, twelve
30.5 cm guns in four triple turrets (two forward, two aft, superfiring), two funnels close together, two masts,
two screws and twin rudders.

The wreck, after the published descriptions: on 10 June 1918 two torpedoes from the Italian motor torpedo boat
MAS 15 struck her near the boilers; she capsized about three hours later off Premuda (89 men died; the sinking
was filmed). She lies upside down at about 66 m; the bow broke off when it hit the seabed while the stern was
still afloat, and lies right beside the rest of the heavily encrusted hull. The two propellers and the rudders
can be seen; an opening lets divers swim beneath the hull; a searchlight lies half buried in the sand. Located by
the Yugoslav Navy in the 1970s; a protected site of the Croatian Ministry of Culture. The heading (not published:
0), the angle of the bow and the turrets' state are approximate.

    python model_sources/Q642429_sms_szent_istvan.py   -> models/item/Q642429/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q642429_ship as G  # noqa: E402

publish(ROOT, "Q642429", G.wreck, G.sail, depth=-69, seed=1918, life="normal")
