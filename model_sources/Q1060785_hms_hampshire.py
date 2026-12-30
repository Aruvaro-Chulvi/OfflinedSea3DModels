"""HMS Hampshire (Q1060785) — the wreck of the British armoured cruiser lost off Orkney in 1916, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Devonshire-class armoured cruiser completed in 1905: about 144 m long, beam 20.9 m, four 7.5-inch guns
in single turrets (one forward, one aft and two wing turrets abreast the bridge), six 6-inch guns in casemates, four
funnels, two pole masts, two screws.

The wreck, after the published descriptions and the HMS Hampshire 100 ROV survey (2016) and the 2023 dive survey:
she struck a mine laid by U-75 off Marwick Head on 5 June 1916, carrying Lord Kitchener to Russia; 737 died. She
capsized as she sank and lies upside down in about 60-70 m, surrounded by a large debris field; the forward part
torn by the mine, the stern shattered, the rudder lying on the seabed, the port bronze propeller still in place
(the other was taken by illegal salvors between 1977 and 1983). A war grave. The exact angle and heading are
approximate.

    python model_sources/Q1060785_hms_hampshire.py   -> models/item/Q1060785/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q1060785_ship as G  # noqa: E402

publish(ROOT, "Q1060785", G.wreck, G.sail, depth=-62, seed=1916, life="normal")
