"""SMS Kronprinz Wilhelm (Q470400) — the wreck of the German battleship scuttled in Scapa Flow, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a König-class dreadnought completed in 1914 (as Kronprinz, renamed Kronprinz Wilhelm in 1918), sister of
the Markgraf: about 175 m long, beam 29.5 m, ten 30.5 cm guns in five twin turrets (two forward, one amidships, two
aft), fourteen 15 cm guns in casemates, two funnels, two masts, three screws and twin rudders.

The wreck, after the published descriptions and dive guides (Canmore, Scapa Flow Wrecks, Divernet "Wreck Tour"):
scuttled with the interned High Seas Fleet on 21 June 1919 and never raised, she lies upside down on her starboard
side in some 34-45 m (the shallowest part about 12 m below the surface), extensively salvaged: the armour belt
taken and the engine and boiler rooms blasted open amidships. Half of her 30.5 cm guns are still to be seen; the two
gun turrets at the stern, with their barrels reaching out under the overhanging side, are the dive most made. The
other turrets fell out of their barbettes as she rolled over and lie under the hull. The exact angle and heading
(not published: 0) are approximate.

    python model_sources/Q470400_sms_kronprinz_wilhelm.py   -> models/item/Q470400/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q470400_ship as G  # noqa: E402

publish(ROOT, "Q470400", G.wreck, G.sail, depth=-38, seed=1919, life="normal")
