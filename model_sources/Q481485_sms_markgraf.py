"""
SMS Markgraf (Q481485) — the wreck of the German battleship scuttled in Scapa Flow, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a König-class dreadnought completed in 1914: about 175 m long, beam 29.5 m, ten 30.5 cm guns in five twin
turrets (two forward, one amidships between the funnels, two aft), fourteen 15 cm guns in casemates along the
sides, an armour belt, two funnels, two masts with spotting tops, three screws and twin rudders. She fought at
Jutland.

The wreck, after the published descriptions and dive guides: scuttled with the interned High Seas Fleet on 21 June
1919, she was never raised. She lies almost completely upturned on her starboard side at about 45 m, held from
rolling right over by her superstructure. Salvors have taken most of the armour belt and the propellers (broken
stubs of the A-frames remain) and blasted the engine rooms open; at the bow a deep V was cut down to the seabed to
reach the torpedo rooms. Still to be seen: the stem rising from the seabed, a hawse pipe and the anchor chain
across the hull, seven casemate guns in a line (two hanging down, one pointing aft), the bent foremast with its
spotting top, two rows of portholes, the twin rudders. Considered the finest of the Scapa Flow wrecks. The exact
angle and heading (not published: 0) are approximate.

    python model_sources/Q481485_sms_markgraf.py   -> models/item/Q481485/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q481485_ship as G  # noqa: E402

publish(ROOT, "Q481485", G.wreck, G.sail, depth=-45, seed=1914, life="normal")
