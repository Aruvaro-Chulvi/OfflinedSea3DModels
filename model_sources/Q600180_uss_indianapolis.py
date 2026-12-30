"""USS Indianapolis (CA-35) (Q600180) — the wreck of the US heavy cruiser sunk in the Philippine Sea in 1945, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Portland-class heavy cruiser commissioned in 1932: about 186 m long, beam 20 m, nine 8-inch guns in three
triple turrets (two forward, one aft), eight single 5-inch anti-aircraft guns, a tripod foremast over the bridge,
two funnels, a mainmast, aircraft catapults amidships with their floatplanes, four screws.

The wreck, after the published descriptions of the expedition of the research vessel Petrel (Vulcan, Paul Allen),
which found her in August 2017 at about 5,500 m: having delivered parts of the first atomic bomb to Tinian, she was
torpedoed by the Japanese submarine I-58 shortly after midnight on 30 July 1945; the first torpedo blew away her bow,
the second struck amidships, and she sank in about twelve minutes. Of 1,195 men some 300 went down with her; only 316
survived four days in the water. Photographs released from the site show her hull number 35, the ship's name
plating, gun turrets, a 5-inch gun, one of the two anchor windlasses of the forecastle, the remains of one of her
floatplanes and a spare-parts box. The Navy keeps the location confidential and has not published the layout: here
the hull lies upright with the bow broken away beside it and a field of debris about them, an approximation.

    python model_sources/Q600180_uss_indianapolis.py   -> models/item/Q600180/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q600180_ship as G  # noqa: E402

publish(ROOT, "Q600180", G.wreck, G.sail, depth=-5500, seed=1945, life="normal")
