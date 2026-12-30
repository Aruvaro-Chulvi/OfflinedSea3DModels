"""
B-17 «Black Jack» (L1, an own catalog entry: no Wikipedia article) — the Flying Fortress off Cape Vogel, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The aircraft: Boeing B-17F Flying Fortress 41-24521 of the 63rd Bomb Squadron, 43rd Bomb Group, US Army Air
Forces, one of the first B-17Fs built at Seattle (1942); named Black Jack after the last two digits of its serial
(21, a blackjack). Four Wright Cyclone radial engines, the glazed nose, the top turret behind the cockpit, the
ball turret under the fuselage, the waist guns, the tail guns under the great dorsal fin; olive drab above, neutral
grey below, the US star on the wings and fuselage, the serial in yellow on the fin. About 22.7 m long, 31.6 m span.
On the night of 10–11 July 1943, coming back from a raid on Rabaul with two engines failing and nearly out of
fuel, the crew ditched off Boga Boga at Cape Vogel (Papua New Guinea); all of them got ashore. The aircraft sank
just beyond the reef. Divers found it in December 1986: it sits upright on the sand at about 45–50 m, almost whole,
the nose badly crumpled, the propellers of all four engines twisted, the machine guns still in their turrets, the
twin tail guns free in their mount, the cockpit windows open.
The heading is not published; the depth and the position are approximate.

    python model_sources/L1_black_jack.py      -> models/item/L1/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dresskit import dress_wreck, dress_built  # noqa: E402
import L1_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "L1" / "model.glb"
if os.environ.get("ONLY") != "built":
    dress_wreck(out, [{"steel": G.wreck()}], depth=-48, kind="aircraft", seed=1943, wood="alu", life="tropical", drift=0.08)
if os.environ.get("ONLY") != "wreck":
    dress_built(out.with_name("model_built.glb"), [("airframe", G.sail(), "paint")])
