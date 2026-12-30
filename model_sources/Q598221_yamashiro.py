"""Yamashiro (Q598221) — the wreck of the Japanese battleship sunk in the Surigao Strait in 1944, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Fusō-class battleship completed in 1917 and rebuilt in the 1930s: about 205 m long and 33 m across her
bulges, twelve 14-inch guns in six twin turrets (two forward, two amidships, two aft), the towering pagoda bridge, a
single funnel, a tripod mainmast, casemate guns along the sides, four screws.

The wreck, after the published descriptions (Wikipedia, the R/V Petrel expedition, Pacific Wrecks, X-Ray Magazine):
in the night battle of the Surigao Strait on 25 October 1944 she was hit by torpedoes from American destroyers and by
the gunfire of the battle line, capsized and sank; only about ten of some 1,600 men survived. R/V Petrel's remotely
operated vehicle found her in late 2017 lying upside down at about 180-200 m, near her sister Fusō. The damage and the
heading (not published here: 0) are approximate.

    python model_sources/Q598221_yamashiro.py   -> models/item/Q598221/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q598221_ship as G  # noqa: E402

publish(ROOT, "Q598221", G.wreck, G.sail, depth=-190, seed=1944, life="normal")
