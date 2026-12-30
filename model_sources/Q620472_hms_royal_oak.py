"""HMS Royal Oak (Q620472) — the wreck of the British battleship sunk in Scapa Flow in 1939, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Revenge-class battleship completed in 1916: about 190 m long, 31 m across her anti-torpedo bulges, eight
15-inch guns in four twin turrets (two forward, two aft, the inner ones superfiring), twelve 6-inch guns in
casemates along the sides, a tripod foremast over the bridge, a single funnel, a pole mainmast, four screws.

The wreck, after the published descriptions and the ROYAL OAK 80 survey (2018-2019) and the ADUS multibeam survey:
torpedoed at anchor by U-47 on 14 October 1939 (835 killed), she rolled over to starboard and sank in minutes. She
lies almost upside down in Scapa Bay in about 30-33 m, the upperworks crushed into the bottom under her, the bilge
and keel uppermost, with the torpedo holes in her starboard side amidships and the bow damaged by the first hit.
She is a designated war grave: diving is prohibited, and oil still seeps from her. The exact angle and heading (not
published here: 0) are approximate.

    python model_sources/Q620472_hms_royal_oak.py   -> models/item/Q620472/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q620472_ship as G  # noqa: E402

publish(ROOT, "Q620472", G.wreck, G.sail, depth=-31, seed=1939, life="normal")
