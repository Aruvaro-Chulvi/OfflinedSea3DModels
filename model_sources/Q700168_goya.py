"""MV Goya (Q700168) — the wreck of the German transport sunk in the Baltic in 1945, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Norwegian motor cargo ship built by Akers in Oslo and launched in 1940, seized by the Germans: about 146 m
long and 17.4 m in the beam, a forecastle, a long well deck forward with three hatches and king posts, the bridge and
engine house amidships with a short motor-ship funnel, two hatches aft and a poop; one screw. Used as a submarine
target ship, then in Operation Hannibal to carry refugees and soldiers out of East Prussia, in camouflage grey.

The wreck, after the published descriptions (Wikipedia, the Royal Navy's HMS Echo survey of 2021, Baltictech's
inventory dives): torpedoed by the Soviet submarine L-3 on the night of 16 April 1945 she sank in about seven minutes;
only some 183 of the more than 6,000 aboard survived. Found in 2003 by Ulrich Restemeyer's expedition, she sits
upright at about 76 m, in good condition but draped in lost fishing nets, broken towards the bow. A war grave:
diving is forbidden by Polish law. The break, the nets and the heading (not published here: 0) are approximate.

    python model_sources/Q700168_goya.py   -> models/item/Q700168/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q700168_ship as G  # noqa: E402

publish(ROOT, "Q700168", G.wreck, G.sail, depth=-76, seed=1940, life="baltic")
