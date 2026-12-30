"""
RMS Rhone (Q1664018) — the wreck of the Royal Mail steamer off Salt Island, British Virgin Islands, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Royal Mail Steam Packet Company iron steamer launched in 1865, about 95 m long, beam 12 m, with a
single screw (a four-bladed bronze propeller), two masts with sails, one funnel, clipper bow with bowsprit.

The wreck, after the published descriptions and dive guides: caught by a hurricane on 29 October 1867 she was
driven onto Black Rock Point; her boilers exploded when the sea rushed in and she broke in two; most of the 147
aboard died. The bow section lies on its side in about 24 m, still whole enough to swim through, with the
foremast and its crow's nest beside it; the stern section, in 9-10 m, is more broken up (the Royal Navy
demolished part of it in 1950), with the great propeller, the shaft running to the engine and gearbox and the
rudder; the boilers are strewn between. A marine park. On Offlined's flat seabed the pieces lie at the mean
depth. The heading (not published: 0), the gaps between the pieces and the rig are approximate.

    python model_sources/Q1664018_rms_rhone.py   -> models/item/Q1664018/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q1664018_ship as G  # noqa: E402

publish(ROOT, "Q1664018", G.wreck, G.sail, depth=-24, seed=1867)
