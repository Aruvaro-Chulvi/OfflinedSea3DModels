"""AHS Centaur (Q686392) — the wreck of the Australian hospital ship sunk off Queensland in 1943, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Blue Funnel Line passenger-cargo motor ship built in 1924 for the Fremantle-Singapore trade: about 96 m
long and 18 m in the beam, a forecastle, hatches fore and aft, a midship house with a single tall funnel, two masts,
one screw. Converted to a hospital ship in 1943: white hull with a broad green band, large red crosses on her sides,
and the Red Cross number 47 on her bow.

The wreck, after the published descriptions (Wikipedia, the Australian War Memorial, the Queensland State Library,
Science Illustrated): on 14 May 1943, lit up and marked as a hospital ship, she was torpedoed by the Japanese submarine
I-177 off Moreton Island and sank in about three minutes; 268 of the 332 aboard died. David Mearns's team found her on
20 December 2009 about 30 nautical miles east of Moreton Island at 2,059 m and filmed her with a remotely operated
vehicle in January 2010: very badly damaged, the hull broken in at least one and perhaps two places though in one
piece, the red crosses and the number 47 on her bow still visible. A war grave. She leans some 25 degrees to port
and her bow is almost severed where the torpedo struck. Attitude, damage and heading (not published
here: 0) are approximate.

    python model_sources/Q686392_centaur.py   -> models/item/Q686392/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q686392_ship as G  # noqa: E402

publish(ROOT, "Q686392", G.wreck, G.sail, depth=-2059, seed=1943, life="normal")
