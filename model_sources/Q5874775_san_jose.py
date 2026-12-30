"""
San José (Q5874775) — the Spanish galleon sunk off Cartagena de Indias in 1708, and her wreck site, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a 64-gun galleon built in 1698 in Guipúzcoa, the flagship (capitana) of the Tierra Firme treasure fleet:
71 cubits long and 22 in the beam (some 41 x 12.6 m), two gun decks of bronze guns, the high stern of the period, three masts and a
bowsprit.

She was lost on 8 June 1708 in Wager's Action off the Rosario Islands: engaged by a British squadron under Commodore
Charles Wager, she blew up and sank with nearly all her 600 men and a cargo of gold, silver and emeralds from Peru.
Colombia announced the discovery of the wreck in 2015 at about 600 m; the Colombian Navy's four observation campaigns
of 2022 with a remotely operated vehicle showed bronze guns, cast with dolphins, lying half-buried in the mud,
intact Chinese porcelain in the remains of the hull, glass bottles, pottery and gold coins and objects. The first
objects were raised from the upper layer of the debris field in 2025. The position is kept secret: the catalog pin
is approximate. The layout of the remains is approximate.

    python model_sources/Q5874775_san_jose.py   -> models/item/Q5874775/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from timberkit import publish  # noqa: E402
import Q5874775_ship as G  # noqa: E402

publish(ROOT, "Q5874775", G.wreck, G.sail, depth=-600, seed=1708, life="normal", deck=G.NEW["deck"], drift=0.15)
