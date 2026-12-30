"""
Greek ship of the Black Sea (L5, an own catalog entry) — the oldest shipwreck known to be whole, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

A Greek merchant ship of about 400 BC, 23 m long, found by the Black Sea Maritime Archaeology Project more than 2 km down off Bulgaria. There is no oxygen at that
depth, so no shipworm: the hull stands nearly whole, with its rudder, its rowing benches and, by the project's account, its mast. It looks like the ship painted on the Siren Vase.
NOT KNOWN: the exact position is not published (the pin is only somewhere in the area), nor a full survey, nor what cargo she carried (none is shown).
Approximate: her beam, how many benches and frames, the silt inside, which planks are missing.

    python model_sources/L5_greek_ship.py      -> models/item/L5/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from timberkit import publish  # noqa: E402
import old_ships as G  # noqa: E402

publish(ROOT, "L5", G.greek_wreck, G.greek_sail, depth=-2100, seed=400, deck=G.GN["deck"], drift=0.35)
