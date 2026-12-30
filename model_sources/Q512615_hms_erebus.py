"""
HMS Erebus (Q512615) — Franklin's own ship, in Wilmot and Crampton Bay, Nunavut, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a bomb vessel of 1826, some 32 m long and 8.8 m in the beam, strengthened for the ice, with an engine and a small propeller for the voyage of 1845.
The wreck, after Parks Canada and those who follow its work: found on 2 September 2014, upright in some 11 m; much of the stern gone, the deck over the great cabin fallen in, the masts and
the bowsprit missing, planks and things all round; in 2018 a storm turned over a piece of the upper deck 14 m long. It goes on breaking up: the model shows it more or less as told
between 2014 and 2021. Which planks are missing, the inside and the heading (0) are approximate.

    python model_sources/Q512615_hms_erebus.py   -> models/item/Q512615/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from timberkit import publish  # noqa: E402
import franklin_ships as G  # noqa: E402

Y, wreck, sail = G.erebus()
publish(ROOT, "Q512615", wreck, sail, depth=-11, seed=1847, life="normal", deck=(0.6, 0.5, 0.35))
