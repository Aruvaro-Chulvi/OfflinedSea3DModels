"""
Submarine I-400 (Q9295685) — the Japanese submarine that carried aeroplanes, and her wreck off Oahu, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The largest submarine of the Second World War: 122 m, with a watertight hangar for three Aichi Seiran seaplanes and a catapult on the bow. Taken by the United States in 1945 and studied in
Hawaii, she was sunk by torpedo in 1946 off Oahu. The Hawai'i Undersea Research Laboratory found her in August 2013, more than 700 m down, with the hangar and the conning tower torn off the hull.
NOT KNOWN: the exact position has not been published (the pin stands where the relief has that depth), nor a plan of the site: how far and how the hangar and the tower lie from the hull is a guess here.
Approximate too: the damage of the torpedoes and the inside.

    python model_sources/Q9295685_i400.py      -> models/item/Q9295685/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
import Q9295685_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q9295685" / "model.glb"; out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner"); steel, plain, mud = G.wreck()
    dress_wreck(out, [{"steel": steel, "mud": mud, "plain": plain}], depth=-720, kind="cargo", seed=400, life="normal", drift=0.6, atlas=K.textures({}, LINER), lighten=0.03, rust=0.4, scraps=4.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    dress_built(out.with_name("model_built.glb"), [("main", G.sail())], deck_colors=[], atlas=KD.textures({}, DECK))
