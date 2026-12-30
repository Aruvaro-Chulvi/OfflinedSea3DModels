"""
The nuclear submarine USS Scorpion as she lies in two trenches some 3,000 m down, and as she was in 1960.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

See Q1757204_ship.py for the sources, and for what is approximate or a reconstruction.

    python model_sources/Q1757204_scorpion.py      -> models/item/Q1757204/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
import Q1757204_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q1757204" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, mud = G.wreck()
    dress_wreck(out, [{"steel": steel, "mud": mud, "plain": plain}], depth=-3000, kind="cargo", seed=589, life="normal", drift=0.6, atlas=K.textures({}, LINER), lighten=0.03, rust=0.35, scraps=4.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    dress_built(out.with_name("model_built.glb"), [("main", G.sail())], deck_colors=[], atlas=KD.textures({}, DECK))
