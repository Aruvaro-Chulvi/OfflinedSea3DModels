"""
The airliner Kaleva as she lies in pieces in the Gulf of Finland, and as she flew in 1940.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

See Q1464299_ship.py for the sources, and for what is approximate or a reconstruction.

    python model_sources/Q1464299_kaleva.py      -> models/item/Q1464299/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
import Q1464299_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q1464299" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, mud = G.wreck()
    dress_wreck(out, [{"steel": steel, "mud": mud, "plain": plain}], depth=-74, kind="aircraft", seed=1940, wood="alu", life="baltic", drift=0.18, atlas=K.textures({}, LINER), lighten=0.0, rust=0.0, scraps=1.2)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    dress_built(out.with_name("model_built.glb"), [("main", G.sail())], deck_colors=[], atlas=KD.textures({}, DECK))
