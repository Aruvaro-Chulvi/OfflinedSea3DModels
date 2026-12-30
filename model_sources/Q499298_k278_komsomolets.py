"""
The Soviet nuclear submarine K-278 Komsomolets as she lies some 1,680 m down, and as she was in 1984.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

See Q499298_ship.py for the sources, and for what is approximate or a reconstruction.

    python model_sources/Q499298_k278_komsomolets.py      -> models/item/Q499298/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
import Q499298_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q499298" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, mud = G.wreck()
    dress_wreck(out, [{"steel": steel, "mud": mud, "plain": plain}], depth=-1680, kind="cargo", seed=278, life="normal", drift=0.5, atlas=K.textures({}, LINER), lighten=0.03, wood="alu", rust=0.0, scraps=1.5)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    dress_built(out.with_name("model_built.glb"), [("main", G.sail())], deck_colors=[], atlas=KD.textures({}, DECK))
