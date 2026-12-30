"""
The ironclad USS Monitor as she lies upside down off Cape Hatteras, and as she was in 1862.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

See Q857891_ship.py for the sources, and for what is approximate or a reconstruction.

    python model_sources/Q857891_uss_monitor.py      -> models/item/Q857891/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
import Q857891_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q857891" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, mud = G.wreck()
    dress_wreck(out, [{"steel": steel, "mud": mud, "plain": plain}], depth=-73, kind="cargo", seed=1862, life="normal", drift=0.6, atlas=K.textures({}, LINER), lighten=0.02, rust=0.35, scraps=2.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    dress_built(out.with_name("model_built.glb"), [("main", G.sail())], deck_colors=[], atlas=KD.textures({}, DECK))
