"""
Kormoran (Q708046) — the wreck of the German auxiliary cruiser off Western Australia, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: the HAPAG motor ship Steiermark (1938), converted into the raider Kormoran: length 164 m, beam
20.2 m; raised forecastle, six holds, the bridge and accommodation amidships with one funnel; six 15 cm guns
hidden behind flaps (two under the forecastle, two in the holds on lifts…), torpedo tubes above and below the
water, anti-aircraft guns on raised mounts, some 320 mines in the after holds. On 19 November 1941 she was
disguised as the Dutch freighter Straat Malakka.

The wreck, after the Finding Sydney Foundation's final report (2008) and its search diary: scuttled after the
fight with HMAS Sydney, she was torn apart when her mines blew up. At about 2,560 m, the forward part of the
ship — some 90 m from the stem to just aft of the bridge — sits upright, oriented SSW/NNE with the bow to the
north, up to 20 m high: the raised, flared forecastle with the starboard 15 cm gun behind its flap, the opening
of hold 1, a 15 cm gun in hold 2 trained 135° to starboard, the front of the bridge superstructure, a raised
2 cm gun with its flaps on the port side, the torpedo flaps. About 1.4 km to the north-north-east lies debris
field #1, nearly 1 km across (twisted plates and frames, wire, the starboard anchor in a piece of the ship's
side), around a large piece of superstructure about 50 × 20 × 15 m; some 2.1 km north, debris field #2 with a
few pieces, the largest about 35 × 15 × 15 m. What those two large pieces are is not known (perhaps the engine
room and the stern): here the first is the after hull with the engine casing, the second the stern on its
side. The heading, the shape of the after pieces and the spread of the debris are approximate. A war grave.

    python model_sources/Q708046_kormoran.py   -> models/item/Q708046/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q708046_ship as G  # noqa: E402

publish(ROOT, "Q708046", G.wreck, G.sail, depth=-2560, seed=1941, life="normal")
