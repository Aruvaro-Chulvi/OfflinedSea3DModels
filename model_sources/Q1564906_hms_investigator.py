"""
HMS Investigator (Q1564906) — the wreck of the Franklin search ship in Mercy Bay, Banks Island, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a merchant ship bought by the Royal Navy in 1848 and strengthened for the ice, barque-rigged, about 36 m
long and 8.4 m in the beam; under Robert McClure her crew were the first to complete the Northwest Passage (on
foot and by sledge) while searching for Franklin's lost expedition.

The wreck, after the published descriptions: beset in Mercy Bay from 1851, she was abandoned in June 1853.
Parks Canada found her in July 2010 with side-scan sonar, surveyed her in 2011 and returned in 2026: sitting
upright in about 11 m of water, her hull deep in the silt with the upper deck about 8 m under the surface; the
three masts are gone, probably sheared away by the ice; one of the best preserved wrecks in the world. A
National Historic Site. The heading (not published: 0), the depth of the silt and the deck fittings are
approximate.

    python model_sources/Q1564906_hms_investigator.py   -> models/item/Q1564906/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from timberkit import publish  # noqa: E402
import Q1564906_ship as G  # noqa: E402

publish(ROOT, "Q1564906", G.wreck, G.sail, depth=-11, seed=1850, life="normal", deck=G.NEW["deck"])
