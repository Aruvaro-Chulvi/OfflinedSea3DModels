"""HMS Victory (1737) (Q839283) — the wreck of the British first-rate lost in the Channel in 1744, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a 100-gun first-rate ship of the line launched at Portsmouth in 1737, the predecessor of Nelson's Victory:
about 53 m on the gun deck and 15.3 m in the beam, three gun decks of bronze guns (42-pounders on the lower deck), the
high stern of the period with its galleries, three masts and a bowsprit.

The wreck, after the published descriptions (Wikipedia, the UK government, Live Science, the archaeological
monitoring of the site): flagship of Admiral Sir John Balchin, she was lost with all her company of about 1,100 men in
a storm on 5 October 1744. Odyssey Marine Exploration found the site in 2008 in the western English Channel, some 80 km
from Guernsey, at about 75-80 m (the figures published range from 74 to 100 m) and raised two bronze guns: dozens of
bronze guns bearing the arms of George I and George II lie on the sea bed with the anchors, while the hull itself is
largely gone or buried. The site is divided into seven areas, all of them disturbed by trawling and by illicit
salvage. In 2012 the wreck was given to the Maritime Heritage Foundation. The layout of the guns and the remains, and
the heading (not published here: 0) are approximate.

    python model_sources/Q839283_hms_victory_1737.py   -> models/item/Q839283/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from timberkit import publish  # noqa: E402
import Q839283_ship as G  # noqa: E402

publish(ROOT, "Q839283", G.wreck, G.sail, depth=-75, seed=1744, life="normal", deck=G.NEW["deck"], drift=0.15)
