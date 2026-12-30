"""SMS Scharnhorst (Q533999) — the wreck of the German armoured cruiser sunk at the Battle of the Falkland Islands in 1914, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: the lead ship of her class, completed in 1907, flagship of Vice-Admiral Graf Spee's East Asia Squadron:
about 144.6 m long, beam 21.6 m, eight 21 cm guns (two twin turrets fore and aft, and four single guns in casemates
on the upper deck amidships), six 15 cm guns in casemates, four funnels, two masts with fighting tops, three screws.

The wreck, after the published descriptions of the Falklands Maritime Heritage Trust expedition led by Mensun Bound
from the Seabed Constructor (found on 5 December 2019, announced on the eve of the battle's anniversary): after
the victory at Coronel, the squadron was caught off the Falklands on 8 December 1914 by the battlecruisers
Invincible and Inflexible; Scharnhorst went down with all hands, Graf Spee among them. She lies about 98 nautical
miles south-east of Stanley at 1,610 m, upright and intact, battle-scarred, beside her impact crater, "her big guns
pointing in all directions". The site was not touched. The damage, the trains of the guns and the heading are
approximate.

    python model_sources/Q533999_sms_scharnhorst.py   -> models/item/Q533999/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q533999_ship as G  # noqa: E402

publish(ROOT, "Q533999", G.wreck, G.sail, depth=-1610, seed=1914, life="normal")
