"""
SMS Markgraf: whole, or as the wreck of Scapa Flow. Used by Q481485_sms_markgraf.py; the ship herself is in konig_class.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after the published descriptions: almost upturned on her starboard side, held from rolling right over by her superstructure; most of the belt and the screws taken, the engine rooms blasted open and a deep V cut
through the bow down to the seabed; the casemate guns in a line, the twin rudders. The exact angle, the size of the openings and everything inside are approximate.
"""
import numpy as np

from konig_class import ship

Y = ship(); S = -1


def vee(p):
    """The V that the salvors cut at the bow to reach the torpedo rooms."""
    d = Y.dist(p); return 3.2 + 0.32 * np.clip(13.0 - p[:, 1], 0, 14) - np.abs(d - 17.5) - np.where(p[:, 1] > 12.2, 9, 0)


def wreck():
    H = [(106.0, 1.0, 0.5, 10.5, 9.0, 5.0), (60.0, 9.0, 1.6, 4.4, 4.6, 3.2), (146.0, 5.0, 4.6, 3.2, 3.6, 2.4), (128.0, 12.6, 5.0, 4.0, 4.0, 2.8)]; p = dict(Y.p); Y.p = p | dict(belt=(), have=())
    try: return Y.lie([dict(name="hull", roll=-142.0, sink=2.2, trim=0.002, holes=H + [(d, 14.6, 9.0, 4.6, 2.0, 1.7) for d in (44.0, 74.0, 92.0, 112.0)], extra=vee, crush=1.0)], seed=1914, scraps=60)
    finally: Y.p = p


def sail(K): return Y.sail_(K)
