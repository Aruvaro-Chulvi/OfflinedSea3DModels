"""
The Breadalbane: whole as she sailed for the Arctic in 1853, or as the wreck under the ice off Beechey Island. Used by Q4959197_breadalbane.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and descriptions, not drawings: a bluff wooden barque of 38 m, coppered below. The wreck: upright at some 100 m, whole, two of her three masts standing, the bowsprit broken,
the hole of the ice low in the starboard bow, a small house on the deck. Her wheel was raised in 1983 and is not shown. The deck fittings, what is left in the hold and the cabin are approximate.
"""
import numpy as np

from meshkit import fbm
from timberkit import Barque, colours, ensign
from woodkit import spar

L, B, MD, WL = 38.1, 7.3, 5.4, 3.9
NEW, OLD = colours((0.42, 0.35, 0.25), low=(0.56, 0.33, 0.19), upper=(0.62, 0.5, 0.3))
OLD["low"] = (0.3, 0.38, 0.33)                                       # the copper, green with age
Y = Barque(L, B, MD, WL, NEW, OLD, stem=lambda y: 2.2 * np.clip(1 - np.asarray(y, float) / 6.6, 0, 1) ** 1.6, post=lambda y: 0.9 * np.clip(1 - np.asarray(y, float) / 7.0, 0, 1), sheer=(1.0, 0.8), bow=(9.5, 5.4, 0.85, 0.5), bowy=(1.0, 4.6), stern=(12.0, 7.6, 0.04, 0.62, 1.1, 0.7),
           sterny=(2.3, 5.2), bilge=2.2, full=(1.9, 4.6), tumble=(4.4, 8.0, 0.08), rise=(0.9, 1.0, 0.15), strake=0.4, wales=((4.3, 4.6),), wale=0.07).plan(
    hatch=[(10.8, 12.4, 0.85), (15.2, 17.8, 1.15), (24.6, 26.0, 0.8)], windlass=4.4, pumps=20.6, galley=13.8, house=(31.4, 34.6, 1.5, 1.95), wheel=36.4, cabin=28.2,
    masts=[dict(d=8.2, top=14.0, tm=22.6, tg=28.6, yards=[(12.4, 7.0), (20.6, 5.4), (26.8, 3.8)], stand=14.0), dict(d=19.2, top=15.0, tm=24.2, tg=30.4, yards=[(13.4, 7.4), (22.2, 5.7), (28.6, 4.0)], stand=15.0), dict(d=29.4, top=12.6, tm=22.4, gaff=(10.4, 6.6, 8.6), stand=0)],
    sprit=(1.6, 9.4, 0.42), boats=[(22.6, 0.0, 0.35, 0.62)], cargo=(("cask", "crate"), (0.55, 0.45)))
Y.spots = ((34.0, 1.6, 1.2, 0.8), (9.4, -1.8, 1.0, 0.8))


def cut(p, s):
    d = Y.dist(p); r = Y.r_of(d, p[:, 1]); n = fbm(p, 0.6, 31, 3) - 0.5; j = Y.ragged(p, 9, 0.6)
    H = ((5.4, 2.7, 2.3, 1.15, -1), (14.0, 6.3, 1.5, 0.5, 1), (27.4, 6.3, 1.9, 0.5, -1), (36.2, 6.5, 1.4, 0.6, 1)); return np.max([(1 - np.hypot((d - a) / u + 0.4 * j / u, (r - b) / v) + 0.8 * n) * 2 for a, b, u, v, e in H if e == s], 0)


Y.cut = cut


def fallen(r, b, dk):
    c = Y.C["spar"]
    return [spar(dk(0, 0.7, 1.6), b(0.8, 0.5, -5.8), 0.26, 0.2, c, 10, 6, broken=5), spar(b(0.9, 0.2, -6.4), b(3.4, 0.14, -13.2), 0.18, 0.07, c, 8, 5), spar(dk(1.6, 1.1, 29.0), b(9.6, 0.24, 25.0), 0.28, 0.2, c, 11, 7, broken=4), spar(b(9.9, 0.2, 24.6), b(17.0, 0.12, 20.6), 0.17, 0.07, c, 8, 6),
            spar(dk(-2.4, 1.15, 17.0), b(-10.4, 0.2, 13.4), 0.17, 0.08, c, 9, 7), spar(b(-6.0, 0.16, 20.6), b(-11.0, 0.14, 11.0), 0.15, 0.06, c, 8, 7, mid=True), spar(dk(-1.5, 0.3, 9.6), dk(1.9, 0.4, 14.4), 0.16, 0.08, c, 8, 6), spar(b(6.4, 0.16, 8.0), b(9.6, 0.13, 15.0), 0.13, 0.06, c, 8, 6)] + Y.hanging(r, dk)


def wreck(): return Y.sink(np.random.default_rng(1853), roll=-3.0, sink=0.9, trim=0.01, fallen=fallen)


def sail(K): return Y.sail_(K, ensign((0.62, 0.1, 0.08), (0.62, 0.1, 0.08)))
