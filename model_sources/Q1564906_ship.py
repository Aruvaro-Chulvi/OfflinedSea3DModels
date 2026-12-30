"""
HMS Investigator: whole as she sailed in search of Franklin, or as the wreck of Mercy Bay. Used by Q1564906_hms_investigator.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and the accounts of Parks Canada, not drawings: a bluff merchantman strengthened for the ice, ship-rigged forward and with a gaff aft. The wreck: upright and very deep in the silt in some
11 m of water, her deck 8 m down, the masts and much of the bulwarks sheared away by the ice. The deck fittings, how high the silt stands inside and what is left there are approximate.
"""
import numpy as np

from meshkit import fbm
from timberkit import Barque, colours, ensign
from woodkit import spar

L, B, MD, WL = 36.0, 8.6, 5.6, 4.0
NEW, OLD = colours((0.4, 0.34, 0.24), low=(0.56, 0.33, 0.19), upper=(0.1, 0.095, 0.09))
Y = Barque(L, B, MD, WL, NEW, OLD, stem=lambda y: 1.9 * np.clip(1 - np.asarray(y, float) / 6.6, 0, 1) ** 1.6, post=lambda y: 0.9 * np.clip(1 - np.asarray(y, float) / 7.0, 0, 1), sheer=(0.9, 0.8), bow=(8.6, 4.8, 0.85, 0.5), bowy=(1.0, 4.6), stern=(11.0, 7.0, 0.04, 0.64, 1.1, 0.7),
           sterny=(2.3, 5.2), bilge=2.4, full=(1.9, 4.6), tumble=(4.4, 8.0, 0.1), rise=(0.9, 1.0, 0.15), strake=0.4, wales=((4.1, 4.5), (5.5, 5.75)), wale=0.12).plan(
    hatch=[(9.8, 11.4, 0.85), (15.0, 17.4, 1.15), (23.0, 24.4, 0.8)], windlass=4.2, pumps=19.8, galley=12.8, house=(), wheel=33.6, cabin=26.0,
    masts=[dict(d=7.8, top=13.6, tm=22.0, tg=27.6, yards=[(12.0, 7.2), (20.0, 5.6), (26.0, 3.9)]), dict(d=18.4, top=14.8, tm=23.8, tg=29.8, yards=[(13.2, 7.6), (21.8, 5.9), (28.0, 4.1)]), dict(d=28.0, top=12.4, tm=21.6, gaff=(10.2, 6.4, 8.4))],
    sprit=(1.6, 9.4, 0.42), boats=[(21.4, -1.4, 0.35, 0.6), (21.4, 1.4, 0.35, 0.6)], cargo=(("cask", "crate"), (0.65, 0.35)), silt=0.9)
Y.spots = ((30.6, 1.2, 2.2, 1.5), (6.2, -1.9, 1.3, 1.0), (21.6, 2.6, 1.6, 1.0))


def cut(p, s):
    d = Y.dist(p); r = Y.r_of(d, p[:, 1]); n = fbm(p, 0.5, 41, 3) - 0.5; j = Y.ragged(p, 12, 0.9); top = r - (MD + 0.62 + 1.5 * (fbm(np.c_[p[:, 2], p[:, 2] * 0, np.full(len(p), 9.0 * s)], 0.16, 43, 2) - 0.55)) + 0.3 * j
    H = ((31.6, 5.6, 2.4, 1.5, 1), (13.0, 6.0, 2.6, 0.8, -1)); return np.maximum(top, np.max([(1 - np.hypot((d - a) / u + 0.4 * j / u, (r - b) / v) + 0.8 * n) * 2 for a, b, u, v, e in H if e == s], 0))


Y.cut = cut


def fallen(r, b, dk):
    c = Y.C["spar"]
    return [spar(dk(0, 0.6, 1.6), b(-0.6, 0.6, -4.4), 0.26, 0.2, c, 10, 6, broken=5), spar(b(7.2, 0.2, 9.0), b(16.0, 0.16, 14.0), 0.3, 0.2, c, 11, 7, broken=4), spar(b(8.6, 0.18, 20.6), b(13.0, 0.14, 30.0), 0.16, 0.07, c, 8, 6), spar(b(-6.4, 0.16, 26.0), b(-12.4, 0.12, 17.6), 0.15, 0.06, c, 8, 7, mid=True), spar(dk(1.0, 0.25, 8.8), dk(-2.2, 0.35, 14.0), 0.15, 0.07, c, 8, 6)]


def wreck(): return Y.sink(np.random.default_rng(1850), roll=2.5, sink=2.7, trim=-0.012, fallen=fallen, loose=26)


def sail(K): return Y.sail_(K, ensign((0.86, 0.85, 0.8), (0.62, 0.1, 0.08)))
