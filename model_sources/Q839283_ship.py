"""
HMS Victory of 1737: whole, or as her site in the western Channel. Used by Q839283_hms_victory_1737.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published measures and the look of the first rates of her time, not her plans: three gun decks, a hundred guns, open galleries aft drawn closed. The site after the reports of the search: bronze guns, anchors, the
rudder, loose timbers and a few pieces of the bottom on a floor of gravel and sand, disturbed by trawls. How the pieces lie is approximate. A grave of some eleven hundred men: nothing of them is shown.
"""
import numpy as np

from hullkit import _q
from meshkit import box, fbm
from sailwarkit import Warship, Heap, pieces
from timberkit import colours, man_of_war, rig_out, floor_timbers, cobble, settle, mound
from woodkit import Copies, anchor, timber, P2
from yardkit import keep

L, B, MD, WL = 53.0, 15.3, 10.0, 6.1
NEW, OLD = colours((0.39, 0.33, 0.24), hull=(0.62, 0.44, 0.17), low=(0.72, 0.69, 0.58), upper=(0.1, 0.15, 0.3), trim=(0.86, 0.67, 0.24))
Y = Warship(L, B, MD, WL, NEW, OLD, tiers=[(0, 10.6, MD + 2.1), (30.0, L, MD + 2.1), (42.6, L, MD + 4.2)], rows=[(6.85, list(np.arange(5.8, 50.5, 3.2)), 0.98, 0.88, 1.15), (8.95, list(np.arange(7.4, 50.5, 3.2)), 0.9, 0.82, 1.0), (10.95, list(np.arange(5.8, 50.5, 3.2)), 0.78, 0.72, 0.85), (13.0, [32.0, 34.6, 37.2, 39.8, 42.4, 45.0], 0.6, 0.58, 0.65)], rail=1.15,
            stem=lambda y: 5.6 * np.clip(1 - np.asarray(y, float) / 11.0, 0, 1) ** 1.8, post=lambda y: 1.6 * np.clip(1 - np.asarray(y, float) / 9.0, 0, 1), sheer=(0.8, 1.6), bow=(15.0, 7.6, 0.9, 0.48), bowy=(1.4, 7.0), stern=(17.0, 12.6, 0.04, 0.66, 1.1, 0.8), sterny=(3.4, 8.0), bilge=4.2, full=(2.0, 3.8), tumble=(6.6, 17.0, 0.34), rise=(0.9, 1.0, 0.3),
            strake=0.46, wales=((5.75, 6.15), (7.75, 8.1), (9.85, 10.1), (12.0, 12.2)), wale=0.13)
C, zd = Y.C, Y.zd


def livery(d, y):
    r = Y.r_of(d, y); w = np.any([(r > a) & (r < b) for a, b in Y.wales[:3]], 0); return np.where(w[:, None], C["wale"], np.where((r < WL - 0.3)[:, None], C["low"], np.where((r > MD + 2.0)[:, None], C["upper"], C["hull"])))


Y.livery = livery


def white(u, v):
    """The white ensign's plain cousin of 1744: St George's cross on white, the Union of 1707 in the corner."""
    if u < 0.45 and v < 0.5: a, b = u / 0.45, v / 0.5; return (0.62, 0.1, 0.08) if min(abs(a - 0.5), abs(b - 0.5)) < 0.09 else (0.86, 0.84, 0.78) if min(abs(a - 0.5), abs(b - 0.5)) < 0.16 or min(abs(a - b), abs(a + b - 1)) < 0.1 else (0.1, 0.17, 0.4)
    return (0.62, 0.1, 0.08) if abs(u - 0.55) < 0.05 or abs(v - 0.5) < 0.09 else (0.88, 0.86, 0.8)


def sail(K):
    from sailkit import cannon
    Y.mode(True); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0)), C); Q.add("gun", cannon(2.6, 0.085, True), "metal"); P = man_of_war(Y, Q, stern=((9.4, 8), (11.5, 8), (13.6, 7)), out=0.9, lanterns=3, hatch=((13.0, 15.4, 1.2), (19.0, 21.6, 1.4), (26.0, 28.4, 1.4)), chan=((9.0, 24.0, 40.0), 10.4), gallery=(48.0, 8.9, 2.05, 3))
    M = [dict(d=8.4, top=18.0, tm=31.6, tg=40.0, yards=[(14.8, 10.0), (28.6, 7.0), (37.6, 4.4)], chan=10.4, foot=1.6, n=7, r=0.48), dict(d=23.8, top=23.0, tm=38.4, tg=48.0, yards=[(19.4, 11.8), (35.0, 8.0), (45.4, 5.0)], chan=10.4, foot=4.2, n=8, r=0.57, crow=1.9), dict(d=39.6, top=15.6, tm=26.0, yards=[(14.2, 6.8), (23.6, 4.9)], crossjack=True, chan=10.8, n=5, r=0.38, crow=1.3, lateen=(10.8, 16.0, 12.4))]
    S, R, V = rig_out(Y, M, (4.6, Y.top(4) + 0.1, 18.0, 0.5, 6.0, []), white, ens=(8.4, 4.4)); m = keep(P); print("sailing", len(m.f)); return [("main", m, "wood"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], Q.list("fit_")


def wreck():
    Y.mode(False); r = np.random.default_rng(1744); Q = cobble(pieces(Copies(L, lambda v: v, _q(0.0, 0)), C)); g = lambda p, s: 3.0 * (fbm(p, 0.14, 88, 3) - 0.56)
    h = keep(floor_timbers(Y, 9.0, 23.0, 1.5, 81, g, gap=0.3) + floor_timbers(Y, 29.0, 41.0, 1.7, 85, g, gap=0.35)).R(0, 0, -0.06).T(0.6, -0.25, 0.0)
    ru = keep([timber([(0, y, -q) for y, q in ((0.0, 0.9), (4.0, 0.75), (7.6, 0.45), (10.4, 0.25))], 0.3, [2.0, 1.7, 1.05, 0.7], C["rib"], up=(0, 0, 1))] + [box(0.42, 0.22, 1.7, C["iron"]).T(0, y, -0.75) for y in (1.0, 3.4, 5.8, 8.0)]).R(0, 0, P2 - 0.05).R(0, 0.7, 0).T(10.6, 0.22, -26.0)
    M = [mound(0.4, 9.6, 2.6, 4.6, 0.45, 0.1, 26, 5, (0.38, 0.36, 0.31))]; H = Heap(-34, 34, -48, 48, 0.14); H.under(h); H.under(ru); [H.under(m) for m in M]
    A = [anchor(4.9, C["iron"], C["rib"], s).R(P2 - 0.06, 0, 0).R(0, a, 0).T(x, 0.26, z) for x, z, a, s in ((-7.6, 25.0, 0.5, False), (9.0, 21.0, 2.4, True), (-10.6, -20.0, 1.3, False))]; [H.under(m) for m in A]; n = 0
    for i in range(500):
        if n >= 41: break
        u = r.random() < 0.6; n += H.drop(Q, "gun", r.normal(0, 4.4) if u else r.uniform(-11, 11), r.normal(0, 13) if u else r.uniform(-30, 30), r.uniform(0, 6.28), r.choice([0.85, 1.0, 1.2, 1.3]), 0.35, 0.12)
    for k, m in dict(plank0=46, plank1=44, plank2=30, beam0=26, beam1=14, frame=40, knee=22, carriage=7).items():
        for _ in range(m): H.drop(Q, k, r.normal(0, 7), r.normal(0, 16), r.uniform(0, 6), r.uniform(0.7, 1.05), 0.4, 0.15)
    for k, m in dict(stone=300, ball=80).items():
        for _ in range(m): H.drop(Q, k, r.normal(0, 4), r.normal(0, 11), r.uniform(0, 6), r.uniform(0.5, 1.1), 1.4, 0.2 if k == "stone" else 0.1)
    settle(H, Q, [h, ru, *M, *A], ["gun", "beam0", "beam1", "frame", "knee", "plank2", "plank1", "plank0", "carriage", "stone", "amphora", "bottle", "bowl", "ball"]); print("lift", 0.0); return [("hull_section", h)], [("ballast", keep(M), "artefact"), ("anchors", keep([*A, ru]), "artefact")], (), Q.list("loose_")
