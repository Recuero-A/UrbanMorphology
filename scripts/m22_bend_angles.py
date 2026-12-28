"""Sharp-bend audit (docs/M22_LOG.md, 27 Dec 2026; descriptive, dev site KAIST / Gung-dong seeds 1-3 + real OSM).
For every sharp bend of the street-shape measure (turn > 60 deg between the 10 m before and the 10 m after a point of a
drivable street between junctions; the turn is unsigned: left and right both count, 0 = straight on, 180 = U-turn):
its largest turn, whether a footpath joins there (drivable degree 2 but degree >= 3 with paths), whether another drivable
street passes within 5 m without a shared node (looks like a junction, is not one), and whether it is the corner of a
straight-legged L (both 20 m arms straight within 20 deg). Real OSM measured by the same rule.
    .venv/bin/python scripts/m22_bend_angles.py final shape60in_k6
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
os.environ.setdefault("HIER_SITE", "kaist_gungdong")
import m22_shape_dev as D  # noqa: E402

B, S = D.B, D.S
BINS = [("60–100° (corner)", 60, 100), ("100–135°", 100, 135), ("> 135° (hairpin / spike)", 135, 181)]


def audit(N, E, C, Cpoly):
    import shapely
    import m22_hier as H
    N, E, C = np.asarray(N, float), np.asarray(E, int), np.asarray(C, int)
    drv = C != 3
    Ed = E[drv]
    deg_all = np.bincount(E.ravel(), minlength=len(N))
    lines = shapely.linestrings(N[Ed])
    tree = shapely.STRtree(lines)
    out = []
    km = 0.0
    for ids, ks in H.graph_chains(len(N), Ed):
        P = N[ids]
        if not shapely.contains_xy(Cpoly, *P[len(P) // 2]):
            continue
        seg = np.hypot(*np.diff(P, axis=0).T)
        good = np.r_[True, seg > 1e-6]
        P2, idsP = P[good], np.asarray(ids)[good]
        seg = seg[seg > 1e-6]
        s = np.r_[0, np.cumsum(seg)]
        km += s[-1] / 1000
        if len(P2) < 3 or s[-1] < 25:
            continue
        t = np.arange(0, s[-1] + 1e-9, 5.0)
        Q = np.c_[np.interp(t, s, P2[:, 0]), np.interp(t, s, P2[:, 1])]
        m = 2
        ang = H.turn_deg(Q[m:-m] - Q[:-2 * m], Q[2 * m:] - Q[m:-m])
        f = np.r_[0, (ang > 60).astype(int), 0]
        r0, r1 = np.flatnonzero(np.diff(f) == 1), np.flatnonzero(np.diff(f) == -1)
        for a, b in zip(r0, r1):
            j = a + int(np.argmax(ang[a:b]))
            pos = t[j + m]
            p = Q[j + m]
            v = idsP[int(np.argmin(np.abs(s - pos)))]                # chain node nearest the bend
            path_joins = deg_all[v] >= 3
            near = tree.query(shapely.buffer(shapely.points(p), 5.0), predicate="intersects")
            near_other = any(k not in set(ks) for k in near)
            # straight-legged L: the 20 m before and after the bend each turn < 20 deg internally
            i0, i1 = max(0, j + m - 4), min(len(Q) - 1, j + m + 4)
            legs = []
            for A0, A1, A2 in ((i0, (i0 + j + m) // 2, j + m), (j + m, (j + m + i1) // 2, i1)):
                legs.append(H.turn_deg(Q[A1] - Q[A0], Q[A2] - Q[A1])[0] if A1 not in (A0, A2) else 0.0)
            out.append({"angle": float(ang[j]), "path_joins": bool(path_joins), "near_street_5m": bool(near_other),
                        "straight_L": bool(max(legs) < 20)})
    return out, km


def main(tags):
    import pandas as pd
    st, big, mask4, _ = S.site_inputs()
    Cpoly = S.limits_poly(mask4, st.L)
    rows = []
    sets = [("real OSM", None, None)] + [(t, t, "closure") for t in tags]
    if "shape60in_k6" in tags:
        sets.append(("shape60in_k6 + min block", "shape60in_k6", "blocks_opened"))
    for name, tag, stage in sets:
        for seed in ([0] if tag is None else D.SEEDS):
            if tag is None:
                N, E, C = S.real_graph(st)
            else:
                (N, E, C), _ = D.graph(tag, seed, stage)
            b, km = audit(N, E, C, Cpoly)
            for x in b:
                rows.append({"arm": name, "seed": seed, "km": km, **x})
            rows.append({"arm": name, "seed": seed, "km": km, "angle": np.nan})
    df = pd.DataFrame(rows)
    D.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(D.OUT / "bend_angles.csv", index=False)
    res = []
    for name, g in df.groupby("arm", sort=False):
        km = g.groupby("seed")["km"].first().sum()
        b = g.dropna(subset=["angle"]).astype({"path_joins": bool, "near_street_5m": bool, "straight_L": bool})
        r = {"arm": name, "bends_per_km": len(b) / km}
        for bn, lo, hi in BINS:
            r[f"per_km {bn}"] = ((b.angle >= lo) & (b.angle < hi)).sum() / km
        r["share_path_joins"] = b.path_joins.mean()
        r["share_near_street_5m"] = b.near_street_5m.mean()
        r["share_straight_L"] = b.straight_L.mean()
        r["per_km true bends (no path, no near street)"] = (~b.path_joins & ~b.near_street_5m).sum() / km
        res.append(r)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(pd.DataFrame(res).set_index("arm").round(2).T)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
