"""Street-shape test: the added analyses fixed in the pre-test amendment (docs/M22_LOG.md, 28 Dec 2026, items 4-5).
Descriptive secondaries beside the pre-registered readings of scripts/m22_shape.py summarize:
  bends  - sharp bends per km by angle class (60-100, 100-135, > 135 deg), share that are straight-legged L corners
           (both 20 m legs straight within 20 deg), and the bend rate measured with 20 m arms instead of 10 m
           (OSM corners are rounded with extra points, generated ones are sharp vertices); real / controls off / on.
  blocks - block compliance (share of blocks >= 2,500 m2) among faces with at least one removable chain (local streets
           only, different faces on its two sides); every tiny face left after block opening by reason:
           bounded by main roads only (no removable chain) / protected by the corner rule (every removable chain would
           leave a sharp corner) / removal undone for connectivity (every allowed chain is a bridge of the drivable graph:
           the faces are closed by a crossing without a junction) / other (still removable: round or one-per-junction
           limit); slivers (< 5 m mean width = 2 area / perimeter) flagged in every reason.
Same towns, seeds, crops and polygon as the test. Server: nice 19, one thread.
    SHAPE_ARM=shape python scripts/m22_shape_extra.py            # or shape_resample
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import m22_shape as SH  # noqa: E402
import m22_hier as H  # noqa: E402

BINS = [("60-100", 60, 100), ("100-135", 100, 135), ("over135", 135, 181)]
SLIVER_M = 5.0


def load(f):
    with gzip.open(f) as fh:
        return json.load(fh)


def bend_rows(N, E, C, poly, arm_m):
    """Every sharp bend (> 60 deg, arms of arm_m) on drivable chains whose middle lies in poly: angle, straight-L flag."""
    import shapely
    N, E, C = np.asarray(N, float), np.asarray(E, int).reshape(-1, 2), np.asarray(C, int)
    E = E[C != 3]
    out, km = [], 0.0
    if not len(E):
        return out, km
    m = int(arm_m / 5.0)
    for ids, _ in H.graph_chains(len(N), E):
        P = N[ids]
        if not shapely.contains_xy(poly, *P[len(P) // 2]):
            continue
        seg = np.hypot(*np.diff(P, axis=0).T)
        P = P[np.r_[True, seg > 1e-6]]
        seg = seg[seg > 1e-6]
        s = np.r_[0, np.cumsum(seg)]
        km += s[-1] / 1000
        if len(P) < 3 or s[-1] < 2 * arm_m + 5.0:
            continue
        t = np.arange(0, s[-1] + 1e-9, 5.0)
        Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
        ang = H.turn_deg(Q[m:-m] - Q[:-2 * m], Q[2 * m:] - Q[m:-m])
        f = np.r_[0, (ang > 60).astype(int), 0]
        for a, b in zip(np.flatnonzero(np.diff(f) == 1), np.flatnonzero(np.diff(f) == -1)):
            j = a + int(np.argmax(ang[a:b])) + m
            i0, i1 = max(0, j - 4), min(len(Q) - 1, j + 4)
            legs = []
            for A0, A1, A2 in ((i0, (i0 + j) // 2, j), (j, (j + i1) // 2, i1)):
                legs.append(H.turn_deg(Q[A1] - Q[A0], Q[A2] - Q[A1])[0] if A1 not in (A0, A2) else 0.0)
            out.append({"angle": float(ang[j - m]), "straight_L": bool(max(legs) < 20)})
    return out, km


def block_audit(N, E, C, poly, mb=2500.0, max_bend=60.0):
    """Faces of the drivable network with centroid in poly: area, sliver flag, removable-chain flag, and for tiny ones
    the reason they are left (see module doc)."""
    import networkx as nx
    import shapely
    N, E, C = np.asarray(N, float), np.asarray(E, int).reshape(-1, 2), np.asarray(C, int)
    drv = np.flatnonzero(C != 3)
    Ed, Cd = E[drv], C[drv]
    if not len(Ed):
        return []
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(shapely.linestrings(N[Ed])))))
    if not len(faces):
        return []
    area, perim = shapely.area(faces), shapely.length(shapely.get_exterior_ring(faces))
    cen = shapely.get_coordinates(shapely.centroid(faces))
    inside = shapely.contains_xy(poly, cen[:, 0], cen[:, 1])
    tree = shapely.STRtree(faces)
    ch = H.graph_chains(len(N), Ed)
    mids, nrm, local = [], [], []
    for ids, ks in ch:
        P = N[ids]
        d = np.diff(P, axis=0)
        j = int(np.argmax(np.hypot(*d.T)))
        L = float(np.hypot(*d[j]))
        local.append(L > 1e-6 and bool((Cd[ks] == 2).all()))
        mids.append((P[j] + P[j + 1]) / 2)
        nrm.append(np.array([-d[j, 1], d[j, 0]]) / max(L, 1e-9))
    mids, nrm = np.array(mids), np.array(nrm)

    def face_of(pts):
        f = np.full(len(pts), -1)
        ii, jj = tree.query(shapely.points(pts), predicate="within")
        f[ii] = jj
        return f
    fl, fr = face_of(mids + 0.5 * nrm), face_of(mids - 0.5 * nrm)
    deg = np.bincount(Ed.ravel(), minlength=len(N))
    nb = [[] for _ in range(len(N))]
    for a_, b_ in Ed:
        nb[a_].append(b_)
        nb[b_].append(a_)
    corner_block = np.zeros(len(ch), bool)
    for c, (ids, _) in enumerate(ch):
        for j, nxt in ((ids[0], ids[1]), (ids[-1], ids[-2])):
            if deg[j] == 3:
                rest = list(nb[j])
                rest.remove(nxt)
                w1, w2 = rest
                if w1 == w2 or H.turn_deg(N[j] - N[w1], N[w2] - N[j])[0] > max_bend:
                    corner_block[c] = True
    G = nx.Graph()
    G.add_edges_from(map(tuple, Ed.tolist()))
    br = {frozenset(e) for e in nx.bridges(G)}
    is_bridge = np.array([any(frozenset(Ed[k]) in br for k in ks) for _, ks in ch])
    by_face = {}
    for c in range(len(ch)):
        if fl[c] != fr[c]:
            for f_ in (fl[c], fr[c]):
                if f_ >= 0:
                    by_face.setdefault(int(f_), []).append(c)
    rows = []
    for f_ in np.flatnonzero(inside):
        cs = by_face.get(int(f_), [])
        rem = [c for c in cs if local[c]]
        r = {"area": float(area[f_]), "tiny": bool(area[f_] < mb), "removable": bool(rem),
             "sliver": bool(2 * area[f_] / max(perim[f_], 1e-9) < SLIVER_M), "reason": ""}
        if r["tiny"]:
            if not rem:
                r["reason"] = "bounded by main roads only"
            elif corner_block[rem].all():
                r["reason"] = "protected by the corner rule"
            elif is_bridge[[c for c in rem if not corner_block[c]]].all():
                r["reason"] = "removal undone for connectivity"
            else:
                r["reason"] = "other (still removable)"
        rows.append(r)
    return rows


def main():
    import pandas as pd
    import m22_e0_diagnosis as E0
    frozen = json.loads(SH.FROZEN.read_text())[SH.ARM]
    H.SHAPE.update(frozen)
    out_dir = SH.OUT
    bends, blocks, kms = [], [], []
    towns = sorted({SH.E3.parse(j)[0] for j in SH.jobs()})
    for ti, sid in enumerate(towns):
        real, _, _, (ox, oy) = H.crop_inputs(sid)
        Cpoly = E0.unit_C(real, ox, oy)
        gr = real["vehicular"]["unit_native"]
        graphs = [("real", 0, (np.asarray(gr.nodes, float), np.asarray(gr.edges, int), np.asarray(gr.edge_class, int)))]
        for seed in (1, 2):
            for arm, f in (("on", SH.E3.result_file(f"{sid}__s{seed}__shape")),
                           ("off", SH.E3_RES / f"{sid}__s{seed}__base.json.gz")):
                if f.exists():
                    g = load(f)["variants"]["default"]["closure"]["graph"]
                    graphs.append((arm, seed, (np.asarray(g["nodes"], float).reshape(-1, 2) + [ox, oy],
                                               np.asarray(g["edges"], int).reshape(-1, 2), np.asarray(g["cls"], int))))
        for arm, seed, (N, E, C) in graphs:
            for arm_m in (10.0, 20.0):
                b, km = bend_rows(N, E, C, Cpoly, arm_m)
                kms.append({"town": sid, "arm": arm, "seed": seed, "arm_m": arm_m, "km": km, "bends": len(b),
                            **{f"n_{n}": sum(lo <= x["angle"] < hi for x in b) for n, lo, hi in BINS},
                            "n_straight_L": sum(x["straight_L"] for x in b)})
            for r in block_audit(N, E, C, Cpoly):
                blocks.append({"town": sid, "arm": arm, "seed": seed, **r})
        print(f"{ti + 1}/{len(towns)} {sid}", flush=True)
    K, B = pd.DataFrame(kms), pd.DataFrame(blocks)
    K.to_csv(out_dir / "shape_extra_bends.csv", index=False)
    B.to_csv(out_dir / "shape_extra_blocks.csv", index=False)
    res = {"arm": SH.ARM, "towns": len(towns)}
    # bends: per town (mean over seeds) rate, median over towns; plus pooled
    for (arm, arm_m), g in K.groupby(["arm", "arm_m"]):
        t = g.groupby("town")[["km", "bends", "n_60-100", "n_100-135", "n_over135", "n_straight_L"]].sum()
        t = t[t.km > 0]
        key = f"bends_{arm}_{int(arm_m)}m"
        res[key] = {"median_town_per_km": float((t.bends / t.km).median()),
                    "pooled_per_km": float(t.bends.sum() / t.km.sum()),
                    **{f"pooled_per_km_{n}": float(t[f"n_{n}"].sum() / t.km.sum()) for n, _, _ in BINS},
                    "share_straight_L": float(t.n_straight_L.sum() / max(t.bends.sum(), 1))}
    # blocks
    for arm, g in B.groupby("arm"):
        per = g.groupby(["town", "seed"])
        comp = per.apply(lambda x: (x.area[x.removable] >= 2500).mean() if x.removable.any() else np.nan)
        allc = per.apply(lambda x: (x.area >= 2500).mean())
        res[f"blocks_{arm}"] = {
            "share_ge_min_all_median_town": float(allc.groupby(level=0).mean().median()),
            "share_ge_min_among_removable_median_town": float(comp.groupby(level=0).mean().median()),
            "faces": int(len(g)), "tiny": int(g.tiny.sum()),
            "tiny_by_reason": {k: int(v) for k, v in g[g.tiny].reason.value_counts().items()} if arm == "on" else None,
            "tiny_sliver_share": float(g[g.tiny].sliver.mean()) if g.tiny.any() else None,
            "tiny_sliver_by_reason": ({k: float(v) for k, v in g[g.tiny].groupby("reason").sliver.mean().items()}
                                      if arm == "on" else None)}
    (out_dir / "shape_extra_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
