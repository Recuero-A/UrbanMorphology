"""Shared vectoriser: round-trip check on the tuning towns' real networks (docs/M22_LOG.md, amendment B2).

Real OSM vehicular graph of each tuning town (E2 folds 1-4 towns of configs/m22_h2h_tuning_towns.txt) -> raster at
8 m (2,048 m crop, 256 px) -> optional degradation -> vectorise (grid of settings) -> class rule (main roads = highest
length-weighted betweenness up to the real main share of the tuning towns) -> §5 measures vs the real graph.
Degradations (fixed seeds): clean; breaks (one 3 x 3 px hole per 300 m of road); blur (Gaussian sigma 1 px, then
the image is a probability map read at the vectoriser threshold); speckle (0.2 % of pixels flipped on).
Error per run = the §5 composite |log| error (scripts/m22_factorial_summary.composite) + street km and junctions/km2
errors reported beside it. Output outputs/m22/h2h/vectorise_check/{runs.csv, summary.json}; the chosen setting =
lowest mean composite error over all degradations (ties: simpler = fewer px closed, shorter spur, smaller tolerance).
    python scripts/m22_vectorise_check.py          (server, nice 19, one thread)
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = Path(os.environ.get("VEC_OUT", ROOT / "outputs" / "m22" / "h2h" / "vectorise_check"))
EXACT = os.environ.get("VEC_EXACT", "0") == "1"   # amendment D5 re-run: the comparison's junction-graph class rule
GRID = {"close_px": (0, 1, 2), "spur_m": (0.0, 15.0, 30.0), "dp_m": (2.0, 4.0, 8.0)}
DEGR = ("clean", "breaks", "blur", "speckle")
L, RES = 2048.0, 8.0


def junction_segments(E, n_nodes):
    """Group edges into street segments between junctions / ends: chains through degree-2 nodes. Returns seg[k] =
    segment id of edge k and the segment end nodes (a, b); a pure cycle gets a == b."""
    E = np.asarray(E, int).reshape(-1, 2)
    deg = np.bincount(E.ravel(), minlength=n_nodes)
    inc = [[] for _ in range(n_nodes)]
    for k, (a, b) in enumerate(E):
        inc[a].append(k); inc[b].append(k)
    seg, ends = np.full(len(E), -1), []
    for k0 in range(len(E)):
        if seg[k0] >= 0:
            continue
        sid, tips = len(ends), []
        seg[k0] = sid
        for start in E[k0]:                               # walk both ways from edge k0 through degree-2 nodes
            v, prev = int(start), k0
            while deg[v] == 2:
                nxt = [k for k in inc[v] if k != prev]
                if not nxt or seg[nxt[0]] >= 0:
                    break
                prev = nxt[0]
                seg[prev] = sid
                a, b = E[prev]
                v = int(b if a == v else a)
            tips.append(v)
        ends.append((tips[0], tips[1]))
    return seg, ends


def class_rule(N, E, main_share, exact=False):
    """Edge classes: 1 (main) for the edges of highest length-weighted betweenness until their length share reaches
    main_share, else 2.
    ``exact`` (head-to-head runner, protocol amendment D5): betweenness on the junction graph of the given (drivable)
    edges: chains through degree-2 nodes are one segment of summed length; lengths in whole decimetres; a MultiGraph,
    so parallel segments between the same two junctions are kept (networkx gives the flow to the shortest ones, split
    equally on a tie); self-loop segments and pure cycles score 0; scores rounded to 1e-12. Segments are taken in
    decreasing score (ties: lower segment id) and added whole until the cumulative length share first reaches
    main_share (the last one may overshoot by at most one segment).
    Plain mode (the vectoriser check before amendment D): per-edge betweenness with float lengths."""
    import networkx as nx
    N, E = np.asarray(N, float), np.asarray(E, int).reshape(-1, 2)
    C = np.full(len(E), 2)
    if not len(E):
        return C
    ln = np.hypot(*(N[E[:, 0]] - N[E[:, 1]]).T)
    if exact:
        seg, ends = junction_segments(E, len(N))
        sl = np.bincount(seg, weights=ln, minlength=len(ends))
        G = nx.MultiGraph()
        for sid, (a, b) in enumerate(ends):
            if a != b:
                G.add_edge(int(a), int(b), key=sid, w=int(round(sl[sid] * 10)))
        ss = np.zeros(len(ends))
        if G.number_of_edges():
            for e, v in nx.edge_betweenness_centrality(G, weight="w", normalized=True).items():
                ss[e[2]] = v
        ss = np.round(ss, 12)
        order = np.lexsort((np.arange(len(ends)), -ss))
        cum = np.cumsum(sl[order]) / ln.sum()
        main = order[: int(np.searchsorted(cum, main_share)) + 1]
        C[np.isin(seg, main)] = 1
        return C
    G = nx.Graph()
    for k, (a, b) in enumerate(E):
        G.add_edge(int(a), int(b), w=float(ln[k]), k=k)
    bc = nx.edge_betweenness_centrality(G, weight="w", normalized=True)
    score = np.zeros(len(E))
    for (a, b), v in bc.items():
        score[G[a][b]["k"]] = v
    order = np.argsort(-score, kind="stable")
    cum = np.cumsum(ln[order]) / ln.sum()
    C[order[: int(np.searchsorted(cum, main_share)) + 1]] = 1
    return C


def degrade(img, kind, rng):
    from scipy import ndimage
    if kind == "clean":
        return img.astype(float)
    d = img.copy()
    if kind == "breaks":
        on = np.argwhere(d)
        k = max(1, int(len(on) * RES / 300.0))
        for r, c in on[rng.choice(len(on), min(k, len(on)), replace=False)]:
            d[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = False
        return d.astype(float)
    if kind == "blur":
        return np.clip(ndimage.gaussian_filter(d.astype(float), 1.0) * 2.5, 0, 1)
    if kind == "speckle":
        m = rng.random(d.shape) < 0.002
        return (d | m).astype(float)
    raise ValueError(kind)


def main():
    import pandas as pd
    import m22_e0_diagnosis as E0
    import m22_hier as H
    import m22_factorial_summary as FS
    from m22_road_classes import Field
    from urbanmorph.graphs.vectorise import rasterise, vectorise
    towns = [l.strip() for l in (ROOT / "configs" / "m22_h2h_tuning_towns.txt").read_text().splitlines()
             if l.strip() and not l.startswith("#") and l.strip() != "kaist_gungdong"][:5]   # the 5 drawn first (D7)
    data = {}
    for sid in towns:
        real, _, _, (ox, oy) = H.crop_inputs(sid)
        g = real["vehicular"]["unit_native"]
        RN, RE, RC = np.asarray(g.nodes, float), np.asarray(g.edges, int), np.asarray(g.edge_class, int)
        F = Field(real["terrain32"])
        Cpoly, land = E0.unit_C(real, ox, oy), E0.land_km2(F, ox, oy)
        ln = np.hypot(*(RN[RE[:, 0]] - RN[RE[:, 1]]).T)
        data[sid] = dict(RN=RN, RE=RE, RC=RC, F=F, Cpoly=Cpoly, land=land, ox=ox, oy=oy,
                         main_share=float(ln[np.isin(RC, (0, 1))].sum() / ln.sum()))
    main_share = float(np.median([d["main_share"] for d in data.values()]))

    def meas(N, E, C, d):
        g = {**E0.measure(N, E, C, d["Cpoly"], d["F"], d["land"]), **H.added_measures(N, E, C, d["Cpoly"], d["land"]),
             **H.shape_measures(N, E, C, d["Cpoly"], d["land"])}
        return FS.measures(g), g
    rows = []
    for sid, d in data.items():
        RN, RE, RC = d["RN"], d["RE"], d["RC"]
        real_m, real_g = meas(RN, RE, RC, d)
        drv = RC != 3
        img = rasterise(RN - [d["ox"], d["oy"]], RE[drv], L, RES)
        for kind in DEGR:
            src = degrade(img, kind, np.random.default_rng([int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16), DEGR.index(kind)]))
            for cp, sp, dp in itertools.product(*GRID.values()):
                Nv, Ev = vectorise(src, RES, threshold=0.5, close_px=cp, spur_m=sp, dp_m=dp)
                Cv = class_rule(Nv, Ev, main_share, exact=EXACT)
                gm, gg = meas(Nv + [d["ox"], d["oy"]], Ev, Cv, d)
                rows.append({"town": sid, "degradation": kind, "close_px": cp, "spur_m": sp, "dp_m": dp,
                             "composite_err": FS.composite(gm, real_m),
                             "km_err": abs(np.log((gg.get("km_per_km2", 0) + 0.1) / (real_g.get("km_per_km2", 0) + 0.1))),
                             "junction_err": abs(np.log((gg.get("junctions_per_km2", 0) + 1) /
                                                        (real_g.get("junctions_per_km2", 0) + 1))),
                             **{f"gen_{k}": v for k, v in gm.items()}, **{f"real_{k}": v for k, v in real_m.items()}})
        print(sid, "done", flush=True)
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "runs.csv", index=False)
    key = list(GRID)
    agg = R.groupby(key)[["composite_err", "km_err", "junction_err"]].mean().reset_index()
    agg = agg.sort_values(["composite_err", "close_px", "spur_m", "dp_m"])
    best = agg.iloc[0].to_dict()
    by_deg = R.merge(agg.iloc[:1][key], on=key).groupby("degradation")[["composite_err", "km_err", "junction_err"]].mean()
    res = {"towns": towns, "class_rule": "junction graph (amendment D5)" if EXACT else "per edge", "main_share_rule": main_share, "chosen": {k: best[k] for k in key},
           "chosen_mean_errors": {k: best[k] for k in ("composite_err", "km_err", "junction_err")},
           "chosen_by_degradation": by_deg.round(4).to_dict(orient="index"),
           "top5": agg.head(5).round(4).to_dict(orient="records")}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
