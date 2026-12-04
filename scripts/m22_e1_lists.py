"""M22: final E1 town lists for E2 (primary = amendment B walk, sensitivity = strict frozen rule), the map-completeness
rule and the D1 density x slope cell counts. docs/M22_LOG.md: "E1 data-quality rule" (as revised by the committee
ruling of 3 Dec), "E1 rule amendment B (post hoc)" (4 Dec), rule D1.

Inputs (train only): data/processed/m22/walk/train_accepted_e1{,_amendB}.csv (written by m22_e1_walk.py summarize
[--amend-b]), data/processed/m20/walk/train_accepted.csv (26 train-H, threshold), train_flat_accepted.csv,
outputs/m22/terrain/terrain_measures.csv (outline density where measured; else computed from the town's real.pkl).
Outputs: configs/m22_e2_e1_ids.txt (primary), configs/m22_e2_e1_ids_strict.txt (sensitivity),
outputs/m22/e1_lists/{completeness.json, d1_cells.csv, d1.json, outline_density.csv}.

    .venv/bin/python scripts/m22_e1_lists.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
W22 = ROOT / "data" / "processed" / "m22" / "walk"
W20 = ROOT / "data" / "processed" / "m20" / "walk"
OUT = ROOT / "outputs" / "m22" / "e1_lists"
LISTS = {"primary": ("train_accepted_e1_amendB.csv", "configs/m22_e2_e1_ids.txt", "amendment B walk (post hoc)"),
         "strict": ("train_accepted_e1.csv", "configs/m22_e2_e1_ids_strict.txt", "strict frozen rule")}
D1_MIN = 15
FLAT_RATIO = 5


def compl(df: pd.DataFrame) -> pd.Series:
    """Completeness measure: vehicular street km inside the outline per km^2 of GHSL built-up surface."""
    return df.vehicular_km / (df.built_m2 / 1e6)


def outline_density(ids: list[str], sets: dict) -> pd.DataFrame:
    T = pd.read_csv(ROOT / "outputs" / "m22" / "terrain" / "terrain_measures.csv")
    have = {i: (k, a, "terrain_measures.csv") for i, k, a in zip(T.id, T.km, T.outline_area_km2)}
    rows = []
    for i in ids:
        if i in have:
            k, a, src = have[i]
        else:                                                    # same quantity as m22_terrain_measures (edges >= 1 m)
            from m20_towns import load_town
            if sets[i] == "E1":
                import m22_e1_walk as E
                r = load_town(i, E.P22())
            else:
                import m20_devlook as DL
                r = load_town(i, DL.paths("train"))
            g = r["vehicular"]["unit_native"]
            L = np.linalg.norm(g.nodes[g.edges[:, 1]] - g.nodes[g.edges[:, 0]], axis=1)
            k, a, src = float(L[L >= 1].sum() / 1e3), float(r["polygon"].area / 1e6), "computed (real.pkl)"
        rows.append({"id": i, "set": sets[i], "km": k, "outline_area_km2": a, "outline_density": k / a, "source": src})
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    H = pd.read_csv(W20 / "train_accepted.csv")
    hm = compl(H)
    thr = float(hm.min())
    rep = {"measure": "vehicular_km / (built_m2 / 1e6), km per km^2 GHSL built-up inside the outline",
           "threshold": thr, "threshold_town": H.id[hm.idxmin()], "threshold_n_trainH": len(H), "lists": {}}
    final = {}
    for name, (csv, ids_file, desc) in LISTS.items():
        D = pd.read_csv(W22 / csv)
        E = D[D.source != "M20 train walk"].copy()
        E["completeness"] = compl(E)
        ex = E[E.completeness < thr]
        keep = E[E.completeness >= thr]
        final[name] = keep
        rep["lists"][name] = {"source": csv, "rule": desc, "walk_total_incl_trainH": len(D), "e1_accepted": len(E),
                              "excluded": ex[["id", "iso3", "completeness"]].to_dict("records"),
                              "e1_final": len(keep), "e1_completeness_min": float(E.completeness.min()),
                              "by_stratum": keep.groupby("stratum").size().to_dict(),
                              "by_band": keep.groupby("band").size().to_dict(),
                              "by_iso3_top": keep.iso3.value_counts().head(8).to_dict()}
        hdr = (f"# E2 E1 town list, {name}: {desc}; data/processed/m22/walk/{csv} minus M20 train-H, minus "
               f"map-completeness exclusions (threshold {thr:.2f} km/km2 built-up, {len(ex)} excluded). "
               f"Written by scripts/m22_e1_lists.py, walk order.")
        (ROOT / ids_file).write_text(hdr + "\n" + "\n".join(keep.id) + "\n")
    (OUT / "completeness.json").write_text(json.dumps(rep, indent=1, default=float))
    # D1 for the primary training set: M20 train-H + E1 primary + flat at 5:1 (all 21 when hill >= 105)
    P = final["primary"]
    F = pd.read_csv(W20 / "train_flat_accepted.csv")
    hill = len(H) + len(P)
    n_flat = min(len(F), hill // FLAT_RATIO)
    sets = {**{i: "M20H" for i in H.id}, **{i: "E1" for i in P.id}, **{i: "M20F" for i in F.id[:n_flat]}}
    band = {**dict(zip(H.id, H.band)), **dict(zip(P.id, P.band)), **{i: "flat" for i in F.id[:n_flat]}}
    if n_flat < len(F):
        raise SystemExit("flat subset would need E2's hash order; not implemented here")
    od = outline_density(list(sets), sets)
    od.to_csv(OUT / "outline_density.csv", index=False)
    q = np.quantile(od.outline_density, [1 / 3, 2 / 3])
    od["density_band"] = pd.cut(od.outline_density, [-np.inf, q[0], q[1], np.inf], labels=["low", "mid", "high"])
    od["slope_band"] = od.id.map(band)
    C = pd.crosstab(od.density_band, od.slope_band).reindex(columns=["flat", "A", "B"], fill_value=0)
    C.to_csv(OUT / "d1_cells.csv")
    cells = [{"density": d, "slope": s, "n": int(C.loc[d, s]), "claim_ok": bool(C.loc[d, s] >= D1_MIN)}
             for d in C.index for s in C.columns]
    (OUT / "d1.json").write_text(json.dumps({"n_towns": len(od), "tercile_cuts_km_per_km2": [float(x) for x in q],
                                             "cuts_computed_on": "primary training set (M20 train-H + E1 primary + "
                                             "M20 train-flat)", "min_for_cell_claim": D1_MIN, "cells": cells,
                                             "density_source_counts": od.source.value_counts().to_dict()}, indent=1))
    print(json.dumps(rep, indent=1, default=float))
    print(f"D1 cuts {q.round(2)}  (n={len(od)})")
    print(C.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
