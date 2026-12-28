"""M22 head-to-head: draw the sealed confirmation list (docs/M22_HEAD2HEAD_PROTOCOL.md §11, amendment C).

Rule (committed with this script before it is run; methods review of 28 Dec 2026, docs/M22_LOG.md):
  Candidates: the E1 accepted results that the amendment-B replay refused only by the 2-per-1-degree-block cap
  (accepted result file AND outcome "block_cap" in data/processed/m22/walk/e1_walk_log_amendB.csv); expected 74.
  Filters, in this order, using list / result fields only:
    (1) map completeness: vehicular_km / (built_m2 / 1e6) >= the frozen threshold (minimum over the 26 M20 train-H
        towns, as scripts/m22_e1_lists.py; 40.26);
    (2) pool centroid more than 4 km from every town of the frozen E2 set (outputs/m22/e2/towns.json: train-H, E1
        primary, flat; folds 0-4, which include the tuning towns) and from the KAIST / Gung-dong tuning site;
    (3) more than 50 km from every city or site used in M1-M22 (data/raw/boundaries/*.geojson centroids: the M1-M19
        training / evaluation cities including TNg_s0's pretraining corpus; configs/m17_holdout.json metros;
        configs/sites/*.json; m20_pool.USED_EXTRA) -- the same places as the fold-0 overlap check, plus KAIST;
    (4) per 1-degree block, keep the two with the smallest M20 sha256 rank (ties: id).
  N = all survivors, no top-up. If N < 25 nothing is written (exit 3) and the user decides.
Output (public; committed after the draw): configs/m22_confirmation_list.json = rule, input sha256s, step counts,
ordered survivors (id, stratum, region, block, rank), excluded ids with a reason code, sha256 of the id text;
configs/m22_confirmation_ids.txt = the ids, one per line, rank order.
Never read here: town folders (data/processed/m22/towns/), OSM, terrain, any outputs/ measure of a candidate, any
sealed list. Per-town completeness values are used for the pass / fail only and are not written.

    .venv/bin/python scripts/m22_confirm_draw.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
W22 = ROOT / "data" / "processed" / "m22" / "walk"
W20 = ROOT / "data" / "processed" / "m20" / "walk"
RESULTS = W22 / "e1" / "results"
OUT_JSON = ROOT / "configs" / "m22_confirmation_list.json"
OUT_IDS = ROOT / "configs" / "m22_confirmation_ids.txt"
NEAR_TOWN_KM, NEAR_CITY_KM, PER_BLOCK, N_MIN = 4.0, 50.0, 2, 25


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km) from each point of 1 to each point of 2, shape (n1, n2)."""
    la1, lo1, la2, lo2 = (np.radians(np.asarray(x, float)) for x in (lat1, lon1, lat2, lon2))
    a = (np.sin((la1[:, None] - la2[None]) / 2) ** 2
         + np.cos(la1)[:, None] * np.cos(la2)[None] * np.sin((lo1[:, None] - lo2[None]) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def used_places() -> list:
    import geopandas as gpd
    import m20_pool as P
    U = []
    for f in sorted((ROOT / "data" / "raw" / "boundaries").glob("*.geojson")):
        c = gpd.read_file(f).to_crs(4326).geometry.union_all().centroid
        U.append((f.stem, c.y, c.x, "boundaries"))
    for m in json.loads((ROOT / "configs" / "m17_holdout.json").read_text())["metros"]:
        U.append((m["name"], m["lat"], m["lon"], "m17_holdout"))
    for f in sorted((ROOT / "configs" / "sites").glob("*.json")):
        s = json.loads(f.read_text())
        ll = s.get("treasury_lonlat") or s.get("citadel_lonlat") or s.get("centre_lonlat")
        if ll is None:
            raise SystemExit(f"site {f.name} has no lon/lat key")
        U.append((f.stem, ll[1], ll[0], "sites"))
    U += [(k, la, lo, "USED_EXTRA") for k, (la, lo) in P.USED_EXTRA.items()]
    return U


def main() -> int:
    if OUT_JSON.exists() or OUT_IDS.exists():
        raise SystemExit("confirmation list already drawn; refusing to redraw")
    pool = pd.read_csv(ROOT / "configs" / "m20_pool" / "lists" / "train.csv.gz").set_index("id")
    amend = pd.read_csv(W22 / "train_accepted_e1_amendB.csv")
    log = pd.read_csv(W22 / "e1_walk_log_amendB.csv")
    capped = set(log.id[log.outcome == "block_cap"])
    acc = {}
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        if r["outcome"] == "accepted":
            acc[r["id"]] = {k: r[k] for k in ("id", "stratum", "region", "block", "rank", "vehicular_km", "built_m2")}
    cand = sorted(set(acc) - set(amend.id))
    not_cap = [i for i in cand if i not in capped]
    if not_cap:
        raise SystemExit(f"{len(not_cap)} unused accepted results were not refused by the block cap: {not_cap[:5]}")
    steps = {"accepted_results": len(acc), "taken_by_amendB_walk": int(len(set(acc) & set(amend.id))),
             "candidates_block_cap_only": len(cand)}
    excl = {}
    # (1) map completeness, threshold exactly as scripts/m22_e1_lists.py
    H = pd.read_csv(W20 / "train_accepted.csv")
    thr = float((H.vehicular_km / (H.built_m2 / 1e6)).min())
    keep = []
    for i in cand:
        c = acc[i]["vehicular_km"] / (acc[i]["built_m2"] / 1e6)
        (keep if c >= thr else excl.setdefault("completeness_below_threshold", [])).append(i)
    steps["after_1_completeness"] = len(keep)
    # (2) > 4 km from every E2 town and the KAIST tuning site
    e2 = [t["id"] for t in json.loads((ROOT / "outputs" / "m22" / "e2" / "towns.json").read_text())]
    kaist = json.loads((ROOT / "configs" / "sites" / "kaist_gungdong.json").read_text())["centre_lonlat"]
    rlat = np.r_[pool.loc[e2, "lat"].to_numpy(float), kaist[1]]
    rlon = np.r_[pool.loc[e2, "lon"].to_numpy(float), kaist[0]]
    clat, clon = pool.loc[keep, "lat"].to_numpy(float), pool.loc[keep, "lon"].to_numpy(float)
    dmin_town = km(clat, clon, rlat, rlon).min(1)
    excl["within_4km_of_training_or_tuning_town"] = [i for i, d in zip(keep, dmin_town) if d <= NEAR_TOWN_KM]
    keep = [i for i, d in zip(keep, dmin_town) if d > NEAR_TOWN_KM]
    steps["after_2_near_town"] = len(keep)
    # (3) > 50 km from every city / site used in M1-M22
    U = used_places()
    clat, clon = pool.loc[keep, "lat"].to_numpy(float), pool.loc[keep, "lon"].to_numpy(float)
    dmin_city = km(clat, clon, [u[1] for u in U], [u[2] for u in U]).min(1)
    excl["within_50km_of_used_city_or_site"] = [i for i, d in zip(keep, dmin_city) if d <= NEAR_CITY_KM]
    keep = [i for i, d in zip(keep, dmin_city) if d > NEAR_CITY_KM]
    steps["after_3_near_city"] = len(keep)
    steps["used_places"] = len(U)
    # (4) per 1-degree block, the two smallest sha256 ranks (ties: id)
    rows = sorted(({**{k: acc[i][k] for k in ("id", "stratum", "region", "block")}, "rank": int(pool.at[i, "rank"])}
                   for i in keep), key=lambda r: (r["rank"], r["id"]))
    per, sel = {}, []
    for r in rows:
        if per.get(r["block"], 0) < PER_BLOCK:
            sel.append(r)
            per[r["block"]] = per.get(r["block"], 0) + 1
        else:
            excl.setdefault("block_cap_within_confirmation_set", []).append(r["id"])
    steps["after_4_block_cap"] = len(sel)
    excl = {k: sorted(v) for k, v in excl.items() if v}
    if len(sel) < N_MIN:
        print(json.dumps({"steps": steps, "refused": f"N = {len(sel)} < {N_MIN}; nothing written"}, indent=1))
        return 3
    ids_text = "\n".join(r["id"] for r in sel) + "\n"
    inputs = {str(p.relative_to(ROOT)): sha_file(p) for p in (
        ROOT / "configs" / "m20_pool" / "lists" / "train.csv.gz", W22 / "train_accepted_e1_amendB.csv",
        W22 / "e1_walk_log_amendB.csv", W20 / "train_accepted.csv", ROOT / "outputs" / "m22" / "e2" / "towns.json",
        ROOT / "configs" / "m17_holdout.json", Path(__file__).resolve())}
    rep = {"what": "M22 head-to-head sealed confirmation list (protocol §11, amendment C); towns stay sealed until the "
                   "single final run after every arm is frozen",
           "rule": __doc__.split("Rule (", 1)[1].split("Output (", 1)[0].strip(),
           "completeness_threshold": round(thr, 4), "inputs_sha256": inputs, "steps": steps, "N": len(sel),
           "by_stratum": pd.Series([r["stratum"] for r in sel]).value_counts().to_dict(),
           "blocks": len(per), "towns": sel, "excluded": excl,
           "ids_sha256": hashlib.sha256(ids_text.encode()).hexdigest(),
           "utc": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")}
    OUT_IDS.write_text(ids_text)
    OUT_JSON.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("steps", "N", "by_stratum", "blocks", "ids_sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
