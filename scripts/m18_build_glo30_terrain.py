"""Milestone 18, decision D7 (c): Copernicus GLO-30 versions of the M12 terrain inputs, for the TNg backbone.

    python scripts/m18_build_glo30_terrain.py --list     # which tiles / 1-degree GLO-30 cells (no download, no write)
    python scripts/m18_build_glo30_terrain.py            # fetch missing cells, build arrays, norm, audit, manifest

Scope: exactly the development tiles (train, val, val_t) that have LiDAR terrain today, i.e. whose
data/processed/m12/terrain/<sid>.npz has a DEM (valid.any()): Spain (IGN MDT05) and the US (3DEP). The test splits are
filtered out by the repo's own split helper (``load_index_m12`` without test) BEFORE any request, as
scripts/m12_fetch_dem.py does; the script refuses to run inside the authorised final test (M12_INCLUDE_TEST=yes).
Japanese tiles (no DEM, valid = 0) are not built: TNg reads their unchanged M12 arrays (scripts/m18_train_tng.py).

Source: Copernicus DEM GLO-30 public COGs (1 arc-second DSM, EGM2008 heights) from the public AWS bucket
(https://copernicus-dem-30m.s3.amazonaws.com, no account), the source M15/M16 already use. Cells already cached in
data/raw/dem/glo30_src (M15/M17) or data/raw/m16/glo30 (M16) are reused read-only; missing ones are downloaded into
data/raw/dem/glo30_src (git-ignored). Every cell's URL, path, size and sha256 goes into the manifest.

Per tile: the 1-degree cells of the city are mosaicked on their native grid (bounds snapped to the source pixel
edges, so no hidden half-pixel shift), then reprojected to the tile's UTM CRS on the SAME 4 m grid as the M12 arrays
(tile + 256 m margin, 256 x 256, row 0 = north; transform from_origin(xmin - 256, ymax + 256, 4, 4)) with bilinear
resampling, exactly as terrain.data.tile_terrain does for the LiDAR rasters. The arrays are a 30 m surface sampled at
4 m, not 4 m data.

Outputs:
* data/processed/m18/terrain_glo30/<sid>.npz: ``elev`` (GLO-30, float32, 0 where invalid), ``valid`` (GLO-30 finite),
  and ``water``, ``struct_label`` copied unchanged from the M12 LiDAR npz (same keys, dtypes and shapes);
* data/processed/m18/terrain_glo30/norm.json: the M12 normalisation recipe (scripts/m12_prepare_data.py, same seed
  and tile order) applied to the GLO-30 training tiles; the recipe is first re-run on the LiDAR arrays and must
  reproduce data/processed/m12/terrain/norm.json;
* outputs/m18/glo30/manifest.json (provenance), audit_tiles.csv and audit_cities.csv (GLO-30 vs LiDAR on the same
  grid, inside the 512 m tile).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from urbanmorph.config import PROJECT_ROOT
from urbanmorph.data.m12_index import DEV_SPLITS, TEST_SPLITS, load_index_m12, test_authorised

M12 = PROJECT_ROOT / "data" / "processed" / "m12" / "terrain"
OUT = PROJECT_ROOT / "data" / "processed" / "m18" / "terrain_glo30"
REP = PROJECT_ROOT / "outputs" / "m18" / "glo30"
GLO_SRC = PROJECT_ROOT / "data" / "raw" / "dem" / "glo30_src"
GLO_CACHES = (GLO_SRC, PROJECT_ROOT / "data" / "raw" / "m16" / "glo30")
GLO_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"
UA = {"User-Agent": "UrbanMorph research (KAIST student project; M18 GLO-30 leakage control)"}
MARGIN, RES, N, TILE = 256.0, 4.0, 256, 512.0
CORE = (slice(64, 192), slice(64, 192))                     # the 512 m tile inside the margin grid
COUNTRIES = ("spain", "united_states")
SOURCE = {"provider": "Copernicus DEM GLO-30 Public (COP-DEM_GLO-30-DGED), AWS Open Data COG release",
          "type": "DSM (surface model: includes buildings, trees and infrastructure)",
          "native_resolution": "1 arc-second (about 30.9 m N-S, 23-26 m E-W at 32-42 deg N)", "crs": "EPSG:4326",
          "vertical_datum": "EGM2008 (not converted; the LiDAR arrays are REDNAP / NAVD88: compare slopes and relative "
                            "elevations, or de-biased differences)",
          "url_template": GLO_URL, "bucket_readme": "https://copernicus-dem-30m.s3.amazonaws.com/readme.html",
          "licence": "Copernicus DEM GLO-30 Public licence: free of charge, attribution required",
          "attribution": "Produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space "
                         "GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved "
                         "(wording as in docs/M16_TERRAIN_SOURCES.md section 6; verify the years before publication)"}


def cell_name(la: int, lo: int) -> str:
    ns, ew = ("N" if la >= 0 else "S"), ("E" if lo >= 0 else "W")
    return f"Copernicus_DSM_COG_10_{ns}{abs(la):02d}_00_{ew}{abs(lo):03d}_00_DEM"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def select_tiles() -> pd.DataFrame:
    """Development tiles of Spain and the US with LiDAR terrain today. Test splits never enter: the index helper drops
    them unless the authorised final test is running, and that case is refused."""
    assert not test_authorised(), "refusing to run inside the authorised final test (M12_INCLUDE_TEST=yes)"
    idx = load_index_m12(include_test=False)
    idx = idx[idx.split.isin(DEV_SPLITS) & idx.country.isin(COUNTRIES)]
    assert not idx.split.isin(TEST_SPLITS).any()
    has = [bool((M12 / f"{s}.npz").exists() and np.load(M12 / f"{s}.npz")["valid"].any()) for s in idx.sample_id]
    return idx[has].reset_index(drop=True)


def lonlat_box(r, pad_m: float):
    from pyproj import Transformer
    t = Transformer.from_crs(r.crs, "EPSG:4326", always_xy=True)
    xs = np.linspace(r.xmin - pad_m, r.xmax + pad_m, 9)
    ys = np.linspace(r.ymin - pad_m, r.ymax + pad_m, 9)
    X, Y = np.meshgrid(xs, ys)
    lo, la = t.transform(X.ravel(), Y.ravel())
    return min(lo), min(la), max(lo), max(la)


def cells_of_box(b) -> list[str]:
    return [cell_name(la, lo) for la in range(math.floor(b[1]), math.floor(b[3]) + 1)
            for lo in range(math.floor(b[0]), math.floor(b[2]) + 1)]


def cells_for(sub: pd.DataFrame, pad_m: float = MARGIN + 600.0):
    """(lon/lat box of a city's tiles + margin + 600 m of resampling context, the 1-degree cells it touches)."""
    boxes = [lonlat_box(r, pad_m) for r in sub.itertuples()]
    b = (min(x[0] for x in boxes), min(x[1] for x in boxes), max(x[2] for x in boxes), max(x[3] for x in boxes))
    return b, cells_of_box(b)


def fetch(name: str, log: list) -> Path:
    for d in GLO_CACHES:
        if (d / f"{name}.tif").exists():
            p = d / f"{name}.tif"
            log.append({"name": name, "url": GLO_URL.format(n=name), "path": str(p.relative_to(PROJECT_ROOT)),
                        "origin": f"reused from the local cache {d.relative_to(PROJECT_ROOT)} (fetched in an earlier "
                                  "milestone from the same URL)", "bytes": p.stat().st_size, "sha256": sha256(p)})
            return p
    GLO_SRC.mkdir(parents=True, exist_ok=True)
    p, part = GLO_SRC / f"{name}.tif", GLO_SRC / f"{name}.tif.part"
    url = GLO_URL.format(n=name)
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(part, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b)
            break
        except Exception as e:                                       # transient network errors: back off
            if k == 3:
                raise RuntimeError(f"GLO-30 cell {name} could not be fetched from {url}: {e!r}") from e
            print(f"  retry {k + 1}: {type(e).__name__}", flush=True)
            time.sleep(5 * (k + 1))
    import rasterio
    with rasterio.open(part) as s:                                   # validate before accepting
        assert s.crs.to_epsg() == 4326 and s.count == 1, (name, s.crs, s.count)
    os.replace(part, p)
    log.append({"name": name, "url": url, "path": str(p.relative_to(PROJECT_ROOT)),
                "origin": "downloaded " + datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "bytes": p.stat().st_size, "sha256": sha256(p)})
    print(f"  fetched {name} {p.stat().st_size / 1e6:.1f} MB", flush=True)
    return p


def mosaic(paths: list[Path], box):
    """Mosaic of the 1-degree cells over ``box`` on their own pixel grid (bounds snapped outward to pixel edges)."""
    import rasterio
    from rasterio.merge import merge
    srcs = [rasterio.open(p) for p in paths]
    try:
        r0 = srcs[0]
        rx, ry = r0.res
        for s in srcs:
            assert np.allclose(s.res, (rx, ry), rtol=0, atol=1e-12), ("mixed GLO-30 spacing", s.name, s.res)
            assert abs(((s.transform.c - r0.transform.c) / rx) - round((s.transform.c - r0.transform.c) / rx)) < 1e-6
        x0, y1 = r0.transform.c, r0.transform.f
        w = x0 + math.floor((box[0] - x0) / rx) * rx
        e = x0 + math.ceil((box[2] - x0) / rx) * rx
        n = y1 - math.floor((y1 - box[3]) / ry) * ry
        s_ = y1 - math.ceil((y1 - box[1]) / ry) * ry
        nodata = r0.nodata
        arr, tr = merge(srcs, bounds=(w, s_, e, n), nodata=nodata if nodata is not None else np.nan)
        assert abs((tr.c - x0) / rx - round((tr.c - x0) / rx)) < 1e-6 and abs((y1 - tr.f) / ry - round((y1 - tr.f) / ry)) < 1e-6
        return arr[0].astype(np.float32), tr, nodata, (rx, ry)
    finally:
        for s in srcs:
            s.close()


def tile_grid(r, arr, tr, nodata):
    """The tile's M12 grid (identical to terrain.data.tile_terrain), bilinear from the GLO-30 mosaic."""
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    dst = np.full((N, N), np.nan, np.float32)
    reproject(arr, dst, src_transform=tr, src_crs="EPSG:4326", src_nodata=nodata if nodata is not None else np.nan,
              dst_transform=from_origin(r.xmin - MARGIN, r.ymin + TILE + MARGIN, RES, RES), dst_crs=r.crs,
              dst_nodata=np.nan, resampling=Resampling.bilinear)
    return dst


def norm_recipe(tiles: pd.DataFrame, load) -> dict:
    """scripts/m12_prepare_data.py normalisation, verbatim: training tiles with a full DEM, in city-code order, one
    shared generator seeded 0 (tiles without a DEM draw nothing, so dropping them keeps the draws identical)."""
    rel, slopes = [], []
    rng = np.random.default_rng(0)
    for _, sub in tiles.groupby("city_code"):
        for r in sub.itertuples():
            elev, valid = load(r.sample_id)
            if r.split == "train" and valid.all():
                gy, gx = np.gradient(elev, RES)
                slopes.append(np.percentile(np.hypot(gx, gy)[64:192, 64:192], 90))
                a = rng.integers(64, 192, (200, 2))
                b = np.clip(a + rng.integers(-24, 25, (200, 2)), 0, N - 1)
                rel.append(elev[b[:, 0], b[:, 1]] - elev[a[:, 0], a[:, 1]])
    return {"elev_scale": float(np.std(np.concatenate(rel))), "slope_scale": float(np.median(slopes)),
            "n_tiles": len(slopes)}


def slope4(z):
    gy, gx = np.gradient(z.astype(float), RES)
    return np.hypot(gx, gy)


def slope32(z):
    k = 8
    c = z.reshape(N // k, k, N // k, k).mean(axis=(1, 3))
    gy, gx = np.gradient(c, 32.0)
    return np.hypot(gx, gy)[8:24, 8:24]                            # the 512 m tile at 32 m


def audit_row(r, gz, lz):
    d = (gz - lz)[CORE]
    sg, sl = slope4(gz)[CORE], slope4(lz)[CORE]
    Sg, Sl = slope32(gz), slope32(lz)
    return {"sample_id": r.sample_id, "city_code": r.city_code, "split": r.split,
            "bias_m": float(d.mean()), "rmse_m": float(np.sqrt((d ** 2).mean())), "rmse_debiased_m": float(d.std()),
            "relief_lidar_m": float(np.percentile(lz[CORE], 95) - np.percentile(lz[CORE], 5)),
            "relief_glo30_m": float(np.percentile(gz[CORE], 95) - np.percentile(gz[CORE], 5)),
            "slope4_med_lidar": float(np.median(sl)), "slope4_med_glo30": float(np.median(sg)),
            "slope4_p90_lidar": float(np.percentile(sl, 90)), "slope4_p90_glo30": float(np.percentile(sg, 90)),
            "slope4_mae": float(np.abs(sg - sl).mean()), "slope4_rmse": float(np.sqrt(((sg - sl) ** 2).mean())),
            "slope32_p90_lidar": float(np.percentile(Sl, 90)), "slope32_p90_glo30": float(np.percentile(Sg, 90)),
            "slope32_mae": float(np.abs(Sg - Sl).mean()),
            "elev_corr_core": float(np.corrcoef(gz[CORE].ravel(), lz[CORE].ravel())[0, 1])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print the tiles and GLO-30 cells only")
    a = ap.parse_args()
    tiles = select_tiles()
    plan = {code: cells_for(sub) for code, sub in tiles.groupby("city_code")}
    counts = tiles.groupby(["city_code", "split"]).size().unstack(fill_value=0)
    print(counts.to_string(), "\n", len(tiles), "tiles")
    for code, (b, cells) in plan.items():
        print(code, [c.replace("Copernicus_DSM_COG_10_", "").replace("_00_DEM", "") for c in cells])
    if a.list:
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    cell_log, cell_path = [], {}
    for code, (b, cells) in plan.items():
        for c in cells:
            if c not in cell_path:
                cell_path[c] = fetch(c, cell_log)

    per_tile, audit = [], []
    for code, sub in tiles.groupby("city_code"):
        box, cells = plan[code]
        arr, tr, nodata, res = mosaic([cell_path[c] for c in cells], box)
        for r in sub.itertuples():
            g = tile_grid(r, arr, tr, nodata)
            valid = np.isfinite(g)
            elev = np.nan_to_num(g, nan=0.0).astype(np.float32)
            lid = dict(np.load(M12 / f"{r.sample_id}.npz"))
            assert elev.shape == lid["elev"].shape == (N, N)
            out = {"elev": elev, "valid": valid, "water": lid["water"], "struct_label": lid["struct_label"]}
            assert set(out) == set(lid) and all(out[k].dtype == lid[k].dtype for k in out), (r.sample_id, set(lid))
            np.savez_compressed(OUT / f"{r.sample_id}.npz", **out)
            used = cells_of_box(lonlat_box(r, MARGIN))
            assert set(used) <= set(cells), (r.sample_id, used, cells)
            per_tile.append({"sample_id": r.sample_id, "city_code": r.city_code, "split": r.split, "crs": r.crs,
                             "tile_bounds": [r.xmin, r.ymin, r.xmax, r.ymax], "glo30_cells": used,
                             "valid_share": float(valid.mean()), "lidar_valid_share": float(lid["valid"].mean())})
            if valid.all() and lid["valid"].all():
                audit.append(audit_row(r, elev, lid["elev"]))
        print(code, len(sub), "tiles", flush=True)

    def load_glo(s):
        d = np.load(OUT / f"{s}.npz")
        return d["elev"], d["valid"]

    def load_lid(s):
        d = np.load(M12 / f"{s}.npz")
        return d["elev"], d["valid"]

    stored = json.loads((M12 / "norm.json").read_text())
    check = norm_recipe(tiles, load_lid)
    assert abs(check["elev_scale"] - stored["elev_scale"]) < 1e-4 and abs(check["slope_scale"] - stored["slope_scale"]) < 1e-6, \
        ("the norm recipe does not reproduce the M12 norm.json", check, stored)
    gn = norm_recipe(tiles, load_glo)
    norm = {"elev_scale": gn["elev_scale"], "slope_scale": gn["slope_scale"],
            "note": "GLO-30 training tiles with a full DEM only (" + str(gn["n_tiles"]) + "); recipe of "
                    "scripts/m12_prepare_data.py (elev_scale = std of elevation differences within 96 m, slope_scale = "
                    "median over tiles of the tile p90 slope), same seed and tile order. LiDAR (M12 TN) values: "
                    f"elev_scale {stored['elev_scale']:.4f}, slope_scale {stored['slope_scale']:.4f}"}
    (OUT / "norm.json").write_text(json.dumps(norm, indent=1))
    print("norm", norm)

    at = pd.DataFrame(audit)
    at.to_csv(REP / "audit_tiles.csv", index=False)
    cols = ["bias_m", "rmse_m", "rmse_debiased_m", "relief_lidar_m", "relief_glo30_m", "slope4_p90_lidar",
            "slope4_p90_glo30", "slope4_mae", "slope32_p90_lidar", "slope32_p90_glo30", "slope32_mae", "elev_corr_core"]
    city = at.groupby("city_code")[cols].median()
    city.insert(0, "n_tiles", at.groupby("city_code").size())
    allrow = at[cols].median().to_frame("ALL").T
    allrow.insert(0, "n_tiles", len(at))
    city = pd.concat([city, allrow])
    city.to_csv(REP / "audit_cities.csv", float_format="%.4f")
    print(city.round(3).to_string())

    man = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "script": "scripts/m18_build_glo30_terrain.py", "decision": "docs/M18_LOG.md D7 (c): TNg leakage control",
           "source": SOURCE, "source_cells": cell_log,
           "split_guard": "urbanmorph.data.m12_index.load_index_m12(include_test=False); splits restricted to "
                          f"{list(DEV_SPLITS)} before any request; refused when M12_INCLUDE_TEST=yes; the test splits "
                          f"{list(TEST_SPLITS)} were never read, built or fetched",
           "selection": "development tiles of spain / united_states whose data/processed/m12/terrain/<sid>.npz has "
                        "valid.any() (LiDAR terrain today)",
           "processing": {"mosaic": "rasterio.merge of the 1-degree cells, bounds snapped to source pixel edges",
                          "grid": "tile UTM CRS, 4 m, tile + 256 m margin, 256 x 256, row 0 = north, "
                                  "from_origin(xmin - 256, ymax + 256, 4, 4) (= terrain.data.tile_terrain)",
                          "resampling": "bilinear (rasterio.warp.reproject)", "elev": "float32, 0 where invalid",
                          "valid": "GLO-30 finite after resampling",
                          "water, struct_label": "copied unchanged from data/processed/m12/terrain/<sid>.npz",
                          "note": "a 30 m DSM sampled at 4 m; never describe it as 4 m terrain"},
           "counts": {c: {k: int(v) for k, v in row.items()} for c, row in counts.iterrows()},
           "n_tiles": len(tiles), "norm": norm, "norm_lidar_m12": stored, "norm_recipe_check_on_lidar": check,
           "tiles": per_tile}
    (REP / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print("wrote", len(per_tile), "tiles;", len(cell_log), "cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
