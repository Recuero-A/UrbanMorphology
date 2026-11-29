"""Milestone 21, exploratory (no claim, nothing here feeds a decision): every street generator we have on Orcasitas
(barrio 122, Usera district, south Madrid, Spain; OSM relation 9235908, boundary=administrative, admin_level=10),
for the PI to look at. A copy of scripts/m21_petra.py (X5) generalised to an OSM neighbourhood polygon; m21_petra.py is
not modified. Orcasitas is a dense, mostly flat planned district (1950s-70s housing estates) next to Pradolongo park:
an OUT-OF-DISTRIBUTION test for generators trained / tuned on hill towns.

Guard (booleans only, before any download): no GHSL frame settlement whose polygon intersects the generator domain is
in an M20 dev / hold / study / train list, the frozen dev units or a walk accepted list (dev, train, anchor,
train-flat); > 60 km from every M15 held-out metro and every M12 test-split tile (the X5 / Petra rule set).
Sealed-settlement proximity is REPORTED, not refused: Orcasitas lies in the 1-degree block +40-004 (dev-H under the
M20 split hash); dev-list settlements lie 20-40 km and hold / train-list settlements 40-60 km from the domain, none
within 20 km (the M20 split's 10 km buffer is not reached). Nothing is read from any of them. The PI approved running
Orcasitas under the X5 rule set on 30 Nov 2026, in their own message to the operator.

The record (data/processed/m21/orcasitas/wholetown/) is built as X5 built Petra's: m20_towns.stage_site + stage_real,
unchanged, through a ``Paths`` whose directories all lie under that root.
* unit = the Orcasitas admin_level=10 polygon, taken from the repo's Geofabrik extract
  (data/raw/osm_extracts/europe_spain_madrid-latest.osm.pbf, osmium getid -r + export, read only), stored as
  Mollweide WKT; the relation's geometry is compared against the pinned Overpass snapshot (stage osm);
* domain by the pipeline's rule (m20_towns.domain_geom: smallest of 2048 / 4096 / 8192 m with L >= bbox side +
  2 x 300 m), centred on the unit's UTM bbox; "population centroid" = the polygon's centroid (read only by the radial
  style, as for Petra);
* terrain: GLO-30 4 m (tile N40 W004, already in the repo from M16, read only) and FABDEM V1-2 averaged to 32 m
  (tile N40W004, already in the repo's FABDEM cache, read only) -- the M20 convention;
* OSM: Overpass at the pinned snapshot (m20_towns.overpass, mirror list incl. maps.mail.ru), freshness-checked;
* dry_wadis = false (the water layer comes from the OSM clip, as every M20 town).

Generators (seed 1; seed 2 for the cheap ones), as X5:
  a0     M20 A0 (J, delta none), ungated                     m20_devlook.a0_job
  cap    M20 A0 + H3 (kappa 1.25, real train-H rho_c)        m20_devlook.a0_job with the gate
  caph   cap + H1 + H2                                        m20_devlook.hybrid_job
  m21 / m21h  M21 C-proc (CFG, X1's best, unchanged) and + H1/H2   m21_structure.run_one(CFG + "+H")
  rw / grid   M21 C-proc with the random-walk (KAIST fit, X3 rw_params.json) / grid proposer   m21_ablation.make_build

    python scripts/m21_orcasitas.py guard
    python scripts/m21_orcasitas.py osm | build
    python scripts/m21_orcasitas.py run --what {a0,cap,caph,art,m21,rw,grid} --seed N
    python scripts/m21_orcasitas.py measure | fig

Writes only under data/processed/m21/orcasitas/ and outputs/m21/figures/. Each process nice 10, torch 1 thread.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import math
import subprocess
import sys
import textwrap
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

SID, SPLIT, DELTA = "ORCASITAS", "orcasitas", "none"
SITE = ROOT / "data" / "processed" / "m21" / "orcasitas"
BASE = SITE / "wholetown"                                 # the town record (m20_towns layout)
RUNS = SITE / "m20"                                       # m20_devlook Layout bases: RUNS/ungated, RUNS/cap
M21OUT = SITE / "structure"                               # m21_structure OUT (arterials + runs)
FIGS = ROOT / "outputs" / "m21" / "figures"
FAIL = SITE / "failures.json"
REL_ID = 9235908                                          # OSM relation "Orcasitas", boundary=administrative, level 10
EXTRACT = ROOT / "data" / "raw" / "osm_extracts" / "europe_spain_madrid-latest.osm.pbf"
GLO_TILE = ROOT / "data" / "raw" / "m16" / "glo30" / "Copernicus_DSM_COG_10_N40_00_W004_00_DEM.tif"
RHO = ROOT / "data" / "processed" / "m20" / "h3" / "rho_c_trainh.json"
GATE = {"kappa": 1.25, "rho": str(RHO), "field": "t32"}
CFG = "CprocF+j40+dp8+tc+tl0.5+bt3+dt4+bc1"            # X1's best C-proc configuration, unchanged
M15_HELD = {"Lleida": (41.617, 0.620), "Alicante": (38.345, -0.481), "Daegu": (35.871, 128.601),
            "Lima": (-12.046, -77.043), "Trujillo": (-8.112, -79.029), "Seoul": (37.566, 126.978)}
HELD_KM = 60.0


def _nice():
    try:
        if os.nice(0) < 10:
            os.nice(10 - os.nice(0))
    except OSError:
        pass
    import torch
    torch.set_num_threads(1)


def _guard_out(p: Path):
    p = Path(p).resolve()
    if not any(str(p).startswith(str(b.resolve())) for b in (SITE, FIGS)):
        raise SystemExit(f"refused: {p}")


def _hav_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


# ---------------------------------------------------------------- the unit (OSM admin_level=10 polygon)
def unit_ll():
    """The Orcasitas relation as a lon/lat (Multi)Polygon, from the repo's Geofabrik extract (osmium, read only)."""
    import shapely
    from shapely.geometry import shape
    d = SITE / "unit"
    gj = d / f"r{REL_ID}.geojson"
    if not gj.exists():
        d.mkdir(parents=True, exist_ok=True)
        pbf = d / f"r{REL_ID}.osm.pbf"
        subprocess.run(["osmium", "getid", "-r", "-O", "-o", str(pbf), str(EXTRACT), f"r{REL_ID}"], check=True,
                       capture_output=True)
        subprocess.run(["osmium", "export", "-O", "-o", str(gj), "--geometry-types=polygon", str(pbf)], check=True,
                       capture_output=True)
    F = [f for f in json.loads(gj.read_text())["features"] if f["properties"].get("name") == "Orcasitas"
         and str(f["properties"].get("admin_level")) == "10"]
    if len(F) != 1:
        raise SystemExit(f"expected one Orcasitas admin_level=10 polygon, found {len(F)}")
    g = shape(F[0]["geometry"])
    return shapely.make_valid(g)


def unit_utm():
    import shapely
    import m20_towns as MT
    from pyproj import Transformer
    g = unit_ll()
    c = g.centroid
    crs = MT.utm_of(c.x, c.y)
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    pu = shapely.transform(shapely.segmentize(g, 1e-4), lambda x, y: t(x, y), interleaved=False)
    return pu, crs, (c.y, c.x)


# ---------------------------------------------------------------- guard (booleans only)
def guard(verbose: bool = False) -> dict:
    import pandas as pd
    import shapely
    import m20_towns as MT
    from pyproj import Transformer
    from m20_walk import POOL, WALK, polygons
    lists = ROOT / "configs" / "m20_pool" / "lists"
    pu, crs, ll = unit_utm()
    F = pd.read_csv(POOL / "frame.csv.gz", usecols=["id", "x", "y"])
    x, y = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True).transform(ll[1], ll[0])
    dist = np.hypot(F.x - x, F.y - y)
    near = F[dist < 100_000]
    P = polygons(list(near.id))
    L, _, _, x0, y0 = MT.domain_geom({"id": SID, "kind": "OSM neighbourhood", "bbox": pu.bounds})
    dom = shapely.box(x0, y0, x0 + L, y0 + L)
    to_utm = lambda g: MT.poly_utm(g, crs)
    ids = {i for i in near.id if to_utm(P[i]).intersects(dom)} | {SID}
    lst = {s: set(pd.read_csv(lists / f"{s}.csv.gz", usecols=["id"]).id) for s in ("dev", "hold", "study", "train")}
    U = json.loads((ROOT / "configs" / "m20_pool" / "dev_units.json").read_text())
    units = set(U["reference"]) | set(U["descriptive"])
    acc = {f: set(pd.read_csv(WALK / f"{f}_accepted.csv", usecols=["id"]).id) for f in ("dev", "train", "anchor", "train_flat")}
    out = {}
    for s in ("dev", "hold", "study", "train"):
        out[f"domain_overlaps_{s}_list"] = bool(ids & lst[s])
    out["domain_overlaps_dev_units"] = bool(ids & units)
    out["domain_overlaps_walk_accepted"] = bool(ids & set().union(*acc.values()))
    # stricter than X5: no sealed (dev-H / hold-H / study-H, dev unit) settlement polygon within 60 km of the domain
    sealed = lst["dev"] | lst["hold"] | lst["study"] | units | acc["dev"] | acc["anchor"]
    cand = [i for i in F[dist < 160_000].id if i in sealed]
    Ps = polygons(cand)
    sealed_near = bool(any(to_utm(Ps[i]).distance(dom) < HELD_KM * 1000 for i in cand))   # reported, not refused (PI, 30 Nov)
    out["m15_held_out_within_60km"] = any(_hav_km(ll, v) < HELD_KM for v in M15_HELD.values())
    m12 = pd.read_csv(ROOT / "data" / "processed" / "m12" / "samples_m12.csv", usecols=["split", "center_lat", "center_lon"])
    t = m12[m12.split == "test"]
    out["m12_test_within_60km"] = bool(min((_hav_km(ll, (a, b)) for a, b in zip(t.center_lat, t.center_lon)),
                                           default=1e9) < HELD_KM)
    if any(out.values()):
        raise SystemExit(f"refused: {out}")
    info = {"settlements_intersecting_domain": len(ids) - 1, "sealed_m20_within_60km_of_domain": sealed_near,
            "train_lists_within_60km_of_domain": bool(any(
                to_utm(q).distance(dom) < HELD_KM * 1000 for q in polygons(
                    [i for i in F[dist < 160_000].id if i in (lst["train"] | acc["train"] | acc["train_flat"])]).values()))}
    if verbose:
        print({**info, **out, "unit_centroid_latlon": [round(v, 5) for v in ll], "L": L})
    return out


if __name__ == "__main__":
    guard(True)
