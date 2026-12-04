"""M22 E1: more training towns, by continuing the seeded train-list walk (docs/M22_PLAN.md §7 E1; M20 D1 rule).

The rule is m20_walk's, unchanged in every check (only the stopping point moves):
  * pool: configs/m20_pool/lists/train.csv.gz, regions R1-R4, strata region x size (train has no villages), each in
    list order (``rank`` = sha256(salt + "order" + id), M20 D1);
  * terrain eligibility: m20_walk.terrain_one (built-up-weighted median FABDEM slope at 32 m) >= 12 %; values already
    in data/processed/m20/walk/train_terrain.csv are reused (same function, same inputs);
  * at most 2 accepted settlements per 1-degree block, counting the 26 train-H towns;
  * the OSM completeness gate: m20_walk.osm_gate unchanged (pinned snapshot 2026-11-27, osm_base freshness check; a
    failure is final);
  * strata visited round robin (sorted), each taking its next candidate until one is accepted (m20_walk.stage_osm).
Changes, declared: (1) the per-stratum quota 4 and the train cap of 30 are replaced by a total TARGET (default 100,
``--target`` / env E1_TARGET; 200 later): the round robin continues until the target, a stratum that runs out simply
drops out (the D1 fallback's effect: its share passes to the strata that still have candidates); (2) the 26 accepted
towns keep their place as the first 26 (file order); the continued walk starts a fresh round-robin pass from the first
stratum, skipping every candidate the M20 walk already gate-tested; (3) as in m20_flat, a gate pass counts only once
its m20_towns build (osm, site, real) succeeded; an oversize town (D4d) is refused and logged; (4) a third Overpass
instance (maps.mail.ru, attic data, F4d of M20) is inserted second in the server list in this process, as m20_flat.

Jobs (one candidate each, no outcome-dependent order): ``list`` prints the first K candidates (default 400,
``--k`` / env E1_K) of the round-robin interleave of the strata queues (k-th remaining candidate of each stratum in turn),
leaving out candidates whose outcome is already known without a job (terrain-ineligible or no DEM in
train_terrain.csv; a block already holding 2 train-H towns). ``run ID``: terrain -> if eligible, gate -> if passed, build
-> data/processed/m22/walk/e1/results/<id>.json (atomic, written last; a killed job restarts from scratch, keeping only
complete downloads). ``summarize`` REPLAYS the walk rule on the results, in walk order, to the target ->
data/processed/m22/walk/train_accepted_e1.csv (walk order, truncated at the target; the first 26 are M20's),
e1_walk_log.csv (every candidate the replay touched) and e1_status.json. If the replay needs a candidate that has no
result yet, it stops there and says which one (raise K and run the new jobs; nothing already done is redone).

Town builds go to M22 paths (no M20 file is written): configs/sites/m22/<id>.json, data/processed/m22/towns/<id>/
(real.pkl, terrain.npz, city_mask.npz, windows/), data/raw/osm_overpass/m22/<id>.*, OSM clip
data/raw/osm_extracts/cities/M22_<id>.osm.pbf, water cache data/processed/m22/osm_cache/. Load a town with
``m22_e1_walk.P22()`` in place of ``m20_towns.Paths(False)``. Gate responses: data/processed/m22/walk/osm/<id>.json.gz.

Politeness: one Overpass request at a time per machine (a file lock shared by all jobs), at least 10 s between
requests, retries with exponential back-off, HTTP 429 / 503 / 504 honour Retry-After; downloads (FABDEM, GHS-BUILT,
GLO-30) one at a time per machine, to a temporary file then renamed.

    python scripts/m22_e1_walk.py list | pending | run ID | done ID | summarize | probe    [--k K] [--target N] [--amend-b]
``probe`` checks that this machine reaches Overpass, FABDEM (huggingface), GLO-30 (AWS) and GHSL (JRC).

Never read: hold / study / dev lists other than as id membership (guard), any sealed data. Train list only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import contextlib
import fcntl
import gzip
import json
import math
import pickle
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

M20_WALK = ROOT / "data" / "processed" / "m20" / "walk"
LISTS = ROOT / "configs" / "m20_pool" / "lists"
WALK22 = ROOT / "data" / "processed" / "m22" / "walk"
E1 = WALK22 / "e1"
RESULTS, LOCKS = E1 / "results", E1 / "locks"
POLYS = E1 / "train_polygons.pkl"
ELIG, BAND_B, BLOCK_CAP = 12.0, 20.0, 2                       # m20_walk.ELIG / BAND_B; D1 block cap
MIN_GAP = 10.0                                                # s between two Overpass requests on this machine
MAILRU = "https://maps.mail.ru/osm/tools/overpass/api/interpreter"
ROW_KEYS = ("id", "rank", "stratum", "kind", "region", "iso3", "block", "lon", "lat")
TERR_KEYS = ("status", "wmedian_slope", "median_slope", "built_m2", "cells", "utm", "dem_tiles")


def opt(name: str, env: str, default: int) -> int:
    a = sys.argv
    if name in a and a.index(name) + 1 < len(a):
        return int(a[a.index(name) + 1])
    return int(os.environ.get(env, default))


# ---------------------------------------------------------------- the pool and the candidate order (no town data)
def pool():
    """(train list R1-R4 with stratum, the 26 accepted, ids the M20 walk gate-tested, cached terrain rows)."""
    import pandas as pd
    L = pd.read_csv(LISTS / "train.csv.gz")
    L = L[L.region.isin(["R1", "R2", "R3", "R4"])].copy()
    L["stratum"] = [("village" if k == "village" else f"{g}:{k}") for g, k in zip(L.region, L.kind)]   # MW.stratum
    A = pd.read_csv(M20_WALK / "train_accepted.csv")
    O = pd.read_csv(M20_WALK / "train_osm.csv")
    tested = set(O.id[O.outcome.isin(["accepted", "gate_failed"])]) | set(A.id)
    T = pd.read_csv(M20_WALK / "train_terrain.csv")
    return L, A, tested, {r["id"]: r for r in T.to_dict("records")}


def other_ids() -> set:
    """Membership only: every id of the dev / hold / study lists, the dev-H units, anchors and the flat TNg-R list."""
    import pandas as pd
    o = set()
    for s in ("dev", "hold", "study"):
        o |= set(pd.read_csv(LISTS / f"{s}.csv.gz", usecols=["id"]).id)
    U = json.loads((ROOT / "configs" / "m20_pool" / "dev_units.json").read_text())
    o |= set(U["reference"]) | set(U["descriptive"])
    for f in ("dev_accepted.csv", "anchor_accepted.csv", "train_flat_accepted.csv"):
        o |= set(pd.read_csv(M20_WALK / f, usecols=["id"]).id)
    return o


def known(r: dict, terr: dict):
    """The candidate's terrain outcome if train_terrain.csv already has it ("ok" eligible rows still need a gate)."""
    t = terr.get(r["id"])
    if t is None:
        return None
    return "no_dem" if t.get("status") != "ok" else ("eligible" if float(t["wmedian_slope"]) >= ELIG else "ineligible")


def queues():
    """Per stratum, the candidates the continued walk may visit, in list order (M20-tested ids and the 26 removed)."""
    L, A, tested, terr = pool()
    bad = other_ids()
    Q = {}
    for s, g in L[~L.id.isin(tested) & ~L.id.isin(bad)].groupby("stratum"):
        if s != "village":
            Q[s] = g.sort_values("rank").to_dict("records")
    return Q, A, terr


def candidates(k: int | None = None) -> list:
    """The job list: round-robin interleave of the strata queues, minus outcomes known without a job."""
    Q, A, terr = queues()
    capped = {b for b, n in A.groupby("block").size().items() if n >= BLOCK_CAP}
    keep = {s: [r for r in q if known(r, terr) not in ("ineligible", "no_dem") and r["block"] not in capped]
            for s, q in sorted(Q.items())}
    out, i = [], 0
    while any(i < len(q) for q in keep.values()) and (k is None or len(out) < k):
        for s in sorted(keep):
            if i < len(keep[s]) and (k is None or len(out) < k):
                out.append(keep[s][i])
        i += 1
    return out


# ---------------------------------------------------------------- locks, atomic files, polygons
@contextlib.contextmanager
def lock(name: str):
    LOCKS.mkdir(parents=True, exist_ok=True)
    with open(LOCKS / f"{name}.lock", "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield fh
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def put_bytes(f: Path, b: bytes):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.part")
    tmp.write_bytes(b)
    os.replace(tmp, f)


def put_json(f: Path, obj):
    import numpy as np
    conv = lambda o: o.item() if isinstance(o, np.generic) else (list(o) if isinstance(o, (set, tuple)) else str(o))
    put_bytes(f, json.dumps(obj, indent=1, default=conv).encode())


def poly_of(sid: str):
    """Mollweide polygon of a train-list settlement, from a one-off cache of every remaining train-list polygon
    (m20_walk.polygons reads the GHSL shapefiles once, not once per job)."""
    import shapely
    if not POLYS.exists():
        with lock("polygons"):
            if not POLYS.exists():
                import m20_walk as MW
                Q, _, _ = queues()
                ids = [r["id"] for q in Q.values() for r in q]
                P = MW.polygons(ids)
                put_bytes(POLYS, pickle.dumps({i: shapely.to_wkb(P[i]) for i in ids}))
    return shapely.from_wkb(pickle.loads(POLYS.read_bytes())[sid])


# ---------------------------------------------------------------- Overpass (gate query), polite
def _wait_gap(fh):
    fh.seek(0)
    last = float(fh.read().strip() or 0)
    time.sleep(max(0.0, last + MIN_GAP - time.time()))


def _stamp(fh):
    fh.seek(0)
    fh.truncate()
    fh.write(str(time.time()))
    fh.flush()


def gate_response(sid: str, poly, tries: int = 12):
    """The m20_walk.osm_ways query (byte-identical text, same bounds) fetched politely and cached atomically where
    osm_ways looks (MW.WALK is pointed at data/processed/m22/walk in this process), so osm_gate reads it unchanged."""
    import m20_walk as MW
    from pyproj import Transformer
    from shapely.ops import transform as shp_tf
    f = WALK22 / "osm" / f"{sid}.json.gz"
    if f.exists():
        return
    to_ll = Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True).transform
    lo0, la0, lo1, la1 = shp_tf(to_ll, poly).bounds
    w, s, e, n = lo0 - 0.003, la0 - 0.003, lo1 + 0.003, la1 + 0.003
    q = (f'[out:json][timeout:300][maxsize:268435456][date:"{MW.SNAPSHOT}"];'
         f'(way["highway"]({s:.6f},{w:.6f},{n:.6f},{e:.6f}););out geom;')
    data = urllib.parse.urlencode({"data": q}).encode()
    err = None
    with lock("overpass") as fh:
        for k in range(tries):
            url = MW.OVERPASS[k % len(MW.OVERPASS)]
            _wait_gap(fh)
            wait = min(30.0 * 2 ** (k // len(MW.OVERPASS)), 900.0)
            try:
                req = urllib.request.Request(url, data=data, headers={"User-Agent": MW.UA})
                raw = urllib.request.urlopen(req, timeout=400).read()
                base = json.loads(raw).get("osm3s", {}).get("timestamp_osm_base", "")
                if base < MW.SNAPSHOT:                            # F4b: a stale mirror is not the snapshot
                    raise RuntimeError(f"{url}: osm_base {base} precedes {MW.SNAPSHOT}")
                put_bytes(f, gzip.compress(raw))
                _stamp(fh)
                return
            except urllib.error.HTTPError as ex:
                err = ex
                ra = ex.headers.get("Retry-After") if ex.headers else None
                if ex.code in (429, 503, 504) and ra and ra.isdigit():
                    wait = max(wait, float(ra))
            except Exception as ex:                               # timeouts, stale mirror, bad JSON
                err = ex
            _stamp(fh)
            print(f"  {sid} gate query: {url} failed ({str(err)[:160]}); retry in {wait:.0f} s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Overpass failed for {sid}: {err}")


# ---------------------------------------------------------------- Geofabrik extracts (E1_OSM_SOURCE=geofabrik)
OSM_SOURCE = os.environ.get("E1_OSM_SOURCE", "overpass")
GEOFABRIK = ROOT / "data" / "raw" / "geofabrik"
GF_INDEX = "https://download.geofabrik.de/index-v1.json"
GF_PAD = 0.1                                                  # deg around the polygon when choosing a candidate's extract
GF_MERGE = os.environ.get("E1_GF_MERGE", "0") == "1"           # border towns: merge country extracts, never a continent
GF_UA = "UrbanMorph-research/0.22 (university research project; one download at a time)"
GATE_FILTER = ["w/highway"]                                   # = way["highway"] of the m20_walk gate query
CLIP_FILTER = ["w/highway", "r/highway", "nwr/natural=water,coastline", "w/waterway", "r/waterway",
               "nwr/landuse=reservoir,basin", "nwr/water"]    # = m20_towns.overpass_query (r/waterway: any type)
_GF = {}


def osmium(*a):
    return subprocess.run([shutil.which("osmium") or "/opt/homebrew/bin/osmium", *map(str, a)], check=True,
                          capture_output=True).stdout


def gf_index(merge: bool | None = None) -> list:
    """(id, pbf url, shapely geometry, degree area) of every Geofabrik extract (continents left out if ``merge``);
    index-v1.json fetched once."""
    merge = GF_MERGE if merge is None else merge
    if ("index", merge) not in _GF:
        import shapely
        f = GEOFABRIK / "index-v1.json"
        if not f.exists():
            with lock("geofabrik"):
                if not f.exists():
                    req = urllib.request.Request(GF_INDEX, headers={"User-Agent": GF_UA})
                    put_bytes(f, urllib.request.urlopen(req, timeout=120).read())
        out = []
        for x in json.loads(f.read_text())["features"]:
            if x.get("geometry") and "pbf" in x["properties"].get("urls", {}):
                g = shapely.geometry.shape(x["geometry"])
                shapely.prepare(g)
                if not (merge and x["properties"].get("parent") is None):   # continents left out (GF_MERGE)
                    out.append((x["properties"]["id"], x["properties"]["urls"]["pbf"], g, g.area))
        _GF[("index", merge)] = out
    return _GF[("index", merge)]


def gf_region(bounds, merge: bool | None = None) -> list:
    """[(id, pbf url)]: the smallest Geofabrik extract whose boundary contains the lon/lat bounds (w, s, e, n); on a
    border no single extract may (adjacent extract boundaries need not overlap), then the smallest extracts that
    together cover the bounds, chosen greedily (the cut merges them). E1_GF_MERGE=1: continents only when the
    country-level extracts cannot cover the bounds."""
    import shapely
    b = shapely.box(*bounds)
    fit = [(a, i, u) for i, u, g, a in gf_index(merge) if g.contains(b)]
    if fit:
        return [min(fit)[1:]]
    left, out = b, []
    for a, i, u, g in sorted((a, i, u, g) for i, u, g, a in gf_index(merge) if g.intersects(b)):
        if g.intersects(left) and left.difference(g).area < left.area:
            out.append((i, u))
            left = left.difference(g)
        if left.area <= 1e-12:
            return out
    if merge is not False and GF_MERGE:                           # countries do not cover it (sea): continents too
        return gf_region(bounds, False)
    raise RuntimeError(f"no Geofabrik extracts cover {bounds}")


def gf_name(rid: str) -> str:
    return rid.replace("/", "_")


def gf_extract(rid: str, url: str) -> dict:
    """The region's .osm.pbf under data/raw/geofabrik (downloaded once per machine, one at a time, resumable with
    curl -C -, verified against Geofabrik's .md5) and its sidecar JSON (url, md5, size, replication timestamp)."""
    f, side = GEOFABRIK / f"{gf_name(rid)}.osm.pbf", GEOFABRIK / f"{gf_name(rid)}.json"
    if side.exists() and f.exists():
        return json.loads(side.read_text())
    with lock("geofabrik"):
        if side.exists() and f.exists():
            return json.loads(side.read_text())
        part = f.with_name(f"{f.name}.part")
        for k in range(4):
            req = urllib.request.Request(url + ".md5", headers={"User-Agent": GF_UA})
            md5 = urllib.request.urlopen(req, timeout=60).read().decode().split()[0]
            t0 = time.time()
            print(f"  geofabrik: downloading {url}", flush=True)
            for j in range(30):                                   # a stalled transfer (< 10 kB/s for 2 min) resumes
                c = subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "8", "--retry-delay", "30", "--speed-limit",
                                    "10000", "--speed-time", "120", "-A", GF_UA, "-o", str(part), url]).returncode
                if c in (0, 33):                                  # done (33: nothing left to resume)
                    break
                print(f"  geofabrik: {rid} curl exit {c}; resuming in 30 s", flush=True)
                time.sleep(30)
            got = subprocess.run(["md5", "-q", str(part)], capture_output=True, text=True).stdout.strip() \
                if part.exists() else ""
            if got == md5:
                break
            print(f"  geofabrik: {rid} md5 {got or '-'} != {md5} (a newer extract or a broken resume); restart", flush=True)
            part.unlink(missing_ok=True)
            time.sleep(60 * (k + 1))
        else:
            raise RuntimeError(f"Geofabrik download of {rid} failed md5 verification")
        os.replace(part, f)
        ts = osmium("fileinfo", "-g", "header.option.osmosis_replication_timestamp", f).decode().strip()
        meta = {"region": rid, "url": url, "md5": md5, "bytes": f.stat().st_size, "osm_file": rel(f),
                "osmosis_replication_timestamp": ts, "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "download_s": round(time.time() - t0, 1), "attribution": "(c) OpenStreetMap contributors, ODbL 1.0"}
        put_json(side, meta)
        print(f"  geofabrik: {rid} {meta['bytes'] / 1e9:.2f} GB, timestamp {ts}, {meta['download_s']:.0f} s", flush=True)
        return meta


def gf_cut(bounds, out: Path, filters: list, strategy: str) -> dict:
    """``osmium extract -b`` of the bounds from the smallest containing extract, then ``osmium tags-filter`` (referenced
    nodes / members kept, as Overpass's geometry / recurse-down) -> out (.osm.pbf, kept for reproducibility)."""
    metas = [gf_extract(rid, url) for rid, url in gf_region(bounds)]
    tmp = [out.with_name(f"_{out.name}.{os.getpid()}.box{k}.pbf") for k in range(len(metas))]
    tmp2 = out.with_name(f"_{out.name}.{os.getpid()}.part.pbf")
    out.parent.mkdir(parents=True, exist_ok=True)
    bb = ",".join(f"{v:.6f}" for v in bounds)
    try:
        for t, meta in zip(tmp, metas):
            osmium("extract", "-b", bb, "-s", strategy, "-O", "-o", t, ROOT / meta["osm_file"])
        if len(tmp) > 1:                                          # a border town: two extracts, merged (dedup by id)
            tmp.append(out.with_name(f"_{out.name}.{os.getpid()}.merged.pbf"))
            osmium("merge", "-O", "-o", tmp[-1], *tmp[:-1])
        osmium("tags-filter", "-O", "-o", tmp2, tmp[-1], *filters)
        os.replace(tmp2, out)
    finally:
        for t in tmp + [tmp2]:
            t.unlink(missing_ok=True)
    one = lambda k: metas[0][k] if len(metas) == 1 else [m[k] for m in metas]
    return {"osm_source": "geofabrik", "osm_extract": one("osm_file"), "osm_extract_url": one("url"),
            "osm_extract_md5": one("md5"), "osm_extract_timestamp": one("osmosis_replication_timestamp"),
            "osm_cut": rel(out), "osm_cut_bbox": [round(v, 6) for v in bounds],
            "osm_cut_cmd": f"osmium extract -b {bb} -s {strategy}; osmium tags-filter {' '.join(filters)}"}


def always_list(x) -> list:
    return x if isinstance(x, list) else [x]


def _opl(s: str) -> str:
    return re.sub(r"%([0-9a-fA-F]+)%", lambda m: chr(int(m.group(1), 16)), s)


def opl_ways(pbf: Path) -> list:
    """Overpass-JSON-style ways (type, id, tags, geometry [{lat, lon}]) of a cut, node locations added by osmium."""
    txt = osmium("add-locations-to-ways", "-F", "pbf", "-f", "opl,add_metadata=false", "-o", "-", pbf).decode()
    out = []
    for ln in txt.splitlines():
        if not ln.startswith("w"):
            continue
        f = {p[0]: p[1:] for p in ln.split(" ")[1:] if p}
        tags = dict(_opl(t).split("=", 1) for t in f.get("T", "").split(",") if t) if f.get("T") else {}
        geom = []
        for n in (f.get("N") or "").split(","):
            m = re.match(r"n-?\d+x(-?[\d.]+)y(-?[\d.]+)", n)
            if m:
                geom.append({"lat": float(m.group(2)), "lon": float(m.group(1))})
        out.append({"type": "way", "id": int(ln.split(" ")[0][1:]), "tags": tags, "geometry": geom})
    return out


def gate_bounds(poly):
    from pyproj import Transformer
    from shapely.ops import transform as shp_tf
    to_ll = Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True).transform
    lo0, la0, lo1, la1 = shp_tf(to_ll, poly).bounds
    return lo0 - 0.003, la0 - 0.003, lo1 + 0.003, la1 + 0.003                # as gate_response / m20_walk.osm_gate


def gate_geofabrik(sid: str, poly, walk: Path = WALK22) -> dict:
    """The gate's input from a Geofabrik cut: highway ways of the gate bounds (complete ways, with geometry), written
    as Overpass JSON where osm_ways reads it (osm3s.timestamp_osm_base = the extract's replication timestamp), so
    m20_walk.osm_gate runs unchanged. The cut .osm.pbf is kept next to it."""
    f = walk / "osm" / f"{sid}.json.gz"
    if f.exists():                                                # e.g. an Overpass response a killed job left
        o = json.loads(gzip.decompress(f.read_bytes())).get("osm3s", {})
        return {"osm_source": o.get("osm_source", "overpass"), "osm_extract": o.get("osm_extract"),
                "osm_extract_timestamp": o.get("osm_extract_timestamp")}
    info = gf_cut(gate_bounds(poly), walk / "osm" / f"{sid}.osm.pbf", GATE_FILTER, "complete_ways")
    J = {"version": 0.6, "generator": "m22_e1_walk.py gate_geofabrik (osmium)",
         "osm3s": {"timestamp_osm_base": min(always_list(info["osm_extract_timestamp"])), **info,
                   "copyright": "(c) OpenStreetMap contributors, ODbL 1.0"},
         "elements": opl_ways(ROOT / info["osm_cut"])}
    put_bytes(f, gzip.compress(json.dumps(J).encode()))
    return info


def osm_geofabrik(r: dict, P):
    """m20_towns.stage_osm for one town from a Geofabrik cut: same bounds, the Overpass query's tag set
    (CLIP_FILTER, referenced nodes / members kept, ``smart`` completes multipolygons), the same files (<id>.json meta,
    <id>.osm.gz XML, the sorted clip), so stage_site / stage_real read them unchanged. meta: snapshot = the declared
    pin (stage_site's check), osm_base = the extract's replication timestamp (current data, not attic data)."""
    import m20_towns as MT
    import site_benchmark as sb
    sid = r["id"]
    meta_f, gz, clip = P.raw / f"{sid}.json", P.raw / f"{sid}.osm.gz", P.clip(sid)
    if meta_f.exists() and clip.exists():
        return json.loads(meta_f.read_text())
    t0 = time.time()
    fr = MT.town_frame(r)
    L, _, _, x0, y0 = MT.domain_geom(fr)
    pad = sb.MARGIN + MT.OSM_PAD
    bounds = MT.ll_bounds(fr["crs"], x0 - pad, y0 - pad, x0 + L + pad, y0 + L + pad)
    cut = P.raw / f"{sid}.geofabrik.osm.pbf"
    info = gf_cut(bounds, cut, CLIP_FILTER, "smart")
    raw = osmium("cat", "-F", "pbf", "-f", "osm", "-o", "-", cut)
    gz.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    tmp = clip.with_suffix(".tmp.pbf")
    osmium("sort", "-O", "-o", tmp, cut)
    tmp.rename(clip)
    meta = {"id": sid, "snapshot": MT.SNAPSHOT, "pinned": True, **info,
            "note": f"Geofabrik extract {info['osm_extract_timestamp']} (E1_OSM_SOURCE=geofabrik; Overpass overloaded "
                    f"2026-12-03): current data after the snapshot, not attic data at it",
            "endpoint": info["osm_extract_url"], "osm_base": min(always_list(info["osm_extract_timestamp"])),
            "fetched_utc": MT.now_utc().strftime("%Y-%m-%dT%H:%M:%SZ"), "bbox_lonlat": bounds,
            "bbox_rule": f"generator domain (L {L} m + {sb.MARGIN:.0f} m margin) + {MT.OSM_PAD:.0f} m",
            "query": info["osm_cut_cmd"], "xml_bytes": len(raw), "xml_sha256": MT.sha_bytes(raw), "xml_gz": rel(gz),
            "xml_gz_sha256": MT.sha_file(gz), "clip": rel(clip), "clip_sha256": MT.sha_file(clip),
            "seconds": round(time.time() - t0, 1), "attribution": "(c) OpenStreetMap contributors, ODbL 1.0"}
    meta_f.write_text(json.dumps(meta, indent=1))
    print(sid, f"osm (geofabrik): {len(raw) / 1e6:.1f} MB XML, clip {clip.stat().st_size / 1e6:.1f} MB, "
               f"{meta['seconds']:.0f} s", flush=True)
    return meta


def rel(p) -> str:
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def need_regions(ids=None) -> list:
    """(walk position, id, region id, url) of every pending candidate (or ``ids``), in walk order: the extract its
    polygon bounds + GF_PAD fall in (the build domain lies inside that box)."""
    from pyproj import Transformer
    from shapely.ops import transform as shp_tf
    to_ll = Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True).transform
    C = candidates(opt("--k", "E1_K", 400))
    out = []
    for i, r in enumerate(C):
        if (ids is None and valid(r["id"])) or (ids is not None and r["id"] not in ids):
            continue
        lo0, la0, lo1, la1 = shp_tf(to_ll, poly_of(r["id"])).bounds
        for rid, url in gf_region((lo0 - GF_PAD, la0 - GF_PAD, lo1 + GF_PAD, la1 + GF_PAD)):
            out.append((i, r["id"], rid, url))
    return out


def regions(fetch: bool) -> int:
    """Extracts the pending candidates need (count, first walk position, size by HEAD); ``fetch`` downloads them in
    walk order of first need (refused if the total exceeds 60 GB)."""
    N = need_regions()
    first = {}
    for i, sid, rid, url in N:
        first.setdefault(rid, [i, url, 0])[2] += 1
    tot = 0
    for rid, (i, url, n) in sorted(first.items(), key=lambda x: x[1][0]):
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": GF_UA})
        size = int(urllib.request.urlopen(req, timeout=60).headers.get("Content-Length", 0))
        first[rid].append(size)
        have = (GEOFABRIK / f"{gf_name(rid)}.json").exists()
        tot += 0 if have else size
        print(f"{rid:32s} first {i:5d}  candidates {n:5d}  {size / 1e9:7.2f} GB {'(have)' if have else ''}", flush=True)
    print(f"{len({x[1] for x in N})} pending candidates, {len(first)} extracts, {tot / 1e9:.2f} GB still to download")
    if fetch:
        if tot > 60e9:
            print("refused: more than 60 GB")
            return 1
        for rid, (i, url, n, size) in sorted(first.items(), key=lambda x: x[1][0]):
            gf_extract(rid, url)
    return 0


def cleanup() -> int:
    """Delete the big regional .osm.pbf files no pending candidate needs (sidecars and per-town cuts stay)."""
    need = {rid for _, _, rid, _ in need_regions()}
    for f in sorted(GEOFABRIK.glob("*.osm.pbf")):
        rid = f.name[:-len(".osm.pbf")]
        if rid in {gf_name(x) for x in need}:
            print("keep  ", f.name, "(a pending candidate needs it)")
        else:
            print("delete", f.name, f"{f.stat().st_size / 1e9:.2f} GB")
            f.unlink()
    return 0


# ---------------------------------------------------------------- the M22 build paths
def P22():
    """m20_towns.Paths with every per-town output under M22 paths (clip code M22_<id>); the water cache too."""
    import m20_towns as MT
    from urbanmorph.terrain import water

    class _P(MT.Paths):
        def __init__(self):
            super().__init__(scratch=False)
            self.raw = ROOT / "data" / "raw" / "osm_overpass" / "m22"
            self.sites = ROOT / "configs" / "sites" / "m22"
            self.towns = ROOT / "data" / "processed" / "m22" / "towns"
            self.out = ROOT / "outputs" / "m22" / "towns"
            self.osm_cache = water.CACHE = ROOT / "data" / "processed" / "m22" / "osm_cache"
            for d in (self.raw, self.sites, self.towns, self.osm_cache):
                d.mkdir(parents=True, exist_ok=True)

        def code(self, sid: str) -> str:
            return f"M22_{sid}"
    return _P()


def fetch_atomic(url: str, dst: Path):
    if dst.exists():
        return
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.part")
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def clean_partial(P, sid: str):
    """Before a (re)build: drop derived files a killed build may have left half-written (E1-owned paths only)."""
    import numpy as np
    d = P.towns / sid
    for f in list(d.glob("_*.geojsonseq")) + list(d.glob("_*.osm.pbf")) + [P.osm_cache / f"{P.code(sid)}.geojsonseq"]:
        f.unlink(missing_ok=True)
    tz = d / "terrain.npz"
    if tz.exists():
        try:
            z = np.load(tz)
            [z[k].shape for k in ("elev", "valid", "water")]
        except Exception:
            tz.unlink()
    cf = P.sites / f"{sid}.json"
    if cf.exists():
        try:
            json.loads(cf.read_text())
        except Exception:
            cf.unlink()


def build(r: dict) -> dict:
    """m20_towns osm / site / real for one accepted candidate, on M22 paths. Returns the build record."""
    import m20_towns as MT
    import site_benchmark as sb
    from m17_build_holdout import GLO_DIR, GLO_URL, glo_mosaic, glo_name
    P = P22()
    sid = r["id"]
    t0 = time.time()
    clean_partial(P, sid)
    fr = MT.town_frame(r)
    try:
        L, cx, cy, x0, y0 = MT.domain_geom(fr)
    except MT.Oversize as e:
        return {"built": False, "refused": f"oversize: {e}"}
    if OSM_SOURCE == "geofabrik":                                 # the clip cut from the regional extract
        osm_geofabrik(r, P)
    else:
        with lock("overpass") as fh:                              # the XML clip query (m20_towns.overpass back-off)
            _wait_gap(fh)
            MT.stage_osm([r], P, 8)
            _stamp(fh)
    if not ((P.raw / f"{sid}.json").exists() and P.clip(sid).exists()):
        raise RuntimeError(f"{sid}: the OSM clip query failed (retry later)")
    cf = P.sites / f"{sid}.json"
    if not cf.exists():
        pad = sb.MARGIN + 100.0                                   # as m20_towns.site_config
        lo0, la0, lo1, la1 = MT.ll_bounds(fr["crs"], x0 - pad, y0 - pad, x0 + L + pad, y0 + L + pad)
        with lock("download"):
            GLO_DIR.mkdir(parents=True, exist_ok=True)
            for la in range(math.floor(la0), math.floor(la1) + 1):
                for lo in range(math.floor(lo0), math.floor(lo1) + 1):
                    n = glo_name(la, lo)
                    fetch_atomic(GLO_URL.format(n=n), GLO_DIR / f"{n}.tif")
            mos = GLO_DIR / f"m17_mosaic_{la0:.3f}_{lo0:.3f}.tif"
            if mos.exists():                                      # a mosaic a killed run left half-written
                try:
                    import rasterio
                    with rasterio.open(mos) as x:
                        x.read(1, window=((0, 1), (0, 1)))
                except Exception:
                    mos.unlink()
            glo_mosaic(la0, la1, lo0, lo1)
            cfg = MT.site_config(r, fr, P)                        # also fetches the domain's FABDEM tiles
        cfg["m20"]["split_file"] = str((WALK22 / "train_accepted_e1.csv").relative_to(ROOT))
        cfg["m22"] = {"source": "M22 E1 continued train walk (scripts/m22_e1_walk.py)"}
        put_json(cf, cfg)
    MT.stage_site([r], P)
    MT.stage_real([r], P)
    f = P.towns / sid / "real.pkl"
    if not f.exists():
        raise RuntimeError(f"{sid}: the real stage wrote no real.pkl")
    real = pickle.loads(f.read_bytes())
    return {"built": True, "L": real["L"], "unit_rule": real["unit_rule"], "real_pkl": str(f.relative_to(ROOT)),
            "config": str(cf.relative_to(ROOT)), "build_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- one job
def result_file(sid: str) -> Path:
    return RESULTS / f"{sid}.json"


def valid(sid: str) -> bool:
    try:
        return json.loads(result_file(sid).read_text()).get("outcome") in OUTCOMES
    except Exception:
        return False


OUTCOMES = ("ineligible", "no_dem", "gate_failed", "refused_oversize", "accepted")


def run(sid: str) -> int:
    if valid(sid):
        print(sid, "done (cached)")
        return 0
    import m20_walk as MW
    if MAILRU not in MW.OVERPASS:                                 # F4d, as m20_flat (in this process only)
        MW.OVERPASS[1:1] = [MAILRU]
    MW.WALK = WALK22                                              # osm_ways' cache -> data/processed/m22/walk/osm
    Q, _, terr = queues()
    rows = {r["id"]: r for q in Q.values() for r in q}
    if sid not in rows:
        raise SystemExit(f"refused: {sid} is not a remaining train-list candidate of the walk")
    r = rows[sid]
    t0 = time.time()
    rec = {k: r[k] for k in ROW_KEYS}
    t = terr.get(sid)
    poly = poly_of(sid)
    if t is None:
        with lock("download"):
            MW.prefetch([r], {sid: poly})                         # FABDEM + GHS-BUILT tiles, one job at a time
        t = MW.terrain_one(r, poly)
        rec["terrain_source"] = "computed (m20_walk.terrain_one)"
    else:
        rec["terrain_source"] = "data/processed/m20/walk/train_terrain.csv"
    rec |= {k: t.get(k) for k in TERR_KEYS}
    e = t.get("status") == "ok" and float(t["wmedian_slope"]) >= ELIG
    rec |= {"eligible": bool(e), "band": ("B" if float(t["wmedian_slope"]) >= BAND_B else "A") if e else ""}
    if not e:
        rec["outcome"] = "no_dem" if t.get("status") != "ok" else "ineligible"
    else:
        if OSM_SOURCE == "geofabrik":
            rec |= gate_geofabrik(sid, poly)
        else:
            gate_response(sid, poly)
            rec["osm_source"] = "overpass"
        with lock("download"):                                   # osm_gate may fetch a GHS-BUILT tile
            g = MW.osm_gate(rec, poly)
        rec |= g
        if not g["gate"]:
            rec["outcome"] = "gate_failed"
        else:
            b = build({**rec, "split": "train"})
            rec |= b
            rec["outcome"] = "accepted" if b["built"] else "refused_oversize"
    if rec.get("outcome") == "accepted" and OSM_SOURCE == "geofabrik":
        m = json.loads((P22().raw / f"{sid}.json").read_text())
        rec |= {"build_osm_source": m.get("osm_source", "overpass"), "build_osm_extract": m.get("osm_extract"),
                "build_osm_extract_timestamp": m.get("osm_extract_timestamp"), "build_osm_cut": m.get("osm_cut")}
    rec |= {"seconds": round(time.time() - t0, 1), "host": platform.node(),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    put_json(result_file(sid), rec)
    print(sid, r["stratum"], rec["outcome"], f"slope {rec.get('wmedian_slope')}", f"{rec['seconds']:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------- summarize: replay the walk rule
AMEND = os.environ.get("E1_AMEND", "strict")              # strict (frozen rule) | B (post-hoc amendment, 4 Dec 2026)


def summarize(target: int, amend: str = "strict") -> int:
    """Replay the walk rule. ``strict``: the frozen rule, the replay stops at the first candidate without a result.
    ``B`` (amendment B, post hoc, docs/M22_LOG.md 4 Dec 2026): a stratum whose next candidate has no result drops out
    of the rotation (like an exhausted stratum) and the others continue. B writes *_amendB files; strict files are
    untouched by a B replay."""
    import pandas as pd
    Q, A, terr = queues()
    listed = {r["id"] for r in candidates(opt("--k", "E1_K", 400))}
    per_block = A.groupby("block").size().to_dict()
    acc = [{**r, "walk_order": i + 1, "source": "M20 train walk"} for i, r in enumerate(A.to_dict("records"))]
    pos = {s: 0 for s in Q}
    exhausted, log, pending, dropped = set(), [], None, []
    while len(acc) < target and pending is None and len(exhausted) < len(Q):
        for s in sorted(Q):
            if s in exhausted or len(acc) >= target or pending:
                continue
            while True:
                if pos[s] >= len(Q[s]):
                    exhausted.add(s)
                    break
                r = Q[s][pos[s]]
                k = known(r, terr)
                if k in ("ineligible", "no_dem"):
                    pos[s] += 1
                    continue
                if per_block.get(r["block"], 0) >= BLOCK_CAP:
                    log.append({**{x: r[x] for x in ROW_KEYS}, "outcome": "block_cap"})
                    pos[s] += 1
                    continue
                if not valid(r["id"]):
                    p = {"id": r["id"], "stratum": s, "rank": int(r["rank"]), "listed": r["id"] in listed,
                         "at_accepted": len(acc)}
                    if amend == "B":                              # amendment B: the stratum drops out
                        dropped.append(p)
                        exhausted.add(s)
                    else:
                        pending = p
                    break
                res = json.loads(result_file(r["id"]).read_text())
                pos[s] += 1
                if res["outcome"] in ("ineligible", "no_dem"):
                    continue
                log.append({**res, "outcome": res["outcome"]})
                if res["outcome"] == "accepted":
                    acc.append({**res, "walk_order": len(acc) + 1, "source": "M22 E1 continued walk"})
                    per_block[r["block"]] = per_block.get(r["block"], 0) + 1
                    break
    WALK22.mkdir(parents=True, exist_ok=True)
    sfx = "_amendB" if amend == "B" else ""
    D = pd.DataFrame(acc[:target])
    D.to_csv(WALK22 / f"train_accepted_e1{sfx}.csv", index=False)
    pd.DataFrame(log).to_csv(WALK22 / f"e1_walk_log{sfx}.csv", index=False)
    R = pd.DataFrame([json.loads(f.read_text()) for f in sorted(RESULTS.glob("*.json"))])
    outc = R.outcome.value_counts() if len(R) else pd.Series(dtype=int)
    st = {"rule": amend, "target": target, "accepted": len(D), "complete": len(D) >= target, "pending": pending,
          "dropped_strata_B": dropped,
          "exhausted_strata": sorted(exhausted), "jobs_done": len(R), "job_outcomes": outc.to_dict(),
          "by_stratum": D.groupby("stratum").size().to_dict() if len(D) else {},
          "seconds_median_by_outcome": R.groupby("outcome").seconds.median().to_dict() if len(R) else {},
          "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    put_json(WALK22 / f"e1_status{sfx}.json", st)
    print(json.dumps(st, indent=1, default=str))
    if pending:
        print(f"replay stopped at {pending['id']} ({pending['stratum']}): "
              + ("its job has not finished" if pending["listed"] else "not among the listed candidates; raise E1_K"))
    return 0


def equiv(ids: list) -> int:
    """Equivalence check (before switching): the gate metrics of finished candidates recomputed from Geofabrik cuts
    (m20_walk.osm_gate unchanged, its cache pointed at e1/equiv/) against the stored Overpass-based results; for
    accepted towns also the vehicular-class km (osm_extract.STREET_VALUES) of the build clip inside the domain box,
    stored Overpass clip vs a Geofabrik clip. -> e1/equiv/equiv.json. Never writes a result or a town file."""
    import m20_walk as MW
    import m20_towns as MT
    import shapely
    from pyproj import Transformer
    from urbanmorph.data.osm_extract import STREET_VALUES
    EQ = E1 / "equiv"
    MW.WALK = EQ
    rows, P = [], P22()
    for sid in ids:
        old = json.loads(result_file(sid).read_text())
        poly = poly_of(sid)
        info = gate_geofabrik(sid, poly, EQ)
        with lock("download"):
            g = MW.osm_gate(old, poly)
        row = {"id": sid, "iso3": old["iso3"], "stored_outcome": old["outcome"], "extract": info["osm_extract"],
               "extract_timestamp": info["osm_extract_timestamp"]}
        for k in ("ways", "vehicular_km", "built_cells", "coverage_any_way", "gate"):
            row[f"{k}_overpass"], row[f"{k}_geofabrik"] = old.get(k), g[k]
        row["gate_flip"] = bool(old.get("gate")) != bool(g["gate"])
        if old["outcome"] == "accepted" and "--km" in sys.argv:
            fr = MT.town_frame({**old, "split": "train"})
            L, _, _, x0, y0 = MT.domain_geom(fr)
            Q = P22()
            Q.raw = Q.cities = EQ / "build"
            Q.raw.mkdir(parents=True, exist_ok=True)
            osm_geofabrik({**old, "split": "train"}, Q)
            to_utm = Transformer.from_crs("EPSG:4326", fr["crs"], always_xy=True).transform
            box = shapely.box(x0, y0, x0 + L, y0 + L)
            for tag, clip in (("overpass", P.clip(sid)), ("geofabrik", Q.clip(sid))):
                km = 0.0
                for w in opl_ways(clip):
                    if w["tags"].get("highway") in STREET_VALUES and len(w["geometry"]) >= 2:
                        ln = shapely.LineString([to_utm(p["lon"], p["lat"]) for p in w["geometry"]])
                        km += ln.intersection(box).length / 1000.0
                row[f"domain_vehicular_km_{tag}"] = round(km, 2)
            man = P.towns / sid / "town_manifest.json"
            if man.exists():
                row["stored_real_vehicular_km_domain"] = json.loads(man.read_text())["counts"]["vehicular_km_domain"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    put_json(EQ / "equiv.json", rows)
    return 0


def probe() -> int:
    """Can this machine reach the download sources? (HEAD / tiny GET only.)"""
    import m20_walk as MW
    from m17_build_holdout import GLO_URL, glo_name
    if MAILRU not in MW.OVERPASS:
        MW.OVERPASS[1:1] = [MAILRU]
    tests = [(u.replace("interpreter", "status"), "GET") for u in MW.OVERPASS]
    tests += [(MW.FAB_URL.format(g="N30E010-N40E020_FABDEM_V1-2", t="N37E014_FABDEM_V1-2.tif"), "HEAD"),
              (GLO_URL.format(n=glo_name(37, 14)), "HEAD"), (MW.BUILT_URL.format(rc="R5_C19"), "HEAD")]
    ok = True
    for url, m in tests:
        try:
            req = urllib.request.Request(url, method=m, headers={"User-Agent": MW.UA})
            with urllib.request.urlopen(req, timeout=30) as x:
                print("OK  ", x.status, url)
        except urllib.error.HTTPError as e:
            print("HTTP", e.code, url)
            ok &= e.code in (403, 405, 429)                       # reachable, refuses the method / rate
        except Exception as e:
            print("FAIL", type(e).__name__, str(e)[:100], url)
            ok = False
    return 0 if ok else 1


def main() -> int:
    a = [x for x in sys.argv[1:]]
    cmd = a[0] if a else ""
    if cmd == "list":
        print("\n".join(r["id"] for r in candidates(opt("--k", "E1_K", 400))))
        return 0
    if cmd == "pending":                                          # the runner's checkpoint scan, one process
        print("\n".join(r["id"] for r in candidates(opt("--k", "E1_K", 400)) if not valid(r["id"])))
        return 0
    if cmd == "done" and len(a) >= 2:
        return 0 if valid(a[1]) else 1
    if cmd == "run" and len(a) >= 2:
        return run(a[1])
    if cmd == "summarize":
        return summarize(opt("--target", "E1_TARGET", 100), "B" if "--amend-b" in a else AMEND)
    if cmd == "probe":
        return probe()
    if cmd in ("regions", "fetch"):
        return regions(cmd == "fetch")
    if cmd == "cleanup":
        return cleanup()
    if cmd == "equiv" and len(a) >= 2:
        return equiv([x for x in a[1:] if not x.startswith("--")])
    print("usage: m22_e1_walk.py list | pending | run ID | done ID | summarize | probe | regions | fetch | cleanup | "
          "equiv ID..  [--k K] [--target N]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
