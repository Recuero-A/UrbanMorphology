"""Milestone 21, exploratory (no claim, nothing here feeds a decision): every street generator we have on terrain much
steeper than KAIST, next to the real streets. Train-H towns only (guarded); the M21 thresholds were tuned by eye on
KAIST and are applied UNCHANGED here (the question is whether they transfer).

Models per town (seed 1):
  1  M20 A0 ungated                     stored plan-item-1 run  data/processed/m20/trainh/look/J_delta-none/<id>/a0/s01  (read only)
  2  M20 A0 + H3 (rho_c train-H, k 1.25) stored kappa-fit run    data/processed/m20/h3/fit/k1.25/J_delta-none/<id>/a0/s01 (read only)
  3  2 + H1 + H2                        m20_devlook.hybrid_job on a COPY of 2 under data/processed/m21/steep/<id>/m20gated/
  4  M21 C-proc                         m21_structure.run_one(CFG + "+H") with the town's record (module globals pointed at
  5  4 + H1 + H2                        the town in this process only); procedural arterials from the town's terrain

    python scripts/m21_steep.py guard --town T
    python scripts/m21_steep.py hybrid --town T         model 3
    python scripts/m21_steep.py m21 --town T            procedural arterials + models 4 and 5 (+ an H1-only pass, for
                                                        the connector / switchback split of the figure)
    python scripts/m21_steep.py measure --town T        metrics of every model -> data/processed/m21/steep/<id>/metrics.{json,md}
    python scripts/m21_steep.py fig --town T [--name N] outputs/m21/figures/steep_<name>_all_models.png
    python scripts/m21_steep.py glb --town T --model {m21h,m20h} [--name N]  GLB + viewer.json
    python scripts/m21_steep.py shot --town T --model M [--name N]           Godot oblique shot

Writes only under data/processed/m21/steep/, outputs/m21/figures/ and outputs/trialcities/steep/. One process,
nice 10, torch 1 thread.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import shutil
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

STEEP = ROOT / "data" / "processed" / "m21" / "steep"
FIGS = ROOT / "outputs" / "m21" / "figures"
OUT3D = ROOT / "outputs" / "trialcities" / "steep"
WALK = ROOT / "data" / "processed" / "m20" / "walk"
LISTS = ROOT / "configs" / "m20_pool" / "lists"
UNGATED = ROOT / "data" / "processed" / "m20" / "trainh" / "look"
GATED = ROOT / "data" / "processed" / "m20" / "h3" / "fit" / "k1.25"
CFG = "CprocF+j40+dp8+tc+tl0.5+bt3+dt4+bc1"            # X1's best C-proc configuration, unchanged
CLASSES = ("0-5", "5-10", "10-20", "20-30", "30-inf")
# M15 declared held-out metros (and Seoul, listed with them in configs/m17_holdout.json): (lat, lon)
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
    if not any(str(p).startswith(str(b.resolve())) for b in (STEEP, FIGS, OUT3D)):
        raise SystemExit(f"refused: {p}")


# ---------------------------------------------------------------- membership guard (booleans only)
def _hav_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def guard(sid: str) -> dict:
    """train-H (accepted list and the frozen train list), in no dev / hold / study / anchor / train-flat list and not
    a dev-H unit; > 60 km from every M15 held-out metro; > 60 km from every M12 test-split tile."""
    import pandas as pd
    acc = pd.read_csv(WALK / "train_accepted.csv").set_index("id")
    ok_train = sid in acc.index and sid in set(pd.read_csv(LISTS / "train.csv.gz", usecols=["id"]).id)
    other = set()
    for s in ("dev", "hold", "study"):
        other |= set(pd.read_csv(LISTS / f"{s}.csv.gz", usecols=["id"]).id)
    U = json.loads((ROOT / "configs" / "m20_pool" / "dev_units.json").read_text())
    other |= set(U["reference"]) | set(U["descriptive"])
    for f in ("dev_accepted.csv", "anchor_accepted.csv", "train_flat_accepted.csv"):
        other |= set(pd.read_csv(WALK / f, usecols=["id"]).id)
    if not ok_train or sid in other:
        raise SystemExit(f"refused: {sid} is not train-H or is in another list")
    ll = (float(acc.lat[sid]), float(acc.lon[sid]))
    near = [k for k, v in M15_HELD.items() if _hav_km(ll, v) < HELD_KM]
    m12 = pd.read_csv(ROOT / "data" / "processed" / "m12" / "samples_m12.csv", usecols=["split", "center_lat", "center_lon"])
    t = m12[m12.split == "test"]
    d12 = min((_hav_km(ll, (a, b)) for a, b in zip(t.center_lat, t.center_lon)), default=1e9)
    if near or d12 < HELD_KM:
        raise SystemExit(f"refused: {sid} lies near an M15 held-out metro or an M12 test tile")
    return {"town": sid, "train_h": True, "other_lists": False, "m15_held_out_near": False,
            "m12_test_min_km_ge_60": True}


# ---------------------------------------------------------------- the town's record and paths
def real_of(sid):
    import m20_towns as MT
    return MT.load_town(sid, MT.Paths(scratch=False))


def point_m21(sid):
    """m21_structure's module globals pointed at the town (this process only; the file is not modified)."""
    import m20_devlook as DL
    import m21_structure as M
    M.SID, M.SPLIT = sid, "train"
    M.OUT = STEEP / sid / "structure"
    M.load_real = lambda: real_of(sid)
    M.devlook = lambda: DL                                 # the plain look module (m20_h3.devlook points it at KAIST)
    return M


# ---------------------------------------------------------------- model 3: hybrid on a copy of the gated run
def stage_hybrid(a) -> int:
    _nice()
    guard(a.town)
    import m20_devlook as DL
    base = STEEP / a.town / "m20gated"
    src = GATED / "J_delta-none" / a.town
    dst = base / "J_delta-none" / a.town
    _guard_out(dst)
    for rel in ("sampler_parts.pkl.gz", "sampler_parts.json", "a0/s01.json.gz", "a0/s01.state.pkl.gz", "a0/s01.h3.json"):
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        if not (dst / rel).exists():
            shutil.copy2(src / rel, dst / rel)
    r = DL.hybrid_job(("train", a.town, 1, "none", base))
    print(r)
    return 0


# ---------------------------------------------------------------- models 4, 5
def stage_m21(a) -> int:
    _nice()
    guard(a.town)
    import m20_devlook as DL
    M = point_m21(a.town)
    real = M.load_real()
    fa = M.OUT / "arterials_proc.pkl.gz"
    M.guard_out(fa)
    if not fa.exists():
        t0 = time.time()
        art = M.arterials_proc(real)
        art["seconds"] = time.time() - t0
        M.put_pkl(fa, art)
        print(f"arterials: {len(art['graph'].edges)} edges, {art['seconds']:.0f} s", flush=True)
    cap = {}
    orig = DL.run_compact

    def wrapped(s, T, grad_at, ev, P, snap_every=1, h1=True, h2=True, unit=None):
        res = orig(s, T, grad_at, ev, P, snap_every=snap_every, h1=h1, h2=h2, unit=unit)
        if h1 and h2:                                      # after the real call: an H1-only pass for the figure split
            t = time.time()
            r1 = orig(s, T, grad_at, ev, P, snap_every=snap_every, h1=True, h2=False, unit=unit)
            cap.update(graph=DL.typed_json_of(r1["graph"], r1["kind"]), km=r1["km"], seconds=time.time() - t)
        return res
    DL.run_compact = wrapped
    rec = M.run_one(CFG + "+H", 1)
    f = M.OUT / "runs" / f"{CFG}+H__s01.h1only.pkl.gz"
    M.guard_out(f)
    M.put_pkl(f, cap)
    print("H1-only pass", cap.get("km"), f"{cap.get('seconds', 0):.0f} s (not counted in the wall time)")
    return 0


# ---------------------------------------------------------------- loading every model as typed segment sets
def gsegs(gj, sel=None):
    N = np.array(gj["nodes"], float).reshape(-1, 2)
    E = np.array(gj["edges"], int).reshape(-1, 2)
    if sel is not None:
        E = E[sel]
    return N[E] if len(E) else np.zeros((0, 2, 2))


def on_any(S, ref, tol=2.5):
    import shapely
    if not len(S) or not len(ref):
        return np.zeros(len(S), bool)
    tree = shapely.STRtree(shapely.linestrings(ref))
    _, d = tree.query_nearest(shapely.points(S.mean(1)), return_distance=True, all_matches=False)
    return d < tol


def models(sid) -> dict:
    """{key: {"title", "veh_gj" (graph json of the vehicular network, with cls/st), "layers": {role: segs},
    "ped_km_dom", "wall_s", "wall_note", "centre"}}."""
    import m20_devlook as DL
    M = point_m21(sid)
    out = {}
    real = real_of(sid)
    from urbanmorph.experiments.graph_io import graph_to_json
    out["real"] = {"title": "Real OSM streets (vehicular classes)", "veh_gj": graph_to_json(real["vehicular"]["native"]),
                   "layers": {"real": gsegs(graph_to_json(real["vehicular"]["native"]))}, "wall_s": None}
    ug = DL.get_jgz(UNGATED / "J_delta-none" / sid / "a0" / "s01.json.gz")
    out["a0"] = {"title": "M20 A0 (ungated), seed 1", "veh_gj": ug["graph"], "layers": {"base": gsegs(ug["graph"])},
                 "wall_s": ug["seconds"], "note": f"round cap hit: {ug['round_cap_hit']}, "
                                                  f"{ug['windows_started']}/{ug['windows']} windows started"}
    gg = DL.get_jgz(GATED / "J_delta-none" / sid / "a0" / "s01.json.gz")
    out["cap"] = {"title": "M20 A0 + density cap (H3, κ = 1.25), seed 1", "veh_gj": gg["graph"],
                  "layers": {"base": gsegs(gg["graph"])}, "wall_s": gg["seconds"],
                  "note": f"{gg['windows_started']}/{gg['windows']} windows started, "
                          f"{100 * gg['h3']['gated_share_of_extension_candidates']:.0f} % of extension candidates gated"
                          if "h3" in gg else ""}
    fh = STEEP / sid / "m20gated" / "J_delta-none" / sid / "hybrid" / "s01.json.gz"
    if fh.exists():
        hb = DL.get_jgz(fh)
        g12, g1 = hb["arms"]["H12"]["graph"], hb["arms"]["H1"]["graph"]
        S12, K12 = gsegs(g12), np.array(g12["kind"], int)
        S1, K1 = gsegs(g1), np.array(g1["kind"], int)
        base = out["cap"]["layers"]["base"]
        veh = S12[K12 == 0]
        isb = on_any(veh, base)
        h1add = S1[(K1 == 0) & ~on_any(S1, base)]
        isc = on_any(veh, h1add)
        veh_mask = K12 == 0
        out["caph"] = {"title": "M20 A0 + density cap + H1 + H2, seed 1",
                       "veh_gj": {**g12, "edges": np.array(g12["edges"]).reshape(-1, 2)[veh_mask].tolist(),
                                  "cls": np.array(g12["cls"])[veh_mask].tolist(),
                                  "st": np.array(g12["st"])[veh_mask].tolist(), "kind": [0] * int(veh_mask.sum())},
                       "layers": {"base": veh[isb], "h1": veh[~isb & isc], "h2": veh[~isb & ~isc],
                                  "ped": S12[K12 > 0]},
                       "wall_s": gg["seconds"] + hb["arms"]["H12"]["seconds"],
                       "note": f"hybrid {hb['arms']['H12']['seconds']:.0f} s on top of the cap run"}
    fr = M.OUT / "runs" / f"{CFG}+H__s01.pkl.gz"
    if fr.exists():
        r = M.get_pkl(fr)
        art = gsegs(r["anchor"]) if "anchor" in r else np.zeros((0, 2, 2))
        S = gsegs(r["clean"])
        isa = on_any(S, art)
        con = np.asarray(r.get("connector_segs", []), float).reshape(-1, 2, 2)
        isc = on_any(S, con) & ~isa
        hs = r["hybrid"]["seconds"]
        cap_f = M.OUT / "runs" / f"{CFG}+H__s01.h1only.pkl.gz"
        h1s = M.get_pkl(cap_f).get("seconds", 0.0) if cap_f.exists() else 0.0
        wall_h = r["wall_s"] - h1s                       # the H1-only figure pass is not part of the model
        out["m21"] = {"title": "M21 C-proc (procedural main roads, grow from network, ...), seed 1", "veh_gj": r["clean"],
                      "layers": {"base": S[~isa & ~isc], "art": S[isa], "con": S[isc]},
                      "wall_s": wall_h - hs, "centre": r["centre"], "note": ""}
        hg = r["hybrid"]["graph"]
        K = np.array(hg["kind"], int)
        SH = gsegs(hg)
        vh = SH[K == 0]
        isb = on_any(vh, S)
        h1add = np.zeros((0, 2, 2))
        if cap_f.exists():
            c1 = M.get_pkl(cap_f)["graph"]
            S1, K1 = gsegs(c1), np.array(c1["kind"], int)
            h1add = S1[(K1 == 0) & ~on_any(S1, S)]
        isc1 = on_any(vh, h1add)
        B = vh[isb]
        isa2 = on_any(B, art)
        isc2 = on_any(B, con) & ~isa2
        vm = K == 0
        out["m21h"] = {"title": "M21 C-proc + H1 + H2, seed 1",
                       "veh_gj": {**hg, "edges": np.array(hg["edges"]).reshape(-1, 2)[vm].tolist(),
                                  "cls": np.array(hg["cls"])[vm].tolist(), "st": np.array(hg["st"])[vm].tolist(),
                                  "kind": [0] * int(vm.sum())},
                       "layers": {"base": B[~isa2 & ~isc2], "art": B[isa2], "con": B[isc2], "h1": vh[~isb & isc1],
                                  "h2": vh[~isb & ~isc1], "ped": SH[K > 0]},
                       "wall_s": wall_h, "centre": r["centre"], "note": f"hybrid {hs:.0f} s"}
    return out


# ---------------------------------------------------------------- metrics (one convention for every panel)
def metrics_of(gj, ped_segs, real) -> dict:
    """km in the unit / domain; pieces and the largest piece's share of length (domain); dead-end share = degree-1 /
    (degree-1 + degree >= 3) nodes inside the unit; median block = median area of the faces whose centroid lies in the
    unit; share of unit length on > 15 % grade = M1/M2's share_gt15 (hilltown.unit_metrics on the unit-clipped graph,
    window grades on FABDEM 32 m), length-weighted over the 5 slope classes, and on > 30 % land alone; stairs / ramps
    km inside the unit."""
    import shapely
    import m20_towns as MT
    import m21_structure as M
    from m20_h3_fit import gen_unit_graph
    from urbanmorph.metrics import hilltown as H
    poly = real["polygon"]
    shapely.prepare(poly)
    L = float(real["L"])
    S = gsegs(gj)
    o = {}
    lines = shapely.linestrings(S)
    o["km_dom"] = float(shapely.length(lines).sum() / 1000)
    o["km_unit"] = float(shapely.length(shapely.intersection(lines, poly)).sum() / 1000)
    nodes, E = M.graph_from_segments(S)
    Ls = np.hypot(*(nodes[E[:, 0]] - nodes[E[:, 1]]).T)
    k, lab = M.components(nodes, E)
    clen = np.bincount(lab[E[:, 0]], weights=Ls)
    nz = clen[clen > 0]
    o["pieces"] = int(len(nz))
    o["largest_share"] = float(nz.max() / nz.sum())
    deg = np.bincount(E.ravel(), minlength=len(nodes))
    ins = shapely.contains_xy(poly, nodes[:, 0], nodes[:, 1])
    d1, d3 = int(((deg == 1) & ins).sum()), int(((deg >= 3) & ins).sum())
    o["deadend_share"] = d1 / max(d1 + d3, 1)
    o["junctions_unit"] = d3
    polys = shapely.get_parts(shapely.polygonize(shapely.linestrings(nodes[E])))
    a = shapely.area(polys)[shapely.contains_xy(poly, *shapely.get_coordinates(shapely.centroid(polys)).T)] \
        if len(polys) else np.zeros(0)
    o["blocks_unit"] = int(len(a))
    o["block_median_ha"] = float(np.median(a) / 1e4) if len(a) else None
    F = MT.hill_field(real)
    gj2 = {**gj, "cls": gj.get("cls", [0] * len(gj["edges"])), "st": gj.get("st", [0] * len(gj["edges"]))}
    g = gen_unit_graph(gj2, poly, L) if "real_native" not in gj else gj["real_native"]
    m = H.unit_metrics(g, F, access=False)
    num = den = 0.0
    for c in CLASSES:
        km_c, sh = m.get(f"street_km@{c}", 0.0), m.get(f"share_gt15@{c}", float("nan"))
        if km_c > 0 and np.isfinite(sh):
            num += sh * km_c
            den += km_c
        o[f"density@{c}"] = float(m.get(f"density@{c}", float("nan")))
    o["share_gt15_unit"] = num / den if den else None
    o["share_gt15_30"] = float(m.get("share_gt15@30-inf", float("nan")))
    o["km_unit_m1"] = float(m.get("street_km@unit", float("nan")))
    if len(ped_segs):
        pl = shapely.linestrings(ped_segs)
        o["ped_km_unit"] = float(shapely.length(shapely.intersection(pl, poly)).sum() / 1000)
        o["ped_km_dom"] = float(shapely.length(pl).sum() / 1000)
    else:
        o["ped_km_unit"] = o["ped_km_dom"] = 0.0
    return o


def slope_stats(real) -> dict:
    t32 = real["terrain32"]
    s = np.asarray(t32["slope_pct"], float)
    land = np.asarray(t32["land"], bool) & np.isfinite(s)
    out = {"unit_land_km2": float(land.sum() * t32["res"] ** 2 / 1e6)}
    for th in (15, 20, 30):
        out[f"share_gt{th}"] = float((s[land] > th).mean())
    out["median_slope"] = float(np.median(s[land]))
    return out


ORDER = ("real", "a0", "cap", "caph", "m21", "m21h")
SHORT = {"real": "Real OSM", "a0": "M20 A0", "cap": "M20 + cap", "caph": "M20 + cap + H1/H2", "m21": "M21 C-proc",
         "m21h": "M21 C-proc + H1/H2"}


def stage_measure(a) -> int:
    _nice()
    guard(a.town)
    real = real_of(a.town)
    from urbanmorph.experiments.graph_io import graph_to_json
    ms = models(a.town)
    out = {"town": a.town, "slope": slope_stats(real), "config_m21": CFG, "models": {}}
    for k in ORDER:
        if k not in ms:
            continue
        d = ms[k]
        gj = d["veh_gj"]
        if k == "real":
            gj = {**gj, "real_native": real["vehicular"]["unit_native"]}
        ped = d["layers"].get("ped", np.zeros((0, 2, 2)))
        t0 = time.time()
        m = metrics_of(gj, ped, real)
        m["wall_s"] = d.get("wall_s")
        if k == "real":                                   # the real steps layer, for reference
            import shapely
            P = real["pedestrian"]
            st = [np.asarray(l_) for l_, f in zip(P["unit_lines"], P["unit_steps"]) if f and len(l_) >= 2]
            m["ped_km_unit"] = float(sum(shapely.length(shapely.linestrings(x)) for x in st) / 1000)
            m["ped_note"] = "real OSM highway=steps in the unit"
        out["models"][k] = m
        print(k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in m.items()},
              f"({time.time() - t0:.0f} s)", flush=True)
    f = STEEP / a.town / "metrics.json"
    _guard_out(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    (STEEP / a.town / "metrics.md").write_text(table_md(out))
    print(table_md(out))
    return 0


def _f(v, fmt):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, fmt)


def table_md(out) -> str:
    s = out["slope"]
    rows = [f"# {out['town']}: all models, seed 1 (exploratory; M21 thresholds tuned on KAIST, applied unchanged)", "",
            f"Unit land {s['unit_land_km2']:.2f} km2; slope > 15 / 20 / 30 %: {100 * s['share_gt15']:.0f} / "
            f"{100 * s['share_gt20']:.0f} / {100 * s['share_gt30']:.0f} % of unit land; median slope {s['median_slope']:.1f} %.",
            "", "| model | km unit | km domain | pieces | largest piece | dead-end share | median block ha | "
                "share > 15 % grade (unit) | same, on > 30 % land | stairs/ramps km unit | wall |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        if k not in out["models"]:
            continue
        m = out["models"][k]
        w = m.get("wall_s")
        rows.append(f"| {SHORT[k]} | {m['km_unit']:.1f} | {m['km_dom']:.0f} | {m['pieces']} | "
                    f"{100 * m['largest_share']:.0f} % | {100 * m['deadend_share']:.0f} % | {_f(m['block_median_ha'], '.2f')} | "
                    f"{_f(m['share_gt15_unit'] and 100 * m['share_gt15_unit'], '.0f')} % | "
                    f"{_f(100 * m['share_gt15_30'], '.0f')} % | {m['ped_km_unit']:.2f}"
                    f"{' (real steps)' if k == 'real' else ''} | {'–' if w is None else f'{w / 60:.1f} min'} |")
    rows += ["", "km unit: vehicular km clipped to the unit polygon; pieces / largest piece: connected components of the "
                 "whole-domain vehicular graph; dead ends and blocks: nodes / face centroids inside the unit; grade: "
                 "M1/M2 share_gt15 (window grades on FABDEM 32 m), length-weighted over the slope classes.", ""]
    return "\n".join(rows)


# ---------------------------------------------------------------- figure
C_REAL, C_GEN, C_ART, C_CON, C_H1, C_H2, C_PED = "#c0392b", "#1f4e9c", "#111111", "#00a0b0", "#ff7a00", "#e0189a", "#0fa57a"


def stage_fig(a) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LightSource, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import m20_kaist_wholetown as K
    _nice()
    guard(a.town)
    real = real_of(a.town)
    met = json.loads((STEEP / a.town / "metrics.json").read_text())
    ms = models(a.town)
    L = float(real["L"])
    t32 = real["terrain32"]
    z, xs, ys = K.terrain_display(t32, L)
    X, Y = np.meshgrid(xs, ys)
    shade = LightSource(315, 40).shade(z, cmap=plt.cm.Greys_r, vert_exag=2.0, blend_mode="soft",
                                       vmin=z.min() - 120, vmax=z.max() + 30)
    sl = np.asarray(t32["slope_pct"], float)
    H_, W_ = sl.shape
    ext32 = (t32["x0"], t32["x0"] + W_ * t32["res"], t32["y1"] - H_ * t32["res"], t32["y1"])
    steep = np.ma.masked_where(~(np.nan_to_num(sl) > 30), np.ones_like(sl))
    span = z.max() - z.min()
    step = 10 if span < 400 else 20 if span < 800 else 25
    lv = np.arange(np.floor(z.min() / step) * step, z.max() + step, step)
    major = 5 * step
    poly = real["polygon"]
    halo = [pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()]
    dark = [pe.Stroke(linewidth=3.4, foreground="#222"), pe.Normal()]
    s = met["slope"]
    styles = {"real": (C_REAL, 0.9), "base": (C_GEN, 0.6), "art": (C_ART, 1.5), "con": (C_CON, 1.7), "h1": (C_H1, 2.0),
              "h2": (C_H2, 2.0), "ped": (C_PED, 2.0)}
    fig, axs = plt.subplots(2, 3, figsize=(27, 22.5))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.865, bottom=0.085, wspace=0.03, hspace=0.2)
    for ax, k in zip(axs.ravel(), ORDER):
        ax.imshow(shade, extent=(0, L, 0, L), origin="upper", interpolation="bilinear")
        ax.imshow(steep, extent=ext32, origin="upper", cmap=ListedColormap(["#d9822b"]), alpha=0.22,
                  interpolation="nearest", zorder=1)
        ax.contour(X, Y, z, levels=[v for v in lv if v % major == 0], colors="#6b5a3e", linewidths=0.55, alpha=0.65)
        if k not in ms:
            ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", fontsize=20)
            continue
        d = ms[k]
        for j, role in enumerate(("real", "base", "art", "con", "h1", "h2", "ped")):
            S_ = d["layers"].get(role)
            if S_ is not None and len(S_):
                c, w = styles[role]
                ax.add_collection(LineCollection(S_, colors=c, linewidths=w, capstyle="round", zorder=3 + j,
                                                 path_effects=halo if role not in ("real", "base") else None))
        for g in getattr(poly, "geoms", [poly]):
            px, py = g.exterior.xy
            ax.plot(px, py, color="#ffd21f", lw=1.8, zorder=20, path_effects=dark)
        if d.get("centre") is not None:
            ax.plot(*d["centre"], marker="*", ms=15, color="#ffd21f", mec="#111", mew=1.2, zorder=21)
        ax.plot([150, 1150], [150, 150], color="k", lw=4, zorder=22)
        ax.text(650, 210, "1 km", ha="center", fontsize=11, zorder=22, bbox=dict(fc="w", ec="none", alpha=.8))
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        m = met["models"][k]
        w = m.get("wall_s")
        sub = [f"{m['km_unit']:.1f} km in the unit, {m['km_dom']:.0f} km in the domain"
               + ("" if w is None else f";  wall {w / 60:.1f} min"),
               f"{m['pieces']} piece{'s' if m['pieces'] != 1 else ''} (largest {100 * m['largest_share']:.0f} % of length), dead ends "
               f"{100 * m['deadend_share']:.0f} %, median block {_f(m['block_median_ha'], '.2f')} ha",
               f"length on > 15 % grade {_f(m['share_gt15_unit'] and 100 * m['share_gt15_unit'], '.0f')} % "
               f"(on > 30 % land {_f(100 * m['share_gt15_30'], '.0f')} %), "
               + (f"real steps {m['ped_km_unit']:.2f} km" if k == "real" else f"stairs/ramps {m['ped_km_unit']:.2f} km")
               + " in the unit"]
        sub.append(d.get("note") or " ")                 # four lines in every panel (aligned titles)
        ax.set_title(d["title"], fontsize=15, fontweight="bold", loc="left", pad=8 + 17 * len(sub))
        ax.text(0, 1.006, "\n".join(sub), transform=ax.transAxes, fontsize=11.5, va="bottom", color="#333",
                linespacing=1.3)
    leg = [Line2D([], [], color=C_REAL, lw=2, label="real OSM streets (vehicular classes)"),
           Line2D([], [], color=C_GEN, lw=2, label="generated streets"),
           Line2D([], [], color=C_ART, lw=2.2, label="M21 procedural main roads (terrain only)"),
           Line2D([], [], color=C_CON, lw=2.4, label="M21 E: component connectors"),
           Line2D([], [], color=C_H1, lw=2.6, label="H1: added connectors (vehicular)"),
           Line2D([], [], color=C_H2, lw=2.6, label="H2: switchbacks (vehicular)"),
           Line2D([], [], color=C_PED, lw=2.2, label="H2: stairs / stepped ramps"),
           Patch(fc="#d9822b", alpha=0.35, label="land > 30 % slope"),
           Line2D([], [], color="#ffd21f", lw=1.8, label="unit outline", path_effects=dark),
           Line2D([], [], marker="*", color="#ffd21f", mec="#111", ms=14, lw=0, label="M21 town centre (terrain only)")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.01, 0.958), ncol=5, frameon=False, fontsize=14)
    fig.suptitle(f"{a.label}: every street generator on steep terrain, seed 1 — unit {s['unit_land_km2']:.1f} km² of land, "
                 f"{100 * s['share_gt20']:.0f} % > 20 % slope, {100 * s['share_gt30']:.0f} % > 30 %; 4.1 km domain",
                 x=0.01, ha="left", fontsize=21, fontweight="bold", y=0.985)
    notes = ("Exploratory, train-H town (study data never used). M20 runs are the stored plan-item-1 (ungated) and "
             "κ-fit (κ = 1.25, real train-H ρ_c) seed-1 runs; hybrids run on copies. M21 C-proc = X1's best "
             f"configuration ({CFG}), thresholds tuned by eye on KAIST and applied unchanged here. "
             f"Hillshade + {major:.0f} m contours (FABDEM). Grade = M1/M2 share_gt15 (window grades, FABDEM 32 m), "
             "unit only. Wall = generation time on one niced core while other jobs ran.")
    fig.text(0.01, 0.075, textwrap.fill(notes, 250), fontsize=13, va="top", linespacing=1.5)
    out = FIGS / f"steep_{a.name or a.town}_all_models.png"
    _guard_out(out)
    fig.savefig(out, dpi=a.dpi or 80)
    print(out)
    return 0


# ---------------------------------------------------------------- 3D: GLB + Godot shot of one model
def stage_glb(a) -> int:
    _nice()
    guard(a.town)
    from scipy import ndimage
    from m19_petra_a5_3d import glb, normals
    real = real_of(a.town)
    ms = models(a.town)
    d = ms[a.model]
    L = float(real["L"])
    t32 = real["terrain32"]
    Z = np.asarray(t32["elev"], float)
    Z = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    RES3, STEP, LIFT = 8.0, 4.0, 0.35
    xs = np.arange(0, L + RES3 / 2, RES3)
    ys = xs[::-1]

    def surf(x, y):
        return ndimage.map_coordinates(Z, [(t32["y1"] - np.asarray(y)) / t32["res"] - 0.5,
                                           (np.asarray(x) - t32["x0"]) / t32["res"] - 0.5], order=3, mode="nearest")
    XX, YY = np.meshgrid(xs, ys)
    E = surf(XX.ravel(), YY.ravel()).reshape(XX.shape)
    h, w = E.shape
    P = np.c_[XX.ravel(), E.ravel(), -YY.ravel()].astype(np.float32)
    rr = np.arange(h - 1)[:, None] * w + np.arange(w - 1)[None, :]
    I = np.c_[rr.ravel(), (rr + w).ravel(), (rr + 1).ravel(), (rr + 1).ravel(), (rr + w).ravel(), (rr + w + 1).ravel()]
    I = I.astype(np.uint32)
    gy, gx = np.gradient(E, RES3)
    slope = (np.hypot(gx, gy).ravel() * 100)[I].mean(1)
    N = normals(P, I.ravel())
    meshes = []
    for name, lo, hi, rgb in (("terrain_flat", -1, 8, [0.47, 0.56, 0.33]), ("terrain_slope", 8, 25, [0.36, 0.47, 0.28]),
                              ("terrain_steep", 25, 1e9, [0.24, 0.35, 0.22])):
        tri = I[(slope > lo) & (slope <= hi)]
        if len(tri):
            u, inv = np.unique(tri.ravel(), return_inverse=True)
            meshes.append((name, P[u], N[u], None, inv.astype(np.uint32), rgb + [1]))

    def ribbons(segs, width, lift):
        Ps, Is = [], []
        for p, q in segs:
            Ls = float(np.hypot(*(q - p)))
            if Ls < 0.5:
                continue
            n = max(2, int(np.ceil(Ls / STEP)) + 1)
            pts = p + (q - p) * np.linspace(0, 1, n)[:, None]
            dd = (q - p) / Ls
            off = np.array([-dd[1], dd[0]]) * width / 2
            side = np.r_[pts + off, pts - off]
            if (side < 0).any() or (side > L).any():
                continue
            zz = surf(side[:, 0], side[:, 1]) + lift
            o = sum(len(x) for x in Ps)
            Ps.append(np.c_[side[:, 0], zz, -side[:, 1]])
            i = np.arange(n - 1)
            Is.append(np.c_[o + i, o + n + i, o + i + 1, o + i + 1, o + n + i, o + n + i + 1].ravel())
        P_ = np.concatenate(Ps).astype(np.float32)
        I_ = np.concatenate(Is).astype(np.uint32)
        return P_, normals(P_, I_), None, I_
    ly = d["layers"]
    for name, key, rgba, wd, lift in (("streets_local", "base", [0.18, 0.18, 0.2, 1], 6.0, LIFT),
                                      ("streets_main", "art", [0.08, 0.08, 0.09, 1], 10.0, LIFT + 0.05),
                                      ("streets_connectors", "con", [0.0, 0.55, 0.65, 1], 6.0, LIFT + 0.1),
                                      ("streets_H1", "h1", [0.95, 0.45, 0.10, 1], 6.0, LIFT + 0.15),
                                      ("streets_H2_switchbacks", "h2", [0.88, 0.09, 0.60, 1], 6.0, LIFT + 0.15),
                                      ("stairs_ramps_H2", "ped", [0.06, 0.65, 0.48, 1], 3.0, LIFT + 0.2)):
        S_ = ly.get(key, [])
        if len(S_):
            Pr, Nr, _, Ir = ribbons(S_, wd, lift)
            meshes.append((name, Pr, Nr, None, Ir, rgba))
    od = OUT3D / f"{a.name or a.town}_{a.model}"
    _guard_out(od)
    od.mkdir(parents=True, exist_ok=True)
    glb(meshes, od / "scene.glb")
    allS = ly["base"]
    c = np.asarray(d.get("centre") or [L / 2, L / 2])
    mid = allS.mean(1)
    ln = np.linalg.norm(allS[:, 1] - allS[:, 0], axis=1)
    dc = np.linalg.norm(mid - c, axis=1)
    dc[(ln < 20) | (dc < 150)] = np.inf
    i = int(np.argmin(dc))
    p0 = mid[i]
    dv = allS[i][1] - allS[i][0]
    look = p0 + dv / max(float(np.linalg.norm(dv)), 1e-6) * 60.0
    z0, zl = float(surf([p0[0]], [p0[1]])[0]), float(surf([look[0]], [look[1]])[0])
    view = {"spawn": [float(p0[0]), z0 + 1.7, float(-p0[1])], "look_at": [float(look[0]), zl + 1.7, float(-look[1])],
            "extent": L, "source": f"{a.town} {a.model} seed 1"}
    (od / "viewer.json").write_text(json.dumps(view))
    print(od / "scene.glb", f"{(od / 'scene.glb').stat().st_size / 1e6:.0f} MB")
    return 0


def stage_shot(a) -> int:
    import subprocess
    from m20_kaist_wholetown import GODOT
    od = OUT3D / f"{a.name or a.town}_{a.model}"
    L = json.loads((od / "viewer.json").read_text())["extent"]
    cmd = [str(GODOT), "--path", str(ROOT / "godot" / "viewer"), "--", "--glb", str(od / "scene.glb"),
           "--viewer", str(od / "viewer.json"), "--light", "sunset", "--shot", str(od / "shot"), "--extent", f"{L:g}"]
    print(" ".join(cmd), flush=True)
    return subprocess.run(["nice", "-n", "10", *cmd]).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["guard", "hybrid", "m21", "measure", "fig", "glb", "shot"])
    ap.add_argument("--town", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--model", default="m21h")
    ap.add_argument("--dpi", type=int, default=0)
    a = ap.parse_args()
    a.label = a.label or a.town
    if a.stage == "guard":
        print(guard(a.town))
        return 0
    return {"hybrid": stage_hybrid, "m21": stage_m21, "measure": stage_measure, "fig": stage_fig, "glb": stage_glb,
            "shot": stage_shot}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
