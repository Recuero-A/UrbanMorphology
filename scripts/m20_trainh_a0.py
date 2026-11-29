"""Milestone 20, D5 plan item 1 (docs/M20_LOG.md D5, 29 Nov): train-H, real data and A0 (J, δ = 0) seed 1.

Only the 26 train-H settlements (data/processed/m20/walk/train_accepted.csv) are processed; ``guard`` refuses any id
that is not in that list and in configs/m20_pool/lists/train.csv.gz, or that is in the dev / hold / study lists, the
dev-H unit list or the flat TNg-R list (boolean membership checks only). Nothing under outputs/m20/devlook/ is read.

    python scripts/m20_trainh_a0.py check          A: does each town record carry what a whole-town run needs?
                                                   -> outputs/m20/trainh/record_check.csv
    python scripts/m20_trainh_a0.py rhoc           B: rho_c per D3 slope class from the REAL unit networks only
                                                   -> outputs/m20/trainh/rho_c.json, rho_c_towns.csv, rho_c.md
    python scripts/m20_trainh_a0.py run --worker {0,1}
                                                   C: m20_devlook.a0_job, unchanged (A0 = J, delta none, the D4d round
                                                   cap), seed 1, whole-town, one town at a time (claim files; resumable)
                                                   -> data/processed/m20/trainh/look/J_delta-none/<id>/a0/s01.*
    python scripts/m20_trainh_a0.py diag           D: generated vs real M1 density per town and class
                                                   -> outputs/m20/trainh/a0_density_*.csv/json
    python scripts/m20_trainh_a0.py fig            -> outputs/m20/trainh/a0_density_vs_real.png
    python scripts/m20_trainh_a0.py snap           growth snapshots: length per window against round, the length added
                                                   after a window passed rho_c -> outputs/m20/trainh/a0_growth_snapshots.*

M1 (D3) is computed by the frozen suite itself: ``urbanmorph.metrics.hilltown.unit_metrics(g, F, access=False)``, keys
``street_km@<class>``, ``land_km2@<class>`` and ``density@<class>``. Inside it: g -> ``convention`` (resample 30 m, merge
8 m) -> ``pieces`` of <= 10 m; a piece's class is the FABDEM 32 m slope class at its midpoint, and only pieces on LAND
count (``HillField.land`` = unit pixels, dry, with FABDEM data); land km2 = ``HillField.class_land_km2``. The unit is
``m20_towns.hill_field(real)`` (the settlement polygon, or a city's D4d core). The real network is
``real['vehicular']['unit_native']`` (OSM highway in STREET_VALUES = the training classes plus links, service / track /
footway / steps / path excluded, clipped to the unit), exactly as m20_devlook.real_row; the generated network is the A0
graph cropped by ``m20_devlook.split_kinds`` (site_benchmark.crop to the city mask), exactly as m20_devlook.measure_job.

Growth snapshots (D5 plan item 1): a pass-through subclass of m20_devlook.RoundLog, installed in this process only
(``DL.RoundLog`` is replaced before a0_sampler builds its class; no file is modified), READS each particle's edge list,
node array and window counters every SNAP_EVERY rounds. It draws no random number and writes nothing to the sampler.
Its bit identity is checked on the first town against a plain a0_job run (``verify_plain``); if they differ, the
snapshot runs stop and the snapshots are dropped.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

WALK = ROOT / "data" / "processed" / "m20" / "walk"
LISTS = ROOT / "configs" / "m20_pool" / "lists"
BASE = ROOT / "data" / "processed" / "m20" / "trainh"
LOOK = BASE / "look"                                  # Layout base -> LOOK / J_delta-none / <id> / a0 / s01.*
PLAIN = BASE / "verify_plain"                         # the plain (no snapshot) run of the verification town
SNAPS = BASE / "snaps"
CLAIMS = BASE / "claims"
OUT = ROOT / "outputs" / "m20" / "trainh"
SPLIT, DELTA, SEED = "train", "none", 1
SNAP_EVERY = 200
VERIFY_TOWN = "DUC_18136"                             # a 4096 m town (the smallest train-H polygon)
CLASSES = ("0-5", "5-10", "10-20", "20-30", "30-inf")
CLASS_LABEL = {"0-5": "0–5 %", "5-10": "5–10 %", "10-20": "10–20 %", "20-30": "20–30 %", "30-inf": "> 30 %"}


# ---------------------------------------------------------------- guard (booleans only)
def train_ids() -> list:
    import pandas as pd
    return list(pd.read_csv(WALK / "train_accepted.csv").id)


def guard(ids) -> None:
    import pandas as pd
    acc = set(train_ids())
    lst = set(pd.read_csv(LISTS / "train.csv.gz", usecols=["id"]).id)
    other = set()
    for s in ("dev", "hold", "study"):
        other |= set(pd.read_csv(LISTS / f"{s}.csv.gz", usecols=["id"]).id)
    U = json.loads((ROOT / "configs" / "m20_pool" / "dev_units.json").read_text())
    other |= set(U["reference"]) | set(U["descriptive"])
    for f in ("dev_accepted.csv", "anchor_accepted.csv", "train_flat_accepted.csv"):
        other |= set(pd.read_csv(WALK / f, usecols=["id"]).id)
    bad = [i for i in ids if i not in acc or i not in lst or i in other]
    if bad or len(acc) != 26:
        raise SystemExit(f"refused: {len(bad)} id(s) not train-H or in another list; accepted list size {len(acc)}")


# ---------------------------------------------------------------- A: record check
def stage_check() -> int:
    import pandas as pd
    import m20_towns as MT
    from m20_walk import SNAPSHOT
    import site_benchmark as sb
    ids = train_ids()
    guard(ids)
    P = MT.Paths(scratch=False)
    acc = pd.read_csv(WALK / "train_accepted.csv").set_index("id")
    rows = []
    for sid in ids:
        r = {"id": sid, "kind": acc.kind[sid], "region": acc.region[sid]}
        d = P.towns / sid
        cfgf = P.sites / f"{sid}.json"
        r["config"] = cfgf.exists()
        r["real_pkl"] = (d / "real.pkl").exists()
        r["terrain_npz"] = (d / "terrain.npz").exists()
        r["city_mask"] = (d / "city_mask.npz").exists()
        r["clip_pbf"] = P.clip(sid).exists()
        if not (r["config"] and r["real_pkl"]):
            rows.append(r)
            continue
        cfg = json.loads(cfgf.read_text())
        real = MT.load_town(sid, P)
        fr = MT.town_frame({**acc.loc[sid].to_dict(), "id": sid})
        L, cx, cy, _, _ = MT.domain_geom(fr)
        r.update(cfg_split=cfg["m20"].get("split"), real_split=real["split"], scratch=real["scratch"],
                 osm_pinned=bool(real["osm"].get("pinned")) and real["osm"].get("snapshot") == SNAPSHOT,
                 osm_base_ok=str(real["osm"].get("osm_base")) >= SNAPSHOT, L=cfg["L"],
                 L_domain_geom=L, centre_ok=[cx, cy] == list(cfg["centre_utm"]) and L == cfg["L"],
                 windows=int((cfg["L"] // 512) ** 2), unit_rule=real["unit_rule"],
                 unit_km2=real["polygon"].area / 1e6)
        t32 = real["terrain32"]
        r.update(t32_fields=all(k in t32 for k in ("elev", "slope_pct", "water", "water_kind", "unit", "land")),
                 unit_cells=int(t32["unit"].sum()), land_km2=float(t32["land"].sum() * 32 ** 2 / 1e6),
                 unit_native=len(real["vehicular"]["unit_native"].edges) > 0)
        n = int(cfg["L"] / sb.RES + 2 * sb.MARGIN / sb.RES)
        if r["terrain_npz"]:
            z = np.load(d / "terrain.npz")
            r["terrain_shape_ok"] = all(z[k].shape == (n, n) for k in ("elev", "valid", "water"))
            r["glo30_valid_share"] = float(z["valid"].mean())
        if r["city_mask"]:
            m = np.load(d / "city_mask.npz")["mask"]
            r["mask_shape_ok"] = m.shape == (n, n)
            r["mask_km2"] = float(m.sum() * sb.RES ** 2 / 1e6)
        need = ("config", "real_pkl", "terrain_npz", "city_mask", "clip_pbf", "osm_pinned", "osm_base_ok", "centre_ok",
                "t32_fields", "unit_native", "terrain_shape_ok", "mask_shape_ok")
        r["ok"] = all(bool(r.get(k)) for k in need) and r["cfg_split"] == "train" and r["real_split"] == "train" \
            and not r["scratch"]
        rows.append(r)
        print(sid, "ok" if r["ok"] else "PROBLEM", r["L"], r["unit_rule"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "record_check.csv", index=False)
    print(D.to_string())
    return 0


# ---------------------------------------------------------------- B: rho_c from the real unit networks
def real_m1(sid: str) -> dict:
    """hilltown.unit_metrics on the town's real unit network (access off), cached; M1 and unit keys kept."""
    f = BASE / "real_m1" / f"{sid}.json"
    if f.exists():
        return json.loads(f.read_text())
    import m20_towns as MT
    from urbanmorph.metrics import hilltown as H
    P = MT.Paths(scratch=False)
    real = MT.load_town(sid, P)
    F = MT.hill_field(real)
    t0 = time.time()
    m = H.unit_metrics(real["vehicular"]["unit_native"], F, access=False)
    keep = {k: float(v) for k, v in m.items() if k.split("@")[0] in ("density", "street_km", "land_km2", "coverage")}
    rec = {"town": sid, "seconds": time.time() - t0, "m": keep}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec, indent=1))
    return rec


def pooled(rows: list, key_km="street_km", key_land="land_km2") -> dict:
    out = {}
    for c in CLASSES:
        km = sum(r["m"][f"{key_km}@{c}"] for r in rows)
        la = sum(r["m"][f"{key_land}@{c}"] for r in rows)
        out[c] = {"km": km, "land_km2": la, "km_per_km2": km / la if la > 0 else None,
                  "towns_with_land": sum(r["m"][f"{key_land}@{c}"] > 0 for r in rows),
                  "towns_cell_defined": sum(r["m"][f"{key_land}@{c}"] >= 0.05 for r in rows)}
    return out


def spread(vals) -> dict:
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    return {"n": int(len(v)), "median": float(md), "q25": float(q1), "q75": float(q3), "min": float(v.min()),
            "max": float(v.max())}


def stage_rhoc() -> int:
    import pandas as pd
    ids = train_ids()
    guard(ids)
    rows = []
    for sid in ids:
        r = real_m1(sid)
        rows.append(r)
        print(sid, f"{r['seconds']:.0f} s", {c: round(r['m'][f'density@{c}'], 2) for c in CLASSES}, flush=True)
    pc = pooled(rows)
    per = []
    for r in rows:
        row = {"town": r["town"]}
        for c in CLASSES:
            row[f"km@{c}"] = r["m"][f"street_km@{c}"]
            row[f"land_km2@{c}"] = r["m"][f"land_km2@{c}"]
            la = r["m"][f"land_km2@{c}"]
            row[f"density@{c}"] = r["m"][f"street_km@{c}"] / la if la >= 0.05 else np.nan   # D3 cell: >= 0.05 km2
        per.append(row)
    D = pd.DataFrame(per)
    desc = {c: spread(D[f"density@{c}"]) for c in CLASSES}
    res = {"definition": "rho_c = sum over the 26 train-H units of real vehicular street km on class-c land / sum of "
                         "class-c land km2 (D5 ruling 3). Per town: urbanmorph.metrics.hilltown.unit_metrics("
                         "real['vehicular']['unit_native'], m20_towns.hill_field(real), access=False): street_km@c (the "
                         "convention graph, 30 m / 8 m, cut into <= 10 m pieces, class = FABDEM 32 m slope class at the "
                         "piece midpoint, pieces on land only) and land_km2@c (HillField.class_land_km2: unit pixels, dry, "
                         "FABDEM valid). Vehicular = OSM highway in STREET_VALUES (training classes + links; service, "
                         "track, steps, footway, path excluded), clipped to the unit (polygon, or a city's D4d core).",
           "classes": list(CLASSES), "towns": ids, "rho_c": pc,
           "per_town_density_spread": {"note": "towns with >= 0.05 km2 of class land (the D3 cell rule)", **desc}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rho_c.json").write_text(json.dumps(res, indent=1))
    D.to_csv(OUT / "rho_c_towns.csv", index=False)
    md = ["# rho_c, train-H real data only (D5 ruling 3; plan item 1)", "",
          "rho_c = pooled real vehicular street km on class-c land / pooled class-c land km2 over the 26 train-H units "
          "(FABDEM 32 m D3 classes; `hilltown.unit_metrics(real unit_native, hill_field(real), access=False)`, keys "
          "`street_km@c`, `land_km2@c`).", "",
          "| Class | km | land km2 | rho_c km/km2 | towns (>= 0.05 km2) | per-town median [IQR] |", "|---|---|---|---|---|---|"]
    for c in CLASSES:
        p, s = pc[c], desc[c]
        md.append(f"| {CLASS_LABEL[c]} | {p['km']:.1f} | {p['land_km2']:.2f} | {p['km_per_km2']:.2f} | "
                  f"{p['towns_cell_defined']} | {s.get('median', float('nan')):.2f} [{s.get('q25', float('nan')):.2f}–"
                  f"{s.get('q75', float('nan')):.2f}] |")
    (OUT / "rho_c.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ---------------------------------------------------------------- C: the A0 runs
SNAP_REC: list = []


def install_snapshots(DL, L: float):
    """Replace DL.RoundLog (this process only) by a read-only snapshot subclass."""
    n = int(L // 512)
    base = DL.RoundLog

    class SnapRoundLog(base):
        _cur, _t_start = None, None

        def _tick(self):
            prev = self._cur
            super()._tick()
            self._cur = {}
            if self._t_start is None:
                self._t_start = time.time()
            if prev and self._rounds % SNAP_EVERY == 0:
                SNAP_REC.append(snapshot(self._rounds, time.time() - self._t_start, list(prev.values()), n))

        def do_starts(self, need, gen, rng):
            r = super().do_starts(need, gen, rng)
            for _, _, s in need:
                self._cur[id(s)] = s
            return r

        def pop(self, s, gen, conf):
            r = super().pop(s, gen, conf)
            self._cur[id(s)] = s
            return r

    DL.RoundLog = SnapRoundLog
    return base


def snapshot(rnd: int, sec: float, states: list, n: int) -> dict:
    """Per particle: metres of live edge per 512 m window (edge midpoint), windows started / done, nodes. Reads only."""
    out = {"round": rnd, "seconds": sec, "len_m": [], "started": [], "done": [], "nodes": []}
    for s in states:
        E = np.array(s.edges, dtype=np.int64).reshape(-1, 3)
        E = E[E[:, 0] >= 0]
        if len(E):
            A, B = s.nodes[E[:, 0]], s.nodes[E[:, 1]]
            ln = np.hypot(*(B - A).T)
            M = (A + B) / 2
            c = np.clip((M[:, 0] // 512).astype(int), 0, n - 1)
            r = np.clip((M[:, 1] // 512).astype(int), 0, n - 1)
            w = np.bincount(r * n + c, weights=ln, minlength=n * n)
        else:
            w = np.zeros(n * n)
        out["len_m"].append(w.astype(np.float32))
        out["started"].append(np.asarray(s.win_ncomp) > 0)
        out["done"].append(np.asarray(s.win_done, bool).copy())
        out["nodes"].append(int(s.n))
    return out


def save_snaps(sid: str, tag: str):
    SNAPS.mkdir(parents=True, exist_ok=True)
    f = SNAPS / f"{sid}_s{SEED:02d}{tag}.npz"
    if not SNAP_REC:
        return
    np.savez_compressed(f, round=np.array([x["round"] for x in SNAP_REC]),
                        seconds=np.array([x["seconds"] for x in SNAP_REC]),
                        len_m_mean=np.array([np.stack(x["len_m"]).mean(0) for x in SNAP_REC]),
                        len_m_max=np.array([np.stack(x["len_m"]).max(0) for x in SNAP_REC]),
                        started_any=np.array([np.stack(x["started"]).any(0) for x in SNAP_REC]),
                        started_mean=np.array([np.stack(x["started"]).sum(1).mean() for x in SNAP_REC]),
                        done_all=np.array([np.stack(x["done"]).all(0) for x in SNAP_REC]),
                        nodes_mean=np.array([np.mean(x["nodes"]) for x in SNAP_REC]),
                        particles=np.array([len(x["len_m"]) for x in SNAP_REC]))


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def claim(sid: str) -> bool:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    f = CLAIMS / sid
    if f.exists():
        try:
            pid = int(f.read_text().strip() or 0)
        except ValueError:
            pid = 0
        if pid and pid_alive(pid):
            return False
        f.unlink()
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def run_order() -> list:
    """4096 m towns first (the D5 planning case), then the 8192 m towns; each group in list order."""
    ids = train_ids()
    L = {i: json.loads((ROOT / "configs" / "sites" / "m20" / f"{i}.json").read_text())["L"] for i in ids}
    first = [VERIFY_TOWN] + [i for i in ids if L[i] <= 4096 and i != VERIFY_TOWN]
    return first + [i for i in ids if L[i] > 4096]


def one_run(DL, sid: str, base: Path, snaps: bool) -> dict:
    lay = DL.Layout(SPLIT, DELTA, base)
    done = lay.a0(sid, SEED)[0]
    if done.exists():
        return {"town": sid, "cached": True}
    SNAP_REC.clear()
    orig = None
    if snaps:
        L = json.loads((ROOT / "configs" / "sites" / "m20" / f"{sid}.json").read_text())["L"]
        orig = install_snapshots(DL, L)
    t0 = time.time()
    try:
        r = DL.a0_job((SPLIT, sid, SEED, DELTA, base, False))
    finally:
        if orig is not None:
            DL.RoundLog = orig
    r = {**r, "wall_s": round(time.time() - t0, 1), "snapshots": snaps, "base": str(base.relative_to(ROOT))}
    if snaps:
        save_snaps(sid, "")
    with open(BASE / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(DL.scrub(r), default=DL._default) + "\n")
    return r


def verify_state() -> dict | None:
    f = BASE / "verify.json"
    return json.loads(f.read_text()) if f.exists() else None


def do_verify(DL) -> dict:
    a = DL.get_jgz(DL.Layout(SPLIT, DELTA, LOOK).a0(VERIFY_TOWN, SEED)[0])
    b = DL.get_jgz(DL.Layout(SPLIT, DELTA, PLAIN).a0(VERIFY_TOWN, SEED)[0])
    keys = ("graph_sha256", "rounds_used", "forward_passes", "windows_started", "windows_started_ids", "windows_ended",
            "starts", "nodes", "edges", "chosen_particle", "km_domain", "km_limits", "round_cap_hit", "mech", "stats")
    eq = {k: a[k] == b[k] for k in keys}
    eq["graph"] = a["graph"] == b["graph"]
    sa = DL.get_pkl(DL.Layout(SPLIT, DELTA, LOOK).a0(VERIFY_TOWN, SEED)[1])["graph_sha256"]
    sb_ = DL.get_pkl(DL.Layout(SPLIT, DELTA, PLAIN).a0(VERIFY_TOWN, SEED)[1])["graph_sha256"]
    eq["state_graph_sha256"] = sa == sb_
    res = {"town": VERIFY_TOWN, "identical": all(eq.values()), "fields": eq, "sha_with": a["graph_sha256"],
           "sha_plain": b["graph_sha256"], "seconds_with": a["seconds"], "seconds_plain": b["seconds"]}
    (BASE / "verify.json").write_text(json.dumps(res, indent=1))
    return res


def stage_run(worker: int) -> int:
    ids = train_ids()
    guard(ids)
    try:
        os.nice(0)                                    # started under nice -n 10 by the operator
    except OSError:
        pass
    import m20_devlook as DL
    print(f"worker {worker} pid {os.getpid()} nice {os.nice(0)}", flush=True)
    order = run_order()
    lay = DL.Layout(SPLIT, DELTA, LOOK)
    # the verification pair: worker 0 = with snapshots (the kept run), worker 1 = plain
    if verify_state() is None:
        if worker == 0:
            print(json.dumps(one_run(DL, VERIFY_TOWN, LOOK, True), default=DL._default), flush=True)
        else:
            print(json.dumps(one_run(DL, VERIFY_TOWN, PLAIN, False), default=DL._default), flush=True)
        while not (DL.Layout(SPLIT, DELTA, LOOK).a0(VERIFY_TOWN, SEED)[0].exists()
                   and DL.Layout(SPLIT, DELTA, PLAIN).a0(VERIFY_TOWN, SEED)[0].exists()):
            time.sleep(30)
        if worker == 1 and verify_state() is None:
            print("verify:", json.dumps(do_verify(DL)), flush=True)
        while verify_state() is None:
            time.sleep(10)
    v = verify_state()
    snaps = bool(v["identical"])
    if not snaps:
        print("snapshot hook NOT output-identical: remaining runs are plain, snapshots dropped", flush=True)
    for sid in order:
        if lay.a0(sid, SEED)[0].exists():
            continue
        if (BASE / "STOP").exists():
            print("STOP file: exit", flush=True)
            return 0
        if not claim(sid):
            continue
        try:
            print(f"start {sid} {time.strftime('%H:%M:%S')}", flush=True)
            print(json.dumps(one_run(DL, sid, LOOK, snaps), default=DL._default), flush=True)
        except Exception as e:                        # reported, never dropped silently
            with open(BASE / "failures.jsonl", "a") as fh:
                fh.write(json.dumps({"town": sid, "error": repr(e)}) + "\n")
            print(f"FAILED {sid}: {e!r}", flush=True)
        finally:
            (CLAIMS / sid).unlink(missing_ok=True)
    return 0


# ---------------------------------------------------------------- D: diagnostic
def gen_m1(DL, sid: str) -> dict:
    """Generated A0 (cropped as measure_job) and real, on the unit and on the whole domain land (M1 keys only)."""
    f = BASE / "gen_m1" / f"{sid}.json"
    if f.exists():
        return json.loads(f.read_text())
    import m20_towns as MT
    from urbanmorph.metrics import hilltown as H
    from urbanmorph.experiments.graph_io import graph_from_json as json_to_graph
    P = MT.Paths(scratch=False)
    site = MT.TownSite(sid, P)
    mask = np.load(P.towns / sid / "city_mask.npz")["mask"]
    real = MT.load_town(sid, P)
    F = MT.hill_field(real)
    lay = DL.Layout(SPLIT, DELTA, LOOK)
    a0 = DL.get_jgz(lay.a0(sid, SEED)[0])
    st = DL.get_pkl(lay.a0(sid, SEED)[1])["state"]
    veh, _, _ = DL.split_kinds(a0["graph"], site, mask)
    keep = lambda m: {k: float(v) for k, v in m.items() if k.split("@")[0] in ("density", "street_km", "land_km2")}
    m_unit = keep(H.unit_metrics(veh, F, access=False))
    # the whole domain: land = every dry 32 m cell with FABDEM inside the L box (descriptive)
    t32 = real["terrain32"]
    S = MT.terrain_of(t32)
    Hh, W = t32["shape"]
    X, Y = np.meshgrid(t32["x0"] + (np.arange(W) + 0.5) * 32, t32["y1"] - (np.arange(Hh) + 0.5) * 32)
    dom = (X >= 0) & (X <= site.L) & (Y >= 0) & (Y <= site.L)
    Fd = H.HillField(S, dom & ~t32["water"] & np.isfinite(t32["slope_pct"]), T=S, unit=dom, uid=sid + "_domain")
    g_gen = json_to_graph(a0["graph"])
    m_gdom = keep(H.unit_metrics(g_gen, Fd, access=False))
    m_rdom = keep(H.unit_metrics(real["vehicular"]["native"], Fd, access=False))
    km = lambda g: float(np.hypot(*(g.nodes[g.edges[:, 0]] - g.nodes[g.edges[:, 1]]).T).sum() / 1000) if len(g.edges) else 0.0
    nc, dn = np.asarray(st.win_ncomp), np.asarray(st.win_done, bool)
    cov = DL.a0_coverage(np.flatnonzero(nc > 0), site.L, F, veh)
    rec = {"town": sid, "L": site.L, "windows": int(len(nc)), "windows_started": int((nc > 0).sum()),
           "windows_declined": int(((nc == 0) & dn).sum()), "windows_unreached": int(((nc == 0) & ~dn).sum()),
           "rounds_used": a0["rounds_used"], "max_rounds": a0["max_rounds"], "round_cap_hit": a0["round_cap_hit"],
           "node_budget_hit": a0["node_budget_hit"], "seconds": a0["seconds"], "cpu_s": a0["cpu_s"],
           "maxrss_mb": a0["maxrss_mb"], "forward_passes": a0["forward_passes"],
           "km_domain": a0["km_domain"], "km_limits": a0["km_limits"], "km_unit_cropped": km(veh),
           "real_km_domain_native": km(real["vehicular"]["native"]), "real_km_unit_native": km(real["vehicular"]["unit_native"]),
           "unit_land_share_in_started_windows": cov["unit_land_share_in_started_windows"],
           "gen_unit": m_unit, "gen_domain": m_gdom, "real_domain": m_rdom}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec, indent=1))
    return rec


def stage_diag() -> int:
    import pandas as pd
    import m20_devlook as DL
    ids = train_ids()
    guard(ids)
    lay = DL.Layout(SPLIT, DELTA, LOOK)
    done = [i for i in ids if lay.a0(i, SEED)[0].exists()]
    rows, G, R, GD, RD = [], [], [], [], []
    for sid in done:
        t0 = time.time()
        g = gen_m1(DL, sid)
        r = real_m1(sid)
        G.append({"m": g["gen_unit"]})
        R.append(r)
        GD.append({"m": g["gen_domain"]})
        RD.append({"m": g["real_domain"]})
        row = {k: g[k] for k in ("town", "L", "windows", "windows_started", "windows_declined", "windows_unreached",
                                 "rounds_used", "max_rounds", "round_cap_hit", "node_budget_hit", "seconds", "maxrss_mb",
                                 "km_domain", "real_km_domain_native", "km_unit_cropped", "real_km_unit_native",
                                 "unit_land_share_in_started_windows")}
        row["ratio_km_domain"] = g["km_domain"] / g["real_km_domain_native"] if g["real_km_domain_native"] else np.nan
        row["ratio_km_unit"] = g["km_unit_cropped"] / g["real_km_unit_native"] if g["real_km_unit_native"] else np.nan
        for c in CLASSES:
            la = r["m"][f"land_km2@{c}"]
            gd, rd = g["gen_unit"][f"street_km@{c}"], r["m"][f"street_km@{c}"]
            row[f"land_km2@{c}"] = la
            row[f"gen_density@{c}"] = gd / la if la >= 0.05 else np.nan
            row[f"real_density@{c}"] = rd / la if la >= 0.05 else np.nan
            row[f"ratio@{c}"] = gd / rd if la >= 0.05 and rd > 0 else np.nan
        rows.append(row)
        print(sid, f"{time.time() - t0:.0f} s", flush=True)
    D = pd.DataFrame(rows)
    pu_g, pu_r, pd_g, pd_r = pooled(G), pooled(R), pooled(GD), pooled(RD)
    pc = {c: {"land_km2_unit": pu_r[c]["land_km2"], "real_km_unit": pu_r[c]["km"], "gen_km_unit": pu_g[c]["km"],
              "real_density_unit": pu_r[c]["km_per_km2"], "gen_density_unit": pu_g[c]["km_per_km2"],
              "ratio_unit": pu_g[c]["km"] / pu_r[c]["km"] if pu_r[c]["km"] else None,
              "land_km2_domain": pd_r[c]["land_km2"], "real_km_domain": pd_r[c]["km"], "gen_km_domain": pd_g[c]["km"],
              "real_density_domain": pd_r[c]["km_per_km2"], "gen_density_domain": pd_g[c]["km_per_km2"],
              "ratio_domain": pd_g[c]["km"] / pd_r[c]["km"] if pd_r[c]["km"] else None,
              "town_ratio_unit": spread(D[f"ratio@{c}"]), "town_gen_density_unit": spread(D[f"gen_density@{c}"]),
              "town_real_density_unit": spread(D[f"real_density@{c}"])} for c in CLASSES}
    for c in CLASSES:                                 # D14's statistic, descriptive (no kappa here)
        mg, mr = pc[c]["town_gen_density_unit"].get("median"), pc[c]["town_real_density_unit"].get("median")
        pc[c]["abs_log_median_ratio"] = abs(np.log(mg / mr)) if mg and mr else None
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "a0_density_towns.csv", index=False)
    summ = {"towns_done": done, "n": len(done), "pooled_per_class": pc,
            "totals": {"gen_km_domain": float(D.km_domain.sum()), "real_km_domain": float(D.real_km_domain_native.sum()),
                       "gen_km_unit": float(D.km_unit_cropped.sum()), "real_km_unit": float(D.real_km_unit_native.sum()),
                       "cap_hit": int(D.round_cap_hit.sum()), "windows_started_median": float(D.windows_started.median())},
           "note": "unit: M1 on the unit (gen = A0 cropped by m20_devlook.split_kinds; real = unit_native); domain: M1 "
                   "with land = every dry FABDEM cell of the L box (gen = the whole A0 graph, real = the whole native "
                   "OSM vehicular network of the domain). Descriptive (train-H; D5 plan item 1)."}
    (OUT / "a0_density_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(D[["town", "L", "windows_started", "windows_declined", "windows_unreached", "rounds_used", "round_cap_hit",
             "seconds", "km_domain", "real_km_domain_native", "ratio_km_domain", "km_unit_cropped",
             "real_km_unit_native", "ratio_km_unit"]].round(2).to_string())
    print(json.dumps({c: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in pc[c].items()
                          if not k.startswith("town_")} for c in CLASSES}, indent=1))
    return 0


def stage_fig() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import textwrap
    import pandas as pd
    import matplotlib.pyplot as plt
    D = pd.read_csv(OUT / "a0_density_towns.csv")
    S = json.loads((OUT / "a0_density_summary.json").read_text())
    pc = S["pooled_per_class"]
    C_REAL, C_GEN = "#c0392b", "#1f4e9c"
    fig, axs = plt.subplots(1, 2, figsize=(17, 7.8))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.27, wspace=0.2)
    # panel 1: per-town generated vs real unit density, by class (log-log)
    ax = axs[0]
    mk = dict(zip(CLASSES, ("o", "s", "^", "D", "v")))
    cols = dict(zip(CLASSES, ("#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b")))
    lo, hi = 0.3, 300
    for c in CLASSES:
        x, y = D[f"real_density@{c}"], D[f"gen_density@{c}"]
        ok = (x > 0) & (y > 0)
        ax.scatter(x[ok], y[ok], s=34, marker=mk[c], color=cols[c], edgecolor="k", lw=0.4,
                   label=f"{CLASS_LABEL[c]} (n = {int(ok.sum())})", zorder=3)
        z = (x > 0) & (y <= 0)
        if z.any():
            ax.scatter(x[z], np.full(z.sum(), lo * 1.15), s=34, marker=mk[c], facecolor="none", edgecolor=cols[c], zorder=3)
    t = np.array([lo, hi])
    for k, ls in ((1, "-"), (2, "--"), (3, ":")):
        ax.plot(t, k * t, color="#555", lw=1.0 if k == 1 else 0.8, ls=ls, zorder=1)
        xl = 0.45 if k > 1 else 120.0
        ax.text(xl, k * xl * 1.15, f"{k}×", color="#555", fontsize=10, rotation=45, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("real vehicular density in the unit, km/km² of class land")
    ax.set_ylabel("generated A0 (J, δ = 0) density in the unit, km/km²")
    ax.set_title("Per town and slope class (cells with ≥ 0.05 km² of land)", loc="left", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9.5, frameon=False, title="FABDEM 32 m slope class", title_fontsize=9.5)
    ax.grid(alpha=0.25, which="both")
    # panel 2: pooled per class, unit and domain
    ax = axs[1]
    xi = np.arange(len(CLASSES))
    w = 0.2
    bars = [("real, unit", "real_density_unit", C_REAL, 1.0, None), ("A0, unit", "gen_density_unit", C_GEN, 1.0, None),
            ("real, domain", "real_density_domain", C_REAL, 0.45, "//"), ("A0, domain", "gen_density_domain", C_GEN, 0.45, "//")]
    for k, (lab, key, col, a, hatch) in enumerate(bars):
        v = [pc[c][key] or 0 for c in CLASSES]
        ax.bar(xi + (k - 1.5) * w, v, w, color=col, alpha=a, hatch=hatch, edgecolor=col, label=lab)
    for j, c in enumerate(CLASSES):
        ax.text(xi[j] - 0.5 * w, (pc[c]["gen_density_unit"] or 0) * 1.03, f"{pc[c]['ratio_unit']:.1f}×", ha="center",
                va="bottom", fontsize=9.5, color=C_GEN, fontweight="bold")
        ax.text(xi[j] + 1.5 * w, (pc[c]["gen_density_domain"] or 0) * 1.03, f"{pc[c]['ratio_domain']:.1f}×", ha="center",
                va="bottom", fontsize=9.5, color=C_GEN)
    ax.set_xticks(xi)
    ax.set_xticklabels([CLASS_LABEL[c] for c in CLASSES])
    ax.set_ylabel("pooled km / pooled km² of class land")
    ax.set_ylim(0, max(max(pc[c]["gen_density_unit"] or 0, pc[c]["gen_density_domain"] or 0) for c in CLASSES) * 1.15)
    ax.set_title(f"Pooled over the {S['n']} train-H towns (labels: A0 ÷ real)", loc="left", fontsize=12.5,
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    T = S["totals"]
    fig.suptitle(f"Train-H: A0 (J, δ = 0), seed 1, whole-town, against the real streets ({S['n']} towns; D5 plan item 1)",
                 x=0.012, ha="left", fontsize=15.5, fontweight="bold", y=0.985)
    fig.text(0.012, 0.88, f"Domain: {T['gen_km_domain']:.0f} km generated against {T['real_km_domain']:.0f} km real "
             f"({T['gen_km_domain'] / T['real_km_domain']:.1f}×).  Unit: {T['gen_km_unit']:.0f} against "
             f"{T['real_km_unit']:.0f} km ({T['gen_km_unit'] / T['real_km_unit']:.1f}×).  Round cap hit in "
             f"{T['cap_hit']} of {S['n']} runs; median windows started {T['windows_started_median']:.0f} of 64.\n"
             f"Not run: the {26 - S['n']} train-H towns on 8192 m domains (compute).",
             fontsize=11.5, color="#333")
    paras = ["MEASURE.  M1 density by the frozen D3 code (urbanmorph.metrics.hilltown.unit_metrics, access off): street "
             "km of the convention graph (30 m / 8 m) on class land, class = FABDEM 32 m slope class at each <= 10 m "
             "piece; land = unit, dry, FABDEM valid. Unit = settlement polygon or a city's D4d core; real = OSM vehicular "
             "training classes + links (service, track, footway, steps, path excluded), pinned 27 Nov 2026; generated = "
             "A0 cropped to the city mask exactly as m20_devlook.measure_job. Domain bars: the same code with land = "
             "every dry cell of the whole L box, the whole generated graph and the whole real vehicular network.",
             "GENERATOR.  m20_devlook.a0_job unchanged: the frozen joint J on TNg_s0, NA-SMC, no terrain delta, D4d "
             "round cap (24,000 rounds on 4096 m domains), seed 1. Descriptive only (train-H is not sealed; nothing here "
             "is fitted)."]
    fig.text(0.012, 0.19, "\n".join(textwrap.fill(p, 215) for p in paras), fontsize=9.8, va="top", ha="left",
             color="#222", linespacing=1.45)
    f = OUT / "a0_density_vs_real.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    print(f)
    return 0


# ---------------------------------------------------------------- D (G's mechanism): the growth snapshots
def stage_snap() -> int:
    """Per town, from the read-only snapshots (particle mean of metres per 512 m window, every SNAP_EVERY rounds):
    the round at which each window's generated length per km2 of its land first exceeds rho_w (the window's land-
    weighted rho_c over the D3 classes, domain land = dry FABDEM cells), and the share of the final length that was
    added in windows after they had passed rho_w. Lengths are the sampler's raw edges (not the M1 convention)."""
    import pandas as pd
    import m20_towns as MT
    ids = train_ids()
    guard(ids)
    rho = json.loads((OUT / "rho_c.json").read_text())["rho_c"]
    rc = np.array([rho[c]["km_per_km2"] for c in CLASSES])
    P = MT.Paths(scratch=False)
    rows = []
    for sid in ids:
        f = SNAPS / f"{sid}_s{SEED:02d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        real = MT.load_town(sid, P)
        t32, L = real["terrain32"], float(real["L"])
        n = int(L // 512)
        Hh, W = t32["shape"]
        X, Y = np.meshgrid(t32["x0"] + (np.arange(W) + 0.5) * 32, t32["y1"] - (np.arange(Hh) + 0.5) * 32)
        land = (X >= 0) & (X < L) & (Y >= 0) & (Y < L) & ~t32["water"] & np.isfinite(t32["slope_pct"])
        cls = np.digitize(np.nan_to_num(t32["slope_pct"]), (5, 10, 20, 30))
        wi = (np.clip((Y // 512).astype(int), 0, n - 1) * n + np.clip((X // 512).astype(int), 0, n - 1))
        lw = np.stack([np.bincount(wi[land & (cls == q)], minlength=n * n) for q in range(5)], 1) * 32 ** 2 / 1e6
        lk = lw.sum(1)
        rho_w = np.where(lk > 0, (lw * rc).sum(1) / np.maximum(lk, 1e-12), np.inf)
        Lm = z["len_m_mean"]                                   # (snapshots, windows) metres
        R = z["round"]
        dens = Lm / 1000 / np.maximum(lk, 1e-12)
        over = (dens > rho_w) & (lk >= 0.05)
        first = np.where(over.any(0), over.argmax(0), -1)
        final = Lm[-1]
        at_pass = np.where(first >= 0, Lm[np.maximum(first, 0), np.arange(n * n)], np.nan)
        added_after = float(np.nansum(np.where(first >= 0, final - at_pass, 0.0)))
        st = z["started_any"]
        started_by = {k: int(st[min(np.searchsorted(R, k), len(R) - 1)].sum()) if R[-1] >= k else int(st[-1].sum())
                      for k in (2000, 6000, 12000, 24000)}
        ok = lk >= 0.05
        a0 = json.loads(gzip.decompress((LOOK / f"J_delta-{DELTA}" / sid / "a0" / f"s{SEED:02d}.json.gz").read_bytes()))
        rows.append({"town": sid, "L": L, "snapshots": len(R), "last_round": int(R[-1]),
                     "final_km_raw": float(final.sum() / 1000), "chosen_km_domain": a0["km_domain"],
                     "particles_active_last": int(z["particles"][-1]),
                     "snap_tracks_chosen": bool(abs(final.sum() / 1000 - a0["km_domain"]) <= 0.05 * a0["km_domain"]),
                     "windows_land": int(ok.sum()), "windows_passed_rho": int((first >= 0).sum()),
                     "median_round_passed": float(np.median(R[first[first >= 0]])) if (first >= 0).any() else np.nan,
                     "share_km_added_after_window_passed_rho": added_after / max(float(final.sum()), 1e-9),
                     "final_window_density_over_rho_median": float(np.median(dens[-1][ok] / rho_w[ok])) if ok.any() else np.nan,
                     **{f"windows_started_by_{k}": v for k, v in started_by.items()}})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "a0_growth_snapshots.csv", index=False)
    tot = {"towns": len(D), "pooled_share_km_added_after_window_passed_rho":
           float((D.share_km_added_after_window_passed_rho * D.final_km_raw).sum() / D.final_km_raw.sum()) if len(D) else None,
           "median_share": float(D.share_km_added_after_window_passed_rho.median()) if len(D) else None,
           "median_final_window_density_over_rho": float(D.final_window_density_over_rho_median.median()) if len(D) else None}
    m = D.snap_tracks_chosen
    tot["towns_where_snapshot_tracks_chosen_particle"] = int(m.sum())
    tot["pooled_share_tracking_towns_only"] = float((D.share_km_added_after_window_passed_rho * D.final_km_raw)[m].sum()
                                                    / D.final_km_raw[m].sum()) if m.any() else None
    tot["note"] = ("snapshots average the particles active at each round (done particles drop out), so late rounds "
                   "follow the still-growing particles; snap_tracks_chosen marks towns whose last snapshot is within 5 % "
                   "of the returned graph's km")
    (OUT / "a0_growth_snapshots.json").write_text(json.dumps(tot, indent=1))
    pd.set_option("display.width", 250)
    print(D.round(3).to_string())
    print(json.dumps(tot, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["guard", "check", "rhoc", "run", "diag", "fig", "snap"])
    ap.add_argument("--worker", type=int, choices=[0, 1], default=0)
    a = ap.parse_args()
    if a.stage == "guard":
        guard(train_ids())
        print("guard: all 26 ids are train-H and in no dev / hold / study / flat list")
        return 0
    if a.stage == "run":
        return stage_run(a.worker)
    return {"check": stage_check, "rhoc": stage_rhoc, "diag": stage_diag, "fig": stage_fig, "snap": stage_snap}[a.stage]()


if __name__ == "__main__":
    sys.exit(main())
