"""Milestone 20, D5 plan item 5 (docs/M20_LOG.md D5 rulings 3 and 8, F9): fit kappa, the one parameter of H3, on the
26 train-H towns, and H3 acceptance a(iii).

Only the 26 train-H towns (data/processed/m20/walk/train_accepted.csv) are processed; ``guard`` refuses any other id
(boolean membership only). Nothing under outputs/m20/devlook/ is read. Writes only under data/processed/m20/h3/fit/,
data/processed/m20/h3/a3/ and outputs/m20/h3/. The ungated train-H runs of plan item 1
(data/processed/m20/trainh/look/, scripts/m20_trainh_a0.py) are read only.

    python scripts/m20_h3_fit.py rho                 the real train-H rho_c (outputs/m20/trainh/rho_c.json) in the gate's
                                                     format -> data/processed/m20/h3/rho_c_trainh.json
    python scripts/m20_h3_fit.py run --worker W [--kappas 1.0,1.25,1.6,2.0]
                                                     A0 + H3 (m20_devlook.a0_job with the gate: kappa, rho_c, field t32;
                                                     J, delta none, seed 1, whole-town, the D4d round cap), one job at a
                                                     time over a town-major list (claim files; resumable); then the M1
                                                     density of the result -> fit/k<kappa>/...
    python scripts/m20_h3_fit.py a3 --town T         acceptance a(iii): kappa = inf (shadow: every gate quantity computed,
                                                     never gated) through the gate path, against the stored ungated run
    python scripts/m20_h3_fit.py ref                 M1 of the finished ungated plan-item-1 runs (kappa = inf reference,
                                                     descriptive only) -> fit/kinf/m1/
    python scripts/m20_h3_fit.py fit                 the D14 statistic per kappa; selection (ruling 3)
                                                     -> outputs/m20/h3/kappa_fit.{json,md}, kappa_fit_towns.csv

M1 (D3), exactly as rho_c (scripts/m20_trainh_a0.py real_m1): ``hilltown.unit_metrics(g, m20_towns.hill_field(real),
access=False)``, keys ``street_km@c`` and ``land_km2@c``. The real g is ``real['vehicular']['unit_native']``: the
vehicular pieces clipped to the unit polygon by ``m20_towns.clip_pieces`` and rebuilt by ``m20_towns.native_graph``. The
generated g is built the same way: every vehicular edge of the A0 graph is a piece (class, level 0, struct), clipped to
the same polygon (``TownSite.polygon()``, = real['polygon']) by ``clip_pieces`` and rebuilt by ``native_graph``.
Descriptive only (never selected on): the look's crop (``m20_devlook.split_kinds``, the city mask), keys ``look_*``.

Statistic (ruling 3, D14): S(kappa) = mean over the 5 classes of |log(median over towns of generated density /
median over towns of real density)|, a town entering class c only if its unit has >= 0.05 km2 of class-c land (the D3
cell rule, as rho_c.md). Select the lowest S; ties within 0.02 of the lowest go to the smaller kappa.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

WALK = ROOT / "data" / "processed" / "m20" / "walk"
H3 = ROOT / "data" / "processed" / "m20" / "h3"
FIT = H3 / "fit"
A3 = H3 / "a3"
CLAIMS = FIT / "claims"
RHO_IN = ROOT / "outputs" / "m20" / "trainh" / "rho_c.json"
RHO = H3 / "rho_c_trainh.json"
UNGATED = ROOT / "data" / "processed" / "m20" / "trainh" / "look"        # read only (plan item 1)
UNGATED_RUNS = ROOT / "data" / "processed" / "m20" / "trainh" / "runs.jsonl"
REAL_M1 = ROOT / "data" / "processed" / "m20" / "trainh" / "real_m1"      # read only
OUT = ROOT / "outputs" / "m20" / "h3"
SPLIT, DELTA, SEED = "train", "none", 1
GRID = (1.0, 1.25, 1.6, 2.0)
CLASSES = ("0-5", "5-10", "10-20", "20-30", "30-inf")
CELL_MIN_KM2 = 0.05
TIE = 0.02
D5B_EXCLUDED = ("DUC_18180", "DUC_8690", "DUC_16043", "DUC_26559")  # D5b: the 8192 m towns, compute only (rho_c keeps 26)
TIMING = ("seconds", "run_s", "setup_s", "cpu_s", "maxrss_mb")


# ---------------------------------------------------------------- guard and paths
def train_ids() -> list:
    import pandas as pd
    return list(pd.read_csv(WALK / "train_accepted.csv").id)


def guard(ids) -> None:
    acc = set(train_ids())
    bad = [i for i in ids if i not in acc]
    assert len(acc) == 26 and not bad, f"refused: {len(bad)} id(s) not in the train-H accepted list"


def _guard_out(p: Path):
    p = Path(p).resolve()
    if not any(str(p).startswith(str(b.resolve())) for b in (FIT, A3, OUT, RHO)):
        raise SystemExit(f"refused: {p} is outside {FIT}, {A3}, {OUT}")


def ktag(k: float) -> str:
    return "kinf" if not math.isfinite(k) else f"k{k:g}" if k != int(k) else f"k{k:.1f}"


def kbase(k: float) -> Path:
    return FIT / ktag(k)


def town_L(sid: str) -> float:
    return json.loads((ROOT / "configs" / "sites" / "m20" / f"{sid}.json").read_text())["L"]


def run_order() -> list:
    """4096 m towns first (list order), then the 8192 m towns."""
    ids = train_ids()
    return [i for i in ids if town_L(i) <= 4096] + [i for i in ids if town_L(i) > 4096]


def jobs(kappas) -> list:
    """Town-major: every kappa of a town before the next town (a partial result stays balanced over kappa)."""
    return [(sid, k) for sid in run_order() for k in kappas]


def _nice():
    """nice 10 in total (a process started under ``nice -n 10`` is left as it is), torch 1 thread."""
    try:
        if os.nice(0) < 10:
            os.nice(10 - os.nice(0))
    except OSError:
        pass
    import torch
    torch.set_num_threads(1)


# ---------------------------------------------------------------- rho_c in the gate's format
def stage_rho(a) -> int:
    d = json.loads(RHO_IN.read_text())
    guard(d["towns"])
    rho = {c: float(d["rho_c"][c]["km_per_km2"]) for c in CLASSES}
    out = {"_label": "rho_c, train-H real data only (D5 ruling 3): pooled real vehicular km / pooled land km2 per D3 "
                     "class over the 26 train-H units; from outputs/m20/trainh/rho_c.json (scripts/m20_trainh_a0.py rhoc)",
           "source": str(RHO_IN.relative_to(ROOT)), "rho": rho}
    _guard_out(RHO)
    RHO.parent.mkdir(parents=True, exist_ok=True)
    RHO.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


def gate_spec(k: float, shadow: bool = False) -> dict:
    if not RHO.exists():
        raise SystemExit(f"{RHO} missing: run the rho stage first")
    return {"kappa": float(k), "rho": str(RHO), "shadow": bool(shadow), "field": "t32"}


# ---------------------------------------------------------------- M1 of a generated graph (as the real one)
def gen_unit_graph(gj: dict, poly, L: float):
    """The vehicular edges of a graph json as pieces clipped to ``poly`` and rebuilt, as real['vehicular']['unit_native']."""
    import m20_towns as MT
    N = np.array(gj["nodes"], float).reshape(-1, 2)
    E = np.array(gj["edges"], int).reshape(-1, 2)
    kind = np.array(gj.get("kind", [0] * len(E)), int)
    cls, st = np.array(gj["cls"], int), np.array(gj["st"], int)
    v = kind == 0
    lines = [N[e] for e in E[v]]
    attrs = list(zip(cls[v].tolist(), [0] * int(v.sum()), st[v].tolist()))
    ul, ua = MT.clip_pieces(lines, attrs, poly)
    uc, ulv, ust = ([list(x) for x in zip(*ua)] if ua else [[], [], []])
    return MT.native_graph(ul, uc, ulv, ust, L)


def components(gj: dict) -> dict:
    """Descriptive: connected components of the whole generated graph, and the largest one's share of length."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    N = np.array(gj["nodes"], float).reshape(-1, 2)
    E = np.array(gj["edges"], int).reshape(-1, 2)
    if not len(E):
        return {"components": 0, "lcc_len_share": None}
    n, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(N), len(N))),
                                  directed=False)
    used = np.unique(E.ravel())
    L = np.hypot(*(N[E[:, 0]] - N[E[:, 1]]).T)
    w = np.bincount(lab[E[:, 0]], weights=L, minlength=n)
    return {"components": int(len(np.unique(lab[used]))), "lcc_len_share": float(w.max() / L.sum()),
            "components_ge_1km": int((w >= 1000).sum())}


def measure(sid: str, rec_f: Path, out_f: Path) -> dict:
    """M1 (street_km@c, land_km2@c, density@c) of the generated record, unit-clipped as the real network."""
    if out_f.exists():
        return json.loads(out_f.read_text())
    import m20_devlook as DL
    import m20_towns as MT
    from urbanmorph.metrics import hilltown as H
    P = MT.Paths(scratch=False)
    real = MT.load_town(sid, P)
    site = MT.TownSite(sid, P)
    F = MT.hill_field(real)
    poly = site.polygon()
    t0 = time.time()
    rec = DL.get_jgz(rec_f)
    g = gen_unit_graph(rec["graph"], poly, site.L)
    keep = lambda m: {k: float(v) for k, v in m.items() if k.split("@")[0] in ("density", "street_km", "land_km2")}
    m = keep(H.unit_metrics(g, F, access=False))
    mask = np.load(P.towns / sid / "city_mask.npz")["mask"]
    veh, _, _ = DL.split_kinds(rec["graph"], site, mask)
    ml = keep(H.unit_metrics(veh, F, access=False))
    out = {"town": sid, "record": str(rec_f.relative_to(ROOT)), "graph_sha256": rec["graph_sha256"],
           "seconds": time.time() - t0, "m": m, "look_crop_m": ml,
           "poly_equals_real_polygon": bool(poly.equals(real["polygon"])), **components(rec["graph"])}
    _guard_out(out_f)
    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- the runs
def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def claim(key: str) -> bool:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    f = CLAIMS / key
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


def one_run(DL, sid: str, k: float) -> dict:
    base = kbase(k)
    _guard_out(base)
    lay = DL.Layout(SPLIT, DELTA, base)
    fj = lay.a0(sid, SEED)[0]
    if not fj.exists():
        t0 = time.time()
        r = DL.a0_job((SPLIT, sid, SEED, DELTA, base, False, gate_spec(k)))
        wall = time.time() - t0
        h3 = json.loads(fj.with_name(fj.name.replace(".json.gz", ".h3.json")).read_text())
        rec = DL.get_jgz(fj)
        row = {**DL.scrub(r), "kappa": k, "wall_s": round(wall, 1), "windows_ended": rec["windows_ended"],
               "nodes": rec["nodes"], "edges": rec["edges"], "starts": rec["starts"],
               "gated_share": h3["gated_share_of_extension_candidates"], "gate_counts": h3["counts"]}
        with open(FIT / "runs.jsonl", "a") as fh:
            fh.write(json.dumps(row, default=DL._default) + "\n")
    m = measure(sid, fj, base / "m1" / f"{sid}.json")
    return {"town": sid, "kappa": k, "m1_s": round(m["seconds"], 1)}


def stage_run(a) -> int:
    kappas = [float(x) for x in a.kappas.split(",")]
    assert set(kappas) <= set(GRID), kappas
    ids = run_order()
    guard(ids)
    _nice()
    import m20_devlook as DL
    print(f"worker {a.worker} pid {os.getpid()} nice {os.nice(0)}", flush=True)
    for sid, k in jobs(kappas):
        base = kbase(k)
        if (base / "m1" / f"{sid}.json").exists():
            continue
        if (FIT / "STOP").exists():
            print("STOP file: exit", flush=True)
            return 0
        key = f"{sid}__{ktag(k)}"
        if not claim(key):
            continue
        try:
            print(f"start {sid} {ktag(k)} {time.strftime('%H:%M:%S')}", flush=True)
            print(json.dumps(one_run(DL, sid, k), default=DL._default), flush=True)
        except Exception as e:                        # reported, never dropped silently
            import traceback
            with open(FIT / "failures.jsonl", "a") as fh:
                fh.write(json.dumps({"town": sid, "kappa": k, "error": repr(e), "tb": traceback.format_exc()}) + "\n")
            print(f"FAILED {sid} {ktag(k)}: {e!r}", flush=True)
        finally:
            (CLAIMS / key).unlink(missing_ok=True)
    return 0


# ---------------------------------------------------------------- a(iii)
def diff_keys(x, y, path="", skip=TIMING) -> list:
    if isinstance(x, dict) and isinstance(y, dict):
        out = []
        for k in sorted(set(x) | set(y), key=str):
            if k in skip:
                continue
            if k not in x or k not in y:
                out.append(f"{path}/{k} (missing in {'new' if k not in x else 'stored'})")
            else:
                out += diff_keys(x[k], y[k], f"{path}/{k}", skip)
        return out
    return [] if x == y else [path or "/"]


def stage_a3(a) -> int:
    guard([a.town])
    _nice()
    import m20_devlook as DL
    stored_f, stored_s = DL.Layout(SPLIT, DELTA, UNGATED).a0(a.town, SEED)
    if not stored_f.exists():
        raise SystemExit(f"{stored_f} does not exist (the ungated run is not finished)")
    _guard_out(A3)
    new_f, new_s = DL.Layout(SPLIT, DELTA, A3).a0(a.town, SEED)
    t0 = time.time()
    if not new_f.exists():
        DL.a0_job((SPLIT, a.town, SEED, DELTA, A3, False, gate_spec(math.inf, shadow=True)))
    wall = time.time() - t0
    S, N = DL.get_jgz(stored_f), DL.get_jgz(new_f)
    d = diff_keys(N, S)
    side = json.loads(new_f.with_name(new_f.name.replace(".json.gz", ".h3.json")).read_text())
    st_sha = DL.get_pkl(stored_s)["graph_sha256"], DL.get_pkl(new_s)["graph_sha256"]
    res = {"town": a.town, "stored": str(stored_f.relative_to(ROOT)), "new": str(new_f.relative_to(ROOT)),
           "gate": gate_spec(math.inf, shadow=True), "excluded_keys": list(TIMING),
           "keys_compared": sorted(k for k in S if k not in TIMING), "graph_identical": N["graph"] == S["graph"],
           "graph_sha256_stored": S["graph_sha256"], "graph_sha256_new": DL.sha_json(N["graph"]),
           "state_graph_sha256": list(st_sha), "state_sha_identical": st_sha[0] == st_sha[1],
           "differences": d, "identical": (not d) and st_sha[0] == st_sha[1],
           "timing": {k: (S.get(k), N.get(k)) for k in TIMING}, "wall_s": wall,
           "h3_sidecar_counts": side["counts"], "h3_shadow_gated_share": side["gated_share_of_extension_candidates"]}
    (A3 / f"compare_{a.town}_s{SEED:02d}.json").write_text(json.dumps(res, indent=1, default=DL._default))
    print(json.dumps(res, indent=1, default=DL._default))
    return 0 if res["identical"] else 1


# ---------------------------------------------------------------- kappa = inf reference (read only)
def stage_ref(a) -> int:
    ids = run_order()
    guard(ids)
    _nice()
    import m20_devlook as DL
    lay = DL.Layout(SPLIT, DELTA, UNGATED)
    n = 0
    for sid in ids:
        f = lay.a0(sid, SEED)[0]
        if not f.exists():
            continue
        m = measure(sid, f, kbase(math.inf) / "m1" / f"{sid}.json")
        n += 1
        print(sid, f"{m['seconds']:.0f} s", flush=True)
    print(f"{n} of {len(ids)} ungated runs measured")
    return 0


# ---------------------------------------------------------------- the fit
def statistic(gen: dict, real: dict) -> dict:
    """gen, real: town -> M1 dict. Per class: medians over towns with >= 0.05 km2 of class land; S."""
    per = {}
    for c in CLASSES:
        T = [t for t in gen if real[t][f"land_km2@{c}"] >= CELL_MIN_KM2]
        g = [gen[t][f"street_km@{c}"] / real[t][f"land_km2@{c}"] for t in T]
        r = [real[t][f"street_km@{c}"] / real[t][f"land_km2@{c}"] for t in T]
        mg, mr = (float(np.median(g)), float(np.median(r))) if T else (float("nan"), float("nan"))
        per[c] = {"n": len(T), "median_gen": mg, "median_real": mr, "ratio": mg / mr if mr else float("nan"),
                  "abs_log": abs(math.log(mg / mr)) if mg > 0 and mr > 0 else float("inf")}
    return {"per_class": per, "S": float(np.mean([per[c]["abs_log"] for c in CLASSES]))}


def stage_fit(a) -> int:
    import pandas as pd
    ids = run_order()
    guard(ids)
    real = {t: json.loads((REAL_M1 / f"{t}.json").read_text())["m"] for t in ids}
    runs = {}
    if (FIT / "runs.jsonl").exists():
        for l_ in (FIT / "runs.jsonl").read_text().splitlines():
            r = json.loads(l_)
            runs[(r["town"], float(r["kappa"]))] = r
    if UNGATED_RUNS.exists():
        for l_ in UNGATED_RUNS.read_text().splitlines():
            r = json.loads(l_)
            if r.get("base", "").endswith("trainh/look"):
                runs[(r["town"], math.inf)] = r
    gen, land_check = {}, []
    for k in list(GRID) + [math.inf]:
        d = kbase(k) / "m1"
        gen[k] = {t: json.loads((d / f"{t}.json").read_text()) for t in ids if (d / f"{t}.json").exists()}
        for t, x in gen[k].items():
            land_check.append(all(abs(x["m"][f"land_km2@{c}"] - real[t][f"land_km2@{c}"]) < 1e-9 for c in CLASSES))
    fit_set = [t for t in ids if t not in D5B_EXCLUDED]              # D5b: 22 towns
    done_all = [t for t in fit_set if all(t in gen[k] for k in GRID)]
    res = {"towns_all_grid": len(done_all), "towns": done_all, "land_identical_gen_real": all(land_check),
           "rho": json.loads(RHO.read_text())["rho"], "rows": {}}
    rows_t = []
    for k in list(GRID) + [math.inf]:
        T = [t for t in done_all if t in gen[k]]                   # kappa = inf on the same towns
        if not T:
            continue
        st = statistic({t: gen[k][t]["m"] for t in T}, real)
        stl = statistic({t: gen[k][t]["look_crop_m"] for t in T}, real)
        R = [runs[(t, k)] for t in T if (t, k) in runs]
        rr = lambda key: [r[key] for r in R if r.get(key) is not None]
        row = {"kappa": k if math.isfinite(k) else "inf", "n_towns": len(T), **st,
               "S_look_crop_descriptive": stl["S"],
               "gated_share_median": float(np.median(rr("gated_share"))) if rr("gated_share") else None,
               "gated_share_mean": float(np.mean(rr("gated_share"))) if rr("gated_share") else None,
               "gated_share_range": [float(min(rr("gated_share"))), float(max(rr("gated_share")))] if rr("gated_share") else None,
               "windows_started_median": float(np.median(rr("windows_started"))),
               "windows_started_sum": int(sum(rr("windows_started"))), "windows_sum": int(sum(rr("windows"))),
               "rounds_used_median": float(np.median(rr("rounds_used"))),
               "cap_hits": int(sum(bool(x) for x in rr("round_cap_hit"))), "runs_logged": len(R),
               "wall_s_mean": float(np.mean(rr("wall_s"))), "wall_s_max": float(max(rr("wall_s"))),
               "cpu_s_mean": float(np.mean(rr("cpu_s"))),
               "maxrss_mb_max": float(max(rr("maxrss_mb"))),
               "components_median": float(np.median([gen[k][t]["components"] for t in T])),
               "lcc_len_share_median": float(np.median([gen[k][t]["lcc_len_share"] for t in T]))}
        res["rows"][ktag(k)] = row
        for t in T:
            r = runs.get((t, k), {})
            x = {"town": t, "kappa": row["kappa"], "L": town_L(t), "wall_s": r.get("wall_s"),
                 "rounds_used": r.get("rounds_used"), "max_rounds": r.get("max_rounds"),
                 "round_cap_hit": r.get("round_cap_hit"), "windows_started": r.get("windows_started"),
                 "windows_ended": r.get("windows_ended"), "gated_share": r.get("gated_share"),
                 "km_domain": r.get("km_domain"), "components": gen[k][t]["components"],
                 "lcc_len_share": gen[k][t]["lcc_len_share"]}
            for c in CLASSES:
                la = real[t][f"land_km2@{c}"]
                x[f"land_km2@{c}"] = la
                x[f"gen@{c}"] = gen[k][t]["m"][f"street_km@{c}"] / la if la >= CELL_MIN_KM2 else np.nan
                x[f"real@{c}"] = real[t][f"street_km@{c}"] / la if la >= CELL_MIN_KM2 else np.nan
            rows_t.append(x)
    grid_rows = [res["rows"][ktag(k)] for k in GRID if ktag(k) in res["rows"]]
    complete = len(done_all) == len(fit_set) and len(grid_rows) == len(GRID)
    res["d5b_excluded"] = list(D5B_EXCLUDED)
    if grid_rows:
        best = min(r["S"] for r in grid_rows)
        sel = min((r for r in grid_rows if r["S"] <= best + TIE), key=lambda r: r["kappa"])
        res["selection"] = {"rule": "lowest S; ties within 0.02 of the lowest go to the smaller kappa (D5 ruling 3)",
                            "S_min": best, "kappa": sel["kappa"], "final": complete,
                            "within_tie": [r["kappa"] for r in grid_rows if r["S"] <= best + TIE]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kappa_fit.json").write_text(json.dumps(res, indent=1, default=float))
    pd.DataFrame(rows_t).to_csv(OUT / "kappa_fit_towns.csv", index=False)
    md = [f"# H3 kappa fit on train-H (D5 ruling 3; plan item 5){'' if complete else ' — PARTIAL'}", "",
          f"Towns with every grid kappa done: {len(done_all)} of {len(fit_set)} (D5b: the 8192 m towns "
          f"{', '.join(D5B_EXCLUDED)} excluded, compute only). rho_c (all 26 towns) (km/km2): "
          + ", ".join(f"{c} {v:.2f}" for c, v in res["rho"].items()) + ".", "",
          "S = mean over classes of |log(median gen density / median real density)|; towns with >= 0.05 km2 of class "
          "land. Generated network clipped to the unit polygon as the real one (clip_pieces + native_graph).", "",
          "| kappa | n | " + " | ".join(f"{c} gen / real" for c in CLASSES) + " | S | S (look crop, descr.) | gated share "
          "(median) | windows started (median) | rounds (median) | cap hits | wall s (mean) | components (median) | "
          "LCC length share (median) |", "|" + "---|" * 15]
    for key, r in res["rows"].items():
        pc = r["per_class"]
        md.append(f"| {r['kappa']} | {r['n_towns']} | " + " | ".join(
            f"{pc[c]['median_gen']:.2f} / {pc[c]['median_real']:.2f}" for c in CLASSES)
            + f" | {r['S']:.3f} | {r['S_look_crop_descriptive']:.3f} | "
            + (f"{r['gated_share_median']:.3f}" if r["gated_share_median"] is not None else "–")
            + f" | {r['windows_started_median']:.0f} | {r['rounds_used_median']:.0f} | {r['cap_hits']}/{r['runs_logged']}"
            f" | {r['wall_s_mean']:.0f} | {r['components_median']:.0f} | {r['lcc_len_share_median']:.2f} |")
    if "selection" in res:
        s = res["selection"]
        md += ["", f"Selected kappa = {s['kappa']} (S = {s['S_min']:.3f}; within the 0.02 tie: {s['within_tie']})"
               + ("" if s["final"] else " — provisional, the grid is incomplete") + ". kappa = inf is descriptive only."]
    (OUT / "kappa_fit.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rho", "run", "a3", "ref", "fit"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--kappas", default=",".join(str(k) for k in GRID))
    ap.add_argument("--town", default="DUC_18136")
    a = ap.parse_args()
    return {"rho": stage_rho, "run": stage_run, "a3": stage_a3, "ref": stage_ref, "fit": stage_fit}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
