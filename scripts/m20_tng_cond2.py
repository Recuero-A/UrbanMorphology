"""Milestone 20, D1 freeze rule, condition 2: sampler realism of TNg-32, TNg-H and TNg-R on dev-H
(docs/M20_LOG.md D1 "Freeze rule"; the fixed protocol is the log entry "D1-impl, condition 2 protocol").

    python scripts/m20_tng_cond2.py real                       real window-footprint sums of the 21 reference units
    python scripts/m20_tng_cond2.py gen [--workers 2] [--names TNgH_s0,...] [--seeds 1]
                                                               generate + measure (one job = backbone x unit x seed)
    python scripts/m20_tng_cond2.py report                     town values, W1, the density check, the verdict
    python scripts/m20_tng_cond2.py check                      the light measure == hilltown.unit_metrics (real windows)

Generation unit: the 512 m dev windows of the 21 reference units (the 391 windows of scripts/m20_tng_data.py towns
--set dev, the condition-1 NLL unit). One sampler for every backbone: the M14 tile sampler (m14_sampler.sample_net),
NA-SMC (methods.method("NA-SMC"): network potentials configs/m13_potentials/TN.json, the M14 lam_dead / lam_island,
4 particles) with M17 F1 + F4 (junction reuse 15 m, degree prior 1.0; m18_joint_round.F1F4) and NO terrain
potentials (tm_* empty). All windows of a unit run as one sample_net call (tiles batched, as M18/M19 tile mode),
ordered as in towns_dev.pkl. The MODEL sees the backbone's own input recipe (the FABDEM-32 m dev window npz:
elev / valid / water, ``crop_tiles``); the sampler's rules see the town build's 4 m GLO-30 window tile
(windows/<wid>.npz, the dev-H generator terrain), identical for every backbone. Torch: CPU, 1 thread per process.

Measure: the D3 suite's own code (urbanmorph.metrics.hilltown): convention geometry, 10 m pieces, grade on the FABDEM
32 m terrain, class / land / fall line at the piece midpoint, on the D3 window unit (m20_towns.hill_field(real, w):
the 512 m square minus water). Per window and slope class: land km2, street km (on-land pieces), graded km, km above
15 % grade, contour-index-weighted graded km. These sum over a unit's windows (the unit's window footprint), so a
unit's density = km / land, share_gt15 = steep / graded, contour_index = ci-weighted / graded, exactly as
hilltown.unit_metrics computes them on one unit (``check`` verifies the per-window values against unit_metrics).
Real = the same sums on the real window networks (``native``, the D3 suite's input), shifted to domain metres.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

DATA = ROOT / "data" / "processed" / "m20" / "tng"
TOWNS = ROOT / "data" / "processed" / "m20" / "towns"
CKPT = ROOT / "checkpoints" / "m20"
OUT = ROOT / "outputs" / "m20" / "tng" / "cond2"
UNITS = ROOT / "configs" / "m20_pool" / "dev_units.json"
FAMILIES = ("TNg32", "TNgH", "TNgR")
BB_SEEDS = (0, 1, 2)
INF_SEEDS = (1, 2, 3)                              # protocol: the same three inference seeds for every backbone
F1F4 = {"junction_reuse_m": 15.0, "degree_prior": 1.0}
# sums per class q (0-4): land_km2, street_km, graded_km, steep_km (> 15 % grade), ci_km (contour-index weighted)
FIELDS = ("land", "km", "graded", "steep", "ci")
GROUPS = {"0-5": (0,), "5-10": (1,), "10-30": (2, 3), ">30": (4,)}
SHAPE_GROUPS, FLAT_GROUPS = ("10-30", ">30"), ("0-5", "5-10")
LAND_MIN, KM_MIN = 0.05, 1.0                       # D3 cells: >= 0.05 km2 of land; street metrics: >= 1 km real
STEEP = 15.0


def ref_ids() -> list:
    return list(json.loads(UNITS.read_text())["reference"])


def windows_of() -> dict:
    """unit -> window ids in towns_dev.pkl order (the 391 dev windows)."""
    out = {}
    for wid, sid, _ in pickle.loads((DATA / "towns_dev.pkl").read_bytes()):
        out.setdefault(sid, []).append(wid)
    return out


def load_real(sid):
    from m20_towns import Paths, load_town
    return load_town(sid, Paths(scratch=False))


def shifted(g, dx, dy):
    from urbanmorph.graphs.road_graph import RoadGraph
    return RoadGraph(np.asarray(g.nodes, float) + [dx, dy], np.asarray(g.edges, int).reshape(-1, 2),
                     np.zeros(len(g.nodes), bool), **g._meta())


def sums(g, F) -> np.ndarray:
    """(5 classes, FIELDS) of one network on one HillField, with hilltown's own geometry and pieces."""
    from urbanmorph.metrics import hilltown as H
    out = np.zeros((5, len(FIELDS)))
    out[:, 0] = F.class_land_km2()
    if len(g.edges) == 0:
        return out
    cv = H.convention(g)
    if len(cv.edges) == 0:
        return out
    pc = H.pieces(cv, F)
    on = pc.cls >= 0
    graded = np.isfinite(pc.grade) & on
    c = np.where(on, pc.cls, 0)
    b = lambda m, w: np.bincount(c[m], weights=w[m], minlength=5)[:5]
    out[:, 1] = b(on, pc.length) / 1000
    out[:, 2] = b(graded, pc.length) / 1000
    out[:, 3] = b(graded & (pc.grade > STEEP), pc.length) / 1000
    out[:, 4] = b(graded, pc.length * pc.ci) / 1000
    return out


def town_sums(real, wids, graphs_local) -> np.ndarray:
    """Sum of ``sums`` over the unit's windows; ``graphs_local`` in window-local metres (0..512)."""
    from m20_towns import hill_field
    byid = {w["id"]: w for w in real["windows"]}
    tot = np.zeros((5, len(FIELDS)))
    per = []
    for wid, g in zip(wids, graphs_local):
        w = byid[wid]
        s = sums(shifted(g, w["x0"], w["y0"]), hill_field(real, w))
        per.append(s)
        tot += s
    return tot, per


# ---------------------------------------------------------------- real
def stage_real() -> int:
    W = windows_of()
    out = {}
    for sid in ref_ids():
        real = load_real(sid)
        byid = {w["id"]: w for w in real["windows"]}
        tot, per = town_sums(real, W[sid], [byid[i]["native"] for i in W[sid]])
        out[sid] = {"windows": W[sid], "sums": tot.tolist(), "per_window": [p.tolist() for p in per]}
        print(sid, len(W[sid]), "windows; km", round(tot[:, 1].sum(), 1), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "real.json").write_text(json.dumps({"fields": FIELDS, "units": out}, indent=1))
    return 0


def stage_check(n: int = 4) -> int:
    """The light per-window sums reproduce hilltown.unit_metrics (density, share_gt15, contour_index per class)."""
    from m20_towns import hill_field
    from urbanmorph.metrics import hilltown as H
    W = windows_of()
    worst = 0.0
    for sid in ref_ids()[:n]:
        real = load_real(sid)
        byid = {w["id"]: w for w in real["windows"]}
        for wid in W[sid][:3]:
            w = byid[wid]
            g, F = shifted(w["native"], w["x0"], w["y0"]), hill_field(real, w)
            s, m = sums(g, F), H.unit_metrics(g, F, access=False)
            for q, k in enumerate(H.KEYS):
                mine = {"density": s[q, 1] / s[q, 0] if s[q, 0] > 0 else np.nan,
                        "share_gt15": s[q, 3] / s[q, 2] if s[q, 2] > 0 else np.nan,
                        "contour_index": s[q, 4] / s[q, 2] if (q >= 1 and s[q, 2] > 0) else np.nan}
                for met, v in mine.items():
                    ref = m[f"{met}@{k}"]
                    if np.isnan(v) != np.isnan(ref):
                        raise SystemExit(f"definedness differs {wid} {met}@{k}: {v} vs {ref}")
                    if not np.isnan(v):
                        worst = max(worst, abs(v - ref))
    print("check: max |light - unit_metrics| =", worst)
    assert worst < 1e-9, worst
    return 0


# ---------------------------------------------------------------- generation
def load_bb(name: str):
    import torch
    from urbanmorph.graphs.terrain_sequence import channel_list
    from urbanmorph.models.terrain_graph_turtle import TerrainGraphTurtle
    ck = torch.load(CKPT / name / "best.pt", map_location="cpu", weights_only=False)
    c = ck["config"]
    m = TerrainGraphTurtle(c["model"]["hidden"], c["model"]["n_mix"], c["model"]["n_classes"],
                           n_terrain=len(channel_list(c["terrain"])))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, c["terrain"], ck["norm"], ck["epoch"]


def gen_file(bb, sid, seed) -> Path:
    return OUT / "gen" / f"{bb}__{sid}__s{seed}.pkl"


def gen_job(job) -> dict:
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from urbanmorph.experiments.graph_io import graph_to_json
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.m14_sampler import net_preset, sample_net
    from urbanmorph.graphs.tc_potentials import Potentials
    bb, sid, seed = job
    wids = windows_of()[sid]
    real = load_real(sid)
    byid = {w["id"]: w for w in real["windows"]}
    keys = ("elev", "valid", "water")
    ds, crop = [], []
    for wid in wids:
        t = np.load(ROOT / byid[wid]["tile_npz"])
        ds.append({k: t[k] for k in keys})
        d = np.load(DATA / "dev" / f"{wid}.npz")
        crop.append({k: d[k] for k in keys})
    model, names, norm, epoch = load_bb(bb)
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method("NA-SMC")
    cfg = net_preset(m.preset, **{**m.overrides, **F1F4})
    assert not cfg.tm_len and not cfg.tm_ci and cfg.tm_steep == 0.0
    t0 = time.time()
    gs, stats, info = sample_net(model, ds, names, norm, pots, cfg, seed=seed, device="cpu", crop_tiles=crop)
    sec = time.time() - t0
    tot, per = town_sums(real, wids, gs)
    f = gen_file(bb, sid, seed)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps({"backbone": bb, "epoch": epoch, "unit": sid, "seed": seed, "windows": wids,
                                  "graphs": [graph_to_json(g) for g in gs], "sums": tot, "per_window": per,
                                  "seconds": sec, "info": info, "cfg": repr(cfg)}))
    tmp.replace(f)
    return {"job": job, "seconds": round(sec), "km": round(float(tot[:, 1].sum()), 1)}


def stage_gen(workers: int, names, seeds) -> int:
    from concurrent.futures import ProcessPoolExecutor
    nw = windows_of()
    units = sorted(ref_ids(), key=lambda s: -len(nw[s]))          # longest jobs first
    js = [(bb, sid, s) for s in seeds for sid in units for bb in names if not gen_file(bb, sid, s).exists()]
    print(len(js), "jobs", flush=True)
    t0 = time.time()
    log = OUT / "gen_log.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(gen_job, js):
            r["wall"] = round(time.time() - t0)
            with open(log, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r, flush=True)
    return 0


# ---------------------------------------------------------------- report
def values(S: np.ndarray, grp) -> dict:
    s = S[list(GROUPS[grp])].sum(0)
    land, km, graded, steep, ci = s
    return {"land": land, "km": km, "density": km / land if land > 0 else np.nan,
            "share_gt15": steep / graded if graded > 0 else np.nan, "contour_index": ci / graded if graded > 0 else np.nan}


def w1(a, b) -> float:
    """Wasserstein-1 between two 1-D empirical distributions (equal weights within each)."""
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(a, b))


def stage_report() -> int:
    R = json.loads((OUT / "real.json").read_text())["units"]
    ids = ref_ids()
    real = {sid: {g: values(np.array(R[sid]["sums"]), g) for g in GROUPS} for sid in ids}
    res = {"protocol": "docs/M20_LOG.md, D1-impl, condition 2 protocol", "inference_seeds": INF_SEEDS, "real": {},
           "runs": {}, "seeds": {}}
    # definedness and the real distributions
    defined = {}
    for g in SHAPE_GROUPS:
        defined[g] = [s for s in ids if real[s][g]["land"] >= LAND_MIN and real[s][g]["km"] >= KM_MIN]
    for g in FLAT_GROUPS:
        defined[g] = [s for s in ids if real[s][g]["land"] >= LAND_MIN]
    for g in GROUPS:
        res["real"][g] = {"towns": defined[g], "n": len(defined[g])}
        for met in ("density", "share_gt15", "contour_index"):
            v = np.array([real[s][g][met] for s in defined[g]])
            res["real"][g][met] = {"mean": float(np.mean(v)), "median": float(np.median(v)),
                                   "sd": float(np.std(v, ddof=1)), "values": v.tolist()}
    md = ["# M20 D1 freeze rule, condition 2 (dev-H, 512 m windows of the 21 reference units)", ""]
    for fam in FAMILIES:
        for b in BB_SEEDS:
            bb = f"{fam}_s{b}"
            G = {}
            for seed in INF_SEEDS:
                for sid in ids:
                    f = gen_file(bb, sid, seed)
                    if not f.exists():
                        raise SystemExit(f"missing {f}")
                    G[(sid, seed)] = values_all = {g: values(pickle.loads(f.read_bytes())["sums"], g) for g in GROUPS}
            run = {"shape": {}, "flat": {}, "worst_cells": {}}
            for g in SHAPE_GROUPS:
                for met in ("share_gt15", "contour_index"):
                    rv = np.array([real[s][g][met] for s in defined[g]])
                    med = float(np.median(rv))
                    gv, worst = [], 0
                    for s in defined[g]:
                        for seed in INF_SEEDS:
                            x = G[(s, seed)][g]
                            if x["km"] < KM_MIN or not np.isfinite(x[met]):
                                gv.append(0.0 if med > 0.5 else 1.0)       # D3: under 1 km = the worst value
                                worst += 1
                            else:
                                gv.append(x[met])
                    run["shape"][f"{met}@{g}"] = {"w1": w1(rv, gv), "gen_median": float(np.median(gv)),
                                                  "gen_mean": float(np.mean(gv)), "real_median": med,
                                                  "worst_cells": worst, "n_gen": len(gv),
                                                  "paired_mae": float(np.mean([abs(np.mean([G[(s, k)][g][met] if
                                                      G[(s, k)][g]["km"] >= KM_MIN and np.isfinite(G[(s, k)][g][met])
                                                      else (0.0 if med > 0.5 else 1.0) for k in INF_SEEDS]) - real[s][g][met])
                                                      for s in defined[g]]))}
            for g in FLAT_GROUPS:
                rr = res["real"][g]["density"]
                gv = [np.mean([G[(s, k)][g]["density"] for k in INF_SEEDS]) for s in defined[g]]
                run["flat"][g] = {"gen_mean": float(np.mean(gv)), "gen_median": float(np.median(gv)),
                                  "real_mean": rr["mean"], "real_sd": rr["sd"],
                                  "diff_in_sd": float((np.mean(gv) - rr["mean"]) / rr["sd"]),
                                  "within": bool(abs(np.mean(gv) - rr["mean"]) <= rr["sd"])}
            for g in GROUPS:
                run.setdefault("density_all", {})[g] = float(np.mean([np.mean([G[(s, k)][g]["density"] for k in INF_SEEDS])
                                                                      for s in defined[g]]))
            res["runs"][bb] = run
    # the rule, per backbone seed index
    passes = 0
    for b in BB_SEEDS:
        h, t = res["runs"][f"TNgH_s{b}"], res["runs"][f"TNg32_s{b}"]
        closer = {k: bool(h["shape"][k]["w1"] < t["shape"][k]["w1"]) for k in h["shape"]}
        flat = {g: h["flat"][g]["within"] for g in FLAT_GROUPS}
        ok = all(closer.values()) and all(flat.values())
        passes += ok
        res["seeds"][b] = {"closer": closer, "flat_within": flat, "pass": ok}
    res["n_seeds_pass"] = passes
    res["condition_2_met"] = passes >= 2
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(res, indent=1, default=float))
    # markdown
    keys = [f"{m}@{g}" for g in SHAPE_GROUPS for m in ("share_gt15", "contour_index")]
    md += ["W1 to the real town-level distribution (lower = closer); real n per group: " +
           ", ".join(f"{g} {res['real'][g]['n']}" for g in GROUPS), "",
           "| Run | " + " | ".join(keys) + " | dens 0-5 (z_sd) | dens 5-10 (z_sd) |", "|---" * (len(keys) + 3) + "|"]
    for bb, r in res["runs"].items():
        md.append(f"| {bb} | " + " | ".join(f"{r['shape'][k]['w1']:.4f}" for k in keys) + " | " +
                  " | ".join(f"{r['flat'][g]['gen_mean']:.2f} ({r['flat'][g]['diff_in_sd']:+.2f})" for g in FLAT_GROUPS) + " |")
    md += ["", "Real: " + "; ".join(f"{k} median {res['real'][k.split('@')[1]][k.split('@')[0]]['median']:.3f}" for k in keys) +
           "; density 0-5 mean %.2f sd %.2f, 5-10 mean %.2f sd %.2f" % (
               res["real"]["0-5"]["density"]["mean"], res["real"]["0-5"]["density"]["sd"],
               res["real"]["5-10"]["density"]["mean"], res["real"]["5-10"]["density"]["sd"]), ""]
    for b, v in res["seeds"].items():
        md.append(f"* seed {b}: closer {v['closer']}, flat within 1 SD {v['flat_within']} -> {'PASS' if v['pass'] else 'fail'}")
    md += ["", f"Condition 2 {'MET' if res['condition_2_met'] else 'NOT MET'} ({passes} of 3 seeds)."]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["real", "gen", "report", "check"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--names", default="")
    ap.add_argument("--seeds", default=",".join(map(str, INF_SEEDS)))
    a = ap.parse_args()
    if a.stage == "real":
        return stage_real()
    if a.stage == "check":
        return stage_check()
    if a.stage == "report":
        return stage_report()
    names = [x for x in a.names.split(",") if x] or [f"{f}_s{b}" for f in FAMILIES for b in BB_SEEDS]
    return stage_gen(min(a.workers, 2), names, [int(x) for x in a.seeds.split(",")])


if __name__ == "__main__":
    sys.exit(main())
