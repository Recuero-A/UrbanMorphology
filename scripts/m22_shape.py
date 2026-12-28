"""M22 street-shape controls test (docs/M22_LOG.md "Street-shape controls: max bend angle, switchbacks, minimum block
size", 25 Dec 2026; readings fixed there before any run).

Jobs = the 71 E3 towns x seeds 1-2, E3 setting "shape" (E3 base + the three controls at the FROZEN values in
configs/m22_shape_frozen.json, written to the log when frozen on the dev site). Each job is scripts/m22_e3.py run with
E3_OUT=outputs/m22/shape/test and E3_SHAPE = the frozen values (SHAPE_ARM=shape_resample: the secondary, exploratory
arm, E3_OUT=outputs/m22/shape/test_resample). Controls-off reference: the post-hoc fixed E3 base
(outputs/m22/e3_fix/results/<town>__s<seed>__base.json.gz), bit-identity with the committed base checked separately.

    python scripts/m22_shape.py list | pending | run JOB | done JOB
    python scripts/m22_shape.py all [--workers 8]          # pending jobs, nice 19, one thread each
    python scripts/m22_shape.py summarize                  # readings, CSV and 3:2 figure
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
ARM = os.environ.get("SHAPE_ARM", "shape")       # "shape" (primary) | "shape_resample" (secondary, exploratory)
OUT = ROOT / "outputs" / "m22" / "shape" / ("test" if ARM == "shape" else f"test_{ARM.split('_', 1)[1]}")
FROZEN = ROOT / "configs" / "m22_shape_frozen.json"
# controls-off reference: the post-hoc fixed E3 base (no-main-roads fix, docs/M22_LOG.md 28 Dec); valid for the 67
# unaffected towns only if bit-identical with the committed E3 base (outputs/m22/e3/results), checked separately
E3_RES = ROOT / "outputs" / "m22" / "e3_fix" / "results"
E3_RES_COMMITTED = ROOT / "outputs" / "m22" / "e3" / "results"
os.environ.setdefault("E3_OUT", str(OUT))
if FROZEN.exists():
    os.environ.setdefault("E3_SHAPE", json.dumps(json.loads(FROZEN.read_text())[ARM]))
import m22_e3 as E3  # noqa: E402


def jobs():
    return [f"{t}__s{s}__shape" for t in E3.towns() for s in E3.SEEDS]


def load(f):
    return json.loads(gzip.decompress(Path(f).read_bytes()))


def run_all(workers):
    todo = [j for j in jobs() if not (E3.result_file(j).exists() and E3.valid(E3.result_file(j)))]
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    while todo or procs:
        while todo and len(procs) < workers:
            j = todo.pop(0)
            procs.append(subprocess.Popen(["nice", "-n", "19", sys.executable, __file__, "run", j], env=env,
                                          stdout=open(logs / f"{j}.log", "w"), stderr=subprocess.STDOUT))
        time.sleep(10)
        procs = [p for p in procs if p.poll() is None]
    print("all done", flush=True)


def rows():
    import pandas as pd
    out = []
    for j in jobs():
        f = E3.result_file(j)
        sid, seed, _ = E3.parse(j)
        fb = E3_RES / f"{sid}__s{seed}__base.json.gz"
        if not (f.exists() and fb.exists()):
            continue
        r, b = load(f), load(fb)
        for arm_name, rec in (("on", r), ("off", b)):
            d = rec["variants"]["default"]["closure"]
            row = {"town": sid, "set": rec["set"], "seed": seed, "controls": arm_name,
                   **{f"ctl_{k}": v for k, v in d["controls"].items() if not isinstance(v, list)},
                   **{f"gen_{k}": v for k, v in d["gen"].items() if not isinstance(v, (list, dict))},
                   **{f"real_{k}": v for k, v in r["real"].items() if not isinstance(v, (list, dict))}}
            if arm_name == "on":
                br = d.get("blocks_report") or {}
                row.update({f"blocks_{k}": v for k, v in br.items()})
                pr = rec["variants"]["default"]["retrained"].get("pass_report", {})
                row.update(hooks_trimmed=pr.get("hooks_trimmed"), shape_rejected_detours=pr.get("shape_rejected_detours"))
            out.append(row)
    return pd.DataFrame(out)


def summarize():
    import m22_hier as H
    df = rows()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "shape_runs.csv", index=False)
    if df.empty:
        print("no results")
        return 1
    # the off arm (E3 base) has no shape measures: computed here from its stored graph, same function and thresholds
    if "gen_sharp_bends_per_km" not in df or df.loc[df.controls == "off", "gen_sharp_bends_per_km"].isna().any():
        import m22_e0_diagnosis as E0
        from m22_road_classes import Field
        fill = {}
        for sid in df.town.unique():
            real, _, _, (ox, oy) = H.crop_inputs(sid)
            F = Field(real["terrain32"])
            Cpoly, land = E0.unit_C(real, ox, oy), E0.land_km2(F, ox, oy)
            for seed in df.seed.unique():
                fb = E3_RES / f"{sid}__s{seed}__base.json.gz"
                if fb.exists():
                    g = load(fb)["variants"]["default"]["closure"]["graph"]
                    N = np.asarray(g["nodes"], float) + [ox, oy]
                    fill[(sid, seed)] = H.shape_measures(N, g["edges"], g["cls"], Cpoly, land)
        for k in ("sharp_bends_per_km", "tiny_blocks_per_km2", "blocks_ge_min_share", "blocks_per_km2_shape"):
            m = df.controls == "off"
            df.loc[m, f"gen_{k}"] = [fill.get((t, s), {}).get(k, np.nan) for t, s in zip(df.town[m], df.seed[m])]
        df.to_csv(OUT / "shape_runs.csv", index=False)
    on, off = (df[df.controls == c].set_index(["town", "seed"]).sort_index() for c in ("on", "off"))
    on, off = on.loc[on.index.intersection(off.index)], off.loc[on.index.intersection(off.index)]
    red = 1 - on.gen_sharp_bends_per_km / off.gen_sharp_bends_per_km
    town_red = red.groupby(level=0).mean()
    blk = on.gen_blocks_ge_min_share.groupby(level=0).mean()
    kmr = (on.gen_km_per_km2 / off.gen_km_per_km2).groupby(level=0).mean()
    hard = {k: float((on[f"ctl_{k}"] == 0).mean()) for k in ("drivable_edges_over_cap", "paths_over_max_path",
                                                             "drivable_components_without_main")}
    hard["connect_to_all_on_net"] = float((on.ctl_connect_to_on_net == on.ctl_connect_to_reached_by_router).mean())

    def read(v, hi, lo):
        return "works" if v >= hi else ("partial" if v >= lo else "fails")
    res = {"jobs_on": int(len(on)), "towns": int(on.index.get_level_values(0).nunique()),
           "bend_reduction_median_town": float(town_red.median()),
           "bend_reading": read(float(town_red.median()), 0.70, 0.30),
           "blocks_ge_min_share_median_town": float(blk.median()),
           "block_reading": read(float(blk.median()), 0.95, 0.80),
           "km_ratio_median_town": float(kmr.median()), "km_ratio_ok": bool(kmr.median() >= 0.75),
           "hard_controls_share_of_runs": hard}
    for m in ("junctions_per_km2", "km_per_km2", "dead_end_link_share", "blocks_per_km2", "main_link_share",
              "grade_share_over_12", "sharp_bends_per_km", "tiny_blocks_per_km2"):
        if f"gen_{m}" in on and f"real_{m}" in on:
            e_on = (on[f"gen_{m}"] - on[f"real_{m}"]).abs().groupby(level=0).mean().median()
            e_off = (off[f"gen_{m}"] - off[f"real_{m}"]).abs().groupby(level=0).mean().median()
            res[f"abs_err_{m}"] = {"on": float(e_on), "off": float(e_off), "closer": bool(e_on < e_off)}
            res[f"median_{m}"] = {"on": float(on[f"gen_{m}"].median()), "off": float(off[f"gen_{m}"].median()),
                                  "real": float(on[f"real_{m}"].median())}
    for st in sorted(on.set.unique()):
        t = on.set == st
        res[f"by_set_{st}"] = {"bend_reduction_median": float(red[t].groupby(level=0).mean().median()),
                               "blocks_ge_min_share_median": float(on.gen_blocks_ge_min_share[t].groupby(level=0).mean().median())}
    (OUT / "shape_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


def main():
    a = sys.argv[1:]
    if a[0] == "list":
        print("\n".join(jobs()))
    elif a[0] == "pending":
        print("\n".join(j for j in jobs() if not (E3.result_file(j).exists() and E3.valid(E3.result_file(j)))))
    elif a[0] == "done":
        return 0 if E3.valid(E3.result_file(a[1])) else 1
    elif a[0] == "run":
        assert FROZEN.exists(), "freeze the dev-site values first (configs/m22_shape_frozen.json + log entry)"
        return E3.run(a[1])
    elif a[0] == "all":
        assert FROZEN.exists(), "freeze the dev-site values first"
        w = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
        return run_all(min(w, 8))
    elif a[0] == "summarize":
        return summarize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
