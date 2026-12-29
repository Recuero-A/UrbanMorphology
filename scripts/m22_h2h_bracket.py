"""Head-to-head bracketing check (protocol §12 D3; operational reading fixed in docs/M22_LOG.md, 29 Dec 2026, before
the folds 1-4 real densities were computed or compared with any sweep).

  real    real junctions / km2 of the folds 1-4 towns with the comparison code's own measures
          (m22_h2h.inputs(sid)["rm"], 2,048 m crop)                         -> OUT/folds1to4_real.csv
  check   per arm: the selected configuration's "+ shared pass" junctions / km2 on the 6 tuning towns at each knob
          setting; spans = median over towns at the lowest setting <= P10 and median at the highest >= P90
                                                                             -> OUT/bracketing.json

    python scripts/m22_h2h_bracket.py real [WORKERS]
    python scripts/m22_h2h_bracket.py check
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "outputs" / "m22" / "h2h" / "tuning"
ARMS = ["galin_P", "tracer", "lcp", "citygen", "learned_A0"]
WIDENED = {"galin_P", "tracer", "lcp", "citygen"}       # D3 widening (knob squared), logged 29 Dec before the runs
KNOBS_W = (0.25, 0.5625, 1.0, 2.25, 4.0)


def folds1to4():
    T = json.loads((ROOT / "outputs" / "m22" / "e2" / "towns.json").read_text())
    return sorted(t["id"] for t in T if t["fold"] in (1, 2, 3, 4))


def _one(sid):
    import m22_h2h as HH
    t0 = time.time()
    rm = HH.inputs(sid)["rm"]
    return {"town": sid, "junctions_per_km2": rm.get("junctions_per_km2"), "km_per_km2": rm.get("km_per_km2"),
            "sec": round(time.time() - t0, 1)}


def real(workers):
    from concurrent.futures import ProcessPoolExecutor
    ids = folds1to4()
    f = OUT / "folds1to4_real.csv"
    done = {}
    if f.exists():
        done = {r["town"]: r for r in csv.DictReader(f.open())}
    todo = [s for s in ids if s not in done]
    rows = list(done.values())
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_one, todo):
            rows.append(r)
            print(json.dumps(r), flush=True)
            with f.open("w", newline="") as fh:
                w = csv.DictWriter(fh, ["town", "junctions_per_km2", "km_per_km2", "sec"])
                w.writeheader()
                w.writerows(sorted(rows, key=lambda r: r["town"]))
    v = np.array([float(r["junctions_per_km2"]) for r in rows])
    print(json.dumps({"towns": len(v), "P10": float(np.percentile(v, 10)), "P50": float(np.percentile(v, 50)),
                      "P90": float(np.percentile(v, 90))}))


def check(arms=None, widened=None, out="bracketing.json"):
    """Default call: the five first-frozen arms + ours (as on 29 Dec). With arms / widened / out: the arms declared or
    re-tuned later (amendments F, G, H), written to their own file so bracketing.json keeps the frozen record."""
    import m22_h2h_tune as T
    widened = WIDENED if widened is None else set(widened)
    rows = list(csv.DictReader((OUT / "folds1to4_real.csv").open()))
    v = np.array([float(r["junctions_per_km2"]) for r in rows])
    p10, p90 = float(np.percentile(v, 10)), float(np.percentile(v, 90))
    res = {"folds1to4_towns": len(v), "P10": p10, "P90": p90, "arms": {}}
    default = arms is None
    arms = (ARMS + (["ours"] if (OUT / "ours").exists() else [])) if default else list(arms)
    for arm in arms:
        if arm == "ours" and (default or not (OUT / "selection_ours.json").exists()):
            cfg = "C1"
        else:
            cfg = json.loads((OUT / f"selection_{arm}.json").read_text())["winner"]
        knobs = KNOBS_W if arm in widened else T.KNOBS
        per_knob, missing = {}, []
        for k in knobs:
            vals = []
            for t in T.towns():
                r = T.load(arm, t, 1, k, cfg)
                if r is None:
                    missing.append(f"{t} x{k:g}")
                elif "failed" in r:
                    vals.append(np.nan)
                else:
                    vals.append(float(r["shared"]["gen"].get("junctions_per_km2", 0.0)))
            per_knob[f"{k:g}"] = vals
        if missing:
            res["arms"][arm] = {"cfg": cfg, "missing": missing}
            continue
        lo = float(np.nanmedian(per_knob[f"{min(knobs):g}"]))
        hi = float(np.nanmedian(per_knob[f"{max(knobs):g}"]))
        res["arms"][arm] = {"cfg": cfg, "knobs": list(knobs), "widened": arm in widened, "median_lowest": lo, "median_highest": hi, "low_ok": lo <= p10,
                            "high_ok": hi >= p90, "spans": lo <= p10 and hi >= p90,
                            "per_knob": {k: [None if not np.isfinite(x) else round(x, 2) for x in vv]
                                         for k, vv in per_knob.items()},
                            "share_folds1to4_inside": float(np.mean((v >= lo) & (v <= hi)))}
    res["failed_runs"] = {a: [f"{t} x{k}" for k, vv in d.get("per_knob", {}).items() for t, x in zip(T.towns(), vv)
                              if x is None or (isinstance(x, float) and not np.isfinite(x))]
                          for a, d in res["arms"].items()}
    (OUT / out).write_text(json.dumps(res, indent=1))
    print(json.dumps({a: {k: d.get(k) for k in ("cfg", "median_lowest", "median_highest", "spans",
                                                 "share_folds1to4_inside", "missing")}
                      for a, d in res["arms"].items()} | {"P10": p10, "P90": p90}, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "real":
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        real(int(a[1]) if len(a) > 1 else 4)
    elif a[0] == "check":
        check()
    elif a[0] == "check2":                       # check2 OUT ARM ... [--widened ARM ...]
        rest = a[2:]
        w = rest[rest.index("--widened") + 1:] if "--widened" in rest else []
        arms_ = rest[:rest.index("--widened")] if "--widened" in rest else rest
        check(arms_, w, a[1])
