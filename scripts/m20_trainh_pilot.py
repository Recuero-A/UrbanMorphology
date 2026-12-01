"""Milestone 20, D5 ruling 6 / plan item 6, as amended by D4b ruling 5 (docs/M20_LOG.md): the train-H variance pilot
for hold-H's N.

H3 failed acceptance e (D4b ruling 4), so by D5 ruling 3's declared fallback H3 is the identity and the primary
contrast is H1 + H2 - A0 (J, delta = 0). The pilot therefore pilots that contrast on train-H. Declared in D4b before
any run of this script:
* Units: the 22 train-H towns on 4096 m domains (D5b: the 4 towns on 8192 m domains are excluded, compute only).
* Generator: exactly the dev-H look's: m20_devlook.a0_job (J, delta none, whole-town, the D4d round cap, no gate),
  then m20_devlook.hybrid_job (H1, H1 + H2) and m20_devlook.measure_job, all unchanged, from milestone-19 HEAD.
  Seeds 1-4 (R = 4), seed-major. Seed 1's A0 is the plan-item-1 run (F10), reused: the Layout base is
  data/processed/m20/trainh/look/, and this script only adds files there (a0 seeds 2-4, hybrid/, open/, sealed/).
* Contrast: m6_15@unit of H1 + H2 minus that of A0, paired on A0's sample path.
* N_train (D5 ruling 6): one-way ANOVA of the 22 x 4 paired differences: s2w = pooled within-town variance,
  s2b = max(0, var(town means) - s2w / 4); v(24) = s2b + s2w / 24; v+ = (n - 1) v / chi2_0.20,n-1 with n = 22;
  N_train = (1.96 + 1.2816)^2 v+ / 0.008^2; also from 1-degree block means (sensitivity; the larger is used).
  N = max(N_look = 44, N_train, 40) (D5 ruling 6: it can only raise N).
* A crash is re-run with the same seed; a failed run is reported, never dropped silently. Only process lines are
  watched while it runs; ``report`` is run once, after every run is done.

    python scripts/m20_trainh_pilot.py run [--workers 6]
    python scripts/m20_trainh_pilot.py report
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

TRAINH = ROOT / "data" / "processed" / "m20" / "trainh"
BASE = TRAINH / "look"                                 # the F10 Layout base (seed 1 reused)
PILOT = TRAINH / "pilot"                               # this script's logs and report
SPLIT, DELTA, SEEDS, R_PILOT = "train", "none", (1, 2, 3, 4), 4
N_LOOK, N_MIN, DELTA_ES, Z = 44, 40, 0.008, (1.96 + 1.2816) ** 2
D5B_EXCLUDED = ("DUC_18180", "DUC_8690", "DUC_16043", "DUC_26559")   # the 8192 m towns (D5b)


def towns() -> list:
    from m20_trainh_a0 import guard, run_order
    ids = [t for t in run_order() if t not in D5B_EXCLUDED]
    guard(ids)
    assert len(ids) == 22, len(ids)
    return ids


def _nice():
    try:
        if os.nice(0) < 10:
            os.nice(10 - os.nice(0))
    except OSError:
        pass
    import torch
    torch.set_num_threads(1)


def one(job) -> dict:
    sid, seed = job
    _nice()
    import m20_devlook as DL
    lay = DL.Layout(SPLIT, DELTA, BASE)
    out = {"town": sid, "seed": seed}
    try:
        if not lay.a0(sid, seed)[0].exists():
            if seed == 1:
                raise RuntimeError("seed 1 must be the F10 run (missing)")
            r = DL.a0_job((SPLIT, sid, seed, DELTA, BASE, False))
            out.update(a0_s=round(r["seconds"], 1), a0_cpu_s=round(r["cpu_s"], 1), rounds=r["rounds_used"],
                       cap_hit=r["round_cap_hit"])
        if not lay.hybrid(sid, seed)[0].exists():
            t1, c1 = time.time(), time.process_time()
            DL.hybrid_job((SPLIT, sid, seed, DELTA, BASE))
            out.update(hybrid_s=round(time.time() - t1, 1), hybrid_cpu_s=round(time.process_time() - c1, 1))
        if not lay.open_(sid, seed).exists():
            t2 = time.time()
            DL.measure_job((SPLIT, sid, seed, DELTA, BASE))
            out["measure_s"] = round(time.time() - t2, 1)
        out["ok"] = True
    except Exception as e:                                   # reported, never dropped silently
        import traceback
        out.update(ok=False, error=repr(e), tb=traceback.format_exc())
    with open(PILOT / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


def stage_run(a) -> int:
    from multiprocessing import Pool
    ids = towns()
    PILOT.mkdir(parents=True, exist_ok=True)
    jobs = [(t, s) for s in SEEDS for t in ids]              # seed-major
    print(f"{len(jobs)} jobs, {a.workers} workers, start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    t0, done = time.time(), 0
    with Pool(a.workers, maxtasksperchild=1) as p:
        for r in p.imap_unordered(one, jobs, chunksize=1):
            done += 1
            print(f"[{done}/{len(jobs)}] {r['town']} s{r['seed']} ok={r['ok']} a0 {r.get('a0_s', '-')} s, "
                  f"hybrid {r.get('hybrid_s', '-')} s, measure {r.get('measure_s', '-')} s; "
                  f"elapsed {time.time() - t0:.0f} s", flush=True)
    print(f"done {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    return 0


def n_from(groups: dict) -> dict:
    from scipy.stats import chi2
    D = {k: np.asarray(v, float) for k, v in groups.items()}
    m = np.array([d.mean() for d in D.values()])
    within = [d.var(ddof=1) for d in D.values() if len(d) > 1]
    s2w = float(np.mean(within)) if within else float("nan")
    k = len(m)
    s2b = max(0.0, float(m.var(ddof=1)) - s2w / R_PILOT)
    v = s2b + s2w / 24
    f = (k - 1) / float(chi2.ppf(0.20, k - 1))
    return {"n": k, "s2w": s2w, "s2b": s2b, "v24": v, "chi2_factor": f, "v_ucl80": f * v, "N": Z * f * v / DELTA_ES ** 2,
            "mean_diff": float(m.mean()), "median_town_diff": float(np.median(m)), "positive_towns": int((m > 0).sum())}


def stage_report(a) -> int:
    import pandas as pd
    import m20_devlook as DL
    from m20_trainh_a0 import WALK
    ids = towns()
    lay = DL.Layout(SPLIT, DELTA, BASE)
    diffs, missing = {}, []
    for t in ids:
        for s in SEEDS:
            f = lay.open_(t, s)
            if not f.exists():
                missing.append(f"{t} s{s}")
                continue
            o = json.loads(f.read_text())
            g = lambda arm: o["arms"][arm]["metrics"]["m6_15@unit"]
            diffs.setdefault(t, []).append(g("H12") - g("A0"))
    acc = pd.read_csv(WALK / "train_accepted.csv").set_index("id")
    by_block = {}
    for t, v in diffs.items():                    # block = 1-degree block of the town (sensitivity, block means)
        by_block.setdefault(str(acc.loc[t, "block"]), []).append(float(np.mean(v)))
    st = n_from(diffs)
    bl = None
    if len(by_block) >= 2:
        # block means of town means; the run noise is moved from R = 4 to R = 24 as in the settlement ANOVA:
        # v_b(24) = max(0, var(block means) - s2w * mean_b(1 / (4 n_b))) + s2w * mean_b(1 / (24 n_b))
        from scipy.stats import chi2
        bm = np.array([np.mean(v) for v in by_block.values()])
        nb = np.array([len(v) for v in by_block.values()], float)
        k = len(bm)
        vb = float(bm.var(ddof=1))
        v = max(0.0, vb - st["s2w"] * float(np.mean(1 / (R_PILOT * nb)))) + st["s2w"] * float(np.mean(1 / (24 * nb)))
        f = (k - 1) / float(chi2.ppf(0.20, k - 1))
        bl = {"n": k, "var_block_means_R4": vb, "v24": v, "chi2_factor": f, "v_ucl80": f * v,
              "N": Z * f * v / DELTA_ES ** 2}
    N_train = max(st["N"], bl["N"] if bl else 0.0)
    res = {"rule": "D5 ruling 6 as amended by D4b ruling 5: one-way ANOVA on 22 x 4 paired m6_15@unit differences, "
                   "H1 + H2 - A0 (J, delta = 0); N = max(N_look 44, N_train, 40)",
           "missing": missing, "complete": not missing, "settlements": st, "blocks": bl, "N_train": N_train,
           "N_look": N_LOOK, "N": int(max(math.ceil(N_train), N_LOOK, N_MIN))}
    PILOT.mkdir(parents=True, exist_ok=True)
    (PILOT / "report.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "report"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    return {"run": stage_run, "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
