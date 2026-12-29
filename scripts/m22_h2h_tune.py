"""M22 head-to-head, Task A: tuning of the baseline arms (docs/M22_HEAD2HEAD_PROTOCOL.md §4.5 as amended by §12, D4 / D6).

Stage 1: every configuration of configs/m22_h2h_grids.json at knob x1, seed 1, on the 6 tuning towns
(configs/m22_h2h_tuning_towns.txt). Stage 2: the 3 configurations with the lowest mean "+ shared pass" composite run the
other 4 knob settings (x0.5, x0.75, x1.5, x2). Selection: per town, the composite interpolated at the town's real
junctions / km2 between the two bracketing knob settings (nearest setting when the sweep does not bracket; M20 D4b);
lowest mean over the towns; ties -> lower configuration index. The winner's sweep is the bracketing check (D3).
Failures (D6): a run that crashes or exceeds its time limit (2 h; A0 4 h) is retried once with the same seed; a second
failure, or a pass output with no drivable edge, is a failed run (a failure record is written). A configuration with a
failed run on any town is ineligible; a town where every configuration failed is dropped from that arm's selection
(reported); if no configuration is eligible, C1 is used and flagged.

    python scripts/m22_h2h_tune.py jobs stage1 [ARM ...]      # print job ids (arm|town|seed|knob|cfg)
    python scripts/m22_h2h_tune.py jobs stage2 ARM            # after stage 1 of ARM is complete
    python scripts/m22_h2h_tune.py jobs seed2 [ARM ...]       # C1 with seed 2 (seed spread, D4)
    python scripts/m22_h2h_tune.py pool JOBFILE               # run a job list; worker count from OUT/WORKERS (0 = wait)
    python scripts/m22_h2h_tune.py select ARM                 # stage-2 selection and the bracketing report
    python scripts/m22_h2h_tune.py manifest                   # freeze the environment record (D6)
Output: outputs/m22/h2h/tuning/ (results as scripts/m22_h2h.py writes them, failures/, selection_<arm>.json).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("H2H_TUNE_OUT", ROOT / "outputs" / "m22" / "h2h" / "tuning"))
GRIDS = ROOT / "configs" / "m22_h2h_grids.json"
TOWNS = ROOT / "configs" / "m22_h2h_tuning_towns.txt"
KNOBS = (0.5, 0.75, 1.0, 1.5, 2.0)
LIMIT_S = {"learned_A0": 4 * 3600, "ntg": 4 * 3600}
DEFAULT_LIMIT_S = 2 * 3600
PY = sys.executable


def towns():
    return [l.strip() for l in TOWNS.read_text().splitlines() if l.strip() and not l.startswith("#")]


GRIDS2 = ROOT / "configs" / "m22_h2h_grids2.json"      # arms declared after the first freeze (amendment F)


GRIDS_OURS = ROOT / "configs" / "m22_h2h_grids_ours.json"   # ours' equal tuning (amendment H)


def grid(arm):
    if arm == "ours":
        return {k: v for k, v in json.loads(GRIDS_OURS.read_text()).items() if not k.startswith("_")}
    G = json.loads(GRIDS.read_text())
    return G[arm] if arm in G else {k: v for k, v in json.loads(GRIDS2.read_text())[arm].items()}


def rfile(arm, sid, seed, knob, cfg):
    return OUT / arm / f"{sid}__s{seed}__k{knob:g}__{cfg}.json.gz"


def ffile(arm, sid, seed, knob, cfg):
    return OUT / "failures" / arm / f"{sid}__s{seed}__k{knob:g}__{cfg}.json"


def load(arm, sid, seed, knob, cfg):
    import gzip
    f = rfile(arm, sid, seed, knob, cfg)
    if f.exists():
        r = json.load(gzip.open(f))
        drv = r["shared"]["controls"].get("drivable_pieces", 1)
        km = r["shared"]["gen"].get("km", 0.0)
        if km <= 0 or drv == 0:
            return {"failed": "empty pass output"}
        return r
    if ffile(arm, sid, seed, knob, cfg).exists():
        return json.loads(ffile(arm, sid, seed, knob, cfg).read_text())
    return None


def stage1(arms):
    return [f"{a}|{t}|1|1|{c}" for a in arms for c in grid(a) for t in towns()]


def mean_composite(arm, cfg, knob=1.0):
    vals, failed = [], []
    for t in towns():
        r = load(arm, t, 1, knob, cfg)
        if r is None:
            return None, None
        if "failed" in r:
            failed.append(t)
        else:
            vals.append(r["shared"]["composite"])
    return (float(np.mean(vals)) if vals else None), failed


def top3(arm):
    rows = []
    for k, cfg in enumerate(grid(arm)):
        m, failed = mean_composite(arm, cfg)
        if m is None and failed is None:
            raise SystemExit(f"stage 1 of {arm} is not complete ({cfg})")
        rows.append((cfg, k, m, failed))
    elig = [r for r in rows if not r[3] and r[2] is not None]
    elig.sort(key=lambda r: (r[2], r[1]))
    return [r[0] for r in elig[:3]], rows


def stage2(arm):
    best, _ = top3(arm)
    return [f"{arm}|{t}|1|{k:g}|{c}" for c in best for k in KNOBS if k != 1.0 for t in towns()]


def interp(sweep, target):
    """sweep: [(junctions/km2, composite)] over knob settings; the composite at the target junction density by linear
    interpolation between the two bracketing settings (sorted by density), else the nearest setting (flagged)."""
    s = sorted(sweep)
    x = np.array([a for a, _ in s]); y = np.array([b for _, b in s])
    if target < x[0] or target > x[-1]:
        return float(y[0] if target < x[0] else y[-1]), False
    return float(np.interp(target, x, y)), True


def select(arm):
    best, rows = top3(arm)
    T = towns()
    res, reach = {}, {}
    for c in best:
        per, ok_all = {}, True
        for t in T:
            sweep, real = [], None
            for k in KNOBS:
                r = load(arm, t, 1, k, c)
                if r is None:
                    raise SystemExit(f"stage 2 of {arm} is not complete ({c}, {t}, x{k:g})")
                if "failed" in r:
                    ok_all = False
                    continue
                real = r["real"]["junctions_per_km2"]
                sweep.append((r["shared"]["gen"].get("junctions_per_km2", 0.0), r["shared"]["composite"]))
            if sweep:
                per[t] = interp(sweep, real)
        res[c] = {"eligible": ok_all, "per_town": {t: v[0] for t, v in per.items()},
                  "bracketed": {t: v[1] for t, v in per.items()},
                  "mean": float(np.mean([v[0] for v in per.values()])) if per else None}
    elig = [c for c in best if res[c]["eligible"] and res[c]["mean"] is not None]
    order = {c: k for k, c in enumerate(grid(arm))}
    win = min(elig, key=lambda c: (res[c]["mean"], order[c])) if elig else "C1"
    out = {"arm": arm, "stage1": [{"cfg": r[0], "mean_composite_x1": r[2], "failed_towns": r[3]} for r in rows],
           "top3": best, "stage2": res, "winner": win, "flag": "" if elig else "no eligible configuration: C1 used",
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / f"selection_{arm}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("arm", "top3", "winner", "flag")}, indent=1))
    return 0


def run_job(job):
    arm, sid, seed, knob, cfg = job.split("|")
    knob = float(knob)
    if rfile(arm, sid, int(seed), knob, cfg).exists() or ffile(arm, sid, int(seed), knob, cfg).exists():
        return None
    env = {**os.environ, "H2H_OUT": str(OUT), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1"}
    cmd = ["nice", "-n", "19", PY, str(ROOT / "scripts" / "m22_h2h.py"), "run", arm, sid, seed, f"{knob:g}", cfg]
    log = OUT / "logs" / f"{arm}__{sid}__s{seed}__k{knob:g}__{cfg}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env, cwd=ROOT)


TOTAL_CAP = int(os.environ.get("H2H_TOTAL_CAP", "8"))     # all of this user's CPU-bound jobs together (server rule)
BUSY = r"m22_factorial.py run|m22_h2h.py run|m22_gu_repro.py (train|test|score)|m22_vectorise_check.py"


def busy() -> int:
    import getpass
    r = subprocess.run(["pgrep", "-u", getpass.getuser(), "-f", BUSY], capture_output=True, text=True)
    return len(r.stdout.split())


def pool(jobfile):
    jobs = [l.strip() for l in Path(jobfile).read_text().splitlines() if l.strip()]
    wf = OUT / "WORKERS"
    if not wf.exists():
        wf.write_text("0\n")
    tries = {j: 0 for j in jobs}
    todo, procs = list(jobs), {}
    while todo or procs:
        workers = max(0, min(8, int(wf.read_text().strip() or 0)))
        for j, (p, t0) in list(procs.items()):
            arm = j.split("|")[0]
            lim = LIMIT_S.get(arm, DEFAULT_LIMIT_S)
            if p.poll() is None and time.time() - t0 < lim:
                continue
            reason = None
            if p.poll() is None:
                p.kill(); p.wait(); reason = f"time limit {lim} s"
            elif p.returncode != 0:
                reason = f"exit code {p.returncode}"
            del procs[j]
            if reason:
                tries[j] += 1
                a, s_, sd, k, c = j.split("|")
                if tries[j] < 2:
                    todo.insert(0, j)                     # one retry with the same seed
                else:
                    f = ffile(a, s_, int(sd), float(k), c)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps({"failed": reason, "job": j, "tries": tries[j],
                                             "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
        while todo and len(procs) < workers and busy() < TOTAL_CAP:
            j = todo.pop(0)
            p = run_job(j)
            if p is not None:
                procs[j] = (p, time.time())
        time.sleep(10)
    (OUT / f"DONE_{Path(jobfile).stem}").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    return 0


def manifest():
    """The environment record frozen at the first tuning run (D6): any change before the confirmation run is an
    amendment."""
    import importlib.metadata as md
    import platform
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
           "python": platform.python_version(),
           "packages": sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions())}
    for name, cmd in (("R", ["Rscript", "-e", 'cat(R.version.string, "; leastcostpath", as.character(packageVersion('
                              '"leastcostpath")), "; terra", as.character(packageVersion("terra")), "; sf", '
                              'as.character(packageVersion("sf")))']), ("node", ["node", "--version"])):
        try:
            rec[name] = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception as e:                            # recorded, not fatal
            rec[name] = f"unavailable ({type(e).__name__})"
    import hashlib
    rec["files_md5"] = {p: hashlib.md5((ROOT / p).read_bytes()).hexdigest() for p in (
        "scripts/m22_h2h.py", "scripts/m22_h2h_tune.py", "scripts/m22_hier.py", "scripts/m22_e3.py",
        "scripts/m22_vectorise_check.py", "scripts/m18_external.py", "scripts/m18_ext_leastcostpath.R",
        "scripts/m18_citygen/runner.ts", "scripts/m18_citygen/generate_pm.ts",
        "src/urbanmorph/graphs/procedural_terrain.py", "src/urbanmorph/graphs/field_tracer.py",
        "src/urbanmorph/graphs/main_roads.py", "configs/m22_h2h_grids.json", "configs/m22_h2h_tuning_towns.txt")}
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "environment.json"
    if f.exists():
        old = json.loads(f.read_text())
        diff = sorted(set(old["packages"]) ^ set(rec["packages"]))
        print("environment differs from the frozen record:" if diff or old.get("R") != rec["R"] else
              "environment matches the frozen record", diff[:20])
        return 1 if diff else 0
    f.write_text(json.dumps(rec, indent=1))
    print("frozen", f)
    return 0


def main():
    a = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    if a[0] == "jobs":
        arms = a[2:] or [k for k in json.loads(GRIDS.read_text()) if not k.startswith("_")]
        if a[1] == "stage1":
            js = stage1(arms)
        elif a[1] == "seed2":                             # D4: C1 with seed 2 on the tuning towns (seed spread)
            js = [f"{x}|{t}|2|1|C1" for x in arms for t in towns()]
        else:
            js = stage2(a[2])
        print("\n".join(js))
        return 0
    if a[0] == "pool":
        return pool(a[1])
    if a[0] == "select":
        return select(a[1])
    if a[0] == "manifest":
        return manifest()
    return 1


if __name__ == "__main__":
    sys.exit(main())
