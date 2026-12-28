"""All-pairs controls study: post-hoc rerun after the two generator fixes of 29 Dec 2026 (docs/M22_LOG.md; labelled
post hoc, the pre-registered reading stays the one on the original results).

  jobs     -> outputs/m22/factorial_posthoc/jobs.txt: (a) the 20 generations the main-road check refused, (b) every
              generation whose original result has no main road (the start-point fault lives there), (c) an
              identity sample of 16 generations with main roads (2 from each refused town + 8 others, fixed seed):
              their results must be unchanged
  pool     run them (E3_OUT = outputs/m22/factorial_posthoc), nice 19, one thread each
  compare  per job: changed / unchanged against the original result (volatile fields ignored)

    python scripts/m22_factorial_posthoc.py jobs
    python scripts/m22_factorial_posthoc.py pool [WORKERS]
    python scripts/m22_factorial_posthoc.py compare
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
ORIG = ROOT / "outputs" / "m22" / "factorial"
OUT = ROOT / "outputs" / "m22" / "factorial_posthoc"
VOLATILE = {"seconds", "utc", "host", "code_md5", "versions", "gen_seconds", "t_mains", "t_local", "t_pass", "timing",
            "md5", "sec", "mains_s", "locals_s", "pass_s"}


def jobs():
    import pandas as pd
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import m22_factorial as FX
    df = pd.read_csv(ORIG / "summary" / "factorial_runs.csv")
    have = set(zip(df.town, df.gen))
    refused = [(t, g) for t in FX._T for g in sorted(FX.GENS) if (t, g) not in have]
    nomain = sorted(set(zip(df[df.mains_km == 0].town, df[df.mains_km == 0].gen)))
    withm = sorted(set(zip(df[df.mains_km > 0].town, df[df.mains_km > 0].gen)))
    rng = np.random.default_rng(20261229)
    ident = []
    for t in sorted({t for t, _ in refused}):
        c = [x for x in withm if x[0] == t]
        ident += [c[i] for i in sorted(rng.choice(len(c), 2, replace=False))]
    rest = [x for x in withm if x[0] not in {t for t, _ in refused}]
    ident += [rest[i] for i in sorted(rng.choice(len(rest), 8, replace=False))]
    name = lambda t, g: f"{t}__s{FX.SEED}__fx{g:02d}"
    rows = ([("refused", name(*x)) for x in refused] + [("no_mains", name(*x)) for x in nomain]
            + [("identity", name(*x)) for x in ident])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "jobs.txt").write_text("".join(f"{k}\t{j}\n" for k, j in rows))
    print({k: sum(1 for r in rows if r[0] == k) for k in ("refused", "no_mains", "identity")})


def pool(workers):
    rows = [l.split("\t") for l in (OUT / "jobs.txt").read_text().splitlines() if l.strip()]
    todo = [j for _, j in rows if not (OUT / "results" / f"{j}.json.gz").exists()]
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "E3_OUT": str(OUT), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1"}
    procs = []
    while todo or procs:
        while todo and len(procs) < workers:
            j = todo.pop(0)
            procs.append(subprocess.Popen(["nice", "-n", "19", sys.executable, str(ROOT / "scripts" / "m22_factorial.py"),
                                           "run", j], env=env, cwd=ROOT,
                                          stdout=open(OUT / "logs" / f"{j}.log", "w"), stderr=subprocess.STDOUT))
        time.sleep(10)
        procs = [p for p in procs if p.poll() is None]
    (OUT / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _diff(a, b, path="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k} (only in {'new' if k in b else 'original'})")
            else:
                _diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (u, v) in enumerate(zip(a, b)):
            _diff(u, v, f"{path}[{i}]", out)
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and a != a and b != b):   # NaN == NaN here
        out.append(path)
    return out


def compare():
    rows = [l.split("\t") for l in (OUT / "jobs.txt").read_text().splitlines() if l.strip()]
    res = []
    for kind, j in rows:
        fn, fo = OUT / "results" / f"{j}.json.gz", ORIG / "results" / f"{j}.json.gz"
        if not fn.exists():
            log = (OUT / "logs" / f"{j}.log")
            res.append({"kind": kind, "job": j, "status": "no result",
                        "log": log.read_text().strip().splitlines()[-1] if log.exists() else ""})
            continue
        if not fo.exists():
            res.append({"kind": kind, "job": j, "status": "new (originally refused)"})
            continue
        a = _strip(json.loads(gzip.decompress(fo.read_bytes())))
        b = _strip(json.loads(gzip.decompress(fn.read_bytes())))
        d = _diff(a, b)
        res.append({"kind": kind, "job": j, "status": "unchanged" if not d else "changed", "n_diff": len(d),
                    "first_diffs": d[:12]})
    (OUT / "compare.json").write_text(json.dumps(res, indent=1))
    from collections import Counter
    print(json.dumps({k: dict(Counter(r["status"] for r in res if r["kind"] == k))
                      for k in ("refused", "no_mains", "identity")}, indent=1))
    for r in res:
        if r["kind"] == "identity" and r["status"] != "unchanged":
            print("IDENTITY BROKEN:", r)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "jobs":
        jobs()
    elif a[0] == "pool":
        pool(int(a[1]) if len(a) > 1 else 4)
    elif a[0] == "compare":
        compare()
