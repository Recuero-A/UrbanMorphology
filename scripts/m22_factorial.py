"""All-pairs controls study (docs/M22_HEAD2HEAD_PROTOCOL.md §7; implementation fixed in docs/M22_LOG.md
"All-pairs controls study: implementation", 28 Dec 2026, written before any run).

Two-level fractional factorial 2^(10-3), resolution V, 128 setting combinations per town, over the ten car-mode controls:
    A max drive grade 8 / 16 %          B density x 0.5 / x 2          C start default / moved
    D region whole / hexagon            E connect_to real border roads / side midpoints
    F max bend off / 60 deg (frozen street-shape values: penalty 6, switchbacks >= 40 m legs, hook trimming)
    G max path grade 20 / 35 %          H stairs off / on              J guarantee off / on
    K minimum block off / 2,500 m2
A-G full 2^7; generators H = ABCG, J = BCDE, K = ACDF (defining words of length 5, 5, 5, 6, 6, 6, 7: resolution V;
checked in design()). A-F change the local generation (64 generations per town); G-K are pass-level, and in this design
J, K are fixed per generation while G, H take two values (so each generation carries two pass variants).
Towns: E2 fold 0 (30 development towns: 19 E1, 6 train-H, 5 flat), seed 1 -> 1,920 jobs, 3,840 runs.
Each job is an E3 generation (scripts/m22_e3.py run) with this file's settings; results in outputs/m22/factorial.
    python scripts/m22_factorial.py design | list | pending | run JOB | done JOB | all [--workers 8]
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "outputs" / "m22" / "factorial"
os.environ.setdefault("E3_OUT", str(OUT))
FROZEN = json.loads((ROOT / "configs" / "m22_shape_frozen.json").read_text())["shape"]
import m22_e3 as E3  # noqa: E402

FACTORS = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K"]
NAMES = {"A": "max drive grade", "B": "density", "C": "start", "D": "region", "E": "connect_to", "F": "max bend",
         "G": "max path grade", "H": "stairs", "J": "guarantee", "K": "minimum block"}
LEVELS = {"A": ("8 %", "16 %"), "B": ("x 0.5", "x 2"), "C": ("default", "moved"), "D": ("whole", "hexagon"),
          "E": ("real border roads", "side midpoints"), "F": ("off", "60 deg"), "G": ("20 %", "35 %"),
          "H": ("off", "on"), "J": ("off", "on"), "K": ("off", "2,500 m2")}
GENERATORS = {"H": "ABCG", "J": "BCDE", "K": "ACDF"}
SEED = 1


def design():
    """128 x 10 array of -1 / +1 (columns FACTORS); asserts resolution V (all 10 main effects and 45 two-factor
    interactions mutually orthogonal)."""
    base = np.array(list(itertools.product((-1, 1), repeat=7)))            # A..G
    cols = dict(zip("ABCDEFG", base.T))
    for k, w in GENERATORS.items():
        cols[k] = np.prod([cols[c] for c in w], axis=0)
    X = np.stack([cols[f] for f in FACTORS], 1)
    eff = [X[:, i] for i in range(10)] + [X[:, i] * X[:, j] for i, j in itertools.combinations(range(10), 2)]
    M = np.stack(eff, 1)
    G = M.T @ M
    assert (G == np.diag(np.full(len(eff), len(X)))).all(), "design is not resolution V"
    return X


def fold0() -> dict:
    T = json.loads((ROOT / "outputs" / "m22" / "e2" / "towns.json").read_text())
    out = {t["id"]: t["set"] for t in T if t["fold"] == 0}
    assert len(out) == 30, len(out)
    return out


def generations():
    """{gen index 0-63: {"levels": A-F, "variants": {name: (G, H)}, "J": .., "K": ..}} from the design rows."""
    X = design()
    gens = {}
    for row in X:
        lv = dict(zip(FACTORS, row.tolist()))
        gi = int("".join("1" if lv[f] > 0 else "0" for f in "ABCDEF"), 2)
        g = gens.setdefault(gi, {"levels": {f: lv[f] for f in "ABCDEF"}, "J": lv["J"], "K": lv["K"], "variants": {}})
        assert g["J"] == lv["J"] and g["K"] == lv["K"]
        g["variants"][f"G{'+' if lv['G'] > 0 else '-'}H{'+' if lv['H'] > 0 else '-'}"] = (lv["G"], lv["H"])
    assert len(gens) == 64 and all(len(g["variants"]) == 2 for g in gens.values())
    return gens


def setting(gi: int) -> dict:
    g = generations()[gi]
    lv = g["levels"]
    shape = dict(FROZEN) if lv["F"] > 0 else {"max_bend": None}
    shape["min_block"] = FROZEN["min_block"] if g["K"] > 0 else None
    S = {"grade": 16 if lv["A"] > 0 else 8, "dens": "double" if lv["B"] > 0 else "half",
         "shape_cfg": shape, "variants": {}}
    if lv["C"] > 0:
        S["start"] = "mirror"
    if lv["D"] > 0:
        S["region"] = "hex"
    if lv["E"] > 0:
        S["connect"] = "mid"
    for name, (gv, hv) in g["variants"].items():
        S["variants"][name] = dict(stairs=hv > 0, max_path=0.35 if gv > 0 else 0.20, guarantee=g["J"] > 0)
    return S


GENS = generations()
for _gi in GENS:
    E3.SETTINGS[f"fx{_gi:02d}"] = setting(_gi)
_T = fold0()
E3.towns = lambda: _T                    # E3.run checks the town list and records the set


def jobs():
    return [f"{t}__s{SEED}__fx{gi:02d}" for t in _T for gi in sorted(GENS)]


def run_all(workers):
    todo = [j for j in jobs() if not (E3.result_file(j).exists() and E3.valid(E3.result_file(j)))]
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    wf = OUT / "WORKERS"                    # worker count can be changed while running (never above 8)
    while todo or procs:
        if wf.exists():
            try:
                workers = max(0, min(8, int(wf.read_text().strip())))
            except ValueError:
                pass
        while todo and len(procs) < workers:
            j = todo.pop(0)
            procs.append(subprocess.Popen(["nice", "-n", "19", sys.executable, __file__, "run", j], env=env,
                                          stdout=open(logs / f"{j}.log", "w"), stderr=subprocess.STDOUT))
        time.sleep(10)
        procs = [p for p in procs if p.poll() is None]
    (OUT / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print("all done", flush=True)


def main():
    a = sys.argv[1:]
    if a[0] == "design":
        X = design()
        print("resolution V check passed;", X.shape, "rows; generators", GENERATORS)
        for gi in sorted(GENS)[:3]:
            print(f"fx{gi:02d}", json.dumps(setting(gi)))
    elif a[0] == "list":
        print("\n".join(jobs()))
    elif a[0] == "pending":
        print("\n".join(j for j in jobs() if not (E3.result_file(j).exists() and E3.valid(E3.result_file(j)))))
    elif a[0] == "done":
        return 0 if E3.valid(E3.result_file(a[1])) else 1
    elif a[0] == "run":
        return E3.run(a[1])
    elif a[0] == "all":
        w = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
        return run_all(min(w, 8))
    return 0


if __name__ == "__main__":
    sys.exit(main())
