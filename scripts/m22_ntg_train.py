"""M22 head-to-head, NTG-style arm: fine-tune the terrain-blind turtle N0_s0 on the E2 folds 1-4 windows (Task A: every
street a target, no given main roads, no terrain or built-up channel). Draft amendment F; configs/m22_ntg.toml.

    python scripts/m22_ntg_train.py train --seed 0 [--resume latest]                 -> checkpoints/m22/NTG_s0
    python scripts/m22_ntg_train.py train --seed 0 --smoke 1 --smoke-dir DIR          pilot (64 train / 16 val tiles)

Data: the TNgL tiles (data/processed/m22/local_train: items.pkl + tiles/*.npz, built by m22_local_train.py data);
split by town: fold 0 = validation (checkpoint choice by the lowest validation NLL per tile = NTG's own training
objective, B2 item 4), folds 1-4 = training. Training runs scripts/m12_train.py's own main() (recipe, checkpoints,
resume, model selection), with the model initialised from N0_s0 and N0_s0's norm.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np

CFG = ROOT / "configs" / "m22_ntg.toml"
NC = tomllib.loads(CFG.read_text())["ntg"]
DATA = Path(os.environ.get("M22_LOCAL_DATA", ROOT / NC["data_dir"]))


def load_data(dem_variant: str = ""):
    assert dem_variant == "", dem_variant
    import torch
    items = pickle.loads((DATA / "items.pkl").read_bytes())
    vf = NC["val_fold"]
    graphs = {"train": [(w, t, g) for w, t, f, g, _ in items if f != vf],
              "val": [(w, t, g) for w, t, f, g, _ in items if f == vf]}
    towns = {"train": {t for _, t, f, _, _ in items if f != vf}, "val": {t for _, t, f, _, _ in items if f == vf}}
    assert not (towns["train"] & towns["val"])
    terr = {}
    for w, *_ in items:
        d = np.load(DATA / "tiles" / f"{w}.npz")
        terr[w] = {"struct_label": d["struct_label"], "elev": d["elev"], "valid": d["valid"], "water": d["water"]}
    norm = torch.load(ROOT / "checkpoints" / "m12" / NC["init"] / "best.pt", map_location="cpu", weights_only=False)["norm"]
    print(f"[NTG] train {len(graphs['train'])} tiles ({len(towns['train'])} towns), val {len(graphs['val'])} tiles "
          f"({len(towns['val'])} towns)", flush=True)
    return graphs, terr, norm


def init_class():
    import torch
    import m12_train as T

    class InitN0(T.TerrainGraphTurtle):
        """N0_s0 weights (terrain-blind: no channel surgery)."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            ck = torch.load(ROOT / "checkpoints" / "m12" / NC["init"] / "best.pt", map_location="cpu", weights_only=False)
            assert not ck["config"]["terrain"], ck["config"]["terrain"]
            self.load_state_dict(ck["model"])

    return InitN0


def stage_train(a) -> int:
    import torch
    import m12_train as T
    torch.set_num_threads(a.threads)
    name = NC["name"].format(seed=a.seed)
    T.CFG = CFG
    T.load_data = load_data
    T.TerrainGraphTurtle = init_class()
    if a.smoke:
        assert a.smoke_dir
        T.CKPT, T.RUNS = Path(a.smoke_dir) / "checkpoints", Path(a.smoke_dir) / "runs"
    else:
        T.CKPT, T.RUNS = ROOT / NC["checkpoints"], ROOT / NC["runs"]
        if (T.CKPT / name).exists() and not a.resume:
            sys.exit(f"{T.CKPT / name} exists: continue it with --resume latest")
    argv = ["m12_train.py", "--name", name, "--seed", str(a.seed), "--terrain", NC["terrain"], "--warmup",
            str(NC["warmup"])]
    if a.resume:
        argv += ["--resume", a.resume]
    if a.smoke:
        argv += ["--pilot", str(a.smoke)]
    print("[NTG]", " ".join(argv[1:]), "| ckpt", T.CKPT / name, flush=True)
    sys.argv = argv
    return T.main()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train",))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--smoke-dir", default=None)
    ap.add_argument("--threads", type=int, default=4)
    return stage_train(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
