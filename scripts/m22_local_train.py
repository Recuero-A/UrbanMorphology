"""M22: retrain the local-street model to fill in streets between FIXED main roads (TNgL).

Protocol: docs/M22_LOG.md, "Local-street retraining on fixed main roads (protocol, 19 Dec 2026)".

    python scripts/m22_local_train.py data [--workers 12]            tiles of the 141 E2 towns -> data/processed/m22/local_train
    python scripts/m22_local_train.py train --seed 0 [--resume latest]          fine-tune TNg_s0 -> checkpoints/m22/TNgL_s0
    python scripts/m22_local_train.py train --seed 0 --smoke 1 --smoke-dir DIR   pilot (64 train / 16 val tiles)

Data: the kept 512 m windows of every town of outputs/m22/e2/towns.json (train-H, E1 primary, flat; the frozen E2 set,
guarded against the sealed lists by m22_e2_maincost.towns()), their GLO-30 4 m tile + 256 m margin, struct labels
(m20_tng_data rule) and a built-up channel (GHS-BUILT-S 2020 share, bilinear at the 4 m pixel centres). Split by town:
fold val_fold = validation, the other folds = training.
Training runs scripts/m12_train.py's own main() (recipe, checkpoints, resume, model selection on validation NLL)
with: the trace built with ``given`` = the window's main roads (classes 0-1, drawn at time -1, never targets), the
model initialised from TNg_s0 (the built-up channel's first-layer weights start at 0), the TNg_s0 norm.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np

CFG = ROOT / "configs" / "m22_local.toml"
LC = tomllib.loads(CFG.read_text())["local"]
DATA = Path(os.environ.get("M22_LOCAL_DATA", ROOT / LC["data_dir"]))
TILE, M4 = 512.0, 256


# ---------------------------------------------------------------- data
def town_tiles(t: dict) -> list:
    import m22_e2_maincost as E2
    from m20_tng_data import struct_label_from_raster
    real = E2.load_real(t)
    out = []
    (DATA / "tiles").mkdir(parents=True, exist_ok=True)
    for w in real["windows"]:
        if not w["keep"] or not len(w["graph"].edges):
            continue
        f = DATA / "tiles" / f"{w['id']}.npz"
        g = w["graph"]
        if not f.exists():
            gt = np.load(ROOT / w["tile_npz"])
            xs = w["x0"] - 256 + (np.arange(M4) + 0.5) * 4.0
            ys = w["y0"] + TILE + 256 - (np.arange(M4) + 0.5) * 4.0
            built = E2.built_share(real, xs, ys).astype(np.float16)
            lab = struct_label_from_raster(g, gt["water"])
            tmp = f.with_name(f.stem + f".{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, elev=gt["elev"], valid=gt["valid"], water=gt["water"], struct_label=lab, built=built)
            os.replace(tmp, f)
        cls = g.classes()
        out.append((w["id"], t["id"], int(t["fold"]), g, {"n_main": int(np.isin(cls, (0, 1)).sum()),
                                                           "n_local": int(np.isin(cls, (2, 3)).sum())}))
    print(t["id"], t["set"], "fold", t["fold"], len(out), "tiles", flush=True)
    return out


def stage_data(workers: int) -> int:
    from multiprocessing import Pool
    import m22_e2_maincost as E2
    T = E2.towns()
    assert len(T) == 141, len(T)
    with Pool(workers) as p:
        res = p.map(town_tiles, T, chunksize=1)
    items = [x for r in res for x in r]
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "items.pkl").write_bytes(pickle.dumps(items))
    vf = LC["val_fold"]
    tr, va = [x for x in items if x[2] != vf], [x for x in items if x[2] == vf]
    assert not ({x[1] for x in tr} & {x[1] for x in va})
    rep = {"towns": len(T), "tiles": len(items), "train_tiles": len(tr), "val_tiles": len(va),
           "train_towns": len({x[1] for x in tr}), "val_towns": sorted({x[1] for x in va}),
           "tiles_with_mains": sum(x[4]["n_main"] > 0 for x in items),
           "main_edges": sum(x[4]["n_main"] for x in items), "local_edges": sum(x[4]["n_local"] for x in items)}
    (DATA / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "val_towns"}))
    return 0


# ---------------------------------------------------------------- training
def load_data(dem_variant: str = ""):
    assert dem_variant == "m22_local", dem_variant
    import torch
    items = pickle.loads((DATA / "items.pkl").read_bytes())
    vf = LC["val_fold"]
    graphs = {"train": [(w, t, g) for w, t, f, g, _ in items if f != vf],
              "val": [(w, t, g) for w, t, f, g, _ in items if f == vf]}
    assert not ({t for _, t, _ in graphs["train"]} & {t for _, t, _ in graphs["val"]})
    terr = {}
    for w, *_ in items:
        d = dict(np.load(DATA / "tiles" / f"{w}.npz"))
        d["built"] = d["built"].astype(np.float32)
        terr[w] = d
    norm = torch.load(ROOT / "checkpoints" / "m12" / LC["init"] / "best.pt", map_location="cpu", weights_only=False)["norm"]
    print(f"[TNgL] train {len(graphs['train'])} tiles ({len({t for _, t, _ in graphs['train']})} towns), val "
          f"{len(graphs['val'])} tiles ({len({t for _, t, _ in graphs['val']})} towns)", flush=True)
    return graphs, terr, norm


def make_samples(g, d, rng, k, names, norm):
    """m12_train.make_samples with the main roads (classes 0-1) as the given prefix (time -1, never targets)."""
    import m12_train as T
    gk = T.encode(g, d["struct_label"]).transform(k)
    gj = T.jitter(gk, rng)
    given = np.isin(gk.classes() % 4, (0, 1))
    tr = T.make_trace(gj, rng, turtle=True, given=given, clean_nodes=gk.nodes)
    pops, starts = T.pop_samples(tr, turtle=True), T.start_samples(tr)
    code = pops["target_class"]
    pops["target_class"], st = code % 4, code // 4
    pops["target_struct"] = np.where((st == 3) | (np.arange(code.shape[1])[None] >= pops["n_targets"][:, None]), -1, st)
    lay = T.tile_layers(d, k, names, norm)
    pos = tr.g.nodes[tr.pop_node] if len(tr.pop_node) else np.zeros((0, 2))
    pops["tcrops"] = T.terrain_crops(lay, names, pos, T.headings(tr), norm)
    starts["tcanvas"] = np.repeat(T.tile_canvas(lay, names, norm)[None], len(starts["stop"]), 0)
    return pops, starts


def init_class():
    import torch
    import m12_train as T

    class InitTGT(T.TerrainGraphTurtle):
        """TNg_s0 weights; the first conv of the crop / start CNN gets a zero input slice for the built-up channel."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            ck = torch.load(ROOT / "checkpoints" / "m12" / LC["init"] / "best.pt", map_location="cpu", weights_only=False)
            sd = dict(ck["model"])
            for key, at in (("crop_cnn.0.weight", 3 + 3), ("start_cnn.0.weight", 1 + 3)):   # after elev, slope, water
                w = sd[key]
                sd[key] = torch.cat([w[:, :at], torch.zeros_like(w[:, :1]), w[:, at:]], 1)
            self.load_state_dict(sd)

    return InitTGT


def stage_train(a) -> int:
    import torch
    import m12_train as T
    torch.set_num_threads(a.threads)
    name = LC["name"].format(seed=a.seed)
    T.CFG = CFG
    T.load_data = load_data
    T.make_samples = make_samples
    T.TerrainGraphTurtle = init_class()
    if a.smoke:
        assert a.smoke_dir
        T.CKPT, T.RUNS = Path(a.smoke_dir) / "checkpoints", Path(a.smoke_dir) / "runs"
    else:
        T.CKPT, T.RUNS = ROOT / LC["checkpoints"], ROOT / LC["runs"]
        if (T.CKPT / name).exists() and not a.resume:
            sys.exit(f"{T.CKPT / name} exists: continue it with --resume latest")
    argv = ["m12_train.py", "--name", name, "--seed", str(a.seed), "--terrain", LC["terrain"], "--warmup",
            str(LC["warmup"]), "--dem-variant", "m22_local"]
    if a.resume:
        argv += ["--resume", a.resume]
    if a.smoke:
        argv += ["--pilot", str(a.smoke)]
    print("[TNgL]", " ".join(argv[1:]), "| ckpt", T.CKPT / name, flush=True)
    sys.argv = argv
    return T.main()


def runner(a) -> int:
    """m22 runner contract: jobs `data` and `train_s0` (train resumes from its last checkpoint)."""
    if a[0] == "list":
        print(os.environ.get("LOCAL_JOB", "data"))
        return 0
    if a[0] == "done":
        if a[1] == "data":
            return 0 if (DATA / "report.json").exists() else 1
        return 0 if (ROOT / LC["runs"] / LC["name"].format(seed=0) / "summary.json").exists() else 1
    if a[0] == "run":
        if a[1] == "data":
            return stage_data(int(os.environ.get("LOCAL_WORKERS", "12")))
        ns = argparse.Namespace(seed=0, smoke=0, smoke_dir=None, threads=4,
                                resume="latest" if (ROOT / LC["checkpoints"] / LC["name"].format(seed=0)).exists() else None)
        return stage_train(ns)
    return 0


def main() -> int:
    if sys.argv[1] in ("list", "done", "run", "summarize"):
        return runner(sys.argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("data", "train"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--smoke-dir", default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    return stage_data(a.workers) if a.stage == "data" else stage_train(a)


if __name__ == "__main__":
    sys.exit(main())
