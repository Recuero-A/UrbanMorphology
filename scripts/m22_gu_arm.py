"""M22 head-to-head, Task A arm "Gu 2024 architecture, model-4 inputs, retrained" (amendment B2; docs/M22_LOG.md,
"methods review of amendment B and revised amendment B2", items 3-7; reproduction: "Gu 2024 reproduction").

Model: Gu et al. 2024's conditional DDPM (their U-Net, models.Unet, and beta schedule, utils.linear_beta_schedule,
imported at run time from the extracted release, env GU_CODE; never copied into this repository): T = 1000 linear
betas, epsilon prediction, Huber loss, Adam lr 1e-3, batch 32, channel width 128, dim_mults (1, 2, 4), context channels
concatenated at the input (as scripts/m22_gu_repro.py, whose model-5 reproduction matched the paper).
Context (uint8, 4 channels, the model4_ours reduction of the reproduction): built-up share (GHS-BUILT-S; zero in
pretraining, as TNg_s0 -> TNgL), water, elevation normalised per tile (min-max), slope (|grad| on the 8 m grid,
clipped at 1 = 100 %). Target: the drivable streets (classes 0-2; class 3 = minor / pedestrian is not drawn) rasterised
at 8 m by the shared rasteriser (urbanmorph.graphs.vectorise.rasterise, 1 px lines), as in the vectoriser check.

Data (B2 item 3; the same corpus as TNg_s0 + folds 1-4, as TNgL):
  * pretraining: the M12 development tiles of data/processed/m12/graphs3d.pkl (train; val + val_t for checkpoint
    choice, as TNg_s0), 512 m street tiles at 8 m = 64 px, GLO-30 elevation (data/processed/m18/terrain_glo30); the
    212 Japanese training tiles have no DEM and are left out (B2 item 3). The M12 test split is not in that file and
    is never read. Fully convolutional U-Net: pretrained at 64 px (the corpus tile size), fine-tuned and sampled at
    256 px (B2 item 5).
  * fine-tuning: the E2 towns (outputs/m22/e2/towns.json; frozen, guarded); folds 1-4 = training, 2,048 m crops at
    origins on a 512 m grid inside each town domain (crops with a complete DEM), of which `select` keeps those whose
    centre lies inside the town polygon (1,616 crops, median 11 per town); the E0 crop of each fold-0 town =
    validation (checkpoint choice by pixel F1, B2 item 4, as TNgL chose its checkpoint on fold 0).
  * guards: every town passes m22_hier.guard_train and is refused if it is in the sealed lists (dev / hold / study),
    the 33 confirmation towns (configs/m22_confirmation_ids.txt), or not an E2 town; M12 tiles must come from the
    train / val / val_t splits of the 9 + 1 M12 cities.
Training (protocol §4.6 + B2 item 4): one epoch = every training sample under each of the 8 symmetries once; after
each epoch, pixel F1 (their assess.py: binarise > 127, per tile, averaged) on the validation tiles with full 1,000-step
ancestral sampling and a fixed noise seed; stop after 5 epochs without improvement, at most 60 epochs; best.pt = best
validation F1. GPU-seconds (wall x GPUs) are logged per epoch. Fine-tuning runs data-parallel on 4 V100s with
GU_ACCUM=2 (batch 32 = 4 GPUs x 2 micro-batches of 4; the same gradient), since 8 per GPU at 256 px does not fit.
Sampling (arm): context from the h2h inputs (z8, w8, built-up x knob, clipped to 1), Gu's ancestral sampler, raster ->
shared vectoriser (setting of the vectoriser check D: closing 2 px, no spur pruning, Douglas-Peucker 4 m, threshold
0.5, min 4 px) -> class-less graph (class 2; m22_h2h applies the B2 item 7 / D9 class rule). Noise seed = sha256 of
"<town>|<seed>", the same for every knob and configuration of a town and seed (common random numbers).

    python scripts/m22_gu_arm.py prep pretrain                 (CPU venv)  -> data/processed/m22/gu_arm/pretrain.npz
    python scripts/m22_gu_arm.py prep finetune [--workers 6]   (CPU venv)  -> data/processed/m22/gu_arm/finetune/<town>.npz
    python scripts/m22_gu_arm.py select                        (CPU venv)  -> data/processed/m22/gu_arm/finetune_select.json
    CUDA_VISIBLE_DEVICES=0 <gpu venv> scripts/m22_gu_arm.py train pretrain [--smoke]
    CUDA_VISIBLE_DEVICES=0,1,2,3 <gpu venv> scripts/m22_gu_arm.py train finetune [--smoke]
    <gpu venv> scripts/m22_gu_arm.py raster IN.npz OUT.npz                       (called by arm_gu)
    python scripts/m22_gu_arm.py h2h TOWN SEED KNOB [CFG]      (CPU venv) m22_h2h.run with the arm registered as "gu"
Outputs: outputs/m22/h2h/gu_arm/<phase>/ (train_log.json, best.pt, last.pt, report.json).
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
EXT = Path(os.environ.get("GU_EXT", "/media/sdd6/antonio_urbanmorph/external"))
GU_CODE = Path(os.environ.get("GU_CODE", EXT / "gu2024_code_only" / "diffusion-road-dev"))
GPU_PY = os.environ.get("GU_GPU_PY", "/media/sdd6/antonio_urbanmorph/venv-gpu/bin/python")
DATA = Path(os.environ.get("GU_DATA_DIR", ROOT / "data" / "processed" / "m22" / "gu_arm"))
OUT = Path(os.environ.get("GU_OUT", ROOT / "outputs" / "m22" / "h2h" / "gu_arm"))
M12_GRAPHS = ROOT / "data" / "processed" / "m12" / "graphs3d.pkl"
M12_TERRAIN = ROOT / "data" / "processed" / "m18" / "terrain_glo30"
M12_CITIES = {"ESP_BCN", "ESP_MAD", "ESP_VLC", "USA_LAX", "USA_CHI", "USA_NYC", "USA_SAN", "JPN_NGO", "JPN_TYO", "JPN_OSA"}
GRIDS_GU = ROOT / "configs" / "m22_h2h_grids_gu.json"   # declared before tuning (not yet written)
T, BATCH, LR, SEED, DIM = 1000, 32, 1e-3, 0, 128
ACCUM = int(os.environ.get("GU_ACCUM", "1"))   # gradient accumulation: BATCH = ACCUM equal micro-batches (same gradient)
MAX_EPOCHS, PATIENCE = 60, 5
MIN_EPOCHS = int(os.environ.get("GU_MIN_EPOCHS", "0"))   # amendment G2: Gu's published recipe (50 epochs) as the minimum
VAL_EVERY = int(os.environ.get("GU_VAL_EVERY", "1"))     # G2: validate every k epochs before MIN_EPOCHS - 1, every epoch after
CLIP = float(os.environ.get("GU_CLIP", "0"))             # amendment G3: gradient-norm clipping (0 = off, as Gu's code)
BAND = tuple(float(v) for v in os.environ.get("GU_SHARE_BAND", "0,inf").split(","))   # G3: best.pt only from epochs whose
#   generated road share lies within [lo, hi] x the real share (all-road output scores pixel F1 2p / (1 + p) = 0.18)
DIVERGE = float(os.environ.get("GU_DIVERGE", "0"))       # G3: stop when an epoch's mean loss > DIVERGE x the lowest so far
RES, CROP, TILE, STEP = 8.0, 2048.0, 512.0, 512.0
CHANNELS = ("built", "water", "dem", "slope")
VEC = dict(threshold=0.5, close_px=2, spur_m=0.0, dp_m=4.0)       # vectoriser check D (outputs/m22/h2h/vectorise_check_D)


def md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def h8(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- inputs shared by data, training and sampling
def context(z8, w8, built) -> np.ndarray:
    """uint8 (4, n, n): built-up share, water, elevation min-max per tile, slope (clipped at 1); row 0 north."""
    z = np.asarray(z8, float)
    gy, gx = np.gradient(z, RES)
    lo, hi = float(z.min()), float(z.max())
    dem = (z - lo) / (hi - lo) if hi > lo else np.zeros_like(z)
    ch = [np.clip(np.asarray(built, float), 0, 1), np.asarray(w8, float), dem, np.clip(np.hypot(gx, gy), 0, 1)]
    return np.round(np.stack(ch) * 255).astype(np.uint8)


def sym(a, k):
    """The k-th of the 8 symmetries (k = 0..7) on the last two axes."""
    a = np.rot90(a, k % 4, axes=(-2, -1))
    return a[..., ::-1] if k >= 4 else a


# ---------------------------------------------------------------- guards
def sealed() -> set:
    import m22_e2_maincost as E2
    conf = {l.strip() for l in (ROOT / "configs" / "m22_confirmation_ids.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")}
    return E2.sealed_ids() | conf


def guard_town(sid: str, bad: set):
    import m22_hier as H
    if sid in bad:
        raise SystemExit(f"refused: {sid} is sealed")
    if H.e2_town(sid) is None:
        raise SystemExit(f"refused: {sid} is not an E2 town")
    H.guard_train(sid)


def guard_m12(tid: str, split: str):
    if split not in ("train", "val", "val_t"):
        raise SystemExit(f"refused: M12 split {split}")
    if "_".join(tid.split("_")[:2]) not in M12_CITIES:
        raise SystemExit(f"refused: {tid} is not an M12 development tile")


# ---------------------------------------------------------------- data
def prep_pretrain() -> int:
    import urbanmorph.graphs.main_roads as MR
    from urbanmorph.graphs.vectorise import rasterise
    G = pickle.loads(M12_GRAPHS.read_bytes())
    assert set(G) == {"train", "val", "val_t"}, set(G)
    out = {}
    rep = {"left_out_no_dem": {}, "class3_edge_share": {}}
    for part, items in (("train", [(s, x) for x in G["train"] for s in ["train"]]),
                        ("val", [(s, x) for s in ("val", "val_t") for x in G[s]])):
        ids, Y, C = [], [], []
        n3 = ne = 0
        for split, (tid, _city, g) in items:
            guard_m12(tid, split)
            f = M12_TERRAIN / f"{tid}.npz"
            d = np.load(f) if f.exists() else None
            if d is None or not d["valid"].all():
                k = "_".join(tid.split("_")[:2])
                rep["left_out_no_dem"][k] = rep["left_out_no_dem"].get(k, 0) + 1
                continue
            z8, w8 = MR.grid_from_domain(d["elev"], d["water"], TILE)
            cls = np.asarray(g.edge_class, int) % 4
            E = np.asarray(g.edges, int).reshape(-1, 2)
            n3, ne = n3 + int((cls == 3).sum()), ne + len(cls)
            road = rasterise(np.asarray(g.nodes, float), E[cls != 3], TILE, RES)
            ids.append(tid)
            Y.append((road * 255).astype(np.uint8)[None])
            C.append(context(z8, w8, np.zeros_like(z8)))
        out[part] = (ids, np.stack(Y), np.stack(C))
        rep["class3_edge_share"][part] = n3 / max(ne, 1)
        rep[f"{part}_tiles"] = len(ids)
        rep[f"{part}_road_share"] = float((np.stack(Y) > 127).mean())
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "pretrain.npz", **{f"{p}_{k}": v for p, (i, y, c) in out.items()
                                                  for k, v in (("ids", np.array(i)), ("road", y), ("ctx", c))})
    rep.update(graphs_md5=md5(M12_GRAPHS), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (DATA / "pretrain_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


def town_crops(t: dict) -> dict:
    import m22_e0_diagnosis as E0
    import m22_hier as H
    import urbanmorph.graphs.main_roads as MR
    from urbanmorph.graphs.vectorise import rasterise
    sid = t["id"]
    f = DATA / "finetune" / f"{sid}.npz"
    if f.exists():
        z = np.load(f)
        return {"town": sid, "fold": int(t["fold"]), "crops": int(len(z["road"])), "cached": True}
    guard_town(sid, sealed())
    real, site, dom0, (ox0, oy0) = H.crop_inputs(sid)
    L = float(real["L"])
    g = real["vehicular"]["native"]
    N, E = np.asarray(g.nodes, float), np.asarray(g.edges, int).reshape(-1, 2)
    drv = np.asarray(g.edge_class, int) % 4 != 3
    if int(t["fold"]) == 0:
        origins = [(ox0, oy0)]
    else:
        offs = np.arange(0.0, L - CROP + 1, STEP)
        origins = [(float(x), float(y)) for y in offs for x in offs]
    big = site.domain() if int(t["fold"]) != 0 else None
    Y, C, O, B = [], [], [], []
    for ox, oy in origins:
        dom = dom0 if big is None else E0.crop_domain(big, L, ox, oy)
        if int(t["fold"]) != 0 and not dom["valid"].all():
            continue
        z8, w8 = MR.grid_from_domain(dom["elev"], dom["water"], CROP)
        built = H.density_grid(real, ox, oy, z8.shape[0])
        road = rasterise(N - [ox, oy], E[drv], CROP, RES)
        Y.append((road * 255).astype(np.uint8)[None])
        C.append(context(z8, w8, built))
        O.append((ox, oy))
        B.append(float(built.mean()))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{sid}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, road=np.stack(Y), ctx=np.stack(C), origins=np.array(O), fold=int(t["fold"]))
    os.replace(tmp, f)
    print(sid, "fold", t["fold"], len(Y), "crops", flush=True)
    return {"town": sid, "fold": int(t["fold"]), "crops": len(Y), "built_mean": float(np.mean(B)) if B else 0.0}


def prep_finetune(workers: int, only: list | None = None) -> int:
    from multiprocessing import Pool
    import m22_e2_maincost as E2
    T_ = E2.towns()
    assert len(T_) == 141, len(T_)
    if only:
        T_ = [t for t in T_ if t["id"] in only]
    bad = sealed()
    assert not ({t["id"] for t in T_} & bad), "sealed town in the E2 list"
    with Pool(workers) as p:
        rep = p.map(town_crops, T_, chunksize=1)
    s = {"towns": len(rep), "train_towns": sum(r["fold"] != 0 for r in rep), "val_towns": sum(r["fold"] == 0 for r in rep),
         "train_crops": sum(r["crops"] for r in rep if r["fold"] != 0),
         "val_crops": sum(r["crops"] for r in rep if r["fold"] == 0), "per_town": rep,
         "only": only, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (DATA / "finetune_report.json").write_text(json.dumps(s, indent=1))     # a later full run rewrites it
    print(json.dumps({k: v for k, v in s.items() if k != "per_town"}))
    return 0


def select_crops() -> int:
    """Training crops kept for fine-tuning (fixed 29 Dec, before fine-tuning, after seeing only the crop counts per
    town: 25 for a 4,096 m domain, 169 for an 8,192 m one): a crop is kept when its centre lies inside the town polygon,
    i.e. a crop like the evaluation crop (centred on the town, town plus surroundings), mirroring TNgL's windows inside
    the town (>= 70 % of the window in the polygon); a town with no such crop keeps the crop whose centre is nearest the
    polygon centroid. Fold-0 validation crops (the E0 crops) are all kept. -> data/processed/m22/gu_arm/finetune_select.json"""
    import shapely
    import m22_e2_maincost as E2
    rep = json.loads((DATA / "finetune_report.json").read_text())
    assert rep["towns"] == 141 and not rep.get("only"), "the full fine-tuning prep has not finished"
    T_ = {t["id"]: t for t in E2.towns()}
    keep, rows = {}, []
    for r in rep["per_town"]:
        z = np.load(DATA / "finetune" / f"{r['town']}.npz")
        O = z["origins"]
        if int(z["fold"]) == 0:
            keep[r["town"]] = list(range(len(O)))
            continue
        poly = E2.load_real(T_[r["town"]])["polygon"]
        cen = O + CROP / 2
        inside = [k for k, (x, y) in enumerate(cen) if poly.contains(shapely.Point(x, y))]
        if not inside:
            c = np.array(poly.centroid.coords[0])
            inside = [int(np.argmin(np.hypot(*(cen - c).T)))]
        keep[r["town"]] = inside
        rows.append(len(inside))
    out = {"rule": select_crops.__doc__.split("->")[0].strip(), "keep": keep,
           "train_crops": int(sum(rows)), "train_towns": len(rows), "per_town_min_median_max":
           [int(np.min(rows)), float(np.median(rows)), int(np.max(rows))],
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (DATA / "finetune_select.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "keep"}, indent=1))
    return 0


def load_phase(phase: str, smoke: bool):
    if phase == "pretrain":
        z = np.load(DATA / "pretrain.npz")
        tr = (z["train_road"], z["train_ctx"])
        va = (z["val_road"], z["val_ctx"])
    else:
        rep = json.loads((DATA / "finetune_report.json").read_text())
        sel = None
        if not smoke:
            sel = json.loads((DATA / "finetune_select.json").read_text())["keep"]     # required for the real run
        parts = {0: ([], []), 1: ([], [])}
        for r in rep["per_town"]:
            z = np.load(DATA / "finetune" / f"{r['town']}.npz")
            k = 0 if int(z["fold"]) == 0 else 1
            idx = np.arange(len(z["road"])) if sel is None else np.array(sel[r["town"]], int)
            parts[k][0].append(z["road"][idx]); parts[k][1].append(z["ctx"][idx])
        tr = (np.concatenate(parts[1][0]), np.concatenate(parts[1][1]))
        va = (np.concatenate(parts[0][0]), np.concatenate(parts[0][1]))
    if smoke:
        rng = np.random.default_rng(0)
        i, j = rng.choice(len(tr[0]), min(64, len(tr[0])), replace=False), np.arange(min(4, len(va[0])))
        tr, va = (tr[0][i], tr[1][i]), (va[0][j], va[1][j])
    return tr, va


# ---------------------------------------------------------------- model (their code, imported at run time)
SDPA = os.environ.get("GU_SDPA", "0") == "1"      # off: no memory or time gain measured (29 Dec); their exact code path


def fused_attention(gm):
    """Their models.Attention (full softmax attention at the bottleneck) computed with torch's fused
    scaled_dot_product_attention: the same mathematics (softmax(q k^T * scale) v), without materialising the
    4,096 x 4,096 attention matrix at 256 px; patched in this process only, their file is unchanged."""
    import torch.nn.functional as F
    from einops import rearrange

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = (rearrange(t, "b (h c) x y -> b h (x y) c", h=self.heads) for t in self.to_qkv(x).chunk(3, dim=1))
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.to_out(rearrange(out, "b h (x y) d -> b (h d) x y", x=h, y=w))
    gm.Attention._forward_original = gm.Attention.forward
    gm.Attention.forward = forward


def setup():
    import torch
    sys.path.insert(0, str(GU_CODE))
    import models as gm
    import utils as gu
    if SDPA and not hasattr(gm.Attention, "_forward_original"):
        fused_attention(gm)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    net = gm.Unet(dim=DIM, channels=1, dim_mults=(1, 2, 4), ctx_channels=len(CHANNELS), self_condition=True)
    return torch, net, gu.linear_beta_schedule(timesteps=T).float()


def to_unit(a, torch, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev).float().div_(255.0).mul_(2).sub_(1)


def sample(net, ctx_u8, torch, betas, dev, seeds, steps=T, ddim=False, noise_scale=1.0, var="posterior", batch=32):
    """uint8 (k, n, n) road images. Ancestral DDPM sampling as their main.py (posterior variance), or deterministic
    DDIM (eta = 0) on `steps` evenly spaced steps; one torch generator per image (seeds[k]) for the initial noise and
    every step."""
    betas = betas.to(dev)
    alphas = 1 - betas
    ab = torch.cumprod(alphas, 0)
    ab_prev = torch.cat([torch.ones(1, device=dev), ab[:-1]])
    post_var = betas * (1 - ab_prev) / (1 - ab) if var == "posterior" else betas
    n = ctx_u8.shape[-1]
    out = np.zeros((len(ctx_u8), n, n), np.uint8)
    for b in range(0, len(ctx_u8), batch):
        ctx = to_unit(ctx_u8[b:b + batch], torch, dev)
        gens = [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds[b:b + batch]]
        rnd = lambda: torch.stack([torch.randn((1, n, n), device=dev, generator=g) for g in gens])
        x = rnd()
        with torch.no_grad():
            if not ddim:
                for i in reversed(range(T)):
                    t = torch.full((len(ctx),), i, device=dev, dtype=torch.long)
                    mean = (x - betas[i] * net(x, ctx, t) / (1 - ab[i]).sqrt()) / alphas[i].sqrt()
                    x = mean if i == 0 else mean + noise_scale * post_var[i].sqrt() * rnd()
            else:
                ts = np.linspace(T - 1, 0, steps).round().astype(int)
                for k, i in enumerate(ts):
                    t = torch.full((len(ctx),), int(i), device=dev, dtype=torch.long)
                    eps = net(x, ctx, t)
                    x0 = ((x - (1 - ab[i]).sqrt() * eps) / ab[i].sqrt()).clamp(-1, 1)
                    a_next = ab[int(ts[k + 1])] if k + 1 < len(ts) else torch.tensor(1.0, device=dev)
                    x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
        img = ((x + 1) * 0.5).mul(255).add(0.5).clamp(0, 255).to(torch.uint8)      # as torchvision save_image
        out[b:b + len(ctx)] = img[:, 0].cpu().numpy()
    return out


def pixel_f1(gen_u8, real_u8):
    G, R = gen_u8 > 127, real_u8 > 127
    tp = (G & R).sum((1, 2)).astype(float)
    fp, fn = (G & ~R).sum((1, 2)), (~G & R).sum((1, 2))
    den = 2 * tp + fp + fn
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean()), float(G.mean()), float(R.mean())


def train(phase: str, smoke: bool = False) -> int:
    torch, net, betas = setup()
    import torch.nn.functional as F
    dev = "cuda"
    ngpu = torch.cuda.device_count()
    out = OUT / (phase + ("_smoke" if smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    (Ytr, Ctr), (Yva, Cva) = load_phase(phase, smoke)
    if phase == "finetune":
        src = OUT / ("pretrain_smoke" if smoke else "pretrain") / "best.pt"
        net.load_state_dict(torch.load(src, map_location="cpu", weights_only=True)["model"])
        init = {"init": str(src.relative_to(ROOT)), "init_md5": md5(src)}
    else:
        init = {"init": "random (seed 0)"}
    net.to(dev)
    model = torch.nn.DataParallel(net) if ngpu > 1 else net
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    ab = torch.cumprod(1 - betas, 0).to(dev)
    start, best, bad, log, gpu_s = 0, -1.0, 0, [], 0.0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=True)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, best, bad, gpu_s = int(ck["epoch"]) + 1, float(ck["best"]), int(ck["bad"]), float(ck["gpu_s"])
        torch.set_rng_state(ck["rng_cpu"].cpu()); torch.cuda.set_rng_state(ck["rng_cuda"].cpu())   # states load on dev
        log = json.loads((out / "train_log.json").read_text())
    g = np.random.default_rng(SEED)
    n8 = len(Ytr) * 8
    for _ in range(start):
        g.permutation(n8)
    val_seeds = [h8(f"val|{k}") for k in range(len(Yva))]
    max_ep = 2 if smoke else MAX_EPOCHS
    meta = {"phase": phase, "train_samples": len(Ytr), "val_samples": len(Yva), "size_px": int(Ytr.shape[-1]),
            "gpus": ngpu, "batch": BATCH, "accumulation": ACCUM, "clip": CLIP, "share_band": list(BAND), "diverge": DIVERGE, "fused_attention": SDPA, "gu_code_md5": {f: md5(GU_CODE / f) for f in ("models.py", "utils.py")},
            "script_md5": md5(Path(__file__)), **init}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    diverged = False
    for ep in range(start, max_ep):
        if bad >= PATIENCE and ep >= MIN_EPOCHS:
            break
        t0, tot, nb = time.time(), 0.0, 0
        perm = g.permutation(n8)
        model.train()
        for b in range(0, n8, BATCH):
            idx = perm[b:b + BATCH]
            Yb = np.stack([sym(Ytr[i // 8], i % 8) for i in idx])
            Cb = np.stack([sym(Ctr[i // 8], i % 8) for i in idx])
            x0a, ctxa = to_unit(Yb, torch, dev), to_unit(Cb, torch, dev)
            opt.zero_grad(set_to_none=True)
            lsum = 0.0
            for part in np.array_split(np.arange(len(idx)), min(ACCUM, len(idx))):
                x0, ctx = x0a[part], ctxa[part]
                t = torch.randint(0, T, (len(part),), device=dev)
                eps = torch.randn_like(x0)
                a = ab[t].view(-1, 1, 1, 1)
                loss = F.smooth_l1_loss(eps, model(a.sqrt() * x0 + (1 - a).sqrt() * eps, ctx, t)) * len(part) / len(idx)
                loss.backward()
                lsum += loss.item()
            if CLIP:
                torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opt.step()
            tot, nb = tot + lsum, nb + 1
            if smoke and nb >= 5:
                break
        t1 = time.time()
        validate = smoke or ep >= MIN_EPOCHS - 1 or (ep + 1 - start) % VAL_EVERY == 0
        f1 = share_g = share_r = None
        if validate:
            net.eval()
            gen = sample(model, Cva, torch, betas, dev, val_seeds)
            f1, share_g, share_r = pixel_f1(gen, Yva[:, 0])
        t2 = time.time()
        gpu_s += (t2 - t0) * ngpu
        improved = validate and BAND[0] * share_r <= share_g <= BAND[1] * share_r and f1 > best
        if validate:
            best, bad = (f1, 0) if improved else (best, bad + 1)
        log.append({"epoch": ep, "loss": tot / nb, "val_pixel_f1": f1, "road_share_gen": share_g, "road_share_real": share_r,
                    "train_s": t1 - t0, "val_s": t2 - t1, "gpu_hours_cum": gpu_s / 3600, "best": improved})
        if improved:
            torch.save({"model": net.state_dict(), "epoch": ep, "val_pixel_f1": f1}, out / "best.pt")
            np.savez_compressed(out / "val_samples_best.npz", gen=gen, epoch=ep)
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best, "bad": bad,
                    "gpu_s": gpu_s, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()},
                   out / "last.pt")
        (out / "train_log.json").write_text(json.dumps(log, indent=1))
        vtxt = f"val F1 {f1:.4f} (gen share {share_g:.3f} / real {share_r:.3f})" if validate else "no validation"
        print(f"{phase} epoch {ep} loss {tot / nb:.5f} {vtxt} "
              f"train {t1 - t0:.0f} s val {t2 - t1:.0f} s GPU-h {gpu_s / 3600:.2f}{' *' if improved else ''}", flush=True)
        if DIVERGE and len(log) > 1 and log[-1]["loss"] > DIVERGE * min(r["loss"] for r in log[:-1]):
            diverged = True
            break
    stop = "diverged" if diverged else "patience" if bad >= PATIENCE else ("max epochs" if len(log) >= max_ep else "running")
    bl = [r for r in log if r["best"]]
    rep = {**meta, "epochs_run": len(log), "best_epoch": bl[-1]["epoch"] if bl else None,
           "min_epochs": MIN_EPOCHS, "val_every": VAL_EVERY,
           "best_val_pixel_f1": best, "gpu_hours": gpu_s / 3600, "stopped_by": stop,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


def check_attention() -> int:
    """The fused attention equals their Attention.forward (forward and gradient) on random input at 256 px."""
    import torch
    sys.path.insert(0, str(GU_CODE))
    import models as gm
    if not hasattr(gm.Attention, "_forward_original"):
        fused_attention(gm)
    torch.manual_seed(0)
    m = gm.Attention(512).cuda()
    x = torch.randn(2, 512, 64, 64, device="cuda", requires_grad=True)
    ya = gm.Attention._forward_original(m, x); ga, = torch.autograd.grad(ya.square().sum(), x)
    yb = m(x); gb, = torch.autograd.grad(yb.square().sum(), x)
    rep = {"max_abs_out": float((ya - yb).abs().max()), "out_scale": float(ya.abs().max()),
           "max_abs_grad": float((ga - gb).abs().max()), "grad_scale": float(ga.abs().max())}
    print(json.dumps(rep))
    (OUT / "attention_check.json").write_text(json.dumps(rep, indent=1))
    return 0


# ---------------------------------------------------------------- sampling for the comparison
def raster(inp: str, outp: str) -> int:
    """GPU side of arm_gu: IN.npz holds ctx (k, 4, n, n) uint8, seeds (k,), and the sampler settings; OUT.npz gets the
    uint8 road images (k, n, n)."""
    z = np.load(inp, allow_pickle=False)
    s = json.loads(str(z["settings"]))
    torch, net, betas = setup()
    ck = OUT / s.get("phase", "finetune") / "best.pt"
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["model"])
    net.to("cuda").eval()
    t0 = time.time()
    gen = sample(net, z["ctx"], torch, betas, "cuda", [int(v) for v in z["seeds"]], steps=int(s.get("steps", T)),
                 ddim=bool(s.get("ddim", False)), noise_scale=float(s.get("noise_scale", 1.0)), var=s.get("var", "posterior"))
    np.savez_compressed(outp, gen=gen, seconds=time.time() - t0, ckpt_md5=md5(ck))
    return 0


def gu_grid(cfg: str) -> dict:
    if cfg == "C1":
        return {}
    if not GRIDS_GU.exists():
        raise SystemExit(f"{cfg}: the Gu grid is not declared yet ({GRIDS_GU.relative_to(ROOT)})")
    return dict(json.loads(GRIDS_GU.read_text())[cfg])


def arm_gu(inp, seed, knob, cfg="C1", threshold=0.5, steps=T, ddim=False, noise_scale=1.0, var="posterior", n_avg=1,
           phase=None, **prm):
    """Gu 2024 architecture (retrained, B2): raster sampled on the crop's context with built-up x knob (clipped to 1),
    `n_avg` samples averaged before binarising at `threshold`, then the shared vectoriser; class-less (class 2)."""
    from urbanmorph.graphs.vectorise import vectorise
    assert not prm, f"unknown Gu parameters {prm}"
    phase = phase or os.environ.get("GU_PHASE", "finetune")          # GU_PHASE=finetune_smoke for the smoke test
    ctx = context(inp["z8"], inp["w8"], np.minimum(1.0, float(knob) * inp["dens0"]))
    work = OUT / "_work"
    work.mkdir(parents=True, exist_ok=True)
    tag = f"{inp['sid']}__s{seed}__k{knob:g}__{cfg}__{os.getpid()}"
    fi, fo = work / f"{tag}.in.npz", work / f"{tag}.out.npz"
    seeds = [h8(f"{inp['sid']}|{seed}|{k}") for k in range(int(n_avg))]
    np.savez(fi, ctx=np.repeat(ctx[None], int(n_avg), 0), seeds=np.array(seeds, np.int64),
             settings=json.dumps({"steps": int(steps), "ddim": bool(ddim), "noise_scale": float(noise_scale), "var": var,
                                  "phase": phase}))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([GPU_PY, "-I", str(Path(__file__).resolve()), "raster", str(fi), str(fo)], env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Gu raster failed: {r.stderr[-2000:]}")
    z = np.load(fo)
    gen = z["gen"].astype(float).mean(0) / 255.0
    N, E = vectorise(gen, RES, threshold=float(threshold), close_px=VEC["close_px"], spur_m=VEC["spur_m"],
                     dp_m=VEC["dp_m"])
    fi.unlink(); fo.unlink()
    return np.asarray(N, float), np.asarray(E, int).reshape(-1, 2), np.full(len(E), 2, int), {
        "raster_road_share": float((gen > threshold).mean()), "gpu_sample_seconds": float(z["seconds"]),
        "checkpoint_md5": str(z["ckpt_md5"]), "gu_arm_md5": md5(Path(__file__)),
        "gu_code_md5": {f: md5(GU_CODE / f) for f in ("models.py", "utils.py")} if GU_CODE.exists() else None,
        "noise_seeds": seeds, "vectoriser": {**VEC, "threshold": float(threshold)}}


def h2h(sid, seed, knob, cfg="C1") -> int:
    """m22_h2h.run with "gu" registered in this process only (m22_h2h.py and the frozen grids file are not changed)."""
    import m22_h2h as HH
    HH.ARMS["gu"] = arm_gu
    HH.NATIVE_CLASSES["gu"] = False
    HH.DEFAULT_KNOB["gu"] = 1.0
    base = HH.grid_params
    HH.grid_params = lambda arm, c: gu_grid(c) if arm == "gu" else base(arm, c)
    return HH.run("gu", sid, int(seed), float(knob), cfg)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep" and a[1] == "pretrain":
        sys.exit(prep_pretrain())
    if a[0] == "prep" and a[1] == "finetune":
        w = int(a[a.index("--workers") + 1]) if "--workers" in a else 6
        only = a[a.index("--only") + 1].split(",") if "--only" in a else None
        sys.exit(prep_finetune(w, only))
    if a[0] == "train":
        sys.exit(train(a[1], smoke="--smoke" in a))
    if a[0] == "select":
        sys.exit(select_crops())
    if a[0] == "check_attention":
        sys.exit(check_attention())
    if a[0] == "raster":
        sys.exit(raster(a[1], a[2]))
    if a[0] == "h2h":
        sys.exit(h2h(*a[1:]))
    sys.exit(f"unknown command {a}")
