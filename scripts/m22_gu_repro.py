"""M22 head-to-head, amendment B2: reproduce Gu et al. 2024 (IJGI 13(6):203) on its own Chicago data before retraining.

What is run (docs/M22_LOG.md, "Gu 2024 reproduction: protocol", fixed before any training):
  * their U-Net (models.Unet) and beta schedule (utils.linear_beta_schedule), imported at run time from the extracted
    release (env GU_CODE; never copied into this repository); the DDPM loop below follows their main.py settings:
    T = 1000 linear betas, epsilon prediction, Huber loss, Adam lr 1e-3, batch 32, 50 epochs, the context channels
    concatenated at the U-Net input, ancestral sampling with the posterior variance, all 1,000 steps at test time;
  * their released Chicago split (dataset/chicago/<layer>/{train,test}, spatially separated, 80 / 20);
  * checkpoint = the epoch with the lowest mean training loss (paper §4.2, "the one that achieved the lowest loss");
  * metrics as their assess.py: generated and real images binarised at > 127, pixel F1 and IoU per test image, averaged.
Configurations: model5 (9 land-use + DEM + slope + intersections; leaks the target's junctions, oracle only), model4
(9 land-use + DEM + slope), model4_ours (built area + water + DEM + slope: the land-use reduction our Task A arm needs).
Differences from their script, declared: images are read with PIL and paired by tile number, every layer checked to
hold the same tiles (their loader pairs layers by index); data loading in the main process; seed 0 (they set none).

    CUDA_VISIBLE_DEVICES=0 python scripts/m22_gu_repro.py train model4
    CUDA_VISIBLE_DEVICES=0 python scripts/m22_gu_repro.py test model4
    python scripts/m22_gu_repro.py score model4
Output: outputs/m22/h2h/gu_repro/<cfg>/ (train_log.csv, best.pt, last.pt, samples_test.npz, score.json).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXT = Path(os.environ.get("GU_EXT", "/media/sdd6/antonio_urbanmorph/external"))
GU_CODE = Path(os.environ.get("GU_CODE", EXT / "gu2024_code_only" / "diffusion-road-dev"))
GU_DATA = Path(os.environ.get("GU_DATA", EXT / "gu2024_data" / "diffusion-road-dev" / "dataset"))
OUT = ROOT / "outputs" / "m22" / "h2h" / "gu_repro"
LU = [f"landuse{i}" for i in range(9)]                  # water, trees, flooded veg., crops, built area, bare, snow, clouds, rangeland
CONFIGS = {"model5": LU + ["dem", "slope", "intersects"],
           "model4": LU + ["dem", "slope"],
           "model4_ours": ["landuse4", "landuse0", "dem", "slope"]}
PAPER = {"model5": {"F1": 0.7462, "IoU": 0.6153, "FID": 34.79}, "model4": {"F1": 0.1673, "IoU": 0.0922, "FID": 146.67},
         "baseline": {"F1": 0.1800, "IoU": 0.0998, "FID": 199.82}}   # Table 3, Chicago (p. 15)
T, BATCH, EPOCHS, LR, SEED, CITY = 1000, 32, 50, 1e-3, 0, "chicago"


def tiles(layer: str, split: str) -> dict:
    """tile number -> file of one layer. File names carry their own layer label (chicago_<label>_<n>.png; the land-use
    folders landuse0..8 hold ESRI class labels 0, 1, 3, 4, 6, 7, 8, 9, 10), so layers are paired by the tile number."""
    out = {}
    for p in (GU_DATA / CITY / layer / split).glob("*.png"):
        out[int(p.stem.rsplit("_", 1)[1])] = p
    return out


def names(layer: str, split: str) -> list:
    return sorted(tiles(layer, split))


def load(layers: list, split: str):
    """uint8 arrays: road (n, 1, 128, 128), context (n, c, 128, 128), in tile-number order; every layer must hold the
    same tile numbers."""
    from PIL import Image
    ref = names("road", split)
    assert ref, f"no road tiles for {CITY}/{split}"
    for l in layers:
        assert names(l, split) == ref, f"layer {l} ({split}) does not match the road tiles"
    def stack(layer):
        f = tiles(layer, split)
        return np.stack([np.asarray(Image.open(f[n]).convert("L")) for n in ref])[:, None]
    return ref, stack("road"), (np.concatenate([stack(l) for l in layers], 1) if layers else None)


def setup(cfg: str):
    import torch
    sys.path.insert(0, str(GU_CODE))
    import models as gm                                   # their U-Net
    import utils as gu                                    # their schedule
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = gm.Unet(dim=128, channels=1, dim_mults=(1, 2, 4), ctx_channels=len(CONFIGS[cfg]), self_condition=True)
    betas = gu.linear_beta_schedule(timesteps=T).float()
    return torch, net, betas


def to_unit(a, torch, dev):
    return torch.from_numpy(a).to(dev).float().div_(255.0).mul_(2).sub_(1)        # [0, 255] -> [-1, 1]


def train(cfg: str) -> int:
    torch, net, betas = setup(cfg)
    import torch.nn.functional as F
    dev = "cuda"
    out = OUT / cfg
    out.mkdir(parents=True, exist_ok=True)
    _, Y, C = load(CONFIGS[cfg], "train")
    net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    ab = torch.cumprod(1 - betas, 0).to(dev)
    start, best, log = 0, float("inf"), []
    if (out / "last.pt").exists():                        # resume after an interruption
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=True)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, best = int(ck["epoch"]) + 1, float(ck["best"])
        torch.set_rng_state(ck["rng_cpu"]); torch.cuda.set_rng_state(ck["rng_cuda"])
        log = json.loads((out / "train_log.json").read_text())
    g = np.random.default_rng(SEED)
    for _ in range(start):
        g.permutation(len(Y))                             # same epoch orders as an uninterrupted run
    for ep in range(start, EPOCHS):
        t0, tot, nb = time.time(), 0.0, 0
        perm = g.permutation(len(Y))
        net.train()
        for b in range(0, len(Y), BATCH):
            idx = perm[b:b + BATCH]
            x0, ctx = to_unit(Y[idx], torch, dev), to_unit(C[idx], torch, dev)
            t = torch.randint(0, T, (len(idx),), device=dev)
            eps = torch.randn_like(x0)
            a = ab[t].view(-1, 1, 1, 1)
            loss = F.smooth_l1_loss(eps, net(a.sqrt() * x0 + (1 - a).sqrt() * eps, ctx, t))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        m = tot / nb
        log.append({"epoch": ep, "loss": m, "seconds": time.time() - t0})
        if m < best:
            best = m
            torch.save({"model": net.state_dict(), "epoch": ep, "loss": m}, out / "best.pt")
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, out / "last.pt")
        (out / "train_log.json").write_text(json.dumps(log, indent=1))
        print(f"{cfg} epoch {ep} loss {m:.5f} ({log[-1]['seconds']:.0f} s)", flush=True)
    return 0


def test(cfg: str, batch: int = 64) -> int:
    torch, net, betas = setup(cfg)
    dev = "cuda"
    out = OUT / cfg
    ck = torch.load(out / "best.pt", map_location=dev, weights_only=True)
    net.load_state_dict(ck["model"]); net.to(dev).eval()
    ref, Y, C = load(CONFIGS[cfg], "test")
    betas = betas.to(dev)
    alphas = 1 - betas
    ab = torch.cumprod(alphas, 0)
    ab_prev = torch.cat([torch.ones(1, device=dev), ab[:-1]])
    post_var = betas * (1 - ab_prev) / (1 - ab)
    gen = torch.Generator(device=dev).manual_seed(SEED)
    res = np.zeros((len(ref), 128, 128), np.uint8)
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(ref), batch):
            ctx = to_unit(C[b:b + batch], torch, dev)
            x = torch.randn((len(ctx), 1, 128, 128), device=dev, generator=gen)
            for i in reversed(range(T)):
                t = torch.full((len(ctx),), i, device=dev, dtype=torch.long)
                mean = (x - betas[i] * net(x, ctx, t) / (1 - ab[i]).sqrt()) / alphas[i].sqrt()
                x = mean if i == 0 else mean + post_var[i].sqrt() * torch.randn(x.shape, device=dev, generator=gen)
            img = ((x + 1) * 0.5).mul(255).add(0.5).clamp(0, 255).to(torch.uint8)      # as torchvision save_image
            res[b:b + len(ctx)] = img[:, 0].cpu().numpy()
            print(f"{cfg} test {b + len(ctx)}/{len(ref)} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(out / "samples_test.npz", names=np.array(ref), gen=res, epoch=ck["epoch"])
    return 0


def score(cfg: str) -> int:
    out = OUT / cfg
    S = np.load(out / "samples_test.npz")
    ref, G = list(S["names"]), S["gen"] > 127
    _, Y, _ = load([], "test")
    R = Y[:, 0] > 127
    assert names("road", "test") == ref
    tp = (G & R).sum((1, 2)).astype(float)
    fp, fn = (G & ~R).sum((1, 2)), (~G & R).sum((1, 2))
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)                 # sklearn f1_score, zero_division -> 0
    uni = tp + fp + fn
    iou = np.where(uni > 0, tp / np.maximum(uni, 1), 0.0)
    rep = {"config": cfg, "layers": CONFIGS[cfg], "epoch": int(S["epoch"]), "n_test": len(ref),
           "F1": float(f1.mean()), "IoU": float(iou.mean()), "road_share_gen": float(G.mean()),
           "road_share_real": float(R.mean()), "paper": PAPER.get(cfg), "paper_baseline": PAPER["baseline"]}
    if cfg in PAPER:
        rep["F1_relative_gap"] = (rep["F1"] - PAPER[cfg]["F1"]) / PAPER[cfg]["F1"]
        rep["below_published"] = rep["F1_relative_gap"] < -0.20
    (out / "score.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    cmd, cfg = sys.argv[1], sys.argv[2]
    assert cfg in CONFIGS, f"config must be one of {list(CONFIGS)}"
    sys.exit({"train": train, "test": test, "score": score}[cmd](cfg))
