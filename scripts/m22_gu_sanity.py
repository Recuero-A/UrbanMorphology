"""§4.6 sanity check of the retrained Gu 2024 arm (protocol §15): samples on 3 training towns (folds 1-4, not tuning
towns) scored by the arm's own paper measure (pixel F1, their assess.py) and looked at.

  CUDA_VISIBLE_DEVICES=0 <gpu venv> scripts/m22_gu_sanity.py sample     -> outputs/m22/h2h/gu_arm/sanity/sanity.npz, .json
  <cpu venv> scripts/m22_gu_sanity.py figure                          -> outputs/m22/h2h/gu_arm/sanity/gu_sanity.png

Crop per town: among the town's fine-tuning crops kept by finetune_select.json, the one with the median road share
(deterministic, fixed before sampling). Seeds: h8("<town>|sanity|0").
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
TOWNS = ["DUC_10663", "UC_1478", "DUC_1207"]           # folds 1-4, not in configs/m22_h2h_tuning_towns.txt
OUTD = ROOT / "outputs" / "m22" / "h2h" / "gu_arm" / "sanity"


def crops():
    import m22_gu_arm as G
    tune = set(l.strip() for l in (ROOT / "configs" / "m22_h2h_tuning_towns.txt").read_text().splitlines()
               if l.strip() and not l.startswith("#"))
    keep = json.loads((G.DATA / "finetune_select.json").read_text())["keep"]
    R, C, info = [], [], []
    for sid in TOWNS:
        assert sid not in tune, sid
        z = np.load(G.DATA / "finetune" / f"{sid}.npz")
        assert int(z["fold"]) != 0, sid
        idx = np.array(keep[sid], int)
        share = (z["road"][idx] > 127).mean(axis=(1, 2, 3))
        j = idx[np.argsort(share)[len(idx) // 2]]
        R.append(z["road"][j, 0]); C.append(z["ctx"][j])
        info.append({"town": sid, "crop": int(j), "origin": z["origins"][j].tolist(), "real_share": float((z["road"][j] > 127).mean())})
    return np.stack(R), np.stack(C), info


def sample_cmd(ckname="best.pt"):
    """ckname: best.pt (the B2 checkpoint, the sanity check) or last.pt (diagnostic only, labelled)."""
    import m22_gu_arm as G
    real, ctx, info = crops()
    torch, net, betas = G.setup()
    ck = G.OUT / "finetune" / ckname
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["model"])
    net.to("cuda").eval()
    gen = G.sample(net, ctx, torch, betas, "cuda", [G.h8(f"{t['town']}|sanity|0") for t in info])
    for k, t in enumerate(info):
        t["pixel_f1"] = G.pixel_f1(gen[k:k + 1], real[k:k + 1])[0]
        t["gen_share"] = float((gen[k] > 127).mean())
    OUTD.mkdir(parents=True, exist_ok=True)
    tag = "" if ckname == "best.pt" else "_" + ckname.split(".")[0]
    np.savez_compressed(OUTD / f"sanity{tag}.npz", real=real, gen=gen, ctx=ctx)
    rep = {"checkpoint": str(ck.relative_to(ROOT)), "checkpoint_md5": G.md5(ck), "towns": info,
           "mean_pixel_f1": float(np.mean([t["pixel_f1"] for t in info]))}
    rep["epoch"] = int(torch.load(ck, map_location="cpu", weights_only=True).get("epoch", -1))
    (OUTD / f"sanity{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(OUTD / "sanity.npz")
    rep = json.loads((OUTD / "sanity.json").read_text())
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.03, hspace=0.12)
    for k, t in enumerate(rep["towns"]):
        hs = z["ctx"][k, 2].astype(float) / 255.0
        for row, (img, lab) in enumerate(((z["real"][k], "real streets (training target)"), (z["gen"][k], "Gu, retrained"))):
            ax = axs[row, k]
            ax.imshow(hs, cmap="gray", vmin=-0.5, vmax=1.6)
            ax.imshow(np.ma.masked_where(img < 128, img), cmap="Oranges", vmin=0, vmax=300)
            ax.set_xticks([]); ax.set_yticks([])
            extra = f"road share {t['real_share']:.3f}" if row == 0 else \
                f"road share {t['gen_share']:.3f}; pixel F1 {t['pixel_f1']:.3f}"
            ax.set_title(f"{t['town']}: {lab}\n{extra}", fontsize=10)
    fig.suptitle("Gu 2024 retrained (best fold-0 checkpoint): samples on 3 training towns (sanity check, §4.6)",
                 fontsize=13, y=0.975)
    fig.text(0.5, 0.925, "2,048 m crops at 8 m (256 px), 1,000-step sampling; orange = road pixels over the elevation "
             "channel. Pixel F1 as in Gu's assess.py.", ha="center", fontsize=9.5, color="#444")
    fig.savefig(OUTD / "gu_sanity.png", dpi=120)
    print(OUTD / "gu_sanity.png")


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample_cmd(*(sys.argv[2:3] or ["best.pt"]))
    else:
        figure()
