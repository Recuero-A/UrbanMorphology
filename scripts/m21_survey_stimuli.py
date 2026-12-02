"""Informal "which one is real?" survey (pilot of the instrument, not study data): stimuli from train-H only.

For every train-H town on a 4096 m domain (the 22 of the variance pilot) one pair is drawn: the real street network
(OSM, vehicular streets) and one generated network on the same terrain, alternating the base neural generator and the
base + grade-capped connectors & stairs/switchbacks version. Seeds are drawn at random from the 4 pilot seeds. Both
maps use the same window (a square around the settlement, sized to it), the same hillshade and the same uniform line
style, so road class, colour and width give nothing away. Generated pedestrian pieces (stairs, stepped ramps) and
real footways are both left out: only streets a car could be routed on are drawn.

Never touches sealed data: the M12 test split, the M15 held-out metros, hold-H and study-H are not read; the train-H
sealed P2 records are not read either (only the generated graphs and the real OSM networks).

    python scripts/m21_survey_stimuli.py [--out outputs/m21/survey]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource

import m20_devlook as DL
import m20_trainh_pilot as PIL
from m20_towns import load_town

PX, DPI = 900, 150


def gen_segments(gj: dict) -> np.ndarray:
    n = np.asarray(gj["nodes"], float).reshape(-1, 2)
    e = np.asarray(gj["edges"], int).reshape(-1, 2)
    kind = np.asarray(gj.get("kind", [0] * len(e)), int)
    return n[e[kind == 0]]                                   # vehicular pieces only


def real_segments(g) -> np.ndarray:
    return g.nodes[g.edges]


def window(real: dict) -> tuple:
    """A square around the settlement polygon (15 % margin, 900 m minimum), kept inside the 4096 m domain."""
    x0, y0, x1, y1 = real["polygon"].bounds
    side = float(np.clip(max(x1 - x0, y1 - y0) * 1.15, 900, real["L"]))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cx = float(np.clip(cx, side / 2, real["L"] - side / 2))
    cy = float(np.clip(cy, side / 2, real["L"] - side / 2))
    return cx - side / 2, cy - side / 2, side


def terrain_stats(real: dict) -> dict:
    t = real["terrain32"]
    s = t["slope_pct"][t["unit"] & t["land"]]
    return {"median_slope_pct": float(np.median(s)), "area_km2": float(real["polygon"].area / 1e6)}


def draw(segs: np.ndarray, real: dict, win: tuple, out: Path):
    t = real["terrain32"]
    x0, y0, side = win
    ext = (t["x0"], t["x0"] + t["shape"][1] * t["res"], t["y1"] - t["shape"][0] * t["res"], t["y1"])
    elev = np.where(np.isfinite(t["elev"]), t["elev"], np.nanmin(t["elev"]))
    shade = LightSource(azdeg=315, altdeg=40).shade(elev, cmap=plt.cm.gist_earth, blend_mode="soft",
                                                     vert_exag=1.5, dx=t["res"], dy=t["res"], vmin=elev.min() - 0.6 * np.ptp(elev),
                                                     vmax=elev.max() + 0.25 * np.ptp(elev))
    water = t["water"].astype(bool)
    shade[water, :3] = (0.66, 0.78, 0.86)
    fig = plt.figure(figsize=(PX / DPI, PX / DPI), dpi=DPI)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(shade, extent=ext, origin="upper", interpolation="bilinear")
    lw = float(np.clip(1.3 * 2500 / side, 0.6, 1.6))
    ax.add_collection(LineCollection(segs, colors="#1d1d1f", linewidths=lw, capstyle="round"))
    ax.set_xlim(x0, x0 + side); ax.set_ylim(y0, y0 + side)
    ax.set_aspect("equal"); ax.axis("off")
    bar = 500 if side > 1800 else 200                        # scale bar, identical on both maps of a pair
    bx, by = x0 + 0.05 * side, y0 + 0.05 * side
    ax.plot([bx, bx + bar], [by, by], color="white", lw=4, solid_capstyle="butt")
    ax.plot([bx, bx + bar], [by, by], color="#1d1d1f", lw=2, solid_capstyle="butt")
    ax.text(bx + bar / 2, by + 0.018 * side, f"{bar} m", ha="center", va="bottom", fontsize=8, color="#1d1d1f",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    fig.savefig(out, format="jpg", pil_kwargs={"quality": 86})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "m21" / "survey"))
    ap.add_argument("--rng", type=int, default=20261202)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.rng)
    P = DL.paths("train")
    lay = DL.Layout(PIL.SPLIT, PIL.DELTA, PIL.BASE)
    ids = PIL.towns()
    rows = []
    for i, sid in enumerate(ids):
        real = load_town(sid, P)
        win = window(real)
        seed = int(rng.choice(PIL.SEEDS))
        arm = "base" if i % 2 == 0 else "connectors_stairs"
        if arm == "base":
            g = DL.get_jgz(lay.a0(sid, seed)[0])["graph"]
        else:
            g = json.loads(gzip.open(lay.hybrid(sid, seed)[0]).read())["arms"]["H12"]["graph"]
        key = f"p{i + 1:02d}"
        draw(real_segments(real["vehicular"]["native"]), real, win, out / "img" / f"{key}_r.jpg")
        draw(gen_segments(g), real, win, out / "img" / f"{key}_g.jpg")
        real_left = bool(rng.random() < 0.5)
        rows.append({"pair": key, "town": sid, "seed": seed, "generator": arm, "real_left": real_left,
                     "window_m": round(win[2]), **{k: round(v, 2) for k, v in terrain_stats(real).items()}})
        print(rows[-1], flush=True)
    order = [r["pair"] for r in rows]
    rng.shuffle(order)
    (out / "key.json").write_text(json.dumps({"rows": rows, "order": order, "rng": a.rng}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
