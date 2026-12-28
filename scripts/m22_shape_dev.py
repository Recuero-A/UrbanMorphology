"""Street-shape controls, dev site (docs/M22_LOG.md "Street-shape controls", 25 Dec 2026): KAIST / Gung-dong domain,
seeds 1-3, final TNgL checkpoint. Compares the controls-off plan (tag "final", block closure) with each dev tag
(controls on: bend penalty in the local stage, switchback rule, hook trimming, block closure, block opening) and the real
OSM vehicular network, with the diagnosis measures per terrain-slope band (scripts/m22_bend_diag.py) and the site
measures (junctions/km2, km/km2, dead-end share, blocks/km2, drive grade). Demo / dev only, not evaluation.
    .venv/bin/python scripts/m22_shape_dev.py shape60_k6 shape60_k20 ...
Outputs: outputs/m22/hier/kaist_gungdong/shape_dev/ (numbers CSV, zoom figure per seed 2, summary chart).
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
os.environ.setdefault("HIER_SITE", "kaist_gungdong")
import m22_bend_diag as B  # noqa: E402

S = B.S
OUT = S.OUT / "shape_dev"
SEEDS = (1, 2, 3)


def graph(tag, seed, stage):
    r = json.loads(gzip.decompress(S.result_file("tngl", seed, tag).read_bytes()))
    g = r[stage]["graph"] if stage != "graph" else r["graph"]
    return (np.asarray(g["nodes"], float), np.asarray(g["edges"], int).reshape(-1, 2), np.asarray(g["cls"], int)), r


def label(tag):
    """Descriptive arm name from a dev tag, e.g. shape60in_k6 -> 'bend limit 60° (penalty 6)'."""
    import re
    m = re.match(r"shape(\d+)(in)?_k(\d+)", tag)
    return f"bend limit {m.group(1)}° (penalty {m.group(3)}{'' if m.group(2) else ', first version'})" if m else tag


def main(tags):
    import pandas as pd
    from urbanmorph.graphs.main_roads import grid_from_domain
    OUT.mkdir(parents=True, exist_ok=True)
    st, big, mask4, _ = S.site_inputs()
    L = st.L
    z8, _ = grid_from_domain(big["elev"], big["water"], L)
    sl = B.slope_field(z8, L)
    land = B.band_km2(sl, L)
    RN, RE, RC = S.real_graph(st)
    arms = [("controls off (closure)", "final", "closure")]
    for t in tags:
        arms += [(label(t), t, "closure"), (f"{label(t)} + minimum block 2,500 m²", t, "blocks_opened")]
    rows, keep2 = [], {}
    for name, tag, stage in [("real OSM", None, None)] + arms:
        for seed in ([0] if tag is None else SEEDS):
            if tag is None:
                N, E, C, gm = RN, RE, RC, {}
            else:
                (N, E, C), r = graph(tag, seed, stage)
                gm = r[stage]["gen"] if stage != "graph" else r["gen"]
                if stage == "closure":
                    rep = {**r["pass"], **{f"closure_{k}": v for k, v in r["closure"]["report"].items()}}
                else:
                    rep = {f"blocks_{k}": v for k, v in r[stage]["report"].items()}
            keep = C != 3
            km, nb, _, pts = B.bends(N, E, keep, sl)
            faces, area, fb = B.blocks(N, E[keep], sl, L)
            row = {"arm": name, "seed": seed, "bends_per_km_all": nb.sum() / km.sum(), "street_km": km.sum(),
                   "tiny_per_km2_all": float((area < B.TINY_M2).sum() / land.sum()),
                   "blocks_ge_2500_share": float((area >= B.TINY_M2).mean()) if len(area) else np.nan}
            for i, (bn, _, _) in enumerate(B.BANDS):
                row[f"bends_per_km {bn}"] = nb[i] / km[i] if km[i] else np.nan
                row[f"tiny_per_km2 {bn}"] = float(((area < B.TINY_M2) & (fb == i)).sum() / land[i])
            for k in ("junctions_per_km2", "km_per_km2", "dead_end_link_share", "blocks_per_km2", "main_link_share",
                      "drivable_compliance_length", "drivable_pieces"):
                row[k] = gm.get(k, np.nan)
            if tag is not None:
                row.update({k: v for k, v in rep.items() if isinstance(v, (int, float))})
            rows.append(row)
            if seed in (0, 2):
                keep2[name] = dict(N=N, E=E, keep=keep, C=C, pts=pts, faces=faces[area < B.TINY_M2])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shape_dev_numbers.csv", index=False)
    cols = ["bends_per_km_all", "tiny_per_km2_all", "blocks_ge_2500_share", "street_km", "junctions_per_km2", "km_per_km2",
            "dead_end_link_share", "blocks_per_km2", "drivable_compliance_length", "drivable_pieces"]
    agg = df.groupby("arm", sort=False)[cols].mean()
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(agg.round(2))
        print(df.groupby("arm", sort=False)[[c for c in df.columns if c.startswith("bends_per_km ") or c.startswith("tiny_per_km2 ")]].mean().round(1))
        extra = [c for c in ("rerouted", "shape_rejected_detours", "hooks_trimmed", "removed_disconnected", "closure_closed",
                             "closure_shape_rejected", "blocks_tiny_before", "blocks_tiny_after", "blocks_km_removed") if c in df]
        print(df.groupby("arm", sort=False)[extra].mean().round(1))
    zoom(st, big, mask4, keep2, sl, L, ["controls off (closure)", f"{label(tags[-1])} + minimum block 2,500 m²"])
    return 0


def zoom(st, big, mask4, G, sl, L, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shapely
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon as MPoly
    from site_benchmark import MARGIN, contours, hillshade
    hs = hillshade(st, big, mask4)
    g0 = G["controls off (closure)"]
    win = B.windows(sl, g0["N"], g0["E"], g0["keep"], L)
    size = 768.0
    cols = names + ["real OSM"]
    fig, axs = plt.subplots(2, len(cols), figsize=(18, 12), squeeze=False)
    for row, key in enumerate(("steep", "flat")):
        x0, y0, ms = win[key]
        for c, name in enumerate(cols):
            ax = axs[row, c]
            d = G[name]
            ax.imshow(hs, extent=(-MARGIN, L + MARGIN, -MARGIN, L + MARGIN))
            contours(ax, st, big, step=10, lw=0.25)
            box = shapely.box(x0, y0, x0 + size, y0 + size)
            if len(d["faces"]):
                ps = [MPoly(np.asarray(f.exterior.coords), closed=True) for f in d["faces"] if f.intersects(box)]
                ax.add_collection(PatchCollection(ps, fc="#f2a600", ec="none", alpha=0.45, zorder=3))
            C = d["C"] if name != "real OSM" else np.where(d["keep"], 2, 3)
            colr = [S.COL[min(int(k), 3)] for k in C]
            wid = [S.WID[min(int(k), 3)] * 1.2 for k in C]
            ax.add_collection(LineCollection(d["N"][d["E"]], colors=colr, linewidths=wid, zorder=4, capstyle="round"))
            P = d["pts"]
            if len(P):
                ax.scatter(P[:, 0], P[:, 1], s=26, facecolors="none", edgecolors="#111", linewidths=0.9, zorder=5)
            ax.set_xlim(x0, x0 + size)
            ax.set_ylim(y0, y0 + size)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{name}\n{key} window (median terrain slope {ms:.0%})", fontsize=11)
    hand = [Line2D([], [], color="#c0392b", lw=2.4, label="main road"),
            Line2D([], [], color="#1f4e9c", lw=1.0, label="local street"),
            Line2D([], [], color="#2e8b57", lw=0.8, label="path / stairs"),
            Patch(fc="#f2a600", alpha=0.45, label="tiny block (< 2,500 m²)"),
            Line2D([], [], marker="o", ls="", mfc="none", mec="#111", label="sharp bend (> 60° within 20 m)")]
    fig.legend(handles=hand, loc="lower center", ncol=5, fontsize=11, frameon=False)
    fig.suptitle("KAIST / Gung-dong, seed 2: street-shape controls (dev site), 768 m zooms, 10 m contours", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "shape_dev_zoom_s2.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
