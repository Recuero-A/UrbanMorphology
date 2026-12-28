"""Minimum block size, dev site (docs/M22_LOG.md "Street-shape controls"): block opening applied offline to the saved
closure plans of one tag (KAIST / Gung-dong, seeds 1-3) at several minimum sizes, with the site measures, the block-area
distribution and median block area by built-up density (smoothed planned-built map used by the guide), for the plan and
the real OSM vehicular network. Demo / dev only, not evaluation.
    .venv/bin/python scripts/m22_shape_minblock.py final            # controls off (no bend limit)
    .venv/bin/python scripts/m22_shape_minblock.py shape60in_k6      # bend limit on
Outputs: outputs/m22/hier/kaist_gungdong/shape_dev/minblock_<tag>.csv, minblock_<tag>_zoom_s2.png (show size 500 m2).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
os.environ.setdefault("HIER_SITE", "kaist_gungdong")
import m22_shape_dev as D  # noqa: E402

B, S = D.B, D.S
SIZES = (None, 500.0, 1500.0, 2500.0, 4000.0)
SHOW = 500.0
DBINS = [("low built-up (< 15 %)", 0.0, 0.15), ("medium (15–35 %)", 0.15, 0.35), ("high (≥ 35 %)", 0.35, 9.0)]


def dens_at(dsm, P):
    from scipy import ndimage
    H = dsm.shape[0]
    P = np.atleast_2d(P)
    return ndimage.map_coordinates(dsm, [(H * 8.0 - P[:, 1]) / 8.0 - 0.5, P[:, 0] / 8.0 - 0.5], order=1, mode="nearest")


def block_stats(N, E, C, Cpoly, dsm):
    import shapely
    keep = C != 3
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(shapely.linestrings(N[E[keep]])))))
    if not len(faces):
        return {}, np.zeros(0), np.zeros(0)
    c = shapely.get_coordinates(shapely.centroid(faces))
    inn = shapely.contains_xy(Cpoly, c[:, 0], c[:, 1])
    faces = faces[inn]
    a, d = shapely.area(faces), dens_at(dsm, c[inn])
    w = 2 * a / np.maximum(shapely.length(faces), 1e-9)            # mean width; < 5 m = sliver between near-parallel streets
    out = {"block_median_m2": float(np.median(a)), "share_lt_500": float((a < 500).mean()),
           "share_lt_2500": float((a < 2500).mean()), "sliver_share_of_lt_500": float((w[a < 500] < 5).mean())
           if (a < 500).any() else np.nan}
    for name, lo, hi in DBINS:
        m = (d >= lo) & (d < hi)
        out[f"median_m2 {name}"] = float(np.median(a[m])) if m.any() else np.nan
        out[f"n {name}"] = int(m.sum())
    return out, faces, a


def main(tag="final"):
    import pandas as pd
    import m22_hier as H
    from scipy import ndimage
    from urbanmorph.graphs.main_roads import grid_from_domain
    st, big, mask4, _ = S.site_inputs()
    L = st.L
    z8, _ = grid_from_domain(big["elev"], big["water"], L)
    sl = B.slope_field(z8, L)
    Cpoly = S.limits_poly(mask4, L)
    F = S.field(big, mask4, L)
    land = float(Cpoly.area / 1e6)
    d8, _, _ = S.planned_built(st, mask4)
    dsm = ndimage.gaussian_filter(d8.astype(float), 100 / 8.0, mode="nearest")
    rows, G = [], {}

    def record(name, seed, size, N, E, C, rep=None):
        gm = S.measures(N, E, C, Cpoly, F, land, z8)
        keep = C != 3
        km, nb, _, _ = B.bends(N, E, keep, sl)
        bs, faces, area = block_stats(N, E, C, Cpoly, dsm)
        row = {"arm": name, "seed": seed, "min_block": size or 0, "street_km": float(km.sum()),
               "sharp_bends_per_km": float(nb.sum() / km.sum()), **bs,
               **{k: gm[k] for k in ("junctions_per_km2", "km_per_km2", "blocks_per_km2", "dead_end_link_share",
                                     "drivable_pieces", "drivable_compliance_length")}}
        if rep:
            row.update({f"open_{k}": v for k, v in rep.items()})
        rows.append(row)
        if seed in (0, 2):
            G[name] = dict(N=N, E=E, C=C, faces=faces, area=area)

    RN, RE, RC = S.real_graph(st)
    record("real OSM", 0, None, RN, RE, RC)
    for seed in D.SEEDS:
        (N, E, C), r = D.graph(tag, seed, "closure")
        H.SHAPE.update({k: v for k, v in r.get("shape", {}).items() if k in H.SHAPE})
        for size in SIZES:
            name = "no minimum block" if size is None else f"minimum block {size:,.0f} m²"
            if size is None:
                record(name, seed, size, N, E, C)
                continue
            H.SHAPE["min_block"] = size
            Eb, Cb, rep = H.open_tiny_blocks(N, E, C)
            record(name, seed, size, N, Eb, Cb, rep)
    df = pd.DataFrame(rows)
    D.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(D.OUT / f"minblock_{tag}.csv", index=False)
    cols = ["street_km", "sharp_bends_per_km", "junctions_per_km2", "blocks_per_km2", "block_median_m2", "share_lt_500",
            "share_lt_2500", "sliver_share_of_lt_500", "dead_end_link_share", "drivable_pieces"] + [f"median_m2 {n}" for n, _, _ in DBINS]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.groupby("arm", sort=False)[cols].mean().round(2).T)
    (N0, E0_, C0), _ = D.graph("final", 2, "closure")
    win = B.windows(sl, N0, E0_, C0 != 3, L)
    zoom(st, big, mask4, G, win, L, tag, ["no minimum block", f"minimum block {SHOW:,.0f} m²", "real OSM"])
    return 0


def zoom(st, big, mask4, G, win, L, tag, cols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shapely
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon as MPoly
    from site_benchmark import MARGIN, contours, hillshade
    hs = hillshade(st, big, mask4)
    size = 768.0
    lab = "controls off (no bend limit)" if tag == "final" else "bend limit 60°"
    fig, axs = plt.subplots(2, 3, figsize=(18, 12))
    for row, key in enumerate(("steep", "flat")):
        x0, y0, ms = win[key]
        box = shapely.box(x0, y0, x0 + size, y0 + size)
        for c, name in enumerate(cols):
            ax = axs[row, c]
            d = G[name]
            ax.imshow(hs, extent=(-MARGIN, L + MARGIN, -MARGIN, L + MARGIN))
            contours(ax, st, big, step=10, lw=0.25)
            for lo, hi, fc, al in ((0, 500, "#d35400", 0.6), (500, 2500, "#f5c542", 0.45)):
                ps = [MPoly(np.asarray(f.exterior.coords), closed=True) for f, a in zip(d["faces"], d["area"])
                      if lo <= a < hi and f.intersects(box)] if len(d["area"]) else []
                if ps:
                    ax.add_collection(PatchCollection(ps, fc=fc, ec="none", alpha=al, zorder=3))
            C = d["C"] if name != "real OSM" else np.where(d["C"] != 3, 2, 3)
            ax.add_collection(LineCollection(d["N"][d["E"]], colors=[S.COL[min(int(k), 3)] for k in C],
                                             linewidths=[S.WID[min(int(k), 3)] * 1.2 for k in C], zorder=4,
                                             capstyle="round"))
            ax.set_xlim(x0, x0 + size)
            ax.set_ylim(y0, y0 + size)
            ax.set_xticks([])
            ax.set_yticks([])
            t = name if name == "real OSM" else f"{lab}, {name}"
            ax.set_title(f"{t}\n{key} window (median terrain slope {ms:.0%})", fontsize=11)
    hand = [Line2D([], [], color="#c0392b", lw=2.4, label="main road"),
            Line2D([], [], color="#1f4e9c", lw=1.0, label="local street"),
            Line2D([], [], color="#2e8b57", lw=0.8, label="path / stairs"),
            Patch(fc="#d35400", alpha=0.6, label="block < 500 m²"),
            Patch(fc="#f5c542", alpha=0.45, label="block 500–2,500 m²")]
    fig.legend(handles=hand, loc="lower center", ncol=5, fontsize=11, frameon=False)
    fig.suptitle(f"KAIST / Gung-dong, seed 2: minimum block size {SHOW:,.0f} m² ({lab}), 768 m zooms, 10 m contours",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(D.OUT / f"minblock_{tag}_zoom_s2.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
