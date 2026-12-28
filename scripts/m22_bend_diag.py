"""Diagnosis (user question, 25 Dec 2026; descriptive, not a pre-registered test): where do the sharp bends and the
tiny blocks of the KAIST / Gung-dong demo come from, and does dead-end closing cause them?

Inputs: the final KAIST demo results (outputs/m22/hier/kaist_gungdong/results/domain_tngl_final__s{1,2,3}.json.gz):
(b) retrained local-street model + guarantee pass, (c) = (b) + block closure; real OSM vehicular ways as reference.
Edge sources in (c): main road (class 0-1), path (3), closing link (edge not in (b)), slope-rule detour / connector
(a class-2 edge touching a node on an 8 m router cell centre), model street (the rest).
Measures, per terrain-slope band at the point (8 m terrain, 24 m smoothing; flat < 5 %, gentle 5-15 %, steep >= 15 %):
* sharp bends per km of street: each street between junctions resampled every 5 m; a bend is a run of points where
  the direction over 10 m before vs 10 m after turns by more than 60 degrees;
* tiny blocks per km2: faces of the drivable network (real: vehicular ways) smaller than 2,500 m2 (50 m x 50 m).
Outputs: outputs/m22/hier/kaist_gungdong/bends/ (bends_numbers.csv, bends_zoom_s2.png, bends_chart.png).
    .venv/bin/python scripts/m22_bend_diag.py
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
import m22_hier_site as S  # noqa: E402

OUT = S.OUT / "bends"
BANDS = [("flat < 5 %", 0.0, 0.05), ("gentle 5–15 %", 0.05, 0.15), ("steep ≥ 15 %", 0.15, 9.0)]
SHARP_DEG, STEP, ARM = 60.0, 5.0, 10.0
TINY_M2 = 2500.0
BORDER = 60.0
SRC = ["model street", "slope-rule detour / connector", "closing link", "main road"]


def load(seed):
    r = json.loads(gzip.decompress(S.result_file("tngl", seed, "final").read_bytes()))
    gb, gc = r["graph"], r["closure"]["graph"]
    to = lambda g: (np.asarray(g["nodes"], float), np.asarray(g["edges"], int).reshape(-1, 2), np.asarray(g["cls"], int))
    return to(gb), to(gc)


def slope_field(z8, L):
    from scipy import ndimage
    H = z8.shape[0]
    z = ndimage.gaussian_filter(np.nan_to_num(z8, nan=float(np.nanmean(z8))), 24 / 8.0)
    gy, gx = np.gradient(z, 8.0)
    s = np.hypot(gx, gy)

    def at(P):
        P = np.atleast_2d(P)
        r = np.clip(((L - P[:, 1]) / 8.0).astype(int), 0, H - 1)
        c = np.clip((P[:, 0] / 8.0).astype(int), 0, H - 1)
        return s[r, c]
    return at


def band_of(sl):
    out = np.zeros(len(sl), int)
    for i, (_, lo, hi) in enumerate(BANDS):
        out[(sl >= lo) & (sl < hi)] = i
    return out


def sources(Nb, Eb, Nc, Ec, Cc, H, W):
    """Source id per edge of (c) (index into SRC); paths get -1."""
    from urbanmorph.graphs.main_roads import _rc, _xy
    grid = np.hypot(*(Nc - _xy(_rc(Nc, H, W), H)).T) < 1e-6
    inb = {tuple(sorted(e)) for e in Eb.tolist()}
    src = np.zeros(len(Ec), int)
    src[grid[Ec].any(1)] = 1
    src[[tuple(sorted(e)) not in inb for e in Ec.tolist()]] = 2
    src[np.isin(Cc, (0, 1))] = 3
    src[Cc == 3] = -1
    return src


def chains(N, E):
    """Streets between junctions: lists of node ids (through degree-2 nodes) and the edge ids along them."""
    n = len(N)
    adj = [[] for _ in range(n)]
    for k, (a, b) in enumerate(E):
        adj[a].append((b, k))
        adj[b].append((a, k))
    deg = np.array([len(x) for x in adj])
    seen = np.zeros(len(E), bool)
    out = []
    for s in np.flatnonzero((deg != 2) & (deg > 0)):
        for v, k in adj[s]:
            if seen[k]:
                continue
            ids, ks, u = [s, v], [k], v
            seen[k] = True
            while deg[u] == 2:
                (w1, k1), (w2, k2) = adj[u]
                w, kk = (w2, k2) if k1 == ks[-1] else (w1, k1)
                if seen[kk]:
                    break
                seen[kk] = True
                ids.append(w)
                ks.append(kk)
                u = w
            out.append((ids, ks))
    return out


def bends(N, E, keep, sl_at, src=None):
    """Sharp bends and street length per slope band (and per source of the edge at the bend)."""
    km = np.zeros(len(BANDS))
    nb = np.zeros(len(BANDS))
    by_src = np.zeros((len(BANDS), len(SRC)))
    pts_all = []
    for ids, ks in chains(N, E[keep]):
        P = N[ids]
        seg = np.hypot(*np.diff(P, axis=0).T)
        s = np.r_[0, np.cumsum(seg)]
        if s[-1] < 2 * ARM + STEP:
            km[band_of(sl_at(P.mean(0, keepdims=True)))[0]] += s[-1] / 1000
            continue
        t = np.arange(0, s[-1] + 1e-9, STEP)
        Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
        b = band_of(sl_at(Q))
        np.add.at(km, b, STEP / 1000)
        m = int(ARM / STEP)
        d1, d2 = Q[m:-m] - Q[:-2 * m], Q[2 * m:] - Q[m:-m]
        ang = np.degrees(np.abs(np.arctan2(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0], (d1 * d2).sum(1))))
        flag = ang > SHARP_DEG
        if not flag.any():
            continue
        runs = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]) == 1)
        ends = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]) == -1)
        ek = np.asarray(keep).nonzero()[0][ks] if keep is not None else np.asarray(ks)
        for r0, r1 in zip(runs, ends):
            j = (r0 + r1 - 1) // 2 + m
            nb[b[j]] += 1
            pts_all.append(Q[j])
            if src is not None:
                e = ek[min(np.searchsorted(s, t[j], side="right") - 1, len(ek) - 1)]
                if src[e] >= 0:
                    by_src[b[j], src[e]] += 1
    return km, nb, by_src, np.array(pts_all).reshape(-1, 2)


def blocks(N, E, sl_at, L):
    import shapely
    lines = shapely.linestrings(N[E])
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(lines))))
    inner = shapely.box(BORDER, BORDER, L - BORDER, L - BORDER)
    faces = faces[shapely.within(faces, inner)]
    a = shapely.area(faces)
    c = shapely.get_coordinates(shapely.centroid(faces))
    return faces, a, band_of(sl_at(c)) if len(c) else np.zeros(0, int)


def band_km2(sl_grid_at, L):
    xs = np.arange(BORDER + 4, L - BORDER, 8.0)
    X, Y = np.meshgrid(xs, xs)
    b = band_of(sl_grid_at(np.c_[X.ravel(), Y.ravel()]))
    return np.bincount(b, minlength=len(BANDS)) * 64 / 1e6


def main():
    import pandas as pd
    from urbanmorph.graphs.main_roads import grid_from_domain
    OUT.mkdir(parents=True, exist_ok=True)
    st, big, mask4, _ = S.site_inputs()
    L = st.L
    z8, w8 = grid_from_domain(big["elev"], big["water"], L)
    H, W = z8.shape
    sl_at = slope_field(z8, L)
    land = band_km2(sl_at, L)
    RN, RE, RC = S.real_graph(st)
    veh = RC != 3
    rows = []
    keep_s2 = {}
    for name, seeds in (("real OSM", [0]), ("retrained, no closing", [1, 2, 3]), ("retrained + closing", [1, 2, 3])):
        for seed in seeds:
            if name == "real OSM":
                N, E, keep, src = RN, RE, veh, None
            else:
                (Nb, Eb, Cb), (Nc, Ec, Cc) = load(seed)
                if name == "retrained, no closing":
                    N, E, keep, src = Nb, Eb, Cb != 3, None
                else:
                    N, E, keep, src = Nc, Ec, Cc != 3, sources(Nb, Eb, Nc, Ec, Cc, H, W)
            km, nb, by_src, pts = bends(N, E, keep, sl_at, src)
            faces, area, fb = blocks(N, E[keep], sl_at, L)
            for i, (bn, _, _) in enumerate(BANDS):
                tiny = int(((area < TINY_M2) & (fb == i)).sum())
                allb = int((fb == i).sum())
                row = {"network": name, "seed": seed, "band": bn, "street_km": km[i], "sharp_bends": nb[i],
                       "bends_per_km": nb[i] / km[i] if km[i] else np.nan, "land_km2": land[i],
                       "tiny_blocks": tiny, "tiny_per_km2": tiny / land[i], "blocks_per_km2": allb / land[i],
                       "tiny_share_of_blocks": tiny / allb if allb else np.nan}
                if src is not None:
                    row.update({f"bends_from_{s}": by_src[i, j] for j, s in enumerate(SRC)})
                rows.append(row)
            if seed in (0, 2):
                keep_s2[name] = dict(N=N, E=E, keep=keep, src=src, pts=pts, faces=faces[area < TINY_M2])
            print(name, seed, "bends/km", np.round(nb / np.maximum(km, 1e-9), 2), "tiny/km2",
                  [int(((area < TINY_M2) & (fb == i)).sum() / land[i]) for i in range(3)], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bends_numbers.csv", index=False)
    agg = df.groupby(["network", "band"], sort=False).mean(numeric_only=True)
    print(agg[["street_km", "bends_per_km", "tiny_per_km2", "blocks_per_km2", "tiny_share_of_blocks"]].round(2))
    srcc = [c for c in df.columns if c.startswith("bends_from_")]
    print(df[df.network == "retrained + closing"].groupby("band", sort=False)[srcc].sum())
    print("land km2 per band", np.round(land, 2))
    zoom(st, big, mask4, keep_s2, sl_at, L)
    chart(agg)


def windows(sl_at, N, E, keep, L, size=768.0):
    """Densest 768 m window on steep ground and on flat ground (by generated street km)."""
    mid = (N[E[keep, 0]] + N[E[keep, 1]]) / 2
    ln = np.hypot(*(N[E[keep, 0]] - N[E[keep, 1]]).T)
    best = {}
    for x0 in np.arange(BORDER, L - size - BORDER + 1, 64.0):
        for y0 in np.arange(BORDER, L - size - BORDER + 1, 64.0):
            xs = np.arange(x0 + 16, x0 + size, 32.0)
            X, Y = np.meshgrid(xs, xs + (y0 - x0))
            ms = float(np.median(sl_at(np.c_[X.ravel(), Y.ravel()])))
            inside = (mid[:, 0] >= x0) & (mid[:, 0] < x0 + size) & (mid[:, 1] >= y0) & (mid[:, 1] < y0 + size)
            kmw = float(ln[inside].sum() / 1000)
            for key, ok in (("steep", ms >= 0.18), ("flat", ms < 0.04)):
                if ok and kmw > best.get(key, (0, None))[0]:
                    best[key] = (kmw, (x0, y0, ms))
    return {k: v[1] for k, v in best.items()}


def zoom(st, big, mask4, G, sl_at, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shapely
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon as MPoly
    from site_benchmark import MARGIN, contours, hillshade
    hs = hillshade(st, big, mask4)
    g = G["retrained + closing"]
    win = windows(sl_at, g["N"], g["E"], g["keep"], L)
    size = 768.0
    col_src = {0: "#1f4e9c", 1: "#f47230", 2: "#d6157a", 3: "#c0392b", -1: "#2e8b57"}
    wid_src = {0: 0.9, 1: 1.6, 2: 1.8, 3: 2.4, -1: 0.7}
    fig, axs = plt.subplots(2, 3, figsize=(18, 12))
    titles = [("retrained, no closing", "(b) retrained street model, no dead-end closing"),
              ("retrained + closing", "(c) same + dead-end closing"), ("real OSM", "real OSM streets and paths")]
    for row, key in enumerate(("steep", "flat")):
        x0, y0, ms = win[key]
        for col, (name, title) in enumerate(titles):
            ax = axs[row, col]
            ax.imshow(hs, extent=(-MARGIN, L + MARGIN, -MARGIN, L + MARGIN))
            contours(ax, st, big, step=10, lw=0.25)
            d = G[name]
            N, E = d["N"], d["E"]
            if name == "real OSM":
                RC = np.where(d["keep"], 2, 3)
                c = [{2: "#1f4e9c", 3: "#2e8b57"}[k] for k in RC]
                w = [{2: 1.0, 3: 0.7}[k] for k in RC]
            elif name == "retrained, no closing":
                (Nb, Eb, Cb), _ = load(2)
                c = [S.COL[k] for k in Cb]
                w = [S.WID[k] * 1.2 for k in Cb]
            else:
                c = [col_src[k] for k in d["src"]]
                w = [wid_src[k] for k in d["src"]]
            if d.get("faces") is not None and len(d["faces"]):
                ps = [MPoly(np.asarray(f.exterior.coords), closed=True) for f in d["faces"]
                      if f.intersects(shapely.box(x0, y0, x0 + size, y0 + size))]
                ax.add_collection(PatchCollection(ps, fc="#f2a600", ec="none", alpha=0.45, zorder=3))
            ax.add_collection(LineCollection(N[E], colors=c, linewidths=w, zorder=4, capstyle="round"))
            P = d["pts"]
            if len(P):
                ax.scatter(P[:, 0], P[:, 1], s=26, facecolors="none", edgecolors="#111", linewidths=0.9, zorder=5)
            ax.set_xlim(x0, x0 + size)
            ax.set_ylim(y0, y0 + size)
            ax.set_xticks([])
            ax.set_yticks([])
            lab = {"steep": f"steep hill window (median terrain slope {ms:.0%})",
                   "flat": f"flat window (median terrain slope {ms:.0%})"}[key]
            ax.set_title(f"{title}\n{lab}", fontsize=11)
    hand = [Line2D([], [], color="#c0392b", lw=2.4, label="main road"),
            Line2D([], [], color="#1f4e9c", lw=1.0, label="street drawn by the model"),
            Line2D([], [], color="#f47230", lw=1.6, label="slope-rule detour / connector (router, ≤ 12 %)"),
            Line2D([], [], color="#d6157a", lw=1.8, label="dead-end closing link"),
            Line2D([], [], color="#2e8b57", lw=0.8, label="path / stairs"),
            Patch(fc="#f2a600", alpha=0.45, label="tiny block (< 2,500 m², i.e. < 50 × 50 m)"),
            Line2D([], [], marker="o", ls="", mfc="none", mec="#111", label="sharp bend (> 60° within 20 m)")]
    fig.legend(handles=hand, loc="lower center", ncol=4, fontsize=11, frameon=False)
    fig.suptitle("KAIST / Gung-dong demo, seed 2 (the 3D city's plan): 768 m zooms, 10 m contours", fontsize=14)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(OUT / "bends_zoom_s2.png", dpi=150)
    plt.close(fig)
    print("windows", win)


def chart(agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nets = ["retrained, no closing", "retrained + closing", "real OSM"]
    cols = ["#257de0", "#f47230", "#00b894"]
    labels = ["retrained model, no closing", "retrained model + dead-end closing", "real OSM (vehicular)"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 10))
    x = np.arange(len(BANDS))
    wbar = 0.26
    for ax, (m, title, fmt) in zip(axs, [("bends_per_km", "Sharp bends (> 60° within 20 m) per km of street", "{:.1f}"),
                                         ("tiny_per_km2", "Tiny blocks (< 2,500 m²) per km² of land", "{:.0f}")]):
        for j, (n, c, lab) in enumerate(zip(nets, cols, labels)):
            v = [agg.loc[(n, b[0]), m] for b in BANDS]
            bars = ax.bar(x + (j - 1) * wbar, v, wbar - 0.02, color=c, label=lab, zorder=3)
            for r, val in zip(bars, v):
                ax.text(r.get_x() + r.get_width() / 2, r.get_height(), fmt.format(val), ha="center", va="bottom",
                        fontsize=11, color="#191919")
        ax.set_xticks(x, [b[0] for b in BANDS], fontsize=12)
        ax.set_xlabel("terrain slope at the point", fontsize=12, color="#666666")
        ax.set_title(title, fontsize=13, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", colors="#666666", length=0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=12, frameon=False)
    fig.suptitle("KAIST / Gung-dong demo: generated streets vs real (generated: mean of seeds 1–3)", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "bends_chart.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
