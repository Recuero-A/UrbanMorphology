"""Milestone 21 exploratory figures (KAIST): the M20 figure style (hillshade, 50 m contours, campus outline, 2 km
square, scale bar) for the structure prototype of scripts/m21_structure.py.

    python scripts/m21_fig.py quick --runs NAME__s01,... [--out FILE]   a quick grid of runs (raw / clean / hybrid)
    python scripts/m21_fig.py arterials                                  procedural vs real arterials
    python scripts/m21_fig.py final --creal X --cproc Y --best Z --best2 W [--seed2 2]
    python scripts/m21_fig.py ingredients --runs A,B,C,D (seed 1)
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D

import m21_structure as M

C_REAL, C_GEN, C_ART, C_CON, C_H1, C_H2, C_PED = "#c0392b", "#1f4e9c", "#111111", "#00a0b0", "#ff7a00", "#e0189a", "#0fa57a"
halo = [pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()]
dark = [pe.Stroke(linewidth=3.6, foreground="#222"), pe.Normal()]


class Base:
    def __init__(self):
        import shapely
        import m20_kaist_wholetown as K
        self.K = K
        self.real = M.load_real()
        self.L = float(self.real["L"])
        x0u, y0u = self.real["origin_utm_sw"]
        self.sqb = self.real["polygon"].bounds
        self.box = shapely.box(*self.sqb)
        z, xs, ys = K.terrain_display(self.real["terrain32"], self.L)
        self.z, self.X, self.Y = z, *np.meshgrid(xs, ys)
        self.shade = LightSource(315, 40).shade(z, cmap=plt.cm.Greys_r, vert_exag=3.0, blend_mode="soft",
                                                vmin=z.min() - 120, vmax=z.max() + 30)
        self.lv = np.arange(np.floor(z.min() / 10) * 10, z.max() + 10, 10)
        self.rings = K.campus_rings(x0u, y0u)
        self.real_S = M.segs_of_graph(self.real["vehicular"]["native"])

    def panel(self, ax, title, layers, sub, centre=None):
        L = self.L
        ax.imshow(self.shade, extent=(0, L, 0, L), origin="upper", interpolation="bilinear")
        ax.contour(self.X, self.Y, self.z, levels=[v for v in self.lv if v % 50 == 0], colors="#6b5a3e",
                   linewidths=0.6, alpha=0.7)
        for k, (S, c, w) in enumerate(layers):
            if len(S):
                ax.add_collection(LineCollection(S, colors=c, linewidths=w, capstyle="round", zorder=3 + k,
                                                 path_effects=halo if k else None))
        for px, py in self.rings:
            ax.plot(px, py, color="#ffd21f", lw=1.8, zorder=20, path_effects=dark)
        bx0, by0, bx1, by1 = self.sqb
        ax.plot([bx0, bx1, bx1, bx0, bx0], [by0, by0, by1, by1, by0], color="#111", lw=1.2, ls="--", zorder=20)
        if centre is not None:
            ax.plot(*centre, marker="*", ms=16, color="#ffd21f", mec="#111", mew=1.2, zorder=21)
        ax.plot([150, 650], [150, 150], color="k", lw=4, zorder=22)
        ax.text(400, 200, "500 m", ha="center", fontsize=11, zorder=22, bbox=dict(fc="w", ec="none", alpha=.8))
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=15, fontweight="bold", loc="left", pad=8 + 17 * len(sub))
        ax.text(0, 1.006, "\n".join(sub), transform=ax.transAxes, fontsize=11.5, va="bottom", color="#333",
                linespacing=1.3)


def gsegs(gj, sel=None):
    N = np.array(gj["nodes"], float).reshape(-1, 2)
    E = np.array(gj["edges"], int).reshape(-1, 2)
    if sel is not None:
        E = E[sel]
    return N[E] if len(E) else np.zeros((0, 2, 2))


def on_any(S, ref, tol=2.5):
    import shapely
    if not len(S) or not len(ref):
        return np.zeros(len(S), bool)
    tree = shapely.STRtree(shapely.linestrings(ref))
    _, d = tree.query_nearest(shapely.points(S.mean(1)), return_distance=True, all_matches=False)
    return d < tol


def mline(m, km_only=False):
    if not m:
        return ""
    s = f"{m['km_sq']:.1f} km in the square, {m['km_dom']:.0f} km in the domain"
    if km_only:
        return s
    fa = m.get("face_median_ha")
    return (s, f"{m['components']} pieces (largest {100 * m['largest_share']:.0f} % of length), "
               f"{m['intersections_sq']} junctions in sq., dead ends {100 * m['deadend_share']:.0f} %, "
               f"median block {fa:.2f} ha" if fa is not None else "")


def layers_of(r, stage="clean", hybrid=False):
    """Segments by role: arterials (given), connectors (E), the rest; with hybrid, H1 / H2 / stairs split."""
    art = gsegs(r["anchor"]) if "anchor" in r else np.zeros((0, 2, 2))
    if hybrid and "hybrid" in r:
        hg = r["hybrid"]["graph"]
        K_ = np.array(hg["kind"], int)
        S = gsegs(hg)
        base = gsegs(r["clean"])
        veh = K_ == 0
        isb = on_any(S, base)
        out = {"base": S[veh & isb], "added": S[veh & ~isb], "ped": S[K_ > 0]}
        A = out["base"]
        isa = on_any(A, art) if len(art) else np.zeros(len(A), bool)
        out["art"], out["base"] = A[isa], A[~isa]
        return out
    S = gsegs(r[stage])
    isa = on_any(S, art) if len(art) else np.zeros(len(S), bool)
    con = np.asarray(r.get("connector_segs", []), float).reshape(-1, 2, 2) if stage == "clean" else np.zeros((0, 2, 2))
    isc = on_any(S, con) if len(con) else np.zeros(len(S), bool)
    return {"art": S[isa], "con": S[isc & ~isa], "base": S[~isa & ~isc]}


def stage_quick(a):
    B = Base()
    names = a.runs.split(",")
    rs = [(n, M.get_pkl(M.OUT / "runs" / f"{n}.pkl.gz")) for n in names]
    cols = 3 if a.what == "all" else 1
    fig, axs = plt.subplots(len(rs), cols, figsize=(9 * cols, 9.6 * len(rs)), squeeze=False)
    for row, (n, r) in enumerate(rs):
        st = ["raw", "clean", "hybrid"] if a.what == "all" else [a.what]
        for j, stg in enumerate(st):
            ax = axs[row, j]
            if stg == "hybrid" and "hybrid" not in r:
                ax.axis("off")
                continue
            ly = layers_of(r, "raw" if stg == "raw" else "clean", hybrid=stg == "hybrid")
            layers = [(ly["base"], C_GEN, 0.7), (ly.get("art", []), C_ART, 1.6), (ly.get("con", []), C_CON, 1.8),
                      (ly.get("added", []), C_H1, 2.0), (ly.get("ped", []), C_PED, 1.8)]
            m = r["m_" + stg] if stg != "hybrid" else r["m_hybrid"]
            ml = mline(m)
            B.panel(ax, f"{n} [{stg}]", [x for x in layers if len(x[0])], list(ml), centre=r["centre"])
    fig.tight_layout()
    out = Path(a.out) if a.out else M.FIGS / "scratch" / f"quick_{names[0]}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=a.dpi or 70)
    print(out)


def stage_arterials(a):
    B = Base()
    art = M.get_pkl(M.OUT / "arterials_proc.pkl.gz")
    real_art = M.arterials_real(B.real)
    fig, axs = plt.subplots(1, 2, figsize=(18, 9.8))
    m1 = M.metrics(M.segs_of_graph(real_art), B.box, B.L)
    m2 = M.metrics(M.segs_of_graph(art["graph"]), B.box, B.L)
    B.panel(axs[0], "Real OSM major roads (C-real input)", [(B.real_S, "#e8a0a0", 0.6),
                                                             (M.segs_of_graph(real_art), C_REAL, 1.8)],
            [mline(m1, True)])
    ex = np.array(art["exits"])
    B.panel(axs[1], "Procedural arterials (C-proc input, terrain only)", [(M.segs_of_graph(art["graph"]), C_ART, 2.0)],
            [mline(m2, True)], centre=art["centre"])
    if len(ex):
        axs[1].plot(ex[:, 0], ex[:, 1], "o", color="#ff7a00", ms=8, zorder=30)
    for p in art["subs"]:
        axs[1].plot(*p, "s", color="#00a0b0", ms=9, zorder=30)
    fig.tight_layout()
    out = M.FIGS / "scratch" / "arterials.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)
    print(out)

def run(n):
    return M.get_pkl(M.OUT / "runs" / f"{n}.pkl.gz")


def std_layers(r, hybrid=False):
    ly = layers_of(r, "clean", hybrid=hybrid)
    out = [(ly["base"], C_GEN, 0.7), (ly.get("art", []), C_ART, 1.7), (ly.get("con", []), C_CON, 2.0)]
    if hybrid:
        out += [(ly.get("added", []), C_H1, 2.2), (ly.get("ped", []), C_PED, 2.0)]
    return [x for x in out if len(x[0])]


def subline(m, r=None, extra=""):
    a, b = mline(m)
    t = f", {r['wall_s'] / 60:.1f} min" if r is not None else ""
    return [a + t, b] + ([extra] if extra else [])


def stage_final(a):
    import json
    B = Base()
    rm = json.loads((M.OUT / "real_metrics.json").read_text())
    DL = M.DLm()
    g20 = DL.get_jgz(M.M20_GATE / "a0" / "s01.json.gz")
    S20 = gsegs(g20["graph"])
    cr, cp, bh, b2 = run(a.creal), run(a.cproc), run(a.besth), run(a.best2)
    rv, rs = rm["real_vehicular"], rm["real_with_service"]
    panels = [
        ("Real OSM streets", [(B.real_S, C_REAL, 1.1)],
         [f"{rv['km_sq']:.1f} km in the square ({rs['km_sq']:.0f} with service roads), {rv['km_dom']:.0f} km in the domain",
          f"{rv['components']} pieces (largest {100 * rv['largest_share']:.0f} %), {rv['intersections_sq']} junctions in sq. "
          f"({rs['intersections_sq']} with service), dead ends {100 * rv['deadend_share']:.0f} %",
          f"median block {rv['face_median_ha']:.2f} ha ({rs['face_median_ha']:.2f} ha with service roads)"], None),
        ("Current M20: density cap only (κ = 1.25), seed 1", [(S20, C_GEN, 0.7)],
         subline(rm["m20_gate_s1"]) + [f"{g20['seconds'] / 60:.0f} min"], None),
        (f"C-real: REAL main roads given + grown local streets, seed 1", std_layers(cr),
         subline(cr["m_clean"], cr, a.creal_note), cr["centre"]),
        (f"C-proc: procedural main roads (no street data), seed 1", std_layers(cp),
         subline(cp["m_clean"], cp, a.cproc_note), cp["centre"]),
        (f"{a.besth_title} + H1 + H2, seed 1", std_layers(bh, hybrid=True),
         subline(bh["m_hybrid"], bh, "H1/H2 added {:.1f} km vehicular, {:.1f} km stairs/ramps (domain)".format(
             bh["hybrid"]["km"].get("vehicular", 0) - bh["m_clean"]["km_dom"],
             sum(v for k, v in bh["hybrid"]["km"].items() if k != "vehicular"))), bh["centre"]),
        (f"{a.best2_title}, seed 2", std_layers(b2), subline(b2["m_clean"], b2), b2["centre"]),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(27, 22))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.855, bottom=0.1, wspace=0.03, hspace=0.17)
    for ax, (t, layers, sub, c) in zip(axs.ravel(), panels):
        B.panel(ax, t, layers, sub, centre=c)
    leg = [Line2D([], [], color=C_REAL, lw=2, label="real OSM streets (vehicular classes)"),
           Line2D([], [], color=C_ART, lw=2.2, label="main roads (given: real or procedural)"),
           Line2D([], [], color=C_GEN, lw=2, label="generated local streets"),
           Line2D([], [], color=C_CON, lw=2.4, label="E: component connectors (grade-aware)"),
           Line2D([], [], color=C_H1, lw=2.6, label="H1 + H2 added vehicular (connectors, switchbacks)"),
           Line2D([], [], color=C_PED, lw=2.2, label="H2: stairs / stepped ramps"),
           Line2D([], [], color="#ffd21f", lw=1.8, label="KAIST main campus", path_effects=dark),
           Line2D([], [], color="#111", lw=1.2, ls="--", label="2 km KAIST square"),
           Line2D([], [], marker="*", color="#ffd21f", mec="#111", ms=14, lw=0, label="town centre (terrain only)")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.01, 0.962), ncol=5, frameon=False, fontsize=14)
    fig.text(0.01, 0.085, "\n".join(textwrap.fill(t, 230) for t in a.notes.split("|")), fontsize=13, va="top",
             linespacing=1.5)
    fig.suptitle("KAIST whole-town (4.1 km): M21 structure prototype — grow from the network, minimum spacing, main roads "
                 "first, straightening, clean-up", x=0.01, ha="left", fontsize=21, fontweight="bold", y=0.985)
    out = M.FIGS / "kaist_structure_prototype.png"
    fig.savefig(out, dpi=a.dpi or 95)
    print(out)


def stage_ingredients(a):
    B = Base()
    names = a.runs.split(",")
    titles = a.titles.split("|")
    fig, axs = plt.subplots(2, 3, figsize=(27, 21))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.08, wspace=0.03, hspace=0.16)
    import json
    rm = json.loads((M.OUT / "real_metrics.json").read_text())
    DL = M.DLm()
    g20 = DL.get_jgz(M.M20_GATE / "a0" / "s01.json.gz")
    B.panel(axs[0, 0], "Current M20: density cap only, seed 1", [(gsegs(g20["graph"]), C_GEN, 0.7)],
            subline(rm["m20_gate_s1"]))
    for ax, n, t in zip(axs.ravel()[1:], names, titles):
        r = run(n)
        stg = "clean" if r["cfg"]["clean"] else "raw"
        layers = std_layers(r) if stg == "clean" else [(gsegs(r["raw"]), C_GEN, 0.7)]
        B.panel(ax, t, layers, subline(r["m_" + stg], r), centre=r["centre"])
    for ax in axs.ravel()[1 + len(names):]:
        ax.axis("off")
    fig.suptitle("KAIST, seed 1: the effect of each ingredient (A grow from the network, B 30 m spacing + 0.15 ha "
                 "face minimum, D straightening, E clean-up)", x=0.01, ha="left", fontsize=20, fontweight="bold", y=0.985)
    fig.text(0.01, 0.07, "\n".join(textwrap.fill(t, 230) for t in a.notes.split("|")), fontsize=13, va="top",
             linespacing=1.5)
    out = M.FIGS / "kaist_structure_ingredients.png"
    fig.savefig(out, dpi=a.dpi or 80)
    print(out)

OUT3D = ROOT / "outputs" / "trialcities" / "kaist_tropical" / "kaist_m21_structure_s1"


def stage_glb(a):
    """Terrain (FABDEM 32 m cubic on 8 m, three slope materials) + street ribbons as plain-colour meshes (the viewer
    ignores vertex colours), as scripts/m20_kaist_wholetown.py stage glb."""
    import json
    from scipy import ndimage
    from m19_petra_a5_3d import glb, normals
    real = M.load_real()
    r = run(a.besth)
    L = float(real["L"])
    t32 = real["terrain32"]
    Z = np.asarray(t32["elev"], float)
    Z = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    RES3, STEP, LIFT = 8.0, 4.0, 0.35
    xs = np.arange(0, L + RES3 / 2, RES3)
    ys = xs[::-1]

    def surf(x, y):
        return ndimage.map_coordinates(Z, [(t32["y1"] - np.asarray(y)) / t32["res"] - 0.5,
                                           (np.asarray(x) - t32["x0"]) / t32["res"] - 0.5], order=3, mode="nearest")
    XX, YY = np.meshgrid(xs, ys)
    E = surf(XX.ravel(), YY.ravel()).reshape(XX.shape)
    h, w = E.shape
    P = np.c_[XX.ravel(), E.ravel(), -YY.ravel()].astype(np.float32)
    rr = np.arange(h - 1)[:, None] * w + np.arange(w - 1)[None, :]
    I = np.c_[rr.ravel(), (rr + w).ravel(), (rr + 1).ravel(), (rr + 1).ravel(), (rr + w).ravel(), (rr + w + 1).ravel()]
    I = I.astype(np.uint32)
    gy, gx = np.gradient(E, RES3)
    slope = (np.hypot(gx, gy).ravel() * 100)[I].mean(1)
    N = normals(P, I.ravel())
    meshes = []
    for name, lo, hi, rgb in (("terrain_flat", -1, 8, [0.47, 0.56, 0.33]), ("terrain_slope", 8, 25, [0.36, 0.47, 0.28]),
                              ("terrain_steep", 25, 1e9, [0.24, 0.35, 0.22])):
        tri = I[(slope > lo) & (slope <= hi)]
        if len(tri):
            u, inv = np.unique(tri.ravel(), return_inverse=True)
            meshes.append((name, P[u], N[u], None, inv.astype(np.uint32), rgb + [1]))

    def ribbons(segs, width, lift):
        Ps, Is = [], []
        for p, q in segs:
            Ls = float(np.hypot(*(q - p)))
            if Ls < 0.5:
                continue
            n = max(2, int(np.ceil(Ls / STEP)) + 1)
            pts = p + (q - p) * np.linspace(0, 1, n)[:, None]
            d = (q - p) / Ls
            off = np.array([-d[1], d[0]]) * width / 2
            side = np.r_[pts + off, pts - off]
            if (side < 0).any() or (side > L).any():
                continue
            zz = surf(side[:, 0], side[:, 1]) + lift
            o = sum(len(x) for x in Ps)
            Ps.append(np.c_[side[:, 0], zz, -side[:, 1]])
            i = np.arange(n - 1)
            Is.append(np.c_[o + i, o + n + i, o + i + 1, o + i + 1, o + n + i, o + n + i + 1].ravel())
        P_ = np.concatenate(Ps).astype(np.float32)
        I_ = np.concatenate(Is).astype(np.uint32)
        return P_, normals(P_, I_), None, I_
    ly = layers_of(r, "clean", hybrid="hybrid" in r)
    for name, key, rgba, wd, lift in (("streets_local", "base", [0.18, 0.18, 0.2, 1], 6.0, LIFT),
                                      ("streets_main", "art", [0.08, 0.08, 0.09, 1], 10.0, LIFT + 0.05),
                                      ("streets_connectors", "con", [0.0, 0.55, 0.65, 1], 6.0, LIFT + 0.1),
                                      ("streets_hybrid_H1_H2", "added", [0.95, 0.45, 0.10, 1], 6.0, LIFT + 0.15),
                                      ("stairs_ramps_H2", "ped", [0.85, 0.80, 0.70, 1], 3.0, LIFT + 0.2)):
        S = ly.get(key, [])
        if len(S):
            Pr, Nr, _, Ir = ribbons(S, wd, lift)
            meshes.append((name, Pr, Nr, None, Ir, rgba))
    OUT3D.mkdir(parents=True, exist_ok=True)
    glb(meshes, OUT3D / "scene.glb")
    allS = np.concatenate([x for x in (ly["base"],) if len(x)])
    c = np.asarray(r["centre"])
    mid = allS.mean(1)
    ln = np.linalg.norm(allS[:, 1] - allS[:, 0], axis=1)
    dc = np.linalg.norm(mid - c, axis=1)
    dc[(ln < 20) | (dc < 150)] = np.inf                 # a local street segment, off the central junction
    i = int(np.argmin(dc))
    p0 = mid[i]
    d = allS[i][1] - allS[i][0]
    look = p0 + d / max(float(np.linalg.norm(d)), 1e-6) * 60.0
    z0, zl = float(surf([p0[0]], [p0[1]])[0]), float(surf([look[0]], [look[1]])[0])
    view = {"spawn": [float(p0[0]), z0 + 1.7, float(-p0[1])], "look_at": [float(look[0]), zl + 1.7, float(-look[1])],
            "extent": L, "source": a.besth}
    (OUT3D / "viewer.json").write_text(json.dumps(view))
    print(OUT3D / "scene.glb", f"{(OUT3D / 'scene.glb').stat().st_size / 1e6:.0f} MB")


def stage_shot(a):
    import json
    import subprocess
    from m20_kaist_wholetown import GODOT
    L = json.loads((OUT3D / "viewer.json").read_text())["extent"]
    cmd = [str(GODOT), "--path", str(ROOT / "godot" / "viewer"), "--", "--glb", str(OUT3D / "scene.glb"),
           "--viewer", str(OUT3D / "viewer.json"), "--light", "sunset", "--shot", str(OUT3D / "shot"),
           "--extent", f"{L:g}"]
    print(" ".join(cmd), flush=True)
    return subprocess.run(["nice", "-n", "10", *cmd]).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--runs", default="")
    ap.add_argument("--what", default="all")
    ap.add_argument("--out", default="")
    ap.add_argument("--dpi", type=int, default=0)
    for k in ("creal", "cproc", "besth", "best2", "besth_title", "best2_title", "creal_note", "cproc_note", "notes",
              "titles"):
        ap.add_argument("--" + k, default="")
    a = ap.parse_args()
    {"quick": stage_quick, "arterials": stage_arterials, "final": stage_final,
     "ingredients": stage_ingredients, "glb": stage_glb, "shot": stage_shot}[a.stage](a)


if __name__ == "__main__":
    main()
