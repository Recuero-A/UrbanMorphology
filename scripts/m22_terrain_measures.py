"""M22 terrain description measures and street-terrain alignment check (protocol: docs/M22_LOG.md, 4 Dec 2026).

Stage contract:  list | run <id> | done <id> | summarize
Train data only: E1 accepted towns (frozen at first `list`), M20 train-H, M20 train-flat.
(a) U1b street grade (sum |dz| at 10 m spacing / length), (b) street-envelope slope (concave hull ratio 0.3 + 30 m),
(c) alignment check (81 street shifts, +-20 m by 5 m).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
os.chdir(ROOT)
import numpy as np
from scipy.ndimage import map_coordinates

OUT = ROOT / "outputs/m22/terrain"
RES = OUT / "results"
IDS = OUT / "ids.json"
STEP, RATIO, BUF = 10.0, 0.3, 30.0
SHIFTS = np.arange(-20, 21, 5)


def wq(v, w, q):
    o = np.argsort(v); v = v[o]; c = np.cumsum(w[o]); return float(np.interp(q * c[-1], c, v))


def ids():
    if IDS.exists():
        return json.load(open(IDS))
    out = []
    for f in sorted(glob.glob("data/processed/m22/walk/e1/results/*.json")):
        a = json.load(open(f))
        if a.get("outcome") == "accepted":
            out.append(["E1", a["id"]])
    for s, fn in [("M20H", "train_accepted.csv"), ("M20F", "train_flat_accepted.csv")]:
        out += [[s, a["id"]] for a in csv.DictReader(open("data/processed/m20/walk/" + fn))]
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = IDS.with_suffix(".tmp"); json.dump(out, open(tmp, "w")); os.replace(tmp, IDS)
    return out


def jid(s, i):
    return f"{s}_{i}"


def load(s, i):
    from m20_towns import load_town
    if s == "E1":
        import m22_e1_walk as E
        return load_town(i, E.P22())
    import m20_devlook as DL
    return load_town(i, DL.paths("train"))


def measure(r):
    import shapely
    from shapely.geometry import Point
    t = r["terrain32"]; Z = np.asarray(t["elev"], float); S = np.asarray(t["slope_pct"], float)

    def samp(A, x, y):
        return map_coordinates(A, [(t["y1"] - y) / t["res"] - 0.5, (x - t["x0"]) / t["res"] - 0.5], order=1, mode="nearest")

    g = r["vehicular"]["unit_native"]
    a = g.nodes[g.edges[:, 0]]; b = g.nodes[g.edges[:, 1]]; L = np.linalg.norm(b - a, axis=1); m = L >= 1
    a, b, L = a[m], b[m], L[m]
    n = np.ceil(L / STEP).astype(int) + 1
    eid = np.repeat(np.arange(len(L)), n)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    f = (np.arange(n.sum()) - np.repeat(start, n)) / np.repeat(n - 1, n)
    P = a[eid] + (b - a)[eid] * f[:, None]
    same = eid[1:] == eid[:-1]

    def grades(dx=0.0, dy=0.0):
        z = samp(Z, P[:, 0] + dx, P[:, 1] + dy)
        d = np.abs(np.diff(z)) * same
        return np.bincount(eid[1:], d, len(L)) / L * 100

    g0 = grades()
    out = dict(n_edges=int(len(L)), km=float(L.sum() / 1e3), u1b_grade_med=wq(g0, L, .5), u1b_share_gt8=float(L[g0 > 8].sum() / L.sum() * 100))
    # old U1(a) for comparison
    ga = np.abs(samp(Z, b[:, 0], b[:, 1]) - samp(Z, a[:, 0], a[:, 1])) / L * 100
    out["u1a_grade_med"] = wq(ga, L, .5)
    # (b) envelope
    hull = shapely.concave_hull(shapely.MultiPoint(P), ratio=RATIO).buffer(BUF)
    H, W = Z.shape
    cy, cx = np.mgrid[0:H, 0:W]
    X = t["x0"] + (cx + .5) * t["res"]; Y = t["y1"] - (cy + .5) * t["res"]
    inside = shapely.contains_xy(hull, X, Y)
    land = np.nan_to_num(np.asarray(t["land"], float)).astype(bool)
    unit = np.nan_to_num(np.asarray(t["unit"], float)).astype(bool)
    sel = inside & land
    out.update(env_slope_med=float(np.median(S[sel])) if sel.any() else None, env_cells=int(sel.sum()), env_area_km2=float(hull.area / 1e6),
               outline_slope_med=float(np.median(S[land & unit])) if (land & unit).any() else None,
               outline_area_km2=float(r["polygon"].area / 1e6), envelope_wkt=shapely.to_wkt(hull, rounding_precision=1))
    # (c) alignment
    curve = np.array([[wq(grades(dx, dy), L, .5) for dx in SHIFTS] for dy in SHIFTS])  # [iy, ix]
    k = np.argwhere(curve == curve.min())
    mags = [np.hypot(SHIFTS[j], SHIFTS[i]) for i, j in k]
    i, j = k[int(np.argmin(mags))]
    out.update(shifts=SHIFTS.tolist(), curve=curve.round(4).tolist(), opt_dx=int(SHIFTS[j]), opt_dy=int(SHIFTS[i]),
               opt_mag=float(np.hypot(SHIFTS[j], SHIFTS[i])), grade_at0=float(curve[4, 4]), grade_min=float(curve.min()),
               reduction=float(curve[4, 4] - curve.min()), reduction_rel=float((curve[4, 4] - curve.min()) / curve[4, 4]) if curve[4, 4] > 0 else None)
    return out


def run(j):
    f = RES / f"{j}.json"
    if f.exists():
        return 0
    s, i = next(x for x in ids() if jid(*x) == j)
    rec = dict(id=i, set=s, job=j, **measure(load(s, i)), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    RES.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp"); json.dump(rec, open(tmp, "w")); os.replace(tmp, f)
    return 0


def summarize():
    import pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = [json.load(open(f)) for f in sorted(RES.glob("*.json"))]
    d = pd.DataFrame([{k: v for k, v in r.items() if k not in ("curve", "shifts", "envelope_wkt")} for r in R])
    d.to_csv(OUT / "terrain_measures.csv", index=False)
    n_ids = pd.Series([s for s, _ in ids()]).value_counts().to_dict()
    lines = [f"frozen ids per set: {n_ids}; results: {d.set.value_counts().to_dict()}"]
    cols = ["outline_slope_med", "env_slope_med", "u1a_grade_med", "u1b_grade_med", "u1b_share_gt8", "opt_mag", "reduction", "reduction_rel"]
    lines.append(d.groupby("set")[cols].quantile([.1, .5, .9]).round(2).to_string())
    for s in ["E1", "M20H", "M20F"]:
        x = d[d.set == s]
        if len(x):
            lines.append(f"{s}: n={len(x)} |shift|<=5: {(x.opt_mag <= 5).mean()*100:.0f}%  >10: {(x.opt_mag > 10).mean()*100:.0f}%  "
                         f"mag counts {x.opt_mag.round(1).value_counts().sort_index().to_dict()}")
            fl = x[x.opt_mag > 10]
            if len(fl):
                lines.append("  flagged (>10 m): " + ", ".join(f"{a.id} ({a.opt_dx:+d},{a.opt_dy:+d}; {a.grade_at0:.2f}->{a.grade_min:.2f})" for a in fl.itertuples()))
    txt = "\n".join(lines); (OUT / "summary.txt").write_text(txt + "\n"); print(txt)
    # alignment figure
    fig, ax = plt.subplots(1, 2, figsize=(12, 8))
    bins = np.array([0, 2.5, 6, 8, 10.5, 12, 15.5, 18.5, 21, 25, 29])
    hill = d[d.set != "M20F"]; flat = d[d.set == "M20F"]
    ax[0].hist([hill.opt_mag, flat.opt_mag], bins=bins, label=[f"hill (E1 + M20 train-H, n={len(hill)})", f"flat (M20 train-flat, n={len(flat)})"], color=["#3b6ea8", "#c9a227"])
    ax[0].axvline(5.5, ls="--", c="k", lw=.8); ax[0].axvline(10.5, ls=":", c="r", lw=.8)
    ax[0].set_xlabel("|minimising shift| (m)"); ax[0].set_ylabel("towns"); ax[0].legend(); ax[0].set_title("Shift minimising median U1b street grade")
    byid = {r["job"]: r for r in R}
    ex = list(hill.sort_values("opt_mag").job.iloc[np.linspace(0, len(hill) - 1, 5).astype(int)]) + list(flat.job.iloc[:1])
    for jb in ex:
        r = byid[jb]; c = np.array(r["curve"]); cut = c[4] if abs(r["opt_dy"]) <= abs(r["opt_dx"]) else c[:, 4]
        ax[1].plot(SHIFTS, cut / c[4, 4], marker="o", label=f"{r['id']} ({r['set']}) opt ({r['opt_dx']:+d},{r['opt_dy']:+d})")
    ax[1].set_xlabel("shift along the axis of the optimum (m)"); ax[1].set_ylabel("median grade / grade at 0"); ax[1].legend(fontsize=8)
    ax[1].set_title("Grade vs shift, examples")
    fig.tight_layout(); fig.savefig(OUT / "alignment.png", dpi=110); plt.close(fig)
    # envelope figure
    import shapely
    from matplotlib.colors import LightSource
    ex = list(hill.sort_values("env_slope_med").job.iloc[np.linspace(0, len(hill) - 1, 5).astype(int)]) + list(flat.job.iloc[:1])
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    for a, jb in zip(axs.flat, ex):
        r = byid[jb]; T = load(r["set"], r["id"]); t = T["terrain32"]; Z = np.asarray(t["elev"], float)
        env = shapely.from_wkt(r["envelope_wkt"]); poly = T["polygon"]
        x0, y0, x1, y1 = env.union(poly).buffer(300).bounds
        ext = [t["x0"], t["x0"] + Z.shape[1] * t["res"], t["y1"] - Z.shape[0] * t["res"], t["y1"]]
        a.imshow(LightSource(315, 45).hillshade(np.nan_to_num(Z, nan=np.nanmean(Z)), dx=t["res"], dy=t["res"], vert_exag=2), cmap="gray", extent=ext)
        g = T["vehicular"]["unit_native"]
        for e in g.edges:
            p = g.nodes[e]; a.plot(p[:, 0], p[:, 1], c="#222", lw=.5)
        for gg, col, lab in [(poly, "#d62728", "GHSL outline"), (env, "#1f77b4", "street envelope")]:
            for pg in getattr(gg, "geoms", [gg]):
                a.plot(*pg.exterior.xy, c=col, lw=1.6, label=lab); lab = None
        a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{r['id']} ({r['set']}) env {r['env_slope_med']:.1f}% / outline {r['outline_slope_med']:.1f}%", fontsize=9)
    axs.flat[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "envelope.png", dpi=110); plt.close(fig)
    return 0


def main():
    a = sys.argv[1:]
    if a[0] == "list":
        print("\n".join(jid(*x) for x in ids()))
    elif a[0] == "done":
        return 0 if (RES / f"{a[1]}.json").exists() else 1
    elif a[0] == "run":
        return run(a[1])
    elif a[0] == "summarize":
        return summarize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
