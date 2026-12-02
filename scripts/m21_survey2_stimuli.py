"""Second informal "which town is real?" survey (pilot of the instrument, not study data): is it the mode / configuration
or the hand-picked seeds that made the older demos look real?

Survey 1 (scripts/m21_survey_stimuli.py) showed the current whole-town generator on train-H; this one shows, in exactly
the same drawing style, already generated networks of
  * tile mode (2 km domain, 512 m windows), F1 + F4: the network-aware sampler with SMC ("NA-SMC") and with a fixed
    budget ("NA-fixed"), on the Machu Picchu and Petra site benchmarks (outputs/sites/<site>/, cropped to the site's
    city limits) and on the KAIST village (outputs/m16/kaist/m17_cache, cropped to the village limits as in
    scripts/m17_village_compare.py);
  * the M12 hard-grade-rules generator (tile mode, original version) on the same three sites;
  * the hierarchical least-cost generator (grade-capped procedural main roads first, then growth from the network;
    "M21 C-proc", neural proposer), plain run without connectors / stairs, on the KAIST 4096 m whole-town record and the
    steep train-H towns UC_1376 and UC_5077 (data/processed/m21/ablation/<town>/runs, seeds 1-3), and on Orcasitas
    (dev-H area, PI-approved site; data/processed/m21/orcasitas/structure/runs, "clean" graph, seeds 1-2).
Nothing is generated here.

Seeds: for every (configuration, site) cell the seeds are drawn by a fixed RNG (--rng) from the seeds that exist,
before any map is looked at; the two PI-picked demo seeds (NA-SMC F1+F4 Machu Picchu seed 2, NA-fixed F1+F4 Petra
seed 1) are added when the draw did not already include them. key.json records which seeds were drawn and which were
picked by eye.

Drawing (identical to survey 1): hillshade of the site's own terrain, the same square window for both maps (the city
limits / settlement polygon with a 15 % margin, 900 m minimum), uniform dark lines, a scale bar, 900 px JPG. Only
streets a car could use on both sides (generated pedestrian pieces and real footways / paths / steps are left out).
Where the generated streets were cropped to city limits (site benchmarks, KAIST village) the real network is cropped by
the same function; the whole-town records are drawn uncropped on both sides, as in survey 1.

Never touches sealed data (M12 test split, M15 / M17 held-out metros, hold-H, study-H, sealed/).

    python scripts/m21_survey2_stimuli.py [--out outputs/m21/survey2] [--rng 20261203]
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "themes" / "latin_caribbean" / "scripts")]

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import m21_survey_stimuli as S1                                    # survey 1's drawing code, reused unchanged

CPROC = "CprocF+j40+dp8+tc+tl0.5+bt3+dt4+bc1"                     # X1's best C-proc configuration
M21 = ROOT / "data" / "processed" / "m21"
SITE_NAME = {"machu_picchu": "Machu Picchu", "petra": "Petra", "kaist_village": "KAIST village",
             "KAIST": "KAIST (whole town)", "UC_1376": "UC_1376 (Nova Friburgo)", "UC_5077": "UC_5077 (Yemen)",
             "ORCASITAS": "Orcasitas (Madrid)"}
# configuration -> (descriptive label, short label, sites, seeds available per site, random seeds drawn per site)
CONFIGS = {
    "nasmc": ("tile mode, network-aware sampler with SMC (NA-SMC), F1 + F4", "tile NA-SMC F1+F4",
              {"machu_picchu": (1, 2, 3), "petra": (1, 2, 3), "kaist_village": (1, 2, 3)}, 2),
    "nafixed": ("tile mode, network-aware sampler with fixed budget (NA-fixed), F1 + F4", "tile NA-fixed F1+F4",
                {"machu_picchu": (1, 2, 3), "petra": (1, 2, 3), "kaist_village": (1, 2, 3)}, 2),
    "hr": ("tile mode, M12 hard grade rules (M12-HR)", "tile hard grade rules",
           {"machu_picchu": (1, 2, 3), "petra": (1, 2, 3), "kaist_village": (1, 2, 3)}, 1),
    "cproc": ("hierarchical least-cost generator: grade-capped main roads first, then growth from the network "
              "(M21 C-proc, neural proposer, no connectors / stairs)", "hierarchical least-cost",
              {"KAIST": (1, 2, 3), "UC_1376": (1, 2, 3), "UC_5077": (1, 2, 3), "ORCASITAS": (1, 2)}, None),
}
PICKED = {("nasmc", "machu_picchu", 2), ("nafixed", "petra", 1)}   # the PI's demo seeds
SITE_KEY = {"nasmc": ("NA-SMC", "F1 + F4"), "nafixed": ("NA-fixed", "F1 + F4"), "hr": ("M12-HR", "original")}


# ---------------------------------------------------------------- design (seeds fixed before looking at maps)
def design(rng) -> list[dict]:
    rows = []
    for cfg, (_, _, sites, k) in CONFIGS.items():
        for site, avail in sites.items():
            n = k if k is not None else (2 if len(avail) >= 3 else 1)
            drawn = sorted(int(s) for s in rng.choice(avail, size=n, replace=False))
            for s in drawn:
                rows.append({"cfg": cfg, "site": site, "seed": s, "random_draw": True,
                             "picked_by_eye": (cfg, site, s) in PICKED})
            for c, st, s in PICKED:
                if c == cfg and st == site and s not in drawn:
                    rows.append({"cfg": cfg, "site": site, "seed": s, "random_draw": False, "picked_by_eye": True})
    return rows


# ---------------------------------------------------------------- terrain adapters (the dict survey 1's draw() reads)
def terrain_4m(elev, water, L):
    from scipy import ndimage
    z = ndimage.gaussian_filter(np.asarray(elev, float), 3.0)          # display only: hides the 30 m DEM cells
    return {"elev": z, "water": np.asarray(water) > 0, "x0": -256.0, "y1": L + 256.0, "res": 4.0, "shape": z.shape}


def mask_window(mask, L):
    """Square around the mask's pixels (row 0 = north, 4 m, 256 m margin), 15 % margin, 900 m minimum, inside [0, L]."""
    r, c = np.nonzero(mask)
    x0, x1 = -256 + c.min() * 4.0, -256 + (c.max() + 1) * 4.0
    y1, y0 = L + 256 - r.min() * 4.0, L + 256 - (r.max() + 1) * 4.0
    side = float(np.clip(max(x1 - x0, y1 - y0) * 1.15, 900, L))
    cx = float(np.clip((x0 + x1) / 2, side / 2, L - side / 2))
    cy = float(np.clip((y0 + y1) / 2, side / 2, L - side / 2))
    return cx - side / 2, cy - side / 2, side


def segs(g) -> np.ndarray:
    return np.asarray(g.nodes)[np.asarray(g.edges)]


# ---------------------------------------------------------------- sources
class Sites:
    """Machu Picchu / Petra site benchmarks: the cropped graphs of city_graphs.pkl (site_benchmark.crop to the city
    limits); real vehicular OSM cropped by the same function (it is stored there as ('real', 'vehicular', 0))."""
    def __init__(self):
        self.c = {}

    def get(self, site):
        if site not in self.c:
            from site_benchmark import Site
            st = Site(site)
            big = np.load(st.data / "terrain.npz")
            mask = np.load(st.data / "city_mask.npz")["mask"]
            graphs = pickle.loads((st.out / "city_graphs.pkl").read_bytes())
            sl, _, _ = st.slope({"elev": big["elev"]})
            self.c[site] = dict(st=st, T=terrain_4m(big["elev"], big["water"], st.L), mask=mask, graphs=graphs,
                                win=mask_window(mask, st.L), slope=float(np.median(sl[mask]) * 100),
                                area=float(mask.sum() * 16 / 1e6))
        return self.c[site]

    def pair(self, cfg, site, seed):
        from site_benchmark import key_of
        d = self.get(site)
        lab, ver = SITE_KEY[cfg]
        g = d["graphs"][(lab, ver, seed)]
        r = d["graphs"][("real", "vehicular", 0)]
        return dict(T=d["T"], win=d["win"], real=segs(r), gen=segs(g), slope=d["slope"], area=d["area"],
                    gen_src=f"outputs/sites/{site}/city_graphs.pkl[({lab!r}, {ver!r}, {seed})] (= cache/"
                            f"{key_of(lab, ver)}_s{seed}.pkl, site_benchmark.crop to the city limits)",
                    real_src=f"data/processed/sites/{site}/real_vehicular.pkl, site_benchmark.crop to the city limits")


class Village:
    """KAIST village: campus-wide tile-mode generations (all_cache: originals, m17_cache: F1 + F4), cropped to the
    village limits by kaist_village.crop (generated streets with both ends inside, real main roads everywhere); the
    real KAIST vehicular streets (m17_graphs.pkl['real']) cropped by the same function."""
    def __init__(self):
        self.d = None

    def get(self):
        if self.d is None:
            from scipy import ndimage
            from m16_kaist_campus import L, anchors, domain
            big, (x0, y0), crs = domain()
            anchor = anchors(x0, y0, crs)
            mask = np.load(ROOT / "outputs" / "latin_caribbean" / "kaist_village" / "village_mask.npz")["mask"]
            real = pickle.loads((ROOT / "outputs" / "m16" / "kaist" / "m17_graphs.pkl").read_bytes())["real"]
            z = ndimage.gaussian_filter(big["elev"].astype(float), 4.0)
            gy, gx = np.gradient(z, 4.0)
            self.d = dict(L=L, anchor=anchor, mask=mask, real=real, T=terrain_4m(big["elev"], big["water"], L),
                          win=mask_window(mask, L), slope=float(np.median(np.hypot(gx, gy)[mask]) * 100),
                          area=float(mask.sum() * 16 / 1e6))
        return self.d

    def pair(self, cfg, seed):
        from kaist_village import crop
        from site_benchmark import key_of
        d = self.get()
        lab, ver = SITE_KEY[cfg]
        cache = "all_cache" if ver == "original" else "m17_cache"
        f = ROOT / "outputs" / "m16" / "kaist" / cache / f"{key_of(lab)}_s{seed}.pkl"
        g = pickle.loads(f.read_bytes())["graph"]
        gv, _ = crop(g, d["anchor"], d["mask"], d["L"])
        rv, _ = crop(d["real"], d["anchor"], d["mask"], d["L"])
        return dict(T=d["T"], win=d["win"], real=segs(rv), gen=segs(gv), slope=d["slope"], area=d["area"],
                    gen_src=str(f.relative_to(ROOT)) + ", kaist_village.crop to the village limits",
                    real_src="outputs/m16/kaist/m17_graphs.pkl['real'] (KAIST vehicular + service), same crop")


def town_paths(sid):
    import m20_towns as MT
    if sid == "KAIST":
        from m20_kaist_wholetown import kaist_paths
        return kaist_paths()
    if sid == "ORCASITAS":                                          # as m21_orcasitas.site_paths (branch m21-structure)
        from urbanmorph.terrain import water
        base = M21 / "orcasitas" / "wholetown"

        class SitePaths(MT.Paths):
            def __init__(self):
                self.scratch = False
                self.raw, self.cities, self.osm_cache = base / "raw", base / "cities", base / "osm_cache"
                self.sites, self.towns, self.out = base / "sites", base / "towns", base / "out"
                water.CLIPS, water.CACHE = self.cities, self.osm_cache
        return SitePaths()
    return MT.Paths(scratch=False)


def cproc_file(sid, seed) -> tuple[Path, str]:
    if sid == "ORCASITAS":
        return M21 / "orcasitas" / "structure" / "runs" / f"{CPROC}+H__s{seed:02d}.pkl.gz", "clean"
    return M21 / "ablation" / sid / "runs" / f"{CPROC}__neural__s{seed:02d}.pkl.gz", "clean"


class Towns:
    """M20 whole-town records (4096 m): the hierarchical least-cost generator's plain ('clean') graph, uncropped, and
    the real vehicular OSM network (native vertices), uncropped, as survey 1."""
    def __init__(self):
        self.c = {}

    def get(self, sid):
        if sid not in self.c:
            from m20_towns import load_town
            real = load_town(sid, town_paths(sid))
            self.c[sid] = dict(real=real, win=S1.window(real), **S1.terrain_stats(real))
        return self.c[sid]

    def pair(self, sid, seed):
        d = self.get(sid)
        f, arm = cproc_file(sid, seed)
        r = pickle.loads(gzip.open(f).read())
        assert r["seed"] == seed and r.get("done", True)
        g = r[arm]
        n = np.asarray(g["nodes"], float).reshape(-1, 2)
        e = np.asarray(g["edges"], int).reshape(-1, 2)
        if "kind" in g:                                            # vehicular pieces only (never present in 'clean')
            e = e[np.asarray(g["kind"]) == 0]
        return dict(T=d["real"]["terrain32"], win=d["win"], real=S1.real_segments(d["real"]["vehicular"]["native"]),
                    gen=n[e], slope=d["median_slope_pct"], area=d["area_km2"],
                    gen_src=f"{f.relative_to(ROOT)} ['{arm}']",
                    real_src=f"m20_towns.load_town({sid!r}) vehicular native (OSM), uncropped")


# ---------------------------------------------------------------- measures inside the window
def window_stats(S: np.ndarray, win) -> dict:
    """km of street per km2 inside the window (segments clipped to it) and connected pieces among the segments that
    touch the window (endpoints joined when within 0.5 m)."""
    import shapely
    x0, y0, side = win
    if len(S) == 0:
        return {"km_per_km2": 0.0, "pieces": 0}
    lines = shapely.linestrings(S)
    clipped = shapely.clip_by_rect(lines, x0, y0, x0 + side, y0 + side)
    km = float(shapely.length(clipped).sum() / 1000)
    sel = ~shapely.is_empty(clipped) & (shapely.length(clipped) > 0)
    P = np.round(S[sel].reshape(-1, 2) / 0.5).astype(np.int64)
    _, inv = np.unique(P, axis=0, return_inverse=True)
    inv = inv.ravel().reshape(-1, 2)
    par = np.arange(inv.max() + 1)

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for a, b in inv:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    roots = {find(a) for a in inv[:, 0]}
    return {"km_per_km2": round(km / (side / 1000) ** 2, 2), "pieces": len(roots)}


# ---------------------------------------------------------------- contact sheet
def contact_sheet(rows, out: Path):
    from PIL import Image
    n = len(rows)
    fig, axes = plt.subplots(n, 2, figsize=(9, 4.7 * n), dpi=80)
    for i, r in enumerate(rows):
        for j, side in enumerate(("real", "gen")):
            ax = axes[i, j]
            ax.imshow(Image.open(out / "img" / f"{r['pair']}_{'r' if side == 'real' else 'g'}.jpg"))
            ax.axis("off")
            if side == "real":
                t = f"{r['pair']} REAL - {r['site']}\n{r['real']['km_per_km2']} km/km2, {r['real']['pieces']} pieces"
            else:
                how = "PICKED by eye" if r["picked_by_eye"] else "random seed"
                t = (f"GENERATED - {r['gen']} s{r['seed']} ({how})\n"
                     f"{r['generated']['km_per_km2']} km/km2, {r['generated']['pieces']} pieces")
            ax.set_title(t, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / "check_sheet.jpg", format="jpg", pil_kwargs={"quality": 80})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "m21" / "survey2"))
    ap.add_argument("--rng", type=int, default=20261203)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("img", "pub"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.rng)
    plan = design(rng)                                             # seeds fixed here, before any map is drawn
    sites, village, towns = Sites(), Village(), Towns()
    rows = []
    for i, p in enumerate(plan):
        key = f"q{i + 1:02d}"
        if p["site"] in ("machu_picchu", "petra"):
            d = sites.pair(p["cfg"], p["site"], p["seed"])
        elif p["site"] == "kaist_village":
            d = village.pair(p["cfg"], p["seed"])
        else:
            d = towns.pair(p["site"], p["seed"])
        S1.draw(d["real"], {"terrain32": d["T"]}, d["win"], out / "img" / f"{key}_r.jpg")
        S1.draw(d["gen"], {"terrain32": d["T"]}, d["win"], out / "img" / f"{key}_g.jpg")
        real_left = bool(rng.random() < 0.5)
        L_, R_ = ("r", "g") if real_left else ("g", "r")
        for side, src in (("L", L_), ("R", R_)):
            (out / "pub" / f"{key}{side}.jpg").write_bytes((out / "img" / f"{key}_{src}.jpg").read_bytes())
        rows.append({"pair": key, "site": SITE_NAME[p["site"]], "site_id": p["site"],
                     "configuration": CONFIGS[p["cfg"]][0], "gen": CONFIGS[p["cfg"]][1], "seed": p["seed"],
                     "picked_by_eye": p["picked_by_eye"], "random_draw": p["random_draw"], "real_left": real_left,
                     "window_m": round(d["win"][2]), "window_xy0_m": [round(d["win"][0], 1), round(d["win"][1], 1)],
                     "median_slope_pct": round(d["slope"], 2), "area_km2": round(d["area"], 2),
                     "real": window_stats(d["real"], d["win"]), "generated": window_stats(d["gen"], d["win"]),
                     "gen_source": d["gen_src"], "real_source": d["real_src"]})
        print(json.dumps({k: rows[-1][k] for k in ("pair", "site", "gen", "seed", "picked_by_eye", "real", "generated")}),
              flush=True)
    order = [r["pair"] for r in rows]
    rng.shuffle(order)
    by = {r["pair"]: r for r in rows}
    (out / "key.json").write_text(json.dumps({"rng": a.rng, "picked_by_eye": sorted(map(list, PICKED)),
                                              "seed_rule": "per (configuration, site) cell, seeds drawn without "
                                                           "replacement by numpy default_rng(rng) before drawing; "
                                                           "PI-picked demo seeds added if not drawn",
                                              "rows": rows, "order": order}, indent=1))
    (out / "trials.json").write_text(json.dumps([{"id": k, "realLeft": by[k]["real_left"], "gen": by[k]["gen"],
                                                  "slope": by[k]["median_slope_pct"], "area": by[k]["area_km2"],
                                                  "win": by[k]["window_m"], "source": by[k]["site"]} for k in order]))
    contact_sheet(rows, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
