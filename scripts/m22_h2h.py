"""Head-to-head comparison, Task A (town from scratch): every arm on the same 2,048 m crop and inputs, native and
"+ shared pass" (the m22 guarantee pass + block closure), scored by the same code as E3 (m22_e3.arm_record) and the
composite of docs/M22_HEAD2HEAD_PROTOCOL.md §5. Protocol: docs/M22_HEAD2HEAD_PROTOCOL.md (§2, §4, §10 amendment B2).

Inputs per town (Task A): 30 m terrain on the 8 m grid, water, GHSL built-up share, the default start point (densest
built cell, as the main-road stage), region = the crop, max drive grade 12 %. No real streets: our arm runs with
connect_to = none (the real border crossings used in E3 are switched off in this process only; m22_e3.py unchanged).

Class handling (fixed in B2 item 7): arms whose output has main-road classes keep them; class-less arms (one class
for every street) get the betweenness rule (mains = highest length-weighted betweenness up to the median real main share
of the tuning towns) on the graph that is measured (native graph for "native", final graph for "+ shared pass").
Class 3 (minor) is non-drivable in m22; an arm that does not model footpaths has its streets mapped to class 2.

Shared pass: given mains = the arm's class 0-1 edges under the cap (never changed by the pass, as ours); steep class 0-1
edges are passed as local edges (rerouted / stairs / removed like any local street; a rerouted piece becomes class 2);
anchor = the start point (used only when the arm has no mains). Then block closure.

    python scripts/m22_h2h.py run ARM TOWN SEED KNOB         one run -> outputs/m22/h2h/taskA/<arm>/<town>__s<seed>__k<knob>.json.gz
    python scripts/m22_h2h.py smoke [TOWN]                    every implemented arm at its default knob, seed 1
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

OUT = Path(os.environ.get("H2H_OUT", ROOT / "outputs" / "m22" / "h2h" / "taskA"))
NORMALISE = os.environ.get("H2H_RAW", "0") != "1"     # H2H_RAW=1: secondary analysis, baselines enter the pass as drawn
L, W, CAP, MAX_PATH = 2048.0, 512.0, 0.12, 0.35
TUNING = ROOT / "configs" / "m22_h2h_tuning_towns.txt"
VEC_SUMMARY = ROOT / "outputs" / "m22" / "h2h" / "vectorise_check" / "summary.json"
GRIDS = ROOT / "configs" / "m22_h2h_grids.json"         # amendment D2: tuning configurations per arm (C1 = default)
GRIDS_OURS = ROOT / "configs" / "m22_h2h_grids_ours.json"   # amendment H: ours' 12 configurations (C1 = frozen)
# default knob per arm (the arm's published / prior default); the 5 density settings are fixed in the tuning phase
DEFAULT_KNOB = {"ours": 1.0, "galin_P": 1.0, "tracer": 1.0, "learned_A0": 1.0, "lcp": 1.0, "citygen": 1.0}
NATIVE_CLASSES = {"ours": True, "galin_P": False, "tracer": False, "learned_A0": True, "lcp": False, "citygen": True}


def md5(p):
    return hashlib.md5((ROOT / p).read_bytes()).hexdigest()


def put_jgz(f: Path, obj):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as h:
        json.dump(obj, h, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    tmp.rename(f)


def result_file(arm, sid, seed, knob, cfg="C1"):
    return OUT / arm / f"{sid}__s{seed}__k{knob:g}__{cfg}.json.gz"


def grid_params(arm, cfg):
    """Parameters of configuration ``cfg`` of ``arm`` (amendment D2): C1 = {} (the arm's default), others list only
    what differs from C1. Unknown configurations are refused."""
    if arm == "ours":                                   # amendment H: ours gets the same tuning budget
        if cfg == "C1":
            return {}
        return dict(json.loads(GRIDS_OURS.read_text())[cfg])
    G = json.loads(GRIDS.read_text()) if GRIDS.exists() else {}
    if cfg == "C1" and cfg not in G.get(arm, {}):
        return {}
    return dict(G[arm][cfg])


def versions():
    """Package versions recorded in every result (outputs of the R / Node arms differ slightly across builds)."""
    import importlib.metadata as md
    v = {"python": platform.python_version()}
    for k in ("numpy", "scipy", "networkx", "shapely", "scikit-image", "torch"):
        try:
            v[k] = md.version(k)
        except md.PackageNotFoundError:
            pass
    return v


# ---------------------------------------------------------------- inputs (same for every arm)
def inputs(sid):
    import m22_e0_diagnosis as E0
    import m22_e3 as E3
    import m22_hier as H
    import urbanmorph.graphs.main_roads as MR
    from m22_road_classes import Field
    H.guard_train(sid)
    real, site, dom, (ox, oy) = H.crop_inputs(sid)
    z8, w8 = MR.grid_from_domain(dom["elev"], dom["water"], L)
    n8 = z8.shape[0]
    dens0 = H.density_grid(real, ox, oy, n8)
    P = MR.MainParams(max_drive_grade=CAP)
    tg, _ = MR.built_targets(dens0, np.ones_like(dens0, bool), P)       # route_mains' own default start
    start = MR._xy(tg[:1], n8)[0] if len(tg) else np.array([L / 2, L / 2])
    R = MR.Router(z8, w8, CAP)
    start = R.cells_xy([R.snap(start)])[0]
    del R
    F = Field(real["terrain32"])
    Cpoly, land = E0.unit_C(real, ox, oy), E0.land_km2(F, ox, oy)
    dens_cells = E3.block_mean(dens0)
    land_cells = E3.block_mean(w8.astype(float)) < 0.5
    gr = real["vehicular"]["unit_native"]
    RN, RE, RC = np.asarray(gr.nodes, float), np.asarray(gr.edges, int), np.asarray(gr.edge_class, int)
    rm = {**E0.measure(RN, RE, RC, Cpoly, F, land), **H.added_measures(RN, RE, RC, Cpoly, land),
          **E3.grade_dist(RN - [ox, oy], RE, z8, Cpoly, ox, oy), **H.shape_measures(RN, RE, RC, Cpoly, land)}
    rkm = E3.cell_km(RN - [ox, oy], RE)
    rm["density_spearman"] = E3.spearman(dens_cells[land_cells], rkm[land_cells])
    return {"sid": sid, "real": real, "site": site, "dom": dom, "ox": ox, "oy": oy, "z8": z8, "w8": w8, "dens0": dens0,
            "start": np.asarray(start, float), "F": F, "Cpoly": Cpoly, "land": land, "dens_cells": dens_cells,
            "land_cells": land_cells, "rm": rm}


def common(inp, given_n):
    return dict(start_xy=inp["start"][None], ct_xy=np.zeros((0, 2)), ct_reached=np.zeros(0, bool), hexc=None,
                Cpoly=inp["Cpoly"], F=inp["F"], land=inp["land"], ox=inp["ox"], oy=inp["oy"],
                dens_cells=inp["dens_cells"], land_cells=inp["land_cells"], mains_xy_terms=None, given_n=given_n)


def main_share():
    return float(json.loads(VEC_SUMMARY.read_text())["main_share_rule"])


def class_rule(N, E, C):
    """B2 item 7 on the drivable edges; class-3 edges stay class 3."""
    from m22_vectorise_check import class_rule as cr
    C = np.asarray(C, int).copy()
    drv = C != 3
    if drv.sum() == 0:
        return C
    C[drv] = cr(N, E[drv], main_share(), exact=True)       # exact: machine-independent ties (log, 28 Dec)
    return C


def score(N, E, C, inp, given_n):
    import m22_e3 as E3
    rec = E3.arm_record(N, E, C, inp["z8"], CAP, MAX_PATH, **common(inp, given_n))
    rec["composite"] = comp(rec["gen"], inp["rm"])
    return rec


def comp(gen, real):
    """§5 composite on the same derived measures as the all-pairs study (blocks per junction = blocks / junctions)."""
    from m22_factorial_summary import composite, measures
    return composite(measures(gen), measures(real))


PIECE_M = 25.0           # pass granularity: mean length of our local-stage edges entering the frozen pass (25.5 m)


def _coarsen(P, step):
    """Indices of the vertices kept so that consecutive kept vertices are about `step` m apart along the polyline (only
    original vertices; runs of short pieces are merged, pieces longer than step are kept as they are)."""
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    keep, last, i = [0], 0, 1
    while i < len(P) - 1:
        if s[i] - s[last] >= step:
            j = i if (i - 1 == last or (s[i] - s[last] - step) <= (step - (s[i - 1] - s[last]))) else i - 1
            keep.append(j)
            last = j
            i = j + 1
        else:
            i += 1
    if s[-1] - s[last] < 0.5 * step and len(keep) > 1:           # a short last piece joins the previous one
        keep.pop()
    keep.append(len(P) - 1)
    return np.array(keep)


def _dp(P, tol):
    """Douglas-Peucker on a polyline: indices of the kept vertices (end points always kept)."""
    keep = np.zeros(len(P), bool)
    keep[[0, -1]] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = P[i], P[j]
        ab = b - a
        n = np.hypot(*ab)
        Q = P[i + 1:j] - a
        d = np.abs(ab[0] * Q[:, 1] - ab[1] * Q[:, 0]) / n if n > 0 else np.hypot(*Q.T)
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return np.flatnonzero(keep)


def coarsen_local(N, E, C, given, step=PIECE_M, tol=None):
    """Street chains that are not given mains re-cut into pieces of about `step` m (_coarsen; Douglas-Peucker with
    tolerance tol instead when tol is given). Junctions, ends, nodes touching a given main and nodes where the class
    changes are kept, so connectivity and classes are unchanged; node ids are kept."""
    import m22_hier as H
    N, E, C, given = np.asarray(N, float), np.asarray(E, int).reshape(-1, 2), np.asarray(C, int), np.asarray(given, bool)
    loc = np.flatnonzero(~given)
    if not len(loc):
        return E, C, given
    fixed = np.zeros(len(N), bool)
    fixed[E[given].ravel()] = True
    cls_at = [set() for _ in range(len(N))]
    for (a, b), c in zip(E[loc].tolist(), C[loc].tolist()):
        cls_at[a].add(c)
        cls_at[b].add(c)
    fixed |= np.array([len(x) > 1 for x in cls_at])
    out_e, out_c, covered = [], [], np.zeros(len(loc), bool)
    for ids, ks in H.graph_chains(len(N), E[loc]):
        covered[ks] = True
        c = int(C[loc[ks[0]]])
        cut = [0] + [i for i in range(1, len(ids) - 1) if fixed[ids[i]]] + [len(ids) - 1]
        for i0, i1 in zip(cut[:-1], cut[1:]):
            sub = ids[i0:i1 + 1]
            kept = [sub[i] for i in (_dp(N[sub], tol) if tol is not None else _coarsen(N[sub], step))]
            out_e += [(x, y) for x, y in zip(kept[:-1], kept[1:]) if x != y]
            out_c += [c] * (len(kept) - 1)
    rest = loc[~covered]                                       # pure cycles: unchanged
    E2 = np.vstack([E[given], E[rest], np.array(out_e, int).reshape(-1, 2)])
    C2 = np.r_[C[given], C[rest], np.array(out_c, int)]
    G2 = np.r_[np.ones(int(given.sum()), bool), np.zeros(len(rest) + len(out_e), bool)]
    key = np.sort(E2, 1)
    _, first = np.unique(key, axis=0, return_index=True)       # repeated edges after simplification: first kept
    first = np.sort(first)
    return E2[first], C2[first], G2[first]


def shared_pass(N, E, C, inp):
    import m22_hier as H
    import urbanmorph.graphs.main_roads as MR
    N, E, C = np.asarray(N, float), np.asarray(E, int).reshape(-1, 2), np.asarray(C, int)
    g = MR.validate(N, E, inp["z8"], None) if len(E) else np.zeros(0)
    given = np.isin(C, (0, 1)) & (g <= CAP)
    if given.any():                                          # only the largest connected main network is fixed
        lab, _ = H.components(N, E[given])
        ln = np.hypot(*(N[E[given, 0]] - N[E[given, 1]]).T)
        big = int(np.argmax(np.bincount(lab[E[given, 0]], weights=ln)))
        gi = np.flatnonzero(given)
        given[gi[lab[E[gi, 0]] != big]] = False
    orig = {(min(x, y), max(x, y)): c for (x, y), c in zip(E.tolist(), C.tolist()) if c in (0, 1)}
    C = np.where(np.isin(C, (0, 1)) & ~given, 2, C)          # steep or detached "mains" enter the pass as local streets
    n_in = len(E)
    if NORMALISE:
        E, C, given = coarsen_local(N, E, C, given)
    Nv, Ev, Cv, _, rep = H.guarantee(N, E, C, given, CAP, MAX_PATH, True, True, inp["z8"], inp["w8"], anchor=inp["start"])
    rep["pre_dp_edges"] = [n_in, int(len(E))]
    rep.pop("connectors", None)
    Nc, Ec, Cc, crep = H.block_closure(Nv, Ev, Cv, CAP, inp["z8"], inp["w8"])
    Cc = np.asarray(Cc, int).copy()                          # the pass keeps node ids: surviving native mains keep their class
    back = [k for k, (x, y) in enumerate(np.asarray(Ec, int).tolist()) if Cc[k] == 2 and (min(x, y), max(x, y)) in orig]
    for k in back:
        x, y = Ec[k]
        Cc[k] = orig[(min(x, y), max(x, y))]
    return Nc, Ec, Cc, {"pass": rep, "closure": crep, "given_mains": int(given.sum()), "mains_relabelled": len(back)}


# ---------------------------------------------------------------- arms (native graph in crop metres, M22 classes)
def merge(gs, offs):
    nodes, edges, cls, k = [], [], [], 0
    for g, (dx, dy) in zip(gs, offs):
        if g is None or g.n == 0:
            continue
        nodes.append(g.nodes + [dx, dy])
        edges.append(g.edges + k)
        cls.append(np.asarray(g.classes(), int))
        k += g.n
    if not nodes:
        return np.zeros((0, 2)), np.zeros((0, 2), int), np.zeros(0, int)
    return np.vstack(nodes), np.vstack(edges), np.concatenate(cls)


def offsets():
    n = int(L // W)
    return [(c * W, r * W) for r in range(n) for c in range(n)]


def _no_extra(arm, prm):
    if prm:
        raise ValueError(f"{arm}: unknown configuration keys {sorted(prm)}")


def start_window(inp):
    """(window index j, start in that window's tile metres); windows are offsets() / window_tiles order."""
    x, y = map(float, inp["start"])
    n = int(L // W)
    c, r = min(int(x // W), n - 1), min(int(y // W), n - 1)
    return r * n + c, np.array([x - c * W, y - r * W])


def arm_galin_P(inp, seed, knob, cfg="C1", alpha=4.0, gmax=None, layout="gabriel", detour=1.8, chaikin=2, **prm):
    """Baseline P (M12): Poisson junction seeds + Gabriel graph + slope-cost least-cost links, per 512 m window, merged
    without joining (as on the KAIST site). Amendment D: the Task A cap is a hard limit on every grid step (D1), the
    start point is a forced seed of its window, grid settings (D2). Knob: multiplier of the reference junction
    density (D3)."""
    from urbanmorph.experiments.references import TH, median_density
    from urbanmorph.graphs.procedural_terrain import sample_P
    from urbanmorph.graphs.tc_global import window_tiles
    from urbanmorph.graphs.terrain_generate import terrain_of
    _no_extra("galin_P", prm)
    js, sl = start_window(inp)
    tiles = window_tiles(inp["dom"], L)
    gs = [sample_P(terrain_of(t), np.random.default_rng([seed, j]), knob * median_density(), TH, alpha=alpha,
                   gmax=gmax, hard_cap=CAP, layout=layout, detour=detour, chaikin_passes=chaikin,
                   seeds=sl[None] if j == js else None) for j, t in enumerate(tiles)]
    N, E, C = merge(gs, offsets())
    return N, E, np.where(C == 3, 2, C), {"density": knob * median_density(), "start_window": js}


class TerrainMix:
    """A heading field for the tracer (``weights`` + ``direction(kind, p)``, all field_tracer uses): the style field's
    directions mixed with a terrain-aligned cross field (major direction along the contour of the 8 m terrain smoothed
    with sigma 64 m; the 4-fold circle makes 'across' the minor direction). Amendment D1 / D2."""

    def __init__(self, sf, w_terrain, z8, dx, dy):
        from scipy import ndimage
        zs = ndimage.gaussian_filter(np.asarray(z8, float), 64.0 / 8.0, mode="nearest")
        gy, gx = np.gradient(zs, 8.0)
        self.ang = np.arctan2(-gy, gx) + np.pi / 2           # row 0 = north: dz/dy = -d/drow
        self.n, self.dx, self.dy, self.sf = zs.shape[0], dx, dy, sf
        base = {k: v * (1 - w_terrain) for k, v in sf.weights.items()} if w_terrain < 1 else {}
        self.weights = {**base, "terrain": float(w_terrain)}

    def direction(self, kind, m):
        if kind != "terrain":
            return self.sf.direction(kind, m)
        x, y = float(m[0]) + self.dx, float(m[1]) + self.dy
        c = int(np.clip(x // 8, 0, self.n - 1))
        r = int(np.clip((L - y) // 8, 0, self.n - 1))
        return float(self.ang[r, c])


def arm_tracer(inp, seed, knob, cfg="C1", field="organic", amp=45.0, scale=250.0, terrain_w=0.0, **prm):
    """M15 tensor-field tracer (Chen et al. 2008-style streamlines), per 512 m window. Amendment D: the start point as
    the first seed of its window (D1); field / amplitude / scale / terrain-field weight (D2); knob: d_sep = 78 m /
    sqrt(knob), step fixed at 26 m, length budget 6 km x max(1, knob) per window (D3). No native grade cap (Chen 2008
    has none; its frozen M15 default is off): the cap reaches it through the shared pass only (D1)."""
    from urbanmorph.graphs.field_tracer import trace
    from urbanmorph.graphs.style import StyleField
    from urbanmorph.graphs.tc_global import window_tiles
    from urbanmorph.graphs.tc_potentials import Potentials
    from urbanmorph.graphs.tc_sampler import SamplerConfig
    _no_extra("tracer", prm)
    styles = json.loads((ROOT / "configs" / "m15_style.json").read_text())["styles"]
    base = "organic" if field == "terrain" else field
    st = dict(styles[base])
    if base == "organic":
        st.update(style_amp_deg=float(amp), style_scale_m=float(scale))
    wt = 1.0 if field == "terrain" else float(terrain_w)
    sc = SamplerConfig(**st)
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    js, sl = start_window(inp)
    d_sep, budget = 78.0 / np.sqrt(knob), 6.0 * max(1.0, knob)
    gs, hits = [], 0
    for j, (t, (dx, dy)) in enumerate(zip(window_tiles(inp["dom"], L), offsets())):
        d = {**t, "site": f"{inp['sid']}_w{j}"}
        sf = StyleField.build(sc, d["site"], seed)
        if wt > 0:
            sf = TerrainMix(sf, wt, inp["z8"], dx, dy)
        g, stt = trace(d, sf, pots, np.random.default_rng([seed, j]), step=26.0, d_sep=d_sep, max_km=budget,
                       grade_cap="off", start_xy=sl if j == js else None)
        hits += int(stt.get("budget_hit", 0))
        gs.append(g)
    N, E, C = merge(gs, offsets())
    return N, E, np.where(C == 3, 2, C), {"field": field, "terrain_w": wt, "d_sep_m": d_sep, "budget_km": budget,
                                          "windows_budget_hit": hits, "start_window": js}


def arm_learned_A0(inp, seed, knob, cfg="C1", masked=False, lam_dead=None, temperature=0.5, **prm):
    """Unconstrained learned: the frozen M18/M19 A0 sampler (TNg_s0 backbone, terrain potentials, SMC), no routed mains,
    no guarantee (m22_e0_diagnosis.arm_sampler on this crop). Amendment D: pedestrian class masked (E0 MaskMinor),
    dead-end weight and displacement temperature (D2); knob: stop-logit bias -ln(knob), 0 at x1 (D3). No native cap,
    start or built-up input (its family is unconstrained; TNg_s0's built-up channel was zero in pretraining)."""
    import math
    import torch
    torch.set_num_threads(1)
    import m20_devlook as DL
    import m22_e0_diagnosis as E0
    from m16_kaist_all import AnchoredGlobalNet
    from m19_arms import Arm
    from urbanmorph.experiments.backbones import load_backbone
    from urbanmorph.experiments.graph_io import graph_to_json
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.m14_sampler import net_preset
    from urbanmorph.graphs.tc_potentials import Potentials
    _no_extra("learned_A0", prm)
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method(DL.METHOD)
    model, names, norm, _ = load_backbone(DL.BB, "cpu")
    over = {**DL.a0_params("none"), **E0.ARM_OVER["full"], "temperature": float(temperature),
            "stop_bias": -math.log(knob)}
    if lam_dead is not None:
        over["lam_dead"] = float(lam_dead)
    scfg = net_preset(m.preset, **{**m.overrides, **over})
    bases = (DL.RoundLog,) + ((E0.MaskMinor,) if masked else ()) + (Arm, AnchoredGlobalNet)
    S_ = type("S_", bases, {})
    sm = S_(model, {**inp["dom"], "site": f"{inp['site'].cfg['id']}_{DL.METHOD}"}, L, names, norm, pots, scfg)
    sm.anchor = None
    sm._arm_init("A0", seed)
    sm.voc_log = None
    gs = sm.run(seed)
    gj = graph_to_json(gs[0])
    N = np.asarray(gj["nodes"], float).reshape(-1, 2)
    return N, np.asarray(gj["edges"], int).reshape(-1, 2), np.asarray(gj["cls"], int), {
        "backbone": DL.BB, "method": DL.METHOD, "masked": bool(masked), "lam_dead": over["lam_dead"],
        "temperature": float(temperature), "stop_bias": over["stop_bias"]}


class CropSite:
    """The interface scripts/m18_external.py expects of a site (n, L, x0, y0, crs, data, domain(), xy_grid(),
    data/city_mask.npz), on the 2,048 m crop. City limits = the crop (Task A region); work files per run."""

    def __init__(self, inp, key):
        from site_benchmark import MARGIN, RES
        self.L, self.n = L, inp["dom"]["elev"].shape[0]
        self.crs = inp["real"]["crs"]
        x0, y0 = inp["real"]["origin_utm_sw"][:2]
        self.x0, self.y0 = float(x0) + inp["ox"], float(y0) + inp["oy"]
        self.data = OUT / "_work" / key
        self.data.mkdir(parents=True, exist_ok=True)
        self._dom = inp["dom"]
        X, Y = self.xy_grid()
        mask = (X > 0) & (X < L) & (Y > 0) & (Y < L) & self._dom["valid"].astype(bool)
        np.savez_compressed(self.data / "city_mask.npz", mask=mask)
        self.cfg = {"id": inp["sid"]}

    def domain(self):
        return {k: v.copy() for k, v in self._dom.items()}

    def xy_grid(self):
        from site_benchmark import MARGIN, RES
        xs = -MARGIN + (np.arange(self.n) + 0.5) * RES
        ys = self.L + MARGIN - (np.arange(self.n) + 0.5) * RES
        return np.meshgrid(xs, ys)


def ref_km_per_km2():
    """Reference street density for density-target arms: median real km / km2 of the 5 E2 tuning towns (from the
    vectoriser check's real measures; tuning towns are training towns, so this uses no evaluation data)."""
    import pandas as pd
    d = pd.read_csv(VEC_SUMMARY.parent / "runs.csv")
    return float(d.groupby("town").real_km_per_km2.first().median())


def on_site_grid(site, grid8):
    """An 8 m crop grid (row 0 north, [0, L]^2) sampled at the site's 4 m domain cells (nearest; 0 outside the crop)."""
    X, Y = site.xy_grid()
    n8 = grid8.shape[0]
    c, r = np.floor(X / 8).astype(int), np.floor((L - Y) / 8).astype(int)
    inside = (c >= 0) & (c < n8) & (r >= 0) & (r < n8)
    out = np.zeros(X.shape)
    out[inside] = grid8[r[inside], c[inside]]
    return out


def built_anchors(inp, site, big, mask, k):
    """Amendment D1: the start point, then farthest-point sampling over the top quarter of the land cells inside the
    limits ranked by GHSL built-up share (ties by cell order)."""
    b = on_site_grid(site, inp["dens0"])
    land = mask & (big["water"] == 0)
    X, Y = site.xy_grid()
    P, bv = np.c_[X[land], Y[land]], b[land]
    top = np.argsort(-bv, kind="stable")[: max(1, int(np.ceil(0.25 * len(bv))))]
    P = P[top]
    idx_pts = [np.asarray(inp["start"], float)]
    d = np.hypot(*(P - idx_pts[0]).T)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        idx_pts.append(P[j])
        d = np.minimum(d, np.hypot(*(P - P[j]).T))
    return np.vstack(idx_pts), float(bv[top].min()) if len(top) else 0.0


def anchor_pairs(kind):
    """Ordered anchor pairs (ids 1..k) for the R step: Delaunay or relative-neighbourhood edges, both directions."""
    def fn(A):
        from scipy.spatial import Delaunay
        k = len(A)
        if k < 3:
            und = [(0, 1)] if k == 2 else []
        else:
            tri = Delaunay(A)
            und = sorted({tuple(sorted((s_[i], s_[j]))) for s_ in tri.simplices for i, j in ((0, 1), (1, 2), (0, 2))})
            if kind == "rng":
                keep = []
                for a, b in und:
                    dab = np.hypot(*(A[a] - A[b]))
                    m = np.maximum(np.hypot(*(A - A[a]).T), np.hypot(*(A - A[b]).T))
                    m[[a, b]] = np.inf
                    if (m >= dab).all():
                        keep.append((a, b))
                und = keep
        return [(a + 1, b + 1) for a, b in und] + [(b + 1, a + 1) for a, b in und]
    return fn


def arm_lcp(inp, seed, knob, cfg="C1", cost="wheeled transport", crit=12, nb=16, pairs="all", snap=8.0, **prm):
    """leastcostpath (R, GPL-3), M18 external arm, routed between anchors and merged (M18 rule). Amendment D: max slope
    = the Task A cap (12 %); anchors = the start point + farthest-point sampling over the top quarter of land cells by
    GHSL built-up share (D1); cost function, critical slope, neighbours, anchor pairing (all ordered pairs / Delaunay /
    relative neighbourhood) and merge snap (D2). Knob: number of anchors = round(12 x knob) (D3)."""
    import m18_external as X
    _no_extra("lcp", prm)
    site = CropSite(inp, f"lcp/{inp['sid']}__s{seed}__k{knob:g}__{cfg}")
    k = max(2, int(round(X.LCP["anchors_k"] * knob)))
    saved = (X.lcp_anchors, dict(X.LCP))
    X.lcp_anchors = lambda site_, big, mask, seed_, k_=k: built_anchors(inp, site_, big, mask, k_)
    X.LCP.update(cost_function=cost, crit_slope_pct=crit, max_slope_pct=int(round(CAP * 100)), neighbours=int(nb),
                 snap_m=float(snap), pairs_fn=None if pairs == "all" else anchor_pairs(pairs))
    try:
        g, st = X.run_lcp(site, seed)
    finally:
        X.lcp_anchors = saved[0]
        X.LCP.clear(); X.LCP.update(saved[1])
    C = np.full(len(g.edges), 2)
    st = {k_: v for k_, v in st.items() if k_ != "anchor_slope_threshold"}
    return np.asarray(g.nodes, float), np.asarray(g.edges, int), C, {**st, "anchors_k": k, "pairs": pairs}


def arm_citygen(inp, seed, knob, cfg="C1", fwd=15.0, branch=0.4, hw_branch=0.05, snap=50.0, rotate=90.0, **prm):
    """citygen (t-mw, MIT) with Parish & Mueller 2001 local constraints (M18 external arm): highways class 1, streets
    class 2; stop at target length. Amendment D: population map = GHSL built-up share / its crop 95th percentile
    (clipped to 1), axiom at the start point, max grade = the Task A cap (D1); forward / branch angle limits, branch
    probabilities, snap distance (units) and rotate limit (D2). Knob: target km / km2 = knob x the tuning towns'
    median real density, segment limit 2000 x max(1, knob) (D3)."""
    import m18_external as X
    _no_extra("citygen", prm)
    site = CropSite(inp, f"citygen/{inp['sid']}__s{seed}__k{knob:g}__{cfg}")
    b = on_site_grid(site, inp["dens0"])
    land8 = ~inp["w8"]
    p95 = float(np.percentile(inp["dens0"][land8], 95)) if land8.any() else 0.0
    scale = p95 if p95 > 0 else float(inp["dens0"].max() or 1.0)
    pop = np.clip(b / scale, 0, 1).astype("<f4")
    pop_f = site.data / "population.f32"
    pop.tofile(pop_f)
    saved = (X.internal_median_density, dict(X.CG))
    X.internal_median_density = lambda site_: knob * ref_km_per_km2()
    X.CG.update(max_grade=CAP, rotate_max_deg=float(rotate), segment_budget=int(round(2000 * max(1.0, knob))),
                extra={"population_path": str(pop_f), "centroid_m": [float(v) for v in inp["start"]],
                       "overrides": {"DEFAULT_BRANCH_PROBABILITY": float(branch),
                                     "HIGHWAY_BRANCH_PROBABILITY": float(hw_branch),
                                     "ROAD_SNAP_DISTANCE": float(snap), "forward_angle_dev": float(fwd)}})
    try:
        g, st = X.run_citygen(site, seed)
    finally:
        X.internal_median_density = saved[0]
        X.CG.clear(); X.CG.update(saved[1])
    return np.asarray(g.nodes, float), np.asarray(g.edges, int), np.asarray(g.edge_class, int), {
        **st, "population_p95_built_share": p95}


ARMS = {"galin_P": arm_galin_P, "tracer": arm_tracer, "learned_A0": arm_learned_A0, "lcp": arm_lcp,
        "citygen": arm_citygen}


def run_ours(sid, seed, knob, cfg="C1", shape_cfg=None, main_params=None):
    """Our generator through m22_e3.run (closure arm, default pass variant) with connect_to = none and the density
    paint multiplied by knob (clipped to 1); returns the E3 record. cfg != C1 (amendment H): street-shape controls
    (shape_cfg -> m22_hier.SHAPE) and main-road parameters (main_params -> MainParams)."""
    import m22_e3 as E3
    import m22_hier as H
    E3.OUT = OUT / "ours_e3"
    E3.RES_DIR = E3.OUT / "results"
    H.border_crossings = lambda real, ox, oy: np.zeros((0, 2))          # Task A: no real streets
    base_paint = E3.paint
    E3.paint = lambda d, X, mode: np.minimum(1.0, float(mode) * d) if isinstance(mode, (int, float)) else base_paint(d, X, mode)
    name = f"h2hA_k{knob:g}" if cfg == "C1" else f"h2hA_{cfg}_k{knob:g}"
    E3.SETTINGS[name] = {"dens": float(knob)}
    if shape_cfg:
        E3.SETTINGS[name]["shape_cfg"] = dict(shape_cfg)
    if main_params:
        E3.SETTINGS[name]["main_params"] = dict(main_params)
    T = E3.towns()
    if sid not in T:
        T = {**T, sid: "tuning" if sid in tuning_towns() else "E2"}
        E3.towns = lambda: T
    job = f"{sid}__s{seed}__{name}"
    E3.run(job)
    with gzip.open(E3.result_file(job), "rt") as h:
        return json.load(h)


def tuning_towns():
    return [l.strip() for l in TUNING.read_text().splitlines() if l.strip() and not l.startswith("#")]


def run(arm, sid, seed, knob, cfg="C1"):
    f = result_file(arm, sid, seed, knob, cfg)
    prm = grid_params(arm, cfg)
    if f.exists():
        print(arm, sid, seed, knob, cfg, "cached")
        return 0
    t0 = time.time()
    inp = inputs(sid)
    if arm == "ours":
        e3 = run_ours(sid, seed, knob, cfg, **prm)
        v = e3["variants"]["default"]
        clo = v["closure"]
        clo["composite"] = comp(clo["gen"], inp["rm"])
        ret = v["retrained"]
        ret["composite"] = comp(ret["gen"], inp["rm"])
        rec = {"native": ret, "shared": clo, "native_label": "ours after the guarantee pass, before block closure",
               "info": {"e3_job": e3["job"], "mains_km": e3["mains"]["km"], "start_snapped": e3["start_snapped"],
                        "connect_to": e3["connect_to_requested"], "model": e3["model"], "model_md5": e3["model_md5"]},
               "gen_seconds": e3["seconds"]}
    else:
        N, E, C, info = ARMS[arm](inp, seed, knob, cfg=cfg, **prm)
        t1 = time.time()
        # class-less output gets the B2 class rule right after generation (amendment D9), so every arm enters the shared
        # pass the same way: its main roads fixed where connected and under the cap, everything else local
        Cn = C if NATIVE_CLASSES[arm] else class_rule(N, E, C)
        native = score(N, E, Cn, inp, int(np.isin(Cn, (0, 1)).sum()))
        Np, Ep, Cp, prep = shared_pass(N, E, Cn, inp)
        shared = score(Np, Ep, Cp, inp, prep["given_mains"])
        shared["pass_report"] = prep
        rec = {"native": native, "shared": shared, "native_label": "arm output as generated", "info": info,
               "gen_seconds": t1 - t0}
    rec.update({"arm": arm, "town": sid, "seed": seed, "knob": knob, "cfg": cfg, "params": prm, "task": "A",
                "max_drive_grade": CAP, "versions": versions(),
                "start": inp["start"].tolist(), "crop_origin": [inp["ox"], inp["oy"]], "real": inp["rm"],
                "class_rule_main_share": None if NATIVE_CLASSES.get(arm, True) else main_share(),
                "code_md5": {p: md5(p) for p in ("scripts/m22_h2h.py", "scripts/m22_e3.py", "scripts/m22_hier.py",
                                                 "src/urbanmorph/graphs/main_roads.py", "scripts/m22_vectorise_check.py",
                                                 "scripts/m18_external.py", "scripts/m18_ext_leastcostpath.R",
                                                 "src/urbanmorph/graphs/procedural_terrain.py",
                                                 "src/urbanmorph/graphs/field_tracer.py", "configs/m22_h2h_grids.json")
                             if (ROOT / p).exists()},
                "seconds": time.time() - t0, "host": platform.node(),
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    put_jgz(f, rec)
    s, n = rec["shared"], rec["native"]
    print(f"{arm} {sid} s{seed} k{knob:g} {cfg}: {rec['seconds']:.0f} s; composite native {n['composite']:.3f} / shared "
          f"{s['composite']:.3f}; junctions/km2 {s['gen'].get('junctions_per_km2', 0):.0f} (real "
          f"{inp['rm']['junctions_per_km2']:.0f}); over cap native {n['controls']['drivable_edges_over_cap']} / shared "
          f"{s['controls']['drivable_edges_over_cap']}; pieces {n['controls']['drivable_pieces']} / "
          f"{s['controls']['drivable_pieces']}", flush=True)
    return 0


def main():
    a = sys.argv[1:]
    if a[0] == "run" and a[1] not in ARMS:           # arms declared after the Task A freeze (scripts/m22_h2h_arms2.py)
        import m22_h2h_arms2
        m22_h2h_arms2.register(sys.modules[__name__])
    if a[0] == "run":
        return run(a[1], a[2], int(a[3]), float(a[4]), a[5] if len(a) > 5 else "C1")
    if a[0] == "smoke":
        sid = a[1] if len(a) > 1 else "DUC_1539"
        for arm in ["galin_P", "tracer", "learned_A0", "ours"]:
            run(arm, sid, 1, DEFAULT_KNOB[arm])
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
