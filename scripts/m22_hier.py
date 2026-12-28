"""M22 hierarchical generator (E3 prep): main roads first, then local streets around them, then the guarantee pass.

Design and the planned E3 evaluation: docs/M22_LOG.md, "Hierarchical generator (E3 prep)" (5 Dec 2026).

    1. mains   src/urbanmorph/graphs/main_roads.py: hand-cost least-cost router under the max drive grade; terminals =
               start points + connect_to + density peaks (GHS-BUILT-S 2020 share); Steiner tree + loops.
    2. locals  the base generator (TNg_s0, M19 A0 sampler: NA-SMC 4 particles, J potentials), with the mains as a given
               graph (GenState.add_given: drawn on the canvas at time -1, growth continues from them) and the class
               head masked to class 2 (classes 0-1 are never generated: mains are given only; class 3 masked, E0).
               No training.
    3. pass    (v2) a local edge steeper than max drive grade is rerouted under the cap between its ends if possible;
               else a path (class 3) only if stairs are allowed (and <= max path grade); else removed. Then
               grade-capped connectors (<= 250 m), minimum piece length 150 m, the connectivity guarantee, and the hard
               final validator (every drivable edge on the declared measure, main_roads.seg_grades).
    v2 (19 Dec 2026): the local stage is guided (built-up density at the candidate end, drive-grade penalty, more STOP
    weight off the built-up area); see docs/M22_LOG.md "Hierarchical generator v2 fixes".

Domain = E0's 2,048 m crop of a training town (scripts/m22_e0_diagnosis.py crop rule). Smoke / development only:
train towns (guarded by m20_trainh_a0.guard for train-H, or the frozen E2 town list); nothing sealed is read.
connect_to (smoke default) = the points where the real town's main roads cross the crop border ("connect to the roads
that enter the area"), the only use of the real network as an input; it is flagged in every record.

    python scripts/m22_hier.py list | run JOB | done JOB | summarize          (m22 runner contract)
    python scripts/m22_hier.py figure TOWN SEED                                 3:2 generated vs real figure
Job id = <town>__s<seed>[__g<max drive grade %>]; result outputs/m22/hier/results/<job>.json.gz (atomic).
Env: HIER_TOWNS (comma list, default the smoke towns), HIER_SEEDS (default 1), HIER_ROUND_CAP (debug cap).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gzip
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

OUT = Path(os.environ.get("HIER_OUT", ROOT / "outputs" / "m22" / "hier"))
RES_DIR = OUT / "results"
TOWNS = tuple(os.environ.get("HIER_TOWNS", "UC_3370,UC_1376").split(","))
SEEDS = tuple(int(s) for s in os.environ.get("HIER_SEEDS", "1").split(","))
GRADES = tuple(int(g) for g in os.environ.get("HIER_GRADES", "12").split(","))
LOCAL_MASK = (0, 1, 3)


def jobs():
    return [f"{t}__s{s}__g{g}" for t in TOWNS for s in SEEDS for g in GRADES]


def parse(job):
    t, s, g = job.split("__")
    return t, int(s[1:]), int(g[1:])


def result_file(job):
    return RES_DIR / f"{job}.json.gz"


def valid(f):
    try:
        json.loads(gzip.decompress(f.read_bytes()))
        return True
    except Exception:
        return False


def e2_town(sid):
    T = json.loads((ROOT / "outputs" / "m22" / "e2" / "towns.json").read_text())
    return next((t for t in T if t["id"] == sid), None)


def guard_train(sid):
    """A town of the frozen E2 training set (train-H, E1 primary, flat; sealed lists refused when it was frozen) or
    train-H (m20 guard); anything else is refused."""
    if e2_town(sid) is not None:
        return
    from m20_trainh_a0 import guard
    guard([sid])


# ---------------------------------------------------------------- inputs on the crop
def crop_inputs(sid):
    import m22_e0_diagnosis as E0
    from m20_towns import Paths, TownSite
    t = e2_town(sid)
    if t is not None:
        import m22_e2_maincost as E2
        real = E2.load_real(t)
        if t["set"] == "E1":
            import m22_e1_walk as E1W
            site = TownSite(sid, E1W.P22())
        else:
            site = TownSite(sid, Paths(scratch=False))
    else:
        from m22_road_classes import load_real
        real = load_real(sid)
        site = TownSite(sid, Paths(scratch=False))
    ox, oy = E0.crop_origin(real)
    dom = E0.crop_domain(site.domain(), site.L, ox, oy)
    return real, site, dom, (ox, oy)


def density_grid(real, ox, oy, n):
    """GHS-BUILT-S share on the 8 m crop grid (row 0 north)."""
    from m22_e2_maincost import built_share
    xs = ox + (np.arange(n) + 0.5) * 8.0
    ys = oy + E0CROP - (np.arange(n) + 0.5) * 8.0
    return built_share(real, xs, ys)


E0CROP = 2048.0


def border_crossings(real, ox, oy):
    """Points (crop metres) where the real main roads (classes 0-1) cross the crop border, merged within 100 m."""
    import shapely
    g = real["vehicular"]["unit_native"]
    N, E, C = np.asarray(g.nodes, float) - [ox, oy], np.asarray(g.edges, int), np.asarray(g.edge_class, int)
    box = shapely.box(0, 0, E0CROP, E0CROP).boundary
    pts = []
    for a, b in E[np.isin(C, (0, 1))]:
        x = shapely.intersection(shapely.linestrings(N[[a, b]]), box)
        if not x.is_empty:
            pts += [np.asarray(q, float) for q in shapely.get_coordinates(x)]
    out = []
    for p in pts:
        if all(np.hypot(*(p - q)) > 100 for q in out):
            out.append(p)
    return np.clip(np.array(out).reshape(-1, 2), 8, E0CROP - 8)


# ---------------------------------------------------------------- the local stage
GUIDE = dict(k_dens=1.0, eps=0.1, ref=0.5, k_steep=6.0, k_stop=1.5, stop_ref=0.15, max_add=0.0, renorm=1,
             k_crowd=1.0, crowd_m=35.0, crowd_free=2)
GUIDE.update(json.loads(os.environ.get("HIER_GUIDE", "{}")))

# street-shape controls (docs/M22_LOG.md "Street-shape controls", 25 Dec 2026): all off by default (earlier results
# unchanged). max_bend: largest turn (deg) of a street within ~20 m except at junctions; switchbacks / min_leg: a router
# route may turn sharper only as a switchback whose legs are >= min_leg m; min_block: faces of the drivable network below
# this area (m2) are opened by removing one bounding chain of local streets; k_bend: guide penalty; hook_m: hook trimming.
SHAPE = dict(max_bend=None, k_bend=6.0, switchbacks=True, min_leg=40.0, min_block=None, hook_m=30.0, bend_inside=True,
             resample=0)
SHAPE_RECOMMENDED = dict(max_bend=60.0, switchbacks=True, min_leg=40.0, min_block=2500.0)
SHAPE.update(json.loads(os.environ.get("HIER_SHAPE", "{}")))
SHARP_STEP, SHARP_ARM = 5.0, 10.0


class Guide:
    """v2 guidance of the learned local stage (no retraining): a candidate continuation u -> q gets
    + min(max_add, k_dens * log((d(q) + eps) / (ref + eps))) (d = smoothed built share), - k_steep if its declared grade
    exceeds the cap, - k_crowd per existing node beyond crowd_free within crowd_m of the end point; with renorm these terms only redistribute weight among the candidates (their log-sum is kept, so
    they do not change the continue-vs-STOP balance); STOP gets + k_stop * (1 - min(1, d(u) / stop_ref)). Set self.guide = {"z": z8, "dens": d, "cap": cap}."""

    def _d(self, p):
        from scipy import ndimage
        g = self.guide
        H = g["dens"].shape[0]
        p = np.atleast_2d(p)
        return ndimage.map_coordinates(g["dens"], [(H * 8.0 - p[:, 1]) / 8.0 - 0.5, p[:, 0] / 8.0 - 0.5], order=1,
                                       mode="nearest")

    def run(self, seed=0, *args, **kwargs):
        self._bend_rng = np.random.default_rng([int(seed), 22])     # own stream: other draws unchanged
        return super().run(seed, *args, **kwargs)                     # arguments passed through unchanged

    def _resample_sharp(self, i, s, u, hd, prop, b, out):
        """Dev change 3 (docs/M22_LOG.md 28 Dec): when EVERY live candidate is sharper than max_bend, draw up to
        SHAPE["resample"] x K extra continuations from the model's own mixture (row b) and swap them in for sharp ones
        (keeping their class / structure); K stays fixed, so the continue-vs-STOP balance is unchanged."""
        from urbanmorph.graphs.tc_sampler import DISP_SCALE, rotate
        live = [j for j, c in enumerate(out) if np.isfinite(c["lw"]) and c["o"]["kind"] != "dropped"]
        if not live:
            return out
        a = np.asarray(s.nodes[u], float)
        Q = np.array([np.asarray(out[j]["o"]["q"], float) for j in live])
        pen = bend_violations(s, u, a, Q, [out[j] for j in live], SHAPE["max_bend"])
        if not pen.all():
            return out
        self.stats[i]["bend_resample_events"] += 1
        lp, mu, ls, rho = (np.asarray(x[b].detach().numpy() if hasattr(x, "detach") else x[b], float) for x in prop["mix"])
        w = np.exp(lp - lp.max())
        w /= w.sum()
        todo = list(live)
        rng = getattr(self, "_bend_rng", None) or np.random.default_rng(22)
        K = len(out)
        for _ in range(int(SHAPE["resample"])):
            comp = rng.choice(len(w), size=K, p=w)
            e = rng.standard_normal((K, 2))
            sd, r_ = np.exp(ls[comp]), rho[comp]
            d = mu[comp] + sd * np.stack([e[:, 0], r_ * e[:, 0] + np.sqrt(1 - r_ ** 2) * e[:, 1]], -1)
            for k in range(K):
                if not todo:
                    break
                j = todo[0]
                dd = rotate(d[k] * DISP_SCALE, hd)
                o, st, lw, reason = self.evaluate_candidate(i, s, u, dd, out[j]["cls"], out[j]["st"])
                self.stats[i]["bend_resample_draws"] += 1
                if not np.isfinite(lw) or o["kind"] == "dropped":
                    continue
                c = {"o": o, "st": st, "cls": out[j]["cls"], "lw": lw, "reason": reason, "logp": out[j]["logp"],
                     "dd": dd}
                if bend_violations(s, u, a, np.asarray(o["q"], float)[None], [c], SHAPE["max_bend"])[0]:
                    continue
                out[j] = c
                todo.pop(0)
                self.stats[i]["bend_resample_swaps"] += 1
            if len(todo) < len(live):                    # at least one straighter option found: stop drawing
                break
        return out

    def candidates(self, i, s, u, hd, prop, b):
        from urbanmorph.graphs.main_roads import seg_grades
        out = super().candidates(i, s, u, hd, prop, b)
        g = getattr(self, "guide", None)
        if g is None or not len(out):
            return out
        if SHAPE["max_bend"] is not None and SHAPE.get("resample", 0) and not prop.get("_rollout"):
            out = self._resample_sharp(i, s, u, hd, prop, b, out)
        a = np.asarray(s.nodes[u], float)
        live = [c for c in out if np.isfinite(c["lw"]) and c["o"]["kind"] != "dropped"]
        if live:
            Q = np.array([np.asarray(c["o"]["q"], float) for c in live])
            gr = seg_grades(g["z"], np.repeat(a[None], len(Q), 0), Q)
            d = self._d(Q)
            lw0 = np.array([c["lw"] for c in live])
            add = np.minimum(GUIDE["max_add"], GUIDE["k_dens"] * np.log((d + GUIDE["eps"]) / (GUIDE["ref"] + GUIDE["eps"])))
            add = add - GUIDE["k_steep"] * (gr > g["cap"])
            if GUIDE["k_crowd"]:                     # crowding: existing nodes near the end point (tangled meshes)
                Nn = s.nodes[:s.n]
                for j, c in enumerate(live):
                    v = c["o"].get("v", -1)
                    cnt = int((np.hypot(*(Nn - Q[j]).T) < GUIDE["crowd_m"]).sum()) - (v >= 0)
                    add[j] -= GUIDE["k_crowd"] * max(0, cnt - GUIDE["crowd_free"])
            if SHAPE["max_bend"] is not None and SHAPE.get("bend_inside", True):
                # bend control inside the redistribution (dev-site change 2): it only moves weight to straighter
                # candidates and never adds STOP mass, so a street end that the model turns into a T still grows
                add = add - SHAPE["k_bend"] * bend_violations(s, u, a, Q, live, SHAPE["max_bend"])
            if GUIDE.get("renorm", 1):              # redistribute among candidates only: continue-vs-STOP mass kept
                m0, m1 = lw0.max(), (lw0 + add).max()
                add = add + (m0 + np.log(np.exp(lw0 - m0).sum())) - (m1 + np.log(np.exp(lw0 + add - m1).sum()))
            for c, a_ in zip(live, add):
                c["lw"] += float(a_)
            if SHAPE["max_bend"] is not None and not SHAPE.get("bend_inside", True):
                pen = bend_violations(s, u, a, Q, live, SHAPE["max_bend"])   # first dev version: after (adds STOP)
                for c, p_ in zip(live, pen):
                    c["lw"] -= SHAPE["k_bend"] * float(p_)
        du = float(self._d(a)[0])
        out.stop_lw = getattr(out, "stop_lw", 0.0) + GUIDE["k_stop"] * (1 - min(1.0, du / GUIDE["stop_ref"]))
        return out


def turn_deg(d1, d2):
    """Turn (deg, 0 = straight on) from direction d1 to direction d2 (row-wise)."""
    d1, d2 = np.atleast_2d(d1), np.atleast_2d(d2)
    return np.degrees(np.abs(np.arctan2(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0], (d1 * d2).sum(1))))


def bend_violations(s, u, a, Q, live, max_bend):
    """Per live candidate u -> q: 1 if it makes a bend sharper than max_bend at u (u has only its incoming street) or at
    a dead-end tip it merges onto (turn measured at the tip), else 0. Junctions are never limited."""
    pen = np.zeros(len(live))
    p = s.parent[u] if u < len(s.parent) else -1
    if p is not None and p >= 0 and len(s.adj[u]) == 1:
        din = a - s.nodes[p]
        if np.hypot(*din) > 1e-6:
            pen += turn_deg(np.repeat(din[None], len(Q), 0), Q - a) > max_bend
    for j, c in enumerate(live):
        v = c["o"].get("v", -1)
        if v is not None and v >= 0 and v != u and len(s.adj[v]) == 1:
            w = next(iter(s.adj[v]))
            if w != u and turn_deg(s.nodes[v] - s.nodes[w], a - s.nodes[v])[0] > max_bend:
                pen[j] = 1.0
    return np.minimum(pen, 1.0)


def sharp_positions(P, max_bend):
    """(arc positions of the sharp bends, length) of polyline P: resampled every 5 m, a bend is a run of points where the
    direction over the 10 m before vs the 10 m after turns by more than max_bend (the street-shape diagnosis measure)."""
    P = np.asarray(P, float)
    seg = np.hypot(*np.diff(P, axis=0).T)
    P = P[np.r_[True, seg > 1e-6]]
    seg = seg[seg > 1e-6]
    s = np.r_[0, np.cumsum(seg)]
    if len(P) < 3 or s[-1] < 2 * SHARP_ARM + SHARP_STEP:
        return np.zeros(0), float(s[-1])
    t = np.arange(0, s[-1] + 1e-9, SHARP_STEP)
    Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
    m = int(SHARP_ARM / SHARP_STEP)
    ang = turn_deg(Q[m:-m] - Q[:-2 * m], Q[2 * m:] - Q[m:-m])
    f = np.r_[0, (ang > max_bend).astype(int), 0]
    r0, r1 = np.flatnonzero(np.diff(f) == 1), np.flatnonzero(np.diff(f) == -1)
    return t[(r0 + r1 - 1) // 2 + m], float(s[-1])


def route_ok(poly, pre=None, post=None):
    """Street-shape check of a router route (slope-rule detour, connector, closing link): every sharp bend (> max_bend,
    also at the joins with the street before (pre) / after (post)) must be a switchback with legs >= min_leg."""
    mb = SHAPE["max_bend"]
    if mb is None:
        return True
    P = np.asarray(poly, float)
    if pre is not None:
        P = np.vstack([pre, P])
    if post is not None:
        P = np.vstack([P, post])
    pos, total = sharp_positions(P, mb)
    if not len(pos):
        return True
    if not SHAPE["switchbacks"]:
        return False
    return bool((np.diff(np.r_[0.0, pos, total]) >= SHAPE["min_leg"]).all())


def graph_chains(n, E):
    """Streets between junctions / ends: list of (node ids, edge ids) through degree-2 nodes (pure cycles skipped)."""
    adj = [[] for _ in range(n)]
    for k, (a, b) in enumerate(E):
        adj[a].append((b, k))
        adj[b].append((a, k))
    deg = np.array([len(x) for x in adj])
    seen = np.zeros(len(E), bool)
    out = []
    for s0 in np.flatnonzero((deg != 2) & (deg > 0)):
        for v, k in adj[s0]:
            if seen[k]:
                continue
            ids, ks, u = [int(s0), int(v)], [k], v
            seen[k] = True
            while deg[u] == 2:
                (w1, k1), (w2, k2) = adj[u]
                w, kk = (w2, k2) if k1 == ks[-1] else (w1, k1)
                if seen[kk]:
                    break
                seen[kk] = True
                ids.append(int(w))
                ks.append(kk)
                u = w
            out.append((ids, ks))
    return out


def trim_hooks(nodes, edges, cls, given_mask):
    """Bend control clean-up: a local dead-end tip edge <= hook_m that turns more than max_bend at its inner (degree-2)
    node is removed; twice. Returns (edges, cls, given_mask, n_removed)."""
    mb = SHAPE["max_bend"]
    if mb is None or not len(edges):
        return edges, cls, given_mask, 0
    n_rm = 0
    for _ in range(2):
        n = len(nodes)
        deg = np.bincount(edges.ravel(), minlength=n)
        ln = np.hypot(*(nodes[edges[:, 0]] - nodes[edges[:, 1]]).T)
        inc = [[] for _ in range(n)]
        for k, (a, b) in enumerate(edges):
            inc[a].append(k)
            inc[b].append(k)
        drop = np.zeros(len(edges), bool)
        for k, (a, b) in enumerate(edges):
            if cls[k] != 2 or given_mask[k] or ln[k] > SHAPE["hook_m"]:
                continue
            for t, v in ((a, b), (b, a)):
                if deg[t] == 1 and deg[v] == 2:
                    k2 = inc[v][0] if inc[v][1] == k else inc[v][1]
                    w = edges[k2, 0] if edges[k2, 1] == v else edges[k2, 1]
                    if turn_deg(nodes[v] - nodes[w], nodes[t] - nodes[v])[0] > mb:
                        drop[k] = True
        if not drop.any():
            break
        n_rm += int(drop.sum())
        edges, cls, given_mask = edges[~drop], cls[~drop], given_mask[~drop]
    return edges, cls, given_mask, n_rm


def open_tiny_blocks(nodes, edges, cls, rounds=8):
    """Minimum block size control: faces of the drivable network (classes 0-2) smaller than min_block are opened by
    removing one bounding chain of local streets (class 2, junction to junction, never a main road or path); the shortest
    removable chain first (ties: the larger neighbouring face); a chain is removable only if different faces lie on its
    two sides (so it is not a bridge); removals that still split the drivable network are undone. Returns
    (edges, cls, report)."""
    mb = SHAPE["min_block"]
    rep = {"tiny_before": 0, "tiny_after": 0, "chains_removed": 0, "km_removed": 0.0, "restored": 0, "rounds": 0}
    if not mb or not len(edges):
        return edges, cls, rep
    import shapely
    nodes = np.asarray(nodes, float)
    for rnd in range(rounds):
        drv = np.flatnonzero(cls != 3)
        E = edges[drv]
        faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(shapely.linestrings(nodes[E])))))
        area = shapely.area(faces)
        tiny = np.flatnonzero(area < mb)
        if rnd == 0:
            rep["tiny_before"] = int(len(tiny))
        if not len(tiny):
            break
        rep["rounds"] = rnd + 1
        ch = graph_chains(len(nodes), E)
        # the two faces beside each chain: points 0.5 m left / right of the middle of its longest segment
        mids, nrm, ok = [], [], []
        for ids, ks in ch:
            P = nodes[ids]
            d = np.diff(P, axis=0)
            j = int(np.argmax(np.hypot(*d.T)))
            L = float(np.hypot(*d[j]))
            ok.append(L > 1e-6 and (cls[drv[ks]] == 2).all())
            mids.append((P[j] + P[j + 1]) / 2)
            nrm.append(np.array([-d[j, 1], d[j, 0]]) / max(L, 1e-9))
        mids, nrm = np.array(mids), np.array(nrm)
        tree = shapely.STRtree(faces)

        def face_of(pts):
            f = np.full(len(pts), -1)
            ii, jj = tree.query(shapely.points(pts), predicate="within")
            f[ii] = jj
            return f
        fl, fr = face_of(mids + 0.5 * nrm), face_of(mids - 0.5 * nrm)
        clen = np.array([np.hypot(*np.diff(nodes[ids], axis=0).T).sum() for ids, _ in ch])
        mbend = SHAPE["max_bend"]
        if mbend is not None:                            # bend control on: a removal may not leave a sharp corner
            deg = np.bincount(E.ravel(), minlength=len(nodes))
            nb = [[] for _ in range(len(nodes))]
            for a_, b_ in E:
                nb[a_].append(b_)
                nb[b_].append(a_)
            for c, (ids, _) in enumerate(ch):
                if not ok[c]:
                    continue
                for j, nxt in ((ids[0], ids[1]), (ids[-1], ids[-2])):
                    if deg[j] == 3:
                        rest = list(nb[j])
                        rest.remove(nxt)
                        w1, w2 = rest
                        if w1 == w2 or turn_deg(nodes[j] - nodes[w1], nodes[w2] - nodes[j])[0] > mbend:
                            ok[c] = False
        by_face = {}
        for c in range(len(ch)):
            if ok[c] and fl[c] != fr[c]:
                for f_, g_ in ((fl[c], fr[c]), (fr[c], fl[c])):
                    if f_ >= 0:
                        by_face.setdefault(int(f_), []).append((clen[c], -(area[g_] if g_ >= 0 else 1e18), c, int(g_)))
        used, pick, used_j = set(), [], set()
        for f_ in tiny[np.argsort(area[tiny])]:
            if int(f_) in used or int(f_) not in by_face:
                continue
            for _, _, c, g_ in sorted(by_face[int(f_)]):
                ends = {ch[c][0][0], ch[c][0][-1]}
                if (g_ not in used or g_ < 0) and not (ends & used_j):   # one removal per junction per round
                    pick.append(c)
                    used.update({int(f_), g_})
                    used_j |= ends
                    break
        if not pick:
            break
        rm = np.zeros(len(edges), bool)
        for c in pick:
            rm[drv[ch[c][1]]] = True
        # connectivity: undo removals whose chain ends fall into different drivable components
        n0 = components(nodes, edges[cls != 3])[1]
        while True:
            keep = ~rm
            lab, n1 = components(nodes, edges[keep & (cls != 3)])
            if n1 <= n0:
                break
            back = [c for c in pick if rm[drv[ch[c][1][0]]] and lab[ch[c][0][0]] != lab[ch[c][0][-1]]]
            if not back:
                break
            for c in back:
                rm[drv[ch[c][1]]] = False
                rep["restored"] += 1
        rep["chains_removed"] += int(sum(rm[drv[ch[c][1][0]]] for c in pick))
        rep["km_removed"] += float(np.hypot(*(nodes[edges[rm, 0]] - nodes[edges[rm, 1]]).T).sum() / 1000)
        edges, cls = edges[~rm], cls[~rm]
    drv = cls != 3
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(shapely.linestrings(nodes[edges[drv]])))))
    rep["tiny_after"] = int((shapely.area(faces) < mb).sum())
    return edges, cls, rep


def shape_measures(N, E, C, poly, land, max_bend=60.0, min_block=2500.0):
    """Street-shape measures (fixed in the log): sharp bends (> max_bend within ~20 m) per km of drivable street between
    junctions (chains whose middle lies in poly), drivable-network faces whose centroid lies in poly: blocks and tiny
    blocks (< min_block) per km2 of land, share of blocks >= min_block. Coordinates as poly."""
    import shapely
    N, E, C = np.asarray(N, float).reshape(-1, 2), np.asarray(E, int).reshape(-1, 2), np.asarray(C, int)
    E = E[C != 3]
    out = {"sharp_bends_per_km": float("nan"), "tiny_blocks_per_km2": float("nan"), "blocks_ge_min_share": float("nan"),
           "shape_street_km": 0.0}
    if not len(E):
        return out
    nb, km = 0, 0.0
    for ids, _ in graph_chains(len(N), E):
        P = N[ids]
        mid = P[len(P) // 2]
        if not shapely.contains_xy(poly, mid[0], mid[1]):
            continue
        pos, total = sharp_positions(P, max_bend)
        nb += len(pos)
        km += total / 1000
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(shapely.linestrings(N[E])))))
    if len(faces):
        c = shapely.get_coordinates(shapely.centroid(faces))
        a = shapely.area(faces)[shapely.contains_xy(poly, c[:, 0], c[:, 1])]
    else:
        a = np.zeros(0)
    out.update(sharp_bends_per_km=nb / km if km else float("nan"), shape_street_km=km,
               tiny_blocks_per_km2=float((a < min_block).sum() / land) if land else float("nan"),
               blocks_per_km2_shape=float(len(a) / land) if land else float("nan"),
               blocks_ge_min_share=float((a >= min_block).mean()) if len(a) else float("nan"))
    return out


class MaskClasses:
    """Class head restricted: the classes in LOCAL_MASK get logit -inf at every decoded step."""

    def decode(self, ctx, prev, h, prev_c):
        stop_logit, mix, h, cl, sl = super().decode(ctx, prev, h, prev_c)
        cl = cl.clone()
        cl[..., list(LOCAL_MASK)] = float("-inf")
        return stop_logit, mix, h, cl, sl


MODEL = os.environ.get("HIER_MODEL", "")       # "" = TNg_s0 (v6); else a checkpoint path (TNgL, M22 retraining)
CLOSURE = bool(int(os.environ.get("HIER_BLOCK_CLOSURE", "0")))


def local_model():
    import torch
    if not MODEL:
        import m20_devlook as DL
        from urbanmorph.experiments.backbones import load_backbone
        model, names, norm, _ = load_backbone(DL.BB, "cpu")
        return model, names, norm
    from urbanmorph.graphs.terrain_sequence import channel_list
    from urbanmorph.models.terrain_graph_turtle import TerrainGraphTurtle
    ck = torch.load(ROOT / MODEL, map_location="cpu", weights_only=False)
    c = ck["config"]
    m = TerrainGraphTurtle(c["model"]["hidden"], c["model"]["n_mix"], c["model"]["n_classes"],
                           n_terrain=len(channel_list(c["terrain"])))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, c["terrain"], ck["norm"]


def built_domain(real, ox, oy, n):
    """GHS-BUILT-S share at the 4 m pixel centres of the crop domain + 256 m margin (row 0 north)."""
    from m22_e2_maincost import built_share
    xs = ox - 256 + (np.arange(n) + 0.5) * 4.0
    ys = oy + E0CROP + 256 - (np.arange(n) + 0.5) * 4.0
    return built_share(real, xs, ys).astype(np.float32)


def local_sampler(sid, seed, dom, anchor, guide=None):
    import torch
    torch.set_num_threads(1)
    import m20_devlook as DL
    from m16_kaist_all import AnchoredGlobalNet
    from m16_kaist_campus import AnchoredGlobal  # noqa: F401  (MRO of AnchoredGlobalNet: anchor -> add_given)
    from m19_arms import Arm
    from urbanmorph.experiments.backbones import load_backbone
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.m14_sampler import net_preset
    from urbanmorph.graphs.tc_potentials import Potentials
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method(DL.METHOD)
    model, names, norm = local_model()
    over = DL.a0_params("none")
    cfg = net_preset(m.preset, **{**m.overrides, **over})
    S_ = type("S_", (DL.RoundLog, Guide, MaskClasses, Arm, AnchoredGlobalNet), {})
    sm = S_(model, {**dom, "site": f"{sid}_{DL.METHOD}_hier"}, E0CROP, names, norm, pots, cfg)
    sm._arm_init("A0", seed)
    sm.anchor = anchor
    sm.voc_log = None
    sm.guide = guide
    return sm


# ---------------------------------------------------------------- the guarantee pass
def edge_grades(nodes, edges, z8):
    """Declared grade measure (main_roads.seg_grades: 8 m terrain, bilinear, max over 1 m sub-steps)."""
    from urbanmorph.graphs.main_roads import validate
    return validate(nodes, edges, z8["z8"] if isinstance(z8, dict) else z8, None)


def components(nodes, edges):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(nodes)
    if not len(edges):
        return np.zeros(n, int), 0
    _, lab = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)),
                                  directed=False)
    return lab, len(np.unique(lab[edges.ravel()]))


def network_labels(nodes, edges, lab, given_mask, anchor=None, rep=None):
    """Component labels that count as "the network" a piece must reach: those of the given main roads; if there are
    none (a town whose main-road stage routes 0 km, e.g. a single terminal), the piece nearest the anchor (the
    developer's start point) or, without an anchor, the longest piece (E3 bug fix, docs/M22_LOG.md 27 Dec 2026).
    edges: the edges lab was computed on, given_mask aligned with them."""
    if given_mask.any():
        return set(lab[edges[given_mask].ravel()].tolist())
    if not len(edges):
        return set()
    if anchor is not None:
        used = np.unique(edges.ravel())
        v = used[int(np.argmin(np.hypot(*(nodes[used] - np.asarray(anchor, float).reshape(2)).T)))]
        if rep is not None:
            rep["no_mains_anchor"] = "start"
        return {int(lab[v])}
    L = np.hypot(*(nodes[edges[:, 0]] - nodes[edges[:, 1]]).T)
    tot = np.bincount(lab[edges[:, 0]], weights=L)
    if rep is not None:
        rep["no_mains_anchor"] = "longest piece"
    return {int(np.argmax(tot))}


def guarantee(nodes, edges, cls, given_mask, max_drive, max_path, stairs, guarantee_drivable, z8, w8, anchor=None):
    """v2 pass: steep dead-end tips removed; other steep local edges rerouted under the cap (detour <= 4 x length + 100 m) /
    path only if stairs allowed, no reroute and the edge is needed for connectivity / else removed;
    grade-capped connectors; minimum piece length; connectivity guarantee; hard final validator.
    Returns (nodes, edges, cls, grades, report). given_mask: edges of the main network (never changed)."""
    from urbanmorph.graphs.main_roads import Router, capped_route, connect_components, validate
    R = Router(z8, w8, max_drive)
    nodes = np.asarray(nodes, float)
    g = validate(nodes, edges, z8, None)
    cls = cls.copy()
    steep = (~given_mask) & (g > max_drive)
    rep = {"local_edges": int((~given_mask).sum()), "local_km": float(np.hypot(*(nodes[edges[~given_mask, 0]] - nodes[edges[~given_mask, 1]]).T).sum() / 1000),
           "steep_local": int(steep.sum()), "rerouted": 0, "to_path": 0, "removed_steep": 0}
    keep = np.ones(len(edges), bool)
    new_nodes, new_edges = [], []
    n0 = len(nodes)
    deg = np.bincount(edges.ravel(), minlength=len(nodes))
    rep["removed_steep_tip"] = 0
    shape_on = SHAPE["max_bend"] is not None
    if shape_on:
        rep["shape_rejected_detours"] = 0
        inc = [[] for _ in range(len(nodes))]
        for k_, (a_, b_) in enumerate(edges):
            inc[a_].append(b_)
            inc[b_].append(a_)
    cand_path = []
    for k in np.flatnonzero(steep):
        a, b = edges[k]
        keep[k] = False
        if min(deg[a], deg[b]) == 1:                    # a steep dead-end tip leads nowhere: removed, not a stair
            rep["removed_steep_tip"] += 1
            continue
        ln = float(np.hypot(*(nodes[a] - nodes[b])))
        acc = None
        if shape_on:                                    # street-shape control: the detour must keep the bend limit
            pre = [w for w in inc[a] if w != b]
            post = [w for w in inc[b] if w != a]
            pre = nodes[pre[0]] if len(pre) == 1 else None
            post = nodes[post[0]] if len(post) == 1 else None
            acc = (pre, post)
        poly = capped_route(R, nodes[a], nodes[b], 4 * ln + 100)
        if poly is not None and acc is not None and not route_ok(poly, *acc):
            rep["shape_rejected_detours"] += 1
            poly = None
        if poly is not None:
            ids = [int(a)]
            for p in poly[1:-1]:
                ids.append(n0 + len(new_nodes))
                new_nodes.append(p)
            ids.append(int(b))
            new_edges += [(x, y) for x, y in zip(ids[:-1], ids[1:]) if x != y]
            rep["rerouted"] += 1
        elif stairs and g[k] <= max_path:
            cand_path.append(k)
        else:
            rep["removed_steep"] += 1
    # a stair only where it is needed: a non-reroutable steep edge whose ends stay connected without it is dropped
    if cand_path:
        Nx = np.vstack([nodes, np.array(new_nodes)]) if new_nodes else nodes
        Ex = np.vstack([edges[keep], np.array(new_edges, int)]) if new_edges else edges[keep]
        lab, _ = components(Nx, Ex)
        for k in cand_path:
            a, b = edges[k]
            if lab[a] == lab[b]:
                rep["removed_steep"] += 1
            else:
                keep[k] = True
                cls[k] = 3
                rep["to_path"] += 1
    if new_nodes:
        nodes = np.vstack([nodes, np.array(new_nodes)])
    edges, cls, given_mask = edges[keep], cls[keep], given_mask[keep]
    if new_edges:
        edges = np.vstack([edges, np.array(new_edges, int)])
        cls = np.r_[cls, np.full(len(new_edges), 2)]
        given_mask = np.r_[given_mask, np.zeros(len(new_edges), bool)]
    rep["path_km"] = float(np.hypot(*(nodes[edges[cls == 3, 0]] - nodes[edges[cls == 3, 1]]).T).sum() / 1000)
    drv0 = cls != 3
    nodes, Ed, Cd, conn = connect_components(nodes, edges[drv0], cls[drv0], R,
                                             accept=route_ok if SHAPE["max_bend"] is not None else None,
                                             seed_xy=None if given_mask.any() else anchor)
    k = len(Ed) - int(drv0.sum())
    if k:
        edges = np.vstack([edges, Ed[-k:]])
        cls = np.r_[cls, np.full(k, 2)]
        given_mask = np.r_[given_mask, np.zeros(k, bool)]
    rep["connectors"] = conn
    keep = np.ones(len(edges), bool)
    if guarantee_drivable:
        drv = cls != 3
        lab, _ = components(nodes, edges[drv])
        main_lab = network_labels(nodes, edges[drv], lab, given_mask[drv], anchor, rep)
        off = drv & ~np.isin(lab[edges[:, 0]], list(main_lab))
        keep[off] = False
        rep["removed_disconnected"] = int(off.sum())
    edges, cls, given_mask = edges[keep], cls[keep], given_mask[keep]
    # paths left without any drivable street at either end are removed (stairs join streets)
    if (cls == 3).any():
        dn = np.zeros(len(nodes), bool)
        dn[edges[cls != 3].ravel()] = True
        lab, _ = components(nodes, edges)
        ok_lab = set(lab[np.flatnonzero(dn)].tolist())
        orphan = (cls == 3) & ~np.isin(lab[edges[:, 0]], list(ok_lab))
        rep["removed_orphan_paths"] = int(orphan.sum())
        edges, cls, given_mask = edges[~orphan], cls[~orphan], given_mask[~orphan]
    if SHAPE["max_bend"] is not None:                    # bend control clean-up: hooks at dead-end tips
        edges, cls, given_mask, rep["hooks_trimmed"] = trim_hooks(nodes, edges, cls, given_mask)
    # hard final validator on the declared measure
    g = validate(nodes, edges, z8, None)
    drv = cls != 3
    bad = drv & (g > max_drive)
    rep["validator_failing_mains"] = int((bad & given_mask).sum())
    rep["validator_removed_local"] = int((bad & ~given_mask).sum())
    keep = ~(bad & ~given_mask)
    edges, cls, g, given_mask = edges[keep], cls[keep], g[keep], given_mask[keep]
    drv = cls != 3
    L = np.hypot(*(nodes[edges[:, 0]] - nodes[edges[:, 1]]).T)
    rep["drivable_compliance_edges"] = float(np.mean(g[drv] <= max_drive)) if drv.any() else 1.0
    rep["drivable_compliance_length"] = float((L[drv] * (g[drv] <= max_drive)).sum() / max(L[drv].sum(), 1e-9))
    rep["drivable_max_grade"] = float(g[drv].max()) if drv.any() else 0.0
    rep["path_share_length"] = float(L[~drv].sum() / max(L.sum(), 1e-9))
    rep["drivable_pieces"] = components(nodes, edges[drv])[1]
    return nodes, edges, cls, g, rep


# ---------------------------------------------------------------- walking-town setting (mode="walking", 22 Dec 2026)
STAIRS_GRADE = 0.20      # path edges steeper than this are stairs (derived from the declared measure, never stored)


def guarantee_walking(nodes, edges, cls, given_mask, max_drive, max_path, z8, w8, stairs_grade=STAIRS_GRADE, anchor=None):
    """docs/M22_LOG.md "Walking-town setting (design)": cars guaranteed only on the mains; a local edge is a street
    (class 2) if <= max_drive and drivably connected to the mains, else a path (class 3) if <= max_path, else rerouted
    under max_path (detour <= 4 x length + 100 m, class 3), else removed. Walking connectors (path cap) join pieces;
    pieces not reachable on foot from the mains are removed; hard validator (mains <= max_drive fail the job; streets
    <= max_drive, paths <= max_path). Returns (nodes, edges, cls, grades, report)."""
    from urbanmorph.graphs.main_roads import Router, capped_route, connect_components, validate
    Rw = Router(z8, w8, max_path)
    nodes = np.asarray(nodes, float)
    g = validate(nodes, edges, z8, None)
    cls = cls.copy()
    loc = ~given_mask
    rep = {"mode": "walking", "local_edges": int(loc.sum()), "local_km": float(np.hypot(*(nodes[edges[loc, 0]] - nodes[edges[loc, 1]]).T).sum() / 1000),
           "steep_local": int((loc & (g > max_drive)).sum()), "to_path": int((loc & (g > max_drive) & (g <= max_path)).sum()),
           "over_path_cap": int((loc & (g > max_path)).sum()), "rerouted_walk": 0, "removed_steep": 0}
    cls[loc & (g > max_drive)] = 3
    keep = np.ones(len(edges), bool)
    new_nodes, new_edges, n0 = [], [], len(nodes)
    for k in np.flatnonzero(loc & (g > max_path)):
        a, b = edges[k]
        keep[k] = False
        ln = float(np.hypot(*(nodes[a] - nodes[b])))
        poly = capped_route(Rw, nodes[a], nodes[b], 4 * ln + 100)
        if poly is None:
            rep["removed_steep"] += 1
            continue
        ids = [int(a)] + [n0 + len(new_nodes) + i for i in range(len(poly) - 2)] + [int(b)]
        new_nodes += list(poly[1:-1])
        new_edges += [(x, y) for x, y in zip(ids[:-1], ids[1:]) if x != y]
        rep["rerouted_walk"] += 1
    if new_nodes:
        nodes = np.vstack([nodes, np.array(new_nodes)])
    edges, cls, given_mask = edges[keep], cls[keep], given_mask[keep]
    if new_edges:
        edges = np.vstack([edges, np.array(new_edges, int)])
        cls = np.r_[cls, np.full(len(new_edges), 3)]
        given_mask = np.r_[given_mask, np.zeros(len(new_edges), bool)]
    # cars only where the mains reach: streets not drivably connected to the mains become paths
    drv = cls != 3
    lab, _ = components(nodes, edges[drv])
    mlab = network_labels(nodes, edges[drv], lab, given_mask[drv], anchor, rep)
    off = drv & ~given_mask & ~np.isin(lab[edges[:, 0]], list(mlab))
    cls[off] = 3
    rep["street_to_path_unconnected"] = int(off.sum())
    # walking connectors (path cap); the connector routine treats every edge as one network
    nodes, Ea, Ca, conn = connect_components(nodes, edges, np.where(given_mask, 0, 2), Rw,
                                             seed_xy=None if given_mask.any() else anchor)
    k = len(Ea) - len(edges)
    if k:
        edges = np.vstack([edges, Ea[-k:]])
        cls = np.r_[cls, np.full(k, 3)]
        given_mask = np.r_[given_mask, np.zeros(k, bool)]
    rep["connectors"] = conn
    lab, npc = components(nodes, edges)
    mlab = network_labels(nodes, edges, lab, given_mask, anchor, rep)
    el = np.hypot(*(nodes[edges[:, 0]] - nodes[edges[:, 1]]).T)
    pl = [c for c in set(lab[edges[:, 0]].tolist())]
    rep["walk_pieces"] = len(pl)
    rep["pieces_reachable_on_foot_share"] = float(np.mean([c in mlab for c in pl])) if pl else 1.0
    off = ~np.isin(lab[edges[:, 0]], list(mlab))
    rep["removed_unreachable_on_foot"] = int(off.sum())
    rep["removed_unreachable_km"] = float(el[off].sum() / 1000)
    edges, cls, given_mask = edges[~off], cls[~off], given_mask[~off]
    g = validate(nodes, edges, z8, None)
    drv = cls != 3
    rep["validator_failing_mains"] = int((given_mask & (g > max_drive)).sum())
    bad = ~given_mask & ((drv & (g > max_drive)) | (~drv & (g > max_path)))
    rep["validator_removed_local"] = int(bad.sum())
    edges, cls, g, given_mask = edges[~bad], cls[~bad], g[~bad], given_mask[~bad]
    rep.update(walk_measures(nodes, edges, cls, g, max_drive, max_path, stairs_grade))
    return nodes, edges, cls, g, rep


def walk_measures(nodes, edges, cls, g, max_drive, max_path, stairs_grade=STAIRS_GRADE):
    drv = cls != 3
    L = np.hypot(*(nodes[edges[:, 0]] - nodes[edges[:, 1]]).T)
    pl = float(L[~drv].sum())
    return {"drivable_compliance_length": float((L[drv] * (g[drv] <= max_drive)).sum() / max(L[drv].sum(), 1e-9)),
            "drivable_max_grade": float(g[drv].max()) if drv.any() else 0.0,
            "path_share_length": float(pl / max(L.sum(), 1e-9)), "path_km": pl / 1000,
            "stairs_share_of_paths": float(L[~drv & (g > stairs_grade)].sum() / pl) if pl else 0.0,
            "path_grade_compliance": float(L[~drv & (g <= max_path)].sum() / pl) if pl else 1.0,
            "drivable_pieces": components(nodes, edges[drv])[1] if drv.any() else 0,
            "walk_pieces_after": components(nodes, edges)[1]}


# ---------------------------------------------------------------- block closure (post-processing arm)
CLOSE = dict(radius=150.0, detour=3.0, max_len=200.0, slack=40.0, border=20.0, tries=6)


def block_closure(nodes, edges, cls, max_drive, z8, w8, walk=False):
    """docs/M22_LOG.md "Local-street retraining ... (protocol)": each dead end of a local drivable street (degree 1,
    not within 20 m of the crop border) is joined to a node of another drivable edge within 150 m whose network distance
    is >= 3 x the straight distance (or unconnected), by the shortest grade-capped connector (capped_route, declared
    measure) of length <= min(200 m, 2 x straight + 40 m) that crosses no existing edge; one per dead end, nearest
    candidates first. Class 2. Returns (nodes, edges, cls, report).
    walk=True (walking-town setting): every edge counts (streets and paths), max_drive is the path cap, new edges class 3."""
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from urbanmorph.graphs.main_roads import Router, capped_route
    R = Router(z8, w8, max_drive)
    nodes, edges, cls = np.asarray(nodes, float), np.asarray(edges, int).reshape(-1, 2), np.asarray(cls, int)
    drv = cls != 3 if not walk else np.ones(len(cls), bool)
    n = len(nodes)
    deg = np.bincount(edges.ravel(), minlength=n)
    loc_deg = np.bincount(edges[drv & ((cls == 2) if not walk else np.isin(cls, (2, 3)))].ravel(), minlength=n)
    dn = np.zeros(n, bool)
    dn[edges[drv].ravel()] = True
    inner = ((nodes > CLOSE["border"]) & (nodes < E0CROP - CLOSE["border"])).all(1)
    dead = np.flatnonzero((deg == 1) & (loc_deg == 1) & inner)
    L = np.hypot(*(nodes[edges[drv, 0]] - nodes[edges[drv, 1]]).T)
    A = coo_matrix((L, (edges[drv, 0], edges[drv, 1])), shape=(n, n)).tocsr()
    lines = list(shapely.linestrings(nodes[edges]))
    tree_lines = lines[:]
    tree = shapely.STRtree(tree_lines)
    added_lines, new_nodes, new_edges = [], [], []
    rep = {"dead_ends": int(len(dead)), "closed": 0, "closure_km": 0.0}
    shape_on = SHAPE["max_bend"] is not None
    if shape_on:
        rep["shape_rejected"] = 0
        inc = [[] for _ in range(n)]
        for a_, b_ in edges[drv]:
            inc[a_].append(b_)
            inc[b_].append(a_)
    cand_nodes = np.flatnonzero(dn)
    for a in dead:
        d = np.hypot(*(nodes[cand_nodes] - nodes[a]).T)
        ok = (d <= CLOSE["radius"]) & (cand_nodes != a)
        if not ok.any():
            continue
        dist = dijkstra(A, indices=int(a), limit=CLOSE["detour"] * CLOSE["radius"] + 1)
        cn, cd = cand_nodes[ok], d[ok]
        far = ~(dist[cn] < CLOSE["detour"] * cd)
        cn, cd = cn[far], cd[far]
        for j in np.argsort(cd)[:CLOSE["tries"]]:
            b, sd = int(cn[j]), float(cd[j])
            lim = min(CLOSE["max_len"], 2 * sd + CLOSE["slack"])
            poly = capped_route(R, nodes[a], nodes[b], lim)
            if poly is None or len(poly) < 2:           # < 2: the two nodes sit at the same spot (no route to draw)
                continue
            if shape_on:                                # street-shape control: no sharp turn at the joined tip(s)
                pre = nodes[inc[a][0]] if len(inc[a]) == 1 else None
                post = nodes[inc[b][0]] if len(inc[b]) == 1 else None
                if not route_ok(poly, pre, post):
                    rep["shape_rejected"] += 1
                    continue
            ln = shapely.linestrings(poly)
            hit = [k for k in tree.query(ln, predicate="intersects") if not (set(edges[k]) & {int(a), b})]
            if hit or any(shapely.intersects(ln, q) for q in added_lines):
                continue
            ids = [int(a)]
            for p in poly[1:-1]:
                ids.append(n + len(new_nodes))
                new_nodes.append(p)
            ids.append(b)
            new_edges += [(x, y) for x, y in zip(ids[:-1], ids[1:]) if x != y]
            added_lines.append(ln)
            rep["closed"] += 1
            rep["closure_km"] += float(np.hypot(*np.diff(poly, axis=0).T).sum() / 1000)
            break
    if new_edges:
        nodes = np.vstack([nodes, np.array(new_nodes).reshape(-1, 2)])
        edges = np.vstack([edges, np.array(new_edges, int)])
        cls = np.r_[cls, np.full(len(new_edges), 3 if walk else 2)]
    return nodes, edges, cls, rep


# ---------------------------------------------------------------- added realism measures (fixed in the protocol)
def main_segments(edges, cls):
    """{node: set of main-segment ids}; segments = chains of main edges (classes 0-1) between main junctions / ends."""
    M = np.flatnonzero(np.isin(cls, (0, 1)))
    if not len(M):
        return {}
    dm = np.bincount(edges[M].ravel())
    par = list(range(len(M)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    at = {}
    for i, k in enumerate(M):
        for v in edges[k]:
            if dm[v] == 2:
                if v in at:
                    par[find(i)] = find(at[v])
                else:
                    at[v] = i
    seg = {}
    for i, k in enumerate(M):
        for v in edges[k]:
            seg.setdefault(int(v), set()).add(find(i))
    return seg


def added_measures(nodes, edges, cls, C, land) -> dict:
    """Block count per km² (faces >= 100 m², representative point in the region) and main-to-main link share (share of
    local length, edge midpoint in the region, in local-only components touching >= 2 main segments at >= 2 attachment
    nodes >= 50 m apart)."""
    import shapely
    nodes, edges, cls = np.asarray(nodes, float).reshape(-1, 2), np.asarray(edges, int).reshape(-1, 2), np.asarray(cls, int)
    out = {"blocks": 0, "blocks_per_km2": 0.0, "main_link_share": np.nan, "local_km_region": 0.0}
    if not len(edges):
        return out
    u = shapely.union_all(shapely.linestrings(nodes[edges]))
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(u)))
    if len(faces):
        faces = faces[shapely.area(faces) >= 100]
        rp = shapely.point_on_surface(faces)
        nb = int(shapely.contains(C, rp).sum()) if len(faces) else 0
        out["blocks"], out["blocks_per_km2"] = nb, nb / land if land else np.nan
    loc = np.isin(cls, (2, 3))
    mid = nodes[edges].mean(1)
    inreg = shapely.contains_xy(C, mid[:, 0], mid[:, 1])
    Ln = np.hypot(*(nodes[edges[:, 0]] - nodes[edges[:, 1]]).T)
    tot = float(Ln[loc & inreg].sum())
    out["local_km_region"] = tot / 1000
    if tot <= 0:
        return out
    seg = main_segments(edges, cls)
    lab, _ = components(nodes, edges[loc])
    link_len = 0.0
    El, Ll, Rl = edges[loc], Ln[loc], inreg[loc]
    comp_of_edge = lab[El[:, 0]]
    for c in np.unique(comp_of_edge):
        ce = comp_of_edge == c
        vs = np.unique(El[ce].ravel())
        att = [v for v in vs if int(v) in seg]
        if len(att) < 2:
            continue
        P = nodes[att]
        far = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)).max() >= 50
        segs = set().union(*(seg[int(v)] for v in att))
        if far and len(segs) >= 2:
            link_len += float(Ll[ce & Rl].sum())
    out["main_link_share"] = link_len / tot
    return out


def real_added(real, ox, oy, C, land) -> dict:
    g = real["vehicular"]["unit_native"]
    return added_measures(np.asarray(g.nodes, float), np.asarray(g.edges, int), np.asarray(g.edge_class, int), C, land)


# ---------------------------------------------------------------- one job
def put_jgz(f, obj):
    import m20_devlook as DL
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.part")
    tmp.write_bytes(gzip.compress(json.dumps(obj, default=DL._default).encode(), mtime=0))
    os.replace(tmp, f)


def run(job):
    import m22_e0_diagnosis as E0
    from m22_road_classes import Field
    from urbanmorph.experiments.graph_io import graph_to_json
    from urbanmorph.graphs.main_roads import MainParams, grid_from_domain, route_mains, to_road_graph
    sid, seed, gp = parse(job)
    f = result_file(job)
    if valid(f) if f.exists() else False:
        print(job, "done (cached)")
        return 0
    guard_train(sid)
    t0 = time.time()
    real, site, dom, (ox, oy) = crop_inputs(sid)
    z8, w8 = grid_from_domain(dom["elev"], dom["water"], E0CROP)
    dens = density_grid(real, ox, oy, z8.shape[0])
    ct = border_crossings(real, ox, oy)
    P = MainParams(max_drive_grade=gp / 100)
    mr = route_mains(z8, w8, dens=dens, connect_to=ct, params=P)
    anchor = to_road_graph(mr, E0CROP)
    from urbanmorph.graphs.main_roads import validate
    mg = validate(anchor.nodes, anchor.edges, z8, None)
    if (mg > P.max_drive_grade).any():
        raise SystemExit(f"{job}: validator: {(mg > P.max_drive_grade).sum()} main edges over the cap (max {mg.max():.4f})")
    t1 = time.time()
    from scipy import ndimage
    dsm = ndimage.gaussian_filter(dens.astype(float), 100 / 8.0, mode="nearest")
    guide = None if os.environ.get("HIER_NO_GUIDE") else {"z": z8, "dens": dsm, "cap": gp / 100}
    if MODEL:
        dom = {**dom, "built": built_domain(real, ox, oy, dom["elev"].shape[0])}
    sm = local_sampler(sid, seed, dom, anchor, guide)
    cap = int(os.environ["HIER_ROUND_CAP"]) if os.environ.get("HIER_ROUND_CAP") else None
    gs = sm.run(seed, cap) if cap is not None else sm.run(seed)
    t2 = time.time()
    gj = graph_to_json(gs[0])
    N = np.asarray(gj["nodes"], float).reshape(-1, 2)
    Eg = np.asarray(gj["edges"], int).reshape(-1, 2)
    Cg = np.asarray(gj["cls"], int)
    given = np.isin(Cg, (0, 1))          # classes 0-1 are masked in the local stage: every such edge is a given main
    stairs, max_path = True, 0.35
    N, E2_, C2, g2, rep = guarantee(N, Eg, Cg, given, gp / 100, max_path, stairs, True, z8, w8)
    conn = rep.pop("connectors")
    F = Field(real["terrain32"])
    C, land = E0.unit_C(real, ox, oy), E0.land_km2(F, ox, oy)
    Nd = N + [ox, oy]
    gen = {**E0.measure(Nd, E2_, C2, C, F, land), **added_measures(Nd, E2_, C2, C, land)}
    rm = {**E0.real_measures(real, ox, oy), **real_added(real, ox, oy, C, land)}
    closure = None
    if CLOSURE:
        Nc, Ec, Cc, crep = block_closure(N, E2_, C2, gp / 100, z8, w8)
        gc = edge_grades(Nc, Ec, z8)
        crep["drivable_edges_over_cap"] = int(((gc > gp / 100) & (Cc != 3)).sum())
        closure = {"report": crep, "gen": {**E0.measure(Nc + [ox, oy], Ec, Cc, C, F, land),
                                           **added_measures(Nc + [ox, oy], Ec, Cc, C, land)},
                   "graph": {"nodes": Nc.tolist(), "edges": Ec.tolist(), "cls": Cc.tolist()}}
    drv = C2 != 3
    rec = {"job": job, "town": sid, "seed": seed, "max_drive_grade": gp / 100, "max_path_grade": max_path,
           "stairs_allowed": stairs, "guarantee_drivable": True, "crop_origin": [ox, oy],
           "connect_to": ct.tolist(), "connect_to_source": "real main roads crossing the crop border (smoke default)",
           "mains": {**mr.info, "terminals_xy": mr.terminals.tolist(), "kinds": mr.kinds, "reached": mr.reached.tolist(),
                     "lines": [l.tolist() for l in mr.lines], "classes": mr.classes},
           "local_mask": list(LOCAL_MASK), "pass": rep, "connectors": conn,
           "controls": {"drivable_edges_over_cap": int(((g2 > gp / 100) & drv).sum()),
                        "mains_over_cap": int(((g2 > gp / 100) & np.isin(C2, (0, 1))).sum()),
                        "paths_over_max_path": int(((g2 > max_path) & ~drv).sum()),
                        "grade_measure": "8 m terrain (2x2 mean of 4 m), bilinear, max over 1 m sub-steps"},
           "guide": GUIDE if guide is not None else None,
           "gen": gen, "real": rm, "model": MODEL or "checkpoints/m12/TNg_s0/best.pt", "closure": closure,
           "graph": {"nodes": N.tolist(), "edges": E2_.tolist(), "cls": C2.tolist()},
           "grade_share_over_12": float(np.mean(g2 > 0.12)) if len(g2) else None,
           "rounds_used": int(sm._rounds), "round_cap": cap, "mains_s": t1 - t0, "locals_s": t2 - t1,
           "seconds": time.time() - t0, "host": platform.node(),
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    gr = real["vehicular"]["unit_native"]
    RN = np.asarray(gr.nodes, float) - [ox, oy]
    RE = np.asarray(gr.edges, int)
    inb = ((RN[RE] >= 0) & (RN[RE] <= E0CROP)).all((1, 2))
    rg = edge_grades(RN, RE[inb], z8)
    rl = np.hypot(*(RN[RE[inb, 0]] - RN[RE[inb, 1]]).T)
    rec["real_length_share_over_cap_same_measure"] = float((rl * (rg > gp / 100)).sum() / rl.sum()) if rl.sum() else None
    rc = np.asarray(gr.edge_class, int)[inb]
    rec["real_path_share_length"] = float(rl[rc == 3].sum() / rl.sum()) if rl.sum() else None
    rec["real_pieces"] = components(RN, RE[inb])[1]
    put_jgz(f, rec)
    print(job, f"{rec['seconds']:.0f} s; mains {mr.info['km']:.1f} km, terminals {mr.info['reached']}/{mr.info['terminals']},"
          f" loops {mr.n_loops}; connectors {conn}; gen junctions/km2 {gen.get('junctions_per_km2', 0):.0f} (real {rm['junctions_per_km2']:.0f}),"
          f" km/km2 {gen.get('km_per_km2', 0):.1f} (real {rm['km_per_km2']:.1f}), dead-end share"
          f" {gen.get('dead_end_link_share', float('nan')):.2f} (real {rm['dead_end_link_share']:.2f}); pass {rep}", flush=True)
    return 0


def summarize():
    import pandas as pd
    rows = []
    for f in sorted(RES_DIR.glob("*.json.gz")):
        r = json.loads(gzip.decompress(f.read_bytes()))
        row = {"job": r["job"], "town": r["town"], "seed": r["seed"], "max_drive_grade": r["max_drive_grade"],
               "mains_km": r["mains"]["km"], "terminals": r["mains"]["terminals"], "unreachable": r["mains"]["unreachable"],
               "loops": r["mains"]["loops"], **{f"ctl_{k}": v for k, v in r["controls"].items() if k != "grade_measure"},
               **{f"pass_{k}": v for k, v in r["pass"].items()}, "real_path_share_length": r.get("real_path_share_length"),
               "real_pieces": r.get("real_pieces"), "real_over_cap_same_measure": r.get("real_length_share_over_cap_same_measure"), "round_cap": r["round_cap"], "seconds": r["seconds"]}
        KS = ("junctions_per_km2", "dead_end_link_share", "km_per_km2", "blocks_per_km2", "main_link_share", "share_0",
              "share_1", "share_2", "share_3")
        for k in KS:
            row[f"gen_{k}"], row[f"real_{k}"] = r["gen"].get(k), r["real"].get(k)
        if r.get("closure"):
            row.update({f"closure_{k}": v for k, v in r["closure"]["report"].items()})
            for k in KS:
                row[f"closure_gen_{k}"] = r["closure"]["gen"].get(k)
        rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "hier_runs.csv", index=False)
    print(D.T.to_string())
    return 0


# ---------------------------------------------------------------- figure
def figure(job, out=None, arm=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from matplotlib.collections import LineCollection
    r = json.loads(gzip.decompress(result_file(job).read_bytes()))
    sid = r["town"]
    real, site, dom, (ox, oy) = crop_inputs(sid)
    z = np.asarray(dom["elev"], float)[64:576, 64:576]
    hs = LightSource(315, 40).hillshade(z, vert_exag=2, dx=4, dy=4)
    fig, ax = plt.subplots(1, 2, figsize=(12, 8))
    ext = (0, E0CROP, 0, E0CROP)
    G = r["closure"]["graph"] if arm == "closure" else r["graph"]
    N = np.asarray(G["nodes"]).reshape(-1, 2)
    E = np.asarray(G["edges"], int).reshape(-1, 2)
    Cc = np.asarray(G["cls"], int)
    gm = r["closure"]["gen"] if arm == "closure" else r["gen"]
    lab = {"": "TNg_s0 (v6)" if "TNg_s0" in r.get("model", "TNg_s0") else "retrained on fixed mains",
           "closure": "retrained + block closure"}[arm]
    g = real["vehicular"]["unit_native"]
    RN, RE, RC = np.asarray(g.nodes) - [ox, oy], np.asarray(g.edges, int), np.asarray(g.edge_class, int)
    col = {0: "#c0392b", 1: "#c0392b", 2: "#1f4e9c", 3: "#2e8b57"}
    wid = {0: 2.4, 1: 2.4, 2: 0.9, 3: 0.7}
    for a, (n, e, c, title) in zip(ax, ((N, E, Cc, f"Generated ({lab}), max drive grade "
                                           f"{int(r['max_drive_grade'] * 100)} %"),
                                          (RN, RE, RC, "Real OSM (vehicular classes)"))):
        a.imshow(hs, cmap="gray", extent=ext, origin="upper", alpha=0.9)
        for k in (2, 3, 1, 0):
            m = c == k
            if m.any():
                a.add_collection(LineCollection(n[e[m]], colors=col[k], linewidths=wid[k]))
        a.set_xlim(0, E0CROP)
        a.set_ylim(0, E0CROP)
        a.set_title(title, fontsize=10)
        a.set_xticks([])
        a.set_yticks([])
    T = np.asarray(r["mains"]["terminals_xy"])
    for p, k, ok in zip(T, r["mains"]["kinds"], r["mains"]["reached"]):
        ax[0].plot(*p, marker={"start": "*", "connect_to": "s", "peak": "o", "target": "o"}[k], ms=9 if k == "start" else 6,
                   mfc="#f1c40f" if ok else "white", mec="k")
    from matplotlib.lines import Line2D
    ax[0].legend(handles=[Line2D([], [], color="#c0392b", lw=2.4, label="main roads (major / mid)"),
                          Line2D([], [], color="#1f4e9c", lw=0.9, label="local streets"),
                          Line2D([], [], color="#2e8b57", lw=0.7, label="paths / stairs (over drive grade)"),
                          Line2D([], [], ls="", marker="*", mfc="#f1c40f", mec="k", label="start point"),
                          Line2D([], [], ls="", marker="s", mfc="#f1c40f", mec="k", label="connect_to"),
                          Line2D([], [], ls="", marker="o", mfc="#f1c40f", mec="k", label="built-up target")],
                 loc="lower left", fontsize=7, framealpha=0.85)
    rm = r["real"]
    fig.suptitle(f"{sid}, seed {r['seed']}, 2,048 m crop. Junctions/km²: generated {gm['junctions_per_km2']:.0f}, real "
                 f"{rm['junctions_per_km2']:.0f}; street km/km²: {gm['km_per_km2']:.1f} vs {rm['km_per_km2']:.1f}"
                 + (f"\nblocks/km² {gm['blocks_per_km2']:.0f} vs {rm['blocks_per_km2']:.0f}; main-to-main link share "
                    f"{gm['main_link_share']:.2f} vs {rm['main_link_share']:.2f}" if "blocks_per_km2" in gm else "")
                 + (f" (debug round cap {r['round_cap']})" if r.get("round_cap") else "")
                 + (f"\ndead-end share {gm['dead_end_link_share']:.2f} vs {rm['dead_end_link_share']:.2f}; drivable edges within"
                    f" {int(r['max_drive_grade'] * 100)} % cap: {100 * r['pass']['drivable_compliance_edges']:.1f} %; path share"
                    f" {100 * r['pass']['path_share_length']:.1f} %; drivable pieces {r['pass']['drivable_pieces']}"
                    if "drivable_compliance_edges" in r["pass"] else ""), fontsize=10)
    fig.tight_layout()
    out = out or OUT / f"hier_{job}{'_' + arm if arm else ''}.png"
    fig.savefig(out, dpi=150)
    print(out)


def main():
    a = sys.argv[1:]
    if a[0] == "list":
        print("\n".join(jobs()))
    elif a[0] == "done":
        return 0 if valid(result_file(a[1])) else 1
    elif a[0] == "run":
        return run(a[1])
    elif a[0] == "summarize":
        return summarize()
    elif a[0] == "figure":
        figure(a[1], arm=a[2] if len(a) > 2 else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
