"""Head-to-head Task A: the M21 structure generator ported to the 2,048 m crop (docs/M22_HEAD2HEAD_PROTOCOL.md §2, the
"main roads first + rule infill" and "Emilien-style hierarchy" arms). Ported, not imported: the M21 code lives on branch
m21-structure (scripts/m21_structure.py at 4c78687, scripts/m21_ablation.py, src/urbanmorph/graphs/density_gate.py);
the pieces below are copied from there with only these changes, each marked "PORT":

  * inputs are the Task A crop's (D1): the 8 m grid z8 / w8 of m22_h2h.inputs, the 4 m GLO-30 crop domain, the
    start point; M21's FABDEM 32 m town record is replaced by 32 m block means of the same 4 m domain (M21's own
    fallback, density_gate.GateField.from_domain);
  * the town centre is the Task A start point (D1: every procedural arm starts there; M21 chose a terrain-only centre,
    which it placed badly at Petra and UC_5077);
  * the local step proposer is M21 X3's rule proposer (RWProposer: "grid" = Parish & Mueller-style straight streets
    and right-angle branches, fixed steps; "rw" = the KAIST-fitted random walk); the learned model is never called;
  * local streets get class 2 (the rule proposer models no footpaths; m22: class 3 is non-drivable), classes 0-1 are
    reserved for the given main roads (as ours: m22_hier.LOCAL_MASK);
  * the density gate's threshold is multiplied by the arm's density knob (D3).

Nothing here changes ours, the frozen arms or the M21 branch.
"""
from __future__ import annotations

import heapq
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEG_INF = -math.inf
L_CROP = 2048.0
RW_PARAMS = ROOT / "configs" / "m22_h2h_rw_params.json"     # copy of data/processed/m21/ablation/rw_params.json
RHO = ROOT / "configs" / "m22_h2h_rho_c.json"               # density-gate thresholds (see the declaration)

# ---------------------------------------------------------------- M21 X1's best C configuration (m21_ablation.CFG)
# "CprocF+j40+dp8+tc+tl0.5+bt3+dt4+bc1" expanded over m21_structure.BASE / CONFIGS (copied values)
M21_BEST = {"gate": True, "kappa": 1.25, "falloff": True, "fall_r0": 500.0, "fall_r1": 1900.0, "fall_min": 0.45,
            "grow": True, "branch_gap": 60.0, "dead_tries": 4, "br_tries": 3, "branch_cls": 1, "prune_m": 60.0,
            "jmin": 40.0, "room": 0.85, "branch_d0": 900.0, "max_rounds": 60000, "spacing": 30.0, "snap": True,
            "face_min": 1500.0, "temp": 0.3, "turn_lam": 0.5, "turn_mode": "cont", "dp_m": 8.0, "clean": True,
            "min_frag": 200.0, "connect_max": 400.0}
LOCAL_M, SNAP_DEG, SNAP_MAX, FACE_CUT = 80.0, 45.0, 60.0, 600.0       # m21_structure constants
GRID_M = 450.0
EXT = ("new_node", "struct_new")
CLOSE = ("merge_node", "t_junction", "crossing_split", "crossing_endpoint")
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ================================================================ density gate (density_gate.py, copied)
R_M, JOIN_M = 128.0, 30.0
CLASS_EDGES = (5, 10, 20, 30)
KEYS = ("0-5", "5-10", "10-20", "20-30", "30-inf")


def load_rho(path_or_dict) -> np.ndarray:
    d = path_or_dict if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text())
    d = d.get("rho", d)
    return np.array([float(d[k]) for k in KEYS])


class GateField:
    """Slope class and land of a 32 m grid (row 0 = north)."""

    def __init__(self, slope_pct, water, x0, y1, res, L):
        slope_pct = np.asarray(slope_pct, float)
        self.x0, self.y1, self.res, self.L = float(x0), float(y1), float(res), float(L)
        H, W = slope_pct.shape
        self.xc = self.x0 + (np.arange(W) + 0.5) * self.res
        self.yc = self.y1 - (np.arange(H) + 0.5) * self.res
        inside = ((self.yc >= 0) & (self.yc <= self.L))[:, None] & ((self.xc >= 0) & (self.xc <= self.L))[None, :]
        self.land = inside & ~np.asarray(water, bool) & np.isfinite(slope_pct)
        self.cls = np.digitize(np.nan_to_num(slope_pct), CLASS_EDGES)
        self.slope_pct, self.water = slope_pct, np.asarray(water, bool)

    @classmethod
    def from_domain(cls, big, L, res=32.0):
        """The 4 m domain ([-256, L + 256]^2, row 0 north) averaged to res over valid pixels; slope % from the Terrain
        gradient; water = water share >= 0.5 (density_gate.GateField.from_domain)."""
        from urbanmorph.terrain.heightfield import Terrain
        k = int(round(res / 4.0))
        z, v, w = big["elev"].astype(float), np.asarray(big["valid"], bool), np.asarray(big["water"]) > 0
        H, W = z.shape[0] // k, z.shape[1] // k
        blk = lambda a: a[:H * k, :W * k].reshape(H, k, W, k)
        n = blk(v).sum((1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            Z = np.where(n > 0, blk(np.where(v, z, 0.0)).sum((1, 3)) / n, np.nan)
        T = Terrain(Z.astype(np.float32), -256.0, L + 256.0, res)
        gx, gy = T.gradient()
        return cls(np.hypot(gx, gy) * 100, blk(w).mean((1, 3)) >= 0.5, -256.0, L + 256.0, res, L)

    def class_at(self, q):
        r = int(np.clip(np.round((self.y1 - q[1]) / self.res - 0.5), 0, self.cls.shape[0] - 1))
        c = int(np.clip(np.round((q[0] - self.x0) / self.res - 0.5), 0, self.cls.shape[1] - 1))
        return int(self.cls[r, c])

    def land_km2(self, q, r_m=R_M):
        c0, c1 = np.searchsorted(self.xc, q[0] - r_m, "left"), np.searchsorted(self.xc, q[0] + r_m, "right")
        r0, r1 = np.searchsorted(-self.yc, -(q[1] + r_m), "left"), np.searchsorted(-self.yc, -(q[1] - r_m), "right")
        if c0 >= c1 or r0 >= r1:
            return 0.0
        dx = self.xc[c0:c1] - q[0]
        dy = self.yc[r0:r1] - q[1]
        m = (dy[:, None] ** 2 + dx[None, :] ** 2 <= r_m * r_m) & self.land[r0:r1, c0:c1]
        return float(m.sum()) * self.res * self.res / 1e6


def clipped_length(A, B, q, r_m=R_M):
    A = np.asarray(A, float).reshape(-1, 2)
    B = np.asarray(B, float).reshape(-1, 2)
    d = B - A
    f = A - np.asarray(q, float)
    a = (d * d).sum(1)
    b = 2.0 * (f * d).sum(1)
    c = (f * f).sum(1) - r_m * r_m
    disc = b * b - 4.0 * a * c
    ok = (a > 0) & (disc > 0)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = np.where(ok, (-b - sq) / (2.0 * a), 0.0)
        t1 = np.where(ok, (-b + sq) / (2.0 * a), 0.0)
    t0, t1 = np.clip(t0, 0.0, 1.0), np.clip(t1, 0.0, 1.0)
    return np.where(ok, (t1 - t0) * np.sqrt(a), 0.0)


def _uf(s):
    d = s.__dict__
    par = d.get("_h3_uf")
    if par is None or len(par) < len(s.nodes):
        par = np.arange(len(s.nodes), dtype=np.int64)
        d["_h3_uf"], d["_h3_ne"] = par, 0
    k = d["_h3_ne"]
    E = s.edges
    for j in range(k, len(E)):
        a, b = E[j][0], E[j][1]
        if a < 0:
            continue
        ra, rb = _find(par, a), _find(par, b)
        if ra != rb:
            par[ra] = rb
    d["_h3_ne"] = len(E)
    return par


def _find(par, x):
    x = int(x)
    while par[x] != x:
        par[x] = par[par[x]]
        x = int(par[x])
    return x


class Gate:
    def __init__(self, kappa, rho, field, r_m=R_M, join_m=JOIN_M):
        self.kappa = float(kappa)
        self.rho = np.asarray(rho, float) if not isinstance(rho, (str, Path, dict)) else load_rho(rho)
        self.field, self.r_m, self.join_m, self.shadow = field, float(r_m), float(join_m), False
        self.log = Counter()
        self.active = math.isfinite(self.kappa)

    def quantities(self, s, u, q):
        q = np.asarray(q, float)
        F, r = self.field, self.r_m
        c = F.class_at(q)
        land = F.land_km2(q, r)
        idx = s._ix_live_in(q[0] - r, q[1] - r, q[0] + r, q[1] + r)
        Ln = 0.0
        if len(idx):
            e = s._ix_edges()[0][idx, :2]
            Ln = float(clipped_length(s.nodes[e[:, 0]], s.nodes[e[:, 1]], q, r).sum())
        Ln += min(float(np.hypot(*(q - s.nodes[u]))), r)
        dens = (Ln / 1000.0) / land if land > 0 else math.inf
        return {"cls": c, "thr": self.kappa * float(self.rho[c]), "land_km2": land, "len_m": Ln, "density": dens}

    def joins_other(self, s, u, q):
        m = self.join_m
        idx = s._ix_nodes_in(q[0] - m, q[1] - m, q[0] + m, q[1] + m)
        if not len(idx):
            return False
        near = idx[np.hypot(*(s.nodes[idx] - q).T) <= m]
        if not len(near):
            return False
        par = _uf(s)
        cu = _find(par, u)
        return any(_find(par, v) != cu for v in near.tolist())

    def decide(self, s, u, q):
        lg = self.log
        lg["ext_evals"] += 1
        if not self.active:
            return False
        x = self.quantities(s, u, q)
        if x["land_km2"] <= 0:
            lg["no_land"] += 1
            return False
        if not x["density"] > x["thr"]:
            return False
        lg["over"] += 1
        if self.joins_other(s, u, q):
            lg["exempt_join"] += 1
            return False
        lg["gated"] += 1
        return True

    def summary(self):
        lg = dict(self.log)
        n = lg.get("ext_evals", 0)
        return {"kappa": self.kappa, "rho": dict(zip(KEYS, map(float, self.rho))), "counts": lg,
                "gated_share_of_extension_candidates": (lg.get("gated", 0) / n) if n else None}


class DensityGate:
    h3 = None

    def evaluate_candidate(self, i, s, u, dd, cls, st):
        o, st, lw, reason = super().evaluate_candidate(i, s, u, dd, cls, st)
        g = self.h3
        if g is None or reason or o["kind"] not in EXT:
            return o, st, lw, reason
        if g.decide(s, u, o["q"]):
            return o, st, NEG_INF, "density"
        return o, st, lw, reason


def radial_gate(gate, centre, r0, r1, fmin):
    base_q = gate.quantities

    def quantities(s, u, q):
        x = base_q(s, u, q)
        r = float(np.hypot(*(np.asarray(q, float) - centre)))
        f = 1.0 if r <= r0 else max(fmin, 1.0 - (1.0 - fmin) * (r - r0) / (r1 - r0))
        x["thr"] *= f
        return x
    gate.quantities = quantities
    return gate


# ================================================================ M21 Structure mixin (m21_structure.py, copied)
def seg_dist(q, A, B):
    d = B - A
    t = np.clip(((q - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    P = A + t[:, None] * d
    return np.hypot(*(P - q).T), P


def netdist(s, u, cutoff):
    nodes = s.nodes
    out = {u: (0.0, -1)}
    h = [(0.0, u)]
    while h:
        d, x = heapq.heappop(h)
        if d > out[x][0]:
            continue
        px = nodes[x]
        for y in s.adj[x]:
            nd = d + math.hypot(nodes[y][0] - px[0], nodes[y][1] - px[1])
            if nd <= cutoff and (y not in out or nd < out[y][0]):
                out[y] = (nd, x)
                heapq.heappush(h, (nd, y))
    return out


class Structure:
    m21 = None
    centre = None
    rules_on = True

    def _nd(self, s, u, cutoff):
        c = self.__dict__.setdefault("_nd_cache", {})
        k = (id(s), s.t, u, len(s.edges), s.n, cutoff)
        if k not in c:
            if len(c) > 4000:
                c.clear()
            c[k] = netdist(s, u, cutoff)
        return c[k]

    def do_starts(self, need, gen, rng):
        o = self.m21
        if not o or not o.get("grow"):
            return super().do_starts(need, gen, rng)
        for i, p, s in need:
            d = s.__dict__
            if not any(len(a) for a in s.adj[:s.n]):
                k = d.get("_m21_seeds", 0)
                if k >= 8:
                    s.done = True
                    continue
                d["_m21_seeds"] = k + 1
                off = self._r.normal(0, 40.0 * k, 2) if k else np.zeros(2)
                s.ncomp += 1
                self.place_start(i, s, *(np.asarray(self.centre) + off))
                self.mech["m21_seed"] += 1
                continue
            v = self._branch(s)
            if v is None:
                s.done = True
                continue
            self.mech["m21_branch"] += 1

    def _branch(self, s):
        o = self.m21
        d = s.__dict__
        n = s.n
        tried = d.get("_m21_tried")
        if tried is None or len(tried) < len(s.nodes):
            t2 = np.zeros(len(s.nodes), np.int8)
            if tried is not None:
                t2[:len(tried)] = tried
            tried = d["_m21_tried"] = t2
        br = d.get("_m21_br")
        if br is None or len(br) < len(s.nodes):
            b2 = np.zeros(len(s.nodes), bool)
            if br is not None:
                b2[:len(br)] = br
            br = d["_m21_br"] = b2
        deg = np.fromiter((len(a) for a in s.adj), int, n)
        pos = s.nodes[:n]
        ok = (((deg == 2) & (tried[:n] < o.get("br_tries", 1))) | ((deg == 1) & (tried[:n] < o["dead_tries"]))) & ~s.border[:n]
        if s.raised_nodes:
            ok[list(x for x in s.raised_nodes if x < n)] = False
        cand = np.flatnonzero(ok)
        if not len(cand):
            return None
        dc = np.hypot(*(pos[cand] - self.centre).T)
        w = np.exp(-dc / o["branch_d0"])
        k = min(40, len(cand))
        pick = self._r.choice(len(cand), k, replace=False, p=w / w.sum())
        gap = o["branch_gap"]
        g = self.h3
        for j in pick:
            v = int(cand[j])
            tried[v] += 1
            q = pos[v]
            if g is not None and g.field is not None and g.field.class_at(q) > o["branch_cls"]:
                tried[v] = 9
                continue
            if deg[v] == 2:
                idx = s._ix_nodes_in(q[0] - gap, q[1] - gap, q[0] + gap, q[1] + gap)
                idx = idx[(np.hypot(*(s.nodes[idx] - q).T) < gap) & (idx != v)]
                if len(idx) and ((deg[idx[idx < n]] >= 3).any() or br[idx].any()):
                    tried[v] = 9
                    continue
            if g is not None and g.active and math.isfinite(g.kappa):
                x = g.quantities(s, v, q)
                if x["land_km2"] > 0 and x["density"] > o["room"] * x["thr"]:
                    tried[v] = 9
                    continue
            br[v] = deg[v] == 2
            nb = sorted(s.adj[v])
            w_ = nb[int(self._r.integers(len(nb)))]
            s.parent[v] = w_
            s.reached.add(v)
            s.queue.append(v)
            return v
        return -1

    def evaluate_candidate(self, i, s, u, dd, cls, st):
        o, st, lw, reason = super().evaluate_candidate(i, s, u, dd, cls, st)
        c = self.m21
        if not c or not self.rules_on or reason:
            return o, st, lw, reason
        k = o["kind"]
        if c["jmin"] > 0 and len(s.adj[u]) >= 2 and k != "dropped":
            from urbanmorph.graphs.junction_reuse import nearest_junction
            if nearest_junction(s, s.nodes[u], c["jmin"], exclude=(u,)) is not None:
                self.mech["m21_jmin"] += 1
                return o, st, NEG_INF, "jmin"
        if k in EXT and c["spacing"] > 0:
            hit = self._near_far(s, u, o["q"], c["spacing"])
            if hit is not None:
                if c["snap"]:
                    r = self._snap(i, s, u, hit, cls)
                    if r is not None:
                        self.mech["m21_snap"] += 1
                        return r
                self.mech["m21_spacing"] += 1
                return o, st, NEG_INF, "spacing"
        if k in CLOSE and c["face_min"] > 0 and self._small_face(s, u, o):
            self.mech["m21_face"] += 1
            return o, st, NEG_INF, "small_face"
        if k in EXT and c["turn_lam"] > 0 and s.parent[u] >= 0:
            a = s.nodes[u] - s.nodes[s.parent[u]]
            b = o["q"] - s.nodes[u]
            na, nb = math.hypot(*a), math.hypot(*b)
            if na > 0 and nb > 0:
                t = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (na * nb)))))
                if c.get("turn_mode", "lt60") == "cont":
                    if len(s.adj[u]) == 1:
                        lw = lw - c["turn_lam"] * min((t / 30.0) ** 2, c.get("turn_cap", 4.0))
                elif t < 60:
                    lw = lw - c["turn_lam"] * (t / 30.0) ** 2
        return o, st, lw, reason

    def _near_far(self, s, u, q, R):
        idx = s._ix_live_in(q[0] - R, q[1] - R, q[0] + R, q[1] + R)
        if not len(idx):
            return None
        e = s._ix_edges()[0][idx, :2]
        dist, P = seg_dist(np.asarray(q, float), s.nodes[e[:, 0]], s.nodes[e[:, 1]])
        m = np.flatnonzero(dist < R)
        if not len(m):
            return None
        loc = self._nd(s, u, LOCAL_M)
        for j in m[np.argsort(dist[m])]:
            a, b = int(e[j, 0]), int(e[j, 1])
            if a in loc or b in loc:
                continue
            return a, b, P[j], float(dist[j])
        return None

    def _snap(self, i, s, u, hit, cls):
        a, b, p, _ = hit
        U = s.nodes[u]
        v = p - U
        Lv = math.hypot(*v)
        if Lv < 1.0 or Lv > SNAP_MAX:
            return None
        e = s.nodes[b] - s.nodes[a]
        cosang = abs(float(v @ e)) / (Lv * max(math.hypot(*e), 1e-9))
        if math.degrees(math.acos(min(1.0, cosang))) < SNAP_DEG:
            return None
        dd = v * (Lv + 1.5) / Lv
        o, st, lw, reason = super().evaluate_candidate(i, s, u, dd, cls, 0)
        if reason or o["kind"] not in CLOSE:
            return None
        if self.m21["face_min"] > 0 and self._small_face(s, u, o):
            return None
        return o, st, lw, reason

    def _small_face(self, s, u, o):
        k = o["kind"]
        tg = [o["v"]] if k in ("merge_node", "crossing_endpoint") else list(o["edge"])
        par = _uf(s)
        if _find(par, u) != _find(par, tg[0]):
            return False
        q = np.asarray(o["q"], float)
        nd = self._nd(s, u, FACE_CUT)
        best = None
        for t in tg:
            if t in nd:
                tot = nd[t][0] + math.hypot(*(q - s.nodes[t]))
                if best is None or tot < best[0]:
                    best = (tot, t)
        if best is None:
            return False
        path, x = [], best[1]
        while x != -1:
            path.append(x)
            x = nd[x][1]
        P = np.vstack([s.nodes[path[::-1]], q[None]])
        area = 0.5 * abs(float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1))))
        return area < self.m21["face_min"]


# ================================================================ M21 X3 rule proposer (m21_ablation.RWProposer, copied)
class RWProposer:
    """The model is never called: contexts carry only the effective degree, decode returns a fixed mixture."""
    rw = None

    def contexts(self, items):
        self.n_fwd += 1
        return {"deg": np.array([len(s.adj[u]) for _, s, u, _, _ in items], int)}

    def _mix_tables(self):
        import torch
        if getattr(self, "_tab", None) is not None:
            return self._tab
        p = self.rw
        T = float(self.cfg.temperature)
        tab = {}
        for typ, centres, sig in (("cont", (0.0,), p["sigma_c"]), ("branch", (90.0, -90.0), p["sigma_b"])):
            step = min(3.0, sig / 2)
            th, w = [], []
            for c0 in centres:
                g = np.arange(-4 * sig, 4 * sig + 1e-9, step)
                th += list(c0 + g)
                w += list(np.exp(-0.5 * (g / sig) ** 2) / len(centres))
            th, w = np.radians(np.array(th)), np.array(w)
            Ls = np.asarray(p["lengths"], float)
            TH, LL = np.meshgrid(th, Ls, indexing="ij")
            W = (w[:, None] * np.ones(len(Ls))[None]).ravel()
            mu = np.c_[(LL * np.cos(TH)).ravel(), (LL * np.sin(TH)).ravel()] / 30.0
            ls = np.full((len(W), 2), math.log(p["comp_sd_m"] / 30.0) - math.log(T))
            tab[typ] = (torch.tensor(np.log(W / W.sum()), dtype=torch.float32), torch.tensor(mu, dtype=torch.float32),
                        torch.tensor(ls, dtype=torch.float32), torch.zeros(len(W)))
        C = max(len(v[0]) for v in tab.values())
        for typ, (lp, mu, ls, rho) in tab.items():
            n = C - len(lp)
            if n:
                tab[typ] = (torch.cat([lp, torch.full((n,), -1e9)]), torch.cat([mu, torch.zeros(n, 2)]),
                            torch.cat([ls, torch.zeros(n, 2)]), torch.zeros(C))
        tab["cls"] = torch.log(torch.tensor(p["cls_p"], dtype=torch.float32) + 1e-9)
        tab["st"] = torch.log(torch.tensor(p["st_p"], dtype=torch.float32) + 1e-9)
        tab["stop"] = torch.tensor([math.log(x / (1 - x)) for x in p["p_stop"]], dtype=torch.float32)
        self._tab = tab
        return tab

    def decode(self, ctx, prev, h, prev_c):
        import torch
        self.n_fwd += 1
        tab = self._mix_tables()
        k = 0 if h is None else int(h)
        d = np.minimum(ctx["deg"] + k, 3)
        B = len(d)
        br = torch.as_tensor(d >= 2)
        sel = lambda j: torch.where(br.view(-1, *([1] * tab["cont"][j].dim())), tab["branch"][j][None], tab["cont"][j][None])
        mix = tuple(sel(j) for j in range(4))
        stop = tab["stop"][torch.as_tensor(d)]
        cl = tab["cls"][None].expand(B, -1)
        sl = tab["st"][None].expand(B, -1)
        return stop, mix, k + 1, cl, sl


def rw_params(proposer="grid", step_m=None, sigma_c=None, sigma_b=None, p_stop=None, stop_scale=None):
    """M21 X3 proposer parameters (the KAIST fit, configs/m22_h2h_rw_params.json "final"); "grid" = X3's grid arm
    (sigma 1 deg, 25 m steps, component sd 0.5 m). PORT: class probabilities = local street only (class 2)."""
    p = dict(json.loads(RW_PARAMS.read_text())["final"])
    if proposer == "grid":
        p.update(sigma_c=1.0, sigma_b=1.0, lengths=[25.0], comp_sd_m=0.5)
    elif proposer != "rw":
        raise ValueError(proposer)
    if step_m is not None:
        p["lengths"] = [float(step_m)] if proposer == "grid" else list(np.asarray(p["lengths"]) * float(step_m) /
                                                                       float(np.mean(p["lengths"])))
    if sigma_c is not None:
        p["sigma_c"] = float(sigma_c)
    if sigma_b is not None:
        p["sigma_b"] = float(sigma_b)
    if p_stop is not None:
        p["p_stop"] = [float(x) for x in p_stop]
    if stop_scale is not None:                       # {degree: factor} on the stop probability (clipped to 0.01-0.99)
        ps = list(p["p_stop"])
        for dgr, f in stop_scale.items():
            ps[int(dgr)] = float(np.clip(ps[int(dgr)] * float(f), 0.01, 0.99))
        p["p_stop"] = ps
    p["cls_p"] = [0.0, 0.0, 1.0, 0.0]
    return p


# ================================================================ procedural arterials (m21_structure, adapted: PORT)
def grid_graph(z, wat, res, cap, mult=None, g0=0.08, water_x=6.0):
    from scipy.sparse import coo_matrix
    H, W = z.shape
    idx = np.arange(H * W).reshape(H, W)
    I, J, C = [], [], []
    m_ = np.ones((H, W)) if mult is None else mult
    for dr, dc in NB8:
        ra, rb = max(0, -dr), H - max(0, dr)
        ca, cb = max(0, -dc), W - max(0, dc)
        A = (slice(ra, rb), slice(ca, cb))
        B = (slice(ra + dr, rb + dr), slice(ca + dc, cb + dc))
        Ls = res * math.hypot(dr, dc)
        g = np.abs(z[B] - z[A]) / Ls
        ok = g <= cap
        w = Ls * (1 + (g / g0) ** 2) * np.maximum(m_[A], m_[B]) * np.where(wat[A] | wat[B], water_x, 1.0)
        I.append(idx[A][ok])
        J.append(idx[B][ok])
        C.append(w[ok])
    I, J, C = map(np.concatenate, (I, J, C))
    return coo_matrix((C, (I, J)), shape=(H * W, H * W)).tocsr()


def cell_of(p, xs, ys, res):
    c = int(np.clip(round((p[0] - xs[0]) / res), 0, len(xs) - 1))
    r = int(np.clip(round((ys[0] - p[1]) / res), 0, len(ys) - 1))
    return r, c


def path_cells(pred, src, dst):
    out, x = [], dst
    while x != src and x >= 0:
        out.append(x)
        x = pred[x]
    if x < 0:
        return None
    out.append(src)
    return out[::-1]


def arterials_proc_crop(z, wat, F32: GateField, centre, L=L_CROP, seed=0, res=8.0, cap=0.12, n_subs=5,
                        sub_flat=8.0, lattice=True):
    """m21_structure.arterials_proc on the crop. PORT: z / wat = the Task A 8 m grid (m22_h2h.inputs z8 / w8: xs =
    (c + .5) 8 m, ys = L - (r + .5) 8 m, as M21's grid8); the centre is given (the start point); the 32 m slope / land
    come from F32 (32 m block means of the 4 m crop domain). Everything else as M21 (exits per 45 deg sector, sub-centres
    = flat blobs >= 900 m apart, ring links at ~650 m, collector lattice every 450 m on flat land, skeleton graph)."""
    from scipy import ndimage
    from scipy.sparse.csgraph import dijkstra
    rng = np.random.default_rng(1000 + seed)
    H, W = z.shape
    xs = (np.arange(W) + 0.5) * res
    ys = L - (np.arange(H) + 0.5) * res
    c0 = np.asarray(centre, float)
    rc0 = cell_of(c0, xs, ys, res)
    s0 = rc0[0] * W + rc0[1]
    XX, YY = np.meshgrid(xs, ys)
    G = grid_graph(z, wat, res, cap)
    D, _ = dijkstra(G, indices=s0, return_predecessors=True)
    D = D.reshape(H, W)
    bd = np.zeros((H, W), bool)
    bd[0, :] = bd[-1, :] = bd[:, 0] = bd[:, -1] = True
    ang = np.degrees(np.arctan2(YY - c0[1], XX - c0[0])) % 360
    off = rng.uniform(0, 45)
    exits = []
    for k in range(8):
        a0 = (off + 45 * k) % 360
        m = bd & (((ang - a0 + 180) % 360 - 180) ** 2 <= 22.5 ** 2) & np.isfinite(D)
        if not m.any():
            continue
        eu = np.hypot(XX - c0[0], YY - c0[1])
        rel = np.where(m, D / np.maximum(eu, 1), np.inf)
        j = int(np.argmin(rel))
        if rel.ravel()[j] < 4.0:
            exits.append((j // W, j % W))
    ex2 = []
    for e in sorted(exits, key=lambda e: D[e]):
        p = np.array([xs[e[1]], ys[e[0]]])
        if all(np.hypot(*(p - np.array([xs[f[1]], ys[f[0]]]))) > 700 for f in ex2):
            ex2.append(e)
    s32, land = F32.slope_pct, F32.land
    b = (np.nan_to_num(s32, nan=99) < sub_flat) & land
    frac = ndimage.uniform_filter(b.astype(float), 7)
    XX32, YY32 = np.meshgrid(F32.xc, F32.yc)
    good = ((frac > 0.6) & (XX32 > 250) & (XX32 < L - 250) & (YY32 > 250) & (YY32 < L - 250)
            & (np.hypot(XX32 - c0[0], YY32 - c0[1]) < 1700))
    gp = np.c_[XX32[good], YY32[good]]
    subs = []
    while len(subs) < n_subs and len(gp):
        ref = np.vstack([c0[None]] + [p[None] for p in subs])
        dmin = np.min(np.hypot(gp[:, None, 0] - ref[None, :, 0], gp[:, None, 1] - ref[None, :, 1]), 1)
        j = int(np.argmax(dmin))
        if dmin[j] < 900:
            break
        subs.append(gp[j])
    used = np.zeros((H, W), bool)
    cls_r = np.full((H, W), 9, int)
    routes = []

    def add_route(src_rc, dst_rc, cls, mult):
        Gm = grid_graph(z, wat, res, cap, mult)
        s_ = src_rc[0] * W + src_rc[1]
        d_ = dst_rc[0] * W + dst_rc[1]
        Dm, pm = dijkstra(Gm, indices=s_, return_predecessors=True)
        if not np.isfinite(Dm[d_]):
            return None
        cells = path_cells(pm, s_, d_)
        rr, cc = np.divmod(np.array(cells), W)
        used[rr, cc] = True
        cls_r[rr, cc] = np.minimum(cls_r[rr, cc], cls)
        P = np.c_[xs[cc], ys[rr]]
        routes.append({"cls": cls, "poly": P})
        return P

    reuse = lambda: np.where(used, 0.35, 1.0)
    radials = []
    for e in ex2:
        P = add_route(rc0, e, 0, reuse())
        if P is not None:
            radials.append(P)
    for p in subs:
        add_route(rc0, cell_of(p, xs, ys, res), 1, reuse())
    core = np.where(np.hypot(XX - c0[0], YY - c0[1]) < 350, 3.0, 1.0)
    ring = []
    for P in radials:
        dd = np.hypot(*(P - c0).T)
        k = int(np.argmin(np.abs(dd - 650)))
        if abs(dd[k] - 650) < 250 and all(np.hypot(*(P[k] - x)) > 250 for x in ring):
            ring.append(P[k])
    ring.sort(key=lambda p: math.atan2(p[1] - c0[1], p[0] - c0[0]))
    for a, b_ in zip(ring, ring[1:] + ring[:1]):
        da = (math.degrees(math.atan2(b_[1] - c0[1], b_[0] - c0[0]) - math.atan2(a[1] - c0[1], a[0] - c0[0]))) % 360
        if len(ring) > 2 and da <= 130:
            add_route(cell_of(a, xs, ys, res), cell_of(b_, xs, ys, res), 1, core)
    n_lat = 0
    if lattice:
        flat = ndimage.uniform_filter(((np.nan_to_num(s32, nan=99) < 6.0) & land).astype(float), 5) > 0.7
        if radials:
            th = np.array([math.atan2(*(P[min(len(P) - 1, 60)] - c0)[::-1]) for P in radials])
            th = math.atan2(np.sin(4 * th).mean(), np.cos(4 * th).mean()) / 4
        else:
            th = 0.0
        u_, v_ = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        flat8 = ndimage.map_coordinates(flat.astype(float), [(F32.y1 - YY) / F32.res - 0.5,
                                                             (XX - F32.x0) / F32.res - 0.5], order=0) > 0.5
        lat = []
        for dirv, nv in ((u_, v_), (v_, u_)):
            for off_ in np.arange(-3000, 3000, GRID_M):
                base = c0 + nv * (off_ + GRID_M / 2)
                t = np.arange(-3000, 3000, 16.0)
                P = base[None] + t[:, None] * dirv[None]
                ins = (P[:, 0] > 30) & (P[:, 0] < L - 30) & (P[:, 1] > 30) & (P[:, 1] < L - 30)
                f_ = np.zeros(len(P), bool)
                rc = [cell_of(p, xs, ys, res) for p in P[ins]]
                f_[ins] = [flat8[r, c] for r, c in rc]
                m = np.r_[False, f_, False].astype(int)
                for a, b in zip(np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)):
                    if (b - a) * 16.0 >= 300:
                        lat.append((P[a], P[b - 1]))
        gmult = lambda: np.where(used, 0.35, 1.0)
        for a, b in lat:
            Gm_ = grid_graph(z, wat, res, min(0.08, cap), gmult())
            s_, d_ = (lambda r: r[0] * W + r[1])(cell_of(a, xs, ys, res)), (lambda r: r[0] * W + r[1])(cell_of(b, xs, ys, res))
            Dm, pm = dijkstra(Gm_, indices=s_, return_predecessors=True)
            if not np.isfinite(Dm[d_]) or Dm[d_] > 2.5 * np.hypot(*(b - a)):
                continue
            cells = path_cells(pm, s_, d_)
            rr, cc = np.divmod(np.array(cells), W)
            used[rr, cc] = True
            cls_r[rr, cc] = np.minimum(cls_r[rr, cc], 1)
            routes.append({"cls": 1, "poly": np.c_[xs[cc], ys[rr]]})
            n_lat += 1
    if not used.any():
        return {"graph": None, "centre": c0.tolist(), "exits": 0, "subs": 0, "ring": 0, "lattice": 0}
    g = skeleton_graph(used, cls_r, xs, ys, res, L, spur_m=150.0)
    g, _ = drop_fragments(g, 800.0)
    return {"graph": g, "centre": c0.tolist(), "exits": len(ex2), "subs": len(subs), "ring": len(ring),
            "lattice": n_lat, "routes": len(routes)}


def skeleton_graph(used, cls_r, xs, ys, res, L, spur_m=40.0):
    import networkx as nx
    from scipy import ndimage
    from skimage.morphology import skeletonize
    import m20_hybrid as hy
    sk = skeletonize(ndimage.binary_dilation(used, iterations=1))
    rr, cc = np.nonzero(sk)
    G = nx.Graph()
    S = set(zip(rr.tolist(), cc.tolist()))
    for r, c in S:
        G.add_node((r, c))
        for dr, dc in NB8:
            q = (r + dr, c + dc)
            if q in S:
                if dr and dc and ((r + dr, c) in S or (r, c + dc) in S):
                    continue
                G.add_edge((r, c), q)
    for _ in range(3):
        rm = []
        for v in [v for v in G if G.degree(v) == 1]:
            chain, x, prev = [v], v, None
            while True:
                nb = [w for w in G[x] if w != prev]
                if len(nb) != 1 or G.degree(nb[0]) != 2:
                    if len(nb) == 1:
                        chain.append(nb[0])
                    break
                prev, x = x, nb[0]
                chain.append(x)
            if len(chain) * res < spur_m and G.degree(chain[-1]) >= 3:
                rm += chain[:-1]
        G.remove_nodes_from(rm)
    key = {v for v in G if G.degree(v) != 2}
    seen = set()
    chains = []
    for v in key:
        for w in G[v]:
            if (v, w) in seen:
                continue
            ch = [v, w]
            seen.add((v, w))
            seen.add((w, v))
            prev, x = v, w
            while x not in key:
                nxt = [y for y in G[x] if y != prev][0]
                seen.add((x, nxt))
                seen.add((nxt, x))
                prev, x = x, nxt
                ch.append(x)
            chains.append(ch)
    comps = [c for c in nx.connected_components(G) if not (set(c) & key)]
    for c in comps:
        c = list(c)
        v = c[0]
        ch, prev, x = [v], None, v
        while True:
            nxt = [y for y in G[x] if y != prev and (y not in ch or (y == v and len(ch) > 2))]
            if not nxt:
                break
            prev, x = x, nxt[0]
            ch.append(x)
            if x == v:
                break
        chains.append(ch)
    nodes, edges, cls = [], [], []
    nid = {}

    def node(p):
        k = (round(p[0], 2), round(p[1], 2))
        if k not in nid:
            nid[k] = len(nodes)
            nodes.append(p)
        return nid[k]
    for ch in chains:
        P = np.array([[xs[c], ys[r]] for r, c in ch], float)
        if len(P) < 2:
            continue
        D = hy.douglas_peucker(P, lambda A, B: True, 6.0)
        C = hy.chaikin(D, 2) if len(D) > 2 else D
        seg = np.hypot(*np.diff(C, axis=0).T)
        s_ = np.r_[0, np.cumsum(seg)]
        n = max(1, int(math.ceil(s_[-1] / 25.0)))
        t = np.linspace(0, s_[-1], n + 1)
        Q = np.c_[np.interp(t, s_, C[:, 0]), np.interp(t, s_, C[:, 1])]
        Q[0], Q[-1] = P[0], P[-1]
        Q = np.clip(Q, 0.5, L - 0.5)
        c_ = int(np.median([cls_r[r, c] for r, c in ch]))
        ids = [node(q) for q in Q]
        for a, b in zip(ids[:-1], ids[1:]):
            if a != b:
                edges.append((min(a, b), max(a, b)))
                cls.append(min(c_, 1))
    return roadgraph(np.array(nodes), np.array(edges), np.array(cls))


def roadgraph(nodes, edges, cls, levels=None, structs=None):
    from urbanmorph.graphs.road_graph import RoadGraph
    from urbanmorph.graphs.generate import is_border
    edges = np.asarray(edges, int).reshape(-1, 2)
    cls = np.asarray(cls, int)
    key, first = np.unique(np.sort(edges, 1), axis=0, return_index=True)
    first = np.sort(first)
    e = np.sort(edges[first], 1)
    kw = {"edge_class": cls[first]}
    if levels is not None:
        kw["edge_level"] = np.asarray(levels, int)[first]
    if structs is not None:
        kw["edge_struct"] = np.asarray(structs, int)[first]
    return RoadGraph(np.asarray(nodes, float), e, np.asarray(is_border(np.asarray(nodes, float), size=4096.0)), **kw)


# ================================================================ post-processing (m21_structure, copied)
def components(nodes, edges):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(nodes)
    if not len(edges):
        return 0, np.arange(n)
    E = np.asarray(edges)
    k, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    return k, lab


def drop_fragments(g, min_m):
    if not len(g.edges):
        return g, 0
    Ls = np.hypot(*(g.nodes[g.edges[:, 0]] - g.nodes[g.edges[:, 1]]).T)
    _, lab = components(g.nodes, g.edges)
    clen = np.bincount(lab[g.edges[:, 0]], weights=Ls, minlength=len(g.nodes))
    keep = clen[lab[g.edges[:, 0]]] >= min_m
    return sub_edges(g, keep), int((clen[np.unique(lab[g.edges[:, 0]])] < min_m).sum())


def sub_edges(g, keep):
    from urbanmorph.graphs.road_graph import RoadGraph
    E = g.edges[keep]
    used = np.unique(E.ravel()) if len(E) else np.zeros(0, int)
    remap = -np.ones(len(g.nodes), int)
    remap[used] = np.arange(len(used))
    meta = {k: (np.asarray(v)[keep] if v is not None else None) for k, v in g._meta().items()}
    return RoadGraph(g.nodes[used], remap[E].reshape(-1, 2), g.border[used], **meta)


def prune_spurs(g, min_m, iters=2):
    tot = 0
    for _ in range(iters):
        n = len(g.nodes)
        adj = [[] for _ in range(n)]
        for k, (a, b) in enumerate(g.edges):
            adj[a].append((b, k))
            adj[b].append((a, k))
        drop = np.zeros(len(g.edges), bool)
        for v in range(n):
            if len(adj[v]) != 1:
                continue
            ks, x, prev, Ls = [], v, -1, 0.0
            while True:
                nxt = [(y, k) for y, k in adj[x] if y != prev]
                if len(adj[x]) > 2 or not nxt or (len(adj[x]) == 1 and x != v):
                    break
                y, k = nxt[0]
                ks.append(k)
                Ls += float(np.hypot(*(g.nodes[y] - g.nodes[x])))
                prev, x = x, y
                if len(adj[x]) != 2:
                    break
            if len(adj[x]) >= 3 and Ls < min_m:
                drop[ks] = True
        if not drop.any():
            break
        tot += int(drop.sum())
        g = sub_edges(g, ~drop)
    return g, tot


def simplify_chains(g, tol, fixed=None, zf=None, gmax=0.12):
    import m20_hybrid as hy
    n = len(g.nodes)
    adj = [[] for _ in range(n)]
    cl = np.asarray(g.classes())
    st = np.asarray(g.structs()) if hasattr(g, "structs") else np.zeros(len(g.edges), int)
    for k, (a, b) in enumerate(g.edges):
        adj[a].append((b, k))
        adj[b].append((a, k))
    fixed = set() if fixed is None else set(fixed)
    key = {v for v in range(n) if len(adj[v]) != 2 or v in fixed}
    used = np.zeros(len(g.edges), bool)
    edges, cls, sts = [], [], []
    for v in sorted(key):
        for w, k in adj[v]:
            if used[k]:
                continue
            ch, ks = [v, w], [k]
            used[k] = True
            prev, x = v, w
            while x not in key:
                nxt = [(y, kk) for y, kk in adj[x] if kk != ks[-1]]
                if not nxt:
                    break
                y, kk = nxt[0]
                used[kk] = True
                ks.append(kk)
                ch.append(y)
                prev, x = x, y
            if st[ks].any():
                for kk in ks:
                    edges.append(tuple(g.edges[kk]))
                    cls.append(cl[kk])
                    sts.append(st[kk])
                continue
            P = g.nodes[ch]
            if tol > 0 and len(P) > 2:
                if zf is None:
                    ok_ = lambda A, B: True
                else:
                    zz = zf(P[:, 0], P[:, 1])
                    gr0 = float(np.max(np.abs(np.diff(zz)) / np.maximum(np.hypot(*np.diff(P, axis=0).T), 1e-6)))
                    lim = max(gmax, gr0)

                    def ok_(A, B, lim=lim):
                        t = np.linspace(0, 1, max(2, int(np.hypot(*(B - A)) // 10) + 2))
                        Q = A + t[:, None] * (B - A)
                        z_ = zf(Q[:, 0], Q[:, 1])
                        return float(np.max(np.abs(np.diff(z_)) / max(np.hypot(*(B - A)) / (len(t) - 1), 1e-6))) <= lim + 1e-9
                D = hy.douglas_peucker(P, ok_, tol)
                keep_idx = [int(np.argmin(np.hypot(*(P - d).T))) for d in D]
                keep_idx = sorted(set(keep_idx) | {0, len(P) - 1})
                ch = [ch[j] for j in keep_idx]
            for a, b in zip(ch[:-1], ch[1:]):
                if a != b:
                    edges.append((a, b))
                    cls.append(cl[ks[0]])
                    sts.append(0)
    for k in np.flatnonzero(~used):
        edges.append(tuple(g.edges[k]))
        cls.append(cl[k])
        sts.append(st[k])
    E = np.array(edges, int).reshape(-1, 2)
    used_n = np.unique(E.ravel())
    remap = -np.ones(n, int)
    remap[used_n] = np.arange(len(used_n))
    return roadgraph(g.nodes[used_n], remap[E], np.array(cls), structs=np.array(sts))


def state_from_graph(g, L):
    from urbanmorph.graphs.generate import GenState
    s = GenState(size=L, max_nodes=len(g.nodes) + 20000)
    ids = [s.add_node(p, push=False) for p in g.nodes]
    st = np.asarray(g.structs()) if hasattr(g, "structs") else np.zeros(len(g.edges), int)
    for (a, b), c, x in zip(g.edges, g.classes(), st):
        s.connect(ids[a], ids[b], int(c))
        if x in (1, 2):
            s.raised[(min(ids[a], ids[b]), max(ids[a], ids[b]))] = (1, int(x))
    s.queue.clear()
    return s


def connect_components(s, T, evaluate, L, max_m=400.0, log=None):
    import m20_hybrid as hy
    from scipy.spatial import cKDTree
    log = Counter() if log is None else log
    st = hy.State.start(s)
    geo = hy.Geo(T, hy.Params())
    segs = []
    for _ in range(400):
        n = st.s.n
        E = st.s.live_edges()
        k, lab = components(st.s.nodes[:n], E)
        used = np.zeros(n, bool)
        used[np.unique(E.ravel())] = True
        Ls = np.hypot(*(st.s.nodes[E[:, 0]] - st.s.nodes[E[:, 1]]).T)
        clen = np.bincount(lab[E[:, 0]], weights=Ls, minlength=n)
        comps = [c for c in np.argsort(-clen) if clen[c] > 0]
        if len(comps) <= 1:
            break
        done_any = False
        for c in comps[1:]:
            if (int(c), int(clen[c])) in log.get("_skip", set()):
                continue
            mine = np.flatnonzero((lab == c) & used)
            other = np.flatnonzero((lab != c) & used)
            tree = cKDTree(st.s.nodes[other])
            d, j = tree.query(st.s.nodes[mine], k=1)
            order = np.argsort(d)
            ok = False
            seen_t = set()
            for oi in order[:12]:
                if d[oi] > max_m:
                    break
                a, b = int(mine[oi]), int(other[j[oi]])
                if b in seen_t:
                    continue
                seen_t.add(b)
                if len(seen_t) > 4:
                    break
                net = hy.Net.of(st.s, st.kinds)
                R = hy.route(T, st.s.nodes[a], st.s.nodes[b], L, net)
                log["routes"] += 1
                if R is None or R["length"] > 2.5 * max(float(d[oi]), 30.0) + 60:
                    log["route_fail"] += 1
                    continue
                sh, info, _ = hy.shape(geo, R["poly"], net)
                if sh is None:
                    sh = R["poly"]
                    log["unshaped"] += 1
                seg = []
                done, added, tip = st.commit_stretch(a, sh, evaluate, log, net, seg)
                segs += seg
                log["m_added"] += added
                if done:
                    log["joined"] += 1
                    ok = True
                    break
                log["partial"] += 1
            if ok:
                done_any = True
                break
            log.setdefault("_skip", set()).add((int(c), int(clen[c])))
        if not done_any:
            break
    log.pop("_skip", None)
    return st.s, segs, log


# ================================================================ one run on the crop
def crop_terrain(dom, L=L_CROP):
    """The sampler's own terrain object on the crop (as tc_global.GlobalTCSampler builds it)."""
    from urbanmorph.terrain.heightfield import Terrain
    t = Terrain(np.where(dom["valid"], dom["elev"], np.nan).astype(np.float32), -256.0, L + 256.0, 4.0)
    t.water_kind = np.asarray(dom["water"]).astype(np.int8)
    t.water = np.asarray(dom["water"]) > 0
    return t


def build_sampler(c, seed, dom, centre, anchor, rw, rho, kappa, L=L_CROP):
    """m21_ablation.make_build(arm = grid / rw) on the crop: the M20 whole-town sampler with Structure, the rule
    proposer and the density gate; TNg_s0 is loaded only because the sampler class needs a model object (never called
    by the rule proposer; checked by n_model_calls)."""
    import torch
    from dataclasses import replace
    import m20_devlook as DL
    from m16_kaist_all import AnchoredGlobalNet
    from m19_arms import Arm
    from urbanmorph.experiments.backbones import load_backbone
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.m14_sampler import net_preset
    from urbanmorph.graphs.tc_potentials import Potentials
    torch.set_num_threads(1)
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method(DL.METHOD)
    model, names, norm, _ = load_backbone(DL.BB, "cpu")
    calls = Counter()
    for fn in ("context", "decode_steps", "start_outputs"):          # the model must never be called
        orig = getattr(model, fn)

        def wrapped(*a, _f=fn, _o=orig, **kw):
            calls[_f] += 1
            return _o(*a, **kw)
        setattr(model, fn, wrapped)
    over = DL.a0_params("none")
    cfg = net_preset(m.preset, **{**m.overrides, **over})
    cfg = replace(cfg, temperature=float(c["temp"]), junction_min_m=float(c["jmin"]))

    class S_(DL.RoundLog, RWProposer, Structure, DensityGate, Arm, AnchoredGlobalNet):
        pass
    sm = S_(model, {**dom, "site": "h2hA_rules"}, L, names, norm, pots, cfg)
    sm.rw = rw
    sm.anchor = anchor
    sm._arm_init("A0", seed)
    sm.voc_log = None
    sm.m21 = c
    sm.centre = np.asarray(centre, float)
    sm.h3 = None
    if c["gate"]:
        sm.h3 = Gate(kappa, rho, GateField.from_domain(dom, L))
        if c["falloff"]:
            radial_gate(sm.h3, sm.centre, c["fall_r0"], c["fall_r1"], c["fall_min"])
    sm._model_calls = calls
    return sm


def grow(c, seed, dom, z8, centre, anchor, rw, rho, kappa, L=L_CROP):
    """M21 run_one's growth + post-processing on the crop: growth from the network (rules A, B, D, F), then clean-up
    E (fragments < min_frag dropped, spurs < prune_m pruned, Douglas-Peucker dp_m with the grade-safe chord rule, the
    other components joined to the largest by H1's router), as run_one. Returns (RoadGraph, report)."""
    import time
    import m20_hybrid as hy
    from scipy import ndimage
    t0 = time.time()
    sm = build_sampler(c, seed, dom, centre, anchor, rw, rho, kappa, L)
    gs = sm.run(seed, max_rounds=c["max_rounds"])
    g = gs[0]
    rep = {"rounds_used": int(sm._rounds), "run_s": time.time() - t0, "mech": dict(sm.mech),
           "gate": sm.h3.summary() if sm.h3 is not None else None, "raw_edges": int(len(g.edges)),
           "model_calls": dict(sm._model_calls)}
    if c["clean"] and len(g.edges):
        g, nd = drop_fragments(g, c["min_frag"])
        rep["dropped_fragments"] = nd
    if c["prune_m"] > 0 and len(g.edges):
        g, npr = prune_spurs(g, c["prune_m"])
        rep["pruned_spurs"] = npr
    if c["dp_m"] > 0 and len(g.edges):
        H = z8.shape[0]
        zf = lambda x, y: ndimage.map_coordinates(z8, [(H * 8.0 - np.asarray(y)) / 8.0 - 0.5,
                                                       np.asarray(x) / 8.0 - 0.5], order=1, mode="nearest")
        fixed = None
        if anchor is not None and len(anchor.nodes):
            from scipy.spatial import cKDTree
            d_, _ = cKDTree(anchor.nodes).query(g.nodes, distance_upper_bound=0.01)
            fixed = np.flatnonzero(np.isfinite(d_)).tolist()
        g = simplify_chains(g, c["dp_m"], fixed=fixed, zf=zf)
    if c["clean"] and len(g.edges):
        sm.rules_on = False
        sm.h3 = None
        T = crop_terrain(dom, L)
        ev = hy.sampler_evaluator(sm, 0)
        s2 = state_from_graph(g, L)
        s2, _, clog = connect_components(s2, T, ev, L, c["connect_max"])
        rep["connect_log"] = {k: v for k, v in clog.items() if not k.startswith("_")}
        g = s2.graph(with_class=True)
        g, nd2 = drop_fragments(g, c["min_frag"])
        rep["dropped_after_connect"] = nd2
    rep["seconds"] = time.time() - t0
    rep["model_calls"] = dict(sm._model_calls)
    return g, rep
