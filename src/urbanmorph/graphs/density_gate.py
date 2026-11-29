"""Milestone 20, D5 ruling 3: H3, the local density gate inside whole-town growth (docs/M20_LOG.md D5).

A commit rule of the same class as the water rules (a hard constraint on the COMMITTED edge, evaluated in
``evaluate_candidate`` after the geometric rules of GenState.resolve_step have resolved the step):

* an EXTENSION candidate (resolved kind ``new_node`` or ``struct_new``: the step creates a new node; never a merge, a
  T-junction, a crossing or a structure merge) is infeasible (log-weight -inf, reason ``density``) when
      D(q) = street length within R_M of its end point q (the network before the step plus the candidate edge itself)
             / land area in that disc  >  kappa * rho[c(q)],
  c(q) the D3 slope class of q (hilltown.CLASS_EDGES on the FABDEM 32 m slope, nearest pixel);
* it is never gated when a node of ANOTHER component lies within JOIN_M of q (so pieces can still join);
* merges, T-junctions, crossings and structure merges are never gated (closures still form).

Definitions (choices flagged in the H3 report):
* street length in the disc: the exact length of every live edge clipped to the closed disc |p - q| <= R_M
  (segment-circle intersection), summed; the candidate edge u -> q adds min(|q - u|, R_M);
* land in the disc: the land pixel centres of the 32 m grid with |centre - q| <= R_M, times res^2, where land =
  dry (not water), finite slope, and pixel centre inside the generation domain [0, L]^2 (M1's convention of
  hilltown.HillField / m20_towns.unit_masks without the unit polygon: the gate acts on the whole domain); a disc with
  no land is never gated (logged);
* components: a union-find over every edge ever appended to ``GenState.edges`` (a split replaces a-b by s-a, s-b, so
  connectivity is unchanged), kept per state in ``GenState.__dict__`` and updated incrementally.

The gate draws no random numbers. ``kappa = inf`` never gates; with ``shadow`` it still computes every quantity (a
side-effect check for the bit-identity replays). Its logs live in ``Gate.log`` (never in the sampler's ``stats``).
The fast path queries GenState's own edge / node index (generate._ix_live_in / _ix_nodes_in: exact supersets by box);
``brute_*`` are independent full scans for the differential test.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from urbanmorph.graphs.tc_potentials import NEG_INF

R_M = 128.0                                      # D5 ruling 3: disc radius (fitted to nothing)
JOIN_M = 30.0                                    # D5 ruling 3: another component within this distance -> never gated
CLASS_EDGES = (5, 10, 20, 30)                    # D3 slope classes (hilltown.CLASS_EDGES), slope in %
KEYS = ("0-5", "5-10", "10-20", "20-30", "30-inf")
EXTENSION_KINDS = ("new_node", "struct_new")


def load_rho(path_or_dict) -> np.ndarray:
    """rho_c (km / km2) per D3 class, in KEYS order, from a JSON file or dict: {"0-5": x, ...} or {"rho": {...}}."""
    d = path_or_dict if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text())
    d = d.get("rho", d)
    return np.array([float(d[k]) for k in KEYS])


class GateField:
    """Slope class and land of the 32 m grid (row 0 = north; pixel centres x0 + (c + .5) res, y1 - (r + .5) res)."""

    def __init__(self, slope_pct, water, x0: float, y1: float, res: float, L: float):
        slope_pct = np.asarray(slope_pct, float)
        self.x0, self.y1, self.res, self.L = float(x0), float(y1), float(res), float(L)
        H, W = slope_pct.shape
        self.xc = self.x0 + (np.arange(W) + 0.5) * self.res
        self.yc = self.y1 - (np.arange(H) + 0.5) * self.res
        inside = ((self.yc >= 0) & (self.yc <= self.L))[:, None] & ((self.xc >= 0) & (self.xc <= self.L))[None, :]
        self.land = inside & ~np.asarray(water, bool) & np.isfinite(slope_pct)
        self.cls = np.digitize(np.nan_to_num(slope_pct), CLASS_EDGES)          # as hilltown.HillField.cls

    @classmethod
    def from_t32(cls, t32: dict, L: float) -> "GateField":
        """From an m20_towns town record's ``terrain32`` (FABDEM 32 m: slope_pct, water, x0, y1, res)."""
        return cls(t32["slope_pct"], t32["water"], t32["x0"], t32["y1"], t32["res"], L)

    @classmethod
    def from_domain(cls, big: dict, L: float, res: float = 32.0) -> "GateField":
        """Fallback for sites without a FABDEM 32 m record (M19 Petra / Machu Picchu): the sampler's GLO-30 4 m domain
        ([-256, L + 256]^2, row 0 = north) averaged to ``res`` over valid pixels, slope % as m20_towns.fab32 (Terrain
        gradient), water = a water share >= 0.5 of the block (fab32's rule). NOT M1's FABDEM grid."""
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

    def class_at(self, q) -> int:
        """D3 class at the nearest pixel (as HillField.rc: round, clip to the grid)."""
        r = int(np.clip(np.round((self.y1 - q[1]) / self.res - 0.5), 0, self.cls.shape[0] - 1))
        c = int(np.clip(np.round((q[0] - self.x0) / self.res - 0.5), 0, self.cls.shape[1] - 1))
        return int(self.cls[r, c])

    def land_km2(self, q, r_m: float = R_M) -> float:
        """Land pixel centres within r_m of q (closed disc) x res^2, in km2."""
        c0, c1 = np.searchsorted(self.xc, q[0] - r_m, "left"), np.searchsorted(self.xc, q[0] + r_m, "right")
        # yc is decreasing: search on its negation
        r0, r1 = np.searchsorted(-self.yc, -(q[1] + r_m), "left"), np.searchsorted(-self.yc, -(q[1] - r_m), "right")
        if c0 >= c1 or r0 >= r1:
            return 0.0
        dx = self.xc[c0:c1] - q[0]
        dy = self.yc[r0:r1] - q[1]
        m = (dy[:, None] ** 2 + dx[None, :] ** 2 <= r_m * r_m) & self.land[r0:r1, c0:c1]
        return float(m.sum()) * self.res * self.res / 1e6


def clipped_length(A: np.ndarray, B: np.ndarray, q, r_m: float = R_M) -> np.ndarray:
    """Length of each segment A[k] -> B[k] inside the closed disc |p - q| <= r_m (exact)."""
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


# ---------------------------------------------------------------- per-state union-find (incremental)
def _uf(s):
    """The state's union-find parent array, brought up to date with ``s.edges``."""
    d = s.__dict__
    par = d.get("_h3_uf")
    if par is None or len(par) < len(s.nodes):
        par = np.arange(len(s.nodes), dtype=np.int64)
        d["_h3_uf"], d["_h3_ne"] = par, 0
    k = d["_h3_ne"]
    E = s.edges
    for j in range(k, len(E)):
        a, b = E[j][0], E[j][1]
        if a < 0:                                # removed by a split: its halves were appended later (same links)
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


# ---------------------------------------------------------------- the gate
class Gate:
    """kappa, rho (km / km2 per class, KEYS order), the 32 m field. ``decide`` returns True when the step is gated."""

    def __init__(self, kappa: float, rho, field: GateField | None, shadow: bool = False,
                 r_m: float = R_M, join_m: float = JOIN_M):
        self.kappa = float(kappa)
        self.rho = None if rho is None else (np.asarray(rho, float) if not isinstance(rho, (str, Path, dict)) else load_rho(rho))
        self.field, self.shadow, self.r_m, self.join_m = field, bool(shadow), float(r_m), float(join_m)
        self.log = Counter()
        self.active = math.isfinite(self.kappa) or self.shadow
        if self.active and (self.field is None or self.rho is None):
            raise ValueError("an active gate needs rho and a field")

    def quantities(self, s, u: int, q) -> dict:
        """Every quantity of the decision (fast path): class, threshold, land, length, density."""
        q = np.asarray(q, float)
        F = self.field
        c = F.class_at(q)
        land = F.land_km2(q, self.r_m)
        r = self.r_m
        idx = s._ix_live_in(q[0] - r, q[1] - r, q[0] + r, q[1] + r)
        L = 0.0
        if len(idx):
            e = s._ix_edges()[0][idx, :2]
            L = float(clipped_length(s.nodes[e[:, 0]], s.nodes[e[:, 1]], q, r).sum())
        L += min(float(np.hypot(*(q - s.nodes[u]))), r)
        dens = (L / 1000.0) / land if land > 0 else math.inf
        return {"cls": c, "thr": self.kappa * float(self.rho[c]), "land_km2": land, "len_m": L, "density": dens}

    def joins_other(self, s, u: int, q) -> bool:
        """A node of another component (than u's) within join_m of q (closed)."""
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

    def decide(self, s, u: int, q) -> bool:
        lg = self.log
        lg["ext_evals"] += 1
        if not self.active:
            return False
        x = self.quantities(s, u, q)
        lg[f"ext_evals_c{x['cls']}"] += 1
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
        lg[f"gated_c{x['cls']}"] += 1
        return True

    def summary(self) -> dict:
        lg = dict(self.log)
        n = lg.get("ext_evals", 0)
        out = {"kappa": self.kappa, "r_m": self.r_m, "join_m": self.join_m, "shadow": self.shadow,
               "rho": None if self.rho is None else dict(zip(KEYS, map(float, self.rho))), "counts": lg,
               "gated_share_of_extension_candidates": (lg.get("gated", 0) / n) if n else None}
        return out


# ---------------------------------------------------------------- brute force (differential test only)
def brute_quantities(gate: Gate, s, u: int, q) -> dict:
    """The decision's quantities by full scans: every live edge (scalar loop, math.fsum), every land pixel."""
    q = np.asarray(q, float)
    F, r = gate.field, gate.r_m
    parts = []
    for a, b, _ in s.edges:
        if a < 0:
            continue
        A, B = s.nodes[a], s.nodes[b]
        dx, dy, fx, fy = B[0] - A[0], B[1] - A[1], A[0] - q[0], A[1] - q[1]
        aa, bb, cc = dx * dx + dy * dy, 2 * (fx * dx + fy * dy), fx * fx + fy * fy - r * r
        dd = bb * bb - 4 * aa * cc
        if aa <= 0 or dd <= 0:
            continue
        sq = math.sqrt(dd)
        t0, t1 = max(0.0, (-bb - sq) / (2 * aa)), min(1.0, (-bb + sq) / (2 * aa))
        if t1 > t0:
            parts.append((t1 - t0) * math.sqrt(aa))
    parts.append(min(math.hypot(q[0] - s.nodes[u][0], q[1] - s.nodes[u][1]), r))
    L = math.fsum(parts)
    X, Y = np.meshgrid(F.xc, F.yc)
    land = float((((X - q[0]) ** 2 + (Y - q[1]) ** 2 <= r * r) & F.land).sum()) * F.res ** 2 / 1e6
    rr = int(np.clip(round((F.y1 - q[1]) / F.res - 0.5), 0, F.cls.shape[0] - 1))
    cc_ = int(np.clip(round((q[0] - F.x0) / F.res - 0.5), 0, F.cls.shape[1] - 1))
    c = int(F.cls[rr, cc_])
    dens = (L / 1000.0) / land if land > 0 else math.inf
    return {"cls": c, "thr": gate.kappa * float(gate.rho[c]), "land_km2": land, "len_m": L, "density": dens}


def brute_joins_other(gate: Gate, s, u: int, q) -> bool:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = np.array([x[:2] for x in s.edges if x[0] >= 0], int).reshape(-1, 2)
    n = s.n
    lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)[1] \
        if len(E) else np.arange(n)
    d = np.hypot(*(s.nodes[:n] - np.asarray(q, float)).T)
    return bool(((d <= gate.join_m) & (lab != lab[u])).any())


def brute_decide(gate: Gate, s, u: int, q) -> bool:
    x = brute_quantities(gate, s, u, q)
    if x["land_km2"] <= 0 or not x["density"] > x["thr"]:
        return False
    return not brute_joins_other(gate, s, u, q)


# ---------------------------------------------------------------- the sampler mixin
class DensityGate:
    """Mixin placed FIRST in a sampler's bases: gates extension candidates (``self.h3``: a Gate, or None = off).
    It adds the hard reason ``density``; every other rule, the proposals and every random draw are unchanged."""

    h3: Gate | None = None

    def evaluate_candidate(self, i, s, u, dd, cls, st):
        o, st, lw, reason = super().evaluate_candidate(i, s, u, dd, cls, st)
        g = self.h3
        if g is None or reason or o["kind"] not in EXTENSION_KINDS:
            return o, st, lw, reason
        if g.decide(s, u, o["q"]):
            return o, st, NEG_INF, "density"
        return o, st, lw, reason

    def candidates(self, i, s, u, hd, prop, b):
        out = super().candidates(i, s, u, hd, prop, b)
        g = self.h3
        if g is not None:
            g.log["decisions"] += 1
            k = sum(1 for c in out if c.get("reason") == "density")
            if k:
                g.log["decisions_with_gated"] += 1
                g.log["gated_in_decisions"] += k
        return out
