"""Main-road stage of the hierarchical generator (M22, "main roads first"; design in docs/M22_LOG.md, 5 Dec 2026;
v2 fixes 19 Dec 2026).

Main roads are routed, never learned (E2: a learned cost adds nothing over the hand cost). Inputs: terrain, water and
the built-up area only (never real streets; connect_to points are given by the caller).

* Declared terrain and grade measure (one, used everywhere): the 8 m grid (2 x 2 means of the 4 m crop terrain),
  bilinear; the grade of a straight segment = max |dz| / ds over 1 m sub-steps (`seg_grades`). The router, the
  grade-checked smoothing, the connectors, the steep pass and the final validator all use it.
* Grid: 32-neighbour (axial, diagonal, knight and (1, 3) / (2, 3) moves: 32 headings, so routes can follow contours
  without staircases); an edge whose declared grade exceeds the cap (minus a small
  construction margin) does not exist. Cost = E2's hand cost len * (1 + (g / 0.08)^2), x 6 on water, times a
  position factor (valley floors / low ground cheaper than ridges, land near the coast cheaper, built-up cheaper).
* Targets from the built-up area: GHS-BUILT-S clusters (smoothed share >= 0.15); each cluster gives its densest cell
  and, when large, k-means centres of its built cells (the settlement spine). Start = densest cell of the largest cluster.
* Steiner tree (shortest-path heuristic) + a few loops, as v1. Routes are split into runs of new cells; junction
  cells are fixed vertices; each run is smoothed by grade-checked string pulling (a shortcut is kept only if its
  declared grade stays under the cap and it stays within `dev_m` of the cell route).
* The graph is built without moving vertices (straight segments subdivided, nodes deduplicated exactly).

Frame: metres in [0, L] x [0, L], y north; grids row 0 = north (the domain convention).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

RES = 8.0
G0, WATER_X = 0.08, 6.0
NB16 = ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1))
NB32 = NB16 + ((1, 3), (3, 1), (1, -3), (3, -1), (2, 3), (3, 2), (2, -3), (3, -2))
SUB_M = 1.0               # sub-step of the declared grade measure
MARGIN = 0.003            # construction margin under the cap (not enough on its own: see string_pull's piece_m)
PIECE_M = 30.0            # lines_to_graph cuts every main-road segment into pieces <= this (the validator checks them)


@dataclass
class MainParams:
    max_drive_grade: float = 0.12
    cluster_min_share: float = 0.15
    cluster_min_km2: float = 0.04
    km2_per_spine_target: float = 0.3
    max_targets: int = 12
    density_sigma_m: float = 100.0
    loop_ratio: float = 1.6
    dev_m: float = 12.0
    relief_sigma_m: float = 250.0
    ridge_k: float = 0.08              # position factor 1 + ridge_k * (metres above the neighbourhood mean), <= 3
    coast_m: float = 150.0
    coast_x: float = 0.7
    built_x: float = 0.75              # factor on fully built cells


@dataclass
class MainResult:
    lines: list                     # [(n, 2) metres]
    classes: list                   # per line: 1 mid, 0 for connect_to routes
    terminals: np.ndarray           # (k, 2) metres, the requested terminals
    kinds: list                     # "start" / "connect_to" / "target"
    reached: np.ndarray             # (k,) bool
    n_loops: int = 0
    info: dict = field(default_factory=dict)


def grid_from_domain(elev4: np.ndarray, water4: np.ndarray, L: float, margin: float = 256.0):
    """4 m domain arrays over [-margin, L + margin]^2 -> 8 m grids over [0, L]^2 (2 x 2 mean / any-water)."""
    m = int(margin / 4)
    n = int(L / 4)
    z = elev4[m:m + n, m:m + n].astype(float)
    w = water4[m:m + n, m:m + n] > 0
    z = z.reshape(n // 2, 2, n // 2, 2).mean((1, 3))
    w = w.reshape(n // 2, 2, n // 2, 2).mean((1, 3)) > 0.5
    return z, w


# ---------------------------------------------------------------- the declared grade measure
def seg_grades(z: np.ndarray, P, Q, sub: float = SUB_M) -> np.ndarray:
    """Declared grade of straight segments P[i] -> Q[i] (metres): max |dz| / ds over `sub`-metre sub-steps, bilinear
    on the 8 m grid z (row 0 north, cell centres at (c + 0.5) * 8, L - (r + 0.5) * 8)."""
    from scipy import ndimage
    P, Q = np.atleast_2d(np.asarray(P, float)), np.atleast_2d(np.asarray(Q, float))
    H = z.shape[0]
    ln = np.hypot(*(Q - P).T)
    n = np.maximum(1, np.ceil(ln / sub).astype(int))
    out = np.zeros(len(P))
    for k in np.unique(n):
        idx = np.flatnonzero(n == k)
        t = np.linspace(0, 1, k + 1)
        X = P[idx, :1] + t * (Q[idx, :1] - P[idx, :1])
        Y = P[idx, 1:] + t * (Q[idx, 1:] - P[idx, 1:])
        zz = ndimage.map_coordinates(z, [(H * RES - Y) / RES - 0.5, X / RES - 0.5], order=1, mode="nearest")
        ds = np.maximum(ln[idx] / k, 1e-9)
        out[idx] = np.abs(np.diff(zz, axis=1)).max(1) / ds
    out[ln < 1e-6] = 0.0
    return out


def validate(nodes, edges, z, cap) -> np.ndarray:
    """Hard final validator: declared grade of every edge; returns the grades (caller compares with the cap)."""
    nodes, edges = np.asarray(nodes, float), np.asarray(edges, int).reshape(-1, 2)
    return seg_grades(z, nodes[edges[:, 0]], nodes[edges[:, 1]]) if len(edges) else np.zeros(0)


def _xy(rc, H):
    rc = np.asarray(rc)
    return np.c_[(rc[:, 1] + 0.5) * RES, (H - rc[:, 0] - 0.5) * RES]


def _rc(p, H, W):
    p = np.atleast_2d(np.asarray(p, float))
    c = np.clip((p[:, 0] / RES).astype(int), 0, W - 1)
    r = np.clip((H - p[:, 1] / RES).astype(int), 0, H - 1)
    return np.c_[r, c]


def position_factor(z, water, dens, P: MainParams):
    """Cost multiplier per cell: ridges / hill sides above the neighbourhood mean cost more; land within coast_m of
    water and built-up cells cost less."""
    from scipy import ndimage
    rel = z - ndimage.gaussian_filter(z, P.relief_sigma_m / RES, mode="nearest")
    f = 1.0 + np.clip(P.ridge_k * rel, 0, 2.0)
    if water.any():
        d = ndimage.distance_transform_edt(~water) * RES
        f = f * np.where((~water) & (d <= P.coast_m), P.coast_x, 1.0)
    if dens is not None:
        f = f * (1.0 - (1.0 - P.built_x) * np.clip(dens, 0, 1))
    return f


class Router:
    """Capped 32-neighbour grid graph (declared grade measure) with the hand cost x a per-cell factor."""

    def __init__(self, z, water, max_grade, factor=None, allowed=None):
        """allowed: optional (H, W) bool grid (M22 E3 region control): steps with an end cell outside it do not exist."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        H, W = z.shape
        self.H, self.W, self.z, self.water, self.cap = H, W, z, water, max_grade
        fac = np.ones((H, W)) if factor is None else factor
        idx = np.arange(H * W).reshape(H, W)
        xy = _xy(np.c_[np.divmod(np.arange(H * W), W)], H).reshape(H, W, 2)
        I, J, V = [], [], []
        for dr, dc in NB32:
            ln = RES * math.hypot(dr, dc)
            ra, rb, ca, cb = max(0, -dr), H - max(0, dr), max(0, -dc), W - max(0, dc)
            A = (slice(ra, rb), slice(ca, cb))
            B = (slice(ra + dr, rb + dr), slice(ca + dc, cb + dc))
            g = seg_grades(z, xy[A].reshape(-1, 2), xy[B].reshape(-1, 2)).reshape(rb - ra, cb - ca)
            ok = np.isfinite(g) & (g <= max_grade - MARGIN)
            if allowed is not None:
                ok &= allowed[A] & allowed[B]
            cst = ln * (1 + (g / G0) ** 2) * np.where(water[A] | water[B], WATER_X, 1.0) * 0.5 * (fac[A] + fac[B])
            a, b = idx[A][ok], idx[B][ok]
            I += [a, b]
            J += [b, a]
            V += [cst[ok], cst[ok]]
        I, J, V = map(np.concatenate, (I, J, V))
        self.G = coo_matrix((V, (I, J)), shape=(H * W, H * W)).tocsr()
        deg = np.diff(self.G.indptr)
        _, lab = connected_components(self.G, directed=False)
        big = np.bincount(lab[deg > 0]).argmax() if (deg > 0).any() else -1
        self.routable = ((deg > 0) & (lab == big)).reshape(H, W)   # snap only into the largest capped component

    def snap(self, p):
        rr, cc = np.nonzero(self.routable)
        r, c = _rc(p, self.H, self.W)[0]
        k = int(np.argmin((rr - r) ** 2 + (cc - c) ** 2))
        return int(rr[k] * self.W + cc[k])

    def dij(self, sources, restrict=None, limit=np.inf):
        from scipy.sparse.csgraph import dijkstra
        G = self.G
        if restrict is not None:
            from scipy.sparse import diags
            D = diags(restrict.ravel().astype(float))
            G = (D @ G @ D).tocsr()
            G.eliminate_zeros()
        return dijkstra(G, indices=np.atleast_1d(sources), min_only=True, return_predecessors=True, limit=limit)

    @staticmethod
    def path(pred, d):
        out = [int(d)]
        while pred[out[-1]] >= 0:
            out.append(int(pred[out[-1]]))
        return out[::-1]

    def cells_xy(self, cells):
        return _xy(np.c_[np.divmod(np.asarray(cells), self.W)], self.H)


def _pieces_over(z, a, b, cap, step):
    """True if a piece of a -> b, cut exactly as lines_to_graph(step) cuts it, has declared grade > cap (the final
    validator's test)."""
    m = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
    if m == 1:
        return False                    # one piece = the segment itself, already checked at cap - MARGIN
    pts = np.array([a] + [a + (b - a) * t for t in np.linspace(0, 1, m + 1)[1:]])
    return bool((seg_grades(z, pts[:-1], pts[1:]) > cap).any())


def string_pull(xy: np.ndarray, z, cap, dev_m=12.0, piece_m=None) -> np.ndarray:
    """Grade-checked any-angle smoothing of a polyline whose every segment already passes the cap: from vertex i, jump
    to the farthest j whose straight segment has declared grade <= cap - MARGIN and stays within dev_m of the skipped
    vertices; else keep the vertices. Endpoints are kept.
    piece_m (main roads only; fix of 29 Dec 2026): the 1 m-step grade is not monotone under subdivision, so a long
    shortcut can pass while one of the <= piece_m pieces the graph builder cuts it into exceeds the cap (the final
    validator then refused the town: 20 of 1,920 all-pairs generations). The chosen j is therefore stepped back until
    those pieces pass the validator's test. Only the final choice is checked, so every shortcut that already passed
    the validator is kept exactly as before (outputs that were not refused are unchanged)."""
    n = len(xy)
    if n <= 2:
        return xy
    out, i = [0], 0
    while i < n - 1:
        j = i + 1
        while j + 1 < n:
            k = j + 1
            P, Q = xy[i], xy[k]
            d = Q - P
            L2 = float(d @ d)
            mid = xy[i + 1:k]
            t = np.clip(((mid - P) @ d) / max(L2, 1e-9), 0, 1)
            if np.hypot(*(mid - (P + t[:, None] * d)).T).max() > dev_m:
                break
            if seg_grades(z, P, Q)[0] > cap - MARGIN:
                break
            j = k
        if piece_m is not None:
            while j > i + 1 and _pieces_over(z, xy[i], xy[j], cap, piece_m):
                j -= 1
        out.append(j)
        i = j
    return xy[out]


# ---------------------------------------------------------------- targets from the built-up area
def built_targets(dens: np.ndarray, region: np.ndarray, P: MainParams, seed: int = 0):
    """(targets (k, 2) row/col, start index, info). Clusters of smoothed built share >= cluster_min_share; per cluster
    its densest cell, plus k-means centres of its built cells (snapped to a built cell) when larger than
    km2_per_spine_target."""
    from scipy import ndimage
    d = ndimage.gaussian_filter(dens.astype(float), P.density_sigma_m / RES, mode="nearest")
    d = np.where(region, d, 0)
    lab, n = ndimage.label(d >= P.cluster_min_share, structure=np.ones((3, 3)))
    cell_km2 = RES * RES / 1e6
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:] * cell_km2
    order = [c + 1 for c in np.argsort(-sizes) if sizes[c] >= P.cluster_min_km2]
    rng = np.random.default_rng(seed)
    out = []
    for c in order:
        rr, cc = np.nonzero(lab == c)
        k0 = int(np.argmax(d[rr, cc]))
        pts = [(rr[k0], cc[k0])]
        k = int(round(sizes[c - 1] / P.km2_per_spine_target))
        if k >= 1 and len(rr) > 4 * k:
            X = np.c_[rr, cc].astype(float)
            C = X[rng.choice(len(X), k, replace=False)]
            for _ in range(25):
                a = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
                C = np.array([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
            for cen in C:
                j = int(np.argmin(((X - cen) ** 2).sum(1)))
                pts.append((rr[j], cc[j]))
        for p in pts:
            if all((p[0] - a) ** 2 + (p[1] - b) ** 2 >= (250 / RES) ** 2 for a, b in out):
                out.append(p)
    out = out[:P.max_targets]
    info = {"clusters": len(order), "built_km2": float(sizes.sum()), "targets": len(out)}
    return np.array(out, int).reshape(-1, 2), info


# ---------------------------------------------------------------- the network
def _runs(paths):
    """Split cell paths into runs of new cells (each run keeps the existing cell it attaches to at either end)."""
    drawn, runs = set(), []
    for pth, cl in paths:
        cur = []
        for k, c in enumerate(pth):
            if c in drawn:
                if cur:
                    cur.append(c)
                    if len(cur) >= 2:
                        runs.append((cur, cl))
                cur = [c]
            else:
                cur.append(c)
        if len(cur) >= 2 and any(c not in drawn for c in cur):
            runs.append((cur, cl))
        drawn.update(pth)
    return runs


def route_mains(z, water, dens=None, region=None, start_points=None, connect_to=None, params: MainParams | None = None,
                allowed=None):
    """The main network. z, water, dens, region: 8 m grids over [0, L]^2 (row 0 north). Points in metres.
    allowed (optional, M22 E3 region control): routes stay on these cells (Router(allowed=...)); default: anywhere."""
    P = params or MainParams()
    H, W = z.shape
    region = np.ones((H, W), bool) if region is None else region
    dens = np.zeros((H, W)) if dens is None else dens
    R = Router(z, water, P.max_drive_grade, factor=position_factor(z, water, dens, P), allowed=allowed)
    tg, tinfo = built_targets(dens, region, P)
    T = []
    if start_points is not None and len(start_points):
        T += [(np.asarray(p, float), "start") for p in np.atleast_2d(start_points)]
    elif len(tg):
        T += [(_xy(tg[:1], H)[0], "start")]
        tg = tg[1:]
    else:
        T += [(np.array([W * RES / 2, H * RES / 2]), "start")]
    T += [(np.asarray(p, float), "connect_to") for p in np.atleast_2d(connect_to)] if connect_to is not None and len(connect_to) else []
    T += [(p, "target") for p in _xy(tg, H)] if len(tg) else []
    pts = np.array([t[0] for t in T])
    kinds = [t[1] for t in T]
    cells = [R.snap(p) for p in pts]
    net = np.zeros(H * W, bool)
    net[cells[0]] = True
    reached = np.zeros(len(T), bool)
    reached[0] = True
    paths = []
    todo = set(range(1, len(T)))
    while todo:                                            # Steiner tree, shortest-path heuristic
        D, pred, _ = R.dij(np.flatnonzero(net))
        cand = [(D[cells[i]], i) for i in todo if np.isfinite(D[cells[i]])]
        if not cand:
            break
        _, i = min(cand)
        todo.discard(i)
        pth = R.path(pred, cells[i])
        paths.append((pth, 0 if kinds[i] == "connect_to" else 1))
        net[pth] = True
        reached[i] = True
    n_loops = 0
    idx_r = [i for i in range(len(T)) if reached[i]]
    for _ in range(max(1, len(idx_r) // 3)):               # loops: big network detours get a direct route
        best = None
        for a_ in range(len(idx_r)):
            i = idx_r[a_]
            Dn, _, _ = R.dij(cells[i], restrict=net.reshape(H, W))
            Dd, prd, _ = R.dij(cells[i])
            for j in idx_r[a_ + 1:]:
                if not np.isfinite(Dd[cells[j]]) or Dd[cells[j]] < 300:
                    continue
                ratio = Dn[cells[j]] / Dd[cells[j]] if np.isfinite(Dn[cells[j]]) else np.inf
                if ratio > P.loop_ratio and (best is None or ratio > best[0]):
                    best = (ratio, R.path(prd, cells[j]))
        if best is None:
            break
        if sum(1 for c in best[1] if not net[c]) < 300 / RES:
            break
        paths.append((best[1], 1))
        net[best[1]] = True
        n_loops += 1
    runs = _runs(paths)
    fixed = {r[0][0] for r in runs} | {r[0][-1] for r in runs}
    lines, classes = [], []
    for cl_cells, cl in runs:                              # split at fixed (junction) cells, then smooth each piece
        cut = [0] + [k for k in range(1, len(cl_cells) - 1) if cl_cells[k] in fixed] + [len(cl_cells) - 1]
        for a, b in zip(cut[:-1], cut[1:]):
            xy = R.cells_xy(cl_cells[a:b + 1])
            sm = string_pull(xy, z, P.max_drive_grade, P.dev_m, piece_m=PIECE_M)
            if len(sm) >= 2:
                lines.append(sm)
                classes.append(cl)
    info = {"terminals": len(T), "reached": int(reached.sum()), "unreachable": int((~reached).sum()),
            "loops": n_loops, **{f"built_{k}": v for k, v in tinfo.items()},
            "km": float(sum(np.hypot(*np.diff(l, axis=0).T).sum() for l in lines) / 1000),
            "max_drive_grade": P.max_drive_grade, "neighbours": 32}
    return MainResult(lines, classes, pts, kinds, reached, n_loops, info)


def lines_to_graph(lines, classes, L, step=None):
    """Nodes / edges / classes from polylines without moving any vertex: segments subdivided into pieces <= step on the
    segment itself, nodes deduplicated by exact coordinates (junction cells are shared vertices)."""
    step = PIECE_M if step is None else step
    key, nodes, E, C = {}, [], {}, []

    def nid(p):
        k = (round(float(p[0]), 6), round(float(p[1]), 6))
        if k not in key:
            key[k] = len(nodes)
            nodes.append([float(p[0]), float(p[1])])
        return key[k]

    for ln, cl in zip(lines, classes):
        pts = [ln[0]]
        for a, b in zip(ln[:-1], ln[1:]):
            m = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
            pts += [a + (b - a) * t for t in np.linspace(0, 1, m + 1)[1:]]
        ids = [nid(p) for p in pts]
        for a, b in zip(ids[:-1], ids[1:]):
            if a != b:
                k = (min(a, b), max(a, b))
                E[k] = min(E.get(k, cl), cl)
    edges = np.array(list(E.keys()), int).reshape(-1, 2)
    return np.array(nodes, float).reshape(-1, 2), edges, np.array(list(E.values()), int)


def to_road_graph(res: MainResult, L: float):
    from urbanmorph.graphs.road_graph import RoadGraph, is_border
    if not res.lines:
        return None
    N, E, C = lines_to_graph(res.lines, res.classes, L)
    return RoadGraph(N, E, is_border(N, size=L), edge_class=C, edge_struct=np.zeros(len(E), int))


# ---------------------------------------------------------------- grade-capped routes for the local pass
def capped_route(R: Router, P, Q, max_len, dev_m=12.0, accept=None):
    """Least-cost route under the cap between points P and Q (metres), as a polyline whose every segment passes the
    declared measure (including the end pieces node -> cell), length <= max_len; else None.
    accept: optional poly -> bool (street-shape controls, scripts/m22_hier.py); a rejected route returns None."""
    a, b = _rc(P, R.H, R.W)[0], _rc(Q, R.H, R.W)[0]
    fa, fb = int(a[0] * R.W + a[1]), int(b[0] * R.W + b[1])
    D, pred, _ = R.dij(fa, limit=max_len * 40)
    if not np.isfinite(D[fb]):
        return None
    xy = R.cells_xy(Router.path(pred, fb))
    poly = np.vstack([P, xy, Q])
    poly = poly[np.r_[True, np.hypot(*np.diff(poly, axis=0).T) > 1e-6]]
    if (seg_grades(R.z, poly[:-1], poly[1:]) > R.cap - MARGIN).any():
        return None
    poly = string_pull(poly, R.z, R.cap, dev_m)
    if np.hypot(*np.diff(poly, axis=0).T).sum() > max_len:
        return None
    if accept is not None and not accept(poly):
        return None
    return poly


def connect_components(nodes, edges, cls, R: Router, max_len=250.0, min_comp_m=150.0, big_comp_m=500.0, big_len=600.0,
                       accept=None, seed_xy=None):
    """Grade-capped connectors: every drivable component not touching the main network (classes 0-1) is joined to the
    network by its least-cost route under the cap (every segment checked on the declared measure) if that route is
    <= max_len (<= big_len for components with >= big_comp_m of street: a neighbourhood gets an access road);
    components shorter than min_comp_m are not joined. Largest first, in passes until none joins. Class 2."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    H, W = R.H, R.W
    nodes, edges, cls = np.asarray(nodes, float), np.asarray(edges, int).reshape(-1, 2), np.asarray(cls, int)
    seed = None
    if seed_xy is not None and not np.isin(cls, (0, 1)).any():   # no main roads: the start point seeds the network
        seed = len(nodes)
        nodes = np.vstack([nodes, np.asarray(seed_xy, float).reshape(1, 2)])
    n = len(nodes)
    _, lab = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)), directed=False)
    used = np.zeros(n, bool)
    used[edges.ravel()] = True
    net_labs = set(lab[edges[np.isin(cls, (0, 1))].ravel()].tolist())
    if seed is not None:
        net_labs = {int(lab[seed])}
    comps = {}
    for v in np.flatnonzero(used):
        if lab[v] not in net_labs:
            comps.setdefault(lab[v], []).append(v)
    in_net = np.isin(lab, list(net_labs)) & used
    if seed is not None:
        in_net[seed] = True
    elen = np.hypot(*(nodes[edges[:, 0]] - nodes[edges[:, 1]]).T)

    def nbrs(v):                                         # neighbours of v in the input edges (for accept's end turns)
        return np.r_[edges[edges[:, 0] == v, 1], edges[edges[:, 1] == v, 0]]
    new_nodes, new_edges, rep = [], [], {"components": len(comps), "joined": 0, "connector_km": 0.0, "short": 0}
    if seed is not None:
        rep["seeded_at_start"] = True
    def _join(cid, lim_override=None, shape=True):
        cv = np.array(comps[cid])
        lim = big_len if float(elen[np.isin(edges[:, 0], cv)].sum()) >= big_comp_m else max_len
        if lim_override is not None:
            lim = lim_override
        net_v = np.flatnonzero(in_net)
        nc = _rc(nodes[net_v], H, W)
        src = np.unique(nc[:, 0] * W + nc[:, 1])
        D, pred, _ = R.dij(src, limit=lim * 40)
        cc = _rc(nodes[cv], H, W)
        f = cc[:, 0] * W + cc[:, 1]
        done = False
        for k in np.argsort(D[f])[:6]:                   # try the cheapest few component nodes
            if not np.isfinite(D[f[k]]):
                break
            pth = Router.path(pred, f[k])[::-1]
            xy = R.cells_xy(pth)
            near = net_v[np.argsort(np.hypot(*(nodes[net_v] - xy[-1]).T))[:4]]
            for tgt in near:
                poly = np.vstack([nodes[cv[k]], xy, nodes[tgt]])
                poly = poly[np.r_[True, np.hypot(*np.diff(poly, axis=0).T) > 1e-6]]
                if len(poly) < 2 or (seg_grades(R.z, poly[:-1], poly[1:]) > R.cap - MARGIN).any():
                    continue
                poly = string_pull(poly, R.z, R.cap)
                ln = float(np.hypot(*np.diff(poly, axis=0).T).sum())
                if ln > lim:
                    continue
                if accept is not None and shape:             # street-shape controls: (poly, pre, post) -> bool
                    ends = [nodes[nb[0]] if len(nb := nbrs(v)) == 1 else None for v in (int(cv[k]), int(tgt))]
                    if not accept(poly, ends[0], ends[1]):
                        rep["shape_rejected"] = rep.get("shape_rejected", 0) + 1
                        continue
                ids = [int(cv[k])]
                for p in poly[1:-1]:
                    ids.append(n + len(new_nodes))
                    new_nodes.append(p)
                ids.append(int(tgt))
                new_edges.extend((a, b) for a, b in zip(ids[:-1], ids[1:]) if a != b)
                in_net[cv] = True
                rep["joined"] += 1
                rep["connector_km"] += ln / 1000
                done = True
                break
            if done:
                break
        return done

    todo = []
    for cid in sorted(comps, key=lambda c: -len(comps[c])):
        if float(elen[np.isin(edges[:, 0], np.array(comps[cid]))].sum()) < min_comp_m:
            rep["short"] += 1
        else:
            todo.append(cid)
    rep["passes"] = 0

    def _passes(todo):
        while todo:                                      # passes until no component joins (joined ones extend the net)
            rep["passes"] += 1
            left = []
            for cid in todo:
                if not _join(cid):
                    left.append(cid)
            if len(left) == len(todo):
                break
            todo = left
        return todo
    todo = _passes(todo)
    if seed is not None and rep["joined"] == 0 and comps:
        # No main roads and no street within the connector limits of the start: the start point was left off the
        # network (all-pairs study, 29 Dec 2026: 22 of 3,800 runs; with the guarantee on, the town was cut to the
        # piece nearest the start, sometimes a few metres of street). The longest piece now gets an access road from
        # the start of any length under the cap, then the other pieces join as usual.
        # The start point is a hard control and the bend limit an opt-in shape control: if no access route keeps the
        # bend limit, the road is built without it (reported; its bends are counted by the shape measures).
        big = max(comps, key=lambda c: float(elen[np.isin(edges[:, 0], np.array(comps[c]))].sum()))
        if _join(big, lim_override=np.inf):
            rep["start_access_road"] = True
        elif accept is not None and _join(big, lim_override=np.inf, shape=False):
            rep["start_access_road"] = "bend limit relaxed"
        else:
            rep["start_access_road"] = False
        if rep["start_access_road"]:
            _passes([c for c in todo if c != big])
    if new_nodes:
        nodes = np.vstack([nodes, np.array(new_nodes)])
    if new_edges:
        edges = np.vstack([edges, np.array(new_edges, int)])
        cls = np.r_[cls, np.full(len(new_edges), 2)]
    return nodes, edges, cls, rep

