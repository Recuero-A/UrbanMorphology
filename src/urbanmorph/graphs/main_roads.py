"""Main-road stage of the hierarchical generator (M22, "main roads first"; design in docs/M22_LOG.md, 5 Dec 2026).

Main roads are routed, never learned (E2: a learned cost adds nothing over the hand cost). On an 8 m grid with
8-connected edges, an edge steeper than the user's max drive grade does not exist; cost = E2's hand cost
len * (1 + (g / 0.08)^2) * 6 on water. Terminals = start points + connect_to points + density peaks; they are joined
by a Steiner tree (shortest-path heuristic: grow from the first start point, attach the cheapest terminal by its
least-cost path from any network cell) and then a few loops (terminal pairs whose cost along the network is > 1.6 x
their direct least cost). Terminals no route reaches under the cap are dropped and reported.

Frame: metres in [0, L] x [0, L], y north; grids row 0 = north (the domain convention).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

RES = 8.0
G0, WATER_X = 0.08, 6.0
NB = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass
class MainParams:
    max_drive_grade: float = 0.12
    peak_min_share: float = 0.15
    peak_sep_m: float = 400.0
    peaks_per_built_km2: float = 3.0
    max_peaks: int = 12
    density_sigma_m: float = 150.0
    loop_ratio: float = 1.6
    simplify_m: float = 6.0


@dataclass
class MainResult:
    lines: list                     # [(n, 2) metres]
    classes: list                   # per line: 1 mid, 0 for connect_to routes
    terminals: np.ndarray           # (k, 2) metres, the requested terminals
    kinds: list                     # "start" / "connect_to" / "peak"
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


def _xy(rc, H):
    rc = np.asarray(rc)
    return np.c_[(rc[:, 1] + 0.5) * RES, (H - rc[:, 0] - 0.5) * RES]


def _rc(p, H, W):
    p = np.atleast_2d(np.asarray(p, float))
    c = np.clip((p[:, 0] / RES).astype(int), 0, W - 1)
    r = np.clip((H - p[:, 1] / RES).astype(int), 0, H - 1)
    return np.c_[r, c]


class Router:
    """Capped 8-connected grid graph with the hand cost; Dijkstra from many sources."""

    def __init__(self, z, water, max_grade):
        from scipy.sparse import coo_matrix
        H, W = z.shape
        self.H, self.W = H, W
        idx = np.arange(H * W).reshape(H, W)
        I, J, V = [], [], []
        for dr, dc in NB:
            ln = RES * math.hypot(dr, dc)
            ra, rb, ca, cb = max(0, -dr), H - max(0, dr), max(0, -dc), W - max(0, dc)
            A = (slice(ra, rb), slice(ca, cb))
            B = (slice(ra + dr, rb + dr), slice(ca + dc, cb + dc))
            g = np.abs(z[B] - z[A]) / ln
            ok = np.isfinite(g) & (g <= max_grade)
            cst = ln * (1 + (g / G0) ** 2) * np.where(water[A] | water[B], WATER_X, 1.0)
            a, b = idx[A][ok], idx[B][ok]
            I += [a, b]
            J += [b, a]
            V += [cst[ok], cst[ok]]
        I, J, V = map(np.concatenate, (I, J, V))
        self.G = coo_matrix((V, (I, J)), shape=(H * W, H * W)).tocsr()
        from scipy.sparse.csgraph import connected_components
        deg = np.diff(self.G.indptr)
        _, lab = connected_components(self.G, directed=False)
        big = np.bincount(lab[deg > 0]).argmax() if (deg > 0).any() else -1
        self.routable = ((deg > 0) & (lab == big)).reshape(H, W)   # snap only into the largest capped component

    def snap(self, p):
        """Nearest cell of the largest capped component (flat index) to point p (a terminal on an isolated patch would
        otherwise strand the whole network)."""
        rr, cc = np.nonzero(self.routable)
        r, c = _rc(p, self.H, self.W)[0]
        k = int(np.argmin((rr - r) ** 2 + (cc - c) ** 2))
        return int(rr[k] * self.W + cc[k])

    def dij(self, sources, restrict=None):
        from scipy.sparse.csgraph import dijkstra
        G = self.G
        if restrict is not None:                         # only edges between allowed cells
            from scipy.sparse import diags
            D = diags(restrict.ravel().astype(float))
            G = (D @ G @ D).tocsr()
            G.eliminate_zeros()
        return dijkstra(G, indices=np.atleast_1d(sources), min_only=True, return_predecessors=True)

    @staticmethod
    def path(pred, d):
        out = [int(d)]
        while pred[out[-1]] >= 0:
            out.append(int(pred[out[-1]]))
        return out[::-1]


def density_peaks(dens: np.ndarray, region: np.ndarray, P: MainParams):
    """Greedy non-maximum suppression on the smoothed density (8 m grid); returns (k, 2) row/col."""
    from scipy import ndimage
    d = ndimage.gaussian_filter(dens.astype(float), P.density_sigma_m / RES, mode="nearest")
    d = np.where(region, d, 0)
    built_km2 = float((dens * region).sum() * RES * RES / 1e6)
    k = int(min(P.max_peaks, max(2, round(P.peaks_per_built_km2 * built_km2))))
    out, sep = [], P.peak_sep_m / RES
    order = np.argsort(d.ravel())[::-1]
    for f in order:
        if d.flat[f] < P.peak_min_share or len(out) >= k:
            break
        r, c = divmod(int(f), d.shape[1])
        if all((r - a) ** 2 + (c - b) ** 2 >= sep ** 2 for a, b in out):
            out.append((r, c))
    return np.array(out, int).reshape(-1, 2), built_km2


def route_mains(z, water, dens=None, region=None, start_points=None, connect_to=None, params: MainParams | None = None):
    """The main network. z, water, dens, region: 8 m grids over [0, L]^2 (row 0 north). Points in metres."""
    import shapely
    P = params or MainParams()
    H, W = z.shape
    region = np.ones((H, W), bool) if region is None else region
    dens = np.zeros((H, W)) if dens is None else dens
    R = Router(z, water, P.max_drive_grade)
    if start_points is None or len(start_points) == 0:
        wgt = np.where(region, dens, 0) + 1e-9 * region
        rr, cc = np.indices((H, W))
        start_points = _xy([[(rr * wgt).sum() / wgt.sum(), (cc * wgt).sum() / wgt.sum()]], H)
    pk, built_km2 = density_peaks(dens, region, P)
    T = [(np.asarray(p, float), "start") for p in np.atleast_2d(start_points)]
    T += [(np.asarray(p, float), "connect_to") for p in np.atleast_2d(connect_to)] if connect_to is not None and len(connect_to) else []
    T += [(p, "peak") for p in _xy(pk, H)] if len(pk) else []
    pts = np.array([t[0] for t in T])
    kinds = [t[1] for t in T]
    cells = [R.snap(p) for p in pts]
    net = np.zeros(H * W, bool)
    net[cells[0]] = True
    reached = np.zeros(len(T), bool)
    reached[0] = True
    paths = []                                             # (cell list, class)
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
    budget = max(1, len(idx_r) // 3)
    for _ in range(budget):                                # loops: big network detours get a direct route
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
        new = [c for c in best[1] if not net[c]]
        if len(new) < 300 / RES:
            break
        paths.append((best[1], 1))
        net[best[1]] = True
        n_loops += 1
    # cell paths -> polylines, split where they join existing network so the graph has real junctions
    lines, classes = [], []
    for pth, cl in paths:
        xy = _xy(np.c_[np.divmod(np.asarray(pth), W)], H)
        ls = shapely.simplify(shapely.linestrings(xy), P.simplify_m)
        co = shapely.get_coordinates(ls)
        if len(co) >= 2 and shapely.length(ls) > RES:
            lines.append(co)
            classes.append(cl)
    info = {"terminals": len(T), "reached": int(reached.sum()), "unreachable": int((~reached).sum()),
            "loops": n_loops, "built_km2": built_km2, "km": float(sum(np.hypot(*np.diff(l, axis=0).T).sum() for l in lines) / 1000),
            "max_drive_grade": P.max_drive_grade}
    return MainResult(lines, classes, pts, kinds, reached, n_loops, info)


def to_road_graph(res: MainResult, L: float):
    """Mains as a RoadGraph (build_graph resamples, merges coincident nodes and so makes the junctions)."""
    from urbanmorph.graphs.road_graph import RoadGraph, build_graph, is_border
    if not res.lines:
        return None
    g = build_graph(res.lines, classes=res.classes)
    return RoadGraph(g.nodes, g.edges, is_border(g.nodes, size=L), edge_class=g.classes(), edge_struct=g.structs())


def connect_components(nodes, edges, cls, z, water, max_grade, max_len=150.0, min_comp_m=80.0):
    """Grade-capped connectors: every street component not touching the main network (classes 0-1) is joined to the
    network component by its least-cost route under the cap if that route is <= max_len metres (components shorter than
    min_comp_m are not joined: fragments left by the steep pass); components are taken
    largest first and join the network once connected. Returns (nodes, edges, cls, report); connectors are class 2."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    H, W = z.shape
    R = Router(z, water, max_grade)
    nodes, edges, cls = np.asarray(nodes, float), np.asarray(edges, int).reshape(-1, 2), np.asarray(cls, int)
    n = len(nodes)
    _, lab = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)), directed=False)
    used = np.zeros(n, bool)
    used[edges.ravel()] = True
    net_labs = set(lab[edges[np.isin(cls, (0, 1))].ravel()].tolist())
    comps = {}
    for v in np.flatnonzero(used):
        if lab[v] not in net_labs:
            comps.setdefault(lab[v], []).append(v)
    in_net = np.isin(lab, list(net_labs)) & used
    cell = lambda v: _rc(nodes[v], H, W)[0]
    new_nodes, new_edges, rep = [], [], {"components": len(comps), "joined": 0, "connector_km": 0.0}
    for cid in sorted(comps, key=lambda c: -len(comps[c])):
        net_v = np.flatnonzero(in_net)
        nc = _rc(nodes[net_v], H, W)
        src = np.unique(nc[:, 0] * W + nc[:, 1])
        D, pred, srcof = R.dij(src)
        cv = np.array(comps[cid])
        ce = edges[np.isin(edges[:, 0], cv)]
        if float(np.hypot(*(nodes[ce[:, 0]] - nodes[ce[:, 1]]).T).sum()) < min_comp_m:
            continue
        cc = _rc(nodes[cv], H, W)
        f = cc[:, 0] * W + cc[:, 1]
        if not np.isfinite(D[f]).any():
            continue
        k = int(np.argmin(D[f]))
        pth = Router.path(pred, f[k])[::-1]              # component cell -> network cell
        xy = _xy(np.c_[np.divmod(np.asarray(pth), W)], H)
        tgt = net_v[int(np.argmin(np.hypot(*(nodes[net_v] - xy[-1]).T)))]
        P = np.vstack([nodes[cv[k]], xy[1:-1], nodes[tgt]]) if len(xy) > 2 else np.vstack([nodes[cv[k]], nodes[tgt]])
        ln = float(np.hypot(*np.diff(P, axis=0).T).sum())
        if ln > max_len:
            continue
        ids = [int(cv[k])]
        for p in P[1:-1]:
            ids.append(n + len(new_nodes))
            new_nodes.append(p)
        ids.append(int(tgt))
        new_edges += [(a, b) for a, b in zip(ids[:-1], ids[1:]) if a != b]
        in_net[cv] = True
        rep["joined"] += 1
        rep["connector_km"] += ln / 1000
    if new_nodes:
        nodes = np.vstack([nodes, np.array(new_nodes)])
    if new_edges:
        edges = np.vstack([edges, np.array(new_edges, int)])
        cls = np.r_[cls, np.full(len(new_edges), 2)]
    return nodes, edges, cls, rep
