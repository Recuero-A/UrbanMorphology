"""Raster <-> street graph, shared by every raster arm of the M22 head-to-head (docs/M22_LOG.md, amendment B2).

rasterise(nodes, edges, L, res, width_m): street graph (metres, y up, crop origin 0) -> boolean image, row 0 north.
vectorise(img, res, threshold, close_px, min_px, spur_m, dp_m): road image (probabilities or 0/1) -> (nodes, edges):
    1. binarise at threshold; 2. morphological closing with a disk of close_px (gap closing); 3. drop connected pieces
    under min_px pixels; 4. thin to a 1-pixel skeleton (scikit-image); 5. trace the skeleton: pixels with a
    neighbour count other than 2 are key pixels, touching key pixels form one junction (their centroid); chains between
    junctions / ends become polylines, loops without a key pixel are cut at one pixel; 6. dead-end chains shorter
    than spur_m are pruned (twice, so a fork of two spurs goes); 7. every chain is simplified by Douglas-Peucker with
    tolerance dp_m. Output nodes in metres (pixel centres, y up), edges as index pairs (polylines split into segments).
Settings are chosen by round-trip error (scripts/m22_vectorise_check.py), never by the comparison towns.
"""
from __future__ import annotations

import numpy as np

OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def rasterise(nodes, edges, L: float = 2048.0, res: float = 8.0, width_m: float | None = None) -> np.ndarray:
    """Boolean image (n x n, n = L / res, row 0 north): pixels crossed by an edge (sampled every res / 4 m); width_m
    (optional) dilates to that street width."""
    from scipy import ndimage
    n = int(round(L / res))
    img = np.zeros((n, n), bool)
    N, E = np.asarray(nodes, float).reshape(-1, 2), np.asarray(edges, int).reshape(-1, 2)
    for a, b in E:
        p, q = N[a], N[b]
        k = max(2, int(np.ceil(np.hypot(*(q - p)) / (res / 4))) + 1)
        t = np.linspace(0, 1, k)[:, None]
        P = p + t * (q - p)
        c = np.floor(P[:, 0] / res).astype(int)
        r = np.floor((L - P[:, 1]) / res).astype(int)
        ok = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        img[r[ok], c[ok]] = True
    if width_m and width_m > res:
        rad = int(round((width_m / res - 1) / 2))
        if rad > 0:
            y, x = np.ogrid[-rad:rad + 1, -rad:rad + 1]
            img = ndimage.binary_dilation(img, structure=x * x + y * y <= rad * rad)
    return img


def _skeleton(img, threshold, close_px, min_px):
    from scipy import ndimage
    from skimage.morphology import skeletonize
    m = np.asarray(img, float) > threshold
    if close_px > 0:
        y, x = np.ogrid[-close_px:close_px + 1, -close_px:close_px + 1]
        m = ndimage.binary_closing(m, structure=x * x + y * y <= close_px * close_px)
    if min_px > 1:
        lab, k = ndimage.label(m, structure=np.ones((3, 3)))
        if k:
            sz = ndimage.sum(m, lab, np.arange(1, k + 1))
            m = np.isin(lab, np.flatnonzero(sz >= min_px) + 1)
    return skeletonize(m)


def _trace(sk):
    """[(pixel list)] chains between key pixels (junction clusters / ends), plus the key-cluster id of each end."""
    from scipy import ndimage
    H, W = sk.shape
    pad = np.pad(sk, 1)
    nb = sum(np.roll(np.roll(pad, -dr, 0), -dc, 1) for dr, dc in OFFS)[1:-1, 1:-1] * sk
    key = sk & (nb != 2)
    klab, nk = ndimage.label(key, structure=np.ones((3, 3)))     # touching key pixels = one junction / end
    seen = np.zeros_like(sk, bool)
    chains = []

    def nbrs(r, c):
        for dr, dc in OFFS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and sk[rr, cc]:
                yield rr, cc

    def walk(start, nxt):
        path = [start, nxt]
        prev, cur = start, nxt
        while not key[cur] :
            seen[cur] = True
            step = [p for p in nbrs(*cur) if p != prev and p not in path[-3:]]
            if not step:
                break
            prev, cur = cur, step[0]
            path.append(cur)
            if seen[cur] and not key[cur]:
                break
        return path
    done_pairs = set()
    for r, c in zip(*np.nonzero(key)):
        for q in nbrs(r, c):
            if key[q]:
                if klab[q] != klab[r, c]:
                    pair = tuple(sorted([(r, c), q]))
                    if pair not in done_pairs:
                        done_pairs.add(pair)
                        chains.append([(r, c), q])
                continue
            if seen[q]:
                continue
            chains.append(walk((r, c), q))
    for r, c in zip(*np.nonzero(sk & ~key & ~seen)):              # loops with no key pixel
        if seen[r, c]:
            continue
        q = next(nbrs(r, c), None)
        if q is None:
            continue
        seen[r, c] = True
        p = walk((r, c), q)
        if len(p) > 2:
            chains.append(p + [(r, c)])
    return chains, klab


def vectorise(img, res: float = 8.0, threshold: float = 0.5, close_px: int = 1, min_px: int = 4,
              spur_m: float = 15.0, dp_m: float = 4.0):
    """(nodes (k x 2, metres, y up), edges (m x 2)) of a road image (row 0 north); see the module doc."""
    import shapely
    sk = _skeleton(img, threshold, close_px, min_px)
    H = sk.shape[0]
    if not sk.any():
        return np.zeros((0, 2)), np.zeros((0, 2), int)
    chains, klab = _trace(sk)

    def xy(p):
        return np.array([(p[1] + 0.5) * res, (H - p[0] - 0.5) * res])
    # end nodes: key clusters -> centroid; non-key ends (loops) -> their pixel
    kc = {}
    for lab in np.unique(klab[klab > 0]):
        rr, cc = np.nonzero(klab == lab)
        kc[int(lab)] = np.array([(cc.mean() + 0.5) * res, (H - rr.mean() - 0.5) * res])

    def end_id(p):
        lab = int(klab[p])
        return ("k", lab) if lab else ("p", p)
    polys = []
    for ch in chains:
        a, b = end_id(ch[0]), end_id(ch[-1])
        P = np.array([xy(p) for p in ch])
        if a[0] == "k":
            P[0] = kc[a[1]]
        if b[0] == "k":
            P[-1] = kc[b[1]]
        polys.append([a, b, P])
    # spur pruning: dead-end chains shorter than spur_m (an end whose cluster has degree 1)
    for _ in range(2):
        deg = {}
        for a, b, _P in polys:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        keep = []
        for a, b, P in polys:
            ln = float(np.hypot(*np.diff(P, axis=0).T).sum())
            dead = (deg[a] == 1) != (deg[b] == 1)
            if dead and ln < spur_m:
                continue
            keep.append([a, b, P])
        polys = keep
    ids, nodes, edges = {}, [], []

    def nid(key_, p):
        if key_ not in ids:
            ids[key_] = len(nodes)
            nodes.append(p)
        return ids[key_]
    for a, b, P in polys:
        if len(P) > 2 and dp_m > 0:
            P = np.asarray(shapely.simplify(shapely.linestrings(P), dp_m).coords)
        ia, ib = nid(a, P[0]), nid(b, P[-1])
        prev = ia
        for p in P[1:-1]:
            k = len(nodes)
            nodes.append(p)
            edges.append((prev, k))
            prev = k
        if prev != ib:
            edges.append((prev, ib))
    return np.array(nodes, float).reshape(-1, 2), np.array(edges, int).reshape(-1, 2)
