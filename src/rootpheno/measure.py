"""From predicted masks to measurements: find each plant, then measure its primary root and find its tip.

Steps, the same as in my course pipeline (simplified):
1. Plants: blobs of shoot or seed pixels near the sowing row, each given to the nearest of the five sowing
   positions (the plates always have five seedlings in a row).
2. Root skeleton: the root mask, closed to bridge one-pixel gaps, thinned to a one-pixel-wide skeleton.
3. Primary root: the root starts at the skeleton pixel closest to the bottom of the plant's seed or shoot;
   its length is the longest shortest path through the skeleton from there (Dijkstra, diagonal steps count
   sqrt 2), and the far end of that path is the root tip.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from .synthetic import SLOTS, SOWING_ROW

THRESHOLD = 0.5
MAX_SLOT_DISTANCE = 0.07  # a plant blob must be within 7% of the dish width of its sowing position
START_RADIUS = 30  # px: the root must start within this distance of the bottom of the seed or shoot
MAX_GAP = 40  # px: the largest gap in a root that is bridged



def skeleton_graph(skel: np.ndarray):
    """Sparse graph of a skeleton: node per pixel, edges to the 8 neighbours (weight 1 or sqrt 2)."""
    ys, xs = np.nonzero(skel)
    index = -np.ones(skel.shape, np.int64)
    index[ys, xs] = np.arange(len(ys))
    rows, cols, weights = [], [], []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ny, nx = ys + dy, xs + dx
        ok = (ny >= 0) & (ny < skel.shape[0]) & (nx >= 0) & (nx < skel.shape[1])
        ok[ok] = index[ny[ok], nx[ok]] >= 0
        a, b = np.arange(len(ys))[ok], index[ny[ok], nx[ok]]
        w = np.hypot(dy, dx)
        rows += [a, b]
        cols += [b, a]
        weights += [np.full(len(a), w), np.full(len(a), w)]
    n = len(ys)
    if n == 0:
        return np.zeros((0, 2), np.int64), coo_matrix((0, 0)).tocsr()
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return np.stack([ys, xs], 1), graph.tocsr()


def bridge_gaps(pixels: np.ndarray, graph, max_gap: float = MAX_GAP):
    """Join skeleton pieces split by a gap (a drop of condensation over a root, a faint stretch): from every
    end point, add an edge to the nearest pixel of another piece within max_gap px that is not above it."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if len(pixels) < 2:
        return graph
    _, piece = connected_components(graph, directed=False)
    ends = np.nonzero(np.diff(graph.indptr) == 1)[0]
    tree = cKDTree(pixels)
    rows, cols, weights = [], [], []
    for e in ends:
        best, best_d = -1, np.inf
        for j in tree.query_ball_point(pixels[e], max_gap):
            if piece[j] != piece[e] and pixels[j, 0] >= pixels[e, 0] - 5:
                d = float(np.hypot(*(pixels[j] - pixels[e])))
                if d < best_d:
                    best, best_d = j, d
        if best >= 0:
            rows += [e, best]
            cols += [best, e]
            weights += [best_d, best_d]
    if not rows:
        return graph
    return (graph + csr_matrix((weights, (rows, cols)), shape=graph.shape)).tocsr()


def find_plants(shoot_or_seed: np.ndarray):
    """For each sowing position, the (x, y) of the bottom of its plant blob, or None if no plant is seen."""
    side = shoot_or_seed.shape[1]
    labels, n = ndimage.label(shoot_or_seed)
    found = [None] * len(SLOTS)
    if n == 0:
        return found
    centres = ndimage.center_of_mass(shoot_or_seed, labels, range(1, n + 1))
    sizes = ndimage.sum(shoot_or_seed, labels, range(1, n + 1))
    for k, fx in enumerate(SLOTS):
        best = None
        for j, (cy, cx) in enumerate(centres):
            if sizes[j] < 8 or abs(cx - fx * side) > MAX_SLOT_DISTANCE * side or abs(cy - SOWING_ROW * side) > 0.12 * side:
                continue
            if best is None or abs(cx - fx * side) < abs(centres[best][1] - fx * side):
                best = j
        if best is not None:
            ys, xs = np.nonzero(labels == best + 1)
            bottom = ys.max()
            found[k] = (float(xs[ys >= bottom - 2].mean()), float(bottom))
    return found


def measure_crop(probs: np.ndarray):
    """Measurements for one dish crop from its probabilities (3, side, side).

    Returns a list of five dicts: slot, length (px), tip (x, y) in crop pixels or None, path (N, 2) of the
    primary root as (y, x) pixels for drawing.
    """
    root = probs[0] > THRESHOLD
    plant = (probs[1] > THRESHOLD) | (probs[2] > THRESHOLD)
    root = ndimage.binary_closing(root, structure=np.ones((3, 3)))
    labels, n = ndimage.label(root, structure=np.ones((3, 3)))
    if n:
        sizes = ndimage.sum(root, labels, range(1, n + 1))
        root = np.isin(labels, 1 + np.nonzero(sizes >= 20)[0])
    pixels, graph = skeleton_graph(skeletonize(root))
    graph = bridge_gaps(pixels, graph)
    # where each plant's root starts: the skeleton pixel nearest the bottom of its seed or shoot
    starts = {}
    for k, start_point in enumerate(find_plants(plant)):
        if start_point is None or not len(pixels):
            continue
        d = np.hypot(pixels[:, 1] - start_point[0], pixels[:, 0] - start_point[1])
        d[pixels[:, 0] < start_point[1] - 3] = np.inf  # only skeleton pixels below the seed can start the root
        s = int(np.argmin(d))
        if d[s] <= START_RADIUS and s not in starts.values():
            starts[k] = s
    # every skeleton pixel belongs to the plant whose root start is nearest along the skeleton, so a root that
    # touches a neighbour's root is not measured into it
    if starts:
        dist, pred, source = dijkstra(graph, indices=list(starts.values()), min_only=True, return_predecessors=True)
    results = []
    for k in range(len(SLOTS)):
        result = {"slot": k, "length": 0.0, "tip": None, "path": np.zeros((0, 2), int)}
        if k in starts:
            own = np.nonzero((source == starts[k]) & np.isfinite(dist))[0]
            t = int(own[np.argmax(dist[own])])
            path, node = [t], t
            while pred[node] >= 0:
                node = int(pred[node])
                path.append(node)
            result.update(length=float(dist[t]), tip=(float(pixels[t, 1]), float(pixels[t, 0])), path=pixels[path[::-1]])
        results.append(result)
    return results
