"""TSP art: one continuous line through stipple points.

1. Weighted Voronoi stippling (Secord 2002): points are sampled with density
   proportional to the squared image darkness (see `tsp_art`), then moved by Lloyd iterations to the
   darkness-weighted centroids of their Voronoi cells, which spreads them evenly
   while keeping the density.
2. A closed tour through the points: Hilbert-curve order, improved by 2-opt moves
   (with nearest-neighbour candidate lists) until no move shortens it. A 2-opt
   optimal tour has no self-crossings; with candidate lists, rare crossings remain.
3. The tour is cut at its longest edge into an open path.

The 2-opt kernel is compiled with numba when it is installed.
"""
import math

import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_NUMBA = False


def stipple(darkness, n_points, iterations=30, rng=None):
    """n_points (x, y) positions with density following `darkness` (H, W) >= 0."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng() if rng is None else rng
    H, W = darkness.shape
    w = darkness.ravel().astype(np.float64)
    active = np.flatnonzero(w > 0)
    if n_points <= 0 or len(active) == 0:
        return np.zeros((0, 2))
    w = w[active]
    px = (active % W).astype(np.float64)
    py = (active // W).astype(np.float64)

    # initial points: pixels drawn with probability ~ darkness, jittered inside them
    pick = rng.choice(len(active), size=n_points, p=w / w.sum())
    pts = np.stack((px[pick], py[pick]), axis=1) + rng.uniform(-0.5, 0.5, (n_points, 2))

    pix = np.stack((px, py), axis=1)
    wx, wy = w * px, w * py
    for _ in range(iterations):
        _, cell = cKDTree(pts).query(pix, workers=-1)
        mass = np.bincount(cell, weights=w, minlength=n_points)
        has = mass > 0
        pts[has, 0] = np.bincount(cell, weights=wx, minlength=n_points)[has] / mass[has]
        pts[has, 1] = np.bincount(cell, weights=wy, minlength=n_points)[has] / mass[has]
    return pts


def hilbert_order(pts, order=16):
    """Indices that sort the points along a Hilbert curve over their bounding box."""
    n = 1 << order
    lo = pts.min(axis=0)
    span = max(float((pts.max(axis=0) - lo).max()), 1e-12)
    q = np.minimum(((pts - lo) / span * (n - 1)).astype(np.int64), n - 1)
    x, y = q[:, 0].copy(), q[:, 1].copy()
    d = np.zeros(len(pts), dtype=np.int64)
    s = n // 2
    while s > 0:
        rx = (x & s) > 0
        ry = (y & s) > 0
        d += s * s * ((3 * rx.astype(np.int64)) ^ ry.astype(np.int64))
        flip = ~ry & rx
        x = np.where(flip, n - 1 - x, x)
        y = np.where(flip, n - 1 - y, y)
        swap = ~ry
        x, y = np.where(swap, y, x), np.where(swap, x, y)
        s //= 2
    return np.argsort(d, kind="stable")


def _two_opt(tour, pos, xs, ys, neigh, max_passes):
    """2-opt on the closed tour in place, with sorted neighbour candidate lists.
    Returns the number of moves made. Compiled with numba when available (the
    same source runs as plain Python otherwise)."""
    n = tour.shape[0]
    k = neigh.shape[1]
    moves = 0
    for _ in range(max_passes):
        improved = False
        for a in range(n):
            moved = False
            for direction in range(2):  # 0: a's successor edge, 1: predecessor edge
                i = pos[a]
                if direction == 0:
                    b = tour[(i + 1) % n]
                else:
                    b = tour[(i - 1 + n) % n]
                d_ab = math.hypot(xs[a] - xs[b], ys[a] - ys[b])
                for m in range(k):
                    c = neigh[a, m]
                    d_ac = math.hypot(xs[a] - xs[c], ys[a] - ys[c])
                    if d_ac >= d_ab:
                        break  # sorted lists: no later candidate can gain
                    j = pos[c]
                    if direction == 0:
                        d = tour[(j + 1) % n]
                    else:
                        d = tour[(j - 1 + n) % n]
                    if c == b or d == a:
                        continue
                    delta = (d_ac + math.hypot(xs[b] - xs[d], ys[b] - ys[d])
                             - d_ab - math.hypot(xs[c] - xs[d], ys[c] - ys[d]))
                    if delta < -1e-9:
                        # direction 0: a b ... c d -> a c ... b d, reverse b..c
                        # direction 1: d c ... b a -> d b ... c a, reverse c..b
                        if direction == 0:
                            lo, hi = (i + 1) % n, j
                        else:
                            lo, hi = j, (i - 1 + n) % n
                        if lo > hi:
                            # wrapping range: reverse the complement instead,
                            # which gives the same cyclic tour
                            lo, hi = hi + 1, lo - 1
                        while lo < hi:
                            t1 = tour[lo]
                            t2 = tour[hi]
                            tour[lo] = t2
                            pos[t2] = lo
                            tour[hi] = t1
                            pos[t1] = hi
                            lo += 1
                            hi -= 1
                        moves += 1
                        improved = True
                        moved = True
                        break
                if moved:
                    break  # go on with the next city
        if not improved:
            break
    return moves


if HAVE_NUMBA:
    _two_opt_jit = njit(cache=True, nogil=True)(_two_opt)


def tour_length(pts, closed=True):
    seg = np.diff(pts, axis=0)
    length = np.hypot(seg[:, 0], seg[:, 1]).sum()
    if closed and len(pts) > 1:
        length += math.hypot(*(pts[0] - pts[-1]))
    return float(length)


def solve_tsp(pts, n_neighbors=10, max_passes=100, use_jit=None):
    """Open path visiting every point once: indices into pts."""
    from scipy.spatial import cKDTree

    n = len(pts)
    if n <= 3:
        return np.arange(n)
    if use_jit is None:
        use_jit = HAVE_NUMBA
    k = min(n_neighbors, n - 1)
    _, neigh = cKDTree(pts).query(pts, k=k + 1)
    neigh = np.ascontiguousarray(neigh[:, 1:], dtype=np.int64)

    tour = hilbert_order(pts).astype(np.int64)
    pos = np.empty(n, dtype=np.int64)
    pos[tour] = np.arange(n)
    xs = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    ys = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
    if use_jit:
        _two_opt_jit(tour, pos, xs, ys, neigh, max_passes)
    else:
        _two_opt(tour, pos, xs, ys, neigh, max_passes)

    # open the closed tour at its longest edge
    p = pts[tour]
    edge = np.hypot(*(np.roll(p, -1, axis=0) - p).T)
    cut = int(np.argmax(edge))
    return np.roll(tour, -(cut + 1))


def tsp_art(darkness, n_points=15000, iterations=30, rng=None, use_jit=None):
    """(N, 2) path of the TSP art for a darkness map in [0, 1], or an empty array.

    The ink per area of a path through evenly spread points grows with the square
    root of the point density, so the points get density ~ darkness ** 2 for the
    ink to follow the darkness."""
    pts = stipple(darkness ** 2, n_points, iterations=iterations, rng=rng)
    if len(pts) == 0:
        return pts
    return pts[solve_tsp(pts, use_jit=use_jit)]


def points_for_spacing(darkness, spacing):
    """Number of stipple points that puts the points in black areas about `spacing`
    px apart (tsp_art spreads them with density ~ darkness ** 2)."""
    weight = float((darkness ** 2).sum())  # black-pixel equivalents
    return int(min(max(round(weight / (spacing * spacing)), 100), 200000))


def tsp_img(document, filename, points, iterations, gamma, max_size, seed, layer,
            width=None, pen=None, cmyk=False):
    """ The body of the `tsp_img` command (defined in cli.py) """
    import vpype_cli

    from .imaging import CMYK_COLORS, SourceImage

    src = SourceImage(filename, max_size, width=width, pen=pen)
    if seed is None:
        seed = int(np.random.randint(2 ** 31 - 1))  # follows vpype's global seed
    target = vpype_cli.single_to_layer_id(layer, document)
    for i, channel in enumerate(src.channels(cmyk)):
        # pitch=1: only a light (half-pixel) blur, the stippling averages the rest
        darkness = src.darkness(1.0, gamma, channel=channel)
        n = points
        if n is None:
            n = 15000 if pen is None else points_for_spacing(darkness, 2 * src.pen_px())
        # each ink its own stipple pattern (seeds seed, seed + 1, ...)
        path = tsp_art(darkness, n_points=n, iterations=iterations,
                       rng=np.random.default_rng(seed + i))
        src.add_paths(document, [path], target + i, color=CMYK_COLORS[i] if cmyk else None)
    return src.finish(document)
