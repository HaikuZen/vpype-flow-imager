"""Exact nearest-neighbour searchers used for flowline separation tests.

All searchers share the interface used by `draw_fields_uniform`:

    searcher = Cls(initial_points, max_elements=..., search_ef=...)
    searcher.add_point(xy)
    dist, point = searcher.get_nearest(xy, max_dist=r)

`max_dist` is a hint: the caller only compares `dist < r`. A searcher may return
any distance >= r (e.g. inf) when no point lies within r, but must return the
exact nearest distance when one does.
"""
import math

import numpy as np


class BruteForceSearcher:
    """Exact search over all points. Fast enough for the few hundred points of
    a single streamline (used for its self-avoidance test)."""

    def __init__(self, points, max_elements=256, search_ef=None):
        self.pts = np.empty((max(int(max_elements or 256), 16), 2), dtype=np.float64)
        self.n = 0
        for p in points:
            self.add_point(p)

    def add_point(self, point):
        if self.n == len(self.pts):
            self.pts = np.concatenate([self.pts, np.empty_like(self.pts)])
        self.pts[self.n, 0] = point[0]
        self.pts[self.n, 1] = point[1]
        self.n += 1

    def get_nearest(self, query, max_dist=None):
        if self.n == 0:
            return math.inf, None
        diff = self.pts[:self.n] - (float(query[0]), float(query[1]))
        d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
        i = int(np.argmin(d2))
        return math.sqrt(d2[i]), self.pts[i]


class GridSearcher:
    """Exact nearest-neighbour search on a uniform grid over the image.

    Points are bucketed into square cells; a query with radius `max_dist` only
    looks at the block of cells overlapping that radius, evaluated in a single
    vectorised NumPy expression. Inserting is O(1). Points outside the image
    (e.g. the sentinel the caller starts with) are kept in a small side list
    that is always searched, so results stay exact.

    Needs the image size, which `draw_fields_uniform` supplies (see `needs_bounds`).
    """

    needs_bounds = True
    # Exact searcher for the per-streamline self-avoidance test (few points).
    path_searcher_class = BruteForceSearcher

    # Unused cell slots hold this coordinate: their squared distance (~1e200) is
    # larger than any real one, so queries need no per-slot mask.
    EMPTY = 1e100

    def __init__(self, points, width, height, cell_size=2.0, capacity=8,
                 max_elements=None, search_ef=None, use_jit=False):
        self.cell = float(cell_size)
        self.nx = int(math.ceil(width / self.cell)) + 1
        self.ny = int(math.ceil(height / self.cell)) + 1
        self.cap = int(capacity)
        # x and y in separate arrays, so a block slice is contiguous per cell
        self.xs = np.full((self.ny, self.nx, self.cap), self.EMPTY)
        self.ys = np.full((self.ny, self.nx, self.cap), self.EMPTY)
        self.counts = np.zeros(self.nx * self.ny, dtype=np.int64)
        self.meta = np.zeros(1, dtype=np.int64)  # [largest number of points in a cell]
        self.outside = []
        self.outside_arr = np.zeros((0, 2))
        self._kernels = None
        if use_jit:
            from .jit import make_grid_kernels
            self._kernels = make_grid_kernels()
        for p in points:
            self.add_point(p)

    @property
    def max_count(self):
        return int(self.meta[0])

    def _grow(self):
        shape = (self.ny, self.nx, 2 * self.cap)
        for name in ("xs", "ys"):
            grown = np.full(shape, self.EMPTY)
            grown[:, :, :self.cap] = getattr(self, name)
            setattr(self, name, grown)
        self.cap *= 2

    def add_point(self, point):
        x, y = float(point[0]), float(point[1])
        cx = math.floor(x / self.cell)
        cy = math.floor(y / self.cell)
        if not (0 <= cx < self.nx and 0 <= cy < self.ny):
            self.outside.append((x, y))
            self.outside_arr = np.array(self.outside, dtype=np.float64)
            return
        ci = cy * self.nx + cx
        k = int(self.counts[ci])
        if k == self.cap:
            self._grow()
        self.xs[cy, cx, k] = x
        self.ys[cy, cx, k] = y
        k += 1
        self.counts[ci] = k
        if k > self.meta[0]:
            self.meta[0] = k

    def add_points(self, points):
        """Add an (N, 2) array of points (same result as add_point on each)."""
        if self._kernels is None:
            for p in points:
                self.add_point(p)
            return
        add_kernel = self._kernels[1]
        pts = np.ascontiguousarray(points, dtype=np.float64)
        i = 0
        while i < len(pts):
            i = add_kernel(self.xs, self.ys, self.counts, self.meta, self.cell, pts, i)
            if i < len(pts):
                self.add_point(pts[i])  # grows the grid or stores an outside point
                i += 1

    def get_nearest(self, query, max_dist=None):
        qx, qy = float(query[0]), float(query[1])
        if max_dist is None:
            r = self.cell * max(self.nx, self.ny)  # whole grid
        else:
            r = float(max_dist)

        if self._kernels is not None:
            d2 = self._kernels[0](self.xs, self.ys, self.max_count, self.cell,
                                  self.outside_arr, len(self.outside), qx, qy, r)
            return math.sqrt(d2), None

        best_d2 = math.inf
        best = None
        c = self.cell
        cx0 = max(math.floor((qx - r) / c), 0)
        cx1 = min(math.floor((qx + r) / c), self.nx - 1) + 1
        cy0 = max(math.floor((qy - r) / c), 0)
        cy1 = min(math.floor((qy + r) / c), self.ny - 1) + 1
        m = self.max_count
        if cx0 < cx1 and cy0 < cy1 and m > 0:
            bx = self.xs[cy0:cy1, cx0:cx1, :m]
            by = self.ys[cy0:cy1, cx0:cx1, :m]
            d2 = (bx - qx) ** 2 + (by - qy) ** 2
            i = d2.argmin()
            v = float(d2.flat[i])
            if v < 1e199:  # not an empty slot
                best_d2 = v
                best = (float(bx.flat[i]), float(by.flat[i]))

        for (px, py) in self.outside:
            dx, dy = px - qx, py - qy
            d2 = dx * dx + dy * dy  # not `** 2`: C pow may round differently
            if d2 < best_d2:
                best_d2 = d2
                best = (px, py)

        return math.sqrt(best_d2), best
