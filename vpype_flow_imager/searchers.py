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

    def __init__(self, points, width, height, cell_size=2.0, capacity=8,
                 max_elements=None, search_ef=None):
        self.cell = float(cell_size)
        self.nx = int(math.ceil(width / self.cell)) + 1
        self.ny = int(math.ceil(height / self.cell)) + 1
        self.cap = int(capacity)
        # zeros, not empty: unused slots are masked out, but garbage could overflow
        self.pts = np.zeros((self.ny, self.nx, self.cap, 2), dtype=np.float64)
        self.counts = np.zeros((self.ny, self.nx), dtype=np.int64)
        self.outside = []
        for p in points:
            self.add_point(p)

    def _grow(self):
        grown = np.zeros((self.ny, self.nx, 2 * self.cap, 2), dtype=np.float64)
        grown[:, :, :self.cap] = self.pts
        self.pts = grown
        self.cap *= 2

    def add_point(self, point):
        x, y = float(point[0]), float(point[1])
        cx = math.floor(x / self.cell)
        cy = math.floor(y / self.cell)
        if not (0 <= cx < self.nx and 0 <= cy < self.ny):
            self.outside.append((x, y))
            return
        k = self.counts[cy, cx]
        if k == self.cap:
            self._grow()
        self.pts[cy, cx, k, 0] = x
        self.pts[cy, cx, k, 1] = y
        self.counts[cy, cx] = k + 1

    def get_nearest(self, query, max_dist=None):
        qx, qy = float(query[0]), float(query[1])
        if max_dist is None:
            r = self.cell * max(self.nx, self.ny)  # whole grid
        else:
            r = float(max_dist)

        best_d2 = math.inf
        best = None
        c = self.cell
        cx0 = max(math.floor((qx - r) / c), 0)
        cx1 = min(math.floor((qx + r) / c), self.nx - 1)
        cy0 = max(math.floor((qy - r) / c), 0)
        cy1 = min(math.floor((qy + r) / c), self.ny - 1)
        if cx0 <= cx1 and cy0 <= cy1:
            counts = self.counts[cy0:cy1 + 1, cx0:cx1 + 1]
            m = int(counts.max())
            if m > 0:
                block = self.pts[cy0:cy1 + 1, cx0:cx1 + 1, :m]
                d2 = (block[..., 0] - qx) ** 2 + (block[..., 1] - qy) ** 2
                d2[np.arange(m) >= counts[..., np.newaxis]] = math.inf
                i = int(np.argmin(d2))
                if d2.flat[i] < best_d2:
                    best_d2 = float(d2.flat[i])
                    best = block.reshape(-1, 2)[i]

        for (px, py) in self.outside:
            dx, dy = px - qx, py - qy
            d2 = dx * dx + dy * dy  # not `** 2`: C pow may round differently
            if d2 < best_d2:
                best_d2 = d2
                best = np.array((px, py))

        return math.sqrt(best_d2), best
