"""Hilbert curve halftone: one line that folds more finely where the image is dark.

The image is split into a row (or, for portrait images, a column) of near-square
tiles, each covered by a Hilbert curve stretched to the tile. A curve starts and
ends at the two corners of the same tile edge, so the tiles' curves join into one
continuous line. Each tile is subdivided along its curve: line length per area is
~ 1 / cell size, and the cell size should be `pitch / darkness` (the mean darkness
of the cell, from a summed-area table) for the ink to follow the image tone.
Halving cells only gives sizes a factor 2 apart, so where the ideal size lies
between two levels, the split decisions are error-diffused along the curve (as
in Riemersma dithering): the right fraction of cells is split, and the average
line density matches the darkness. Cells larger than `max_cell` are always split.
The line runs through the centres of the final cells in curve order; consecutive
cells share an edge.
"""
import math
import sys

import numpy as np

from .imaging import CMYK_COLORS, SourceImage


class _MeanDarkness:
    """Mean darkness over axis-aligned rectangles in O(1), 0 outside the image."""

    def __init__(self, darkness):
        self.H, self.W = darkness.shape
        self.sat = np.zeros((self.H + 1, self.W + 1))
        self.sat[1:, 1:] = darkness.cumsum(axis=0).cumsum(axis=1)

    def __call__(self, x0, y0, x1, y1):
        area = (x1 - x0) * (y1 - y0)
        # pixel (i, j) covers [j - 0.5, j + 0.5] x [i - 0.5, i + 0.5]
        a = min(max(int(round(x0 + 0.5)), 0), self.W)
        b = min(max(int(round(x1 + 0.5)), 0), self.W)
        c = min(max(int(round(y0 + 0.5)), 0), self.H)
        d = min(max(int(round(y1 + 0.5)), 0), self.H)
        if area <= 0 or a >= b or c >= d:
            return 0.0
        s = self.sat
        total = s[d, b] - s[c, b] - s[d, a] + s[c, a]
        return float(total) / area


def adaptive_hilbert(darkness, pitch=1.5, max_cell=None, offset=(0.0, 0.0)):
    """Centres of the adaptive Hilbert cells, in curve order, as an (N, 2) array:
    one continuous line over the whole image.

    pitch: the cell size (px) where the darkness is 1 (on average: cells are
        powers of 2 apart, see the module docstring).
    max_cell: the largest cell size (px), default 16 * pitch.
    offset: (dx, dy) shift of the cell grid, which still covers the whole image
        (used to keep the --cmyk inks' curves off each other).
    """
    if pitch <= 0:
        raise ValueError("pitch must be positive")
    if max_cell is None:
        max_cell = 16 * pitch
    H, W = darkness.shape
    # the image area, pixel edges included
    dx, dy = float(offset[0]), float(offset[1])
    x_lo, y_lo, w, h = -0.5 - dx, -0.5 - dy, float(W) + dx, float(H) + dy
    landscape = w >= h
    n_tiles = max(1, int(round(w / h if landscape else h / w)))
    tw, th = (w / n_tiles, h) if landscape else (w, h / n_tiles)
    depth = max(0, int(math.ceil(math.log2(math.sqrt(tw * th) / pitch))))
    mean = _MeanDarkness(darkness)
    out = []
    carry = [0.0]  # split area owed (> 0) or overdone (< 0), diffused along the curve

    def visit(x0, y0, xi, xj, yi, yj, n):
        # cell: corner (x0, y0), edge vectors (xi, xj) and (yi, yj); the curve
        # enters at the corner and leaves at the far end of the (yi, yj) edge
        area = abs(xi * yj - xj * yi)
        size = math.sqrt(area)
        if n > 0:
            if size > max_cell * (1 + 1e-9):
                split = True
            else:
                xs = (x0, x0 + xi, x0 + yi, x0 + xi + yi)
                ys = (y0, y0 + xj, y0 + yj, y0 + xj + yj)
                d = mean(min(xs), min(ys), max(xs), max(ys))
                # density wanted / density of this cell; splitting doubles it
                r = d * size / pitch
                if r >= 2:
                    split = True
                elif r <= 1:
                    split = False
                else:
                    # split a fraction r - 1 of such cells (by area)
                    carry[0] += (r - 1) * area
                    split = carry[0] >= area / 2
                    if split:
                        carry[0] -= area
            if split:
                hx, hy, kx, ky = xi / 2, xj / 2, yi / 2, yj / 2
                visit(x0, y0, kx, ky, hx, hy, n - 1)
                visit(x0 + hx, y0 + hy, hx, hy, kx, ky, n - 1)
                visit(x0 + hx + kx, y0 + hy + ky, hx, hy, kx, ky, n - 1)
                visit(x0 + hx + yi, y0 + hy + yj, -kx, -ky, -hx, -hy, n - 1)
                return
        out.append((x0 + (xi + yi) / 2, y0 + (xj + yj) / 2))

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 100 + 4 * (depth + 1)))
    try:
        for t in range(n_tiles):
            if landscape:
                # enter at the tile's bottom-left, leave at its bottom-right, where
                # the next tile starts
                visit(x_lo + t * tw, y_lo + h, 0.0, -h, tw, 0.0, depth)
            else:
                # enter at the top-left, leave at the bottom-left
                visit(x_lo, y_lo + t * th, w, 0.0, 0.0, th, depth)
    finally:
        sys.setrecursionlimit(limit)
    return np.array(out, dtype=np.float64).reshape(-1, 2)


def hilbert_halftone(darkness, pitch=1.5, max_cell=None, offset=(0.0, 0.0)):
    """The Hilbert halftone of a darkness map (H, W) in [0, 1]: a list with one
    (N, 2) path."""
    H, W = darkness.shape
    pts = adaptive_hilbert(darkness, pitch=pitch, max_cell=max_cell, offset=offset)
    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
    return [pts] if len(pts) >= 2 else []


def hilbert_img(document, filename, pitch, max_cell, gamma, max_size, layer, width=None,
                pen=None, cmyk=False):
    """ The body of the `hilbert_img` command (defined in cli.py) """
    import vpype_cli

    src = SourceImage(filename, max_size, width=width, pen=pen)
    # pitch is the spacing in black areas, where touching lines are the aim
    pitch = src.spacing(pitch, 1.5, 1.5, warn_below=1.0)
    target = vpype_cli.single_to_layer_id(layer, document)
    for i, channel in enumerate(src.channels(cmyk)):
        # each ink's grid shifted by half a fine cell (right, down, both), so the
        # four curves stay off each other
        offset = (pitch / 2 * (i % 2), pitch / 2 * (i // 2))
        # a light blur only: the cells average the darkness themselves
        paths = hilbert_halftone(src.darkness(1.0, gamma, channel=channel), pitch=pitch,
                                 max_cell=max_cell, offset=offset)
        src.add_paths(document, paths, target + i, color=CMYK_COLORS[i] if cmyk else None)
    return src.finish(document)
