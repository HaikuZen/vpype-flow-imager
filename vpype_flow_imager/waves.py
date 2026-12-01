"""Waves: horizontal lines pushed up by the image darkness, like a mountain range
or a "joy plot".

Each line follows one image row and rises where the image is dark (or bright, with
invert). With occlusion, lines are drawn from the front (bottom) to the back, and
the parts of a line that fall below the lines in front of it are hidden, so the
peaks look solid.
"""
import math

import numpy as np

from .imaging import SourceImage


def _visible_runs(x, y, horizon, eps=1e-9):
    """Pieces of the polyline (x, y) that lie above `horizon` (smaller y), with
    their ends moved to where the polyline crosses the horizon."""
    above = horizon - y  # > 0: visible
    vis = above > eps
    if vis.all():
        return [np.stack((x, y), axis=1)]
    edges = np.flatnonzero(np.diff(np.concatenate(([0], vis.view(np.int8), [0]))))
    n = len(x)
    runs = []
    for a, b in zip(edges[::2], edges[1::2]):  # vis[a:b] is True
        px, py = list(x[a:b]), list(y[a:b])
        if a > 0:  # enters from the hidden sample a - 1
            t = above[a - 1] / (above[a - 1] - above[a])
            px.insert(0, x[a - 1] + t * (x[a] - x[a - 1]))
            py.insert(0, y[a - 1] + t * (y[a] - y[a - 1]))
        if b < n:  # leaves to the hidden sample b
            t = above[b - 1] / (above[b - 1] - above[b])
            px.append(x[b - 1] + t * (x[b] - x[b - 1]))
            py.append(y[b - 1] + t * (y[b] - y[b - 1]))
        if len(px) >= 2:
            runs.append(np.stack((px, py), axis=1))
    return runs


def waves(darkness, pitch=6.0, height=6.0, step=1.0, occlude=True):
    """Wave lines over a darkness map (H, W) with values in [0, 1].

    pitch: distance between the lines' baselines (px).
    height: largest rise of a line (where the darkness is 1), in multiples of pitch.
    step: horizontal distance between the points of a line (px).
    occlude: hide the parts of lines that are behind the lines in front of them.

    Returns a list of (N, 2) arrays of (x, y) points, front (bottom) line first.
    """
    if pitch <= 0:
        raise ValueError("pitch must be positive")
    if step <= 0:
        raise ValueError("step must be positive")
    H, W = darkness.shape
    rise = max(height, 0.0) * pitch
    # baselines from the bottom of the image up to `rise` below its top, so that
    # the highest peaks still fit; each baseline samples the matching image row
    top = min(rise, H - 1.0)
    n_rows = int(math.floor((H - 1 - top) / pitch)) + 1
    x = np.arange(0.0, W - 1 + 1e-9, step)
    if x[-1] < W - 1:
        x = np.append(x, W - 1.0)
    x0 = np.floor(x).astype(np.intp)
    x1 = np.minimum(x0 + 1, W - 1)
    fx = x - x0

    lines = []
    horizon = np.full(len(x), np.inf)
    for k in range(n_rows):  # front (bottom) to back
        base = (H - 1) - k * pitch
        img_y = (base - top) / max(H - 1 - top, 1e-9) * (H - 1)
        y0 = int(math.floor(img_y))
        y1 = min(y0 + 1, H - 1)
        fy = img_y - y0
        row = (darkness[y0, x0] * (1 - fx) + darkness[y0, x1] * fx) * (1 - fy) + \
              (darkness[y1, x0] * (1 - fx) + darkness[y1, x1] * fx) * fy
        y = base - rise * row
        if occlude:
            lines.extend(_visible_runs(x, y, horizon))
            np.minimum(horizon, y, out=horizon)
        else:
            lines.append(np.stack((x, y), axis=1))
    return lines


def waves_img(document, filename, pitch, height, gamma, invert, max_size, occlude,
              layer, width=None, pen=None):
    """ The body of the `waves_img` command (defined in cli.py) """
    import vpype_cli

    src = SourceImage(filename, max_size, width=width, pen=pen)
    pitch = src.spacing(pitch, 4, 6.0)
    paths = waves(src.darkness(pitch, gamma, invert=invert), pitch=pitch, height=height,
                  occlude=occlude)
    src.add_paths(document, paths, vpype_cli.single_to_layer_id(layer, document))
    return src.finish(document)
