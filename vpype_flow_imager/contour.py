"""Contour lines: topographic-map lines of equal brightness.

The image darkness is treated as a height map and cut at evenly spaced levels;
each cut is traced with marching squares, with the crossing points interpolated
between pixels, so the lines are smooth rather than following the pixel grid. The
segments of each level are then joined into polylines: closed loops around dark or
bright spots, and open lines that end at the image border. Where the brightness changes
suddenly, all levels fall on nearly the same spot; the parts of lines closer than
--min_sep to a lighter level's line are left out, so the edge plots as a few lines
rather than a solid band.
"""
import numpy as np

from .imaging import CMYK_COLORS, SourceImage


def _segments(f, t):
    """Marching squares on f (H, W) at level t.

    Returns (seg, xy): seg (S, 2) holds the ids of the two grid edges each segment
    joins, and xy (E, 2) the (x, y) crossing point on every grid edge (NaN where
    the edge is not crossed). Edge ids: horizontal edge (i, j)-(i, j+1) is
    i * (W - 1) + j, vertical edge (i, j)-(i+1, j) is H * (W - 1) + i * W + j.
    """
    H, W = f.shape
    above = f >= t
    n_h = H * (W - 1)
    xy = np.full((n_h + (H - 1) * W, 2), np.nan)

    def crossing(fa, fb):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (t - fa) / (fb - fa)

    # crossings on horizontal edges
    cut = above[:, :-1] != above[:, 1:]
    i, j = np.nonzero(cut)
    xy[i * (W - 1) + j] = np.stack((j + crossing(f[i, j], f[i, j + 1]), i), axis=1)
    # ... and on vertical edges
    cut = above[:-1, :] != above[1:, :]
    i, j = np.nonzero(cut)
    xy[n_h + i * W + j] = np.stack((j, i + crossing(f[i, j], f[i + 1, j])), axis=1)

    # cells: corners top-left, top-right, bottom-right, bottom-left
    case = (above[:-1, :-1].astype(np.uint8) | above[:-1, 1:] << 1
            | above[1:, 1:] << 2 | above[1:, :-1] << 3)
    ci, cj = np.nonzero((case != 0) & (case != 15))
    case = case[ci, cj]
    top = ci * (W - 1) + cj
    bottom = top + (W - 1)
    left = n_h + ci * W + cj
    right = left + 1
    edges = np.stack((top, right, bottom, left), axis=1)  # crossed iff its ends differ
    bits = np.stack([(case >> k) & 1 for k in range(4)], axis=1)  # tl, tr, br, bl
    crossed = bits != np.roll(bits, -1, axis=1)  # top: tl-tr, right: tr-br, ...

    seg = []
    single = crossed.sum(axis=1) == 2
    seg.append(edges[single][crossed[single]].reshape(-1, 2))
    # saddles (two opposite corners above): decided by the cell's centre value
    saddle = ~single
    if saddle.any():
        e = edges[saddle]
        c = case[saddle]
        si, sj = ci[saddle], cj[saddle]
        centre = (f[si, sj] + f[si, sj + 1] + f[si + 1, sj + 1] + f[si + 1, sj]) / 4
        # tl & br above (case 5) with the centre above, or tr & bl above (case 10)
        # with the centre below: the line cuts off the tr and bl corners
        cut_tr_bl = (c == 5) == (centre >= t)
        tr_bl = np.concatenate((e[cut_tr_bl][:, [0, 1]], e[cut_tr_bl][:, [3, 2]]))
        tl_br = np.concatenate((e[~cut_tr_bl][:, [0, 3]], e[~cut_tr_bl][:, [1, 2]]))
        seg += [tr_bl, tl_br]
    return np.concatenate(seg), xy


def _chain(seg):
    """Join segments (S, 2) of node ids, where every node is shared by at most two
    segments, into chains of node ids. A closed chain repeats its first node."""
    if len(seg) == 0:
        return []
    ids, inv = np.unique(seg, return_inverse=True)
    inv = inv.reshape(-1, 2)
    n = len(ids)
    ends = np.concatenate((inv[:, 0], inv[:, 1]))
    partner = np.concatenate((inv[:, 1], inv[:, 0]))
    order = np.argsort(ends, kind="stable")
    deg = np.bincount(ends, minlength=n)
    first = np.concatenate(([0], np.cumsum(deg)[:-1]))
    nb = np.full((n, 2), -1)
    nb[:, 0] = partner[order[first]]
    two = deg == 2
    nb[two, 1] = partner[order[first[two] + 1]]

    nb = nb.tolist()
    seen = [False] * n
    chains = []
    # open chains start at a node with one neighbour, then the rest are loops
    starts = np.concatenate((np.flatnonzero(deg == 1), np.flatnonzero(two))).tolist()
    for s in starts:
        if seen[s]:
            continue
        chain = [s]
        seen[s] = True
        prev, cur = -1, s
        while True:
            a, b = nb[cur]
            nxt = a if a != prev else b
            if nxt == -1:  # an open end
                break
            if seen[nxt]:  # back at the start: a loop
                chain.append(nxt)
                break
            chain.append(nxt)
            seen[nxt] = True
            prev, cur = cur, nxt
        chains.append(ids[chain])
    return chains


def contour_lines(darkness, level):
    """The contour lines of a darkness map (H, W) at one level, as a list of
    (N, 2) arrays of (x, y) points; closed lines end where they start."""
    seg, xy = _segments(darkness, level)
    return [xy[chain] for chain in _chain(seg)]


def path_length(path):
    return float(np.hypot(*np.diff(path, axis=0).T).sum())


def densify(path, step):
    """The polyline `path` with points added so that none are more than `step`
    apart."""
    seg = np.diff(path, axis=0)
    n = np.maximum(np.ceil(np.hypot(*seg.T) / step).astype(np.intp), 1)
    idx = np.repeat(np.arange(len(seg)), n)
    k = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
    pts = path[idx] + seg[idx] * (k / n[idx])[:, None]
    return np.concatenate((pts, path[-1:]))


def _kept_runs(path, keep):
    """The pieces of `path` made of consecutive kept points. A closed path cut
    somewhere keeps its piece across the start joined."""
    if keep.all():
        return [path]
    edges = np.flatnonzero(np.diff(np.concatenate(([0], keep.view(np.int8), [0]))))
    runs = [path[a:b] for a, b in zip(edges[::2], edges[1::2])]
    closed = len(path) > 2 and np.array_equal(path[0], path[-1])
    if closed and keep[0] and keep[-1] and len(runs) > 1:
        runs[0] = np.concatenate((runs.pop()[:-1], runs[0]))
    return runs


def contours(darkness, levels=8, min_length=10.0, min_sep=0.0):
    """Contour lines of a darkness map (H, W) in [0, 1] at `levels` evenly spaced
    darkness levels (k / (levels + 1), k = 1 .. levels), dropping lines (and
    pieces of lines) shorter than `min_length` (px).

    min_sep: the levels are drawn from the lightest; the parts of a line closer
    than this (px) to a line of a lighter level are left out, as a map leaves out
    contours on a cliff, so that steep edges do not plot as a solid band.

    Returns a list of (N, 2) arrays, lightest level first."""
    from scipy.spatial import cKDTree

    if levels < 1:
        raise ValueError("levels must be at least 1")
    kept = []
    tree = None  # densified points of the kept lines
    for k in range(1, levels + 1):
        new = [p for p in contour_lines(darkness, k / (levels + 1))
               if path_length(p) >= min_length]
        if tree is not None and new:
            d, _ = tree.query(np.concatenate(new), distance_upper_bound=min_sep)
            keep = np.split(d >= min_sep, np.cumsum([len(p) for p in new])[:-1])
            new = [run for p, m in zip(new, keep) for run in _kept_runs(p, m)
                   if len(run) >= 2 and path_length(run) >= min_length]
        kept += new
        if min_sep > 0 and new:
            tree = cKDTree(np.concatenate([densify(p, min_sep / 4) for p in kept]))
    return kept


def contour_img(document, filename, levels, blur, min_length, min_sep, gamma, max_size,
                layer, width=None, pen=None, cmyk=False):
    """ The body of the `contour_img` command (defined in cli.py) """
    import click
    import vpype_cli

    if levels < 1:
        raise click.BadParameter("--levels must be at least 1")
    if blur < 0:
        raise click.BadParameter("--blur must not be negative")
    src = SourceImage(filename, max_size, width=width, pen=pen)
    # specks shorter than a few pen widths would plot as blobs
    min_length = src.spacing(min_length, 8, 10.0, name="min_length", warn_below=0)
    if min_sep is not None and min_sep < 0:
        raise click.BadParameter("--min_sep must not be negative")
    # lines closer than about a pen width merge
    min_sep = src.spacing(min_sep, 1.5, 1.5, name="min_sep", warn_below=1.0)
    target = vpype_cli.single_to_layer_id(layer, document)
    for i, channel in enumerate(src.channels(cmyk)):
        # darkness_map blurs with sigma = pitch / 2
        darkness = src.darkness(2.0 * blur, gamma, channel=channel)
        paths = contours(darkness, levels=levels, min_length=min_length,
                         min_sep=min_sep)
        src.add_paths(document, paths, target + i, color=CMYK_COLORS[i] if cmyk else None)
    return src.finish(document)
