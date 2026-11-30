"""Circle halftone: dots on a (rotated) grid, sized by the image darkness.

Like newspaper printing: each grid cell gets one dot whose size follows the
darkness averaged over the cell. Dots are either filled, drawn as a small spiral
that ends in a full circle (the dot area follows the darkness, so the ink does
too), or plain outline circles (the radius follows the darkness).
With --cmyk, each ink is drawn on its own screen angle.
"""
import math

import numpy as np

from .spiral import (_arc_length, _theta_at_arc_length, darkness_map, resize_to_max,
                     sample_bilinear, to_gray)
from .squiggle import CMYK_ANGLES

# below this fraction of the largest dot radius, no dot is drawn
MIN_DOT = 0.1


def grid_points(W, H, pitch, angle=45.0, grid="square"):
    """Dot centres of a square or hexagonal grid with spacing `pitch`, rotated by
    `angle` degrees (counterclockwise on the drawing) around the image centre,
    covering the image [0, W-1] x [0, H-1]."""
    c = np.array(((W - 1) / 2.0, (H - 1) / 2.0))
    a = math.radians(-angle)  # y points down
    u = np.array((math.cos(a), math.sin(a)))
    v = np.array((-math.sin(a), math.cos(a)))
    row = pitch * math.sqrt(3) / 2 if grid == "hex" else pitch
    reach = math.hypot(W, H) / 2 + pitch
    nj = int(math.ceil(reach / row))
    ni = int(math.ceil(reach / pitch)) + 1
    j, i = np.meshgrid(np.arange(-nj, nj + 1), np.arange(-ni, ni + 1), indexing="ij")
    s = i * pitch + (np.where(j % 2 == 1, pitch / 2, 0.0) if grid == "hex" else 0.0)
    t = j * row
    pts = c + s.reshape(-1, 1) * u + t.reshape(-1, 1) * v
    keep = (pts[:, 0] >= 0) & (pts[:, 0] <= W - 1) & (pts[:, 1] >= 0) & (pts[:, 1] <= H - 1)
    return pts[keep]


def dot_radius(darkness, pitch, style="spiral", grid="square"):
    """Dot radius for a darkness in [0, 1] (array or scalar)."""
    if style == "circle":
        return np.asarray(darkness) * pitch / 2  # outline length ~ darkness
    cell_area = pitch * pitch * (math.sqrt(3) / 2 if grid == "hex" else 1.0)
    return np.sqrt(np.asarray(darkness) * cell_area / math.pi)  # dot area ~ darkness


def _circle(cx, cy, r, ds, start=0.0):
    n = max(8, int(math.ceil(2 * math.pi * r / ds)))
    phi = start + 2 * math.pi * np.arange(n + 1) / n
    return np.stack((cx + r * np.cos(phi), cy + r * np.sin(phi)), axis=1)


def _spiral_dot(cx, cy, r, fill_pitch, ds):
    """A filled dot: an Archimedean spiral (turns fill_pitch apart) from the centre
    out to radius r, then a full circle at r."""
    if r <= fill_pitch:
        return _circle(cx, cy, r, ds)
    b = fill_pitch / (2 * math.pi)
    theta_max = r / b
    s = np.arange(0.0, _arc_length(theta_max, b), ds)
    theta = np.append(_theta_at_arc_length(s, b), theta_max)
    spiral = np.stack((cx + b * theta * np.cos(theta), cy + b * theta * np.sin(theta)), axis=1)
    return np.concatenate((spiral, _circle(cx, cy, r, ds, start=theta_max)[1:]))


def circle_halftone(darkness, pitch=8.0, style="spiral", fill_pitch=None, angle=45.0,
                    grid="square"):
    """Halftone dots over a darkness map (H, W) with values in [0, 1].

    pitch: distance between dot centres (px).
    style: "spiral" (filled dots, area ~ darkness) or "circle" (outlines,
        radius ~ darkness).
    fill_pitch: distance between the turns of the spiral filling a dot (px),
        default pitch / 8.
    angle: screen angle in degrees.
    grid: "square" or "hex".

    Returns a list of (N, 2) arrays of (x, y) points, one per dot.
    """
    if pitch <= 0:
        raise ValueError("pitch must be positive")
    if style not in ("spiral", "circle"):
        raise ValueError(f"unknown style {style!r}")
    if grid not in ("square", "hex"):
        raise ValueError(f"unknown grid {grid!r}")
    if fill_pitch is None:
        fill_pitch = pitch / 8
    if fill_pitch <= 0:
        raise ValueError("fill_pitch must be positive")
    H, W = darkness.shape
    centres = grid_points(W, H, pitch, angle=angle, grid=grid)
    d = sample_bilinear(darkness, centres[:, 0], centres[:, 1])
    radii = dot_radius(d, pitch, style=style, grid=grid)
    r_min = MIN_DOT * float(dot_radius(1.0, pitch, style=style, grid=grid))
    ds = min(fill_pitch, pitch / 8)
    dots = []
    for (cx, cy), r in zip(centres, radii):
        if r < r_min:
            continue
        if style == "spiral":
            dot = _spiral_dot(cx, cy, r, fill_pitch, ds)
        else:
            dot = _circle(cx, cy, r, ds)
        dot[:, 0] = np.clip(dot[:, 0], 0, W - 1)  # dots at the border
        dot[:, 1] = np.clip(dot[:, 1], 0, H - 1)
        dots.append(dot)
    return dots


def halftone_img(document, filename, pitch, style, fill_pitch, angle, grid, gamma,
                 max_size, cmyk, layer):
    """ The body of the `halftone_img` command (defined in cli.py) """
    import click
    import cv2
    import vpype as vp
    import vpype_cli

    img = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise click.BadParameter(f"cannot read image {filename}")
    gray, alpha = to_gray(img)
    small_alpha = resize_to_max(alpha, max_size) if alpha is not None else None
    if cmyk:
        if img.ndim != 3 or img.shape[2] < 3:
            raise click.BadParameter("--cmyk needs a colour image")
        from .vpype_flow_imager import split_cmyk
        channels = [ch[:, :, 0] for ch in split_cmyk(img.copy())]
        # the default --angle (45, the usual black screen) keeps the standard angles
        angles = [a + angle - 45.0 for a in CMYK_ANGLES]
    else:
        channels = [gray]
        angles = [angle]

    target = vpype_cli.single_to_layer_id(layer, document)
    for i, (channel, ang) in enumerate(zip(channels, angles)):
        small = resize_to_max(channel, max_size)
        scale_to_orig = channel.shape[0] / float(small.shape[0])
        darkness = darkness_map(small, pitch, gamma=gamma, alpha=small_alpha)
        lc = vp.LineCollection()
        for dot in circle_halftone(darkness, pitch=pitch, style=style,
                                   fill_pitch=fill_pitch, angle=ang, grid=grid):
            dot = scale_to_orig * dot
            lc.append(dot[:, 0] + dot[:, 1] * 1.j)
        document.add(lc, target + i)
    document.extend_page_size((float(img.shape[1]), float(img.shape[0])))
    document.add_to_sources(filename)
    return document
