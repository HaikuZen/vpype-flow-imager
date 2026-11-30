"""Concentric circles: rings that squiggle where the image is dark.

Rings `pitch` apart around a centre are displaced radially by a sine wave whose
amplitude grows with the image darkness under them (the same modulation as the
spiral halftone in spiral.py). Each ring holds a whole number of waves, so it
closes without a seam.
"""
import math

import numpy as np

from .spiral import darkness_map, resize_to_max, sample_bilinear, to_gray


def _split_closed(pts, inside):
    """Pieces of a closed ring (pts[0] == pts[-1]) where `inside` holds; a piece
    running over the start of the ring is joined across it."""
    if inside.all():
        return [pts]
    edges = np.flatnonzero(np.diff(np.concatenate(([0], inside.view(np.int8), [0]))))
    pieces = [pts[a:e] for a, e in zip(edges[::2], edges[1::2])]
    if inside[0] and inside[-1] and len(pieces) > 1:
        pieces = [np.concatenate((pieces[-1], pieces[0][1:]))] + pieces[1:-1]
    return [p for p in pieces if len(p) >= 2]


def concentric_circles(darkness, pitch=5.0, amplitude=0.9, wavelength=None,
                       center=(0.5, 0.5), cover=False, connect=False,
                       samples_per_wave=8):
    """Concentric squiggle rings over a darkness map (H, W) with values in [0, 1].

    pitch: distance between the rings (px).
    amplitude: largest squiggle half-width, as a fraction of pitch / 2.
    wavelength: squiggle wavelength along the ring (px), default `pitch / 2`;
        rounded per ring to a whole number of waves.
    center: ring centre as fractions (x, y) of the image width and height.
    cover: rings out to the farthest image corner, cut into arcs at the image
        border, instead of only the whole rings that fit inside the image.
    connect: join the rings into one line with short radial steps (not with cover).

    Returns a list of (N, 2) arrays of (x, y) points.
    """
    if pitch <= 0:
        raise ValueError("pitch must be positive")
    if wavelength is None:
        wavelength = pitch / 2
    if wavelength <= 0:
        raise ValueError("wavelength must be positive")
    if cover and connect:
        raise ValueError("connect cannot be combined with cover")
    H, W = darkness.shape
    cx = float(center[0]) * (W - 1)
    cy = float(center[1]) * (H - 1)
    max_offset = amplitude * pitch / 2.0
    if cover:
        r_max = max(math.hypot(x - cx, y - cy) for x in (0, W - 1) for y in (0, H - 1))
    else:
        # whole rings only, squiggle included
        r_max = min(cx, W - 1 - cx, cy, H - 1 - cy) - max_offset

    rings = []
    for k in range(1, int(math.floor(r_max / pitch)) + 1):
        r = k * pitch
        n_waves = max(1, int(round(2 * math.pi * r / wavelength)))
        n = n_waves * samples_per_wave
        phi = 2 * math.pi * np.arange(n + 1) / n  # closed: last point = first
        cos_p, sin_p = np.cos(phi), np.sin(phi)
        bx, by = cx + r * cos_p, cy + r * sin_p
        d = sample_bilinear(darkness, bx, by)
        offset = max_offset * d * np.sin(n_waves * phi)
        pts = np.stack((bx + offset * cos_p, by + offset * sin_p), axis=1)
        pts[-1] = pts[0]  # exact closure
        if cover:
            inside = (bx >= 0) & (bx <= W - 1) & (by >= 0) & (by <= H - 1)
            pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)  # squiggles at the border
            pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
            rings.extend(_split_closed(pts, inside))
        else:
            rings.append(pts)

    if connect and rings:
        # every ring starts and ends at angle 0, so ring k's end is one radial
        # step (pitch) from ring k + 1's start
        return [np.concatenate(rings)]
    return rings


def circles_img(document, filename, pitch, amplitude, wavelength, center, gamma,
                max_size, cover, connect, layer):
    """ The body of the `circles_img` command (defined in cli.py) """
    import click
    import cv2
    import vpype as vp
    import vpype_cli

    if cover and connect:
        raise click.UsageError("--connect cannot be combined with --cover")
    img = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise click.BadParameter(f"cannot read image {filename}")
    gray, alpha = to_gray(img)
    small = resize_to_max(gray, max_size)
    small_alpha = resize_to_max(alpha, max_size) if alpha is not None else None
    scale_to_orig = gray.shape[0] / float(small.shape[0])

    darkness = darkness_map(small, pitch, gamma=gamma, alpha=small_alpha)
    paths = concentric_circles(darkness, pitch=pitch, amplitude=amplitude,
                               wavelength=wavelength, center=center, cover=cover,
                               connect=connect)
    lc = vp.LineCollection()
    for path in paths:
        path = scale_to_orig * path
        lc.append(path[:, 0] + path[:, 1] * 1.j)
    document.add(lc, vpype_cli.single_to_layer_id(layer, document))
    document.extend_page_size((float(img.shape[1]), float(img.shape[0])))
    document.add_to_sources(filename)
    return document
