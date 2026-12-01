"""Single-line spiral halftone ("squiggle spiral").

An Archimedean spiral r = b * theta (b = pitch / 2pi) is sampled at equal arc-length
steps from the image centre outwards. The line is displaced along the spiral's normal
by a sine wave of fixed wavelength, whose amplitude grows with the image darkness
under it: light areas give a plain line, dark areas a wide squiggle (more ink).
"""
import math

import numpy as np

from .imaging import (CMYK_COLORS, SourceImage, darkness_map, resize_to_max,  # noqa: F401
                      sample_bilinear, to_gray)


def _arc_length(theta, b):
    """Arc length of r = b * theta from 0 to theta."""
    return 0.5 * b * (theta * np.sqrt(1 + theta * theta) + np.arcsinh(theta))


def _theta_at_arc_length(s, b, iterations=6):
    """Inverse of _arc_length (Newton's method, vectorised)."""
    theta = np.sqrt(2 * s / b)  # exact for large theta, a good start elsewhere
    for _ in range(iterations):
        f = _arc_length(theta, b) - s
        theta = np.maximum(theta - f / (b * np.sqrt(1 + theta * theta)), 0.0)
    return theta


def spiral_halftone(darkness, pitch=5.0, amplitude=0.9, wavelength=None,
                    samples_per_wave=8, cover=False, rotation=0.0):
    """Spiral halftone of a darkness map (H, W) with values in [0, 1].

    pitch: distance between spiral turns (px).
    amplitude: largest squiggle half-width, as a fraction of pitch / 2 (1 = touching
        the neighbouring turns in fully black areas).
    wavelength: squiggle wavelength along the line (px), default `pitch / 2`.
    rotation: turn the spiral by this angle (radians) around the centre; a quarter
        turn moves its turns a quarter of the pitch outwards, so rotated spirals
        interleave (used for the --cmyk inks).
    cover: extend the spiral to the image corners and cut it at the image border
        (several segments) instead of stopping at the inscribed circle (one line).

    Returns a list of (N, 2) arrays of (x, y) points.
    """
    if pitch <= 0:
        raise ValueError("pitch must be positive")
    if wavelength is None:
        wavelength = pitch / 2
    if wavelength <= 0:
        raise ValueError("wavelength must be positive")
    H, W = darkness.shape
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    max_offset = amplitude * pitch / 2.0
    # the default single line stays inside the image, squiggle included
    radius = math.hypot(W, H) / 2.0 if cover else max((min(W, H) - 1) / 2.0 - max_offset, 0.0)
    b = pitch / (2 * math.pi)

    ds = wavelength / samples_per_wave
    s = np.arange(0.0, _arc_length(radius / b, b) + ds, ds)
    theta = _theta_at_arc_length(s, b)
    r = b * theta
    phi = theta + rotation  # exactly theta when not rotated
    cos_t, sin_t = np.cos(phi), np.sin(phi)
    x = cx + r * cos_t
    y = cy + r * sin_t

    # unit normal of the spiral (tangent d/dtheta = (b cos - r sin, b sin + r cos))
    tx = b * cos_t - r * sin_t
    ty = b * sin_t + r * cos_t
    tn = np.hypot(tx, ty)
    nx, ny = -ty / tn, tx / tn

    d = sample_bilinear(darkness, x, y)
    offset = max_offset * d * np.sin(2 * math.pi * s / wavelength)
    pts = np.stack((x + offset * nx, y + offset * ny), axis=1)

    if not cover:
        return [pts]
    inside = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], inside.view(np.int8), [0]))))
    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)  # squiggles at the border
    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
    return [pts[a:e] for a, e in zip(edges[::2], edges[1::2]) if e - a >= 2]


def spiral_img(document, filename, max_size, pitch, amplitude, wavelength, gamma,
               cover, layer, width=None, pen=None, cmyk=False):
    """ The body of the `spiral_img` command (defined in cli.py) """
    import vpype_cli

    src = SourceImage(filename, max_size, width=width, pen=pen)
    # with --cmyk the four inks' tracks interleave: 8 pen widths per ink keeps
    # the combined tracks 2 pen widths apart (4 per ink closes the paper off)
    pitch = src.spacing(pitch, 8 if cmyk else 4, 5.0)
    target = vpype_cli.single_to_layer_id(layer, document)
    for i, channel in enumerate(src.channels(cmyk)):
        # each ink's spiral a quarter turn further, so the four interleave
        paths = spiral_halftone(src.darkness(pitch, gamma, channel=channel), pitch=pitch,
                                amplitude=amplitude, wavelength=wavelength, cover=cover,
                                rotation=i * math.pi / 2)
        src.add_paths(document, paths, target + i, color=CMYK_COLORS[i] if cmyk else None)
    return src.finish(document)
