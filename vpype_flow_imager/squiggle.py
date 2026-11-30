"""Squiggle lines: parallel lines that squiggle where the image is dark.

Straight parallel lines `pitch` apart, at any angle, are displaced sideways by a
sine wave of fixed wavelength whose amplitude grows with the image darkness under
them (the same modulation as the spiral halftone in spiral.py). With --cmyk, each
ink is drawn at its own angle, like the screens of colour printing.
"""
import math

import numpy as np

from .spiral import darkness_map, resize_to_max, sample_bilinear, to_gray

# Classic halftone screen angles (degrees), added to --angle
CMYK_ANGLES = (15.0, 75.0, 0.0, 45.0)


def _clip_interval(p0, u, W, H):
    """Interval of t for which p0 + t * u lies in [0, W-1] x [0, H-1], or None."""
    t0, t1 = -math.inf, math.inf
    for p, d, hi in ((p0[0], u[0], W - 1), (p0[1], u[1], H - 1)):
        if abs(d) < 1e-12:
            if p < 0 or p > hi:
                return None
            continue
        a, b = (0 - p) / d, (hi - p) / d
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
    return (t0, t1) if t1 > t0 else None


def squiggle_lines(darkness, pitch=5.0, amplitude=0.9, wavelength=None, angle=0.0,
                   samples_per_wave=8, connect=False):
    """Squiggle lines over a darkness map (H, W) with values in [0, 1].

    pitch: distance between the lines (px).
    amplitude: largest squiggle half-width, as a fraction of pitch / 2.
    wavelength: squiggle wavelength along the line (px), default `pitch / 2`.
    angle: direction of the lines in degrees (0: horizontal, counterclockwise as
        seen on the drawing, whose y axis points down).
    connect: join the lines, alternating their direction, into a single line.

    Returns a list of (N, 2) arrays of (x, y) points.
    """
    if pitch <= 0:
        raise ValueError("pitch must be positive")
    if wavelength is None:
        wavelength = pitch / 2
    if wavelength <= 0:
        raise ValueError("wavelength must be positive")
    H, W = darkness.shape
    a = math.radians(-angle)  # y points down: negate for counterclockwise on paper
    u = np.array((math.cos(a), math.sin(a)))     # along the lines
    v = np.array((-math.sin(a), math.cos(a)))    # across the lines
    c = np.array(((W - 1) / 2.0, (H - 1) / 2.0))
    max_offset = amplitude * pitch / 2.0
    ds = wavelength / samples_per_wave

    # line offsets across the image, symmetric around the centre
    corners = np.array(((0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1))) - c
    reach = np.abs(corners @ v).max()
    k = int(math.floor(reach / pitch))
    lines = []
    for i in range(-k, k + 1):
        p0 = c + i * pitch * v
        span = _clip_interval(p0, u, W, H)
        if span is None:
            continue
        # t measured from the centre's projection keeps the phase aligned across lines
        t = np.arange(math.ceil(span[0] / ds), math.floor(span[1] / ds) + 1) * ds
        if len(t) < 2:
            continue
        base = p0 + t[:, None] * u
        d = sample_bilinear(darkness, base[:, 0], base[:, 1])
        offset = max_offset * d * np.sin(2 * math.pi * t / wavelength)
        pts = base + offset[:, None] * v
        pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)  # squiggles at the border
        pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
        lines.append(pts)

    if connect and lines:
        return [np.concatenate([ln if j % 2 == 0 else ln[::-1]
                                for j, ln in enumerate(lines)])]
    return lines


def squiggle_img(document, filename, pitch, amplitude, wavelength, angle, gamma,
                 max_size, connect, cmyk, layer):
    """ The body of the `squiggle_img` command (defined in cli.py) """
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
        angles = [angle + a for a in CMYK_ANGLES]
    else:
        channels = [gray]
        angles = [angle]

    target = vpype_cli.single_to_layer_id(layer, document)
    for i, (channel, ang) in enumerate(zip(channels, angles)):
        small = resize_to_max(channel, max_size)
        scale_to_orig = channel.shape[0] / float(small.shape[0])
        darkness = darkness_map(small, pitch, gamma=gamma, alpha=small_alpha)
        lc = vp.LineCollection()
        for path in squiggle_lines(darkness, pitch=pitch, amplitude=amplitude,
                                   wavelength=wavelength, angle=ang, connect=connect):
            path = scale_to_orig * path
            lc.append(path[:, 0] + path[:, 1] * 1.j)
        document.add(lc, target + i)
    document.extend_page_size((float(img.shape[1]), float(img.shape[0])))
    document.add_to_sources(filename)
    return document
