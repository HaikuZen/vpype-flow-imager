"""Single-line spiral halftone ("squiggle spiral").

An Archimedean spiral r = b * theta (b = pitch / 2pi) is sampled at equal arc-length
steps from the image centre outwards. The line is displaced along the spiral's normal
by a sine wave of fixed wavelength, whose amplitude grows with the image darkness
under it: light areas give a plain line, dark areas a wide squiggle (more ink).
"""
import math

import cv2
import numpy as np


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


def sample_bilinear(img, x, y):
    """img (H, W) bilinearly interpolated at float positions; 0 outside the image."""
    H, W = img.shape
    inside = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xc = np.clip(x, 0, W - 1)
    yc = np.clip(y, 0, H - 1)
    x0 = np.minimum(np.floor(xc).astype(np.intp), max(W - 2, 0))
    y0 = np.minimum(np.floor(yc).astype(np.intp), max(H - 2, 0))
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = xc - x0
    fy = yc - y0
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return np.where(inside, top * (1 - fy) + bottom * fy, 0.0)


def darkness_map(gray, pitch, gamma=1.0, alpha=None):
    """Darkness in [0, 1] (1 = black), smoothed over about one spiral turn spacing so
    the squiggle follows tones rather than pixel noise. Transparent pixels are 0."""
    darkness = 1.0 - gray.astype(np.float64) / 255.0
    if alpha is not None:
        darkness[alpha == 0] = 0.0
    darkness = np.clip(darkness, 0.0, 1.0) ** gamma
    sigma = max(pitch / 2.0, 0.5)
    return cv2.GaussianBlur(darkness, (0, 0), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REPLICATE)


def spiral_halftone(darkness, pitch=5.0, amplitude=0.9, wavelength=None,
                    samples_per_wave=8, cover=False):
    """Spiral halftone of a darkness map (H, W) with values in [0, 1].

    pitch: distance between spiral turns (px).
    amplitude: largest squiggle half-width, as a fraction of pitch / 2 (1 = touching
        the neighbouring turns in fully black areas).
    wavelength: squiggle wavelength along the line (px), default `pitch / 2`.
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
    cos_t, sin_t = np.cos(theta), np.sin(theta)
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


def resize_to_max(img, max_sz):
    scale = min(max_sz / img.shape[0], max_sz / img.shape[1])
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def to_gray(img):
    """(gray, alpha or None) from an OpenCV image of any channel count."""
    alpha = None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        img = img[:, :, :3]
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, alpha


def spiral_img(document, filename, max_size, pitch, amplitude, wavelength, gamma,
               cover, layer):
    """ The body of the `spiral_img` command (defined in cli.py) """
    import click
    import vpype as vp
    import vpype_cli

    img = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise click.BadParameter(f"cannot read image {filename}")
    gray, alpha = to_gray(img)
    small = resize_to_max(gray, max_size)
    small_alpha = resize_to_max(alpha, max_size) if alpha is not None else None
    scale_to_orig = gray.shape[0] / float(small.shape[0])

    darkness = darkness_map(small, pitch, gamma=gamma, alpha=small_alpha)
    paths = spiral_halftone(darkness, pitch=pitch, amplitude=amplitude,
                            wavelength=wavelength, cover=cover)

    lc = vp.LineCollection()
    for path in paths:
        path = scale_to_orig * path
        lc.append(path[:, 0] + path[:, 1] * 1.j)
    document.add(lc, vpype_cli.single_to_layer_id(layer, document))
    document.extend_page_size((float(img.shape[1]), float(img.shape[0])))
    document.add_to_sources(filename)
    return document
