"""Pen preview: render a vpype document to an image with real pen widths.

The drawing commands' example images use hairlines, but a real pen covers more
paper, so a plot is darker than such a preview. This renders every line with the
width of the pen that will draw it, so the darkness can be judged before plotting:

* the pen width of a layer is its `vp_pen_width` property (set by the drawing
  commands' --pen, or vpype's `penwidth`), else the given default;
* the colour is its `vp_color` property (e.g. from --cmyk or `pens cmyk`), else black;
* overlapping inks multiply, like ink on paper.

Lines are drawn at a higher resolution and averaged down, so that a pen of, say,
2.4 pixels covers 2.4 pixels on average rather than 2 or 3. OpenCV's anti-aliased
lines come out wider than the thickness asked for (see `_drawn_width`), which the
choice of resolution and thickness compensates.
"""
import math

import cv2
import numpy as np

PX_PER_MM = 96 / 25.4  # vpype units (CSS px) per mm
DEFAULT_PEN = 0.3 * PX_PER_MM
# the largest supersampled canvas, in pixels (one uint8 channel per layer)
MAX_CANVAS = 100_000_000


def _drawn_width(t):
    """Width OpenCV's anti-aliased polylines actually cover for thickness t: odd
    thicknesses are rounded up to even, and the soft edges add ~1.45 px (measured
    with OpenCV 5.1; tests/test_preview.py checks the resulting coverage)."""
    return 1.36 if t <= 1 else 2 * math.ceil(t / 2) + 1.45


def _supersampling(thick, W, H, max_ss=16):
    """(factor, thickness to ask OpenCV for) that draw a pen `thick` image pixels
    wide most accurately, within the canvas budget."""
    best = None
    for ss in range(1, max_ss + 1):
        if ss > 1 and (W * ss) * (H * ss) > MAX_CANVAS:
            break
        want = thick * ss
        t = 1 if want < 2.4 else max(2, 2 * int(round((want - 1.45) / 2)))
        err = abs(_drawn_width(t) - want) / want
        if best is None or err < best[0] - 1e-3:
            best = (err, ss, t)
    return best[1], best[2]


def _frame(document):
    """(x0, y0, width, height) of the area to render, in vpype units: the page, or
    the drawing's bounds when there is no page size."""
    if document.page_size is not None:
        w, h = document.page_size
        return 0.0, 0.0, float(w), float(h)
    bounds = document.bounds()
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    pad = DEFAULT_PEN
    return x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad


def layer_style(lc, default_pen):
    """(pen width in vpype units, (r, g, b) in [0, 1]) of a layer."""
    import vpype as vp

    pen = lc.property(vp.METADATA_FIELD_PEN_WIDTH)
    pen = float(pen) if pen else float(default_pen)
    color = lc.property(vp.METADATA_FIELD_COLOR)
    rgb = tuple(vp.Color(color).as_floats()[:3]) if color is not None else (0.0, 0.0, 0.0)
    return pen, rgb


def render(document, dpi=200, pen=None):
    """The document as an (H, W, 3) uint8 RGB image at `dpi`, each layer drawn with
    its pen width and colour. Returns (image, info) with info a list of
    (layer id, pen width, rgb, ink coverage) per layer."""
    frame = _frame(document)
    if frame is None:
        raise ValueError("the document is empty")
    x0, y0, w, h = frame
    scale = dpi / 96.0  # image pixels per vpype unit
    W, H = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    default_pen = DEFAULT_PEN if pen is None else pen

    out = np.ones((H, W, 3))
    info = []
    for lid in sorted(document.layers):
        lc = document.layers[lid]
        pen_w, rgb = layer_style(lc, default_pen)
        thick = pen_w * scale  # pen width in image pixels
        ss, t = _supersampling(thick, W, H)
        mask = np.zeros((H * ss, W * ss), np.uint8)
        k = scale * ss * 16  # cv2 fixed point: 4 fractional bits
        lines = [np.round(np.stack(((line.real - x0) * k, (line.imag - y0) * k), axis=1))
                 .astype(np.int32).reshape(-1, 1, 2) for line in lc]
        if lines:
            cv2.polylines(mask, lines, False, 255, t, cv2.LINE_AA, shift=4)
        if ss > 1:
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA)
        coverage = mask.astype(np.float64) / 255.0
        # ink multiplies: where the pen covers, the colour filters the light
        out *= 1.0 - coverage[:, :, None] * (1.0 - np.array(rgb))
        info.append((lid, pen_w, rgb, float(coverage.mean())))
    return np.clip(np.round(out * 255), 0, 255).astype(np.uint8), info


def pen_preview(document, output, pen, dpi):
    """ The body of the `pen_preview` command (defined in cli.py) """
    import logging

    import click

    if dpi <= 0:
        raise click.BadParameter("--dpi must be positive")
    if pen is not None and pen <= 0:
        raise click.BadParameter("--pen must be positive")
    try:
        img, info = render(document, dpi=dpi, pen=pen)
    except ValueError as e:
        raise click.UsageError(f"pen_preview: {e}")
    if not cv2.imwrite(output, cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
        raise click.BadParameter(f"cannot write {output}")
    log = logging.getLogger(__name__)
    log.info(f"pen_preview: {img.shape[1]} x {img.shape[0]} px at {dpi} dpi -> {output}")
    for lid, pen_w, rgb, cov in info:
        log.info(f"  layer {lid}: pen {pen_w / PX_PER_MM:.2f} mm, ink covers "
                 f"{100 * cov:.0f}% of the page")
    return document
