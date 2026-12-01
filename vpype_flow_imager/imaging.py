"""Image helpers shared by the drawing commands.

`SourceImage` does what every command except `flow_img` (which has its own
pipeline) needs around its drawing: load the image, resize it to `--max_size`,
compute a darkness map, and add the resulting paths to the vpype document in the
input image's coordinates.
"""
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Classic halftone screen angles (degrees) for C, M, Y, K
CMYK_ANGLES = (15.0, 75.0, 0.0, 45.0)
# Layer colours for the C, M, Y, K inks
CMYK_COLORS = ("cyan", "magenta", "yellow", "black")


def style_layer(document, layer_id, pen=None, color=None):
    """Record the pen width and colour of a layer as vpype layer properties
    (vp_pen_width, vp_color): `write` uses them for the SVG strokes and
    `pen_preview` to render with real pens. None leaves a property as it is."""
    import vpype as vp

    lc = document.layers.get(layer_id)
    if lc is None:
        return
    if pen is not None:
        lc.set_property(vp.METADATA_FIELD_PEN_WIDTH, float(pen))
    if color is not None:
        lc.set_property(vp.METADATA_FIELD_COLOR, vp.Color(color))


def to_gray(img):
    """(gray, alpha or None) from an OpenCV image of any channel count."""
    alpha = None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        img = img[:, :, :3]
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, alpha


def resize_to_max(img, max_sz):
    scale = min(max_sz / img.shape[0], max_sz / img.shape[1])
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def darkness_map(gray, pitch, gamma=1.0, alpha=None):
    """Darkness in [0, 1] (1 = black), smoothed over about half of `pitch` so that
    the drawing follows tones rather than pixel noise. Transparent pixels are 0."""
    darkness = 1.0 - gray.astype(np.float64) / 255.0
    if alpha is not None:
        darkness[alpha == 0] = 0.0
    darkness = np.clip(darkness, 0.0, 1.0) ** gamma
    sigma = max(pitch / 2.0, 0.5)
    return cv2.GaussianBlur(darkness, (0, 0), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REPLICATE)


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


def split_cmyk(img):
    """The C, M, Y, K inks of a BGR(A) image, as four (H, W, 1) uint8 intensity
    images (255: no ink)."""
    from PIL import Image

    post_gamma = 1

    if img.shape[2] == 4:  # rgba
        img = img[:, :, :3]
    rgb = img[:, :, ::-1]
    p_rgb = Image.fromarray(rgb)
    cmyk = np.array(p_rgb.convert("CMYK")).astype(np.float64) / 255
    cmyk = cmyk ** post_gamma
    # this conversion does not use the black at all (icc profiles and stuff...)
    # so lets compute the black channel ourselves
    black_percentage = 1

    black = np.amin(cmyk[:, :, 0:3], axis=2, keepdims=True)
    black_mask = black == 1
    non_black_mask = np.logical_not(black_mask)
    cmyk[non_black_mask[..., 0], :] = ((cmyk[non_black_mask[..., 0], :] -
                                        black_percentage * black[non_black_mask, np.newaxis]))
    cmyk[non_black_mask[..., 0], :] /= (1 - black_percentage * black[non_black_mask, np.newaxis])

    cmyk[black_mask[..., 0]] = 0
    cmyk[:, :, 3] = black_percentage * black[:, :, 0]

    cmyk = 255 * (1 - cmyk)  # invert to get back intensity
    cmyk = np.clip(cmyk, 0, 255).astype(np.uint8)

    return np.split(cmyk, 4, axis=2)


class SourceImage:
    """An input image, prepared for drawing at `max_size`.

    The drawing is computed in the coordinates of the image resized to max_size and
    output at the input image's size in pixels (vpype units: 1 px = 1/96 in), or at
    `width` when given. `pen`, the pen width at that output size, lets the commands
    default their spacing to a number of pen widths (see `spacing`).
    """

    def __init__(self, filename, max_size, width=None, pen=None):
        import click

        self.filename = filename
        self.img = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
        if self.img is None:
            raise click.BadParameter(f"cannot read image {filename}")
        if width is not None and width <= 0:
            raise click.BadParameter("--width must be positive")
        if pen is not None and pen <= 0:
            raise click.BadParameter("--pen must be positive")
        self.max_size = max_size
        self.pen = pen
        self.gray, alpha = to_gray(self.img)
        self.alpha = resize_to_max(alpha, max_size) if alpha is not None else None
        small_h, small_w = resize_to_max(self.gray, max_size).shape[:2]
        H, W = self.gray.shape[:2]
        if width is None:
            # from the resized image's coordinates back to the input image's
            self.scale = H / float(small_h)
            self.out_size = (float(W), float(H))
        else:
            self.scale = width / float(small_w)
            self.out_size = (float(width), float(width) * H / W)

    def pen_px(self):
        """The pen width in resized-image pixels (None without a pen)."""
        return None if self.pen is None else self.pen / self.scale

    def spacing(self, value, pen_widths, default, name="pitch", warn_below=2.0):
        """A spacing option in resized-image pixels: `value` when given, else
        `pen_widths` pen widths when a pen is given, else `default`. Warns when a
        given value puts lines closer than `warn_below` pen widths."""
        pen_px = self.pen_px()
        if value is not None:
            if pen_px is not None and warn_below and value < warn_below * pen_px:
                logger.warning(
                    f"--{name} {value:g} is {value / pen_px:.2g} pen widths: lines this "
                    f"close merge, so the plot will be much darker than the preview")
            return value
        if pen_px is not None:
            return pen_widths * pen_px
        return default

    def channels(self, cmyk=False):
        """The full-size intensity images to draw: the gray image, or the C, M, Y
        and K inks."""
        if not cmyk:
            return [self.gray]
        import click

        if self.img.ndim != 3 or self.img.shape[2] < 3:
            raise click.BadParameter("--cmyk needs a colour image")
        return [ch[:, :, 0] for ch in split_cmyk(self.img.copy())]

    def darkness(self, pitch, gamma=1.0, channel=None, invert=False):
        """darkness_map() of a channel (default: the gray image) resized to
        max_size; invert swaps dark and bright."""
        small = resize_to_max(self.gray if channel is None else channel, self.max_size)
        if invert:
            small = 255 - small
        return darkness_map(small, pitch, gamma=gamma, alpha=self.alpha)

    def add_paths(self, document, paths, layer_id, color=None):
        """Add (N, 2) paths in resized-image coordinates to a document layer, and
        record the pen (if given) and `color` on the layer."""
        import vpype as vp

        lc = vp.LineCollection()
        for path in paths:
            if len(path) < 2:
                continue
            path = self.scale * path
            lc.append(path[:, 0] + path[:, 1] * 1.j)
        document.add(lc, layer_id)
        style_layer(document, layer_id, pen=self.pen, color=color)

    def finish(self, document):
        """Set the page size and record the source; returns the document."""
        document.extend_page_size(self.out_size)
        document.add_to_sources(self.filename)
        return document
