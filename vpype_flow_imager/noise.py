"""Vectorised 2D OpenSimplex noise.

A NumPy port of the 2D noise from the `opensimplex` package (0.4.x, MIT license,
https://github.com/lmas/opensimplex), which evaluates one point per Python call.
The arithmetic is kept in the same order as the original, so for the same seed the
result is bit-identical to `OpenSimplex(seed).noise2(x, y)`, just ~100x faster on
whole images.
"""
from ctypes import c_int64

import numpy as np

STRETCH_CONSTANT2 = -0.211324865405187
SQUISH_CONSTANT2 = 0.366025403784439
NORM_CONSTANT2 = 47

GRADIENTS2 = np.array([
    5, 2, 2, 5,
    -5, 2, -2, 5,
    5, -2, 2, -5,
    -5, -2, -2, -5,
], dtype=np.int64)


def _overflow(x):
    return c_int64(x).value


def make_perm(seed):
    """Permutation table, identical to opensimplex's `_init(seed)[0]`."""
    perm = np.zeros(256, dtype=np.int64)
    source = np.arange(256)
    seed = int(seed)
    for _ in range(3):
        seed = _overflow(seed * 6364136223846793005 + 1442695040888963407)
    for i in range(255, -1, -1):
        seed = _overflow(seed * 6364136223846793005 + 1442695040888963407)
        r = int((seed + 31) % (i + 1))
        if r < 0:
            r += i + 1
        perm[i] = source[r]
        source[r] = source[i]
    return perm


def _extrapolate2(perm, xsb, ysb, dx, dy):
    index = perm[(perm[xsb & 0xFF] + ysb) & 0xFF] & 0x0E
    return GRADIENTS2[index] * dx + GRADIENTS2[index + 1] * dy


def _contribution(perm, xsb, ysb, dx, dy):
    attn = 2 - dx * dx - dy * dy
    positive = attn > 0
    attn = attn * attn
    return np.where(positive, attn * attn * _extrapolate2(perm, xsb, ysb, dx, dy), 0.0)


def noise2(perm, x, y):
    """Evaluate 2D OpenSimplex noise at broadcastable float arrays `x`, `y`."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64),
                               np.asarray(y, dtype=np.float64))
    stretch_offset = (x + y) * STRETCH_CONSTANT2
    xs = x + stretch_offset
    ys = y + stretch_offset

    xsb_f = np.floor(xs)
    ysb_f = np.floor(ys)
    xsb = xsb_f.astype(np.int64)
    ysb = ysb_f.astype(np.int64)

    squish_offset = (xsb_f + ysb_f) * SQUISH_CONSTANT2
    xb = xsb_f + squish_offset
    yb = ysb_f + squish_offset

    xins = xs - xsb_f
    yins = ys - ysb_f
    in_sum = xins + yins

    dx0 = x - xb
    dy0 = y - yb

    # Contribution (1,0)
    dx1 = dx0 - 1 - SQUISH_CONSTANT2
    dy1 = dy0 - 0 - SQUISH_CONSTANT2
    value = 0 + _contribution(perm, xsb + 1, ysb + 0, dx1, dy1)

    # Contribution (0,1)
    dx2 = dx0 - 0 - SQUISH_CONSTANT2
    dy2 = dy0 - 1 - SQUISH_CONSTANT2
    value = value + _contribution(perm, xsb + 0, ysb + 1, dx2, dy2)

    lower = in_sum <= 1  # inside the triangle at (0,0), else the one at (1,1)
    x_gt_y = xins > yins

    # Lower triangle: extra vertex
    zins_lo = 1 - in_sum
    lo_near00 = (zins_lo > xins) | (zins_lo > yins)
    lo_xsv = np.where(lo_near00, np.where(x_gt_y, xsb + 1, xsb - 1), xsb + 1)
    lo_ysv = np.where(lo_near00, np.where(x_gt_y, ysb - 1, ysb + 1), ysb + 1)
    lo_dx = np.where(lo_near00, np.where(x_gt_y, dx0 - 1, dx0 + 1),
                     dx0 - 1 - 2 * SQUISH_CONSTANT2)
    lo_dy = np.where(lo_near00, np.where(x_gt_y, dy0 + 1, dy0 - 1),
                     dy0 - 1 - 2 * SQUISH_CONSTANT2)

    # Upper triangle: extra vertex
    zins_hi = 2 - in_sum
    hi_near00 = (zins_hi < xins) | (zins_hi < yins)
    hi_xsv = np.where(hi_near00, np.where(x_gt_y, xsb + 2, xsb + 0), xsb)
    hi_ysv = np.where(hi_near00, np.where(x_gt_y, ysb + 0, ysb + 2), ysb)
    hi_dx = np.where(hi_near00, np.where(x_gt_y, dx0 - 2 - 2 * SQUISH_CONSTANT2,
                                         dx0 + 0 - 2 * SQUISH_CONSTANT2), dx0)
    hi_dy = np.where(hi_near00, np.where(x_gt_y, dy0 + 0 - 2 * SQUISH_CONSTANT2,
                                         dy0 - 2 - 2 * SQUISH_CONSTANT2), dy0)

    xsv_ext = np.where(lower, lo_xsv, hi_xsv)
    ysv_ext = np.where(lower, lo_ysv, hi_ysv)
    dx_ext = np.where(lower, lo_dx, hi_dx)
    dy_ext = np.where(lower, lo_dy, hi_dy)

    # Base vertex: (0,0) in the lower triangle, (1,1) in the upper one
    xsb0 = np.where(lower, xsb, xsb + 1)
    ysb0 = np.where(lower, ysb, ysb + 1)
    dx0 = np.where(lower, dx0, dx0 - 1 - 2 * SQUISH_CONSTANT2)
    dy0 = np.where(lower, dy0, dy0 - 1 - 2 * SQUISH_CONSTANT2)

    value = value + _contribution(perm, xsb0, ysb0, dx0, dy0)
    value = value + _contribution(perm, xsv_ext, ysv_ext, dx_ext, dy_ext)
    return value / NORM_CONSTANT2


def noise2_grid(seed, H, W, mult, use_jit=None):
    """Noise sampled at (mult * x, mult * y) for x < W, y < H, shape (H, W).
    Uses the numba kernel when available (bit-identical), unless use_jit=False."""
    perm = make_perm(seed)
    xs = mult * np.arange(W)
    ys = mult * np.arange(H)
    if use_jit is None:
        use_jit = HAVE_NUMBA
    if use_jit:
        out = np.empty((H, W), dtype=np.float64)
        _noise2_grid_jit(perm, np.ascontiguousarray(xs, dtype=np.float64),
                         np.ascontiguousarray(ys, dtype=np.float64), out)
        return out
    return noise2(perm, xs[np.newaxis, :], ys[:, np.newaxis])


try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_NUMBA = False


if HAVE_NUMBA:

    @njit(cache=True, inline="always")
    def _contribution_s(perm, xsb, ysb, dx, dy):
        attn = 2 - dx * dx - dy * dy
        if not attn > 0:
            return 0.0
        attn = attn * attn
        index = perm[(perm[xsb & 0xFF] + ysb) & 0xFF] & 0x0E
        ext = GRADIENTS2[index] * dx + GRADIENTS2[index + 1] * dy
        return attn * attn * ext

    @njit(cache=True)
    def _noise2_grid_jit(perm, xs_in, ys_in, out):
        """noise2() per pixel, with the same operations in the same order."""
        S = SQUISH_CONSTANT2
        for r in range(ys_in.shape[0]):
            y = ys_in[r]
            for c in range(xs_in.shape[0]):
                x = xs_in[c]
                stretch_offset = (x + y) * STRETCH_CONSTANT2
                xs = x + stretch_offset
                ys = y + stretch_offset
                xsb_f = np.floor(xs)
                ysb_f = np.floor(ys)
                xsb = np.int64(xsb_f)
                ysb = np.int64(ysb_f)
                squish_offset = (xsb_f + ysb_f) * S
                xb = xsb_f + squish_offset
                yb = ysb_f + squish_offset
                xins = xs - xsb_f
                yins = ys - ysb_f
                in_sum = xins + yins
                dx0 = x - xb
                dy0 = y - yb

                value = 0 + _contribution_s(perm, xsb + 1, ysb + 0,
                                            dx0 - 1 - S, dy0 - 0 - S)
                value = value + _contribution_s(perm, xsb + 0, ysb + 1,
                                                dx0 - 0 - S, dy0 - 1 - S)
                x_gt_y = xins > yins
                if in_sum <= 1:
                    zins = 1 - in_sum
                    if (zins > xins) or (zins > yins):
                        if x_gt_y:
                            xsv, ysv, dxe, dye = xsb + 1, ysb - 1, dx0 - 1, dy0 + 1
                        else:
                            xsv, ysv, dxe, dye = xsb - 1, ysb + 1, dx0 + 1, dy0 - 1
                    else:
                        xsv, ysv = xsb + 1, ysb + 1
                        dxe = dx0 - 1 - 2 * S
                        dye = dy0 - 1 - 2 * S
                    xb0, yb0, dxb, dyb = xsb, ysb, dx0, dy0
                else:
                    zins = 2 - in_sum
                    if (zins < xins) or (zins < yins):
                        if x_gt_y:
                            xsv, ysv = xsb + 2, ysb + 0
                            dxe = dx0 - 2 - 2 * S
                            dye = dy0 + 0 - 2 * S
                        else:
                            xsv, ysv = xsb + 0, ysb + 2
                            dxe = dx0 + 0 - 2 * S
                            dye = dy0 - 2 - 2 * S
                    else:
                        xsv, ysv, dxe, dye = xsb, ysb, dx0, dy0
                    xb0, yb0 = xsb + 1, ysb + 1
                    dxb = dx0 - 1 - 2 * S
                    dyb = dy0 - 1 - 2 * S
                value = value + _contribution_s(perm, xb0, yb0, dxb, dyb)
                value = value + _contribution_s(perm, xsv, ysv, dxe, dye)
                out[r, c] = value / NORM_CONSTANT2
