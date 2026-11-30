"""Optional Numba-compiled streamline tracing.

Used automatically when numba is installed (``pip install vpype-flow-imager[fast]``),
the default grid searcher is selected and ``--no_jit`` is not given. Otherwise the
pure-Python code in vpype_flow_imager.py runs.

The kernels mirror the Python implementation operation by operation, so for the
same seed the output is bit-identical:

* random numbers are still drawn in Python: the tracer returns to its caller
  whenever the original code would call ``np.random`` (field switching), so the
  global NumPy random stream is consumed exactly as before;
* Python's ``x ** 2`` on floats calls the C library's ``pow()``, which on some
  platforms rounds differently from ``x * x`` (what Numba compiles ``** 2`` to).
  The C ``pow`` is therefore passed in as a function pointer and called directly.
  If that cannot be set up, or does not reproduce Python's rounding, the JIT is
  disabled and the Python implementation is used instead.
"""
import ctypes
import ctypes.util
import logging
import math
import sys

import numpy as np

logger = logging.getLogger(__name__)

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_NUMBA = False

NEED_RNG = 1
DONE = 0
SAME_FIELD_LEN = 10  # must match MemorySelector.same_field_len
LOOKBACK = 15        # must match compute_streamline
MAX_PATH = 600       # must match compute_streamline's fallback
EMPTY_LIMIT = 1e199  # squared distances above this are GridSearcher.EMPTY slots


def _load_c_pow():
    """The C pow() that Python's float ** float uses, as a ctypes function."""
    try:
        if sys.platform == "win32":
            lib = ctypes.CDLL("ucrtbase")
        else:
            name = ctypes.util.find_library("m")
            lib = ctypes.CDLL(name) if name else ctypes.CDLL(None)
        c_pow = lib.pow
        c_pow.argtypes = [ctypes.c_double, ctypes.c_double]
        c_pow.restype = ctypes.c_double
    except (OSError, AttributeError):
        return None
    # Make sure it really rounds like Python's ** (it should be the same function)
    rng = np.random.default_rng(12345)
    for v in rng.uniform(-50, 50, 2000).tolist():
        if c_pow(v, 2.0) != v ** 2:
            return None
    return c_pow


C_POW = _load_c_pow() if HAVE_NUMBA else None
AVAILABLE = HAVE_NUMBA and C_POW is not None
if HAVE_NUMBA and C_POW is None:
    logger.info("numba is installed, but the C pow() could not be matched to Python's; "
                "using the pure-Python tracer")


if AVAILABLE:

    @njit(cache=True)
    def _round_clamp(v, size):
        i = np.rint(v)  # round half to even, like Python's round()
        if i < 0:
            return 0
        if i >= size:
            return size - 1
        return int(i)

    @njit(cache=True)
    def _grid_nearest_d2(gx, gy, max_count, cell, outside, n_outside, qx, qy, r):
        """Squared distance to the nearest grid point (exact within r), as
        GridSearcher.get_nearest computes it."""
        ny, nx = gx.shape[0], gx.shape[1]
        best = np.inf
        cx0 = max(math.floor((qx - r) / cell), 0)
        cx1 = min(math.floor((qx + r) / cell), nx - 1) + 1
        cy0 = max(math.floor((qy - r) / cell), 0)
        cy1 = min(math.floor((qy + r) / cell), ny - 1) + 1
        if cx0 < cx1 and cy0 < cy1 and max_count > 0:
            for cy in range(cy0, cy1):
                for cx in range(cx0, cx1):
                    for k in range(max_count):
                        dx = gx[cy, cx, k] - qx
                        dy = gy[cy, cx, k] - qy
                        d2 = dx * dx + dy * dy
                        if d2 < best:
                            best = d2
            if best >= EMPTY_LIMIT:
                best = np.inf
        for j in range(n_outside):
            dx = outside[j, 0] - qx
            dy = outside[j, 1] - qy
            d2 = dx * dx + dy * dy
            if d2 < best:
                best = d2
        return best

    @njit(cache=True)
    def _grid_add_points(gx, gy, counts, meta, cell, pts, start):
        """Add pts[start:] to the grid. Stops at the first point whose cell is
        full or that lies outside the grid and returns its index (len(pts) when
        all were added). meta[0] is the max points per cell."""
        ny, nx, cap = gx.shape
        for i in range(start, pts.shape[0]):
            x = pts[i, 0]
            y = pts[i, 1]
            cx = math.floor(x / cell)
            cy = math.floor(y / cell)
            if not (0 <= cx < nx and 0 <= cy < ny):
                return i
            ci = cy * nx + cx
            k = counts[ci]
            if k == cap:
                return i
            gx[cy, cx, k] = x
            gy[cy, cx, k] = y
            k += 1
            counts[ci] = k
            if k > meta[0]:
                meta[0] = k
        return pts.shape[0]

    @njit(cache=True)
    def _field_at(fields, fi, x, y):
        H, W = fields.shape[1], fields.shape[2]
        yi = _round_clamp(y, H)
        xi = _round_clamp(x, W)
        return fields[fi, yi, xi, 0], fields[fi, yi, xi, 1]

    @njit(cache=True)
    def _dsep_at(dsep, x, y):
        return dsep[_round_clamp(y, dsep.shape[0]), _round_clamp(x, dsep.shape[1])]

    @njit(cache=True)
    def _trace(fields, dsep, test_frequency, min_length, max_length,
               gx, gy, max_count, cell, outside, n_outside,
               fstate, istate, seed, buf, selfbuf, powf):
        """Continue tracing one streamline (both directions) from the state in
        fstate = [x, y, line_length, cur_len] and
        istate = [sign, n_points, n_self, field_idx, n_forward].
        Returns NEED_RNG when the field selector has to draw a random number
        (the caller updates cur_len / field_idx and calls again), DONE at the end."""
        H, W = dsep.shape
        while True:
            sign = istate[0]
            d = 0 if sign == 1 else 1
            n = istate[1]
            line_length = fstate[2]

            # MemorySelector.select_field
            if (line_length - fstate[3]) > SAME_FIELD_LEN:
                return NEED_RNG
            fi = istate[3]

            x = fstate[0]
            y = fstate[1]
            h = _dsep_at(dsep, x, y) / test_frequency
            # runge_kutta_xy
            k1x, k1y = _field_at(fields, fi, x, y)
            k2x, k2y = _field_at(fields, fi, x + (h / 2) * k1x, y + (h / 2) * k1y)
            k3x, k3y = _field_at(fields, fi, x + (h / 2) * k2x, y + (h / 2) * k2y)
            k4x, k4y = _field_at(fields, fi, x + h * k3x, y + h * k3y)
            rk_x = (1 / 6) * (k1x + 2 * k2x + 2 * k3x + k4x)
            rk_y = (1 / 6) * (k1y + 2 * k2y + 2 * k3y + k4y)
            new_x = x + h * (rk_x * sign)
            new_y = y + h * (rk_y * sign)

            # should_stop
            stop = False
            if not (line_length < min_length):
                rx = np.rint(new_x)
                ry = np.rint(new_y)
                if not (0 <= rx < W and 0 <= ry < H):
                    stop = True
                else:
                    d_sep = _dsep_at(dsep, new_x, new_y)
                    dist = math.sqrt(_grid_nearest_d2(gx, gy, max_count, cell, outside,
                                                      n_outside, new_x, new_y, d_sep))
                    if dist < d_sep:
                        stop = True
                    elif line_length > max_length:
                        stop = True

            # prevent soft looping (exact search over this streamline's points)
            d_sep = _dsep_at(dsep, x, y)
            best = np.inf
            for j in range(istate[2]):
                dx = selfbuf[j, 0] - new_x
                dy = selfbuf[j, 1] - new_y
                d2 = dx * dx + dy * dy
                if d2 < best:
                    best = d2
            if math.sqrt(best) < d_sep:
                stop = True
            if n >= 2 * LOOKBACK:
                m = istate[2]
                selfbuf[m, 0] = buf[d, n - LOOKBACK, 0]
                selfbuf[m, 1] = buf[d, n - LOOKBACK, 1]
                istate[2] = m + 1

            # fallback
            if n >= MAX_PATH:
                stop = True

            if not stop:
                buf[d, n, 0] = new_x
                buf[d, n, 1] = new_y
                istate[1] = n + 1
                # LinePath.append: Python's `** 2` is C pow()
                ax = buf[d, n - 1, 0]
                ay = buf[d, n - 1, 1]
                fstate[2] = line_length + math.sqrt(powf(ax - new_x, 2.0) +
                                                    powf(ay - new_y, 2.0))
                fstate[0] = new_x
                fstate[1] = new_y
            else:
                if sign == 1:
                    # go to the other side from the seed
                    istate[4] = n
                    istate[0] = -1
                    buf[1, 0, 0] = seed[0]
                    buf[1, 0, 1] = seed[1]
                    istate[1] = 1
                    fstate[0] = seed[0]
                    fstate[1] = seed[1]
                    fstate[2] = 0.0
                else:
                    return DONE


class JitTracer:
    """Runs `_trace` for one streamline at a time, handing random draws back to
    the Python field selector."""

    def __init__(self, fields, d_sep_img, test_frequency, min_length, max_length, grid):
        self.fields = np.ascontiguousarray(np.stack([f.field for f in fields]),
                                           dtype=np.float64)
        self.dsep = np.ascontiguousarray(d_sep_img, dtype=np.float64)
        self.test_frequency = float(test_frequency)
        self.min_length = float(min_length)
        self.max_length = float(max_length)
        self.grid = grid
        self.fstate = np.zeros(4)
        self.istate = np.zeros(5, dtype=np.int64)
        self.seed = np.zeros(2)
        self.buf = np.zeros((2, MAX_PATH + 1, 2))
        self.selfbuf = np.zeros((2 * MAX_PATH + 2, 2))

    def trace(self, seed_pos, selector):
        sx, sy = float(seed_pos[0]), float(seed_pos[1])
        fstate, istate, buf = self.fstate, self.istate, self.buf
        fstate[0] = sx
        fstate[1] = sy
        fstate[2] = 0.0
        fstate[3] = selector.cur_len
        istate[0] = 1
        istate[1] = 1
        istate[2] = 1
        istate[3] = selector.idx
        istate[4] = 0
        self.seed[0] = sx
        self.seed[1] = sy
        buf[0, 0, 0] = sx
        buf[0, 0, 1] = sy
        self.selfbuf[0, 0] = -20.0  # the self-searcher's initial sentinel
        self.selfbuf[0, 1] = -20.0
        g = self.grid
        while True:
            status = _trace(self.fields, self.dsep, self.test_frequency,
                            self.min_length, self.max_length,
                            g.xs, g.ys, g.max_count, g.cell, g.outside_arr, len(g.outside),
                            fstate, istate, self.seed, buf, self.selfbuf, C_POW)
            if status == DONE:
                break
            selector.select_field(float(fstate[2]), int(istate[0]))
            fstate[3] = selector.cur_len
            istate[3] = selector.idx
        n_forward = int(istate[4])
        n_backward = int(istate[1])
        return np.concatenate((buf[1, :n_backward][::-1], buf[0, 1:n_forward]))


def make_grid_kernels():
    """(nearest_d2, add_points) kernels for GridSearcher, or None without numba."""
    if not AVAILABLE:
        return None
    return _grid_nearest_d2, _grid_add_points


if AVAILABLE:

    @njit(cache=True)
    def _next_seed(stack, top, dsep, gx, gy, max_count, cell, outside, n_outside):
        """Pop seeds off stack[:top] until one is inside the image and not
        within d_sep of an existing line (the seed loop of draw_fields_uniform).
        Returns its index (the new stack size), or -1 when the stack runs out."""
        H, W = dsep.shape
        while top > 0:
            top -= 1
            x = stack[top, 0]
            y = stack[top, 1]
            rx = np.rint(x)
            ry = np.rint(y)
            if not (0 <= rx < W and 0 <= ry < H):
                continue
            d_sep = _dsep_at(dsep, x, y)
            dist = math.sqrt(_grid_nearest_d2(gx, gy, max_count, cell, outside,
                                              n_outside, x, y, d_sep))
            if dist < d_sep:
                continue
            return top
        return -1

    @njit(cache=True)
    def _norm_2vec(dx, dy, powf):
        # norm_2vec: NumPy float64 scalar `** 2` is C pow()
        return math.sqrt(powf(dx, 2.0) + powf(dy, 2.0))

    @njit(cache=True)
    def _gen_seeds(path, dsep, n_seedpoints, mask, out, powf):
        """generate_seedpoints(path, ...) written into out; returns the count."""
        n = path.shape[0]
        margin = 1.1
        eps = 1e-10
        # set(np.round(np.linspace(0, n - 1, n_seedpoints)))
        mask[:n] = False
        if n_seedpoints == 1:
            mask[0] = True
        elif n_seedpoints > 1:
            step = (n - 1) / (n_seedpoints - 1)
            for i in range(n_seedpoints - 1):
                mask[int(np.rint(float(i) * step))] = True
            mask[n - 1] = True

        cx = path[0, 0]
        cy = path[0, 1]
        dx = path[1, 0] - cx
        dy = path[1, 1] - cy
        nrm = _norm_2vec(dx, dy, powf)
        if eps > nrm:
            nrm = eps
        dx /= nrm
        dy /= nrm
        nx_ = dy
        ny_ = -dx
        md = margin * _dsep_at(dsep, cx, cy)
        out[0, 0] = cx + md * nx_
        out[0, 1] = cy + md * ny_
        out[1, 0] = cx - md * nx_
        out[1, 1] = cy - md * ny_
        out[2, 0] = cx - md * dx
        out[2, 1] = cy - md * dy
        out[3, 0] = cx - md * dx + md * nx_
        out[3, 1] = cy - md * dy + md * ny_
        out[4, 0] = cx - md * dx - md * nx_
        out[4, 1] = cy - md * dy - md * ny_
        k = 5
        for i in range(1, n):
            if not mask[i]:
                continue
            lx = cx
            ly = cy
            cx = path[i, 0]
            cy = path[i, 1]
            dx = cx - lx
            dy = cy - ly
            nrm = _norm_2vec(dx, dy, powf)
            if eps > nrm:
                nrm = eps
            dx /= nrm
            dy /= nrm
            nx_ = dy
            ny_ = -dx
            md = margin * _dsep_at(dsep, cx, cy)
            out[k, 0] = cx + md * nx_
            out[k, 1] = cy + md * ny_
            out[k + 1, 0] = cx - md * nx_
            out[k + 1, 1] = cy - md * ny_
            k += 2
        md = margin * _dsep_at(dsep, cx, cy)
        out[k, 0] = cx + md * dx
        out[k, 1] = cy + md * dy
        out[k + 1, 0] = cx + md * dx + md * nx_
        out[k + 1, 1] = cy + md * dy + md * ny_
        out[k + 2, 0] = cx + md * dx - md * nx_
        out[k + 2, 1] = cy + md * dy - md * ny_
        return k + 3

    @njit(cache=True)
    def _push_seeds(stack, top, seeds, order):
        for j in range(order.shape[0]):
            stack[top + j, 0] = seeds[order[j], 0]
            stack[top + j, 1] = seeds[order[j], 1]
        return top + order.shape[0]


class JitSeeder:
    """The seed queue of draw_fields_uniform (a LIFO stack) with compiled seed
    generation and filtering. The shuffle still uses np.random in Python."""

    def __init__(self, dsep, grid, n_seedpoints):
        self.dsep = np.ascontiguousarray(dsep, dtype=np.float64)
        self.grid = grid
        self.n_seedpoints = int(n_seedpoints)
        self.stack = np.zeros((4096, 2))
        self.top = 0
        self.mask = np.zeros(2 * MAX_PATH + 2, dtype=np.bool_)
        self.seeds = np.zeros((2 * max(self.n_seedpoints, 1) + 8, 2))

    def push(self, pos):
        self._reserve(1)
        self.stack[self.top] = pos
        self.top += 1

    def _reserve(self, n):
        if self.top + n > len(self.stack):
            grown = np.zeros((max(2 * len(self.stack), self.top + n), 2))
            grown[:self.top] = self.stack[:self.top]
            self.stack = grown

    def pop_valid(self):
        """The next usable seed as an (x, y) array, or None when there are none."""
        g = self.grid
        i = _next_seed(self.stack, self.top, self.dsep, g.xs, g.ys, g.max_count,
                       g.cell, g.outside_arr, len(g.outside))
        if i < 0:
            self.top = 0
            return None
        self.top = i
        return self.stack[i].copy()

    def add_path_seeds(self, path):
        if len(path) > len(self.mask):
            self.mask = np.zeros(len(path), dtype=np.bool_)
        k = _gen_seeds(path, self.dsep, self.n_seedpoints, self.mask, self.seeds, C_POW)
        order = np.arange(k)
        np.random.shuffle(order)
        self._reserve(k)
        self.top = _push_seeds(self.stack, self.top, self.seeds, order)
