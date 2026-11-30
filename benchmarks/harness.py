"""Shared benchmark / regression harness for vpype-flow-imager.

Runs the same pipeline as the `flow_img` command (seeding, CMYK split, per-layer
`draw_image`) without going through vpype, so stages can be timed and the raw
numpy paths can be compared against stored references.
"""
import contextlib
import os
import sys
import time

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import tqdm  # noqa: E402
import vpype_flow_imager.vpype_flow_imager as fi  # noqa: E402
from vpype_flow_imager.kdtree import KDTSearcher  # noqa: E402

DEFAULT_IMAGE = os.path.join(REPO_ROOT, "examples", "coffee.jpg")

# Options mirror the CLI defaults; each config overrides a few of them.
BASE_OPTIONS = dict(
    noise_coeff=0.001, n_fields=1, min_sep=0.8, max_sep=10,
    min_length=0, max_length=40, search_ef=50, test_frequency=2,
    field_type=None, transparent_val=127, transparent_mask=False,
    edge_field_multiplier=None, dark_field_multiplier=None,
    cmyk=False, rotate=0, flow_seed=None,
)

CONFIGS = {
    "noise": {},
    "curl": {"field_type": "curl_noise"},
    "edge_dark": {"edge_field_multiplier": 1.0, "dark_field_multiplier": 1.0},
    "cmyk": {"cmyk": True},
    "multi_field": {"n_fields": 3},
}

# Functions whose cumulative run time is reported per stage.
TIMED_STAGES = [
    "gen_flow_field", "gen_curl_flow_field", "gen_edge_flow_field",
    "gen_darkness_curl_flow_field", "draw_fields_uniform", "mask_paths",
]


class BruteForceSearcher:
    """Exact nearest-neighbour search by brute force. Slow, but the ground truth:
    the reference outputs are generated with it so that any later *exact*
    searcher must reproduce them bit-for-bit (up to float tolerance)."""

    def __init__(self, points, max_elements=1024, search_ef=None):
        self.pts = np.empty((max(int(max_elements or 1024), 16), 2), dtype=np.float64)
        self.n = 0
        for p in points:
            self.add_point(p)

    def add_point(self, point):
        if self.n == len(self.pts):
            self.pts = np.concatenate([self.pts, np.empty_like(self.pts)])
        self.pts[self.n] = np.asarray(point, dtype=np.float64).reshape(2)
        self.n += 1

    def get_nearest(self, query, max_dist=None):  # the hint is ignored: always exact
        q = np.asarray(query, dtype=np.float64).reshape(2)
        d2 = np.sum((self.pts[:self.n] - q) ** 2, axis=1)
        i = int(np.argmin(d2))
        return float(np.sqrt(d2[i])), self.pts[i].copy()


SEARCHERS = {
    "brute": BruteForceSearcher,
    "kdt": KDTSearcher,
    "hnsw": getattr(fi, "HNSWSearcher", None),
}
# Searchers added by later optimisation steps are picked up automatically.
for _name, _attr in [("grid", "GridSearcher")]:
    if hasattr(fi, _attr):
        SEARCHERS[_name] = getattr(fi, _attr)


@contextlib.contextmanager
def stage_timer():
    """Wrap module-level stage functions so their cumulative time is recorded."""
    times = {}
    originals = {}
    for name in TIMED_STAGES:
        fn = getattr(fi, name, None)
        if fn is None:
            continue
        originals[name] = fn

        def wrapped(*args, _fn=fn, _name=name, **kwargs):
            t0 = time.perf_counter()
            try:
                return _fn(*args, **kwargs)
            finally:
                times[_name] = times.get(_name, 0.0) + time.perf_counter() - t0

        setattr(fi, name, wrapped)
    orig_tqdm = tqdm.tqdm
    def quiet_tqdm(*args, **kwargs):
        kwargs["disable"] = True
        return orig_tqdm(*args, **kwargs)
    tqdm.tqdm = quiet_tqdm
    try:
        yield times
    finally:
        for name, fn in originals.items():
            setattr(fi, name, fn)
        tqdm.tqdm = orig_tqdm


def run_pipeline(config="noise", image=DEFAULT_IMAGE, max_size=800, seed=42,
                 searcher="brute", jit=None, jobs=1, **overrides):
    """Run the flow_img pipeline. `jit` is passed to draw_image as use_jit
    (None: use the numba tracer when possible); `jobs` to draw_layers (None: auto).
    Returns (layers, timings) where layers is a
    list (one per output layer) of lists of (N, 2) path arrays."""
    opts = dict(BASE_OPTIONS)
    opts.update(CONFIGS[config])
    opts.update(overrides)
    searcher_class = SEARCHERS[searcher]
    if searcher_class is None:
        raise RuntimeError(f"searcher {searcher!r} is not available")

    img = cv2.imread(image, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(image)

    kwargs = dict(
        mult=opts["noise_coeff"], n_fields=opts["n_fields"],
        min_sep=opts["min_sep"], max_sep=opts["max_sep"],
        min_length=opts["min_length"], max_length=opts["max_length"],
        max_img_size=max_size, flow_seed=opts["flow_seed"],
        search_ef=opts["search_ef"],
        test_frequency=opts["test_frequency"],
        field_type=opts["field_type"],
        transparent_val=opts["transparent_val"],
        transparent_mask=opts["transparent_mask"],
        edge_field_multiplier=opts["edge_field_multiplier"],
        dark_field_multiplier=opts["dark_field_multiplier"],
        searcher_class=searcher_class,
        rotate=opts["rotate"], flow_image_data=None,
    )
    if jit is not None:
        kwargs["use_jit"] = jit

    with stage_timer() as times:
        t0 = time.perf_counter()
        with fi.tmp_np_seed(seed):
            img_layers = fi.split_cmyk(img.copy()) if opts["cmyk"] else [img]
            alpha = fi.get_alpha_channel(img)
            if hasattr(fi, "draw_layers"):
                # stage times only cover work done in this process (jobs=1)
                raw = fi.draw_layers(img_layers, alpha, jobs=jobs, **kwargs)
            else:  # code from before draw_layers existed (reference generation)
                raw = [fi.draw_image(layer, alpha, **kwargs) for layer in img_layers]
            layers = [[np.asarray(p, dtype=np.float64) for p in paths] for paths in raw]
        total = time.perf_counter() - t0
    timings = dict(times)
    timings["other"] = total - sum(times.values())
    timings["total"] = total
    return layers, timings


def save_layers(path, layers, meta=None):
    arrays = {}
    for li, paths in enumerate(layers):
        lens = np.array([len(p) for p in paths], dtype=np.int64)
        arrays[f"L{li}_offsets"] = np.concatenate([[0], np.cumsum(lens)])
        arrays[f"L{li}_points"] = (np.concatenate(paths) if paths
                                   else np.zeros((0, 2)))
    arrays["n_layers"] = np.array(len(layers))
    if meta:
        arrays["meta"] = np.array(repr(meta))
    np.savez_compressed(path, **arrays)


def load_layers(path):
    data = np.load(path)
    layers = []
    for li in range(int(data["n_layers"])):
        offs, pts = data[f"L{li}_offsets"], data[f"L{li}_points"]
        layers.append([pts[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)])
    return layers


def compare_layers(a, b, atol=1e-6):
    """Return None if equal within tolerance, else a short description."""
    if len(a) != len(b):
        return f"layer count {len(a)} != {len(b)}"
    for li, (pa, pb) in enumerate(zip(a, b)):
        if len(pa) != len(pb):
            return f"layer {li}: path count {len(pa)} != {len(pb)}"
        for pi, (x, y) in enumerate(zip(pa, pb)):
            if x.shape != y.shape:
                return f"layer {li} path {pi}: shape {x.shape} != {y.shape}"
            if not np.allclose(x, y, atol=atol, rtol=0):
                err = np.max(np.abs(x - y))
                return f"layer {li} path {pi}: max abs diff {err:.3g}"
    return None


def summarize(layers):
    n_paths = sum(len(p) for p in layers)
    n_pts = sum(len(x) for p in layers for x in p)
    return n_paths, n_pts
