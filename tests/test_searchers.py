import math

import numpy as np
import pytest

from vpype_flow_imager.kdtree import KDTSearcher
from vpype_flow_imager.searchers import BruteForceSearcher, GridSearcher


def _brute(points, q):
    d = np.sqrt(np.sum((np.asarray(points) - q) ** 2, axis=1))
    return d.min()


def _make(cls, points, W, H):
    if cls is GridSearcher:
        return GridSearcher(points[:1], width=W, height=H, cell_size=2.0, capacity=2)
    return cls(points[:1])


@pytest.mark.parametrize("cls", [GridSearcher, BruteForceSearcher, KDTSearcher])
def test_exact_within_max_dist(cls):
    rng = np.random.default_rng(0)
    W, H = 60, 40
    # clustered points (forces cell capacity growth) plus some outside the grid
    pts = np.concatenate([rng.uniform([0, 0], [W, H], (400, 2)),
                          rng.normal([30, 20], 0.3, (100, 2)),
                          [[-10, -10], [W + 5, 3]]])
    pts = [p for p in pts]
    s = _make(cls, pts, W, H)
    for p in pts[1:]:
        s.add_point(p)
    for q in rng.uniform([-15, -15], [W + 15, H + 15], (500, 2)):
        r = rng.uniform(0.1, 12)
        expected = _brute(pts, q)
        dist, _ = s.get_nearest(q, max_dist=r)
        dist = float(np.squeeze(dist))
        if expected <= r:
            assert dist == expected
        else:
            assert dist >= r
        # without the hint the result is always the exact nearest
        assert float(np.squeeze(s.get_nearest(q)[0])) == expected


def test_grid_empty_and_far_query():
    s = GridSearcher([], width=10, height=10)
    assert s.get_nearest((5, 5), max_dist=3)[0] == math.inf
    s.add_point((1, 1))
    assert s.get_nearest((500, 500), max_dist=3)[0] >= 3
