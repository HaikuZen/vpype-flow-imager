"""Seeded output must not change across performance work.

References come from benchmarks/make_reference.py (exact brute-force searcher).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import harness  # noqa: E402
import make_reference as ref  # noqa: E402

EXACT_SEARCHERS = [s for s in ("brute", "grid", "kdt")
                   if harness.SEARCHERS.get(s) is not None]


@pytest.mark.parametrize("searcher", EXACT_SEARCHERS)
@pytest.mark.parametrize("config", list(harness.CONFIGS))
def test_matches_reference(config, searcher):
    expected = harness.load_layers(ref.ref_path(config))
    actual, _ = harness.run_pipeline(config, max_size=ref.REF_MAX_SIZE, seed=ref.REF_SEED,
                                     searcher=searcher)
    diff = harness.compare_layers(actual, expected)
    assert diff is None, diff


@pytest.mark.parametrize("searcher", [s for s in ("hnsw",)
                                      if harness.SEARCHERS.get(s) is not None])
def test_approximate_searchers_run(searcher):
    layers, _ = harness.run_pipeline("noise", max_size=ref.REF_MAX_SIZE, seed=ref.REF_SEED,
                                     searcher=searcher)
    n_paths, _ = harness.summarize(layers)
    assert n_paths > 0


def test_deterministic():
    a, _ = harness.run_pipeline("noise", max_size=ref.REF_MAX_SIZE, seed=7, searcher="brute")
    b, _ = harness.run_pipeline("noise", max_size=ref.REF_MAX_SIZE, seed=7, searcher="brute")
    assert harness.compare_layers(a, b, atol=0) is None
