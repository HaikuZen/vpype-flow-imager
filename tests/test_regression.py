"""Seeded output must not change across performance work.

References come from benchmarks/make_reference.py (exact brute-force searcher);
ref_multi_field.npz was generated with the original code of commit 61cdb11.
All exact searchers, with and without the numba tracer, must reproduce them.

The references were made on Windows. Other platforms' maths libraries may round
the last bit of a few results differently (np.sin/np.cos when n_fields > 1
rotates the field: 7e-15 px on Linux), so comparisons with the saved references
allow REF_ATOL; any real change is many orders of magnitude larger. Comparisons
between two runs on the same machine stay exact (atol=0).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import harness  # noqa: E402
import make_reference as ref  # noqa: E402
from vpype_flow_imager import jit  # noqa: E402
from vpype_flow_imager import vpype_flow_imager as fi  # noqa: E402

# a billionth of a pixel: allows last-bit platform differences, nothing else
REF_ATOL = 1e-9

# (searcher, use_jit)
EXACT_VARIANTS = [("brute", None), ("grid", False), ("kdt", None)]
if jit.AVAILABLE:
    EXACT_VARIANTS.append(("grid", True))


@pytest.mark.parametrize("searcher, use_jit", EXACT_VARIANTS,
                         ids=[f"{s}-{'jit' if j else 'py'}" for s, j in EXACT_VARIANTS])
@pytest.mark.parametrize("config", list(harness.CONFIGS))
def test_matches_reference(config, searcher, use_jit):
    expected = harness.load_layers(ref.ref_path(config))
    actual, _ = harness.run_pipeline(config, max_size=ref.REF_MAX_SIZE, seed=ref.REF_SEED,
                                     searcher=searcher, jit=use_jit)
    diff = harness.compare_layers(actual, expected, atol=REF_ATOL)
    assert diff is None, diff


@pytest.mark.skipif(fi.hnswlib is None, reason="hnswlib not installed")
@pytest.mark.parametrize("searcher", ["hnsw"])
def test_approximate_searchers_run(searcher):
    layers, _ = harness.run_pipeline("noise", max_size=ref.REF_MAX_SIZE, seed=ref.REF_SEED,
                                     searcher=searcher)
    n_paths, _ = harness.summarize(layers)
    assert n_paths > 0


def test_deterministic():
    a, _ = harness.run_pipeline("noise", max_size=ref.REF_MAX_SIZE, seed=7, searcher="brute")
    b, _ = harness.run_pipeline("noise", max_size=ref.REF_MAX_SIZE, seed=7, searcher="brute")
    assert harness.compare_layers(a, b, atol=0) is None


@pytest.mark.skipif(not jit.AVAILABLE, reason="numba not installed")
def test_jit_matches_python_other_seed_and_options():
    opts = dict(max_size=150, seed=123, searcher="grid", min_length=5, max_length=25,
                test_frequency=3, n_fields=4, rotate=30)
    a, _ = harness.run_pipeline("edge_dark", jit=True, **opts)
    b, _ = harness.run_pipeline("edge_dark", jit=False, **opts)
    assert harness.compare_layers(a, b, atol=0) is None


# fork() of a multi-threaded process can deadlock; Python 3.12+ warns about it
@pytest.mark.filterwarnings("error:.*multi-threaded.*fork:DeprecationWarning")
@pytest.mark.parametrize("jobs", [2, 4, None])
def test_parallel_layers_match_sequential(jobs):
    expected = harness.load_layers(ref.ref_path("cmyk"))
    actual, _ = harness.run_pipeline("cmyk", max_size=ref.REF_MAX_SIZE, seed=ref.REF_SEED,
                                     searcher="grid", jobs=jobs)
    diff = harness.compare_layers(actual, expected, atol=REF_ATOL)
    assert diff is None, diff


def test_single_layer_ignores_jobs():
    a, _ = harness.run_pipeline("noise", max_size=100, seed=3, searcher="grid", jobs=4)
    b, _ = harness.run_pipeline("noise", max_size=100, seed=3, searcher="grid", jobs=1)
    assert harness.compare_layers(a, b, atol=0) is None
