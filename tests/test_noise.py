"""The vectorised noise must be bit-identical to the opensimplex package."""
import numpy as np
import pytest

from vpype_flow_imager import noise as noise_mod
from vpype_flow_imager import vpype_flow_imager as fi
from vpype_flow_imager.noise import make_perm, noise2, noise2_grid

opensimplex = pytest.importorskip("opensimplex")
OpenSimplex = opensimplex.OpenSimplex

SEEDS = [0, 1, 42, 9393930, -5, 2 ** 40]


@pytest.mark.parametrize("seed", SEEDS)
def test_noise2_matches_opensimplex(seed):
    rng = np.random.default_rng(seed % 1000)
    x = rng.uniform(-50, 50, 2000)
    y = rng.uniform(-50, 50, 2000)
    o = OpenSimplex(seed)
    expected = np.array([o.noise2(a, b) for a, b in zip(x, y)])
    np.testing.assert_array_equal(noise2(make_perm(seed), x, y), expected)


@pytest.mark.parametrize("mult", [0.001, 0.37])
def test_grid_matches_opensimplex(mult):
    o = OpenSimplex(123)
    expected = np.array([[o.noise2(x=mult * x, y=mult * y) for x in range(31)]
                         for y in range(23)])
    np.testing.assert_array_equal(noise2_grid(123, 23, 31, mult), expected)


# --- the original per-pixel field generators, kept as oracles -----------------

def _old_gen_flow_field(H, W, x_mult=1, y_mult=None):
    if y_mult is None:
        y_mult = x_mult
    x_noise = OpenSimplex(np.random.randint(9393931))
    y_noise = OpenSimplex(np.random.randint(9393931))
    field = np.zeros((H, W, 2), dtype=np.float64)
    for y in range(H):
        for x in range(W):
            x_val = x_noise.noise2(x=x_mult * x, y=x_mult * y)
            y_val = y_noise.noise2(x=y_mult * x, y=y_mult * y)
            norm = np.sqrt(x_val ** 2 + y_val ** 2)
            if norm > fi.eps:
                x_val /= norm
                y_val /= norm
            else:
                x_val, y_val = 1, 0
            field[y, x, :] = (x_val, y_val)
    return field


def _old_gen_curl_flow_field(H, W, x_mult=1, y_mult=None):
    noise = OpenSimplex(np.random.randint(9393931))
    field = np.zeros((H, W), dtype=np.float64)
    for y in range(H):
        for x in range(W):
            field[y, x] = noise.noise2(x=x_mult * x, y=x_mult * y)
    grad_y, grad_x = np.gradient(field)
    return fi.normalize_flow_field(np.stack((grad_y, -grad_x), axis=2))


@pytest.mark.parametrize("new, old", [(fi.gen_flow_field, _old_gen_flow_field),
                                      (fi.gen_curl_flow_field, _old_gen_curl_flow_field)])
@pytest.mark.parametrize("kwargs", [dict(x_mult=0.001), dict(x_mult=0.05, y_mult=0.02)])
def test_field_generators_unchanged(new, old, kwargs):
    with fi.tmp_np_seed(5):
        expected = old(37, 53, **kwargs)
        rng_after_old = np.random.randint(1 << 30)
    with fi.tmp_np_seed(5):
        actual = new(37, 53, **kwargs)
        rng_after_new = np.random.randint(1 << 30)
    # The noise itself is bit-identical, but the old code squared Python floats with
    # `x ** 2` (C pow), which on some platforms (e.g. MSVC) is 1 ULP off from the
    # correctly-rounded `x * x` NumPy uses, so normalised vectors may differ by ~1e-16.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
    assert rng_after_new == rng_after_old  # same amount of global RNG consumed


@pytest.mark.skipif(not noise_mod.HAVE_NUMBA, reason="numba not installed")
@pytest.mark.parametrize("seed,mult", [(1, 0.001), (12345, 0.01), (9393930, 0.37), (7, 3.3)])
def test_jit_noise_grid_matches_numpy(seed, mult):
    a = noise_mod.noise2_grid(seed, 97, 131, mult, use_jit=False)
    b = noise_mod.noise2_grid(seed, 97, 131, mult, use_jit=True)
    assert np.array_equal(a, b)
