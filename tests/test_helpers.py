import numpy as np
import pytest

from vpype_flow_imager import vpype_flow_imager as fi


def _old_mask_paths(paths, fg_mask):
    masked_paths = []
    for path in paths:
        current_path = []
        for i in range(len(path)):
            pt = path[i, :]
            x, y = fi.fit_inside(np.round(pt), fg_mask)
            if not fg_mask[int(y), int(x)] > 0:
                if len(current_path) >= 2:
                    masked_paths.append(np.array(current_path))
                current_path = []
            else:
                current_path.append(pt)
        if len(current_path) >= 2:
            masked_paths.append(np.array(current_path))
    return masked_paths


def test_mask_paths_matches_original():
    rng = np.random.default_rng(3)
    mask = rng.uniform(size=(40, 50)) > 0.3
    paths = [np.cumsum(rng.normal(0, 1.5, (n, 2)), axis=0) + (25, 20)
             for n in rng.integers(1, 80, 60)]
    old = _old_mask_paths(paths, mask)
    new = fi.mask_paths(paths, mask)
    assert len(new) == len(old)
    for a, b in zip(new, old):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("v", [-3.5, -0.5, 0.49, 0.5, 1.5, 2.5, 7.4999, 9.5, 10.5, 12.0])
def test_round_clamp_matches_numpy(v):
    size = 10
    expected = int(np.clip(np.round(v), 0, size - 1))
    assert fi._round_clamp(v, size) == expected
    assert fi._round_clamp(np.float64(v), size) == expected


def test_vector_field_at_matches_getitem():
    rng = np.random.default_rng(0)
    field = fi.VectorField(rng.normal(size=(13, 17, 2)))
    for x, y in rng.uniform(-3, 20, (200, 2)):
        assert field.at(x, y) == tuple(field[np.array((x, y))])
