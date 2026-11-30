"""(Re)generate the regression references in tests/data/.

References are produced with the exact brute-force searcher on a small image size,
so they capture the algorithm's output independent of nearest-neighbour
approximations. Only regenerate them when an intentional output change is made.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402

REF_DIR = os.path.join(harness.REPO_ROOT, "tests", "data")
REF_MAX_SIZE = 200
REF_SEED = 42


def ref_path(config):
    return os.path.join(REF_DIR, f"ref_{config}.npz")


def main(configs=None):
    """Regenerate the given configs (default: all). Usage: make_reference.py [config ...]"""
    os.makedirs(REF_DIR, exist_ok=True)
    for config in configs or harness.CONFIGS:
        layers, t = harness.run_pipeline(config, max_size=REF_MAX_SIZE, seed=REF_SEED,
                                         searcher="brute")
        harness.save_layers(ref_path(config), layers,
                            meta=dict(config=config, max_size=REF_MAX_SIZE, seed=REF_SEED))
        n_paths, n_pts = harness.summarize(layers)
        print(f"{config:10s} paths={n_paths} pts={n_pts} ({t['total']:.1f}s)"
              f" -> {os.path.relpath(ref_path(config), harness.REPO_ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
