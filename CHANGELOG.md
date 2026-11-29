# Changelog

## 1.1.0

Much faster: an 800px image now takes seconds instead of minutes.

| 800px `coffee.jpg`, seed 42 | 1.0.8 (hnswlib) | 1.1.0 | 1.1.0 + numba |
|---|---|---|---|
| default (`noise`) | 133 s | 20.1 s | 4.5 s |
| `-f curl_noise` | 111 s | 18.5 s | 3.7 s |
| `-efm 1 -dfm 1` | 134 s | 17.8 s | 5.2 s |
| `--cmyk` | 305 s | ~52 s | 10.6 s |

(Windows 11, Python 3.11, Intel Core i7 Kaby Lake. Produced with `benchmarks/bench.py`;
raw results are in `benchmarks/results/`.)

### Changed

- **Same-seed drawings differ from 1.0.x.** Line separation is now tested with an exact
  nearest-neighbour search (a new grid searcher) instead of the approximate hnswlib
  search, which occasionally missed a close line (the "dark clumps"). Use
  `--hnsw_searcher` to reproduce drawings made with older versions.
- **Same-seed `--cmyk` drawings differ from 1.0.x.** Each CMYK layer is now drawn with its
  own seed derived from `--seed`, so that layers can be drawn in parallel without
  changing the result.
- `hnswlib` is no longer needed for the default searcher; it is only used by
  `--hnsw_searcher`. `opensimplex` is no longer a runtime dependency.

### Added

- Optional `numba`-compiled tracer (`pip install vpype-flow-imager[fast]`, also in
  `[all]`), used automatically when installed. Its output is bit-identical to the
  pure-Python tracer. `--no_jit` disables it.
- `--hnsw_searcher` to use the previous default searcher.
- `--jobs N` to draw `--cmyk` layers in N parallel processes (`0`: one per layer).
  The default is 1, because starting a process takes ~1.5 s, which only pays off for
  large images.

### Fixed

- `--kdtree_searcher` compared a squared distance with a plain one and could return a
  wrong nearest neighbour; it is now exact (and gives the same result as the default).

### Internal

- Vectorised OpenSimplex noise (bit-identical to the `opensimplex` package).
- Streamline tracing works on plain floats instead of 2-element NumPy arrays.
- Regression tests (`pytest`) compare seeded output, at zero tolerance, against
  references made with an exact brute-force searcher, and check that the different
  searchers, the numba tracer and parallel layers all reproduce them.
