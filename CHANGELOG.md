# Changelog

## Unreleased

### Added

- `--width` and `--pen` for every command. `--width` sets the final width of the
  drawing (default: the input image's size in pixels); `--pen` gives the pen width at
  that size, and the spacing options then default to a number of pen widths
  (`--pitch`, `--fill_pitch`, `--points`, `--min_sep` / `--max_sep`). An explicit spacing
  still wins, with a warning if lines would be closer than about two pen widths.
  Without these options, every command's output is unchanged.
- `pen_preview` command: renders the drawing to an image with each layer's real pen
  width and colour (overlapping inks multiply), and with `-v` reports each layer's
  ink coverage, to judge how dark a plot will be. Thin pens are supersampled, and
  OpenCV's anti-aliased line widths are compensated, so coverage is accurate within a
  few percent.
- `--cmyk` for `spiral_img`, `circles_img`, `hilbert_img` and `tsp_img`: one coloured
  layer per ink. The inks' spirals are a quarter turn apart and their rings a quarter
  pitch apart, so the tracks interleave; the Hilbert grids are shifted by half a cell;
  each TSP ink gets its own stipple points (seeds `seed`, `seed + 1`, ...). With
  `--pen`, the interleaved spiral and ring tracks default to 8 pen widths per ink.
- The drawing commands record `--pen` as the layers' pen width (`vp_pen_width`), and
  `--cmyk` colours the layers cyan, magenta, yellow and black (`vp_color`); `write`
  uses these for the SVG's stroke widths and colours.

- `imager_gui` command: a window with a parameter form for any drawing command next to
  vpype's viewer, redrawing as parameters change. The forms are built from the
  commands' own options, and each redraw runs the equivalent command line, which is
  shown and printed on OK. OK hands the drawing to the rest of the pipeline; Cancel
  leaves it unchanged. Needs vpype's viewer: new `[gui]` extra (`vpype[all]`).
- `contour_img` command: topographic-map contour lines of equal brightness. The
  darkness is cut at `--levels` evenly spaced levels and traced with marching squares,
  interpolated between pixels; `--blur` sets how much image texture becomes lines and
  `--min_length` drops small loops (8 pen widths with `--pen`). At sharp edges, where
  all levels crowd together, the parts of lines closer than `--min_sep` (1.5 pen
  widths with `--pen`) to a lighter level's line are left out, so edges don't plot as
  solid ink. Supports `--cmyk`.

### Fixed

- `flow_img` reports an unreadable image file instead of failing with a traceback.

## 1.2.0

Seven new commands (`spiral_img`, `tsp_img`, `squiggle_img`, `circles_img`,
`waves_img`, `halftone_img`, `hilbert_img`), and `flow_img` faster again with
`numba`: an 800px image now takes well under a second to draw.

| 800px `coffee.jpg`, seed 42 | 1.1.0 + numba | 1.2.0 + numba |
|---|---|---|
| default (`noise`) | 4.2 s | 0.59 s |
| `-f curl_noise` | 3.7 s | 0.59 s |
| `-efm 1 -dfm 1` | 5.2 s | 1.15 s |
| `--cmyk` | 10.6 s | 2.06 s |

(Same machine as below, Python 3.12; `benchmarks/results/step6_800.txt`.) The output is
bit-identical to 1.1.0 for the same seed.

### Added

- `spiral_img` command: single-line spiral halftone ("squiggle spiral"). The squiggle
  amplitude follows the image darkness. Options: `--pitch`, `--amplitude`,
  `--wavelength`, `--gamma`, `--max_size`, `--cover`, `--layer`.
- `tsp_img` command: TSP art, one continuous non-crossing line through stipple
  points (weighted Voronoi stippling with density ~ darkness squared, Hilbert-order
  tour improved by 2-opt, numba-compiled when available). Options: `--points`,
  `--iterations`, `--gamma`, `--max_size`, `--seed`, `--layer`.
- `squiggle_img` command: parallel lines at any angle that squiggle where the image
  is dark; `--connect` joins them into one line, `--cmyk` draws one layer per ink at
  the classic screen angles (C 15, M 75, Y 0, K 45 degrees). Options: `--pitch`,
  `--amplitude`, `--wavelength`, `--angle`, `--gamma`, `--max_size`, `--connect`,
  `--cmyk`, `--layer`.
- `circles_img` command: concentric rings that squiggle where the image is dark,
  around any `--center`; each ring holds a whole number of waves, so it closes
  without a seam. `--cover` fills the frame with arcs, `--connect` joins the rings
  into one line. Options: `--pitch`, `--amplitude`, `--wavelength`, `--center`,
  `--gamma`, `--max_size`, `--cover`, `--connect`, `--layer`.
- `waves_img` command: horizontal lines pushed up where the image is dark ("joy
  plot"), with hidden-line removal: drawn front to back against the running
  horizon, cut exactly where lines cross. Options: `--pitch`, `--height`, `--gamma`,
  `--invert`, `--max_size`, `--occlude/--no_occlude`, `--layer`.
- `halftone_img` command: newspaper-style circle halftone on a square or hexagonal
  grid at any screen angle. Filled dots (a small spiral ending in a circle, dot area
  ~ darkness) or outline circles; `--cmyk` draws one layer per ink at the standard
  screen angles. Options: `--pitch`, `--style`, `--fill_pitch`, `--angle`, `--grid`,
  `--gamma`, `--max_size`, `--cmyk`, `--layer`.
- `hilbert_img` command: Hilbert curve halftone, one continuous line through an
  adaptive Hilbert curve (cells ~ `pitch / darkness`, split decisions error-diffused
  along the curve so mid-tones are smooth). Non-square images use a row or column of
  stretched tiles joined end to end. Options: `--pitch`, `--max_cell`, `--gamma`,
  `--max_size`, `--layer`.
- `scipy` is now listed as a dependency (it was already used, but only installed as a
  dependency of scikit-image).

### Changed

- This fork (`HaikuZen/vpype-flow-imager`) is now the install source in the README;
  the original is `serycjon/vpype-flow-imager`.
- Requires Python 3.10 or newer.
- `scikit-image` is no longer a dependency: it was listed but never used.
- The package metadata moved from `setup.py` to `pyproject.toml` (`setup.py` remains as
  a shim). Editable installs should be reinstalled (`pip install -e .`).
- Every vpype command starts ~0.5 s faster with this plugin installed: the `flow_img`
  command now lives in a lightweight module (`vpype_flow_imager.cli`, the new plugin
  entry point), and numba, OpenCV etc. are only imported when `flow_img` runs.
  `vpype --help` went from 1.97 s to 1.45 s. Editable installs must be reinstalled to
  pick up the new entry point; `vpype_flow_imager.vpype_flow_imager.vpype_flow_imager`
  still works.
- `--jobs` is no longer recommended for large images: with `numba`, starting a process
  takes longer than drawing a layer. `--cmyk -j 0` was slower than the default at 800px
  (5.4 s vs 2.2 s) and at 4000px (81 s vs 70 s), and 8% faster at 2000px.

### Fixed

- `--jobs` could deadlock on Linux: the worker processes were forked from a process
  that runs threads (Python 3.12+ warns about this). They are now started with
  `spawn`, as on Windows and macOS.

### Internal

- Seed points are generated and filtered by compiled code (numba) instead of Python
  calls per point; this was most of the remaining drawing time.
- Numba-compiled OpenSimplex noise grid (bit-identical to the NumPy version, ~60x faster).
- The edge flow field uses `np.copyto(where=)` instead of boolean-index assignment.
- The image handling shared by the new commands (loading, resizing, darkness map,
  CMYK split, adding paths to the document) is in one module, `imaging.py`; the output
  of every command is unchanged. `--cmyk` in `squiggle_img` / `halftone_img` no longer
  imports numba.
- The tests run on GitHub Actions for every push and pull request: Linux (Python 3.10
  and 3.13, all extras), Windows (Python 3.12, with numba) and Linux without numba.
- Comparisons with the saved reference drawings allow 1e-9 px: on Linux, `np.sin` /
  `np.cos` round the last bit differently from Windows, which moves one path of the
  `-nf 3` reference by 7e-15 px. Runs compared on the same machine must still match
  exactly. The hnswlib test is skipped when hnswlib is not installed.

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
