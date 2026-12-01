# vpype flow imager

<img src="https://github.com/serycjon/vpype-flow-imager/blob/master/examples/coffee.jpg?raw=true" width="300" /> <img src="https://github.com/serycjon/vpype-flow-imager/blob/master/examples/coffee_out.png?raw=true" width="300" />

> This is a fork of [serycjon/vpype-flow-imager](https://github.com/serycjon/vpype-flow-imager) by Jonas Serych. It adds the faster `flow_img` and the seven other commands below; install from this repository (as in [Getting Started](#getting-started)) to get them.

[`vpype`](https://github.com/abey79/vpype) plug-in to convert images to line art for pen plotters. It adds eight commands:

* `flow_img` - flow field line art, inspired by Sean M. Puckett's work and the "Creating evenly-spaced streamlines of arbitrary density" paper by Jobard and Lefer (above).
* `spiral_img` - a single-line spiral halftone, see [Spiral halftone](#spiral-halftone).
* `tsp_img` - TSP art: one continuous, non-crossing line through stipple points, see [TSP art](#tsp-art).
* `squiggle_img` - parallel lines that squiggle where the image is dark, optionally as a CMYK colour halftone, see [Squiggle lines](#squiggle-lines).
* `circles_img` - concentric circles that squiggle where the image is dark, around any centre, see [Concentric circles](#concentric-circles).
* `waves_img` - horizontal lines pushed up where the image is dark, hiding the lines behind them like a mountain range, see [Waves](#waves).
* `halftone_img` - newspaper-style halftone: dots on a grid, sized by the image darkness, optionally in CMYK, see [Circle halftone](#circle-halftone).
* `hilbert_img` - one continuous line along a Hilbert curve that folds more finely where the image is dark, see [Hilbert curve halftone](#hilbert-curve-halftone).
* `contour_img` - topographic-map contour lines of equal brightness, see [Contour lines](#contour-lines).

All commands except `waves_img` can draw in colour with `--cmyk`, one layer per ink, and all of them take the final size and pen width (see [Final size and pen width](#final-size-and-pen-width)).

To try the commands and their parameters interactively, `imager_gui` opens a window with a parameter form next to vpype's viewer (see [Interactive window](#interactive-window)).

<img src="examples/coffee_spiral.png" width="300" /> <img src="examples/coffee_tsp.png" width="300" />
<img src="examples/coffee_squiggle.png" width="300" /> <img src="examples/coffee_squiggle_cmyk.jpg" width="300" />
<img src="examples/coffee_circles.png" width="300" /> <img src="examples/coffee_waves.png" width="300" />
<img src="examples/coffee_halftone.png" width="300" /> <img src="examples/coffee_halftone_cmyk.jpg" width="300" />
<img src="examples/coffee_hilbert.png" width="300" /> <img src="examples/coffee_contour.png" width="300" />

## Getting Started

The installation commands below use the `[all]` extra, which adds two optional packages:
* `numba` - compiles the flowline tracing, which makes it several times faster (see [Speed](#speed)).
* `hnswlib` - only needed for the optional `--hnsw_searcher`. It needs a C++ compiler to install (see below).

Use `[fast]` instead of `[all]` to get only `numba`, or leave the extra out for a minimal installation. The result of `flow_img` is the same either way, only the speed differs.

The interactive window (`imager_gui`) needs vpype's viewer, as `vpype show` does: add the `[gui]` extra (`vpype-flow-imager[all,gui]`), which installs `vpype[all]`.

For an existing *vpype* installation using pipx, use the following command:

```bash
$ pipx inject vpype 'vpype-flow-imager[all] @ git+https://github.com/HaikuZen/vpype-flow-imager.git'
```

For an existing *vpype* installation using pip in a virtual environment, activate the virtual environment and using the following command:

```bash
$ pip install 'vpype-flow-imager[all] @ git+https://github.com/HaikuZen/vpype-flow-imager.git'
```

For a new installation of `vpype flow imager`, use the following commands:
```bash
$ python3 -m venv my_virtual_env
$ source my_virtual_env/bin/activate
$ pip install 'vpype-flow-imager[all] @ git+https://github.com/HaikuZen/vpype-flow-imager.git'
```

`vpype` is automatically installed with `vpype flow imager`, so no further steps are required.

You can confirm that the installation was successful with the following command, which also happens to tell you all
you need to know to use `vpype flow imager`:

```bash
$ vpype flow_img --help
Usage: vpype flow_img [OPTIONS] FILENAME

  Generate flowline representation from an image.

  The generated flowlines are in the coordinates of the input image, resized
  to have dimensions at most `--max_size` pixels.

Options:
  -fi, --flow_image FILE          An image to use for the flow field. X and Y
                                  components of the flow vector are encoded in
                                  the red and green channels, as in a normal
                                  map. Must be the same size as the main input
                                  image. It might work if they have exactly
                                  the same aspect ratio.
  -nc, --noise_coeff NUMBER       Simplex noise coordinate multiplier. The
                                  smaller, the smoother the flow field.
                                  [default: 0.001]
  -nf, --n_fields NUMBER          Number of rotated copies of the flow field
                                  [default: 1]
  -ms, --min_sep LENGTH           Minimum flowline separation, in dark areas
                                  (in pixels of the resized image). Default:
                                  0.8, or 1.5 pen widths with --pen.
  -Ms, --max_sep LENGTH           Maximum flowline separation, in light areas
                                  (in pixels of the resized image). Default:
                                  10, or 12.5 * the minimum separation with
                                  --pen.
  -ml, --min_length LENGTH        Minimum flowline length  [default: 0]
  -Ml, --max_length LENGTH        Maximum flowline length  [default: 40]
  --max_size LENGTH               The input image will be rescaled to have
                                  sides at most max_size px  [default: 800]
  -ef, --search_ef NUMBER         HNSWlib search ef (higher -> more accurate,
                                  but slower). Only used with --hnsw_searcher
                                  [default: 50]
  -s, --seed NUMBER               PRNG seed (overriding vpype seed)
  -fs, --flow_seed NUMBER         Flow field PRNG seed (overriding the main
                                  `--seed`)
  -tf, --test_frequency NUMBER    Number of separation tests per current
                                  flowline separation  [default: 2]
  -f, --field_type CHOICE         flow field type [default: noise]
  --transparent_val INTEGER RANGE
                                  Value to replace transparent pixels
                                  [default: 127; 0<=x<=255]
  -tm, --transparent_mask         Remove lines from transparent parts of the
                                  source image.
  -efm, --edge_field_multiplier NUMBER
                                  flow along image edges
  -dfm, --dark_field_multiplier NUMBER
                                  flow swirling around dark image areas
  -kdt, --kdtree_searcher         Use the pure-Python kd-tree nearest neighbor
                                  search (exact, but much slower than the
                                  default grid searcher)
  -hnsw, --hnsw_searcher          Use approximate nearest neighbor search with
                                  hnswlib (the default before version 1.1; use
                                  it to reproduce drawings made with older
                                  versions)
  --no_jit                        Do not use the numba-compiled tracer even if
                                  numba is installed (the result is the same,
                                  just slower)
  -j, --jobs NUMBER               Number of layers (with --cmyk) to draw in
                                  parallel processes; 0 for one per layer, at
                                  most the number of CPU cores. Starting a
                                  process takes longer than drawing a layer,
                                  so this is usually slower than the default;
                                  it may help on machines with many cores. The
                                  result is the same for any value.  [default:
                                  1]
  --cmyk                          Split image to CMYK and process each channel
                                  separately.  The results are in
                                  consecutively numbered layers, starting from
                                  `layer`.  See --jobs to draw the channels in
                                  parallel.
  --rotate DEGREES                rotate the flow field  [default: 0]
  -l, --layer LID                 Target layer or 'new'.  When CMYK enabled,
                                  this indicates the first (cyan) layer.
  --width LENGTH                  Final width of the drawing (e.g. 20cm).
                                  Default: the input image's width in pixels
                                  (1 px = 1/96 in).
  --pen LENGTH                    Pen width at the final size (e.g. 0.3mm).
                                  Sets the flowline separation in pen widths.
                                  An explicit spacing option still wins (with
                                  a warning if it would make lines merge).
  --help                          Show this message and exit.
```


Installing `hnswlib` (part of `[all]`) needs a C++ compiler. One way of getting the compiler on Windows is installing Visual Studio with C++ package ([tutorial](https://docs.microsoft.com/en-us/cpp/build/vscpp-step-0-installation?view=msvc-160)).
If the installation fails on some things related to "hnswlib", use `[fast]` instead of `[all]`; `hnswlib` is only needed for `--hnsw_searcher`:
```bash
$ pipx inject vpype 'vpype-flow-imager[fast] @ git+https://github.com/HaikuZen/vpype-flow-imager.git'
```

If you still get errors, feel free to create an issue here on github, or ask around at the ([drawingbots discord](https://discordapp.com/invite/XHP3dBg)).

`vpype spiral_img --help`, `vpype tsp_img --help`, `vpype squiggle_img --help`, `vpype circles_img --help`, `vpype waves_img --help`, `vpype halftone_img --help`, `vpype hilbert_img --help` and `vpype contour_img --help` show the options of the other commands (also listed in [Spiral halftone](#spiral-halftone), [TSP art](#tsp-art), [Squiggle lines](#squiggle-lines), [Concentric circles](#concentric-circles), [Waves](#waves), [Circle halftone](#circle-halftone), [Hilbert curve halftone](#hilbert-curve-halftone) and [Contour lines](#contour-lines)).

To create a SVG, combine the `flow_img` (or `spiral_img`, `tsp_img`, `squiggle_img`, `circles_img`, `waves_img`, `halftone_img`, `hilbert_img`, `contour_img`) command with the `write` command (check `vpype`'s documentation for more
information). Here is an example:

```bash
$ vpype flow_img input.jpg write output.svg
```

## Interactive window

`imager_gui` opens a window to pick a drawing command and tune its parameters, next to vpype's viewer (the same as `vpype show`). The drawing is redrawn a moment after each change.

```bash
$ vpype imager_gui photo.jpg write out.svg
$ vpype imager_gui -c halftone_img photo.jpg layout a4 show
```

<img src="examples/imager_gui.png" width="600" />

* The form lists every option of the selected command, with its help as a tooltip. Empty fields use the command's default. Values are what you would type on the command line, so lengths take units (`20cm`, `0.3mm`), and wrong values show vpype's own error message.
* The box under the form shows the equivalent command line, e.g. `spiral_img --pitch 8 photo.jpg`; it is also printed when you press OK, to repeat the drawing from a script.
* **OK** adds the drawing to the pipeline, as if that command had been typed in place of `imager_gui`, so the commands after it (`layout`, `pen_preview`, `write`, ...) work on it. **Cancel** leaves the pipeline as it was.
* `flow_img` and `tsp_img` start with `--seed 1`, so that changing a parameter does not also reshuffle the whole drawing; change or clear the seed for other variations.
* Slow commands (`flow_img --cmyk`, `tsp_img` with many points) take a few seconds per redraw; the status line shows when a drawing is in progress and how long it took.
* It needs vpype's viewer: install the `[gui]` extra, or `pip install 'vpype[all]'`.

```
Usage: vpype imager_gui [OPTIONS] FILENAME

  Choose a drawing command and tune its parameters in a window.

  Shows the selected command's options next to vpype's viewer and redraws as
  they change. OK adds the drawing to the pipeline, as if the command had been
  typed instead (its command line is printed); Cancel leaves the pipeline
  unchanged. Needs vpype's viewer: pip install 'vpype[all]'.

Options:
  -c, --command [flow_img|spiral_img|tsp_img|squiggle_img|circles_img|waves_img|halftone_img|hilbert_img|contour_img]
                                  The drawing command selected when the window
                                  opens.  [default: flow_img]
  -l, --layer LID                 Target layer or 'new'. With several layers
                                  (--cmyk), the first one.
  --help                          Show this message and exit.
```

## Final size and pen width

Every command takes two options for the plot you are making:

* `--width` sets the final width of the drawing, e.g. `--width 20cm`. Without it, the drawing has the input image's size in pixels (1 px = 1/96 inch, so `coffee.jpg` comes out 16.6 cm wide).
* `--pen` gives your pen's width at that size, e.g. `--pen 0.3mm`. The spacing options then default to a number of pen widths instead of pixels, so the lines don't merge into blots and leave enough paper between them:

| Command | With `--pen`, by default |
|---|---|
| `flow_img` | flowlines at least 1.5 pen widths apart in dark areas (`--min_sep`), up to 12.5 times that in light areas (`--max_sep`) |
| `spiral_img`, `squiggle_img`, `circles_img`, `waves_img` | turns, lines or rings 4 pen widths apart (`--pitch`) |
| `tsp_img` | as many points as put them 2 pen widths apart in black areas (`--points`) |
| `halftone_img` | dot cells 8 pen widths wide (`--pitch`), dots filled with turns 1 pen width apart (`--fill_pitch`) |
| `hilbert_img` | line spacing in black areas of 1.5 pen widths (`--pitch`) |
| `contour_img` | lines at least 1.5 pen widths apart where a sharp edge crowds them (`--min_sep`), lines shorter than 8 pen widths dropped (`--min_length`); elsewhere the line spacing follows the image |

An explicit spacing option still wins; if it would put lines closer than about two pen widths, the command warns that the plot will be much darker than the preview.

```bash
# 20 cm wide for a 0.3 mm fineliner, centred on an A4 page
$ vpype spiral_img --width 20cm --pen 0.3mm photo.jpg layout a4 write out.svg
```

Make `--width` the size you will actually plot, and don't resize the drawing afterwards: vpype's `layout -m` (`--fit-to-margins`), `scaleto` or `scale` shrink or stretch the line spacing with the drawing, and the plot comes out darker or lighter than intended. `layout` without `-m` only centres the drawing on the page. For A4 with 1 cm margins, use `--width 19cm`; for portrait images, pick a width that keeps the height on the page (19 cm wide at 2:3 is 28.5 cm tall, more than A4's 27.7 cm).

The example images in this README are drawn with hairlines, so a real pen plot is darker, especially in the mid-tones, because the pen adds its own width around every line and dot. `--gamma` above 1 lightens the mid-tones to compensate (try 1.3 to 1.6).

### Preview with real pens

`pen_preview` renders the drawing to an image with each layer's real pen width and colour, to see how dark the plot will be before plotting:

```bash
$ vpype halftone_img --cmyk --width 20cm --pen 0.3mm photo.jpg pen_preview preview.png write out.svg
```

* With `--pen`, the drawing commands record the pen width on their layers (vpype's `vp_pen_width` property), and with `--cmyk` they colour the layers cyan, magenta, yellow and black (`vp_color`). `pen_preview` uses these; layers without a pen width use its own `--pen` (default 0.3 mm), and layers without a colour are black. vpype's `penwidth`, `color` and `pens` commands set the same properties, and `write` uses them for the SVG's stroke widths and colours.
* Overlapping inks multiply, like ink on paper: cyan over magenta gives blue.
* With `-v`, it reports how much of the page each layer's ink covers. As a rough check, compare that with the image's mean darkness (for `coffee.jpg`, 54%).
* It draws at a higher resolution and averages down, so that thin pens are rendered at their true width (within a few percent); `--dpi` sets the image resolution.
* It passes the drawing on unchanged, so it can go anywhere in a pipeline, e.g. just before `write`.

```
Usage: vpype pen_preview [OPTIONS] OUTPUT

  Render the drawing to an image with real pen widths.

  Each layer is drawn with its pen width and colour, and overlapping inks mix
  like on paper, to judge how dark the plot will be. Writes OUTPUT (e.g.
  preview.png) and passes the drawing on unchanged.

Options:
  --pen LENGTH  Pen width for layers that have none (the drawing commands'
                --pen, or vpype's penwidth, set one). Default: 0.3mm.
  --dpi NUMBER  Resolution of the image.  [default: 200]
  --help        Show this message and exit.
```

## Speed

Version 1.1 is much faster than 1.0, and 1.2 faster again with `numba`. Times for `examples/coffee.jpg` at the default `--max_size 800`:

| Command | 1.0.8 | 1.1 | 1.1 with `numba` | 1.2 with `numba` |
|---|---|---|---|---|
| `flow_img coffee.jpg` | 133 s | 20 s | 4.5 s | 0.6 s |
| `flow_img -f curl_noise coffee.jpg` | 111 s | 19 s | 3.7 s | 0.6 s |
| `flow_img -efm 1 -dfm 1 coffee.jpg` | 134 s | 18 s | 5.2 s | 1.2 s |
| `flow_img --cmyk coffee.jpg` | 305 s | ~52 s | 10.6 s | 2.1 s |

Loading `numba` adds about a second to each run, not included above.

(Windows 11, Python 3.11, Intel Core i7 Kaby Lake; see [CHANGELOG.md](CHANGELOG.md).)

Tips:
* Install `numba` (`[fast]` or `[all]` extra) for the biggest speed-up. It is used automatically. The first run after installing spends a few seconds compiling; later runs reuse the compiled code. `--no_jit` turns it off (the result is identical).
* The time grows with the number of lines, so a smaller `--max_size` or larger `--min_sep` / `--max_sep` make it faster.
* With `--cmyk`, `--jobs 0` draws the four layers in parallel processes. With `numba` installed, starting a process (about 1.5 s) takes longer than drawing a layer, so on the test machine this was slower at 800px (5.4 s vs 2.2 s) and at 4000px (81 s vs 70 s), and only 8% faster at 2000px. Keep the default unless you have many cores and measure a gain.

## Examples

The example output was generated with:
```bash
$ cd examples
$ vpype flow_img -nf 6 coffee.jpg write coffee_out.svg show
```
It took around 3 minutes on my laptop with version 1.0; versions 1.1 and 1.2 are much faster (see [Speed](#speed)).
In this example, the flow field was rotated 6 times to get hexagonal structure in the result.

The default:
```bash
$ vpype flow_img coffee.jpg write coffee_out.svg show
```
produces a smoother result like:

<img src="https://github.com/serycjon/vpype-flow-imager/blob/master/examples/coffee_single.png?raw=true" width="300" />

You can control the result line density by changing the `--min_sep` and `--max_sep` parameters.

You can also locally override the vpype PRNG seed using the `--seed` and `--flow_seed` parameters.  The `--flow_seed` is used only in the flow field construction, so if you want to create a multi-layer svg (e.g. CMYK), you can do something like
```bash
vpype flow_img -fs 42 -l 1 C.jpg flow_img -fs 42 -l 2 M.jpg flow_img -fs 42 -l 3 Y.jpg flow_img -fs 42 -l 4 K.jpg write --layer-label "Pen%%d" cmyk.svg show
```
By specifying the same `-fs` (`--flow_seed`) for all the layers, you will get the same flowline directions on all the layers.

The following is an example with `curl_noise` and `dark_field` enabled:
```bash
vpype -v -s 42 flow_img -f curl_noise -dfm 1 -nc 0.03 examples/coffee.jpg write examples/coffee_dark.svg
```

<img src="https://github.com/serycjon/vpype-flow-imager/blob/master/examples/coffee_dark.png?raw=true" width="300" />

## Parameters
Starting from the most interesting / useful:
* `min_sep`, `max_sep` - Control the flowline density (separation between flowlines)
* `min_length`, `max_length` - Control the flowline length.  (setting `min_length > 0` breaks the flowline density constraints)
* `field_type` - Set to `noise` (default) to get opensimplex noise flow field, set to `curl_noise` to get curly flow field.
* `cmyk` - convert the input RGB image into CMYK and output four layers.  Each layer is drawn with its own seed derived from `seed`, so `--jobs` (drawing the layers in parallel processes) does not change the result.  (Since version 1.1; earlier versions drew the layers from one shared random stream, so same-seed CMYK drawings differ from those versions.)
* `rotate` - Rotate the flow field. Useful if you want to achieve cross-hatching (example: `vpype flow_img -fs 42 examples/coffee.jpg flow_img -fs 42 --rotate 90 examples/coffee.jpg show`)
* `n_fields` - Number of rotated copies of the flow field (default: 1). For example, try out 3, 4, or 6 to get triangular, rectangular, or hexagonal patterns.
* `edge_field_multiplier` - When set to a number (try 1 first), the input image is processed to detect edges. A new flow field, that follows the edges is then calculated and merged with the noise field based on the distance to the image edge and this `edge_field_multiplier`, i.e. the resulting flow follows image edges when close to them and the noise field when far from edges.
* `dark_field_multiplier` - Similarly, when you set `dark_field_multiplier` (again, try 1), a new flow field is constructed. This one curls in dark image areas and gets added to the other flows, weighted by darkness and the `dark_field_multiplier`.  You can combine both `edge_field_multiplier` and `dark_field_multiplier` at the same time.
* `seed`, `flow_seed` - Set `seed` to a number to get reproducible results. Set `flow_seed` to a number to get reproducible flow field (but the resulting flowlines are still pseudorandom).
* Nearest neighbor search - the flowline separation test uses an exact grid-based search by default.  `hnsw_searcher` switches to the approximate hnswlib search that was the default before version 1.1: it is slower and causes occasional dark clumps, but reproduces drawings made with older versions for the same seed.  `kdtree_searcher` gives the same (exact) result as the default, just much slower.
* `transparent_val` - Transparent pixels (from e.g. RGBA png image) get replaced by this 0-255 intensity (default 127). The transparent image parts always use the noise field (either `noise` or `curl_noise`) without image-controlled fields (`edge_field`, `dark_field`).  This can be used to obtain contrasting background.

(feel free to create a pull request with better documentation)

## Spiral halftone

`spiral_img` draws a single-line spiral halftone ("squiggle spiral"). One Archimedean spiral runs from the image centre outwards and squiggles sideways where the image is dark, so darker areas get more ink. The whole picture is one continuous line, so the pen never lifts. It needs no `numba` and takes well under a second.

```bash
$ vpype spiral_img examples/coffee.jpg write coffee_spiral.svg show
```

<img src="examples/coffee_spiral.png" width="300" />

More examples:
```bash
# finer: more turns and more detail (a longer plot)
$ vpype spiral_img -p 3 photo.jpg write out.svg

# fill the whole rectangle instead of a circle (cut into several lines at the border)
$ vpype spiral_img --cover photo.jpg write out.svg

# colour: one spiral per CMYK ink, each a quarter turn from the last, so they interleave
$ vpype spiral_img --cmyk --width 19cm --pen 0.3mm photo.jpg write --layer-label "Pen%%d" out.svg

# lighter mid-tones, a bolder squiggle in the darks
$ vpype spiral_img -g 1.5 -a 1 photo.jpg write out.svg

# ready to plot: 19 cm wide (A4 minus 1 cm margins) for a 0.3 mm pen, centred on A4, drop the redundant points
$ vpype spiral_img --width 19cm --pen 0.3mm photo.jpg layout a4 linesimplify write out.svg
```

Options:

```
Usage: vpype spiral_img [OPTIONS] FILENAME

  Single-line spiral halftone of an image.

  One Archimedean spiral from the image centre, squiggling more where the
  image is darker. The lines are in the coordinates of the input image.

Options:
  -p, --pitch LENGTH       Distance between the turns of the spiral (in pixels
                           of the resized image). Default: 5, or 4 pen widths
                           with --pen (8 per ink with --cmyk).
  -a, --amplitude NUMBER   Squiggle half-width in black areas, as a fraction
                           of half the pitch (1: touching the neighbouring
                           turns).  [default: 0.9]
  -w, --wavelength LENGTH  Squiggle wavelength along the line (in pixels of
                           the resized image). Default: half the pitch.
  -g, --gamma NUMBER       Darkness is raised to this power: >1 lightens mid-
                           tones, <1 darkens them.  [default: 1.0]
  --max_size LENGTH        The input image will be rescaled to have sides at
                           most max_size px  [default: 800]
  -c, --cover              Extend the spiral to the image corners, cut at the
                           image border (several lines), instead of a single
                           line inside the inscribed circle.
  --cmyk                   Split the image into CMYK inks, each drawn as its
                           own spiral, a quarter turn from the previous one,
                           into consecutively numbered, coloured layers
                           starting from `layer`.
  -l, --layer LID          Target layer or 'new'. With --cmyk, the first
                           (cyan) layer.
  --width LENGTH           Final width of the drawing (e.g. 20cm). Default:
                           the input image's width in pixels (1 px = 1/96 in).
  --pen LENGTH             Pen width at the final size (e.g. 0.3mm). Sets the
                           turn spacing to 4 pen widths. An explicit spacing
                           option still wins (with a warning if it would make
                           lines merge).
  --help                   Show this message and exit.
```

Tips:
* `--pitch` sets the overall scale: smaller pitch means more turns, more detail and a longer plot. It is measured on the resized image (`--max_size`), so the spiral has about `shorter side / (2 * pitch)` turns: ~53 for `coffee.jpg` at the defaults.
* On paper, the distance between turns is about `circle diameter * pitch / shorter side of the resized image`: for `coffee.jpg` (resized to 800x533) drawn as an 18 cm circle that is 18 cm * 5 / 533 = 1.7 mm. Keep it at least 2-3 pen widths so that the squiggles in dark areas don't merge into a blot.
* A shorter `--wavelength` gives more contrast (more ink in dark areas) but more points; at the default `pitch / 2` a black area gets about 3.7 times as much line as a white one.
* `--gamma` above 1 keeps mid-tones lighter; below 1 makes them darker.
* With `--cmyk`, the four inks' spirals interleave, so together they draw four times as many turns. With `--pen`, each ink's turns are therefore 8 pen widths apart (4 without `--cmyk`), so that the combined turns are 2 pen widths apart; at 4 per ink they would close the paper off. `circles_img --cmyk` does the same.
* By default the result is one continuous line inside the inscribed circle; `--cover` fills the whole rectangle but cuts the spiral into several lines at the image border.
* The line has many points in light areas, where it is nearly straight; `linesimplify` reduces them without visible change (for `coffee.jpg` on A4: from 140k to 36k segments).
* Transparent pixels (e.g. in an RGBA png) get no squiggle, as if they were white.
* For colour, draw one spiral per separated channel image into separate layers, as in the CMYK example for `flow_img` above (e.g. `spiral_img -l 1 C.jpg spiral_img -l 2 M.jpg ...`).

## TSP art

`tsp_img` draws the image as one continuous line that never crosses itself, like a scribble made without lifting the pen ("TSP art", after the travelling salesman problem):

1. Points are spread over the image, denser where it is darker (weighted Voronoi stippling, Secord 2002). The density follows the *square* of the darkness, so that the amount of line drawn, not just the number of points, follows the image tone.
2. A short path through all points is found: points in Hilbert-curve order, then improved with 2-opt moves until no move makes it shorter. This also removes the crossings.
3. The closed loop is cut at its longest edge, leaving an open line.

```bash
$ vpype tsp_img examples/coffee.jpg write coffee_tsp.svg show
```

<img src="examples/coffee_tsp.png" width="300" />

It takes a few seconds for the default 15000 points, most of it in the stippling. The 2-opt step is compiled with `numba` when installed (`[fast]` or `[all]`), about 10x faster; the result is the same without it.

More examples:
```bash
# more detail (a longer plot)
$ vpype tsp_img -n 30000 photo.jpg write out.svg

# reproducible: the same seed gives the same line
$ vpype tsp_img -s 42 photo.jpg write out.svg

# colour: one line per CMYK ink, each through its own stipple points
$ vpype tsp_img --cmyk photo.jpg write --layer-label "Pen%%d" out.svg

# ready to plot: 19 cm wide (A4 minus 1 cm margins) for a 0.3 mm pen, centred on A4
$ vpype tsp_img --width 19cm --pen 0.3mm photo.jpg layout a4 write out.svg
```

Options:
```
Usage: vpype tsp_img [OPTIONS] FILENAME

  TSP art: one continuous line through stipple points.

  Points are placed with a density following the image darkness (weighted
  Voronoi stippling) and joined by a short, (almost) non-crossing path. The
  lines are in the coordinates of the input image.

Options:
  -n, --points NUMBER      Number of stipple points the line passes through.
                           More points: more detail and a longer plot.
                           Default: 15000, or with --pen as many as put the
                           points in black areas 2 pen widths apart.
  -i, --iterations NUMBER  Stippling (Lloyd) iterations: more iterations
                           spread the points more evenly, but take longer.
                           [default: 30]
  -g, --gamma NUMBER       Darkness is raised to this power: >1 lightens mid-
                           tones, <1 darkens them.  [default: 1.0]
  --max_size LENGTH        The input image will be rescaled to have sides at
                           most max_size px  [default: 800]
  -s, --seed NUMBER        PRNG seed (overriding vpype seed)
  --cmyk                   Split the image into CMYK inks, each drawn as its
                           own line through its own stipple points, into
                           consecutively numbered, coloured layers starting
                           from `layer`.
  -l, --layer LID          Target layer or 'new'. With --cmyk, the first
                           (cyan) layer.
  --width LENGTH           Final width of the drawing (e.g. 20cm). Default:
                           the input image's width in pixels (1 px = 1/96 in).
  --pen LENGTH             Pen width at the final size (e.g. 0.3mm). Sets the
                           number of points for this pen. An explicit spacing
                           option still wins (with a warning if it would make
                           lines merge).
  --help                   Show this message and exit.
```

Tips:
* `--points` sets the level of detail. Areas with no darkness at all (pure white, or transparent pixels) get no points, so the line jumps across them with long straight segments.
* `--gamma` above 1 empties the light areas faster; below 1 fills them more.
* Fewer `--iterations` are faster but leave the points more clumped; 30 is plenty for most images.
* Without `--seed`, the result follows vpype's global seed (`vpype -s 42 tsp_img ...`).

## Squiggle lines

`squiggle_img` draws parallel lines that squiggle sideways where the image is dark: the same tone-to-squiggle mapping as `spiral_img`, on straight lines at any angle.

```bash
$ vpype squiggle_img examples/coffee.jpg write coffee_squiggle.svg show
```

<img src="examples/coffee_squiggle.png" width="300" />

With `--cmyk`, the image is split into cyan, magenta, yellow and black, each drawn in its own layer at its own angle (15, 75, 0 and 45 degrees, the screen angles of colour printing, which avoid moiré between the inks). Plot each layer with the matching pen:

```bash
$ vpype squiggle_img --cmyk examples/coffee.jpg write --layer-label "Pen%%d" coffee_squiggle_cmyk.svg show
```

<img src="examples/coffee_squiggle_cmyk.jpg" width="300" />

(a simulation of the four inks on paper)

More examples:
```bash
# finer, diagonal lines
$ vpype squiggle_img -p 3 --angle 45 photo.jpg write out.svg

# one continuous line: the lines joined back and forth
$ vpype squiggle_img --connect photo.jpg write out.svg

# ready to plot: 19 cm wide (A4 minus 1 cm margins) for a 0.3 mm pen, centred on A4, drop the redundant points
$ vpype squiggle_img --width 19cm --pen 0.3mm photo.jpg layout a4 linesimplify write out.svg
```

Options:
```
Usage: vpype squiggle_img [OPTIONS] FILENAME

  Squiggle lines: parallel lines that squiggle where the image is dark.

  The squiggle amplitude follows the image darkness. The lines are in the
  coordinates of the input image.

Options:
  -p, --pitch LENGTH       Distance between the lines (in pixels of the
                           resized image). Default: 5, or 4 pen widths with
                           --pen.
  -a, --amplitude NUMBER   Squiggle half-width in black areas, as a fraction
                           of half the pitch (1: touching the neighbouring
                           lines).  [default: 0.9]
  -w, --wavelength LENGTH  Squiggle wavelength along the line (in pixels of
                           the resized image). Default: half the pitch.
  --angle ANGLE            Direction of the lines (0: horizontal,
                           counterclockwise). With --cmyk, added to each ink's
                           screen angle.  [default: 0]
  -g, --gamma NUMBER       Darkness is raised to this power: >1 lightens mid-
                           tones, <1 darkens them.  [default: 1.0]
  --max_size LENGTH        The input image will be rescaled to have sides at
                           most max_size px  [default: 800]
  -c, --connect            Join the lines, alternating their direction, into a
                           single line per layer.
  --cmyk                   Split the image into CMYK inks, each drawn at its
                           own angle (C 15, M 75, Y 0, K 45 degrees) into
                           consecutively numbered layers starting from
                           `layer`.
  -l, --layer LID          Target layer or 'new'. With --cmyk, the first
                           (cyan) layer.
  --width LENGTH           Final width of the drawing (e.g. 20cm). Default:
                           the input image's width in pixels (1 px = 1/96 in).
  --pen LENGTH             Pen width at the final size (e.g. 0.3mm). Sets the
                           line spacing to 4 pen widths. An explicit spacing
                           option still wins (with a warning if it would make
                           lines merge).
  --help                   Show this message and exit.
```

Tips:
* `--pitch`, `--amplitude`, `--wavelength` and `--gamma` work as for `spiral_img` (see [Spiral halftone](#spiral-halftone)); the same rule of thumb gives the line spacing on paper.
* The lines have many points: ~270k for `coffee.jpg` at the defaults. `linesimplify` reduces them a lot (to ~69k on A4) without visible change.
* `--connect` adds short joining segments at the image border, which show on the plot; leave it off when pen lifts are not a problem.
* With `--cmyk`, `--angle` rotates all four screens together.

## Concentric circles

`circles_img` draws concentric rings that squiggle where the image is dark: the same tone-to-squiggle mapping as `spiral_img`, but as separate rings around a centre you can place anywhere, e.g. on a face or on the subject of the photo. Each ring holds a whole number of squiggle waves, so it closes without a seam.

```bash
$ vpype circles_img --center 0.65 0.55 --cover examples/coffee.jpg write coffee_circles.svg show
```

<img src="examples/coffee_circles.png" width="300" />

(rings centred on the cup, `--cover` to fill the frame)

More examples:
```bash
# rings around the image centre, whole rings only (a round picture)
$ vpype circles_img photo.jpg write out.svg

# finer rings
$ vpype circles_img -p 3 photo.jpg write out.svg

# colour: one set of rings per CMYK ink, each a quarter pitch further out
$ vpype circles_img --cmyk --width 19cm --pen 0.3mm photo.jpg write --layer-label "Pen%%d" out.svg

# ready to plot: 19 cm wide (A4 minus 1 cm margins) for a 0.3 mm pen, centred on A4, drop the redundant points
$ vpype circles_img --width 19cm --pen 0.3mm photo.jpg layout a4 linesimplify write out.svg
```

Options:
```
Usage: vpype circles_img [OPTIONS] FILENAME

  Concentric circles that squiggle where the image is dark.

  The squiggle amplitude follows the image darkness. The lines are in the
  coordinates of the input image.

Options:
  -p, --pitch LENGTH       Distance between the rings (in pixels of the
                           resized image). Default: 5, or 4 pen widths with
                           --pen (8 per ink with --cmyk).
  -a, --amplitude NUMBER   Squiggle half-width in black areas, as a fraction
                           of half the pitch (1: touching the neighbouring
                           rings).  [default: 0.9]
  -w, --wavelength LENGTH  Squiggle wavelength along the ring (in pixels of
                           the resized image), rounded to a whole number of
                           waves per ring. Default: half the pitch.
  --center X Y             Centre of the rings, as fractions of the image
                           width and height (0 0: top left, 1 1: bottom
                           right).  [default: 0.5, 0.5]
  -g, --gamma NUMBER       Darkness is raised to this power: >1 lightens mid-
                           tones, <1 darkens them.  [default: 1.0]
  --max_size LENGTH        The input image will be rescaled to have sides at
                           most max_size px  [default: 800]
  --cover                  Rings out to the farthest image corner, cut into
                           arcs at the image border, instead of only the whole
                           rings that fit inside the image.
  -c, --connect            Join the rings into one line with short radial
                           steps (not with --cover).
  --cmyk                   Split the image into CMYK inks, each drawn as its
                           own rings, a quarter pitch out from the previous
                           ink's, into consecutively numbered, coloured layers
                           starting from `layer`.
  -l, --layer LID          Target layer or 'new'. With --cmyk, the first
                           (cyan) layer.
  --width LENGTH           Final width of the drawing (e.g. 20cm). Default:
                           the input image's width in pixels (1 px = 1/96 in).
  --pen LENGTH             Pen width at the final size (e.g. 0.3mm). Sets the
                           ring spacing to 4 pen widths. An explicit spacing
                           option still wins (with a warning if it would make
                           lines merge).
  --help                   Show this message and exit.
```

Tips:
* `--pitch`, `--amplitude`, `--wavelength` and `--gamma` work as for `spiral_img` (see [Spiral halftone](#spiral-halftone)); the same rule of thumb gives the ring spacing on paper.
* `--center` is given as fractions of the image: `0.5 0.5` is the middle, `0 0` the top-left corner. Without `--cover`, only whole rings that fit inside the image are drawn, so an off-centre centre gives a smaller round picture; add `--cover` to fill the frame.
* Each ring is a separate line, so the pen lifts between rings. `--connect` joins them with short radial steps into one line, but the steps line up into a visible ray from the centre; for a single line without it, use `spiral_img`.
* `linesimplify` reduces the points a lot (for `coffee.jpg` on A4: from 139k to 36k segments) without visible change.

## Waves

`waves_img` draws horizontal lines that rise where the image is dark, like a mountain range or the cover of Joy Division's *Unknown Pleasures* (a "joy plot"). Each line follows one image row. The lines are drawn from the front (bottom) to the back, and the parts of a line that fall behind the lines in front of it are hidden, so dark areas look like solid relief.

```bash
$ vpype waves_img examples/coffee.jpg write coffee_waves.svg show
```

<img src="examples/coffee_waves.png" width="300" />

More examples:
```bash
# fewer, taller waves
$ vpype waves_img -p 8 -h 10 photo.jpg write out.svg

# peaks for bright areas (e.g. a light subject on a dark background)
$ vpype waves_img -i photo.jpg write out.svg

# ready to plot: 19 cm wide (A4 minus 1 cm margins) for a 0.3 mm pen, centred on A4, drop the redundant points
$ vpype waves_img --width 19cm --pen 0.3mm photo.jpg layout a4 linesimplify write out.svg
```

Options:
```
Usage: vpype waves_img [OPTIONS] FILENAME

  Waves: horizontal lines pushed up where the image is dark.

  Like a mountain range or a "joy plot": each line follows an image row and
  hides the lines behind it. The lines are in the coordinates of the input
  image.

Options:
  -p, --pitch LENGTH        Distance between the lines (in pixels of the
                            resized image). Default: 6, or 4 pen widths with
                            --pen.
  -h, --height NUMBER       Largest rise of a line (in black areas), in
                            multiples of the pitch.  [default: 6.0]
  -g, --gamma NUMBER        Darkness is raised to this power: >1 lowers mid-
                            tone peaks, <1 raises them.  [default: 1.0]
  -i, --invert              Raise the lines in bright areas instead of dark
                            ones.
  --max_size LENGTH         The input image will be rescaled to have sides at
                            most max_size px  [default: 800]
  --occlude / --no_occlude  Hide the parts of lines that are behind the lines
                            in front of them.  [default: occlude]
  -l, --layer LID           Target layer or 'new'.
  --width LENGTH            Final width of the drawing (e.g. 20cm). Default:
                            the input image's width in pixels (1 px = 1/96
                            in).
  --pen LENGTH              Pen width at the final size (e.g. 0.3mm). Sets the
                            line spacing to 4 pen widths. An explicit spacing
                            option still wins (with a warning if it would make
                            lines merge).
  --help                    Show this message and exit.
```

Tips:
* `--height` is in multiples of `--pitch`: the default 6 lets a black area rise six lines high. Larger values give more dramatic relief and more hidden lines; with small values (below ~1) the lines hardly ever overlap.
* The baselines fill the image height minus room for the highest peaks, so the drawing stays inside the image while every image row is still sampled.
* Unlike the other commands, the waves show the image as relief rather than as tone: the amount of ink does not follow the darkness. They work best on images with clear shapes.
* `--no_occlude` draws every line in full, as see-through waves.
* `linesimplify` reduces the points a lot (for `coffee.jpg` on A4: from 65k to 7k segments) without visible change.

## Circle halftone

`halftone_img` draws a newspaper-style halftone: one dot per cell of a grid, sized by the darkness averaged over the cell. By default the dots are filled, drawn as a small spiral that ends in a full circle, and the dot *area* follows the darkness, so the amount of ink follows the image tone.

```bash
$ vpype halftone_img examples/coffee.jpg write coffee_halftone.svg show
```

<img src="examples/coffee_halftone.png" width="300" />

With `--cmyk`, the image is split into cyan, magenta, yellow and black, each in its own layer on its own screen angle (15, 75, 0 and 45 degrees), as in colour printing. Plot each layer with the matching pen:

```bash
$ vpype halftone_img --cmyk examples/coffee.jpg write --layer-label "Pen%%d" coffee_halftone_cmyk.svg show
```

<img src="examples/coffee_halftone_cmyk.jpg" width="300" />

(a simulation of the four inks on paper)

More examples:
```bash
# larger dots on a hexagonal grid
$ vpype halftone_img -p 12 --grid hex photo.jpg write out.svg

# outline circles instead of filled dots
$ vpype halftone_img --style circle photo.jpg write out.svg

# ready to plot: 19 cm wide (A4 minus 1 cm margins) for a 0.3 mm pen, centred on A4, order the dots to shorten pen travel
$ vpype halftone_img --width 19cm --pen 0.3mm photo.jpg layout a4 linesort write out.svg
```

Options:
```
Usage: vpype halftone_img [OPTIONS] FILENAME

  Circle halftone: dots on a grid, sized by the image darkness.

  Like newspaper printing. The lines are in the coordinates of the input
  image.

Options:
  -p, --pitch LENGTH       Distance between dot centres (in pixels of the
                           resized image). Default: 8, or 8 pen widths with
                           --pen.
  --style [spiral|circle]  spiral: filled dots (a small spiral), dot area ~
                           darkness. circle: outline circles, radius ~
                           darkness.  [default: spiral]
  -f, --fill_pitch LENGTH  Distance between the turns of the spiral filling a
                           dot (in pixels of the resized image); about the pen
                           width at the final size. Default: pitch / 8, or 1
                           pen width with --pen.
  --angle ANGLE            Screen angle (counterclockwise). With --cmyk, the
                           default keeps the standard ink angles and other
                           values rotate all four screens.  [default: 45]
  --grid [square|hex]      Dot grid.  [default: square]
  -g, --gamma NUMBER       Darkness is raised to this power: >1 lightens mid-
                           tones, <1 darkens them.  [default: 1.0]
  --max_size LENGTH        The input image will be rescaled to have sides at
                           most max_size px  [default: 800]
  --cmyk                   Split the image into CMYK inks, each drawn on its
                           own screen angle (C 15, M 75, Y 0, K 45 degrees)
                           into consecutively numbered layers starting from
                           `layer`.
  -l, --layer LID          Target layer or 'new'. With --cmyk, the first
                           (cyan) layer.
  --width LENGTH           Final width of the drawing (e.g. 20cm). Default:
                           the input image's width in pixels (1 px = 1/96 in).
  --pen LENGTH             Pen width at the final size (e.g. 0.3mm). Sets the
                           dot spacing to 8 pen widths and the fill to 1. An
                           explicit spacing option still wins (with a warning
                           if it would make lines merge).
  --help                   Show this message and exit.
```

Tips:
* Set `--fill_pitch` to about your pen width at the final size, so that the filled dots come out solid without wasting ink. For `coffee.jpg` (resized to 800x533) on A4 with a 1 cm margin, 1 px of the resized image is about 0.24 mm, so the default `pitch / 8` = 1 suits a 0.25 mm fineliner. Simpler: give `--width` and `--pen`, which set both the dot spacing and the fill for your pen (see [Final size and pen width](#final-size-and-pen-width)).
* Every dot is a separate line, so the pen lifts thousands of times. vpype's `linesort` orders them to shorten the travel between dots (for `coffee.jpg` on A4: less than half the pen-up distance).
* `--style circle` draws outlines whose radius follows the darkness. The rings cover less of the paper, so this style is lighter and more graphic than the filled dots.
* Very light cells get no dot at all (below 10% of the full dot size).
* `--angle 45` (the default) is the classic screen angle: the eye notices the dot rows least along the diagonal.

## Hilbert curve halftone

`hilbert_img` draws the image as one continuous line along a Hilbert curve, a maze-like space-filling curve that folds more finely where the image is darker. The pen never lifts, and the line never crosses itself.

```bash
$ vpype hilbert_img examples/coffee.jpg write coffee_hilbert.svg show
```

<img src="examples/coffee_hilbert.png" width="300" />

How it works:
1. The image is split into a row of near-square tiles (a column for portrait images), each covered by a Hilbert curve stretched to fit. Each tile's curve ends where the next one starts, so together they form one line.
2. The curve's cells are subdivided where the image is dark: the line spacing in a cell is about `pitch / darkness`, so the amount of line follows the image tone.
3. Halving a cell doubles its line density, so cell sizes come in steps of 2. Where the ideal size lies in between, the split decisions are spread along the curve (error diffusion, as in Riemersma dithering), so the *average* density still matches the darkness and mid-tones come out smooth.

More examples:
```bash
# coarser: fewer, larger folds
$ vpype hilbert_img -p 3 photo.jpg write out.svg

# finer in the highlights: limit the largest cells
$ vpype hilbert_img -m 12 photo.jpg write out.svg

# colour: one curve per CMYK ink, the grids shifted by half a cell so the curves stay apart
$ vpype hilbert_img --cmyk photo.jpg write --layer-label "Pen%%d" out.svg

# ready to plot: 19 cm wide (A4 minus 1 cm margins) for a 0.3 mm pen, centred on A4
$ vpype hilbert_img --width 19cm --pen 0.3mm photo.jpg layout a4 write out.svg
```

Options:
```
Usage: vpype hilbert_img [OPTIONS] FILENAME

  Hilbert curve halftone: one line that folds more finely where it is dark.

  An adaptive Hilbert curve: the cells it runs through are smaller where the
  image is darker. The lines are in the coordinates of the input image.

Options:
  -p, --pitch LENGTH     Line spacing in black areas (in pixels of the resized
                         image); lighter areas get proportionally wider
                         spacing. Default: 1.5, or 1.5 pen widths with --pen.
  -m, --max_cell LENGTH  Largest cell size, used in white areas (in pixels of
                         the resized image). Default: 16 * pitch.
  -g, --gamma NUMBER     Darkness is raised to this power: >1 lightens mid-
                         tones, <1 darkens them.  [default: 1.0]
  --max_size LENGTH      The input image will be rescaled to have sides at
                         most max_size px  [default: 800]
  --cmyk                 Split the image into CMYK inks, each drawn as its own
                         curve, shifted by half a cell from the others, into
                         consecutively numbered, coloured layers starting from
                         `layer`.
  -l, --layer LID        Target layer or 'new'. With --cmyk, the first (cyan)
                         layer.
  --width LENGTH         Final width of the drawing (e.g. 20cm). Default: the
                         input image's width in pixels (1 px = 1/96 in).
  --pen LENGTH           Pen width at the final size (e.g. 0.3mm). Sets the
                         black-area spacing to 1.5 pen widths. An explicit
                         spacing option still wins (with a warning if it would
                         make lines merge).
  --help                 Show this message and exit.
```

Tips:
* `--pitch` is the line spacing in black areas. For `coffee.jpg` on A4 with a 1 cm margin, the default 1.5 px is about 0.36 mm, so use a fine pen (0.1-0.2 mm) or a larger `--pitch`, or give `--width` and `--pen` to set the spacing for your pen (see [Final size and pen width](#final-size-and-pen-width)).
* `--max_cell` sets how open the white areas are; smaller values keep more of the curve's maze structure visible in the highlights.
* Non-square images are covered by slightly stretched curves (at most 1.5:1 for any aspect ratio), so the folds can be a little wider than tall or the other way round.
* The line is made of short right-angled steps; `linesimplify` reduces it only a little (for `coffee.jpg` on A4: from 75k to 68k segments).

## Contour lines

`contour_img` draws the lines of a topographic map, reading the image as a height map where dark is high. The darkness is cut at `--levels` evenly spaced levels, and each cut is traced with marching squares; the lines pass between pixels where the darkness crosses the level exactly, so they are smooth rather than stepped. Dark and bright spots give closed loops, and the lines that reach the image border end there.

At a sharp edge every level falls on nearly the same spot, which would plot as a solid band of ink. As a map leaves out contours on a cliff, the levels are drawn from the lightest, and the parts of a line closer than `--min_sep` to a lighter level's line are left out: an edge plots as a few distinct lines.

```bash
$ vpype contour_img -n 12 -b 4 examples/coffee.jpg write coffee_contour.svg show
```

<img src="examples/coffee_contour.png" width="300" />

More examples:
```bash
# more levels: closer lines in gradients, more detail
$ vpype contour_img -n 20 photo.jpg write out.svg

# each CMYK ink traced on its own, one coloured layer per ink
$ vpype contour_img --cmyk photo.jpg write --layer-label "Pen%%d" out.svg

# ready to plot: 19 cm wide (A4 minus 1 cm margins) for a 0.3 mm pen, centred on A4, sorted to cut pen-up travel
$ vpype contour_img --width 19cm --pen 0.3mm photo.jpg layout a4 linesimplify linesort write out.svg
```

Options:
```
Usage: vpype contour_img [OPTIONS] FILENAME

  Contour lines: topographic-map lines of equal brightness.

  The image is read as a height map (dark = high) and cut at evenly spaced
  levels. The lines are in the coordinates of the input image.

Options:
  -n, --levels NUMBER      Number of darkness levels, evenly spaced between
                           white and black; one line where the image crosses
                           each level.  [default: 8]
  -b, --blur NUMBER        Smoothing of the image before tracing (Gaussian
                           sigma, in pixels of the resized image): larger
                           values give fewer, rounder lines.  [default: 2.0]
  -m, --min_length LENGTH  Drop lines shorter than this (in pixels of the
                           resized image). Default: 10, or 8 pen widths with
                           --pen.
  -s, --min_sep LENGTH     Leave out the parts of lines closer than this to a
                           lighter level's line (in pixels of the resized
                           image), so that sharp edges do not plot as a solid
                           band; 0 keeps every line. Default: 1.5, or 1.5 pen
                           widths with --pen.
  -g, --gamma NUMBER       Darkness is raised to this power: >1 moves the
                           levels towards the dark tones, <1 towards the light
                           ones.  [default: 1.0]
  --max_size LENGTH        The input image will be rescaled to have sides at
                           most max_size px  [default: 800]
  --cmyk                   Split the image into CMYK inks, each traced on its
                           own, into consecutively numbered, coloured layers
                           starting from `layer`.
  -l, --layer LID          Target layer or 'new'. With --cmyk, the first
                           (cyan) layer.
  --width LENGTH           Final width of the drawing (e.g. 20cm). Default:
                           the input image's width in pixels (1 px = 1/96 in).
  --pen LENGTH             Pen width at the final size (e.g. 0.3mm). Sets
                           --min_sep to 1.5 pen widths and --min_length to 8.
                           An explicit spacing option still wins (with a
                           warning if it would make lines merge).
  --help                   Show this message and exit.
```

Tips:
* `--blur` decides how much of the image texture becomes lines. The default (2) keeps fine detail, and with it the grain of wood, skin or paper; 4 to 8 leaves the main shapes, as in the example above.
* Like a real map, the lines are close together where the brightness changes quickly and far apart in smooth gradients, so the amount of ink does not follow the tone: the drawing shows shapes and gradients rather than shading.
* Give `--pen` (or set `--min_sep` to about 1.5 pen widths in resized-image pixels) so that edges don't merge into blots; `-s 0` keeps every line. Check the result with `pen_preview` before plotting.
* `--min_length` drops the small loops that noise leaves around single specks; raise it for a cleaner drawing.
* `--gamma` moves the levels: above 1 they crowd into the dark tones, below 1 into the light ones.

## Development

Install from a clone in editable mode, with the test dependencies:
```bash
$ pip install -e '.[all,test]'
```

Or, with [uv](https://docs.astral.sh/uv/), create a project-local environment (`.venv`, uv downloads the Python version if needed):
```bash
$ uv venv --python 3.12
$ uv pip install -e '.[all,test]'
```
Then either activate it (`source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows) or prefix commands with `uv run`, e.g. `uv run pytest tests` or `uv run vpype flow_img examples/coffee.jpg show`.
If `hnswlib` fails to build (it needs a C++ compiler), install `'.[fast,test]'` instead; it is only needed for `--hnsw_searcher`.

The `flow_img`, `spiral_img`, `tsp_img`, `squiggle_img`, `circles_img`, `waves_img`, `halftone_img`, `hilbert_img`, `pen_preview` and `imager_gui` commands are defined in `vpype_flow_imager/cli.py`, which vpype imports on every command; it only imports click and vpype, and loads the drawing code (`vpype_flow_imager.py` with numba, OpenCV, ...; `spiral.py`; `tsp.py`; `squiggle.py`; `circles.py`; `waves.py`; `halftone.py`; `hilbert.py`; `preview.py`; `gui.py` and `gui_window.py`, the latter with PySide6) only when a command runs. Those seven commands share `imaging.py`: image loading, resizing, the darkness map, the CMYK split and adding the paths to the document (`SourceImage`). Keep heavy imports out of it. After changing the plugin entry points in `pyproject.toml`, reinstall (`pip install -e .`) so that vpype finds them. The tests also run on GitHub Actions for every push and pull request (`.github/workflows/tests.yml`).

Run the tests:
```bash
$ pytest tests
```
The regression tests compare seeded output against references in `tests/data/` made with an exact brute-force searcher, for every searcher, with and without `numba`, and with parallel layers. They allow a billionth of a pixel, because other platforms' maths libraries can round the last bit differently (the references were made on Windows); runs compared on the same machine must match exactly. If you change the output on purpose, regenerate the references with `python benchmarks/make_reference.py [config ...]`.

Measure the speed (per stage, per configuration and searcher):
```bash
$ python benchmarks/bench.py -s grid
```

## License

GNU GPLv3. See the [LICENSE](LICENSE) file for details.
Example coffee photo by [jannoon028](https://www.freepik.com/free-photo/cup-coffee-viewed-from_992559.htm)
Kd-tree searcher CC0 from [Python-KD-Tree](https://github.com/Vectorized/Python-KD-Tree).
The vectorised simplex noise is a port of the 2D noise from [opensimplex](https://github.com/lmas/opensimplex) (MIT).

