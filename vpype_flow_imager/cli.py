"""The `flow_img` vpype command.

vpype imports every plugin on every command, so this module imports only click and
vpype. The drawing code and its heavy dependencies (numba, OpenCV, ...) are loaded
when `flow_img` actually runs.
"""
import click
import vpype_cli


def size_options(pen_note):
    """--width and --pen, shared by all commands. pen_note says what --pen sets."""
    def decorate(f):
        f = click.option(
            "--pen", type=vpype_cli.LengthType(), default=None,
            help="Pen width at the final size (e.g. 0.3mm). " + pen_note + " An "
                 "explicit spacing option still wins (with a warning if it would make "
                 "lines merge).")(f)
        f = click.option(
            "--width", type=vpype_cli.LengthType(), default=None,
            help="Final width of the drawing (e.g. 20cm). Default: the input image's "
                 "width in pixels (1 px = 1/96 in).")(f)
        return f
    return decorate


@click.command("flow_img", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-fi",
    "--flow_image",
    type=vpype_cli.PathType(exists=True),
    help="An image to use for the flow field. X and Y components of the flow vector "
         "are encoded in the red and green channels, as in a normal map. "
         "Must be the same size as the main input image. It might work if they have "
         "exactly the same aspect ratio.",
)
@click.option(
    "-nc",
    "--noise_coeff",
    default=0.001,
    type=vpype_cli.FloatType(),
    help=("Simplex noise coordinate multiplier. "
          "The smaller, the smoother the flow field."),
)
@click.option(
    "-nf",
    "--n_fields",
    default=1,
    type=vpype_cli.IntegerType(),
    help="Number of rotated copies of the flow field",
)
@click.option(
    "-ms",
    "--min_sep",
    default=None,
    type=vpype_cli.LengthType(),
    help="Minimum flowline separation, in dark areas (in pixels of the resized "
         "image). Default: 0.8, or 1.5 pen widths with --pen.",
)
@click.option(
    "-Ms",
    "--max_sep",
    default=None,
    type=vpype_cli.LengthType(),
    help="Maximum flowline separation, in light areas (in pixels of the resized "
         "image). Default: 10, or 12.5 * the minimum separation with --pen.",
)
@click.option(
    "-ml",
    "--min_length",
    default=0,
    type=vpype_cli.LengthType(),
    help="Minimum flowline length",
)
@click.option(
    "-Ml",
    "--max_length",
    default=40,
    type=vpype_cli.LengthType(),
    help="Maximum flowline length",
)
@click.option(
    "--max_size",
    default=800,
    type=vpype_cli.LengthType(),
    help="The input image will be rescaled to have sides at most max_size px",
)
@click.option(
    "--search_ef",
    "-ef",
    default=50,
    type=vpype_cli.IntegerType(),
    help="HNSWlib search ef (higher -> more accurate, but slower). "
         "Only used with --hnsw_searcher",
)
@click.option(
    "-s", "--seed", type=vpype_cli.IntegerType(), help="PRNG seed (overriding vpype seed)"
)
@click.option(
    "-fs", "--flow_seed", type=vpype_cli.IntegerType(),
    help="Flow field PRNG seed (overriding the main `--seed`)"
)
@click.option(
    "-tf", "--test_frequency", type=vpype_cli.FloatType(), default=2,
    help="Number of separation tests per current flowline separation",
)
@click.option(
    "-f", "--field_type",
    type=vpype_cli.ChoiceType(['noise', 'curl_noise'], case_sensitive=False),
    help="flow field type [default: noise]")
@click.option(
    "--transparent_val", type=click.IntRange(0, 255), default=127,
    help="Value to replace transparent pixels")
@click.option(
    "-tm", "--transparent_mask", is_flag=True,
    help="Remove lines from transparent parts of the source image.")
@click.option(
    "-efm", "--edge_field_multiplier", type=vpype_cli.FloatType(), default=None,
    help="flow along image edges")
@click.option(
    "-dfm", "--dark_field_multiplier", type=vpype_cli.FloatType(), default=None,
    help="flow swirling around dark image areas")
@click.option(
    "-kdt", "--kdtree_searcher", is_flag=True,
    help="Use the pure-Python kd-tree nearest neighbor search (exact, but much slower "
         "than the default grid searcher)")
@click.option(
    "-hnsw", "--hnsw_searcher", is_flag=True,
    help="Use approximate nearest neighbor search with hnswlib (the default before "
         "version 1.1; use it to reproduce drawings made with older versions)")
@click.option(
    "--no_jit", is_flag=True,
    help="Do not use the numba-compiled tracer even if numba is installed "
         "(the result is the same, just slower)")
@click.option(
    "-j", "--jobs", type=vpype_cli.IntegerType(), default=1,
    help="Number of layers (with --cmyk) to draw in parallel processes; 0 for one "
         "per layer, at most the number of CPU cores. Starting a process takes "
         "longer than drawing a layer, so this is usually slower than the default; "
         "it may help on machines with many cores. The result is the same for any "
         "value.")
@click.option(
    "--cmyk", is_flag=True,
    help="Split image to CMYK and process each channel separately.  The results are in consecutively numbered layers, starting from `layer`.  See --jobs to draw the channels in parallel.")
@click.option(
    "--rotate", type=vpype_cli.FloatType(), default=0, metavar='DEGREES',
    help="rotate the flow field")
@click.option(
        "-l",
        "--layer",
        type=vpype_cli.LayerType(accept_new=True),
        default=None,
        help="Target layer or 'new'.  When CMYK enabled, this indicates the first (cyan) layer.",
    )
@size_options("Sets the flowline separation in pen widths.")
@vpype_cli.global_processor
def vpype_flow_imager(document, **kwargs):
    """
    Generate flowline representation from an image.

    The generated flowlines are in the coordinates of the input image,
    resized to have dimensions at most `--max_size` pixels.
    """
    from .vpype_flow_imager import flow_img
    return flow_img(document, **kwargs)


vpype_flow_imager.help_group = "Plugins"


@click.command("spiral_img", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-p", "--pitch", default=None, type=vpype_cli.LengthType(),
    help="Distance between the turns of the spiral (in pixels of the resized image). "
         "Default: 5, or 4 pen widths with --pen (8 per ink with --cmyk).")
@click.option(
    "-a", "--amplitude", default=0.9, type=vpype_cli.FloatType(),
    help="Squiggle half-width in black areas, as a fraction of half the pitch "
         "(1: touching the neighbouring turns).")
@click.option(
    "-w", "--wavelength", default=None, type=vpype_cli.LengthType(),
    help="Squiggle wavelength along the line (in pixels of the resized image). "
         "Default: half the pitch.")
@click.option(
    "-g", "--gamma", default=1.0, type=vpype_cli.FloatType(),
    help="Darkness is raised to this power: >1 lightens mid-tones, <1 darkens them.")
@click.option(
    "--max_size", default=800, type=vpype_cli.LengthType(),
    help="The input image will be rescaled to have sides at most max_size px")
@click.option(
    "-c", "--cover", is_flag=True,
    help="Extend the spiral to the image corners, cut at the image border (several "
         "lines), instead of a single line inside the inscribed circle.")
@click.option(
    "--cmyk", is_flag=True,
    help="Split the image into CMYK inks, each drawn as its own spiral, a quarter turn from the previous one, into consecutively "
         "numbered, coloured layers starting from `layer`.")
@click.option(
    "-l", "--layer", type=vpype_cli.LayerType(accept_new=True), default=None,
    help="Target layer or 'new'. With --cmyk, the first (cyan) layer.")
@size_options("Sets the turn spacing to 4 pen widths.")
@vpype_cli.global_processor
def spiral_img(document, **kwargs):
    """
    Single-line spiral halftone of an image.

    One Archimedean spiral from the image centre, squiggling more where the image
    is darker. The lines are in the coordinates of the input image.
    """
    from .spiral import spiral_img as run
    return run(document, **kwargs)


spiral_img.help_group = "Plugins"


@click.command("tsp_img", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-n", "--points", default=None, type=vpype_cli.IntegerType(),
    help="Number of stipple points the line passes through. More points: more "
         "detail and a longer plot. Default: 15000, or with --pen as many as put "
         "the points in black areas 2 pen widths apart.")
@click.option(
    "-i", "--iterations", default=30, type=vpype_cli.IntegerType(),
    help="Stippling (Lloyd) iterations: more iterations spread the points more "
         "evenly, but take longer.")
@click.option(
    "-g", "--gamma", default=1.0, type=vpype_cli.FloatType(),
    help="Darkness is raised to this power: >1 lightens mid-tones, <1 darkens them.")
@click.option(
    "--max_size", default=800, type=vpype_cli.LengthType(),
    help="The input image will be rescaled to have sides at most max_size px")
@click.option(
    "-s", "--seed", type=vpype_cli.IntegerType(),
    help="PRNG seed (overriding vpype seed)")
@click.option(
    "--cmyk", is_flag=True,
    help="Split the image into CMYK inks, each drawn as its own line through its own stipple points, into consecutively "
         "numbered, coloured layers starting from `layer`.")
@click.option(
    "-l", "--layer", type=vpype_cli.LayerType(accept_new=True), default=None,
    help="Target layer or 'new'. With --cmyk, the first (cyan) layer.")
@size_options("Sets the number of points for this pen.")
@vpype_cli.global_processor
def tsp_img(document, **kwargs):
    """
    TSP art: one continuous line through stipple points.

    Points are placed with a density following the image darkness (weighted
    Voronoi stippling) and joined by a short, (almost) non-crossing path. The
    lines are in the coordinates of the input image.
    """
    from .tsp import tsp_img as run
    return run(document, **kwargs)


tsp_img.help_group = "Plugins"


@click.command("squiggle_img", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-p", "--pitch", default=None, type=vpype_cli.LengthType(),
    help="Distance between the lines (in pixels of the resized image). Default: 5, "
         "or 4 pen widths with --pen.")
@click.option(
    "-a", "--amplitude", default=0.9, type=vpype_cli.FloatType(),
    help="Squiggle half-width in black areas, as a fraction of half the pitch "
         "(1: touching the neighbouring lines).")
@click.option(
    "-w", "--wavelength", default=None, type=vpype_cli.LengthType(),
    help="Squiggle wavelength along the line (in pixels of the resized image). "
         "Default: half the pitch.")
@click.option(
    "--angle", default=0, type=vpype_cli.AngleType(),
    help="Direction of the lines (0: horizontal, counterclockwise). With --cmyk, "
         "added to each ink's screen angle.")
@click.option(
    "-g", "--gamma", default=1.0, type=vpype_cli.FloatType(),
    help="Darkness is raised to this power: >1 lightens mid-tones, <1 darkens them.")
@click.option(
    "--max_size", default=800, type=vpype_cli.LengthType(),
    help="The input image will be rescaled to have sides at most max_size px")
@click.option(
    "-c", "--connect", is_flag=True,
    help="Join the lines, alternating their direction, into a single line per layer.")
@click.option(
    "--cmyk", is_flag=True,
    help="Split the image into CMYK inks, each drawn at its own angle (C 15, M 75, "
         "Y 0, K 45 degrees) into consecutively numbered layers starting from "
         "`layer`.")
@click.option(
    "-l", "--layer", type=vpype_cli.LayerType(accept_new=True), default=None,
    help="Target layer or 'new'. With --cmyk, the first (cyan) layer.")
@size_options("Sets the line spacing to 4 pen widths.")
@vpype_cli.global_processor
def squiggle_img(document, **kwargs):
    """
    Squiggle lines: parallel lines that squiggle where the image is dark.

    The squiggle amplitude follows the image darkness. The lines are in the
    coordinates of the input image.
    """
    from .squiggle import squiggle_img as run
    return run(document, **kwargs)


squiggle_img.help_group = "Plugins"


@click.command("circles_img", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-p", "--pitch", default=None, type=vpype_cli.LengthType(),
    help="Distance between the rings (in pixels of the resized image). Default: 5, "
         "or 4 pen widths with --pen (8 per ink with --cmyk).")
@click.option(
    "-a", "--amplitude", default=0.9, type=vpype_cli.FloatType(),
    help="Squiggle half-width in black areas, as a fraction of half the pitch "
         "(1: touching the neighbouring rings).")
@click.option(
    "-w", "--wavelength", default=None, type=vpype_cli.LengthType(),
    help="Squiggle wavelength along the ring (in pixels of the resized image), "
         "rounded to a whole number of waves per ring. Default: half the pitch.")
@click.option(
    "--center", nargs=2, default=(0.5, 0.5), type=vpype_cli.FloatType(),
    metavar="X Y",
    help="Centre of the rings, as fractions of the image width and height "
         "(0 0: top left, 1 1: bottom right).")
@click.option(
    "-g", "--gamma", default=1.0, type=vpype_cli.FloatType(),
    help="Darkness is raised to this power: >1 lightens mid-tones, <1 darkens them.")
@click.option(
    "--max_size", default=800, type=vpype_cli.LengthType(),
    help="The input image will be rescaled to have sides at most max_size px")
@click.option(
    "--cover", is_flag=True,
    help="Rings out to the farthest image corner, cut into arcs at the image "
         "border, instead of only the whole rings that fit inside the image.")
@click.option(
    "-c", "--connect", is_flag=True,
    help="Join the rings into one line with short radial steps (not with --cover).")
@click.option(
    "--cmyk", is_flag=True,
    help="Split the image into CMYK inks, each drawn as its own rings, a quarter pitch out from the previous ink's, into consecutively "
         "numbered, coloured layers starting from `layer`.")
@click.option(
    "-l", "--layer", type=vpype_cli.LayerType(accept_new=True), default=None,
    help="Target layer or 'new'. With --cmyk, the first (cyan) layer.")
@size_options("Sets the ring spacing to 4 pen widths.")
@vpype_cli.global_processor
def circles_img(document, **kwargs):
    """
    Concentric circles that squiggle where the image is dark.

    The squiggle amplitude follows the image darkness. The lines are in the
    coordinates of the input image.
    """
    from .circles import circles_img as run
    return run(document, **kwargs)


circles_img.help_group = "Plugins"


@click.command("waves_img", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-p", "--pitch", default=None, type=vpype_cli.LengthType(),
    help="Distance between the lines (in pixels of the resized image). Default: 6, "
         "or 4 pen widths with --pen.")
@click.option(
    "-h", "--height", default=6.0, type=vpype_cli.FloatType(),
    help="Largest rise of a line (in black areas), in multiples of the pitch.")
@click.option(
    "-g", "--gamma", default=1.0, type=vpype_cli.FloatType(),
    help="Darkness is raised to this power: >1 lowers mid-tone peaks, <1 raises them.")
@click.option(
    "-i", "--invert", is_flag=True,
    help="Raise the lines in bright areas instead of dark ones.")
@click.option(
    "--max_size", default=800, type=vpype_cli.LengthType(),
    help="The input image will be rescaled to have sides at most max_size px")
@click.option(
    "--occlude/--no_occlude", default=True,
    help="Hide the parts of lines that are behind the lines in front of them.")
@click.option(
    "-l", "--layer", type=vpype_cli.LayerType(accept_new=True), default=None,
    help="Target layer or 'new'.")
@size_options("Sets the line spacing to 4 pen widths.")
@vpype_cli.global_processor
def waves_img(document, **kwargs):
    """
    Waves: horizontal lines pushed up where the image is dark.

    Like a mountain range or a "joy plot": each line follows an image row and
    hides the lines behind it. The lines are in the coordinates of the input
    image.
    """
    from .waves import waves_img as run
    return run(document, **kwargs)


waves_img.help_group = "Plugins"


@click.command("halftone_img", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-p", "--pitch", default=None, type=vpype_cli.LengthType(),
    help="Distance between dot centres (in pixels of the resized image). Default: "
         "8, or 8 pen widths with --pen.")
@click.option(
    "--style", type=click.Choice(["spiral", "circle"]), default="spiral",
    help="spiral: filled dots (a small spiral), dot area ~ darkness. circle: "
         "outline circles, radius ~ darkness.")
@click.option(
    "-f", "--fill_pitch", default=None, type=vpype_cli.LengthType(),
    help="Distance between the turns of the spiral filling a dot (in pixels of "
         "the resized image); about the pen width at the final size. Default: "
         "pitch / 8, or 1 pen width with --pen.")
@click.option(
    "--angle", default=45, type=vpype_cli.AngleType(),
    help="Screen angle (counterclockwise). With --cmyk, the default keeps the "
         "standard ink angles and other values rotate all four screens.")
@click.option(
    "--grid", type=click.Choice(["square", "hex"]), default="square",
    help="Dot grid.")
@click.option(
    "-g", "--gamma", default=1.0, type=vpype_cli.FloatType(),
    help="Darkness is raised to this power: >1 lightens mid-tones, <1 darkens them.")
@click.option(
    "--max_size", default=800, type=vpype_cli.LengthType(),
    help="The input image will be rescaled to have sides at most max_size px")
@click.option(
    "--cmyk", is_flag=True,
    help="Split the image into CMYK inks, each drawn on its own screen angle (C 15, "
         "M 75, Y 0, K 45 degrees) into consecutively numbered layers starting "
         "from `layer`.")
@click.option(
    "-l", "--layer", type=vpype_cli.LayerType(accept_new=True), default=None,
    help="Target layer or 'new'. With --cmyk, the first (cyan) layer.")
@size_options("Sets the dot spacing to 8 pen widths and the fill to 1.")
@vpype_cli.global_processor
def halftone_img(document, **kwargs):
    """
    Circle halftone: dots on a grid, sized by the image darkness.

    Like newspaper printing. The lines are in the coordinates of the input
    image.
    """
    from .halftone import halftone_img as run
    return run(document, **kwargs)


halftone_img.help_group = "Plugins"


@click.command("hilbert_img", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-p", "--pitch", default=None, type=vpype_cli.LengthType(),
    help="Line spacing in black areas (in pixels of the resized image); lighter "
         "areas get proportionally wider spacing. Default: 1.5, or 1.5 pen widths "
         "with --pen.")
@click.option(
    "-m", "--max_cell", default=None, type=vpype_cli.LengthType(),
    help="Largest cell size, used in white areas (in pixels of the resized "
         "image). Default: 16 * pitch.")
@click.option(
    "-g", "--gamma", default=1.0, type=vpype_cli.FloatType(),
    help="Darkness is raised to this power: >1 lightens mid-tones, <1 darkens them.")
@click.option(
    "--max_size", default=800, type=vpype_cli.LengthType(),
    help="The input image will be rescaled to have sides at most max_size px")
@click.option(
    "--cmyk", is_flag=True,
    help="Split the image into CMYK inks, each drawn as its own curve, shifted by half a cell from the others, into consecutively "
         "numbered, coloured layers starting from `layer`.")
@click.option(
    "-l", "--layer", type=vpype_cli.LayerType(accept_new=True), default=None,
    help="Target layer or 'new'. With --cmyk, the first (cyan) layer.")
@size_options("Sets the black-area spacing to 1.5 pen widths.")
@vpype_cli.global_processor
def hilbert_img(document, **kwargs):
    """
    Hilbert curve halftone: one line that folds more finely where it is dark.

    An adaptive Hilbert curve: the cells it runs through are smaller where the
    image is darker. The lines are in the coordinates of the input image.
    """
    from .hilbert import hilbert_img as run
    return run(document, **kwargs)


hilbert_img.help_group = "Plugins"


@click.command("contour_img", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-n", "--levels", default=8, type=vpype_cli.IntegerType(),
    help="Number of darkness levels, evenly spaced between white and black; one "
         "line where the image crosses each level.")
@click.option(
    "-b", "--blur", default=2.0, type=vpype_cli.FloatType(),
    help="Smoothing of the image before tracing (Gaussian sigma, in pixels of the "
         "resized image): larger values give fewer, rounder lines.")
@click.option(
    "-m", "--min_length", default=None, type=vpype_cli.LengthType(),
    help="Drop lines shorter than this (in pixels of the resized image). Default: "
         "10, or 8 pen widths with --pen.")
@click.option(
    "-s", "--min_sep", default=None, type=vpype_cli.LengthType(),
    help="Leave out the parts of lines closer than this to a lighter level's line "
         "(in pixels of the resized image), so that sharp edges do not plot as a "
         "solid band; 0 keeps every line. Default: 1.5, or 1.5 pen widths with --pen.")
@click.option(
    "-g", "--gamma", default=1.0, type=vpype_cli.FloatType(),
    help="Darkness is raised to this power: >1 moves the levels towards the dark "
         "tones, <1 towards the light ones.")
@click.option(
    "--max_size", default=800, type=vpype_cli.LengthType(),
    help="The input image will be rescaled to have sides at most max_size px")
@click.option(
    "--cmyk", is_flag=True,
    help="Split the image into CMYK inks, each traced on its own, into consecutively "
         "numbered, coloured layers starting from `layer`.")
@click.option(
    "-l", "--layer", type=vpype_cli.LayerType(accept_new=True), default=None,
    help="Target layer or 'new'. With --cmyk, the first (cyan) layer.")
@size_options("Sets --min_sep to 1.5 pen widths and --min_length to 8.")
@vpype_cli.global_processor
def contour_img(document, **kwargs):
    """
    Contour lines: topographic-map lines of equal brightness.

    The image is read as a height map (dark = high) and cut at evenly spaced
    levels. The lines are in the coordinates of the input image.
    """
    from .contour import contour_img as run
    return run(document, **kwargs)


contour_img.help_group = "Plugins"


@click.command("pen_preview", context_settings={'show_default': True})
@click.argument("output", type=click.Path(dir_okay=False))
@click.option(
    "--pen", type=vpype_cli.LengthType(), default=None,
    help="Pen width for layers that have none (the drawing commands' --pen, or "
         "vpype's penwidth, set one). Default: 0.3mm.")
@click.option(
    "--dpi", type=vpype_cli.IntegerType(), default=200,
    help="Resolution of the image.")
@vpype_cli.global_processor
def pen_preview(document, **kwargs):
    """
    Render the drawing to an image with real pen widths.

    Each layer is drawn with its pen width and colour, and overlapping inks mix
    like on paper, to judge how dark the plot will be. Writes OUTPUT (e.g.
    preview.png) and passes the drawing on unchanged.
    """
    from .preview import pen_preview as run
    return run(document, **kwargs)


pen_preview.help_group = "Plugins"


@click.command("imager_gui", context_settings={'show_default': True})
@click.argument("filename", type=vpype_cli.PathType(exists=True))
@click.option(
    "-c", "--command", "command", default="flow_img",
    type=click.Choice(["flow_img", "spiral_img", "tsp_img", "squiggle_img", "circles_img",
                       "waves_img", "halftone_img", "hilbert_img", "contour_img"]),
    help="The drawing command selected when the window opens.")
@click.option(
    "-l", "--layer", type=vpype_cli.LayerType(accept_new=True), default=None,
    help="Target layer or 'new'. With several layers (--cmyk), the first one.")
@vpype_cli.global_processor
def imager_gui(document, **kwargs):
    """
    Choose a drawing command and tune its parameters in a window.

    Shows the selected command's options next to vpype's viewer and redraws as
    they change. OK adds the drawing to the pipeline, as if the command had been
    typed instead (its command line is printed); Cancel leaves the pipeline
    unchanged. Needs vpype's viewer: pip install 'vpype[all]'.
    """
    from .gui import imager_gui as run
    return run(document, **kwargs)


imager_gui.help_group = "Plugins"
