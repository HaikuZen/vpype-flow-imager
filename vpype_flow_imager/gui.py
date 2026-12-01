"""imager_gui: choose a drawing command and tune its parameters in a window.

The window (gui_window.py) shows a form for the selected command's options next
to vpype's viewer, and redraws as the parameters change. Each redraw builds the
same command line one would type (`spiral_img -p 6 photo.jpg`) and runs it with
`vpype_cli.execute`, so parsing, units (`20cm`), validation and error messages
are exactly vpype's. On OK, the drawing joins the pipeline, as if the command had
been typed in place of `imager_gui`.

This module holds the parts that need no Qt (the forms' description and the
command line), so they can be tested without a display.
"""
import shlex
from dataclasses import dataclass, field

import click


# The drawing commands the window offers: name -> attribute in cli.py
COMMANDS = {
    "flow_img": "vpype_flow_imager",
    "spiral_img": "spiral_img",
    "tsp_img": "tsp_img",
    "squiggle_img": "squiggle_img",
    "circles_img": "circles_img",
    "waves_img": "waves_img",
    "halftone_img": "halftone_img",
    "hilbert_img": "hilbert_img",
    "contour_img": "contour_img",
}
# Options the window does not show: imager_gui's own --layer decides the layer
HIDDEN = {"layer"}
# Random commands get a fixed seed, so that tweaking a parameter does not also
# reshuffle the whole drawing
PREVIEW_SEED = "1"


def _unset(value):
    return value is None or "UNSET" in repr(value)


@dataclass
class ParamSpec:
    """One option of a drawing command, as the window shows it."""

    name: str
    opt: str                   # the long option, e.g. "--pitch"
    kind: str                  # "flag", "choice" or "text"
    default: object = None     # bool for flags, str for others ("" = command default)
    choices: list = field(default_factory=list)
    off_opt: str = ""          # for --x/--no_x flags: the option that turns it off
    help: str = ""
    always: bool = False       # pass the value even when it equals the default

    def args(self, value):
        """Command-line tokens for `value` (none when it is the default)."""
        if self.kind == "flag":
            if bool(value) == bool(self.default):
                return []
            return [self.opt] if value else ([self.off_opt] if self.off_opt else [])
        value = str(value).strip()
        if value == "" or (value == str(self.default) and not self.always):
            return []
        return [self.opt] + shlex.split(value)


def _choices(param_type):
    if isinstance(param_type, click.Choice):
        return [str(c) for c in param_type.choices]
    if type(param_type).__name__ == "ChoiceType":  # vpype_cli's deferred choice type
        return [str(c) for c in getattr(param_type, "_args", ([],))[0]]
    return None


def param_specs(command):
    """The options of a click command, in order, as ParamSpecs."""
    specs = []
    for p in command.params:
        if not isinstance(p, click.Option) or p.name in HIDDEN:
            continue
        long_opts = [o for o in p.opts if o.startswith("--")] or p.opts
        opt = max(long_opts, key=len)
        help_text = (p.help or "").strip()
        if p.is_flag:
            default = False if _unset(p.default) else bool(p.default)
            off = p.secondary_opts[0] if p.secondary_opts else ""
            specs.append(ParamSpec(p.name, opt, "flag", default, off_opt=off, help=help_text))
            continue
        if _unset(p.default):
            default = ""
        elif isinstance(p.default, (tuple, list)):
            default = " ".join(str(v) for v in p.default)
        else:
            default = str(p.default)
        if p.name == "seed":
            default = PREVIEW_SEED
            help_text += " (preset to 1 in the window, so redraws stay comparable)"
        choices = _choices(p.type)
        if choices is not None:
            specs.append(ParamSpec(p.name, opt, "choice", default or choices[0], choices,
                                   help=help_text))
        else:
            specs.append(ParamSpec(p.name, opt, "text", default, help=help_text,
                                   always=p.name == "seed"))
    return specs


def command_specs():
    """{command name: [ParamSpec]} for every drawing command."""
    from . import cli

    return {name: param_specs(getattr(cli, attr)) for name, attr in COMMANDS.items()}


def command_line(name, specs, values, filename):
    """The vpype command for `name` with the non-default `values` ({param name:
    value}) on `filename`, e.g. "spiral_img -p 6 photo.jpg". Values that are not
    valid for the option are left for vpype to report."""
    tokens = [name]
    for spec in specs:
        tokens += spec.args(values.get(spec.name, spec.default))
    tokens.append(filename)
    return " ".join(shlex.quote(t) for t in tokens)


def imager_gui(document, filename, command, layer):
    """ The body of the `imager_gui` command (defined in cli.py) """
    import vpype_cli

    try:
        from .gui_window import run_window
    except ImportError as e:  # PySide6 / vpype_viewer missing
        raise click.UsageError(
            "imager_gui needs vpype's viewer (the same as `show`): install it with "
            f"`pip install 'vpype[all]'` ({e})")
    # Resolve the target layer now: the window runs pipelines of its own, after which
    # vpype's current state is unset until the next command of this pipeline starts.
    target = vpype_cli.single_to_layer_id(layer, document)
    result, cmdline = run_window(filename, command)
    if result is None:
        click.echo("imager_gui: cancelled, the drawing is unchanged", err=True)
        return document
    click.echo(f"imager_gui: {cmdline}", err=True)  # to repeat it from a script
    for i, lid in enumerate(sorted(result.layers)):
        document.add(result.layers[lid], target + i, with_metadata=True)
    if result.page_size is not None:
        document.extend_page_size(result.page_size)
    document.add_to_sources(filename)
    return document
