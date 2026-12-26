# -*- coding: UTF-8 -*-
from argparse import ArgumentParser, Namespace, RawTextHelpFormatter

from .__info__ import __author__, __copyright__, __email__, __license__, __source__, __version__
from .__init__ import *
from .__init__ import __all__ as _plots


def _parser(name: str, description: str, examples: list[str]) -> ArgumentParser:
    descr = f"{name} {__version__}\n\nAuthor   : {__author__} ({__email__})\nCopyright: {__copyright__}\nLicense  :" \
            f" {__license__}\nSource   : {__source__}\n\n{description}.\n\n"
    examples = [f"exeplot {e}" if not e.startswith("exeplot ") else e for e in examples]
    return ArgumentParser(description=descr, formatter_class=RawTextHelpFormatter, add_help=False,
                          epilog="usage examples:\n  " + "\n  ".join(examples) if len(examples) > 0 else None)


def _setup(parser: ArgumentParser) -> Namespace:  # pragma: no cover
    args = parser.parse_args()
    if hasattr(args, "verbose"):
        import logging
        logging.basicConfig(level=[logging.INFO, logging.DEBUG][args.verbose])
        logging.getLogger("exeplot").level = [logging.INFO, logging.DEBUG][args.verbose]
    return args


def _output_options(args: Namespace) -> None:
    """ Adapt the output options to the keyword arguments of the plot functions, leaving out those that are not set so
         that the configuration applies. """
    from matplotlib.backend_bases import FigureCanvasBase
    from os.path import splitext
    ext = splitext(args.img_name or "")[1][1:]
    # deduce the format from the output filename
    if args.img_format is None and ext.lower() in FigureCanvasBase.get_supported_filetypes():
        args.img_format = ext
    for option in ["img_name", "img_format", "dpi"]:
        if getattr(args, option) is None:
            delattr(args, option)


def main() -> None:  # pragma: no cover
    from matplotlib.backend_bases import FigureCanvasBase
    parser = _parser("Exeplot", "This tool allows to plot executable sample(s) in different ways",
                     ["byte binary.exe", "entropy binary1.exe binary2.exe --scale"])
    extra = parser.add_argument_group("extra arguments")
    extra.add_argument("-h", "--help", action="help", help="show this help message and exit")
    extra.add_argument("-v", "--verbose", action="store_true", help="display debug information (default: False)")
    plots = parser.add_subparsers(dest="type", help="plot type", required=True)
    for plot in _plots:
        plot_func = globals()[plot]
        plot_parser = plot_func.__args__(plots.add_parser(plot, help=plot_func.__doc__.strip(), add_help=False))
        opt = plot_parser.add_argument_group("options")
        if plot == "diff":
            opt.add_argument("--no-colormap", action="store_true", help="do not display the color map (default: False)")
        if plot == "entropy":
            opt.add_argument("--no-entrypoint", action="store_true",
                             help="do not display the entry point (default: False)")
        if plot in ["entropy", "pie"]:
            opt.add_argument("--no-label", action="store_true", help="do not display the labels (default: False)")
        opt.add_argument("--no-legend", action="store_true", help="do not display the legend (default: False)")
        opt.add_argument("--no-title", action="store_true", help="do not display the title (default: False)")
        out = plot_parser.add_argument_group("output options")
        out.add_argument("-o", "--output", dest="img_name", metavar="PATH",
                         help="path of the image ; its extension sets the format (default: [name]_[plot])")
        out.add_argument("--format", dest="img_format", choices=sorted(FigureCanvasBase.get_supported_filetypes()),
                         metavar="FORMAT", help="image format, e.g. png, svg or pdf (default: from the configuration)")
        out.add_argument("--dpi", type=int, help="image resolution (default: from the configuration)")
        extra = plot_parser.add_argument_group("extra arguments")
        extra.add_argument("-h", "--help", action="help", help="show this help message and exit")
        extra.add_argument("-i", "--interactive-mode", action="store_true", help="open Python console to edit the plot")
    args = _setup(parser)
    exe = args.executable if isinstance(args.executable, list) else [args.executable]
    delattr(args, "executable")
    _output_options(args)
    try:
        globals()[args.type](*exe, **vars(args))
    except (OSError, TypeError, ValueError) as e:
        if args.verbose:
            raise
        parser.exit(1, f"exeplot: error: {e} (use 'exeplot -v ...' for more details)\n")


if __name__ == "__main__":
    main()
