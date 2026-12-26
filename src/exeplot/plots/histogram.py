# -*- coding: UTF-8 -*-
from .__common__ import Binary
from ..__conf__ import *
from ..utils import ngrams_distribution, shannon_entropy


_BYTE_CLASSES = [
    # label, color, condition
    ("Null (0x00)", "black", lambda b: b == 0),
    ("Printable ASCII", "steelblue", lambda b: 0x20 <= b < 0x7f),
    ("0xff", "crimson", lambda b: b == 0xff),
    ("Control characters", "goldenrod", lambda b: b < 0x20 or b == 0x7f),
    ("High bytes", "darkseagreen", lambda b: b >= 0x80),
]


def arguments(parser):
    parser.add_argument("executable", help="executable sample to be plotted")
    parser.add_argument("-n", type=int, default=1, choices=[1, 2, 3],
                        help="size of the n-grams to be counted (default: %(default)s)")
    parser.add_argument("-m", "--most-common", type=int, default=50,
                        help="number of n-grams to be displayed when n > 1 (default: %(default)s)")
    parser.add_argument("--linear", action="store_true", help="use a linear scale instead of a logarithmic one")
    return parser


@save_figure
def plot(executable, n=1, most_common=50, linear=False, **kwargs):
    """ draw a histogram of the bytes or n-grams of the input binary """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    if n not in (1, 2, 3):
        raise ValueError("n must be 1, 2, or 3")
    if most_common < 1:
        raise ValueError("the number of n-grams to be displayed must be positive")
    # ------------------------------------------------- DRAW THE PLOT --------------------------------------------------
    binary, fs_ref = Binary(executable), kwargs['config']['font_size']
    rawbytes = binary.rawbytes
    logger.debug(f"> counting {n}-grams")
    counts = ngrams_distribution(rawbytes, n, n_most_common=None if n == 1 else most_common)
    total = len(rawbytes) - n + 1
    fig, ax = plt.subplots(figsize=(10, 4))
    if n == 1:
        counts = {ngram[0]: count for ngram, count in counts}
        classes = [next(i for i, (_, _, match) in enumerate(_BYTE_CLASSES) if match(b)) for b in range(256)]
        ax.bar(range(256), [100 * counts.get(b, 0) / total for b in range(256)], width=1,
               color=[_BYTE_CLASSES[i][1] for i in classes])
        handles = [Patch(color=color, label=label) for label, color, _ in _BYTE_CLASSES]
        # with encrypted or compressed data, all bytes are close to this line
        handles.append(ax.axhline(100 / 256, color="red", linestyle="--", linewidth=.8, label="Uniform distribution"))
        ax.set_xlim(-1, 256)
        ax.set_xticks(ticks := [*range(0, 256, 16), 255], [f"{b:02x}" for b in ticks])
    else:
        ax.bar(range(len(counts)), [100 * count / total for _, count in counts], color="steelblue")
        handles = [Patch(color="steelblue", label=f"{len(counts)} most common {n}-grams")]
        ax.set_xlim(-1, len(counts))
        ax.set_xticks(range(len(counts)), [ngram.hex(" ") for ngram, _ in counts], rotation=90, family="monospace")
    # ---------------------------------------------- CONFIGURE THE FIGURE ----------------------------------------------
    logger.debug("> configuring the figure")
    if not linear:
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(lambda y, _: "")
        # same limits for all executables, so that their histograms can be compared
        ax.set_ylim(.001 if n == 1 else None, 100)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}%")
    ax.tick_params(axis="both", labelsize=fs_ref * .7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel("Byte value" if n == 1 else f"{n}-gram", **kwargs['xlabel-font'])
    ax.set_ylabel("Frequency", **kwargs['ylabel-font'])
    if not kwargs.get('no_legend', False):
        ax.legend(handles=handles, title=f"Entropy: {shannon_entropy(rawbytes):.2f} bits/byte", loc="center left",
                  bbox_to_anchor=(1, .5), fontsize=fs_ref * .7, title_fontsize=fs_ref * .8)
    if not kwargs.get('no_title', False):
        ax.set_title(f"{['Byte', '2-gram', '3-gram'][n-1]} histogram of {binary.type}: {binary.basename}", pad=16,
                     **kwargs['title-font'])
        ax.text(.5, 1.02, binary.hash, transform=ax.transAxes, ha="center", **kwargs['annotation-font'])

