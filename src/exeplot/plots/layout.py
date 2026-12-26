# -*- coding: UTF-8 -*-
from .__common__ import Binary, COLORS
from ..__conf__ import *
from ..utils import ensure_str, human_readable_size


def arguments(parser):
    parser.add_argument("executable", help="executable sample to be plotted")
    return parser


def _size(size):
    return human_readable_size(size, int(size >= 1024))


def data(binary):
    """ Collect the sections of an executable (or its segments if it has no loaded section, e.g. when packed with UPX).
    
    :param binary: Binary instance
    :return:       list of (name, size on disk, size in memory, permissions)
    """
    def _permissions(value, r, w, x):
        return "".join(p if value & mask else "-" for p, mask in zip("RWX", [r, w, x]))
    
    rows, sections = [], sorted(binary.sections, key=lambda s: s.offset)
    if binary.type == "PE":
        for s in sorted(sections, key=lambda s: s.virtual_address):
            rows.append((binary.section_names[s.name], s.size, s.virtual_size,
                         _permissions(s.characteristics, 0x40000000, 0x80000000, 0x20000000)))
    elif binary.type == "ELF":
        value = lambda flags: getattr(flags, "value", flags)
        if any(value(s.flags) & 2 for s in sections):
            for s in sections:
                if (type_ := str(s.type).split(".")[-1]).startswith("SHT_NULL") or type_ == "NULL":
                    continue
                flags = value(s.flags)
                loaded = bool(flags & 2)  # SHF_ALLOC
                rows.append((binary.section_names[s.name], [s.size, 0][type_ == "NOBITS"], [0, s.size][loaded],
                             ["-", "R"][loaded] + ["-", "W"][bool(flags & 1)] + ["-", "X"][bool(flags & 4)]))
        else:
            segments = [s for s in binary.segments if str(s.type).split(".")[-1] == "LOAD"]
            for i, s in enumerate(sorted(segments, key=lambda s: s.virtual_address)):
                rows.append((f"LOAD #{i}", s.physical_size, s.virtual_size, _permissions(value(s.flags), 4, 2, 1)))
    elif binary.type == "MachO":
        for segment in binary.segments:
            permissions = _permissions(int(segment.init_protection), 1, 2, 4)
            segment_sections = list(segment.sections)
            for s in segment_sections:
                rows.append((f"{segment.name},{ensure_str(s.name)}", [s.size, 0]["ZEROFILL" in str(s.type)], s.size,
                             permissions))
            if len(segment_sections) == 0:
                rows.append((segment.name, segment.file_size, segment.virtual_size, permissions))
    return rows


@save_figure
def plot(executable, **kwargs):
    """ compare the size of each section on disk and in memory, with its permissions """
    import matplotlib.pyplot as plt
    from math import ceil, log2
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator
    # ------------------------------------------------- DRAW THE PLOT --------------------------------------------------
    binary, fs_ref = Binary(executable), kwargs['config']['font_size']
    logger.debug("> collecting sections' data")
    rows = data(binary)
    fig, ax = plt.subplots(figsize=(10, 1 + .35 * max(1, len(rows))))
    largest = max([max(raw, virtual) for _, raw, virtual, _ in rows] or [1]) or 1
    color_cursor, labels = 0, []
    for i, (name, raw, virtual, permissions) in enumerate(rows):
        try:
            color = COLORS[name.split(",")[-1].lower().lstrip("._").strip("\x00\n ")]
        except KeyError:
            color = COLORS[None][color_cursor % len(COLORS[None])]
            color_cursor += 1
        ax.barh(i - .2, raw, height=.36, color=color)
        ax.barh(i + .2, virtual, height=.36, facecolor="white", edgecolor=color, hatch="/////", linewidth=.8)
        # writable and executable memory, or code that only exists in memory, are typical of packed executables
        notes, suspicious = [], permissions[1:] == "WX"
        if suspicious:
            notes.append("writable and executable")
        if raw == 0 and virtual > 0:
            notes.append("empty on disk")
            suspicious |= permissions[2] == "X"
        elif virtual == 0:
            notes.append("not loaded")
        text = f"{_size(raw)} / {_size(virtual)}"
        ax.text(max(raw, virtual) + largest * .01, i, " - ".join([text] + notes), va="center", fontsize=fs_ref * .7,
                color=["dimgray", "red"][suspicious])
        labels.append((f"{name}  {permissions}", suspicious))
    if len(rows) == 0:
        ax.text(.5, .5, "Could not parse sections", transform=ax.transAxes, fontsize=fs_ref * 1.6, color="red",
                ha="center", va="center")
    # ---------------------------------------------- CONFIGURE THE FIGURE ----------------------------------------------
    logger.debug("> configuring the figure")
    ax.set_yticks(range(len(rows)), [label for label, _ in labels], fontsize=fs_ref * .8, family="monospace",
                  parse_math=False)
    for tick, (_, suspicious) in zip(ax.get_yticklabels(), labels):
        tick.set_color(["black", "red"][suspicious])
    ax.set_ylim(max(1, len(rows)) - .5, -.5)
    ax.set_xlim(0, largest * 1.02)
    ax.xaxis.set_major_locator(MultipleLocator(2 ** max(0, ceil(log2(largest / 8)))))
    ax.xaxis.set_major_formatter(lambda x, _: _size(x))
    ax.tick_params(axis="x", labelsize=fs_ref * .7)
    ax.spines[['top', 'right']].set_visible(False)
    if not kwargs.get('no_legend', False):
        handles = [Patch(color="gray", label="Size on disk"),
                   Patch(facecolor="white", edgecolor="gray", hatch="/////", label="Size in memory"),
                   Patch(color="red", label="Suspicious")]
        height = fig.get_figheight() * ax.get_position().height
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.25 / height), ncols=3, frameon=False,
                  fontsize=fs_ref * .8)
    if not kwargs.get('no_title', False):
        ax.set_title(f"Layout of {binary.type}: {binary.basename}", pad=16, **kwargs['title-font'])
        ax.annotate(binary.hash, (.5, 1), (0, 5), xycoords="axes fraction", textcoords="offset points", ha="center",
                    **kwargs['annotation-font'])

