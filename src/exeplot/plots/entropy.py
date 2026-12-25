# -*- coding: UTF-8 -*-
from .__common__ import mean, Binary, COLORS, MIN_ZONE_WIDTH, N_SAMPLES, SUBLABELS
from ..__conf__ import *
from ..utils import shannon_entropy


def arguments(parser):
    parser.add_argument("executable", nargs="+", help="executable samples to be plotted")
    parser.add_argument("-l", "--labels", nargs="*", help="list of custom labels to be used for the binaries")
    parser.add_argument("--sublabel", default="size-ep-ent", choices=tuple(SUBLABELS.keys()),
                        help="sublabel for display under the label")
    parser.add_argument("-s", "--scale", action="store_true", help="use the same scale for multiple files")
    parser.add_argument("-t", "--target", help="target name for the title (instead of first filename from input list)")
    return parser


def data(executable, n_samples=N_SAMPLES, window_size=lambda s: 2*s, **kwargs):
    """ Compute executable's desired data, including:
        - 'x' samples of entropy using a sliding window of size 'window_size'
        - sections' bounds (reduced according to the 'x' samples)
        - executable type
        - entry point (set according to the 'x' samples)
    
    :param executable:  path to executable whose data are to be computed
    :param n_samples:   number of samples of entropy required
    :param window_size: window size for computing the entropy
    """
    binary = executable if isinstance(executable, Binary) else Binary(executable)
    data = {'hash': binary.hash, 'name': binary.basename, 'size': binary.size, 'type': binary.type,
            'entropy': [], 'sections': []}
    # compute window-based entropy
    data['entropy*'] = shannon_entropy(binary.rawbytes)
    step, cs = abs(binary.size // n_samples), binary.size / n_samples  # chunk size
    if isinstance(window_size, type(lambda: 0)):
        window_size = window_size(step)
    # ensure the window interval is at least 256 (that is 2^8 ; with a 'security' factor of 2) because otherwise if
    #  using a too small executable, it may get undersampled and have lower entropy values than actual
    window, winter = b"", max(step, abs(window_size // 2), 256)
    # rectify the size of the window with the fixed interval
    window_size = 2 * winter
    with open(binary.path, 'rb') as f:
        for i in range(n_samples+1):
            # slice the window
            new_pos, cur_pos = int((i+1)*cs), int(i*cs)
            window += f.read(new_pos - cur_pos if i > 0 else winter)
            window = window[max(0, len(window)-window_size) if cur_pos + winter < binary.size else step:]
            # compute entropy
            data['entropy'].append(shannon_entropy(window)/8.)
    # compute other characteristics using the Binary instance parsed with LIEF
    # convert to 3-tuple (EP offset on plot, EP file offset, section name containing EP)
    ep, ep_sec = binary.entrypoint, binary.entrypoint_section
    data['ep'] = None if ep is None or ep_sec is None else (int(ep // cs), ep, binary.section_names[ep_sec.name])
    # sections
    __d = lambda s, e, n: (int(s), int(e), n, mean(data['entropy'][int(s):int(e)+1]))
    data['sections'] = [__d(0, int(max(MIN_ZONE_WIDTH, binary.sections[0].offset // cs)), "Header")] \
                       if len(binary.sections) > 0 else []
    for i, section in enumerate(binary.sections):
        name = binary.section_names[section.name]
        start = max(data['sections'][-1][1] if len(data['sections']) > 0 else 0, int(section.offset // cs))
        # take section header's raw size but consider real size too ; ELF's NOBITS sections (e.g. .bss) have a declared size
        #  but do not occupy any space in the file
        rawsize = 0 if str(getattr(section, "type", "")).endswith("NOBITS") else max(section.size, len(section.content))
        max_end = min(max(start + MIN_ZONE_WIDTH, int((section.offset + rawsize) // cs)), len(data['entropy']) - 1)
        data['sections'].append(__d(int(min(start, max_end - MIN_ZONE_WIDTH)), int(max_end), name))
    # adjust the entry point (be sure that its position on the plot is within the EP section)
    if data['ep']:
        ep_pos, _, ep_sec_name = data['ep']
        for s, e, name, m in data['sections']:
            if name == ep_sec_name:
                data['ep'] = (min(max(ep_pos, s), e), ep, ep_sec_name)
    # fill in undefined sections
    prev_end, sections = None, []
    for t in data['sections']:
        start, end = t[:2]
        if prev_end and prev_end < start:
            sections.append(__d(prev_end, start, "<undef>"))
        sections.append(t)
        prev_end = end
    data['sections'] = sections
    if len(binary.sections) > 0:
        last = data['sections'][-1][1]
        if data['type'] == "ELF":
            # add section header table
            sh_size = binary.header.section_header_size * binary.header.numberof_sections
            data['sections'].append(__d(int(last), int(last) + sh_size // cs, "Section Header"))
        if last + 1 < n_samples:
            data['sections'].append(__d(int(last), int(n_samples), "Overlay"))
    return data


def _spread(labels, low, high):
    """ Get the positions of labels on one side of a plot, as close as possible to their anchors. Labels follow the order
         of their anchors, all rows included, do not overlap and leave a gap in the inner row in front of the center of
         each label of the outer row, so that lines between labels and anchors cross neither each other nor a label.
    
    :param labels: list of (anchor, width, outer) tuples, sorted by anchor ; outer tells if the label is in the outer row
    :param low:    lower bound of the rows
    :param high:   upper bound of the rows
    :return:       list of label centers, None if there is not enough space
    """
    # first, pack the labels from 0
    offsets, last, total = [], [None, None], 0
    for _, width, outer in labels:
        offset = width / 2
        if last[outer]:         # previous label in the same row
            offset = max(offset, last[outer][0] + (last[outer][1] + width) / 2)
        if last[not outer]:     # previous label in the other row ; only the width of the inner one matters
            offset = max(offset, last[not outer][0] + (last[0][1] if outer else width) / 2)
        last[outer] = (offset, width)
        offsets.append(offset)
        total = max(total, offset + width / 2)
    if total > high - low:
        return
    # once these offsets are subtracted, valid positions are simply non-decreasing ones ; the closest ones to the anchors
    #  are then found by averaging the groups of labels that are in the wrong order
    groups = []
    for (anchor, _, _), offset in zip(labels, offsets):
        groups.append((anchor - offset, 1))
        while len(groups) > 1 and groups[-2][0] > groups[-1][0]:
            (m1, n1), (m2, n2) = groups[-2:]
            groups[-2:] = [((m1 * n1 + m2 * n2) / (n1 + n2), n1 + n2)]
    positions = [min(max(m, low), high - total) for m, n in groups for _ in range(n)]
    return [p + o for p, o in zip(positions, offsets)]


def _place_names(names, low, high):
    """ Distribute section names among two rows above and two rows below a plot, moving them sideways when needed. Names
         are handled from the widest section to the narrowest one, then <undef> zones, so that the least important ones
         are left out when there is no space left. Names of <undef> zones are only kept if no name has to be moved.
    
    :param names: list of (anchor, label width, section width, name) tuples
    :param low:   lower bound of the rows
    :param high:  upper bound of the rows
    :return:      dictionary of {index in names: (below, outer, position)}
    """
    content, costs, positions = [[], []], [0., 0.], [[], []]
    for i in sorted(range(len(names)), key=lambda i: (names[i][3] == "<undef>", -names[i][2], names[i][0])):
        best = None
        for outer in [False, True]:
            for side in range(2):
                row = sorted(content[side] + [(i, outer)], key=lambda k: (names[k[0]][0], k[0]))
                pos = _spread([(*names[k][:2], o) for k, o in row], low, high)
                if pos is None:
                    continue
                cost = sum((p - names[k][0]) ** 2 for (k, _), p in zip(row, pos))
                extra = cost - costs[side]
                if names[i][3] == "<undef>" and extra > 1e-6:
                    continue
                if best is None or extra < best[0] - 1e-6:
                    best = extra, side, row, pos, cost
        if best:
            _, side, content[side], positions[side], costs[side] = best
    return {k: (bool(side), o, p) for side in range(2) for (k, o), p in zip(content[side], positions[side])}


def _draw_names(obj, names, fontsize):
    """ Draw section names above and below an entropy plot, with a line to the related section when a name is not next to
         it.
    
    :param obj:      Axes object
    :param names:    list of (start, end, name, color) tuples
    :param fontsize: font size of section names
    """
    (low, high), width = obj.get_xlim(), obj.get_window_extent().width
    unit = (high - low) / width               # data units per pixel
    pad = fontsize * obj.figure.dpi / 72 * .5 # half a character height between names
    low = max(low, 0)                         # keep the left margin free for the label and sublabel
    texts, labels = [], []
    for start, end, name, color in names:
        t = obj.text(s=name, x=start + (end - start) // 2, y=1, zorder=12, color=color, fontsize=fontsize, ha="center",
                     va="center")
        texts.append(t)
        labels.append((t.get_position()[0], (t.get_window_extent().width + pad) * unit, end - start, name))
    placed = _place_names(labels, low, high)
    for i, t in enumerate(texts):
        if i not in placed:
            logger.debug(f"> no space left for displaying section name '{names[i][2]}'")
            t.remove()
            continue
        (below, outer, x), (anchor, w, _, _) = placed[i], labels[i]
        _y = lambda distance: -distance if below else 1 + distance
        t.set_position((x, _y([.32, .57][outer])))
        # the line reaches the inner row, then goes straight to the outer row between two names if needed
        if outer:
            xs, ys = [anchor, x, x], [_y(0), _y(.2), _y(.45)]
        elif abs(x - anchor) > pad * unit:
            half = w / 2 - pad * unit
            xs, ys = [anchor, min(max(anchor, x - half), x + half)], [_y(0), _y(.2)]
        else:
            continue
        obj.plot(xs, ys, color=names[i][3], lw=.5, zorder=11, clip_on=False, scalex=False, scaley=False)


@save_figure
def plot(*filenames, labels=None, sublabel=None, scale=False, target=None, **kwargs):
    """ plot the sections of the input executable(s) with their entropy and entry point """
    import matplotlib.pyplot as plt
    from math import ceil
    from matplotlib.patches import Patch
    from os import fstat
    if len(filenames) == 0:
        raise ValueError("No executable to plot")
    # ------------------------------------------------- DRAW THE PLOT --------------------------------------------------
    lloc, title = kwargs.get('legend_location', "lower center"), not kwargs.get('no_title', False)
    lloc_side = lloc.split()[1] in ["left", "right"]
    nf, section_names = len(filenames), []
    fig, objs = plt.subplots(nf+[0, 1][title], sharex=True)
    stacked_names = nf > 1 and not kwargs.get('no_label', False)
    fig.set_size_inches(10, (nf+[0, 1][title]) * [1, 1.15][stacked_names])
    fig.tight_layout(pad=1)
    (objs[0] if nf+[0, 1][title] > 1 else objs).axis("off")
    ref_size, ref_n, fs_ref = None, kwargs.get('n_samples', N_SAMPLES), kwargs['config']['font_size']
    for i, filepath in enumerate(filenames):
        logger.debug(f"> plotting binary '{filepath}'")
        binary = Binary(filepath)
        if scale and ref_size:
            binary.rawbytes  # triggers the computation of binary.__size
            kwargs['n_samples'] = int(ref_n * binary.size / ref_size)
        obj = objs[i+[0, 1][title]] if nf+[0, 1][title] > 1 else objs
        d = data(binary, **kwargs)
        n, label = len(d['entropy']), None
        if not ref_size:
            ref_size = d['size']
        obj.axis("off")
        # set the main title for the whole figure
        if i == 0 and title:
            x_t, y_t = [.6, .5][labels is None], 1. - .6 / (nf + [0, 1][title])
            fig.suptitle(f"Entropy per section of {d['type']} file: {target or d['name']}", x=x_t, y=y_t,
                         ha="center", va="bottom", **kwargs['title-font'])
        # set the label and sublabel and display them
        ref_point = .55
        if not kwargs.get('no_label', False):
            try:
                label = labels[i]
                if isinstance(label, type(lambda: 0)):
                    label = label(d)
            except:
                pass
            sl = None
            if sublabel and not (isinstance(sublabel, str) and "ep" in sublabel and d['ep'] is None):
                sl_func = SUBLABELS.get(sublabel) if isinstance(sublabel, str) else sublabel
                sl = sl_func(d) if callable(sl_func) else None
                if sl:
                    nl, y_pos, f_color = len(sl.split("\n")), ref_point, "black"
                    if label:
                        f_size, f_color = fs_ref*.6 if nl <= 2 else fs_ref*.5, "gray"
                        y_pos = max(0., ref_point - nl * [.16, .12, .09, .08][min(4, nl)-1])
                    else:
                        f_size = fs_ref * [.7, .6, .5][min(3, nl)-1]
                    obj.text(s=sl, x=-420., y=y_pos, fontsize=f_size, color=f_color, ha="left", va="center")
            if label:
                y_pos = ref_point
                if sl:
                    nl = len(sl.split("\n"))
                    y_pos = min(1.3, ref_point + .3 + nl * [.16, .12, .09, .08][min(4, nl)-1])
                obj.text(s=label, x=-420., y=y_pos, fontsize=fs_ref, ha="left", va="center")
                h, h_midlen = d['hash'], round(len(d['hash'])/2+.5)
                h = f"{h[:h_midlen]}\n{h[h_midlen:]}"
                obj.text(s=h, x=-420., y=y_pos-.35, fontsize=fs_ref*.5, ha="left", va="center")
        # display the entry point
        if d['ep'] and not kwargs.get('no_entrypoint', False):
            obj.vlines(x=d['ep'][0], ymin=0, ymax=1, color="r", zorder=11).set_label("Entry point")
            obj.text(d['ep'][0], -.15, "______", c="r", ha="center", rotation=90, size=.8,
                     bbox={'boxstyle': "rarrow", 'fc': "r", 'ec': "r", 'lw': 1})
        color_cursor, names = 0, []
        for start, end, name, avg_ent in d['sections']:
            x = range(start, min(n, end + 1))
            # select the right color first
            try:
                c = COLORS[name.lower().lstrip("._").strip("\x00\n ")]
            except KeyError:
                co = COLORS[None]
                c = co[color_cursor % len(co)]
                color_cursor += 1
            # draw the section
            obj.fill_between(x, 0, 1, facecolor=c, alpha=.2)
            if name not in ["Header", "Overlay"] and not kwargs.get('no_label', False):
                names.append((start, end, name, c))
            # draw entropy
            obj.plot(x, d['entropy'][start:end+1], c=c, zorder=10, lw=.1)
            obj.fill_between(x, [0] * len(x), d['entropy'][start:end+1], facecolor=c)
            l = obj.hlines(y=mean(d['entropy'][start:end+1]), xmin=x[0], xmax=x[-1], color="black", linewidth=.5,
                           linestyle=(0, (5, 5)))
        section_names.append((obj, names))
        if len(d['sections']) > 0:
            l.set_label("Average entropy of section")
        else:
            obj.text(.5, ref_point, "Could not parse sections", fontsize=fs_ref*1.6, color="red", ha="center",
                     va="center")
    # ---------------------------------------------- CONFIGURE THE FIGURE ----------------------------------------------
    logger.debug("> configuring the figure")
    plt.subplots_adjust(left=[.15, .02][labels is None and sublabel is None], right=[1.02, .82][lloc_side],
                        bottom=.5/max(1.75, nf))
    if stacked_names:
        plt.subplots_adjust(hspace=1.5)  # leave enough space for two rows of names below a plot and two above the next
    # section names can only be placed now, as their widths relatively to the plots depend on the final layout
    for obj, names in section_names:
        _draw_names(obj, names, fs_ref*.8)
    h, l = (objs[[0, 1][title]] if nf+[0, 1][title] > 1 else objs).get_legend_handles_labels()
    h.append(Patch(facecolor="black")), l.append("Headers")
    h.append(Patch(facecolor="lightgray")), l.append("Overlay")
    if len(h) > 0 and not kwargs.get('no_legend', False):
        plt.figlegend(h, l, loc=lloc, ncol=1 if lloc_side else len(l), prop={'size': fs_ref*.7})

