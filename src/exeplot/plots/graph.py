# -*- coding: UTF-8 -*-
import logging
import matplotlib.pyplot as plt
import os
import re
from contextlib import contextmanager

from .__common__ import Binary, CACHE_DIR, COLORS, MIN_ZONE_WIDTH
from ..__conf__ import *

check_imports("angr", "networkx", "pygraphviz")


_DEFAULT_ALGORITHM, _DEFAULT_ENGINE = "fast", "default"
_ENGINES = ["default", "pcode", "vex"]
_DEFAULT_MAX_NODES = 10000  # beyond this, the layout takes minutes and the plot is hardly readable
_MAX_NODES_LABELS = 150     # beyond this, nodes are drawn as dots, without labels
_MAX_LABEL_LENGTH = 28
_COLORS = {'entry': "salmon", 'block': "lightblue"}
_COLORS_DOTS = {'entry': "red", 'block': "steelblue"}
_COLORS_EDGES = {'taken': "green", 'not taken': "red", 'unconditional': "royalblue"}
_MAX_NODES_ORTHOGONAL = 200  # beyond this, routing orthogonal edges gets slow
_CS_GRP_JUMP, _CS_GRP_CALL = 1, 2  # Capstone's instruction groups, common to all architectures


@contextmanager
def _angr_logs():
    """ Silence angr and its companion libraries, unless exeplot is in debug mode. """
    levels = {}
    if logger.getEffectiveLevel() > logging.DEBUG:
        for name in ["angr", "claripy", "cle", "pyvex"]:
            l = logging.getLogger(name)
            levels[l] = l.level
            l.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        for l, level in levels.items():
            l.setLevel(level)


def _shorten(name):
    return name if len(name) <= _MAX_LABEL_LENGTH else name[:_MAX_LABEL_LENGTH-1] + "…"


def _label(node):
    """ Make the label of a node, that is, its (shortened) name if any and its address. """
    name, address = getattr(node, "name", None), f"0x{node.addr:x}"
    return f"{_shorten(name)}\n{address}" if name else address


@contextmanager
def _graphviz_messages():
    """ Silence Graphviz, which writes directly to the standard error, unless exeplot is in debug mode. """
    if logger.getEffectiveLevel() <= logging.DEBUG:
        yield
        return
    tmp_fd, null_fd = os.dup(2), os.open(os.devnull, os.O_RDWR)
    os.dup2(null_fd, 2)
    try:
        yield
    finally:
        os.dup2(tmp_fd, 2)
        os.close(null_fd)
        os.close(tmp_fd)


def _text_size(lines, font_size):
    """ Compute the size, in inches, of a box holding lines of monospace text. """
    return max(map(len, lines)) * font_size * .62 / 72 + .12, len(lines) * font_size * 1.25 / 72 + .08


def _layout(sizes, edges, prog="dot", **attributes):
    """ Compute the positions of the nodes and the paths of the edges with Graphviz, in inches.
    
    :param sizes:      list of node sizes (width, height), nodes being identified by their indices
    :param edges:      list of pairs of node indices
    :param prog:       Graphviz layout program
    :param attributes: Graphviz graph attributes
    :return:           list of node positions, dictionary of the control points of the edges' Bezier curves
    """
    import pygraphviz as pgv
    g = pgv.AGraph(directed=True, strict=True)
    g.graph_attr.update(**attributes)
    g.node_attr.update(shape="box", fixedsize="true", label="")
    for i, (w, h) in enumerate(sizes):
        g.add_node(i, width=f"{w:.3f}", height=f"{h:.3f}")
    g.add_edges_from(edges)
    with _graphviz_messages():
        g.layout(prog=prog)
    point = lambda p: tuple(float(v) / 72 for v in p.split(","))
    paths = {}
    for edge in g.edges():
        # format: "e,[end point] [start point] [control points]..."
        if (pos := edge.attr['pos'] or "").startswith("e,"):
            end, *points = pos.split()
            paths[tuple(map(int, edge))] = [point(p) for p in points] + [point(end[2:])]
    return [point(g.get_node(i).attr['pos']) for i in range(len(sizes))], paths


def _spread(positions, spacing, max_iterations=200):
    """ Spread the nodes of a map so that they do not overlap.
    
    Graphviz can do this (overlap="prism") but only when built with a triangulation library, which is not the case of
     the one bundled with pygraphviz's wheels ; hence relying on Matplotlib's triangulation.
    
    :param positions:      list of node positions
    :param spacing:        minimum distance between two nodes
    :param max_iterations: maximum number of iterations for moving neighbours away from each other
    :return:               list of node positions
    """
    import numpy as np
    from matplotlib.tri import Triangulation
    p, n = np.array(positions, dtype=float), len(positions)
    # even out the density around the center, as nodes are packed there
    p -= np.median(p, axis=0)
    radius, rank = np.hypot(*p.T), np.empty(n)
    rank[np.argsort(radius, kind="stable")] = np.arange(n)
    target = .7 * np.sqrt((rank + .5) / n) + .3 * radius / max(radius.max(), 1e-9)
    p *= (1.6 * spacing * n ** .5 * target / np.maximum(radius, 1e-9))[:, None]
    # triangulation requires distinct points that are not all aligned
    p += np.random.RandomState(0).uniform(-.01, .01, p.shape) * spacing
    # then, move the neighbours that are too close away from each other
    for _ in range(max_iterations):
        edges = Triangulation(*p.T).edges
        delta = p[edges[:, 1]] - p[edges[:, 0]]
        distance = np.hypot(*delta.T)
        close = distance < spacing
        if not close.any():
            break
        edges, delta, distance = edges[close], delta[close], distance[close]
        push = delta * ((1.05 * spacing - distance) / distance / 2)[:, None]
        moves, count = np.zeros_like(p), np.zeros(n)
        for i, sign in enumerate([-1, 1]):
            np.add.at(moves, edges[:, i], sign * push)
            np.add.at(count, edges[:, i], 1)
        p += 1.5 * moves / np.maximum(1, count)[:, None]
    return [tuple(point) for point in p.tolist()]


def _figure(positions, sizes, max_size, max_area=float("inf")):
    """ Create a figure whose data unit is one inch, scaled down if it would be too large. """
    margin = .3
    x_min, x_max = [f(x + d * w / 2 for (x, _), (w, _) in zip(positions, sizes)) for f, d in [(min, -1), (max, 1)]]
    y_min, y_max = [f(y + d * h / 2 for (_, y), (_, h) in zip(positions, sizes)) for f, d in [(min, -1), (max, 1)]]
    width, height = x_max - x_min + 2 * margin, y_max - y_min + 2 * margin
    scale = min(1, max_size / max(width, height), (max_area / (width * height)) ** .5)
    fig = plt.figure(figsize=(width * scale, height * scale))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.axis("off")
    return fig, ax, scale


def _draw_edge(ax, points, scale, color):
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path
    path = Path(points, [Path.MOVETO] + [Path.CURVE4] * (len(points) - 2) + [Path.LINETO])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=8 * scale, linewidth=.8 * scale,
                                 color=color, shrinkA=0, shrinkB=0, zorder=1))


def _text_scale(fig):
    """ Get the factor for enlarging the title and legend of wide figures. """
    return max(1, fig.get_figwidth() / 12)


def _title(fig, binary, function=None, **kwargs):
    """ Write the title and the hash of the executable above the figure. """
    scale, inches = _text_scale(fig), fig.get_figheight()
    title, subtitle = [{**kwargs[f'{k}-font'], 'fontsize': kwargs[f'{k}-font']['fontsize'] * scale} \
                       for k in ["title", "annotation"]]
    text = f"Control flow graph of {binary.type}: {binary.basename}"
    if function:
        text += f"\nFunction: {_shorten(function.demangled_name)}"
    y = 1 + .05 * scale / inches
    fig.text(.5, y, binary.hash, ha="center", va="bottom", **subtitle)
    fig.text(.5, y + (subtitle['fontsize'] * 1.5 / 72 + .05 * scale) / inches, text, ha="center", va="bottom",
             parse_math=False, **title)


def _legend(fig, colors, labels, **style):
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=c, label=l, **style) for c, l in zip(colors, labels)], loc="upper center",
               bbox_to_anchor=(.5, 0), ncols=len(labels), frameon=False,
               fontsize=config['font_size'] * _text_scale(fig))


def _find_function(functions, function):
    """ Find a function given its name or an address (that is, the start of the function or of any of its blocks). """
    # imported functions have no code in the executable
    candidates = [f for f in functions.values() if not f.is_simprocedure and f.size > 0]
    matches = [f for f in candidates if function in (f.name, f.demangled_name)]
    if len(matches) > 0:
        return max(matches, key=lambda f: f.size)
    try:
        address = function if isinstance(function, int) else int(function, 16)
    except ValueError:
        from difflib import get_close_matches
        names = sorted({f.name for f in candidates})
        similar = get_close_matches(function, names, 5) or [n for n in names if function.lower() in n.lower()][:5]
        raise ValueError(f"function '{function}' not found" + (f" ; similar names: {', '.join(similar)}" if similar else
                                                               ""))
    for f in candidates:
        if address == f.addr or address in f.block_addrs_set:
            return f
    raise ValueError(f"no function found at address 0x{address:x}")


def _function_blocks(project, function):
    """ Collect the disassembled basic blocks of a function and the edges between them.
    
    :return: dictionary of lines of text per block address, dictionary of edge types per pair of block addresses
    """
    functions, graph = project.kb.functions, function.graph
    nodes = {n.addr: n for n in graph.nodes() if not n.is_hook and n.size}
    successors = {a: {m.addr for m in graph.successors(n) if m.addr in nodes} for a, n in nodes.items()}
    predecessors = {a: {b for b in nodes if a in successors[b]} for a in nodes}
    instructions = {a: list(project.factory.block(a, size=n.size).capstone.insns) for a, n in nodes.items()}
    ends = {a: a + n.size for a, n in nodes.items()}
    # angr ends a block at each call ; merge it with the next one if there is no other way to reach the latter
    for a in sorted(nodes):
        while a in successors and len(successors[a]) == 1:
            b = next(iter(successors[a]))
            if b in (a, function.addr) or b != ends[a] or len(predecessors[b]) > 1 or \
               instructions[a] and instructions[a][-1].group(_CS_GRP_JUMP):
                break
            instructions[a] += instructions.pop(b)
            successors[a], ends[a] = successors.pop(b), ends.pop(b)
            for c in successors[a]:
                predecessors[c] = predecessors[c] - {b} | {a}
    
    def _operands(instruction):
        # replace the target address of jumps and calls by its name
        operands = instruction.op_str
        if (instruction.group(_CS_GRP_JUMP) or instruction.group(_CS_GRP_CALL)) and \
           (m := re.search(r"(?:^|(?<=[\s,]))#?(0x[0-9a-f]+)$", operands)):
            target = int(m.group(1), 16)
            if target in successors and target != function.addr:
                return operands[:m.start()] + f"loc_{target:x}"
            if target in functions:
                return operands[:m.start()] + _shorten(functions[target].demangled_name)
        return operands
    
    blocks, edges = {}, {}
    for a in sorted(successors):
        blocks[a] = [f"{_shorten(function.demangled_name) if a == function.addr else f'loc_{a:x}'}:"] + \
                    [f"{i.mnemonic:<8}{_operands(i)}".rstrip() for i in instructions[a]]
        conditional = len(successors[a]) == 2 and ends[a] in successors[a]
        for b in successors[a]:
            edges[(a, b)] = ["unconditional", ["taken", "not taken"][b == ends[a]]][conditional]
    return blocks, edges


def _plot_function(project, function, max_nodes, font_size, legend=True):
    """ Plot the graph of a single function, with the disassembly of its basic blocks. """
    from matplotlib.patches import Rectangle
    blocks, edges = _function_blocks(project, function)
    _check_size(len(blocks), max_nodes)
    logger.debug(f"> computing the layout of function {function.name} ({len(blocks)} blocks)")
    indices = {a: i for i, a in enumerate(blocks)}
    sizes = [_text_size(lines, font_size) for lines in blocks.values()]
    edges = {(indices[a], indices[b]): t for (a, b), t in edges.items()}
    positions, paths = _layout(sizes, list(edges), ranksep=".5", nodesep=".4",
                               splines=["polyline", "ortho"][len(blocks) <= _MAX_NODES_ORTHOGONAL])
    logger.debug("> configuring the figure")
    fig, ax, scale = _figure(positions, sizes, 100, 1200)
    for edge, points in paths.items():
        _draw_edge(ax, points, scale, _COLORS_EDGES[edges[edge]])
    for (x, y), (w, h), lines in zip(positions, sizes, blocks.values()):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor="white", edgecolor="black", linewidth=.8 * scale,
                               zorder=2))
        for i, line in enumerate(lines):
            ax.text(x - w / 2 + .06, y + h / 2 - .04 - (i + .5) * font_size * 1.25 / 72, line, parse_math=False,
                    fontsize=font_size * scale, family="monospace", color=["black", "navy"][i == 0],
                    va="center_baseline", zorder=3)
    if legend:
        _legend(fig, _COLORS_EDGES.values(), ["Branch taken", "Branch not taken", "Unconditional"])


def _check_size(n_nodes, max_nodes):
    if max_nodes and n_nodes > max_nodes:
        raise ValueError(f"CFG too large to be plotted ({n_nodes} nodes, maximum is {max_nodes}) ; use max_nodes "
                         "(--max-nodes) to change the limit")


def arguments(parser):
    parser.add_argument("executable", help="executable sample to be plotted")
    parser.add_argument("-a", "--algorithm", default=_DEFAULT_ALGORITHM, choices=["emulated", "fast"],
                        help="engine for CFG extraction by Angr")
    parser.add_argument("-e", "--engine", default=_DEFAULT_ENGINE, choices=_ENGINES,
                        help="engine for CFG extraction by Angr")
    parser.add_argument("-f", "--function",
                        help="name or address (hexadecimal) of a single function to be plotted, with its disassembly")
    parser.add_argument("-m", "--max-nodes", type=int, default=_DEFAULT_MAX_NODES,
                        help="maximum number of CFG nodes to be plotted, 0 for no limit (default: %(default)s)")
    return parser


@save_figure
def plot(executable, algorithm=_DEFAULT_ALGORITHM, engine=_DEFAULT_ENGINE, max_nodes=_DEFAULT_MAX_NODES, function=None,
         **kwargs):
    """ plot the Control Flow Graph (CFG) of an executable """
    import angr
    from matplotlib.collections import LineCollection
    from matplotlib.patches import FancyBboxPatch
    from os.path import basename, splitext
    # ------------------------------------------------- DRAW THE PLOT --------------------------------------------------
    font_size, legend = kwargs['config']['font_size'] * .8, not kwargs.get('no_legend', False)
    title = not kwargs.get('no_title', False)
    logger.debug("> computing the executable's CFG")
    engine = {k: getattr(angr.engines, "UberEngine" if k != "pcode" else f"UberEngine{k.capitalize()}") \
              for k in _ENGINES}[engine]
    with _angr_logs():
        project = angr.Project(executable, auto_load_libs=False, engine=engine)
        # normalizing ensures that basic blocks do not overlap
        cfg = getattr(project.analyses, f"CFG{algorithm.capitalize()}")(normalize=function is not None)
        if function is not None:
            function = _find_function(project.kb.functions, function)
            _plot_function(project, function, max_nodes, font_size, legend)
            if title:
                _title(plt.gcf(), Binary(executable), function, **kwargs)
            # include the function's name so that the plot of the whole executable is not overwritten
            name = re.sub(r"[^A-Za-z0-9_.-]+", "_", function.name)[:64]
            return kwargs.get('img_name') or f"{splitext(basename(str(executable)))[0]}_graph_{name}"
    # recent angr versions (e.g. 9.2.213, 10.x) return a SpillingCFG instead of a networkx graph
    graph = cfg.graph.to_networkx() if hasattr(cfg.graph, "to_networkx") else cfg.graph
    logger.debug(f"> CFG has {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")
    _check_size(graph.number_of_nodes(), max_nodes)
    if (n_nodes := graph.number_of_nodes()) == 0:
        logger.warning("CFG is empty, the plot will be blank")
        plt.figure()
        return
    # Graphviz identifies nodes by their string representation, which may not be unique ; hence using indices
    indices = {node: i for i, node in enumerate(graph.nodes())}
    edges = [(indices[n1], indices[n2]) for n1, n2 in graph.edges()]
    labels = [_label(node) for node in indices] if n_nodes <= _MAX_NODES_LABELS else None
    palette = _COLORS if labels else _COLORS_DOTS
    colors = [palette[["block", "entry"][node.function_address == node.addr]] for node in indices]
    logger.debug("> computing the layout of the graph")
    if labels:
        sizes = [_text_size(label.split("\n"), font_size) for label in labels]
        positions, paths = _layout(sizes, edges, ranksep=".35", nodesep=".15")
    else:
        sizes = [(.08, .08)] * n_nodes
        positions = _spread(_layout(sizes, edges, "sfdp", overlap="true", K=".3")[0], .08)
    # ---------------------------------------------- CONFIGURE THE FIGURE ----------------------------------------------
    logger.debug("> configuring the figure")
    fig, ax, scale = _figure(positions, sizes, 40 if labels else 20)
    if labels:
        for points in paths.values():
            _draw_edge(ax, points, scale, "dimgray")
        for (x, y), (w, h), label, color in zip(positions, sizes, labels, colors):
            ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=.04",
                                        facecolor=color, edgecolor="none", zorder=2))
            ax.text(x, y, label, fontsize=font_size * scale, family="monospace", ha="center", va="center",
                    parse_math=False, zorder=3)
    else:
        ax.add_collection(LineCollection([(positions[i], positions[j]) for i, j in edges], colors="gray", linewidths=.4,
                                         alpha=.6, zorder=1))
        ax.scatter(*zip(*positions), s=8, c=colors, linewidths=0, zorder=2)
    if legend:
        _legend(fig, palette.values(), ["Function entry", "Basic block"], marker="s" if labels else "o", linestyle="")
    if title:
        _title(fig, Binary(executable), **kwargs)

