import math

import networkx as nx

INK, GRAY, PLANE, PLANE_EDGE = '#191919', '#8a8a86', '#f5f5f3', '#d9d9d5'
# An ordered palette whose neighbors stay apart for color-blind readers. Do not extend it.
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']


def graph_layout(sheaf):
    """A position for each point of the base space, with separate parts placed side by side."""
    pos, left = {}, 0
    base = sheaf.full_projection()
    for part in nx.connected_components(base):
        size = math.sqrt(len(part))
        # A plain copy: self-loops and counts must not affect the layout
        G = nx.Graph(e for e in base.subgraph(part).build_graph().edges() if e[0] != e[1])
        G.add_nodes_from(part)
        local = nx.kamada_kawai_layout(G, scale=size)
        shift = left - min(x for x, _ in local.values())
        pos.update({n: (float(x + shift), float(y)) for n, (x, y) in local.items()})
        left = max(pos[n][0] for n in part) + 1
    return pos


def text_layout(sheaf):
    """Positions that read from left to right, for sections made by section_from_text().

    Each word goes one step to the right of the word before it, or as near as the sentences
    allow when they disagree. Each sentence has its own height. A word that most sentences
    share goes in the middle, and any other word at the height of one sentence that has it.
    """
    import numpy as np
    base = list(sheaf.full_projection())
    index = {n: i for i, n in enumerate(base)}
    sentences = [[sheaf.project(s, n) for n in s.nodes()] for s in sheaf.sections]
    steps = [(index[a], index[b]) for words in sentences for a, b in zip(words, words[1:]) if a != b]
    A = np.zeros((len(steps), len(base)))
    for row, (a, b) in enumerate(steps):
        A[row, a], A[row, b] = -1, 1
    x = np.linalg.lstsq(A, np.ones(len(steps)), rcond=None)[0] if steps else np.zeros(len(base))

    count = len(sentences)
    central = {n for n in base if sum(n in words for words in sentences) > count / 2}
    # From top to bottom, a sentence is followed by one that shares a word with it, if any does
    todo, height = [set(words) - central for words in sentences], {}
    lane, previous = 0, set()
    while todo:
        previous = next((words for words in todo if words & previous), todo[0])
        todo.remove(previous)
        for n in previous:
            height.setdefault(n, -lane)
        lane += 1
    # In the middle but between two sentences, so that no other word is at the same height
    middle = .5 - count // 2 if count > 1 else 0
    return {n: (float(x[i]), height.get(n, middle)) for n, i in index.items()}


def _check(sheaf, pos, names, colors):
    base = sheaf.full_projection()
    pos = graph_layout(sheaf) if pos is None else pos
    missing = [n for n in base if n not in pos]
    if missing:
        raise ValueError('no position for %r' % missing)
    names = ['Section_%d' % i for i in range(len(sheaf.sections))] if names is None else list(names)
    for what, given in (('names', names), ('colors', colors)):
        if given is not None and len(given) != len(sheaf.sections):
            raise ValueError('%s must have one entry per section' % what)
    return base, {n: tuple(pos[n]) for n in base}, names


# Moves and scales positions to fill a width x height box. A flat direction is centered.
def _fit(pos, width, height, keep_shape=False):
    if not pos:
        return {}
    xs, ys = zip(*pos.values())
    spans = max(xs) - min(xs), max(ys) - min(ys)
    scale = [box / span if span > 1e-9 else 0 for box, span in zip((width, height), spans)]
    if keep_shape:
        scale = [min([s for s in scale if s] or [0])] * 2
        width, height = (span * scale[0] for span in spans)
    middle = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return {n: (width / 2 + (x - middle[0]) * scale[0], height / 2 + (y - middle[1]) * scale[1])
            for n, (x, y) in pos.items()}


# Writes each name beside its point. Of 8 sides and 3 distances it takes the one that covers
# least, and avoids places where the name would look like it belongs to another dot.
def _place_names(ax, points, lines, dots, offset, bold=(), avoid=()):
    from matplotlib import patheffects
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    if not points:
        return
    halo = [patheffects.withStroke(linewidth=3, foreground='white')]
    renderer = FigureCanvasAgg(ax.figure).get_renderer()
    ax.apply_aspect()
    unit = ax.figure.dpi / 72
    at = {n: ax.transData.transform(p) for n, p in points.items()}
    dots = [ax.transData.transform(p) for p in dots]
    samples = []
    for a, b in lines:
        (ax_, ay), (bx, by) = ax.transData.transform(a), ax.transData.transform(b)
        samples += [(ax_ + (bx - ax_) * t / 60, ay + (by - ay) * t / 60) for t in range(61)]
    sides = [(1, 0), (-1, 0), (0, 1), (0, -1), (.7, .7), (-.7, .7), (.7, -.7), (-.7, -.7)]
    placed = [text.get_window_extent(renderer).padded(6 * unit) for text in avoid]
    for n in sorted(points, key=lambda n: -len(str(n))):
        text = ax.annotate(str(n), points[n], xytext=(0, 0), textcoords='offset points', color=INK, fontsize=10,
                           fontweight='bold' if n in bold else 'normal', path_effects=halo, zorder=1000)
        best = None
        for distance in (offset, offset * 1.6, offset * 2.4):
            for dx, dy in sides:
                place = dict(position=(dx * distance, dy * distance),
                             ha='left' if dx > 0 else 'right' if dx < 0 else 'center',
                             va='bottom' if dy > 0 else 'top' if dy < 0 else 'center')
                text.set(**place)
                box = text.get_window_extent(renderer).padded(2)
                x0, y0, x1, y1 = box.extents

                def gap(p):
                    return math.hypot(max(x0 - p[0], 0, p[0] - x1), max(y0 - p[1], 0, p[1] - y1))

                others = [gap(p) for p in dots if math.hypot(*(p - at[n])) > 1]
                cost = distance * unit * 8
                cost += 60 * unit ** 2 * sum(x0 < x < x1 and y0 < y < y1 for x, y in samples)
                cost += 5 * sum(max(0, min(x1, q.x1) - max(x0, q.x0)) * max(0, min(y1, q.y1) - max(y0, q.y0))
                                for q in placed)
                if min(others, default=math.inf) < gap(at[n]) * 1.5 + 4 * unit:
                    cost += 9000 * unit
                if best is None or cost < best[0]:
                    best = cost, place, box
        text.set(**best[1])
        placed.append(best[2])


def _new_axes(width, height):
    import matplotlib.pyplot as plt
    figure = plt.figure(figsize=(width, height))
    return figure.add_axes([0, 0, 1, 1])


def _link(ax, a, b, **style):
    if a == b:
        # Two linked seeds over the same point: a small ring that touches the point
        style.pop('solid_capstyle', None)
        ax.plot([a[0]], [a[1] + .22], 'o', ms=13, mfc='none', mec=style['color'], mew=style['lw'],
                zorder=style['zorder'])
    else:
        ax.plot([a[0], b[0]], [a[1], b[1]], **style)


def draw_stacked(sheaf, pos=None, names=None, colors=None, highlight=None, ax=None):
    base, pos, names = _check(sheaf, pos, names, colors)
    layers = {n: [] for n in base}
    for z, s in enumerate(sheaf.sections, 1):
        for n in s.nodes():
            layers[sheaf.project(s, n)].append(z)
    if highlight is None:
        tallest = max(base, key=lambda n: len(set(layers[n])), default=None)
        marked = {tallest} if tallest is not None and len(set(layers[tallest])) > 1 else set()
    elif highlight in base:
        marked = {highlight}
    else:
        raise ValueError('no stalk over %r' % (highlight,))
    colors = [COLORS[0]] * len(sheaf.sections) if colors is None else colors

    width, depth, shear, tilt, pad, step = 10, 5.7, .42, .42, .45, 3
    pos = _fit(pos, width, depth)

    # The spot on the page for (x, y) in layer z. The base is layer 0, set a little apart.
    def page(x, y, z):
        return x + shear * y, y * tilt + z * step + (1 if z else 0)

    def dot(n, z):
        return page(*pos[n], z)

    left = -.9 - .15 * max([len(str(name)) for name in names] + [4])
    right, top = width + shear * depth + 1.9, page(0, depth + pad, len(names))[1] + .4
    if ax is None:
        ax = _new_axes((right - left) * .62, (top + .7) * .62)
    ax.set(xlim=(left, right), ylim=(-.7, top), aspect='equal')
    ax.axis('off')

    titles = []
    for z, name in enumerate(['base'] + names):
        corners = [page(x, y, z) for x, y in ((-pad, -pad), (width + pad, -pad), (width + pad, depth + pad),
                                              (-pad, depth + pad))]
        ax.fill(*zip(*corners), fc=PLANE if z else 'white', ec=PLANE_EDGE if z else INK, lw=.8 if z else 1.2,
                zorder=z * 10)
        titles.append(ax.text(corners[0][0] - .2, corners[0][1] + .1, str(name), ha='right', va='bottom', color=INK,
                              fontsize=11, fontweight='normal' if z else 'bold', zorder=1000))
    for n, zs in layers.items():
        for z in range(max(zs)):
            a, b = dot(n, z), dot(n, z + 1)
            style = dict(color=INK, lw=2) if n in marked else dict(color=GRAY, lw=.8, ls=(0, (1.5, 2.5)))
            ax.plot([a[0], b[0]], [a[1], b[1]], zorder=z * 10 + (15 if n in marked else 11), **style)

    lines = [(dot(n, 0), dot(n, max(zs))) for n, zs in layers.items()]
    for z, (s, color) in enumerate(zip(sheaf.sections, colors), 1):
        for u, v in s.edges():
            a, b = (dot(sheaf.project(s, n), z) for n in (u, v))
            lines.append((a, b))
            _link(ax, a, b, color=color, lw=2.4, zorder=z * 10 + 16, solid_capstyle='round')
        for n in {sheaf.project(s, n) for n in s.nodes()}:
            ax.plot(*dot(n, z), 'o', ms=8, mfc=color, mec='white', mew=1.4, zorder=900)
    for u, v, count in base.edges(data='count'):
        _link(ax, dot(u, 0), dot(v, 0), color='#4a4a47', lw=min(1.3 + 1.2 * max(count - 1, 0), 7), zorder=6,
              ls='-' if count else ':')
    for n, count in base.nodes(data='count'):
        ax.plot(*dot(n, 0), 'o', ms=min(5 + 2 * count, 24), mfc='white', mec=INK, mew=1.4, zorder=900)

    _place_names(ax, {n: dot(n, max(zs)) for n, zs in layers.items()}, lines,
                 [dot(n, z) for n, zs in layers.items() for z in set(zs)], offset=9, bold=marked, avoid=titles)
    return ax


def draw_flat(sheaf, pos=None, names=None, colors=None, ax=None):
    from matplotlib.lines import Line2D
    base, pos, names = _check(sheaf, pos, names, colors)
    if colors is None and len(names) <= len(COLORS):
        colors = COLORS[:len(names)]
    pos = _fit(pos, 12, 8, keep_shape=True)
    width, height = (max([p[i] for p in pos.values()] + [2]) for i in (0, 1))
    if ax is None:
        ax = _new_axes(width + 3.4, height + 1.2)
    ax.set(xlim=(-1.6, width + 1.8), ylim=(-.6, height + .6), aspect='equal')
    ax.axis('off')

    held = {}
    for i, s in enumerate(sheaf.sections):
        for u, v in s.edges():
            held.setdefault(frozenset((sheaf.project(s, u), sheaf.project(s, v))), []).append(i)
    for u, v, count in base.edges(data='count'):
        a, b = pos[u], pos[v]
        length = math.dist(a, b)
        if not count:
            _link(ax, a, b, color=GRAY, lw=1.5, ls=':', zorder=3)
        elif colors is None or not length:
            _link(ax, a, b, color='#4a4a47', lw=min(2 + 1.5 * (count - 1), 14), zorder=3, solid_capstyle='round')
        else:
            sections = held[frozenset((u, v))]
            for k, i in enumerate(sections):
                shift = (k - (len(sections) - 1) / 2) * .115 / length
                dx, dy = (a[1] - b[1]) * shift, (b[0] - a[0]) * shift
                ax.plot([a[0] + dx, b[0] + dx], [a[1] + dy, b[1] + dy], color=colors[i], lw=5, zorder=3,
                        solid_capstyle='round')
    for n, count in base.nodes(data='count'):
        ax.plot(*pos[n], 'o', ms=min(8 + 3.2 * count, 36), mfc='white', mec=INK, mew=1.8, zorder=900)
    if colors is not None and len(set(colors)) > 1:
        entries = {}
        for color, name in zip(colors, names):
            entries.setdefault(color, name)
        ax.legend(handles=[Line2D([], [], color=c, lw=5, label=str(n)) for c, n in entries.items()],
                  loc='lower right', frameon=False, fontsize=11, labelcolor=INK)
    _place_names(ax, pos, [(pos[u], pos[v]) for u, v in base.edges()], list(pos.values()), offset=12)
    return ax
