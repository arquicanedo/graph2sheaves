"""Draws how the stalk of 'fly' is cut in three, and how the pieces relate. See README.md."""
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from nouns import HERE, word_senses
from predict import unit
from related import NAMES, links, shared
from sheaves import Sheaf, section_from_text
from sheaves_drawing import COLORS, GRAY, INK, PLANE, PLANE_EDGE

SHORT = ['flying', 'insect or tool', 'baseball']
SHOWN = [['to', 'through', 'into', 'back', 'far', 'here', 'close'],
         ['cutters', 'dead', 'adjustable', 'screens', 'his'],
         ['ball', 'pop', 'sacrifice', 'hits', 'straight']]  # some of the neighbours of a single piece
FAN = [(112, 222), (28, 152), (-32, 72)]  # degrees, where each piece keeps them
LINE = '#b9b9b4'


def read_fly():
    vectors = unit(np.load(HERE.parent / 'word_senses' / 'data' / 'vectors.npz')['brown fly'])
    sheaf, last = Sheaf(), None
    for words, _ in word_senses.brown_uses('fly'):
        if words != last:
            sheaf.add_section(section_from_text(' '.join(words)))
        last = words
    place = {(n, id(s)): i for i, (n, s) in enumerate(sheaf.seeds_over('fly'))}
    pieces = sheaf.propose_split('fly', vectors, 3)
    piece_of = np.zeros(len(vectors), int)
    for k, (name, piece) in enumerate(zip(NAMES, pieces)):
        piece_of[[place[n, id(s)] for n, s in piece]] = k
        sheaf.pierce_similar(name, piece)
    return vectors, piece_of, [links(sheaf, name) for name in NAMES]


def heading(fig, x, y, title, text):
    fig.text(x, y, title, fontsize=17, weight='bold', color=INK, va='top')
    fig.text(x, y - .021, text, fontsize=12.5, color='#55554f', va='top', linespacing=1.4)


def panel(fig, box, xlim=None, ylim=None):
    ax = fig.add_axes(box)
    if xlim:
        ax.set(xlim=xlim, ylim=ylim)
    ax.axis('off')
    return ax


def dots(ax, x, y, color, size=62):
    ax.scatter(x, y, s=size, color=color, edgecolor='white', linewidth=1.2, zorder=4)


def ground(ax, x0, x1):
    ax.fill([x0, x1, x1 - .35, x0 - .35], [.9, .9, -1.6, -1.6], facecolor=PLANE, edgecolor=PLANE_EDGE, zorder=1)


def stalk(ax, x, colors, name):
    ax.plot([x, x], [0, len(colors) + 1], color=LINE, lw=1.6, zorder=2)
    dots(ax, [x] * len(colors), np.arange(len(colors)) + 1.8, colors)
    ax.scatter([x], [0], s=190, facecolor='white', edgecolor=INK, linewidth=2, zorder=5)
    ax.text(x, -2.1, name, ha='center', va='top', fontsize=13, color=INK, linespacing=1.3)


def draw_relations(ax, vectors, piece_of, cut):
    centres = unit([vectors[piece_of == k].mean(0) for k in range(3)])
    alike = {(i, j): float(centres[i] @ centres[j]) for i, j in combinations(range(3), 2)}
    # A triangle whose sides are how far apart the mean vectors are
    a, b, c = (1 - alike[p] for p in ((0, 1), (1, 2), (0, 2)))
    x = (a * a - b * b + c * c) / (2 * c)
    at = np.array([[0, 0], [x, np.sqrt(a * a - x * x)], [c, 0]]) * 10 / c
    everyone = set(cut[0]) & set(cut[1]) & set(cut[2])

    def link(p, q, color, n):
        ax.plot(*zip(p, q), color=color, lw=1.4 + .8 * (n - 1), alpha=1, zorder=2, solid_capstyle='round')

    def word(p, text, dx=0, dy=0, **kw):
        ax.scatter(*p, s=70, facecolor='white', edgecolor=INK, linewidth=1.5, zorder=5)
        ax.text(p[0] + dx, p[1] + dy, text, fontsize=13, color=INK, zorder=6,
                bbox=dict(facecolor='white', edgecolor='none', pad=.8), **kw)

    for k in range(3):
        for angle, w in zip(np.radians(np.linspace(*FAN[k], len(SHOWN[k]))), SHOWN[k]):
            assert sum(w in c for c in cut) == 1, w
            way = np.array([np.cos(angle), np.sin(angle)])
            p = at[k] + 2.0 * way
            link(at[k], p, COLORS[k], cut[k][w])
            side = 'left' if way[0] > .25 else 'right' if way[0] < -.25 else 'center'
            word(p, w, .2 * np.sign(way[0]) * (side != 'center'), .22 * (side == 'center') * np.sign(way[1]),
                 ha=side, va='center' if side != 'center' else 'bottom' if way[1] > 0 else 'top')

    # The neighbours that two pieces share stand between them, and those of all three in the middle
    middle = at.mean(0) + [-.25, -.35]
    for i, j in combinations(range(3), 2):
        both = sorted(set(cut[i]) & set(cut[j]) - everyone)
        side = at[j] - at[i]
        across = np.array([-side[1], side[0]]) / np.hypot(*side)
        for t, w in zip(np.linspace(-.95, .95, len(both)) if len(both) > 1 else [0], both):  # t < 0 is the inner side
            p = (at[i] + at[j]) / 2 + across * t
            for k in (i, j):
                link(at[k], p, COLORS[k], cut[k][w])
            if len(both) == 1:
                word(p, w, 0, .2, ha='center', va='bottom')
            else:
                word(p, w, .2 if t < 0 else -.2, 0, ha='left' if t < 0 else 'right', va='center')
    for w in everyone:
        for k in range(3):
            link(at[k], middle, COLORS[k], cut[k][w])
        word(middle, '“.” (full stop)', 0, -.22, ha='center', va='top')

    spots = {(0, 1): (at[0] + at[1]) / 2 + [-1.55, 1.75], (1, 2): (at[1] + at[2]) / 2 + [2.1, 1.0],
             (0, 2): (at[0] + at[2]) / 2 + [0, -1.05]}
    for (i, j), p in spots.items():
        ax.text(*p, 'likeness %.2f\n%.0f%% of links shared' % (alike[i, j], 100 * shared(cut[i], cut[j])),
                ha='center', va='center', fontsize=13, weight='bold', color=INK, linespacing=1.45,
                bbox=dict(facecolor=PLANE, edgecolor=PLANE_EDGE, boxstyle='round,pad=.45'), zorder=7)
    for k in range(3):
        n = int((piece_of == k).sum())
        ax.scatter(*at[k], s=2300, color=COLORS[k], edgecolor='white', linewidth=2, zorder=8)
        ax.text(*at[k], str(n), ha='center', va='center', fontsize=17, weight='bold', color=INK, zorder=9)
        spot, side = [((0, -.62), 'center'), ((.62, 0), 'left'), ((0, -.62), 'center')][k]
        ax.text(*(at[k] + spot), SHORT[k], ha=side, va='top' if k != 1 else 'center', fontsize=14.5, weight='bold', color=INK, zorder=9,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.2))


def main():
    vectors, piece_of, cut = read_fly()
    colors = np.array(COLORS[:3])[piece_of]
    fig = plt.figure(figsize=(16, 17), facecolor='white')
    fig.text(.04, .982, 'Cutting the stalk of “fly”', fontsize=26, weight='bold', color=INK, va='top')
    fig.text(.04, .953, 'All 33 uses of the word in the Brown corpus. Each dot is one use, in its own sentence.',
             fontsize=14.5, color='#55554f', va='top')

    heading(fig, .04, .918, '1. One stalk', 'Same word, same stalk.\nAll meanings are blended.')
    heading(fig, .30, .918, '2. BERT places each use', 'Uses with similar meanings land\nclose together. This is the cut.')
    heading(fig, .66, .918, '3. Three stalks', 'Every use goes to exactly one piece.\nEach piece gets its own point.')
    tall = (-5.5, 36)
    ax = panel(fig, [.04, .53, .18, .33], (-1.3, 1.3), tall)
    ground(ax, -.75, 1.1)
    stalk(ax, 0, [GRAY] * len(colors), 'fly')

    ax = panel(fig, [.29, .545, .29, .30])
    flat = vectors - vectors.mean(0)
    u, s, _ = np.linalg.svd(flat, full_matrices=False)
    spots = u[:, :2] * s[:2]
    dots(ax, spots[:, 0], spots[:, 1], colors, 120)
    ax.margins(.16)
    for k in range(3):
        mine = spots[piece_of == k]
        ax.text(mine[:, 0].mean(), mine[:, 1].max() + .045, SHORT[k], ha='center', va='bottom', fontsize=13.5,
                weight='bold', color=INK)

    ax = panel(fig, [.64, .53, .34, .33], (-1, 3.4), tall)
    ground(ax, -.55, 3.2)
    for k, x in enumerate((0, 1.25, 2.5)):
        stalk(ax, x, [COLORS[k]] * int((piece_of == k).sum()), 'fly\n(%s)' % SHORT[k])

    over = panel(fig, [0, 0, 1, 1], (0, 1), (0, 1))
    for x0, x1 in ((.215, .275), (.595, .645)):
        over.add_patch(FancyArrowPatch((x0, .70), (x1, .70), arrowstyle='-|>', mutation_scale=24, lw=2.4, color=INK))
    over.add_patch(FancyArrowPatch((.80, .522), (.13, .522), connectionstyle='arc3,rad=-.03', arrowstyle='-|>',
                                   mutation_scale=22, lw=2, color=GRAY, linestyle=(0, (5, 3))))
    over.text(.465, .494, 'Glue the three back together: exactly the original graph', ha='center', va='center',
              fontsize=13.5, color=INK, bbox=dict(facecolor='white', edgecolor='none', pad=4))

    heading(fig, .04, .468, '4. How the three relate',
            'No piece is linked to another. They meet only through neighbours they share, which are just little words.\n'
            'The nearer two circles are, the more alike their meanings are to BERT.')
    ax = panel(fig, [.03, .03, .94, .385])
    draw_relations(ax, vectors, piece_of, cut)
    ax.set_aspect('equal')
    ax.set(xlim=(-4.6, 14.6), ylim=(-2.6, 6.4))
    fig.text(.04, .014, 'Circles: number of uses. Small rings: words next to “fly” (a selection of those that belong to one '
             'piece, and all the shared ones). Thicker line: more links. Likeness: 1 is the same.',
             fontsize=12, color='#55554f')
    fig.savefig(HERE / 'cut_of_fly.png', dpi=100, facecolor='white')


if __name__ == '__main__':
    main()
