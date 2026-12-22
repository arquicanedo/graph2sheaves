import networkx as nx
import pytest

matplotlib = pytest.importorskip('matplotlib')
pytest.importorskip('scipy')
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sheaves import Section, Sheaf, section_from_text, sheaf_from_graph
from sheaves_drawing import COLORS, graph_layout, text_layout

FLY = ['fly like a butterfly', 'airplanes that fly', 'fly fishing', 'fly away home',
       'fly ash in concrete', 'when sparks fly', 'lets fly a kite', 'learn to fly helicopters']


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def text_sheaf(sentences):
    sheaf = Sheaf()
    sheaf.add_sections_from(section_from_text(t) for t in sentences)
    return sheaf


def dots(ax, color):
    """Where the dots with this fill are."""
    return [(round(float(l.get_xdata()[0]), 6), round(float(l.get_ydata()[0]), 6)) for l in ax.lines
            if l.get_marker() == 'o' and l.get_markerfacecolor() == color]


def strokes(ax, color):
    return [l for l in ax.lines if l.get_marker() == 'None' and l.get_color() == color]


def names(ax):
    return sorted(t.get_text() for t in ax.texts)


def boxes(ax):
    ax.figure.canvas.draw()
    return {t.get_text(): t.get_window_extent() for t in ax.texts}


def test_stacked_layers_share_positions():
    sheaf = text_sheaf(['a b c', 'b c d', 'c d e'])
    ax = sheaf.draw_stacked(names=['one', 'two', 'three'], colors=COLORS[:3])
    base = {x for x, _ in dots(ax, 'white')}
    assert len(base) == 5
    for color in COLORS[:3]:
        layer = dots(ax, color)
        assert len(layer) == 3
        assert {x for x, _ in layer} <= base
    assert names(ax) == sorted(['a', 'b', 'c', 'd', 'e', 'base', 'one', 'two', 'three'])


def test_stalks_are_vertical_and_reach_the_last_section():
    ax = text_sheaf(['a b', 'c d', 'a e']).draw_stacked(highlight='a', colors=COLORS[:3])
    stalk = strokes(ax, '#191919')
    assert len(stalk) == 3
    assert len({x for l in stalk for x in l.get_xdata()}) == 1
    assert max(y for l in stalk for y in l.get_ydata()) == pytest.approx(
        next(y for x, y in dots(ax, COLORS[2]) if x == round(stalk[0].get_xdata()[0], 6)))


def test_tallest_stalk_is_highlighted_unless_none_is_shared():
    ax = text_sheaf(FLY).draw_stacked()
    assert [t.get_text() for t in ax.texts if t.get_fontweight() == 'bold'] == ['base', 'fly']
    ax = text_sheaf(['a b', 'c d']).draw_stacked()
    assert [t.get_text() for t in ax.texts if t.get_fontweight() == 'bold'] == ['base']


def test_flat_draws_one_line_per_section_on_a_shared_link():
    ax = text_sheaf(['a b c', 'b c d']).draw_flat(colors=['#111111', '#222222'])
    assert len(strokes(ax, '#111111')) == 2
    assert len(strokes(ax, '#222222')) == 2
    segments = [tuple(l.get_xdata()) + tuple(l.get_ydata()) for c in ('#111111', '#222222') for l in strokes(ax, c)]
    assert len(set(segments)) == 4
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['Section_0', 'Section_1']


def test_flat_legend_names_a_repeated_color_once():
    ax = text_sheaf(['a b', 'b c', 'c d']).draw_flat(names=['red', 'green', 'green2'], colors=['r', 'g', 'g'])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['red', 'green']


def test_flat_with_many_sections_uses_width_for_the_count():
    ax = text_sheaf(['a b'] * 5 + ['b c'] * 4).draw_flat()
    assert ax.get_legend() is None
    assert sorted(l.get_linewidth() for l in strokes(ax, '#4a4a47')) == [2 + 1.5 * 3, 2 + 1.5 * 4]


@pytest.mark.parametrize('draw', ['draw_stacked', 'draw_flat'])
@pytest.mark.parametrize('sheaf', [
    Sheaf(),
    text_sheaf(['']),
    text_sheaf(['hello']),
    text_sheaf(['the the cat']),
    text_sheaf(['a b', 'c d']),
    text_sheaf(['a b a']),
    sheaf_from_graph(nx.path_graph(4), [[0, 1], [2, 3]]),
    sheaf_from_graph(nx.karate_club_graph(), nx.find_cliques),
], ids=['empty', 'empty section', 'one point', 'self-loop', 'two parts', 'loop', 'uncovered link', 'karate'])
def test_any_sheaf_can_be_drawn(sheaf, draw):
    ax = getattr(sheaf, draw)()
    ax.figure.canvas.draw()
    assert {str(n) for n in sheaf.full_projection()} <= set(names(ax))


def test_drawing_leaves_the_sheaf_alone():
    sheaf = text_sheaf(['a b', 'b c'])
    sheaf.pierce_similar('x', [('a', sheaf.sections[0])])
    before = sheaf.sections[0].copy()
    ax = sheaf.draw_stacked()
    sheaf.draw_flat()
    assert 'x' in names(ax) and 'a' not in names(ax)
    assert [s.projected_germ for s in sheaf.stalks] == ['x']
    assert sheaf.sections[0].same_as(before)


def test_draws_on_given_axes():
    _, ax = plt.subplots()
    assert text_sheaf(['a b']).draw_flat(ax=ax) is ax
    assert text_sheaf(['a b']).draw_stacked(ax=plt.subplots()[1]).figure is not ax.figure


@pytest.mark.parametrize('draw', ['draw_stacked', 'draw_flat'])
@pytest.mark.parametrize('bad', [{'names': ['one']}, {'colors': ['r']}, {'pos': {'a': (0, 0)}}])
def test_bad_arguments(draw, bad):
    with pytest.raises(ValueError):
        getattr(text_sheaf(['a b', 'b c']), draw)(**bad)


def test_unknown_highlight():
    with pytest.raises(ValueError):
        text_sheaf(['a b']).draw_stacked(highlight='z')


def test_text_layout_reads_left_to_right():
    pos = text_layout(text_sheaf(FLY))
    for sentence in FLY:
        xs = [pos[w][0] for w in sentence.split()]
        assert xs == sorted(xs) and len(set(xs)) == len(xs)
    assert len(set(pos.values())) == len(pos)


def test_text_layout_accepts_sentences_that_disagree():
    pos = text_layout(text_sheaf(['a b', 'b a', 'c']))
    assert set(pos) == {'a', 'b', 'c'}


def test_graph_layout_keeps_separate_parts_apart():
    pos = graph_layout(text_sheaf(['a b c', 'd e', 'f']))
    spans = sorted((min(pos[n][0] for n in part), max(pos[n][0] for n in part)) for part in ('abc', 'de', 'f'))
    assert all(right < left for (_, right), (left, _) in zip(spans, spans[1:]))


def test_names_do_not_overlap_in_the_text_example():
    sheaf = text_sheaf(FLY)
    drawn = list(boxes(sheaf.draw_stacked(pos=text_layout(sheaf), names=FLY)).values())
    assert not [1 for i, a in enumerate(drawn) for b in drawn[:i] if a.padded(4).overlaps(b.padded(4))]


def test_text_layout_draws_no_link_through_another_word_in_the_example():
    sheaf = text_sheaf(FLY)
    pos = text_layout(sheaf)
    for u, v in sheaf.full_projection().edges():
        (ax, ay), (bx, by) = pos[u], pos[v]
        for w, (x, y) in pos.items():
            if w not in (u, v) and min(ax, bx) < x < max(ax, bx):
                assert abs(ay + (by - ay) * (x - ax) / (bx - ax) - y) > .1, (u, w, v)


def test_name_stays_clear_of_a_large_circle():
    ax = text_sheaf(['a b'] * 20).draw_flat()
    box = boxes(ax)['a']
    circle = next(l for l in ax.lines if l.get_marker() == 'o')
    x, y = ax.transData.transform((circle.get_xdata()[0], circle.get_ydata()[0]))
    radius = circle.get_markersize() / 2 * ax.figure.dpi / 72
    assert max(box.x0 - x, x - box.x1, box.y0 - y, y - box.y1) >= radius


def test_link_held_by_no_section_is_dotted():
    s1, s2 = Section(), Section()
    s1.add_seed('a', ['b'])
    s2.add_seed('b', ['a'])
    sheaf = Sheaf()
    sheaf.add_sections_from([s1, s2])
    assert [l.get_linestyle() for l in strokes(sheaf.draw_flat(), '#8a8a86')] == [':']


FLIES = ['birds fly south', 'planes fly north', 'a fly buzzed', 'fly']
FLY_VECTORS = [[1, .1, 0], [9, 0, 0], [0, 1, 0], [0, 1, .5]]


def test_stalk_dots_have_the_color_of_their_piece():
    sheaf = text_sheaf(FLIES)
    seeds = sheaf.seeds_over('fly')
    ax = sheaf.draw_stalk('fly', FLY_VECTORS, [seeds[:2], seeds[2:3]], names=['verb', 'insect'])
    assert [len(dots(ax, c)) for c in (COLORS[0], COLORS[1], '#8a8a86')] == [2, 1, 1]
    assert names(ax) == sorted(['birds \u25a2 south', 'planes \u25a2 north', 'a \u25a2 buzzed', '\u25a2'])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['verb', 'insect']


def test_stalk_dots_are_near_when_vectors_are_alike():
    ax = text_sheaf(FLIES).draw_stalk('fly', FLY_VECTORS)
    x = [p[0] for p in dots(ax, COLORS[0])]
    assert abs(x[0] - x[1]) < abs(x[0] - x[2]) and abs(x[2] - x[3]) < abs(x[1] - x[3])


@pytest.mark.parametrize('sentences', [['fly'], ['a fly', 'the fly']])
def test_small_stalks_can_be_drawn(sentences):
    ax = text_sheaf(sentences).draw_stalk('fly', [[1, 0]] * len(sentences), labels=['x'] * len(sentences))
    ax.figure.canvas.draw()
    assert names(ax) == ['x'] * len(sentences)


@pytest.mark.parametrize('bad', [{'point': 'z', 'vectors': []}, {'vectors': [[1]]}, {'labels': ['x']}, {'names': ['a', 'b']}])
def test_bad_stalk_arguments(bad):
    with pytest.raises(ValueError):
        text_sheaf(FLIES).draw_stalk(**{'point': 'fly', 'vectors': FLY_VECTORS, **bad})
