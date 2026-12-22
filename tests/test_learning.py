from collections import Counter

import networkx as nx
import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')

from sheaves import Sheaf, section_from_text, sheaf_from_graph
from sheaves_learning import group_shapes, shape_similarity

PETS = ['the dog barks', 'the cat barks', 'my dog sleeps', 'my cat sleeps', 'the rain in spain']


def text_sheaf(sentences):
    sheaf = Sheaf()
    sheaf.add_sections_from(section_from_text(t) for t in sentences)
    return sheaf


def test_words_in_the_same_places_are_grouped():
    groups = [set(g) for g in text_sheaf(PETS).propose_groups(min_count=2)]
    assert {'dog', 'cat'} in groups
    assert {'barks', 'sleeps'} in groups


def test_rare_words_are_left_out():
    assert text_sheaf(PETS).propose_groups() == []
    assert all('rain' not in g for g in text_sheaf(PETS).propose_groups(min_count=2, similarity=0))


def test_proposing_changes_nothing():
    sheaf = text_sheaf(PETS)
    sheaf.propose_groups(min_count=2)
    assert not sheaf.stalks
    assert 'dog' in sheaf.pierce_all_sections()


def test_sides_tell_words_apart():
    # 'x' and 'y' have the same neighbors, on opposite sides
    sheaf = text_sheaf(['a x b', 'c x d', 'b y a', 'd y c', 'a z b', 'c z d'])
    groups = sheaf.propose_groups(min_count=2)
    assert any({'x', 'z'} <= set(g) for g in groups)
    assert not any({'x', 'y'} <= set(g) for g in groups)


def test_connectors_must_occur_together():
    # x, y: a-b and c-d. z, w: a-d and c-b. Each single neighbor is as common for all four.
    shapes = {}
    for word, places in {'x': 'ab cd', 'y': 'ab cd', 'z': 'ad cb', 'w': 'ad cb'}.items():
        shapes[word] = Counter({(('left', p[0]), ('right', p[1])): 5 for p in places.split()})
    assert sorted(sorted(g) for g in group_shapes(shapes, min_count=1)) == [['w', 'z'], ['x', 'y']]


def test_single_connectors_count_when_no_whole_place_is_shared():
    shapes = {'a': Counter({('left', 'p'): 5}), 'b': Counter({('left', 'q'): 5}), 'c': Counter({('r', 's'): 5})}
    S = shape_similarity(shapes)
    assert S[0, 1] > 0
    assert S[0, 2] == 0


def test_surest_group_comes_first():
    shapes = {'a': Counter({(1,): 9, (2,): 9}), 'b': Counter({(1,): 9, (2,): 9}),
              'c': Counter({(3,): 9, (4,): 9}), 'd': Counter({(3,): 9, (5,): 9}), 'e': Counter({(4,): 9, (5,): 9})}
    groups = group_shapes(shapes, min_count=1)
    assert set(groups[0]) == {'a', 'b'}
    assert len(groups) == 2 and set(groups[1]) == {'c', 'd', 'e'}


def test_similarity_is_symmetric_and_bounded():
    S = shape_similarity(text_sheaf(PETS).point_shapes())
    assert np.allclose(S, S.T)
    assert S.min() >= 0 and S.max() <= 1 + 1e-9


@pytest.mark.parametrize('shapes', [{}, {'a': Counter({(): 50})}, {'a': Counter({(): 50}), 'b': Counter({('x',): 50})}])
def test_nothing_in_common_gives_no_groups(shapes):
    assert group_shapes(shapes) == []


def test_accepting_a_group():
    sheaf = text_sheaf(PETS)
    sheaf.pierce_group('animal', ['dog', 'cat'])
    projection = sheaf.pierce_all_sections()
    assert projection.nodes['animal']['count'] == 4
    assert projection.edges['animal', 'barks']['count'] == 2
    assert not {'dog', 'cat'} & set(projection)


def test_an_accepted_group_is_one_connector_from_then_on():
    sheaf = text_sheaf(['the dog barks', 'the cat meows'])
    assert not any({'barks', 'meows'} <= set(g) for g in sheaf.propose_groups(min_count=1))
    sheaf.pierce_group('animal', ['dog', 'cat'])
    assert sheaf.point_shapes()['barks'] == {(('left', 'animal'),): 1}
    assert any({'barks', 'meows'} <= set(g) for g in sheaf.propose_groups(min_count=1))


def test_group_can_keep_the_name_of_a_member():
    sheaf = text_sheaf(PETS)
    sheaf.pierce_group('dog', ['dog', 'cat'])
    assert sheaf.pierce_all_sections().nodes['dog']['count'] == 4


@pytest.mark.parametrize('key, points', [('animal', ['dog', 'unicorn']), ('rain', ['dog', 'cat'])])
def test_bad_groups(key, points):
    sheaf = text_sheaf(PETS)
    with pytest.raises(ValueError):
        sheaf.pierce_group(key, points)
    assert 'dog' in sheaf.pierce_all_sections()


def test_nodes_of_a_graph_can_be_grouped():
    # The leaves of each star hang from the same node
    G = nx.Graph([('s', i) for i in range(4)] + [('t', i) for i in range(4, 8)])
    groups = sheaf_from_graph(G, lambda G: G.edges()).propose_groups(min_count=1)
    assert sorted(sorted(map(str, g)) for g in groups) == [list('0123'), list('4567')]


FLIES = ['birds fly south', 'planes fly north', 'a fly buzzed', 'the fly buzzed']
FLY_VECTORS = [[1, .1], [9, 0], [0, 1], [.1, 2]]


def test_split_follows_the_direction_of_the_vectors():
    sheaf = text_sheaf(FLIES)
    pieces = sheaf.propose_split('fly', FLY_VECTORS)
    assert [[s for _, s in p] for p in pieces] == [sheaf.sections[:2], sheaf.sections[2:]]
    assert not sheaf.stalks


def test_accepting_a_split_gives_two_points():
    sheaf = text_sheaf(FLIES)
    verb, insect = sheaf.propose_split('fly', FLY_VECTORS)
    sheaf.pierce_similar('fly (verb)', verb)
    sheaf.pierce_similar('fly (insect)', insect)
    projection = sheaf.pierce_all_sections()
    assert set(projection['fly (verb)']) == {'birds', 'south', 'planes', 'north'}
    assert set(projection['fly (insect)']) == {'a', 'the', 'buzzed'}
    assert 'fly' not in projection


def test_largest_piece_comes_first():
    pieces = text_sheaf(FLIES).propose_split('fly', [[0, 1], [1, 0], [1, .1], [1, .2]])
    assert [len(p) for p in pieces] == [3, 1]


def test_seeds_over_a_point_include_each_occurrence():
    sheaf = text_sheaf(['a fly on a fly', 'fly'])
    assert [str(n) for n, _ in sheaf.seeds_over('fly')] == ['fly', 'fly#2', 'fly']
    assert sheaf.seeds_over('z') == []


@pytest.mark.parametrize('vectors, pieces', [([[1, 0]], 1), (FLY_VECTORS + [[1, 1]], 2), (FLY_VECTORS, 5), (FLY_VECTORS, 0)])
def test_bad_splits(vectors, pieces):
    with pytest.raises(ValueError):
        text_sheaf(FLIES).propose_split('fly', vectors, pieces)


def test_split_in_one_piece_and_zero_vectors():
    assert len(text_sheaf(['a fly']).propose_split('fly', [[1, 0]], 1)) == 1
    assert len(text_sheaf(FLIES).propose_split('fly', FLY_VECTORS, 1)) == 1
    assert len(text_sheaf(FLIES).propose_split('fly', [[0, 0], [0, 0], [1, 0], [1, 0]])) == 2
