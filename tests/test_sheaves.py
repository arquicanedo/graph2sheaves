import random
from collections import Counter

import networkx as nx
import pytest

from sheaves import (
    Occurrence, Section, Sheaf, Stalk, StalkField, germ_of, glue, join_sections, neighborhoods,
    open_cover, open_subgraph, section_from_links, section_from_text, section_quotient, seeds_from_graph,
    sheaf_from_graph,
)

FLY = ['fly like a butterfly', 'airplanes that fly', 'fly fishing', 'fly away home',
       'fly ash in concrete', 'when sparks fly', 'lets fly a kite', 'learn to fly helicopters']

METRO = [
    'Jurong-East Bishan Newton Dhoby-Ghaut City-Hall Raffles-Place Marina-Bay',
    'Jurong-East Buona-Vista Outram-Park Raffles-Place City-Hall Bugis Paya-Lebar Tanah-Merah Expo Changi-Airport',
    'Tanah-Merah Tampines',
    'Botanic-Gardens Newton Little-India Bugis Promenade Bayfront Chinatown McPherson Tampines Expo',
    'Serangoon Little-India Dhoby-Ghaut Chinatown Outram-Park HarbourFront',
    'Marina-Bay Bayfront Promenade Paya-Lebar McPherson Serangoon Bishan Botanic-Gardens Buona-Vista '
    'HarbourFront Marina-Bay',
    'Dhoby-Ghaut Promenade',
]


def edges(g):
    return {frozenset(e) for e in g.edges()}


def pairs(text):
    return {frozenset(p) for p in text.split()}


def open_connectors(section):
    return {n: set(c) for n, c in section.nodes(data='connectors')}


def text_sheaf(sentences):
    sheaf = Sheaf()
    sheaf.add_sections_from(section_from_text(t) for t in sentences)
    return sheaf


@pytest.fixture
def diamond():
    return nx.Graph([('a', 'b'), ('a', 'c'), ('b', 'c'), ('b', 'd'), ('c', 'd')])


def random_cases():
    """Random integer graphs, half of them with a self-loop, and a random cover of each."""
    for seed in range(60):
        rng = random.Random(seed)
        G = nx.gnp_random_graph(rng.randint(1, 9), rng.random(), seed=seed)
        if seed % 2:
            G.add_edge(0, 0)
        nodes = list(G)
        cover = [rng.sample(nodes, rng.randint(0, len(nodes))) for _ in range(3)]
        cover.append([n for n in nodes if not any(n in piece for piece in cover)])
        yield rng, G, cover


# --- Sections and links

def test_link_consumes_a_connector_at_each_end():
    s = Section()
    s.add_seed('a', ['b', 'c'])
    s.add_seed('b', ['a'])
    assert s.add_link('a', 'b')
    assert open_connectors(s) == {'a': {'c'}, 'b': set()}
    assert s.connectors() == [('a', 'c')]
    assert s.get_seed('a') == ('a', ['b', 'c'])
    assert not s.add_link('a', 'b')


def test_link_needs_a_connector_at_both_ends():
    s = Section()
    s.add_seed('a', ['b'])
    s.add_seed('b', ['c'])
    assert not s.add_link('a', 'b')
    assert not edges(s)


def test_section_does_not_share_connector_lists():
    mine = ['b']
    s = Section()
    s.add_seed('a', mine)
    s.add_seed('b', ['a'])
    s.copy().connect()
    assert s.connectors() == [('a', 'b'), ('b', 'a')]
    s.connect()
    assert mine == ['b']


def test_adding_a_seed_twice_is_an_error():
    s = section_from_text('a b')
    with pytest.raises(ValueError):
        s.add_seed('a', ['z'])


def test_seeds_from_graph(diamond):
    germs, connectors = seeds_from_graph(diamond)
    assert dict(zip(germs, map(set, connectors)))['b'] == {'a', 'c', 'd'}


# --- Node identity

def test_text_section():
    s = section_from_text('the dog barks')
    assert edges(s) == {frozenset(('the', 'dog')), frozenset(('dog', 'barks'))}
    assert not s.connectors()


@pytest.mark.parametrize('text, nodes', [('', 0), ('hello', 1)])
def test_short_text(text, nodes):
    s = section_from_text(text)
    assert (len(s), s.number_of_edges(), s.connectors()) == (nodes, 0, [])


def test_section_from_links():
    # A parsed sentence: 'dog' is linked to 'barks', far away, and not to 'next', beside it
    s = section_from_links('the dog next door barks'.split(), [(1, 0), (4, 1), (3, 2), (1, 3)])
    assert edges(s) == {frozenset(p) for p in [('the', 'dog'), ('dog', 'barks'), ('next', 'door'), ('dog', 'door')]}
    assert s.seed_shape('dog', sides=True) == (('left', 'the'), ('right', 'barks'), ('right', 'door'))
    assert not s.connectors()


def test_links_may_leave_words_alone_and_repeat_them():
    s = section_from_links(['a', 'b', 'a', 'c'], [(0, 1), (1, 2), (2, 1)])
    assert s.seed_shape('b', sides=True) == (('left', 'a'), ('right', 'a'))
    assert s.seed_shape('c') == ()


@pytest.mark.parametrize('link', [(0, 0), (0, 2), (-1, 0)])
def test_bad_links(link):
    with pytest.raises(ValueError):
        section_from_links(['a', 'b'], [link])


def test_repeated_word_keeps_both_occurrences():
    s = section_from_text('a fly on a fly')
    assert [germ_of(n) for n in s] == ['a', 'fly', 'on', 'a', 'fly']
    assert list(nx.path_graph(5).degree) == list(enumerate(d for _, d in s.degree))
    assert s.has_edge(Occurrence('a', 2), Occurrence('fly', 2))
    assert not s.connectors()


def test_integer_nodes_including_zero():
    sheaf = sheaf_from_graph(nx.path_graph(3), [[0, 1, 2]])
    assert edges(sheaf.stalks_projection()) == {frozenset((0, 1)), frozenset((1, 2))}
    assert sheaf.pierce(0) == (0, [1])
    assert len(sheaf.stalks) == 3


# --- Restriction (Vepstas: identity and composition)

def test_restriction_keeps_cut_links_as_connectors(diamond):
    U = open_subgraph(diamond)
    assert open_connectors(U.restrict(['a', 'd'])) == {'a': {'b', 'c'}, 'd': {'b', 'c'}}
    assert U.restrict(['a', 'c', 'd']).restrict(['a', 'd']).same_as(U.restrict(['a', 'd']))


def test_restriction_axioms():
    for rng, G, _ in random_cases():
        U = open_subgraph(G)
        V = [n for n in U if rng.random() < .7]
        W = [n for n in V if rng.random() < .7]
        assert U.restrict(U.nodes()).same_as(U)
        assert U.restrict(V).restrict(W).same_as(U.restrict(W))
        assert U.restrict(V).same_as(open_subgraph(G, V))
        assert open_subgraph(U.restrict(V), W).same_as(U.restrict(W))


def test_restriction_outside_the_section_is_an_error(diamond):
    with pytest.raises(ValueError):
        open_subgraph(diamond, ['a', 'b']).restrict(['a', 'd'])


# --- Gluing (Vepstas: locality and gluing)

def test_gluing_axioms():
    for _, G, cover in random_cases():
        U = open_subgraph(G)
        pieces = [U.restrict(piece) for piece in cover]
        whole = glue(pieces)
        assert whole.same_as(U)
        for piece, nodes in zip(pieces, cover):
            assert whole.restrict(nodes).same_as(piece)


def test_glue_overlap_leaves_no_stale_connector(diamond):
    s = glue([open_subgraph(diamond, ['a', 'b']), open_subgraph(diamond, ['b', 'd'])])
    assert edges(s) == pairs('ab bd')
    assert open_connectors(s) == {'a': {'c'}, 'b': {'c'}, 'd': {'c'}}


def test_glue_rejects_sections_that_disagree():
    # Sections without sides, so that it is not the sides that disagree
    ab, bc = open_subgraph(nx.Graph(['ab'])), open_subgraph(nx.Graph(['bc']))
    with pytest.raises(ValueError):
        glue([ab, bc])
    unlinked = Section()
    unlinked.add_seed('a', ['b'])
    unlinked.add_seed('b', ['a'])
    with pytest.raises(ValueError):
        glue([ab, unlinked])
    assert glue([unlinked]).same_as(unlinked)


def test_glue_nothing():
    assert len(glue([])) == 0


def test_join_sections():
    s1 = Section()
    s1.add_seed('a', ['b', 'c'])
    s1.add_seed('b', ['a'])
    s1.connect()
    s2 = Section()
    s2.add_seed('c', ['d', 'a'])
    s2.add_seed('d', ['c'])
    s2.connect()
    joined = join_sections(s2, s1, 'c', 'a')
    assert edges(joined) == pairs('ab ac cd')
    assert not joined.connectors()
    assert s1.connectors() == [('a', 'c')]


def test_join_fails_when_the_link_cannot_be_made(diamond):
    assert join_sections(section_from_text('a b'), section_from_text('c d'), 'b', 'c') is None
    assert join_sections(section_from_text('a b'), section_from_text('b c'), 'a', 'c') is None
    ab, bd = open_subgraph(diamond, ['a', 'b']), open_subgraph(diamond, ['b', 'd'])
    assert join_sections(ab, bd, 'a', 'd') is None


# --- Sides

def test_text_gives_sides():
    s = section_from_text('the dog barks')
    assert (s.side('dog', 'the'), s.side('dog', 'barks')) == ('left', 'right')
    assert (s.side('the', 'dog'), s.side('barks', 'dog')) == ('right', 'left')
    assert open_subgraph(nx.path_graph(2)).side(0, 1) is None


def test_link_needs_opposite_sides():
    def section(a_sees_b, b_sees_a):
        s = Section()
        s.add_seed('a', ['b'], {'b': a_sees_b} if a_sees_b else None)
        s.add_seed('b', ['a'], {'a': b_sees_a} if b_sees_a else None)
        return s
    assert section('right', 'left').add_link('a', 'b')
    assert section('right', None).add_link('a', 'b')
    s = section('right', 'right')
    assert not s.add_link('a', 'b')
    assert s.connectors() == [('a', 'b'), ('b', 'a')]


@pytest.mark.parametrize('sides', [{'z': 'left'}, {'b': 'up'}])
def test_bad_side_is_an_error(sides):
    with pytest.raises(ValueError):
        Section().add_seed('a', ['b'], sides)


def test_axioms_hold_with_sides():
    for seed in range(60):
        rng = random.Random(seed)
        whole = section_from_text(' '.join(rng.choice('abcd') for _ in range(rng.randint(1, 9))))
        nodes = list(whole)
        cover = [rng.sample(nodes, rng.randint(0, len(nodes))) for _ in range(2)]
        cover.append([n for n in nodes if not any(n in piece for piece in cover)])
        assert glue([whole.restrict(piece) for piece in cover]).same_as(whole)
        W = [n for n in cover[0] if rng.random() < .7]
        assert whole.restrict(cover[0]).restrict(W).same_as(whole.restrict(W))


def test_order_makes_a_different_section():
    assert not section_from_text('a b').same_as(section_from_text('b a'))
    with pytest.raises(ValueError):
        glue([section_from_text('a b'), section_from_text('b a')])


def test_sides_are_not_shared_between_sections():
    s = section_from_text('a b')
    for other in (s.copy(), s.restrict(['a', 'b']), glue([s])):
        other.nodes['a']['sides'].clear()
    assert s.side('a', 'b') == 'right'


def test_quotient_keeps_a_side_unless_it_is_ambiguous():
    q = section_quotient(section_from_text('a b c d'), ['b', 'c'], 'x')
    assert (q.side('x', 'a'), q.side('x', 'd'), q.side('d', 'x')) == ('left', 'right', 'left')
    q = section_quotient(section_from_text('a b c d'), ['a', 'c'], 'x')
    assert q.side('b', 'x') is None and q.side('x', 'b') is None
    assert q.side('d', 'x') == 'left'


def test_stalk_shapes_keep_connectors_together():
    sheaf = text_sheaf(['the dog barks', 'the dog barks', 'barks dog the', 'dog'])
    sheaf.pierce('dog')
    stalk = sheaf.stalks[0]
    assert stalk.shapes() == {('barks', 'the'): 3, (): 1}
    assert stalk.shapes(sides=True) == {
        (('left', 'the'), ('right', 'barks')): 2, (('left', 'barks'), ('right', 'the')): 1, (): 1}


def test_shape_counts_a_word_that_is_on_both_sides():
    s = section_from_text('a b a')
    assert s.seed_shape('b') == ('a', 'a')
    assert s.seed_shape('b', sides=True) == (('left', 'a'), ('right', 'a'))


# --- Open covers

@pytest.mark.parametrize('U, pieces, covers', [
    ('abcd', ['ab', 'bc'], False),
    ('abcd', ['ab', 'bc', 'd'], True),
    ('abcd', ['a', 'b', 'c', 'd'], True),
    ('abcd', ['abcd'], True),
    ('ab', ['abcd'], True),
    ('ad', ['a'], False),
    ('ad', [], False),
])
def test_open_cover(diamond, U, pieces, covers):
    U = open_subgraph(diamond, U)
    union, result = open_cover(U, [open_subgraph(diamond, p) for p in pieces])
    assert result is covers
    assert set(union) == set(U) & set(''.join(pieces))
    assert union.same_as(U) is covers


def test_cover_must_hold_the_edges_too():
    pieces = [section_from_text('a'), section_from_text('b')]
    assert open_cover(section_from_text('a b'), pieces)[1] is False


# --- Quotient

def test_quotient():
    s = open_subgraph(nx.Graph([('a', 'b'), ('a', 'c'), ('a', 'd'), ('e', 'b'), ('e', 'c'), ('e', 'd')]))
    q = section_quotient(s, ['b', 'c', 'd'], 'x')
    assert edges(q) == pairs('ax ex')
    assert not q.connectors()


def test_quotient_of_adjacent_seeds():
    s = open_subgraph(nx.Graph(['ab', 'bc', 'cd']))
    assert edges(section_quotient(s, ['b', 'c'], 'x')) == pairs('ax xd')
    assert edges(section_quotient(s, ['b', 'c'], 'b')) == pairs('ab bd')


def test_quotient_moves_open_connectors_and_keeps_its_input():
    s = open_subgraph(nx.Graph(['ab', 'bz', 'ay']), ['a', 'b'])
    before = s.copy()
    q = section_quotient(s, ['b'], 'x')
    assert open_connectors(q) == {'a': {'y'}, 'x': {'z'}}
    assert s.same_as(before)


def test_quotient_drops_open_connectors_between_merged_seeds():
    s = Section()
    s.add_seed('a', ['b', 'c'])
    s.add_seed('b', ['a'])
    assert open_connectors(section_quotient(s, ['a', 'b'], 'x')) == {'x': {'c'}}


def test_quotient_target_cannot_be_another_seed():
    with pytest.raises(ValueError):
        section_quotient(section_from_text('a b c'), ['a'], 'c')


def test_quotient_matches_networkx():
    for rng, G, _ in random_cases():
        G.remove_edges_from(list(nx.selfloop_edges(G)))
        merged = {n for n in G if rng.random() < .5} or {0}
        expected = nx.quotient_graph(G, [merged] + [{n} for n in G if n not in merged])
        q = section_quotient(open_subgraph(G), merged, 'x')
        name = {block: 'x' if set(block) == merged else next(iter(block)) for block in expected}
        assert set(q) == set(name.values())
        assert edges(q) == edges(nx.relabel_nodes(expected, name))


# --- Stalks and projection

def test_stalk_projection():
    stalk = Stalk('x')
    assert stalk.is_empty()
    stalk.add_seed('a', ['b', 'c'])
    stalk.add_seed('d', ['c', 'e'])
    field = StalkField()
    field.add_stalk(stalk)
    assert field.projection() == [('x', ['b', 'c', 'e'])]


def test_pierce():
    sheaf = text_sheaf(FLY)
    germ, connectors = sheaf.pierce('fly')
    assert germ == 'fly'
    assert set(connectors) == {'like', 'that', 'fishing', 'away', 'ash', 'sparks', 'lets', 'a', 'to', 'helicopters'}
    assert len(sheaf.stalks[0].seeds) == 8


def test_piercing_again_replaces_the_stalk():
    sheaf = text_sheaf(['a b'])
    sheaf.pierce('a')
    sheaf.pierce('a')
    sheaf.add_section(section_from_text('a c'))
    sheaf.pierce('a')
    assert [len(s.seeds) for s in sheaf.stalks] == [2]


def test_piercing_an_absent_germ_plants_nothing():
    sheaf = text_sheaf(['a b'])
    assert sheaf.pierce('z') == ('z', [])
    assert not sheaf.stalks


def test_metro_projection_is_the_whole_network():
    network = nx.Graph()
    for line in METRO:
        nx.add_path(network, line.split())
    projection = text_sheaf(METRO).pierce_all_sections()
    assert projection.has_edge('Marina-Bay', 'Bayfront')
    assert edges(projection) == edges(network)
    assert set(projection) == set(network)


def test_pierce_similar_projects_connectors_too():
    sheaf = text_sheaf(['the dog barks', 'my cat meows', 'John has a bird that chirps'])
    dog, cat, bird = sheaf.sections
    animal = sheaf.pierce_similar('animal', [('dog', dog), ('cat', cat), ('bird', bird)])
    assert set(animal.nodes['animal']['connectors']) == {'the', 'barks', 'my', 'meows', 'a', 'that'}
    sheaf.pierce_similar('sound', [('barks', dog), ('meows', cat), ('chirps', bird)])
    projection = sheaf.pierce_all_sections()
    assert projection.edges['animal', 'sound']['count'] == 2
    assert 'dog' not in projection


def test_open_connector_projects_with_the_seed_it_names():
    whole = section_from_text('the dog barks')
    left, right = whole.restrict(['the', 'dog']), whole.restrict(['barks'])
    sheaf = Sheaf()
    sheaf.add_sections_from([left, right])
    sheaf.pierce_similar('animal', [('dog', left)])
    sheaf.pierce_similar('sound', [('barks', right)])
    assert edges(sheaf.pierce_all_sections()) == {frozenset(('the', 'animal')), frozenset(('animal', 'sound'))}


def test_pierce_similar_rejects_what_is_not_in_the_sheaf():
    sheaf = text_sheaf(['a b'])
    with pytest.raises(ValueError):
        sheaf.pierce_similar('x', [('a', section_from_text('a b'))])
    with pytest.raises(ValueError):
        sheaf.pierce_similar('x', [('z', sheaf.sections[0])])
    assert not sheaf.stalks


def test_one_word_can_project_to_two_points():
    sheaf = text_sheaf(['a fly landed', 'birds fly south'])
    insect, verb = sheaf.sections
    sheaf.pierce('fly')
    sheaf.pierce_similar('fly-insect', [('fly', insect)])
    sheaf.pierce_similar('fly-verb', [('fly', verb)])
    assert [s.projected_germ for s in sheaf.stalks] == ['fly-insect', 'fly-verb']
    projection = sheaf.pierce_all_sections()
    assert set(projection['fly-insect']) == {'a', 'landed'}
    assert set(projection['fly-verb']) == {'birds', 'south'}


# --- Counts

def test_projection_counts():
    projection = text_sheaf(['fly a kite', 'fly a plane', 'a fly']).pierce_all_sections()
    assert dict(projection.nodes(data='count')) == {'fly': 3, 'a': 3, 'kite': 1, 'plane': 1}
    assert projection.edges['fly', 'a']['count'] == 3
    assert projection.edges['a', 'kite']['count'] == 1


def test_counts_match_the_text():
    for sentences in (FLY, METRO, ['the the cat', 'a fly on a fly']):
        words, bigrams = Counter(), Counter()
        for s in sentences:
            tokens = s.split()
            words.update(tokens)
            bigrams.update(map(frozenset, zip(tokens, tokens[1:])))
        projection = text_sheaf(sentences).pierce_all_sections()
        assert dict(projection.nodes(data='count')) == words
        assert {frozenset((u, v)): c for u, v, c in projection.edges(data='count')} == bigrams


def test_link_that_no_section_holds_counts_zero():
    sheaf = sheaf_from_graph(nx.path_graph(2), [[0], [1]])
    assert sheaf.stalks_projection().edges[0, 1]['count'] == 0


# --- Sheaves from graphs

@pytest.mark.parametrize('cover', [neighborhoods, nx.find_cliques, nx.connected_components, lambda G: [[v] for v in G]])
def test_sheaf_from_graph_projects_back_to_the_graph(cover):
    G = nx.karate_club_graph()
    sheaf = sheaf_from_graph(G, cover)
    projection = sheaf.stalks_projection()
    assert set(projection) == set(G)
    assert edges(projection) == edges(G)
    assert glue(sheaf.sections).same_as(open_subgraph(G))


def test_sheaf_from_random_covers():
    for _, G, cover in random_cases():
        projection = sheaf_from_graph(G, cover).stalks_projection()
        assert set(projection) == set(G)
        assert edges(projection) == edges(G)
        for u, v, count in projection.edges(data='count'):
            assert count == sum(u in piece and v in piece for piece in cover)


def test_sheaf_from_graph_rejects_bad_input():
    with pytest.raises(ValueError):
        sheaf_from_graph(nx.path_graph(3), [[0, 1]])
    with pytest.raises(nx.NetworkXNotImplemented):
        sheaf_from_graph(nx.DiGraph([(0, 1)]))


def test_empty_graph():
    assert len(sheaf_from_graph(nx.Graph()).stalks_projection()) == 0


# --- Drawing

def test_dot_draws_every_seed_link_and_stalk():
    pytest.importorskip('graphviz')
    sheaf = sheaf_from_graph(nx.path_graph(3), [[0, 1], [1, 2]])
    source = sheaf.dot().source
    assert source.count('subgraph') == 3
    assert source.count('dashed') == 3
    assert source.count('color=blue') == 1


def test_library_prints_nothing(capsys):
    text_sheaf(FLY).pierce_all_sections()
    sheaf_from_graph(nx.path_graph(3))
    assert capsys.readouterr().out == ''
