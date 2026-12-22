from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Hashable

import networkx as nx


# A vertex of a section is identified by its node. Its germ is the label it carries. The two
# are the same, except when a label is repeated inside one section ('a fly on a fly'): the
# first occurrence is the label itself and later ones are Occurrence(label, 2), and so on.
@dataclass(frozen=True)
class Occurrence:
    label: Hashable
    number: int

    def __str__(self):
        return '%s#%s' % (self.label, self.number)


def germ_of(node):
    return node.label if isinstance(node, Occurrence) else node


def _unique(items):
    return list(dict.fromkeys(items))


def _require_simple_graph(G):
    if G.is_directed() or G.is_multigraph():
        raise nx.NetworkXNotImplemented('only simple undirected graphs are supported')


# Given a networkx graph generate all possible seeds
def seeds_from_graph(G):
    germs = list(G.nodes())
    return germs, [list(G.neighbors(v)) for v in germs]


class Section(nx.Graph):
    """Seeds and the links between them.

    A seed is a node plus its connectors: the nodes it can link to. A link consumes one
    connector at each end, so a connector is either linked (a neighbor) or open.

    A connector can have a side, 'left' or 'right': where the node it names sits, seen from the
    seed. Sections made from text have sides, and sections made from graphs do not.
    """

    @property
    def germs(self):
        return self.nodes

    def __str__(self):
        return str(id(self))

    def copy(self, as_view=False):
        new = super().copy(as_view=as_view)
        if not as_view:
            for _, data in new.nodes(data=True):
                data['connectors'] = list(data['connectors'])
                data['sides'] = dict(data['sides'])
        return new

    # sides: connector -> 'left' or 'right', for the connectors that have one
    def add_seed(self, seed, connectors, sides=None):
        if seed in self:
            raise ValueError('%r is already in the section; use Occurrence for a repeated label' % (seed,))
        connectors, sides = _unique(connectors), dict(sides or {})
        for c, side in sides.items():
            if c not in connectors or side not in ('left', 'right'):
                raise ValueError('bad side %r for the connector %r of %r' % (side, c, seed))
        self.add_node(seed, connectors=connectors, sides=sides)

    # The side of a connector of a seed, linked or open. None if it has no side.
    def side(self, seed, connector):
        return self.nodes[seed]['sides'].get(connector)

    # The germs that a seed connects to, all together: ('barks', 'the') for 'dog' in 'the dog
    # barks', or (('left', 'the'), ('right', 'barks')) with sides. Seeds with the same shape
    # can take each other's place.
    def seed_shape(self, seed, sides=False):
        connectors = self.get_seed(seed)[1]
        shape = [(self.side(seed, c), germ_of(c)) if sides else germ_of(c) for c in connectors]
        return tuple(sorted(shape, key=repr))

    # Links two seeds if each has an open connector for the other, and the two connectors are
    # not on the same side. Returns whether it did.
    def add_link(self, src, dst):
        src_open = self.nodes[src]['connectors']
        dst_open = self.nodes[dst]['connectors']
        if dst not in src_open or src not in dst_open:
            return False
        if self.side(src, dst) is not None and self.side(src, dst) == self.side(dst, src):
            return False
        self.add_edge(src, dst)
        src_open.remove(dst)
        if src != dst:
            dst_open.remove(src)
        return True

    def add_links_from(self, link_list):
        for src, dst in link_list:
            self.add_link(src, dst)

    # Links every pair of seeds that can be linked
    def connect(self):
        for seed in self.nodes():
            for connector in list(self.nodes[seed]['connectors']):
                if connector in self:
                    self.add_link(seed, connector)

    # All open connectors, as (seed, connector) pairs
    def connectors(self):
        return [(seed, c) for seed, open_ in self.nodes(data='connectors') for c in open_]

    def is_connected(self):
        return nx.is_connected(self)

    # Returns the seed and all its connectors, linked or open
    def get_seed(self, seed):
        if seed not in self:
            return None, None
        return seed, self.get_neighbors(seed) + self.get_open_connectors(seed)

    def get_open_connectors(self, seed):
        return list(self.nodes[seed]['connectors']) if seed in self else None

    def get_neighbors(self, seed):
        return list(self.neighbors(seed)) if seed in self else None

    def restrict(self, nodes):
        """The part of this section over `nodes`. A link that is cut becomes an open connector,
        so restricting in two steps gives the same section as restricting in one."""
        keep = set(nodes)
        missing = [n for n in keep if n not in self]
        if missing:
            raise ValueError('not in the section: %r' % missing)
        part = Section()
        for n in self.nodes():
            if n in keep:
                cut = [m for m in self.neighbors(n) if m not in keep]
                part.add_seed(n, self.nodes[n]['connectors'] + cut)
                part.nodes[n].update((k, v) for k, v in self.nodes[n].items() if k != 'connectors')
                part.nodes[n]['sides'] = dict(self.nodes[n]['sides'])
        part.add_edges_from((u, v, d) for u, v, d in self.edges(data=True) if u in keep and v in keep)
        return part

    # Same seeds, same links, same open connectors and same sides
    def same_as(self, other):
        def content(s):
            return ({n: (set(d['connectors']), d['sides']) for n, d in s.nodes(data=True)},
                    {frozenset(e) for e in s.edges()})
        return content(self) == content(other)

    # The plain graph of the section. Open connectors are lost; use restrict() to keep them.
    def build_graph(self):
        G = nx.Graph()
        G.add_nodes_from(self.nodes())
        G.add_edges_from(self.edges())
        return G

    def dot(self, g, section_name, alt_name=None):
        from graphviz import escape
        names = {n: 's%s_%d' % (section_name, i) for i, n in enumerate(self.nodes())}
        # NOTE: the subgraph name needs to begin with 'cluster' (all lowercase)
        # so that Graphviz recognizes it as a special cluster subgraph
        with g.subgraph(name='cluster_' + section_name) as c:
            c.attr(label=alt_name or 'Section_' + section_name)
            for n, name in names.items():
                c.node(name, label=escape('%s_%s' % (n, section_name)))
            for u, v, count in self.edges(data='count'):
                c.edge(names[u], names[v], **({'label': str(count)} if count else {}))
        return names


# Unites sections without adding links. They must agree on their overlaps: a shared seed has
# the same connectors and sides, and two shared seeds are linked in all the sections or in none.
def _unite(sections):
    seeds, sides, linked = {}, {}, {}
    for s in sections:
        for n in s.nodes():
            connectors = s.get_seed(n)[1]
            if set(seeds.setdefault(n, connectors)) != set(connectors):
                raise ValueError('sections disagree on the connectors of %r' % (n,))
            if sides.setdefault(n, s.nodes[n]['sides']) != s.nodes[n]['sides']:
                raise ValueError('sections disagree on the sides of %r' % (n,))
            for c in connectors:
                if c in s:
                    is_link = s.has_edge(n, c)
                    if linked.setdefault((n, c), is_link) != is_link:
                        raise ValueError('sections disagree on the link %r - %r' % (n, c))
    union = Section()
    for n, connectors in seeds.items():
        union.add_seed(n, [c for c in connectors if not linked.get((n, c))])
        union.nodes[n]['sides'] = dict(sides[n])
    union.add_edges_from(pair for pair, is_link in linked.items() if is_link)
    return union, linked


def glue(sections):
    """The section whose restriction to each piece is that piece.

    Raises ValueError if the pieces disagree on an overlap. Connectors that match across two
    pieces are linked; a pair that some piece holds unlinked is left unlinked.
    """
    union, seen_together = _unite(sections)
    for u, v in union.connectors():
        if v in union and (u, v) not in seen_together and (v, u) not in seen_together:
            union.add_link(u, v)
    return union


# (semi) Definition: two connected sections can be linked together to form a larger connected
# section. Returns None if they disagree on an overlap or the link cannot be made.
def join_sections(section1, section2, seed1, seed2):
    if not (section1.is_connected() and section2.is_connected()):
        return None
    try:
        union, _ = _unite([section1, section2])
    except ValueError:
        return None
    if union.has_edge(seed1, seed2) or union.add_link(seed1, seed2):
        return union
    return None


# An open subgraph U of a graph G is defined to be a section of G.
# Edges that leave U are kept as open connectors. By default U is the whole graph.
def open_subgraph(G, germs=None):
    germs = _unique(G.nodes() if germs is None else germs)
    if isinstance(G, Section):
        return G.restrict(germs)
    _require_simple_graph(G)
    section = Section()
    for v in germs:
        section.add_seed(v, G.neighbors(v))
    section.connect()
    return section


# A collection {Ui} of open subgraphs is an open cover for an open subgraph U if the union of
# all the Ui contain U. The union joins connectors where possible, so an edge of U is covered
# when its two ends are. Returns the part of the union over U, and whether {Ui} covers U.
def open_cover(U, Ui):
    union = glue(Ui)
    part = union.restrict([n for n in U.nodes() if n in union])
    covered = len(part) == len(U) and all(part.has_edge(u, v) for u, v in U.edges())
    return part, covered


# A section from words in order and the links between them, as pairs of positions, such as the
# links of a parsed sentence. A repeated word is a new occurrence of the same germ. The side of
# a connector is given by the order of the words.
def section_from_links(words, links):
    seen = Counter()
    nodes = []
    for word in words:
        seen[word] += 1
        nodes.append(word if seen[word] == 1 else Occurrence(word, seen[word]))
    linked = [set() for _ in nodes]
    for i, j in links:
        if i == j or not (0 <= i < len(nodes) and 0 <= j < len(nodes)):
            raise ValueError('bad link between positions %r and %r' % (i, j))
        linked[i].add(j)
        linked[j].add(i)
    section = Section()
    for i, node in enumerate(nodes):
        others = sorted(linked[i])
        section.add_seed(node, [nodes[j] for j in others], {nodes[j]: 'left' if j < i else 'right' for j in others})
    section.connect()
    return section


# Each word is linked to the next
def section_from_text(text):
    words = text.split()
    return section_from_links(words, zip(range(len(words)), range(1, len(words))))


# Merges seeds into a single one named target. The links and open connectors of the merged
# seeds move to the target; links between them disappear. So does a side, where two connectors
# that become one were on different sides.
def section_quotient(section, seeds, target):
    merged = set(seeds)
    missing = [s for s in merged if s not in section]
    if missing:
        raise ValueError('not in the section: %r' % missing)
    if target in section and target not in merged:
        raise ValueError('%r is already another seed of the section' % (target,))

    def image(n):
        return target if n in merged else n

    links = [(image(u), image(v)) for u, v in section.edges() if not (u in merged and v in merged)]
    connectors, seen_sides = {}, defaultdict(set)
    for n in section.nodes():
        for c in section.get_seed(n)[1]:
            seen_sides[image(n), image(c)].add(section.side(n, c))
        connectors.setdefault(image(n), []).extend(
            image(c) for c in section.nodes[n]['connectors'] if not (n in merged and c in merged))
    linked = {pair for u, v in links for pair in ((u, v), (v, u))}
    quotient = Section()
    for n, open_ in connectors.items():
        quotient.add_seed(n, [c for c in open_ if (n, c) not in linked])
    quotient.add_edges_from(links)
    for n in quotient.nodes():
        for c in quotient.get_seed(n)[1]:
            if len(seen_sides[n, c]) == 1 and None not in seen_sides[n, c]:
                quotient.nodes[n]['sides'][c] = next(iter(seen_sides[n, c]))
    return quotient


class Stalk():
    def __init__(self, p_germ):
        self.seeds = []
        self.projected_germ = p_germ
        self.seed_map = []

    def add_seed(self, seed, seed_connectors):
        self.seeds.append((seed, seed_connectors))

    # Append seed and connectors to stalk's seeds, and map the seed to its section
    def add_seed_map(self, seed, seed_connectors, section):
        self.add_seed(seed, seed_connectors)
        self.seed_map.append(section)

    def projection(self):
        return self.projected_germ, _unique(germ_of(c) for _, connectors in self.seeds for c in connectors)

    # How many times each seed shape is in the stalk. The projection merges the shapes into a
    # single set of connectors, so it cannot tell which ones were together.
    def shapes(self, sides=False):
        return Counter(section.seed_shape(seed, sides) for (seed, _), section in zip(self.seeds, self.seed_map))

    def is_empty(self):
        return not self.seeds


# The stalk field only has individuals seeds up and down each stalk; the stalks are not linked to one-another.
class StalkField():
    def __init__(self):
        self.stalks = []

    def add_stalk(self, stalk):
        self.stalks.append(stalk)

    def projection(self):
        return [stalk.projection() for stalk in self.stalks]


class Sheaf():
    """Sections, and the projection that sends each of their seeds to a point of the base space.

    A seed projects to its germ unless pierce_similar() sends it elsewhere.
    """

    def __init__(self):
        self.stalks = []
        self.stalkfields = []
        self.sections = []
        self._assigned = {}

    # Adds a stalk, replacing the one over the same point if there is one
    def add_stalk(self, stalk):
        for i, other in enumerate(self.stalks):
            if other.projected_germ == stalk.projected_germ:
                self.stalks[i] = stalk
                return
        self.stalks.append(stalk)

    def add_stalkfield(self, stalkfield):
        self.stalkfields.append(stalkfield)

    def add_section(self, section):
        self.sections.append(section)

    def add_sections_from(self, sections):
        for s in sections:
            self.add_section(s)

    # The point of the base space that a seed of a section projects to
    def project(self, section, node):
        return self._assigned.get((section, node), germ_of(node))

    def _build_stalks(self, keys=None):
        stalks = {}
        for s in self.sections:
            for n in s.nodes():
                key = self.project(s, n)
                if keys is None or key in keys:
                    stalks.setdefault(key, Stalk(key)).add_seed_map(*s.get_seed(n), s)
        return stalks

    # Binds in a stalk all the seeds in the sheaf's sections that project to 'key'
    # returns tuple (germ, connectors)
    def pierce(self, key):
        stalk = self._build_stalks({key}).get(key)
        if stalk is None:
            return key, []
        self.add_stalk(stalk)
        return stalk.projection()

    # Sends the given (node, section) pairs to 'key', and binds them in its stalk. The choice
    # is per section, so one word can go to different points in different sections.
    def pierce_similar(self, key, list_of_pairs):
        changed = {key}
        mine = {id(s) for s in self.sections}
        for node, section in list_of_pairs:
            if id(section) not in mine:
                raise ValueError('section is not in the sheaf')
            if node not in section:
                raise ValueError('%r is not in the section' % (node,))
            changed.add(self.project(section, node))
            self._assigned[(section, node)] = key
        rebuilt = self._build_stalks(changed)
        # Stalks that lost seeds to 'key' are rebuilt, or dropped if nothing is left
        self.stalks = [rebuilt.get(s.projected_germ, s) for s in self.stalks
                       if s.projected_germ not in changed or s.projected_germ in rebuilt]
        stalk = rebuilt.get(key, Stalk(key))
        if not stalk.is_empty():
            self.add_stalk(stalk)
        mysection = Section()
        mysection.add_seed(*stalk.projection())
        return mysection

    # The seeds over a point, as (node, section) pairs, section by section
    def seeds_over(self, point):
        return [(n, s) for s in self.sections for n in s.nodes() if self.project(s, n) == point]

    def propose_split(self, point, vectors, pieces=2):
        """Splits the seeds over a point into pieces that are alike, such as the senses of a word.

        `vectors` has a row for each seed, in the order of seeds_over(point). They can come from
        anywhere, such as a language model that reads each sentence. Nothing is changed: accept a
        piece with pierce_similar('fly (baseball)', piece). The largest piece comes first. The
        number of pieces is yours to choose, and there is no check that they are real. Needs SciPy.
        """
        from sheaves_learning import split_vectors
        seeds = self.seeds_over(point)
        if len(vectors) != len(seeds):
            raise ValueError('%d vectors for %d seeds over %r' % (len(vectors), len(seeds), point))
        split = {}
        for seed, piece in zip(seeds, split_vectors(vectors, pieces)):
            split.setdefault(piece, []).append(seed)
        return sorted(split.values(), key=len, reverse=True)

    # Binds in one stalk over 'key' all the seeds over several points, such as a proposed group
    def pierce_group(self, key, points):
        points = set(points)
        pairs = {}
        for s in self.sections:
            for n in s.nodes():
                pairs.setdefault(self.project(s, n), []).append((n, s))
        missing = [p for p in points if p not in pairs]
        if missing:
            raise ValueError('nothing projects to %r' % missing)
        if key in pairs and key not in points:
            raise ValueError('%r is already another point' % (key,))
        return self.pierce_similar(key, [pair for p in points for pair in pairs[p]])

    # point -> how many times each seed shape is over it. Unlike Stalk.shapes(), connectors are
    # given by the point they project to, so groups already made count as one connector.
    def point_shapes(self, sides=True):
        shapes = defaultdict(Counter)
        for s in self.sections:
            for n in s.nodes():
                shape = [(s.side(n, c), self.project(s, c)) if sides else self.project(s, c)
                         for c in s.get_seed(n)[1]]
                shapes[self.project(s, n)][tuple(sorted(shape, key=repr))] += 1
        return dict(shapes)

    def propose_groups(self, min_count=30, similarity=.1):
        """Groups of points that occur in the same places, such as ['large', 'small', 'big'].

        Nothing is changed: accept a group with pierce_group('size', group). The surest groups
        come first, and points without enough evidence are in no group. Lower `min_count` for a
        small sheaf, at the cost of more mistakes. Needs SciPy.
        """
        from sheaves_learning import group_shapes
        return group_shapes(self.point_shapes(), min_count, similarity)

    def germs(self):
        return {germ_of(n) for s in self.sections for n in s.nodes()}

    # Plants a stalk over every point of the base space, and returns the projection
    def pierce_all_sections(self):
        built = self._build_stalks()
        self.stalks = [built.pop(s.projected_germ, s) for s in self.stalks] + list(built.values())
        return self.stalks_projection()

    def stalks_projection(self):
        """The projection of the sheaf's stalks, as a section with counts.

        A node's 'count' is the number of seeds in its stalk. An edge's 'count' is the number of
        links in the sections that project to it. It is 0 for an edge that no section holds, and
        that exists only because open connectors of different sections match. Two linked seeds
        of the same stalk give a self-loop.
        """
        points = defaultdict(set)
        for s in self.sections:
            for n in s.nodes():
                points[n].add(self.project(s, n))

        def image(section, node):
            if section is not None and node in section:
                return self.project(section, node)
            # An open connector names a seed outside its section, so its point is known only
            # if that seed projects to the same point in every other section
            return next(iter(points[node])) if len(points.get(node, ())) == 1 else germ_of(node)

        projection = Section()
        for stalk in self.stalks:
            homes = stalk.seed_map or [None] * len(stalk.seeds)
            projection.add_seed(stalk.projected_germ, [
                image(home, c) for (_, connectors), home in zip(stalk.seeds, homes) for c in connectors])
            projection.nodes[stalk.projected_germ]['count'] = len(stalk.seeds)
        projection.connect()

        nx.set_edge_attributes(projection, 0, 'count')
        for s in self.sections:
            for u, v in s.edges():
                pu, pv = self.project(s, u), self.project(s, v)
                if projection.has_edge(pu, pv):
                    projection.edges[pu, pv]['count'] += 1
        return projection

    # The projection with a stalk over every point, whether or not it has been pierced
    def full_projection(self):
        full = Sheaf()
        full.sections, full._assigned = self.sections, self._assigned
        return full.pierce_all_sections()

    def draw_stacked(self, pos=None, names=None, colors=None, highlight=None, ax=None):
        """Draws each section as a layer above the base space, so that stalks are vertical.

        A dot marks a section that has the point. Each point is named once, at the top of its
        stalk. Best with up to 8 sections. Needs Matplotlib. All arguments are optional:
        - pos: point -> (x, y), such as sheaves_drawing.text_layout(sheaf)
        - names, colors: one per section
        - highlight: the point whose stalk is drawn bold. By default, the tallest.
        Returns the Matplotlib axes.
        """
        from sheaves_drawing import draw_stacked
        return draw_stacked(self, pos, names, colors, highlight, ax)

    def draw_flat(self, pos=None, names=None, colors=None, ax=None):
        """Draws the base space from above, with one colored line per section on each link.

        Larger circles have more seeds in their stalk. With more than 8 sections and no colors
        given, links are gray and wider for higher counts. A dotted link is held by no section.
        """
        from sheaves_drawing import draw_flat
        return draw_flat(self, pos, names, colors, ax)

    def draw_stalk(self, point, vectors, pieces=None, names=None, labels=None, ax=None):
        """Draws the seeds over a point as dots, near each other when their vectors are alike.

        `vectors` is as in propose_split(), and `pieces` what it returns, to color the dots, with
        an optional name for each. A dot is labeled with the words at its sides, unless `labels`
        gives a text for each seed. Two dimensions show only part of how vectors differ.
        """
        from sheaves_drawing import draw_stalk
        return draw_stalk(self, point, vectors, pieces, names, labels, ax)

    # Returns a graphviz.Digraph. Jupyter displays it; .view() or .render() write it to disk.
    def dot(self):
        from graphviz import Digraph
        dot = Digraph('G')
        names = {s: s.dot(dot, str(i)) for i, s in enumerate(self.sections)}
        base = self.stalks_projection().dot(dot, str(len(self.sections)), alt_name='Projection')
        for stalk in self.stalks:
            tower = [names[s][seed] for (seed, _), s in zip(stalk.seeds, stalk.seed_map)]
            for a, b in zip(tower, tower[1:]):
                dot.edge(a, b, color='blue')
            if tower:
                dot.edge(tower[-1], base[stalk.projected_germ], color='#4286f4', style='dashed')
        return dot


# A cover of G: for each node, the nodes at most `radius` edges away
def neighborhoods(G, radius=1):
    return [list(nx.ego_graph(G, v, radius=radius)) for v in G.nodes()]


def sheaf_from_graph(G, cover=neighborhoods):
    """A sheaf with one section for each piece of a cover of G, and a stalk over each node.

    `cover` is a collection of groups of nodes, or a function that returns one for G, such as
    nx.find_cliques or nx.community.louvain_communities. Every node must be in some group.
    """
    _require_simple_graph(G)
    pieces = [list(piece) for piece in (cover(G) if callable(cover) else cover)]
    uncovered = set(G.nodes()).difference(*pieces)
    if uncovered:
        raise ValueError('the cover leaves out %r' % uncovered)
    sheaf = Sheaf()
    sheaf.add_sections_from(open_subgraph(G, piece) for piece in pieces)
    sheaf.pierce_all_sections()
    return sheaf
