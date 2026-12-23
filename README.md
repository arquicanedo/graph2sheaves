# graph2sheaves
Sheaves library for graph abstractions based on NetworkX

## General
This library, inspired by [1], provides the basic functionality to create sheaves from graphs. The goal is to explore novel algorithms for graph abstraction, summarization, compositionality, and learning.

## Install
```
pip install .          # needs Python 3.9+ and NetworkX 2.6+
pip install ".[plot]"  # adds drawing
pip install ".[learn]" # adds propose_groups
```
Run the tests with `uv run pytest`.

## Usage
```python
import networkx as nx
from sheaves import Sheaf, glue, section_from_links, section_from_text, sheaf_from_graph

# One section per piece of a cover. The default cover is each node with its neighbors.
G = nx.karate_club_graph()
sheaf = sheaf_from_graph(G, cover=nx.find_cliques)
sheaf.stalks_projection()      # projects back to G

# Restriction keeps cut links as open connectors, so gluing the parts restores the whole.
s = section_from_text('the dog barks')
glue([s.restrict(['the']), s.restrict(['dog', 'barks'])]).same_as(s)      # True

# In text, a connector knows its side. A stalk counts which connectors occur together.
dogs = Sheaf()
dogs.add_sections_from(map(section_from_text, ['the dog barks', 'the dog barks', 'my dog']))
dogs.pierce('dog')
dogs.stalks[0].shapes(sides=True)
# {(('left', 'the'), ('right', 'barks')): 2, (('left', 'my'),): 1}

# Words that occur in the same places can be grouped. Nothing changes until you accept a group.
pets = Sheaf()
pets.add_sections_from(map(section_from_text, [
    'the dog barks', 'the cat barks', 'my dog sleeps', 'my cat sleeps', 'the rain in spain']))
pets.propose_groups(min_count=2)       # [['barks', 'sleeps'], ['the', 'my'], ['dog', 'cat']]
pets.pierce_group('animal', ['dog', 'cat'])

# Sections can also come from parsed sentences, as links between the positions of the words.
section_from_links(['the', 'dog', 'next', 'door', 'barks'], [(0, 1), (1, 4), (2, 3), (1, 3)])

# The projection counts the seeds over each node and the links over each edge.
text = Sheaf()
text.add_sections_from(map(section_from_text, ['fly a kite', 'fly a plane', 'a fly']))
base = text.pierce_all_sections()
base.nodes['fly']['count']      # 3
base.edges['fly', 'a']['count'] # 3

# Drawing. Both return Matplotlib axes; use ax.figure.savefig('sheaf.png') to save.
from sheaves_drawing import text_layout
text.draw_stacked(pos=text_layout(text))  # sections as layers, stalks as vertical lines
sheaf.draw_flat()                         # the base space from above
```
`pos` takes a position for each point, for when the automatic layout is not clear enough. `dot()` still returns a Graphviz drawing, which needs the Graphviz program.

## What has been measured
On English text, with the rule for success fixed before each test ([details](experiments/word_classes)):
* Stalks find parts of speech better than plain word pairs (70% against 63%), but not better than pairs that know left from right (72%).
* The groups that `propose_groups` suggests are 96% right about parts of speech. Groups from sided pairs are as good.
* Stalks do not see meaning clearly better than sided pairs, and pairs that look one word further do better than both.
* The same holds for parsed sentences: single links between words find meaning better (28%) than the library's mix of links and stalks (26%).
* With a vector from BERT for each use of a word, `propose_split` divides a stalk by sense: 79% right on nouns with two known senses, where chance gives 56%. The knowledge is BERT's. The sheaf holds the uses, splits them and shows them ([demo](experiments/word_senses)).
* Cutting a stalk this way makes the base graph better at guessing the kind of a hidden neighbour: 56% right of two, where the uncut graph gets 50% and a perfect cut of two unrelated nouns also gets 56%. BERT's vectors without a graph do slightly better, at 57% ([test](experiments/cut_graph)).

![The 33 uses of the word fly in the Brown corpus, in three clusters](experiments/word_senses/stalk_of_fly.png)

So use this library to build, see and explore sheaves of graphs, not to get better word classes than simple counts give.

## Related Work
* PySheaf: Sheaf-theoretic toolbox (https://github.com/kb1dds/pysheaf)

## Sheaves from Text
Consider the following example from [1]. 

```
'fly like a butterfly'
'airplanes that fly'
'fly fishing'
'fly away home'
'fly ash in concrete'
'when sparks fly'
'lets fly a kite'
'learn to fly helicopters'
```

In this example, every sentence represents a section in a sheaf. For every germ (i.e., word) in the sheaf's projection, a stalk is created. The resulting sheaf is shown below. Each layer is a sentence, and each vertical line is a stalk that ends in the base space. The stalk of `fly` goes through all the sentences.


![Eight sentences stacked as layers, joined by the stalk of fly](figures/sheaf_text_fly.png)

## Sheaves from Singapore Metro (Simplified)
Sections can represent metro lines where germs are the individual stations. The full Singapore MRT lines looks as follows:

![SingaporeMRT](https://upload.wikimedia.org/wikipedia/commons/thumb/6/68/Singapore_MRT_and_LRT_System_Map.svg/1920px-Singapore_MRT_and_LRT_System_Map.svg.png)

The simplified Singapore MRT red, green, blue, purple, and orange lines is:
```
red={Jurong-East, Bishan, Newton, Dhoby-Ghaut, City-Hall, Raffles-Place, Marina-Bay}
green={Jurong-East, Buona-Vista, Outram-Park, Raffles-Place, City-Hall, Bugis, Paya-Lebar, Tanah-Merah, Expo, Changi-Airport}
green2={Tanah-Merah, Tampines}
blue={Botanic-Gardens, Newton, Little-India, Bugis, Promenade, Bayfront, Chinatown, McPherson, Tampines, Expo}
purple={Serangoon, Little-India, Dhoby-Ghaut, Chinatown, Outram-Park, HarbourFront}
orange={Marina-Bay, Bayfront, Promenade, Paya-Lebar, McPherson, Serangoon, Bishan, Botanic-Gardens, Buona-Vista, HarbourFront, Marina-Bay}
orange2={Dhoby-Ghaut, Promenade}
```
The base space of the resulting sheaf is as follows. Two lines share a link where two colors run side by side, and larger circles are stations with taller stalks. `figures/make_figures.py` draws both figures.

![Map of the simplified Singapore metro](figures/sheaf_singapore_metro.png)

## References
[1] Linas Vepstas, "Sheaves: A Topological Approach to Big Data", https://arxiv.org/abs/1901.01341, 2019.  
[2] Justin Michael Curry, "Sheaves, Cosheaves and Applications", https://arxiv.org/pdf/1303.3255.pdf, 2014.

## License
MIT. See [LICENSE](LICENSE).
