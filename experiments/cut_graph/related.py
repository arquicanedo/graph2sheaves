"""How the three pieces of 'fly' relate to each other. See README.md."""
from collections import Counter
from itertools import combinations

import numpy as np

from nouns import HERE, word_senses
from predict import unit
from sheaves import Sheaf, germ_of, section_from_text

NAMES = ['fly (through the air)', 'fly (insect, tool, trousers...)', 'fly (baseball)']


def links(sheaf, point):
    base = sheaf.full_projection()
    return {str(germ_of(n)): base.edges[point, n]['count'] for n in base[point]}


# The share of the links of two pieces that go to the same neighbours, from 0 to 1
def shared(a, b):
    a, b = Counter(a), Counter(b)
    return sum(min(a[w] / sum(a.values()), b[w] / sum(b.values())) for w in a)


def main():
    vectors = np.load(HERE.parent / 'word_senses' / 'data' / 'vectors.npz')['brown fly']
    sheaf, last = Sheaf(), None
    for words, _ in word_senses.brown_uses('fly'):
        if words != last:
            sheaf.add_section(section_from_text(' '.join(words)))
        last = words
    whole, seeds = links(sheaf, 'fly'), sheaf.seeds_over('fly')
    pieces = sheaf.propose_split('fly', vectors, len(NAMES))
    place = {(n, id(s)): i for i, (n, s) in enumerate(seeds)}
    rows = [[place[n, id(s)] for n, s in piece] for piece in pieces]
    centres = unit([unit(vectors)[r].mean(0) for r in rows])
    for name, piece in zip(NAMES, pieces):
        sheaf.pierce_similar(name, piece)
    cut, base = {name: links(sheaf, name) for name in NAMES}, sheaf.full_projection()

    # The same question for pieces of the same sizes filled at random
    of_seed = [Counter(str(germ_of(c)) for c in s.neighbors(n)) for n, s in seeds]
    rng, by_chance = np.random.default_rng(0), {p: [] for p in combinations(range(len(NAMES)), 2)}
    ends = np.cumsum([0] + [len(r) for r in rows])
    for _ in range(1000):
        order = rng.permutation(len(seeds))
        mixed = [sum((of_seed[i] for i in order[a:b]), Counter()) for a, b in zip(ends, ends[1:])]
        for i, j in by_chance:
            by_chance[i, j].append(shared(mixed[i], mixed[j]))
    for i, j in by_chance:
        a, b = NAMES[i], NAMES[j]
        print('\n%s and %s' % (a, b))
        print('  neighbours in common: %s' % ', '.join(sorted(set(cut[a]) & set(cut[b]))))
        print('  links to the same neighbours: %.0f%%, at random %.0f%%' % (
            100 * shared(cut[a], cut[b]), 100 * np.mean(by_chance[i, j])))
        print('  closeness of their mean vectors: %.2f' % (centres[i] @ centres[j]))
        print('  linked to each other in a sentence: %s' % base.has_edge(a, b))
    sheaf.pierce_group('fly', NAMES)
    assert links(sheaf, 'fly') == whole
    print('\nGluing the three pieces gives back the graph before the cut: %d links' % sum(whole.values()))


if __name__ == '__main__':
    main()
