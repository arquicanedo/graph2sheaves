"""Splits the stalk of 'fly' and draws it. See README.md."""
import matplotlib
matplotlib.use('Agg')
import numpy as np

from uses import HERE, brown_uses
from sheaves import Sheaf, germ_of, section_from_text

# Given by a person after reading the pieces
NAMES = ['fly (through the air)', 'fly (insect, tool, trousers...)', 'fly (baseball)']


def words_around(node, section, reach=1):
    nodes = list(section)
    i = nodes.index(node)
    return nodes[max(i - reach, 0):i + reach + 1]


def main():
    vectors = np.load(HERE / 'data' / 'vectors.npz')['brown fly']
    sheaf, last = Sheaf(), None
    for words, _ in brown_uses('fly'):
        if words != last:  # a sentence with two uses is one section
            sheaf.add_section(section_from_text(' '.join(words)))
        last = words
    pieces = sheaf.propose_split('fly', vectors, len(NAMES))
    for name, piece in zip(NAMES, pieces):
        print('\n%s: %d uses' % (name, len(piece)))
        for node, section in piece:
            print('   ', ' '.join(str(germ_of(n)) for n in words_around(node, section, 4)))
    ax = sheaf.draw_stalk('fly', vectors, pieces, NAMES)
    ax.figure.savefig(HERE / 'stalk_of_fly.png', dpi=110, facecolor='white')

    # The base space around 'fly' once each piece has its own point
    near = Sheaf()
    for name, piece in zip(NAMES, pieces):
        for node, section in piece:
            part = section.restrict(words_around(node, section))
            near.add_section(part)
            near.pierce_similar(name.replace('fly ', ''), [(node, part)])
    ax = near.draw_flat()
    ax.figure.savefig(HERE / 'fly_split.png', dpi=110, facecolor='white')


if __name__ == '__main__':
    main()
