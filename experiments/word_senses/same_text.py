"""Added after the check: how much of the split is the text a use comes from? See README.md."""
import io
import re
import zipfile
from collections import Counter

import numpy as np

from uses import HERE, SOURCES, run, semcor_uses, split
from check import nearby_words, right
from sheaves_learning import split_vectors


def main():
    uses, vectors = semcor_uses(), np.load(HERE / 'data' / 'vectors.npz')
    text_of = {}
    with zipfile.ZipFile(io.BytesIO(run.fetch('semcor.zip', HERE, SOURCES))) as z:
        for name in sorted(z.namelist()):
            if re.search(r'/brown[12]/tagfiles/.*\.xml$', name):
                for sentence in re.findall(r'<s .*?</s>', z.read(name).decode(), re.S):
                    found = re.findall(r'<(?:wf|punc)[^>]*>([^<]*)<', sentence)
                    text_of[tuple(w for t in found for w in t.lower().split('_'))] = name
    rng = np.random.default_rng(0)
    for most in (50, 3, 2, 1):
        rows = []
        for noun in split(uses)[1]:
            seen, keep = Counter(), []
            for i in rng.permutation(len(uses[noun])):
                text = text_of[tuple(uses[noun][i][0])]
                seen[text] += 1
                if seen[text] <= most:
                    keep.append(i)
            kept = [uses[noun][i] for i in keep]
            senses = np.array([int(c != uses[noun][0][2]) for _, _, c in kept])
            if min(senses.sum(), (1 - senses).sum()) >= 8:
                labels = split_vectors(vectors[noun][keep])
                rows.append((right(labels, senses), right(split_vectors(nearby_words(kept)), senses),
                             np.mean([right(labels, rng.permutation(senses)) for _ in range(10)])))
        print('at most %2d uses per text: %d nouns, BERT %.1f%%, nearby words %.1f%%, shuffled %.1f%%' % (
            most, len(rows), *(100 * np.mean(rows, axis=0))))


if __name__ == '__main__':
    main()
