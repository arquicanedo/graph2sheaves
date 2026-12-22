"""Does a split of BERT's vectors follow the senses that people marked? See README.md."""
import json
import sys
from collections import Counter

import numpy as np

from uses import HERE, semcor_uses, split
from sheaves_learning import split_vectors

RIGHT, MARGIN = .7, .1


# A vector for each use that counts the words up to 5 places away, rarer words weighing more
def nearby_words(uses):
    counts = [Counter(words[max(i - 5, 0):i] + words[i + 1:i + 6]) for words, i, _ in uses]
    column = {w: k for k, w in enumerate(sorted({w for c in counts for w in c}))}
    M = np.zeros((len(uses), len(column)))
    for row, c in enumerate(counts):
        for w, n in c.items():
            M[row, column[w]] = n
    return M * np.log(len(uses) / (M > 0).sum(axis=0))


# The share of uses in the right piece, averaged over the two senses, naming the pieces the best way
def right(labels, senses):
    return max(np.mean([(labels[senses == s] == (s ^ swap)).mean() for s in (0, 1)]) for swap in (0, 1))


def main():
    uses, vectors = semcor_uses(), np.load(HERE / 'data' / 'vectors.npz')
    chosen_on, unseen = split(uses)
    rng, report = np.random.default_rng(0), {}
    for name, nouns in (('half used to choose the settings', chosen_on), ('unseen half', unseen)):
        if name == 'unseen half' and '--unseen' not in sys.argv:
            continue
        rows = []
        for noun in nouns:
            senses = np.array([int(c != uses[noun][0][2]) for _, _, c in uses[noun]])
            labels = split_vectors(vectors[noun])
            rows.append((right(labels, senses), right(split_vectors(nearby_words(uses[noun])), senses),
                         np.mean([right(labels, rng.permutation(senses)) for _ in range(20)])))
        rows = np.array(rows)
        gains = rows[:, 0] - rows[:, 1]
        low, high = np.percentile(gains[rng.integers(0, len(gains), (2000, len(gains)))].mean(axis=1), [2.5, 97.5])
        order = np.argsort(-rows[:, 0], kind='stable')
        report[name] = {
            'nouns': len(nouns), 'BERT vectors': rows[:, 0].mean(), 'nearby words': rows[:, 1].mean(),
            'senses shuffled': rows[:, 2].mean(), 'gain over nearby words': [gains.mean(), low, high],
            'nouns at least 90% right': int((rows[:, 0] >= .9).sum()), 'nouns under 60%': int((rows[:, 0] < .6).sum()),
            'by noun': {nouns[i]: round(rows[i, 0], 3) for i in order}}
    if 'unseen half' in report:
        r = report['unseen half']
        report['verdict'] = 'pass' if (r['BERT vectors'] >= RIGHT and r['gain over nearby words'][1] > 0 and
                                       r['BERT vectors'] - r['senses shuffled'] >= MARGIN) else 'fail'
        (HERE / 'check.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
