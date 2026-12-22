"""Can the test see a good cut? Two different nouns are glued into one stalk and cut apart again. See README.md."""
import json
import random
import sys
from collections import Counter

import numpy as np

from nouns import HERE, folds, noun_uses, split, targets
from predict import TRUST, interval, link_counts, score


# The rows that predict.score reads, for a stalk that blends two nouns and is cut back in two
def study_pair(uses, pair, target):
    both = [(u, noun) for noun in pair for u in uses[noun]]
    fold_of, rows = folds([u for u, _ in both]), []
    rng = random.Random(' '.join(pair))
    for fold in sorted(set(fold_of.values())):
        learn = [(u, n) for u, n in both if fold_of[u.text] != fold]
        tests = [(u, n, u.words[h]) for u, n in both if fold_of[u.text] == fold for h in u.hidden if u.words[h] in target]
        counts = {noun: link_counts([u for u, n in learn if n == noun], target) for noun in pair}
        total = counts[pair[0]] + counts[pair[1]]
        for use, noun, hidden in tests:
            others = [w for u, _, w in tests if u.text != use.text and w not in use.words
                      and target[w] != target[hidden]]
            words = target[hidden], target[rng.choice(others)] if others else None
            cell = lambda c: [c[words[0]], c[words[1]], sum(c.values())]
            rows.append({'words': words, 'uncut': cell(total), ('perfect', 2): cell(counts[noun])})
    return rows


def main():
    uses, frequency = noun_uses()
    kinds = '--words' not in sys.argv
    target, common, rng = targets(frequency, kinds), Counter(), np.random.default_rng(0)
    for word, name in target.items():
        common[name] += frequency[word]
    everything = sum(common.values())
    halves = dict(zip(('half used to choose the settings', 'unseen half'), split(uses)))
    report, best = {}, None
    for title, nouns in halves.items():
        if title == 'unseen half' and '--unseen' not in sys.argv:
            continue
        nouns = random.Random(3).sample(nouns, len(nouns))
        data = {}
        for pair in zip(nouns[::2], nouns[1::2]):
            rows = study_pair(uses, pair, target)
            data[pair] = rows, np.array([[common.get(w, 0) / everything for w in r['words']] for r in rows])
        bits = lambda *a: score(data, list(data), *a)[:, 0].mean()
        if best is None:
            trust_all = min(TRUST, key=lambda t: bits('uncut', t))
            best = trust_all, min(TRUST, key=lambda t: bits(('perfect', 2), trust_all, t))
        blend, cut = score(data, list(data), 'uncut', best[0]), score(data, list(data), ('perfect', 2), *best)
        report[title] = {'pairs of nouns': len(data), 'bits, blended': round(float(blend[:, 0].mean()), 3),
                         'bits, cut': round(float(cut[:, 0].mean()), 3),
                         'bits saved': interval(blend[:, 0] - cut[:, 0], rng),
                         'right of two, cut': round(float(cut[:, 1].mean()), 4)}
    if 'unseen half' in report:
        (HERE / ('control.json' if kinds else 'control_words.json')).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
