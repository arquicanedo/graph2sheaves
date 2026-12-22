"""The second test in README.md: are the groups that the library proposes right?"""
import json
import random
import sys
from collections import Counter

import numpy as np

import run
from sheaves import Sheaf, section_from_text
from sheaves_learning import group_shapes

WORDS, PRECISION, COVERAGE = 2000, .9, .4


def split(words):
    order = sorted(words)
    random.Random(1).shuffle(order)
    return order[:len(order) // 2], order[len(order) // 2:]


# For each grouped word, the share of the rest of its group with its tag. Then the averages.
def grade(groups, tag, words):
    score = {w: np.mean([tag[v] == tag[w] for v in g if v != w]) for g in groups for w in g}
    by_tag = {t: [s for w, s in score.items() if tag[w] == t] for t in sorted({tag[w] for w in words})}
    return {'precision': float(np.mean(list(score.values()))) if score else 0,
            'precision, by tag': {t: float(np.mean(s)) for t, s in by_tag.items() if s},
            'coverage': len(score) / len(words), 'groups': len(groups), 'largest': max(map(len, groups), default=0)}


# Groups made the same way from sided pairs, with the cut that covers as many words
def baseline(texts, words, target):
    from scipy.cluster.hierarchy import fcluster, linkage
    S = run.similarities(run.count_items(texts, set(words)), words, 'square root')['pairs, sided']
    Z = linkage(np.clip(1 - S[np.triu_indices(len(words), 1)], 0, None), 'average')
    best = None
    for cut in np.linspace(.05, .95, 181):
        groups = {}
        for w, label in zip(words, fcluster(Z, cut, 'distance')):
            groups.setdefault(label, []).append(w)
        groups = [g for g in groups.values() if len(g) > 1]
        gap = abs(sum(map(len, groups)) / len(words) - target)
        if best is None or gap < best[0]:
            best = gap, groups
    return best[1]


def main():
    sentences = run.read_brown()
    words, tags = run.pick_targets(sentences, WORDS)
    tag = dict(zip(words, tags))
    chosen_on, unseen = split(words)
    texts = [' '.join(w for w, _ in s) for s in sentences]
    sheaf = Sheaf()
    sheaf.add_sections_from(map(section_from_text, texts))
    shapes = sheaf.point_shapes()

    report = {}
    for name, half in (('half used to choose the settings', chosen_on), ('unseen half', unseen)):
        if name != 'unseen half' or '--unseen' in sys.argv:
            groups = group_shapes({w: shapes[w] for w in half})
            report[name] = grade(groups, tag, half)
            mixed = dict(zip(half, np.random.default_rng(0).permutation([tag[w] for w in half])))
            report[name]['precision with shuffled tags'] = grade(groups, mixed, half)['precision']
            pairs = baseline(texts, half, report[name]['coverage'])
            report[name]['sided pairs, same coverage'] = grade(pairs, tag, half)
            print('\n%s: %d words %s' % (name, len(half), dict(Counter(str(tag[w]) for w in half))))
            print(json.dumps(report[name], indent=1))
            for g in groups[:12] if name != 'unseen half' else sorted(groups, key=len, reverse=True)[:12]:
                print('  ', ', '.join(g[:12]))
    if 'unseen half' in report:
        r = report['unseen half']
        report['verdict'] = 'pass' if r['precision'] >= PRECISION and r['coverage'] >= COVERAGE else 'fail'
        print('\nverdict:', report['verdict'])
        (run.HERE / 'grouping.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
