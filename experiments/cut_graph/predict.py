"""Does cutting the stalk of a noun make the base graph better at guessing hidden neighbours? See README.md."""
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nouns import HERE, folds, noun_uses, split, targets
from sheaves import Sheaf, germ_of, section_from_links
from sheaves_learning import split_vectors

PIECES, NEAREST, RANDOM_CUTS = (2, 3, 4, 6, 8, 12, 16, 24, 32), (3, 5, 10, 20, 40), 5
TRUST = (10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000)  # how many links a wider count is worth
CUTS = ('BERT', 'nearby words', 'random')


def unit(M):
    M = np.asarray(M, dtype=float)
    norms = np.linalg.norm(M, axis=-1, keepdims=True)
    return M / np.where(norms > 0, norms, 1)


# One vector per use that counts its neighbours, rarer ones weighing more, without a hidden word
def neighbour_vectors(learn, tests):
    seen = Counter(w for u in learn for w in {u.words[i] for i in u.near})
    column = {w: k for k, w in enumerate(sorted(seen))}

    def vector(use, hidden=None):
        v = np.zeros(len(column))
        for i in use.near:
            if use.words[i] in column and use.words[i] != hidden:
                v[column[use.words[i]]] += np.log(len(learn) / seen[use.words[i]])
        return v
    return np.array([vector(u) for u in learn]), np.array([vector(u, h) for u, h in tests])


def link_counts(uses, target):
    return Counter(target[u.words[i]] for u in uses for i in u.near if u.words[i] in target)


# The same counts, read from the base space of a sheaf: the noun linked to its neighbours in each use
def check_with_library(noun, learn, labels):
    sheaf, pieces = Sheaf(), {}
    same = {u.words[i]: u.words[i] for u in learn for i in u.near}
    for use, label in zip(learn, labels):
        if use.near:
            words = [noun] + [use.words[i] for i in use.near]
            section = section_from_links(words, [(0, k) for k in range(1, len(words))])
            sheaf.add_section(section)
            pieces.setdefault('%s %d' % (noun, label), []).append((noun, section))

    def links(point):
        base = sheaf.full_projection()
        return {germ_of(n): base.edges[point, n]['count'] for n in base[point]}
    whole = links(noun)
    assert whole == link_counts(learn, same)
    for point, seeds in pieces.items():
        sheaf.pierce_similar(point, seeds)
    for point in pieces:
        assert links(point) == link_counts([u for u, g in zip(learn, labels) if '%s %d' % (noun, g) == point], same)
    sheaf.pierce_group(noun, list(pieces))  # gluing the pieces gives the uncut graph back
    assert links(noun) == whole


# For each hidden word and its decoy: how often the noun, and the chosen piece, is linked to it
def study(task):
    noun, uses, whole, masked, target = task
    fold_of, rng = folds(uses), np.random.default_rng(sum(map(ord, noun)))
    first = np.cumsum([0] + [len(u.hidden) for u in uses])
    rows = []
    for fold in sorted(set(fold_of.values())):
        inside = [i for i, u in enumerate(uses) if fold_of[u.text] != fold]
        learn = [uses[i] for i in inside]
        tests = [(i, first[i] + k, uses[i].words[h]) for i, u in enumerate(uses) if fold_of[u.text] == fold
                 for k, h in enumerate(u.hidden) if u.words[h] in target]
        if not tests or len(learn) < max(PIECES):
            continue
        guesses = []
        for i, _, h in tests:
            others = [w for j, _, w in tests if uses[j].text != uses[i].text and w not in uses[i].words
                      and target[w] != target[h]]
            guesses.append((target[h], target[others[rng.integers(len(others))]] if others else None))
        total = link_counts(learn, target)
        cell = lambda counts, words: [counts[words[0]], counts[words[1]], sum(counts.values())]
        out = [{'uncut': cell(total, g)} for g in guesses]

        near_learn, near_test = neighbour_vectors(learn, [(uses[i], h) for i, _, h in tests])
        views = {'BERT': (unit(whole[inside]), unit(masked[[m for _, m, _ in tests]])),
                 'nearby words': (unit(near_learn), unit(near_test))}
        for n in PIECES:
            for name, (V, T) in views.items():
                labels = split_vectors(V, n)
                used = np.unique(labels)
                centres = unit([V[labels == g].mean(0) for g in used])
                counts = {g: link_counts([u for u, x in zip(learn, labels) if x == g], target) for g in used}
                for row, g, piece in zip(out, guesses, used[(T @ centres.T).argmax(1)]):
                    row[name, n] = cell(counts[piece], g)
                if name == 'BERT':
                    if fold == 0 and n == 3:
                        check_with_library(noun, learn, labels)
                    for r in range(RANDOM_CUTS):  # pieces of the same sizes, filled at random
                        mixed = rng.permutation(labels)
                        counts = {g: link_counts([u for u, x in zip(learn, mixed) if x == g], target) for g in used}
                        for row, g, piece in zip(out, guesses, rng.choice(mixed, len(tests))):
                            row['random %d' % r, n] = cell(counts[piece], g)
        V, T = views['BERT']
        ranked = np.argsort(-(T @ V.T), axis=1)
        for m in NEAREST:
            for row, g, best in zip(out, guesses, ranked):
                row['nearest', m] = cell(link_counts([learn[i] for i in best[:m]], target), g)
        for row, g in zip(out, guesses):
            row['words'] = g
        rows += out
    return noun, rows


def cells(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


# The chance given to the hidden word and to its decoy. A piece leans on the uncut count, and that
# on how common the word is in Brown, by as many links as `trust` says.
def chances(study_rows, common, key, trust_all, trust_piece):
    c = cells(study_rows, 'uncut')
    uncut = (c[:, :2] + trust_all * common) / (c[:, 2:] + trust_all)
    if key == 'uncut':
        return uncut, uncut
    c = cells(study_rows, key)
    return (c[:, :2] + trust_piece * uncut) / (c[:, 2:] + trust_piece), uncut


# Per noun: bits needed for a hidden word, how often it beats its decoy, bits for the hidden words
# that the uncut graph links to the noun, and the share of those
def score(data, nouns, key, trust_all, trust_piece=None):
    if key[0] == 'random':
        return np.mean([score(data, nouns, ('random %d' % r, key[1]), trust_all, trust_piece)
                        for r in range(RANDOM_CUTS)], axis=0)
    result = []
    for noun in nouns:
        rows, common = data[noun]
        p, uncut = chances(rows, common, key, trust_all, trust_piece)
        fair = common[:, 1] > 0  # it has a decoy
        lift = p[fair] / uncut[fair]
        choice = np.where(np.isclose(lift[:, 0], lift[:, 1]), .5, lift[:, 0] > lift[:, 1])
        known = cells(rows, 'uncut')[:, 0] > 0
        bits = -np.log2(p[:, 0])
        result.append((bits.mean(), choice.mean(), bits[known].mean(), known.mean()))
    return np.array(result)


def interval(values, rng):
    low, high = np.percentile(values[rng.integers(0, len(values), (4000, len(values)))].mean(1), [2.5, 97.5])
    return [round(float(x), 4) for x in (values.mean(), low, high)]


def main():
    uses, frequency = noun_uses()
    kinds = '--words' not in sys.argv
    target, common = targets(frequency, kinds), Counter()
    for word, name in target.items():
        common[name] += frequency[word]
    everything = sum(common.values())
    with np.load(HERE / 'data' / 'vectors.npz') as f:
        whole, masked = f['whole'], f['masked']
    chosen_on, unseen = split(uses)
    wanted = chosen_on + (unseen if '--unseen' in sys.argv else [])
    tasks, i, j = [], 0, 0
    for noun, found in uses.items():
        n, h = len(found), sum(len(u.hidden) for u in found)
        if noun in wanted:
            tasks.append((noun, found, whole[i:i + n], masked[j:j + h], target))
        i, j = i + n, j + h
    assert (i, j) == (len(whole), len(masked))
    data = {}
    with ProcessPoolExecutor(8) as pool:
        for noun, rows in pool.map(study, tasks):
            data[noun] = rows, np.array([[common.get(w, 0) / everything for w in r['words']] for r in rows])

    # Settings, on the first half only. The uncut graph gets its best one first.
    bits = lambda *a: score(data, chosen_on, *a)[:, 0].mean()
    trust_all = min(TRUST, key=lambda t: bits('uncut', t))
    settings = {'uncut': ('uncut', trust_all)}
    for name in CUTS + ('nearest',):
        sizes = NEAREST if name == 'nearest' else PIECES
        settings[name] = min((((name, n), trust_all, t) for n in sizes for t in TRUST), key=lambda s: bits(*s))
    rng = np.random.default_rng(0)
    report = {'settings': {k: str(v) for k, v in settings.items()}}
    for title, nouns in (('half used to choose the settings', chosen_on), ('unseen half', unseen)):
        if nouns[0] not in data:
            continue
        scores = {name: score(data, nouns, *s) for name, s in settings.items()}
        saved = lambda a, b: interval(scores[b][:, 0] - scores[a][:, 0], rng)
        report[title] = {
            'nouns': len(nouns), 'hidden words': sum(len(data[n][0]) for n in nouns),
            'bits per hidden word': {k: round(float(s[:, 0].mean()), 3) for k, s in scores.items()},
            'right of two': {k: round(float(s[:, 1].mean()), 4) for k, s in scores.items()},
            'share of hidden words linked in the uncut graph': round(float(scores['uncut'][:, 3].mean()), 3),
            'bits, linked hidden words only': {k: round(float(s[:, 2].mean()), 3) for k, s in scores.items()},
            'bits saved, BERT cut over uncut': saved('BERT', 'uncut'),
            'bits saved, BERT cut over random cut': saved('BERT', 'random'),
            'bits saved, BERT cut over nearby-words cut': saved('BERT', 'nearby words'),
            'bits saved, BERT cut over nearest uses': saved('BERT', 'nearest'),
            'nouns where the BERT cut saves bits': int((scores['BERT'][:, 0] < scores['uncut'][:, 0]).sum()),
            'by number of pieces, saved over uncut': {
                n: round(max(float((scores['uncut'][:, 0] - score(data, nouns, ('BERT', n), trust_all, t)[:, 0]).mean())
                             for t in TRUST), 4) for n in PIECES}}
    if 'unseen half' in report:
        r = report['unseen half']
        report['verdict'] = 'pass' if all(r['bits saved, BERT cut over ' + k][1] > 0 for k in (
            'uncut', 'random cut', 'nearby-words cut')) else 'fail'
        (HERE / ('predict.json' if kinds else 'predict_words.json')).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
