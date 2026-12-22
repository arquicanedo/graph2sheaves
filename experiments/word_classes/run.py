import argparse
import hashlib
import io
import json
import random
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from sheaves import germ_of, section_from_text

SOURCES = {
    'brown.zip': ('https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip',
                  '9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6'),
    'wordnet.zip': ('https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip',
                    'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'),
    'en-brown.map': ('https://raw.githubusercontent.com/slavpetrov/universal-pos-tags/master/en-brown.map',
                     '572adfd9c6f3d2ddfc1051b284daac527eb5593a0854cc9f1486168bddd1cbd0'),
}
METHODS = {
    'pairs': ['pairs'], 'pairs, sided': ['sided pairs'], 'stalk': ['stalk'], 'stalk, sided': ['sided stalk'],
    'pairs + stalk': ['pairs', 'stalk'], 'pairs + stalk, sided': ['sided pairs', 'sided stalk'],
}
COMPARISONS = [('stalk', 'pairs'), ('stalk', 'pairs, sided'), ('pairs + stalk', 'pairs'),
               ('pairs + stalk, sided', 'pairs, sided')]
WEIGHTS = ['ppmi', 'square root']
NEAREST, TARGETS, PURITY, MARGIN = 10, 1000, .9, .02


def fetch(name, folder=HERE, sources=SOURCES):
    path = folder / 'data' / name
    url, digest = sources[name]
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(urllib.request.urlopen(url).read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit('%s is not the expected file' % path)
    return data


# Sentences as lists of (word, universal tag)
def read_brown(lower=True):
    universal = dict(line.split('\t') for line in fetch('en-brown.map').decode().splitlines() if line)
    sentences, unknown = [], Counter()
    with zipfile.ZipFile(io.BytesIO(fetch('brown.zip'))) as z:
        for name in sorted(z.namelist()):
            if not name.rsplit('/', 1)[-1][:1] == 'c' or not name[-2:].isdigit():
                continue
            for line in z.read(name).decode().splitlines():
                tokens = [t.rsplit('/', 1) for t in line.split()]
                if tokens:
                    for _, tag in tokens:
                        unknown[tag] += tag.upper() not in universal
                    sentences.append([(w.lower() if lower else w, universal.get(tag.upper(), 'X')) for w, tag in tokens])
    print('%d sentences, %d words, %d with an unknown tag' % (
        len(sentences), sum(map(len, sentences)), sum(unknown.values())))
    return sentences


def count_items(texts, targets):
    return count_shapes(map(section_from_text, texts), targets)


# What each kind of item counts for every target word, read from the seeds of the sections
def count_shapes(sections, targets):
    counts = {kind: defaultdict(Counter) for kind in ('pairs', 'sided pairs', 'stalk', 'sided stalk')}
    for section in sections:
        for node in section:
            word = germ_of(node)
            if word in targets:
                for prefix, sides in (('', False), ('sided ', True)):
                    shape = section.seed_shape(node, sides)
                    counts[prefix + 'stalk'][word][shape] += 1
                    counts[prefix + 'pairs'][word].update(shape)
    return {kind: dict(rows) for kind, rows in counts.items()}


# One row of unit length per word. Items seen with a single word cannot make two words similar.
def vectors(rows, words, weight):
    spread = Counter(item for word in words for item in rows.get(word, ()))
    column = {item: i for i, item in enumerate(item for item, n in spread.items() if n > 1)}
    cells = [(r, column[item], n) for r, word in enumerate(words)
             for item, n in rows.get(word, {}).items() if item in column]
    if not cells:
        return sparse.csr_matrix((len(words), 1))
    r, c, n = map(np.array, zip(*cells))
    values = n.astype(float)
    if weight == 'square root':
        values = np.sqrt(values)
    else:
        by_word, by_item = np.bincount(r, values, len(words)), np.bincount(c, values)
        values = np.maximum(np.log(values * values.sum() / (by_word[r] * by_item[c])), 0)
    M = sparse.csr_matrix((values, (r, c)), shape=(len(words), len(column)))
    norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    return sparse.diags(np.divide(1, norms, out=np.zeros_like(norms), where=norms > 0)) @ M


def similarities(counts, words, weight):
    result = {}
    for method, kinds in METHODS.items():
        grids = []
        for kind in kinds:
            M = vectors(counts[kind], words, weight)
            grids.append((M @ M.T).toarray())
        result[method] = sum(grids) / len(grids)
    return result


# For each word, the share of its nearest words with its tag
def precision(similarity, tags):
    grid = similarity.copy()
    np.fill_diagonal(grid, -1)
    nearest = np.argsort(-grid, axis=1, kind='stable')[:, :NEAREST]
    return (tags[nearest] == tags[:, None]).mean(axis=1)


def macro(scores, tags):
    return float(np.mean([scores[tags == t].mean() for t in np.unique(tags)]))


# 95% interval of the difference between two methods, resampling words within each tag
def interval(a, b, tags, rounds=2000):
    rng = np.random.default_rng(0)
    means = [(a - b)[tags == t][rng.integers(0, (tags == t).sum(), (rounds, (tags == t).sum()))].mean(axis=1)
             for t in np.unique(tags)]
    return [float(x) for x in np.percentile(np.mean(means, axis=0), [2.5, 97.5])]


def chance(tags):
    return float(np.mean([((tags == t).sum() - 1) / (len(tags) - 1) for t in np.unique(tags)]))


# The score of each word for each method, with the weighting that suits the method best
def evaluate(counts, words, tags):
    best = {}
    for weight in WEIGHTS:
        for method, similarity in similarities(counts, words, weight).items():
            scores = precision(similarity, tags)
            if method not in best or macro(scores, tags) > macro(best[method][0], tags):
                best[method] = scores, weight
    return {m: s for m, (s, _) in best.items()}, {m: w for m, (_, w) in best.items()}


def check(name, passed, detail):
    print('%-4s %s: %s' % ('ok' if passed else 'FAIL', name, detail))
    if not passed:
        raise SystemExit('The test itself is broken, so its results would mean nothing.')


def made_up_text(kind, rng):
    words = ['w%d' % i for i in range(40)]
    rng.shuffle(words)
    tags = np.array([i % 2 for i in range(40)])
    texts = []
    for word, tag in zip(words, tags):
        for i in range(200):
            if kind == 'combination':
                # In turns, not at random: otherwise equal counts of 'a' and 'b' would give the class away
                left, right = ([('a', 'b'), ('c', 'd')] if tag else [('a', 'd'), ('c', 'b')])[i % 2]
            else:
                left = 'ab'[tag]
                right = 'noise%d' % (len(texts) if kind == 'neighbor that never repeats' else rng.randrange(5000))
            texts.append('%s %s %s' % (left, word, right))
    return texts, words, tags


def controls():
    rules = {
        'combination': lambda pairs, stalk: stalk > .95 and abs(pairs - .49) < .1,
        'neighbor that never repeats': lambda pairs, stalk: pairs > .95 and abs(stalk - .49) < .1,
        'noisy neighbor': lambda pairs, stalk: pairs > .95,
    }
    for kind, rule in rules.items():
        texts, words, tags = made_up_text(kind, random.Random(1))
        scores = {m: macro(s, tags) for m, s in evaluate(count_items(texts, set(words)), words, tags)[0].items()}
        check('made-up text, %s' % kind, rule(scores['pairs'], scores['stalk']),
              'pairs %.0f%%, stalk %.0f%% (chance 49%%)' % (100 * scores['pairs'], 100 * scores['stalk']))


def pick_targets(sentences, count=TARGETS):
    seen = defaultdict(Counter)
    for sentence in sentences:
        for word, tag in sentence:
            seen[word][tag] += 1
    pure = {}
    for word, by_tag in sorted(seen.items(), key=lambda x: (-sum(x[1].values()), x[0])):
        tag, n = by_tag.most_common(1)[0]
        if tag not in ('.', 'X') and n >= PURITY * sum(by_tag.values()):
            pure[word] = tag
            if len(pure) == count:
                break
    size = Counter(pure.values())
    chosen = [(w, t) for w, t in pure.items() if size[t] > NEAREST]
    random.Random(0).shuffle(chosen)  # so that ties are not broken by frequency
    print('words to compare:', dict(Counter(t for _, t in chosen)), '| left out:',
          {t: n for t, n in size.items() if n <= NEAREST})
    return [w for w, _ in chosen], np.array([t for _, t in chosen])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--controls', action='store_true', help='only check the test on made-up text')
    if parser.parse_args().controls:
        return controls()
    controls()

    sentences = read_brown()
    words, tags = pick_targets(sentences)
    texts = [' '.join(w for w, _ in s) for s in sentences]
    random.Random(0).shuffle(texts)
    report = {'words': len(words), 'chance': chance(tags), 'scores': {}, 'differences': {}, 'by tag': {}}

    for label, share in (('tenth', .1), ('third', 1 / 3), ('whole', 1)):
        counts = count_items(texts[:round(len(texts) * share)], set(words))
        scores, weights = evaluate(counts, words, tags)
        report['scores'][label] = {m: macro(s, tags) for m, s in scores.items()}
    report['weighting'] = weights
    for weight in WEIGHTS:
        report['scores']['whole, ' + weight] = {
            m: macro(precision(s, tags), tags) for m, s in similarities(counts, words, weight).items()}

    shuffled = np.random.default_rng(0).permutation(tags)
    noise = {m: macro(s, shuffled) for m, s in evaluate(counts, words, shuffled)[0].items()}
    check('tags shuffled', all(abs(v - chance(tags)) < .03 for v in noise.values()),
          '%.0f%% to %.0f%% (chance %.0f%%)' % (100 * min(noise.values()), 100 * max(noise.values()), 100 * chance(tags)))

    won = {}
    for a, b in COMPARISONS:
        gain, (low, high) = macro(scores[a], tags) - macro(scores[b], tags), interval(scores[a], scores[b], tags)
        won[a, b] = gain >= MARGIN and low > 0
        report['differences']['%s vs %s' % (a, b)] = {'gain': gain, 'low': low, 'high': high}
    report['by tag'] = {m: {t: float(s[tags == t].mean()) for t in np.unique(tags)} for m, s in scores.items()}
    report['verdict'] = ('pass' if won[COMPARISONS[0]] and won[COMPARISONS[1]] else
                         'help' if won[COMPARISONS[2]] or won[COMPARISONS[3]] else 'fail')

    print('\n%-22s' % 'score' + ''.join('%21s' % x for x in report['scores']))
    for m in METHODS:
        print('%-22s' % m + ''.join('%20.1f%%' % (100 * s[m]) for s in report['scores'].values()))
    print('%-22s%20.1f%%\n' % ('chance', 100 * report['chance']))
    for name, d in report['differences'].items():
        print('%-42s %+5.1f points (%+.1f to %+.1f)' % (name, *(100 * d[k] for k in ('gain', 'low', 'high'))))
    print('\nverdict:', report['verdict'])
    (HERE / 'results.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
