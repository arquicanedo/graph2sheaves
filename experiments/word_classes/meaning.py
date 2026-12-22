"""The third test in README.md: do stalks see meaning that word pairs miss?"""
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

import run
from sheaves_learning import group_shapes, shape_similarity

NEAREST, MIN_COUNT, MARGIN = 5, 30, .02
KIND = {'NOUN': '1', 'VERB': '2'}
ENDINGS = {
    'NOUN': [('s', ''), ('ses', 's'), ('ves', 'f'), ('xes', 'x'), ('zes', 'z'), ('ches', 'ch'), ('shes', 'sh'),
             ('men', 'man'), ('ies', 'y')],
    'VERB': [('s', ''), ('ies', 'y'), ('es', 'e'), ('es', ''), ('ed', 'e'), ('ed', ''), ('ing', 'e'), ('ing', '')],
}


# word, tag -> its category and its base form, or None if WordNet does not settle it
def read_wordnet():
    with zipfile.ZipFile(io.BytesIO(run.fetch('wordnet.zip'))) as z:
        def lines(name):
            return z.read('wordnet/' + name).decode().splitlines()
        names = {l.split()[0]: l.split()[1] for l in lines('lexnames')}
        irregular = {tag: {l.split()[0]: l.split()[1:] for l in lines(tag.lower() + '.exc')} for tag in KIND}
        uses = defaultdict(Counter)
        for line in lines('index.sense'):
            key, _, _, count = line.split()
            lemma, rest = key.split('%')
            kind, category = rest.split(':')[:2]
            uses[lemma, kind][names[category]] += int(count)

    def label(word, tag):
        forms = {word, *irregular[tag].get(word, [])}
        forms |= {word[:-len(end)] + new for end, new in ENDINGS[tag] if word.endswith(end)}
        found = {f: uses[f, KIND[tag]] for f in sorted(forms) if sum(uses.get((f, KIND[tag]), {}).values())}
        if not found:
            return None
        total = sum(found.values(), Counter())
        category, n = total.most_common(1)[0]
        if n <= sum(total.values()) / 2 or category == 'noun.Tops':
            return None
        return category, max(found, key=lambda f: sum(found[f].values()))
    return label


# Counts of neighbors up to `reach` words away, with or without their position
def far_pairs(texts, words, reach, position):
    counts, words = {w: Counter() for w in words}, set(words)
    for text in texts:
        tokens = text.split()
        for i, w in enumerate(tokens):
            if w in words:
                for j in range(max(i - reach, 0), min(i + reach + 1, len(tokens))):
                    if j != i:
                        counts[w][(j - i, tokens[j]) if position else tokens[j]] += 1
    return counts


# For each word, the share of its k nearest allowed words with its category
def nearest(S, allowed, categories, k):
    grid = np.where(allowed, S, -1)
    top = np.argsort(-grid, axis=1, kind='stable')[:, :k]
    return (categories[top] == categories[:, None]).mean(axis=1)


# The same share for the words that are grouped together
def grade_groups(groups, index, allowed, categories):
    scores, pairs = [], 0
    for g in groups:
        members = [index[w] for w in g if w in index]
        for i in members:
            mates = [j for j in members if allowed[i, j]]
            pairs += len(mates)
            if mates:
                scores.append(np.mean(categories[mates] == categories[i]))
    return {'same category': float(np.mean(scores)), 'words': len(scores), 'pairs': pairs // 2,
            'groups': len(groups), 'largest': max(map(len, groups))}


# Groups from a similarity, with the cut whose number of grouped pairs is nearest to the target
def groups_like(S, words, target):
    Z, best = linkage(np.clip(1 - S[np.triu_indices(len(words), 1)], 0, None), 'average'), None
    for cut in np.linspace(.05, .95, 181):
        labels = fcluster(Z, cut, 'distance')
        gap = abs(sum(n * (n - 1) // 2 for n in np.bincount(labels)) - target)
        if best is None or gap < best[0]:
            best = gap, labels
    groups = defaultdict(list)
    for w, l in zip(words, best[1]):
        groups[l].append(w)
    return [g for g in groups.values() if len(g) > 1]


def main():
    sentences = run.read_brown()
    seen = Counter(w for s in sentences for w, _ in s)
    words, tags = run.pick_targets(sentences, 10 ** 6)
    keep = [i for i, w in enumerate(words) if seen[w] >= MIN_COUNT]
    words, tags = [words[i] for i in keep], tags[keep]

    label = read_wordnet()
    labels = {w: label(w, t) for w, t in zip(words, tags) if t in KIND}
    size = Counter(l[0] for l in labels.values() if l)
    judged = [i for i, w in enumerate(words) if labels.get(w) and size[labels[w][0]] >= 10]
    names = [words[i] for i in judged]
    categories = np.array([labels[w][0] for w in names])
    bases = np.array([labels[w][1] for w in names])
    allowed = (tags[judged][:, None] == tags[judged][None]) & (bases[:, None] != bases[None])
    print('%d words, %d nouns and verbs, %d of them judged' % (len(words), len(labels), len(names)))
    for c, n in Counter(categories).most_common():
        print('  %-20s %4d  %s' % (c, n, ', '.join([w for w, x in zip(names, categories) if x == c][:8])))
    if '--labels' in sys.argv:
        return

    texts = [' '.join(w for w, _ in s) for s in sentences]
    counts = run.count_items(texts, set(words))
    counts['two'] = far_pairs(texts, words, 2, True)
    counts['five'] = far_pairs(texts, words, 5, False)
    shapes = {w: counts['sided stalk'][w] for w in words}
    full = {'library': [shape_similarity(shapes)]}
    for method, kind in (('pairs, sided', 'sided pairs'), ('pairs', 'pairs'), ('stalk, sided', 'sided stalk'),
                         ('two words each side', 'two'), ('five words each side', 'five')):
        full[method] = []
        for weight in run.WEIGHTS:
            M = run.vectors(counts[kind], words, weight)
            full[method].append((M @ M.T).toarray())

    def judge(categories, k):
        result = {}
        for method, versions in full.items():
            scores = [nearest(S[np.ix_(judged, judged)], allowed, categories, k) for S in versions]
            result[method] = max(scores, key=lambda s: run.macro(s, categories))
        return result

    rng, mixed = np.random.default_rng(0), categories.copy()
    for t in KIND:
        rows = tags[judged] == t
        mixed[rows] = rng.permutation(mixed[rows])
    chance = np.mean([(allowed[categories == c][:, categories == c].sum() / allowed[categories == c].sum())
                      for c in np.unique(categories)])
    noise = {m: run.macro(s, mixed) for m, s in judge(mixed, NEAREST).items()}
    run.check('categories shuffled', all(abs(v - chance) < .03 for v in noise.values()),
              '%.1f%% to %.1f%% (chance %.1f%%)' % (100 * min(noise.values()), 100 * max(noise.values()), 100 * chance))

    report = {'judged words': len(names), 'chance': float(chance), 'scores': {}}
    for k in (1, NEAREST, 10):
        report['scores']['%d nearest' % k] = {m: run.macro(s, categories) for m, s in judge(categories, k).items()}
    scores = judge(categories, NEAREST)
    gain = run.macro(scores['library'], categories) - run.macro(scores['pairs, sided'], categories)
    low, high = run.interval(scores['library'], scores['pairs, sided'], categories)
    report['library minus pairs, sided'] = {'gain': gain, 'low': low, 'high': high}
    report['by category'] = {m: {str(c): float(scores[m][categories == c].mean()) for c in np.unique(categories)}
                             for m in ('library', 'pairs, sided')}

    groups = group_shapes(shapes)
    index = {w: i for i, w in enumerate(names)}
    target = sum(len(g) * (len(g) - 1) // 2 for g in groups)
    report['groups'] = {'library': grade_groups(groups, index, allowed, categories)}
    for weight, S in zip(run.WEIGHTS, full['pairs, sided']):
        report['groups']['pairs, sided, ' + weight] = grade_groups(
            groups_like(S, words, target), index, allowed, categories)
    report['verdict'] = 'pass' if gain >= MARGIN and low > 0 else 'fail' if high < MARGIN else 'undecided'
    print(json.dumps(report, indent=1))
    (run.HERE / 'meaning.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
