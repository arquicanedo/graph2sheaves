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


class Task:
    """The words, their categories, and which words can be compared."""

    def __init__(self, sentences):
        seen = Counter(w for s in sentences for w, _ in s)
        words, tags = run.pick_targets(sentences, 10 ** 6)
        keep = [i for i, w in enumerate(words) if seen[w] >= MIN_COUNT]
        self.words, tags = [words[i] for i in keep], tags[keep]
        label = read_wordnet()
        labels = {w: label(w, t) for w, t in zip(self.words, tags) if t in KIND}
        size = Counter(l[0] for l in labels.values() if l)
        self.judged = [i for i, w in enumerate(self.words) if labels.get(w) and size[labels[w][0]] >= 10]
        self.names = [self.words[i] for i in self.judged]
        self.categories = np.array([labels[w][0] for w in self.names])
        self.tags = tags[self.judged]
        bases = np.array([labels[w][1] for w in self.names])
        self.allowed = (self.tags[:, None] == self.tags[None]) & (bases[:, None] != bases[None])
        print('%d words, %d nouns and verbs, %d of them judged' % (len(self.words), len(labels), len(self.names)))

    # The two weightings of a method
    def weighted(self, counts):
        vectors = [run.vectors(counts, self.words, weight) for weight in run.WEIGHTS]
        return [(M @ M.T).toarray() for M in vectors]

    # The score of each word for each method, with the weighting that suits the method best
    def judge(self, methods, k=NEAREST, categories=None):
        categories = self.categories if categories is None else categories
        result = {}
        for method, versions in methods.items():
            scores = [nearest(S[np.ix_(self.judged, self.judged)], self.allowed, categories, k) for S in versions]
            result[method] = max(scores, key=lambda s: run.macro(s, categories))
        return result

    # Stops if shuffled categories do not score near chance. Returns chance.
    def check_shuffled(self, methods):
        rng, mixed, categories = np.random.default_rng(0), self.categories.copy(), self.categories
        for t in KIND:
            mixed[self.tags == t] = rng.permutation(mixed[self.tags == t])
        chance = float(np.mean([(self.allowed[categories == c][:, categories == c].sum()
                                 / self.allowed[categories == c].sum()) for c in np.unique(categories)]))
        noise = [run.macro(s, mixed) for s in self.judge(methods, categories=mixed).values()]
        run.check('categories shuffled', all(abs(v - chance) < .03 for v in noise),
                  '%.1f%% to %.1f%% (chance %.1f%%)' % (100 * min(noise), 100 * max(noise), 100 * chance))
        return chance

    def table(self, methods):
        return {'%d nearest' % k: {m: run.macro(s, self.categories) for m, s in self.judge(methods, k).items()}
                for k in (1, NEAREST, 10)}

    def compare(self, scores, a, b):
        gain = run.macro(scores[a], self.categories) - run.macro(scores[b], self.categories)
        low, high = run.interval(scores[a], scores[b], self.categories)
        return {'gain': gain, 'low': low, 'high': high}


def main():
    sentences = run.read_brown()
    task = Task(sentences)
    for c, n in Counter(task.categories).most_common():
        print('  %-20s %4d  %s' % (c, n, ', '.join([w for w, x in zip(task.names, task.categories) if x == c][:8])))
    if '--labels' in sys.argv:
        return

    texts, words = [' '.join(w for w, _ in s) for s in sentences], task.words
    counts = run.count_items(texts, set(words))
    shapes = {w: counts['sided stalk'][w] for w in words}
    methods = {
        'library': [shape_similarity(shapes)],
        'pairs, sided': task.weighted(counts['sided pairs']),
        'pairs': task.weighted(counts['pairs']),
        'stalk, sided': task.weighted(counts['sided stalk']),
        'two words each side': task.weighted(far_pairs(texts, words, 2, True)),
        'five words each side': task.weighted(far_pairs(texts, words, 5, False)),
    }
    report = {'judged words': len(task.names), 'chance': task.check_shuffled(methods), 'scores': task.table(methods)}
    scores = task.judge(methods)
    difference = report['library minus pairs, sided'] = task.compare(scores, 'library', 'pairs, sided')
    report['by category'] = {
        m: {str(c): float(scores[m][task.categories == c].mean()) for c in np.unique(task.categories)}
        for m in ('library', 'pairs, sided')}

    groups = group_shapes(shapes)
    index = {w: i for i, w in enumerate(task.names)}
    target = sum(len(g) * (len(g) - 1) // 2 for g in groups)
    report['groups'] = {'library': grade_groups(groups, index, task.allowed, task.categories)}
    for weight, S in zip(run.WEIGHTS, methods['pairs, sided']):
        report['groups']['pairs, sided, ' + weight] = grade_groups(
            groups_like(S, words, target), index, task.allowed, task.categories)
    report['verdict'] = ('pass' if difference['gain'] >= MARGIN and difference['low'] > 0 else
                         'fail' if difference['high'] < MARGIN else 'undecided')
    print(json.dumps(report, indent=1))
    (run.HERE / 'meaning.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
