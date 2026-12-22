"""The fourth test in README.md: do stalks see more meaning when sentences are trees?"""
import gzip
import json

import run
from meaning import MARGIN, Task, far_pairs
from sheaves import section_from_links
from sheaves_learning import shape_similarity


def main():
    sentences = run.read_brown()
    with gzip.open(run.HERE / 'data' / 'heads.json.gz', 'rt') as f:
        heads = json.load(f)
    assert [len(h) for h in heads] == [len(s) for s in sentences]
    task = Task(sentences)
    texts, words = [' '.join(w for w, _ in s) for s in sentences], task.words
    sections = (section_from_links([w for w, _ in s], [(i, j) for i, j in enumerate(h) if j is not None])
                for s, h in zip(sentences, heads))
    trees, line = run.count_shapes(sections, set(words)), run.count_items(texts, set(words))

    methods = {
        'library on trees': [shape_similarity({w: trees['sided stalk'][w] for w in words})],
        'tree links': task.weighted(trees['sided pairs']),
        'two words each side': task.weighted(far_pairs(texts, words, 2, True)),
        'stalk on trees': task.weighted(trees['sided stalk']),
        'library on word order': [shape_similarity({w: line['sided stalk'][w] for w in words})],
        'pairs, sided': task.weighted(line['sided pairs']),
    }
    report = {'judged words': len(task.names), 'chance': task.check_shuffled(methods), 'scores': task.table(methods)}
    scores = task.judge(methods)
    differences = report['library on trees minus'] = {
        other: task.compare(scores, 'library on trees', other) for other in methods if other != 'library on trees'}
    against = differences['tree links'], differences['two words each side']
    won = [d['gain'] >= MARGIN and d['low'] > 0 for d in against]
    report['verdict'] = ('pass' if all(won) else 'help' if won[0] else
                         'fail' if against[0]['high'] < MARGIN else 'undecided')
    # Added after the verdict, to see where the difference comes from: links and whole places
    # mixed in several shares, with each weighting
    report['share of whole places, 5 nearest'] = {
        weight: {str(share): run.macro(task.judge({'': [(1 - share) * links + share * places]})[''], task.categories)
                 for share in (0, .1, .25, .5, .75, 1)}
        for weight, links, places in zip(run.WEIGHTS, methods['tree links'], methods['stalk on trees'])}
    print(json.dumps(report, indent=1))
    (run.HERE / 'trees.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
