"""The uses of words that the demo and its check look at. See README.md."""
import io
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'word_classes'), str(HERE.parents[1])]
import run

SOURCES = {'semcor.zip': (
    'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/semcor.zip',
    '126fa2e829ab63edd5b3fd9de45ef1d60d6880e01e25abc55b5ac7918a824655')}
MIN_USES, MAX_USES = 10, 50


# Every use of a word in Brown, as (words of the sentence, position)
def brown_uses(word):
    return [([w for w, _ in s], i) for s in run.read_brown() for i, (w, _) in enumerate(s) if w == word]


# noun -> its uses in SemCor as (words, position, category of meaning), for the nouns whose two
# commonest categories are both noun categories with enough uses. At most MAX_USES of each.
def semcor_uses():
    with zipfile.ZipFile(io.BytesIO(run.fetch('wordnet.zip'))) as z:
        category = dict(l.split()[:2] for l in z.read('wordnet/lexnames').decode().splitlines())
    uses = defaultdict(list)
    with zipfile.ZipFile(io.BytesIO(run.fetch('semcor.zip', HERE, SOURCES))) as z:
        for name in sorted(z.namelist()):
            if not re.search(r'/brown[12]/tagfiles/.*\.xml$', name):
                continue
            for sentence in re.findall(r'<s .*?</s>', z.read(name).decode(), re.S):
                words, marked = [], []
                for attributes, text in re.findall(r'<(?:wf|punc)([^>]*)>([^<]*)<', sentence):
                    sense = re.search(r'lexsn="?\d:(\d\d):', attributes)
                    if sense and '_' not in text:
                        marked.append((text.lower(), len(words), category[sense[1]]))
                    words += text.lower().split('_')
                for word, i, c in marked:
                    uses[word].append((words, i, c))
    chosen = {}
    for word, found in sorted(uses.items()):
        top = Counter(c for _, _, c in found if c != 'noun.Tops').most_common(2)
        if len(top) == 2 and top[1][1] >= MIN_USES and all(c.startswith('noun.') for c, _ in top):
            chosen[word] = []
            for c, _ in top:
                same = [u for u in found if u[2] == c]
                chosen[word] += random.Random(0).sample(same, min(len(same), MAX_USES))
    return chosen


# Half of the nouns to choose settings on, half to score
def split(words):
    order = sorted(words)
    random.Random(1).shuffle(order)
    return order[:len(order) // 2], order[len(order) // 2:]


if __name__ == '__main__':
    uses = semcor_uses()
    print(len(uses), 'nouns,', sum(map(len, uses.values())), 'uses')
    for w, u in uses.items():
        print(w, dict(Counter(c for _, _, c in u)))
