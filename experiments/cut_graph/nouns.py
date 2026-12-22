"""The uses of each noun in Brown, and the neighbours to hide. See README.md."""
import io
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'word_senses'))
import uses as word_senses
from meaning import read_wordnet

run, split = word_senses.run, word_senses.split
REACH, COMMON, MAX_USES, HIDDEN, FOLDS = 5, 100, 300, 2, 5
# near: positions of the neighbours in words. hidden: the positions to guess
Use = namedtuple('Use', 'text words at near hidden')


# (text, words) for each sentence of Brown
def brown_sentences():
    with zipfile.ZipFile(io.BytesIO(run.fetch('brown.zip'))) as z:
        for name in sorted(z.namelist()):
            text = name.rsplit('/', 1)[-1]
            if re.fullmatch(r'c[a-z]\d\d', text):
                for line in z.read(name).decode().splitlines():
                    if line.split():
                        yield text, [t.rsplit('/', 1)[0].lower() for t in line.split()]


# Words that say something about the subject: with a letter, and not among the commonest
def telling_words(counts):
    common = {w for w, _ in counts.most_common(COMMON)}
    return {w: n for w, n in counts.items() if w not in common and re.search('[a-z]', w)}


# noun -> its uses, for the nouns with two senses of ../word_senses, and how often each word occurs
def noun_uses(nouns=None):
    sentences = list(brown_sentences())
    frequency = telling_words(Counter(w for _, words in sentences for w in words))
    nouns, found = set(nouns or word_senses.semcor_uses()), defaultdict(list)
    for text, words in sentences:
        for at, word in enumerate(words):
            if word in nouns:
                near = [i for i in range(max(at - REACH, 0), min(at + REACH + 1, len(words)))
                        if words[i] in frequency and words[i] != word]
                found[word].append((text, words, at, near))
    result = {}
    for word in sorted(found):
        rng = random.Random(word)
        kept = rng.sample(found[word], min(len(found[word]), MAX_USES))
        result[word] = [Use(*u, tuple(sorted(rng.sample(u[3], min(len(u[3]), HIDDEN))))) for u in kept]
    return result, frequency


# word -> what the graph is asked to guess: the word itself, or its kind, one of the WordNet
# categories such as noun.animal or verb.motion (nouns and verbs only, by their commonest tag)
def targets(frequency, kinds):
    if not kinds:
        return {w: w for w in frequency}
    tags, label = defaultdict(Counter), read_wordnet()
    for sentence in run.read_brown():
        for word, tag in sentence:
            tags[word][tag] += 1
    result = {}
    for word in frequency:
        tag = tags[word].most_common(1)[0][0]
        found = label(word, tag) if tag in ('NOUN', 'VERB') else None
        if found:
            result[word] = found[0]
    return result


# text -> the fold that tests it, so that no text is both learned from and tested
def folds(uses):
    texts = sorted({u.text for u in uses})
    random.Random(2).shuffle(texts)
    return {t: i % FOLDS for i, t in enumerate(texts)}
