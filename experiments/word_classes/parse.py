"""Parses the corpus once, for trees.py. Needs spaCy and its model en_core_web_sm: see README.md."""
import gzip
import json

import spacy
from spacy.tokens import Doc

import run

QUOTES = {'``': '"', "''": '"'}


# One list per sentence, with the position of the head of each word. None for the root and for
# punctuation, whose links say nothing about words.
def main():
    nlp = spacy.load('en_core_web_sm', exclude=['ner', 'lemmatizer', 'attribute_ruler'])
    sentences = run.read_brown(lower=False)
    docs = (Doc(nlp.vocab, words=[QUOTES.get(w, w) for w, _ in s]) for s in sentences)
    heads = [[None if t.head == t or t.dep_ == 'punct' else t.head.i for t in doc]
             for doc in nlp.pipe(docs, batch_size=256)]
    assert [len(h) for h in heads] == [len(s) for s in sentences]
    with gzip.open(run.HERE / 'data' / 'heads.json.gz', 'wt') as f:
        json.dump(heads, f)
    links = [abs(i - j) for h in heads for i, j in enumerate(h) if j is not None]
    print('%d links, %.0f%% of them between neighbors' % (len(links), 100 * links.count(1) / len(links)))


if __name__ == '__main__':
    main()
