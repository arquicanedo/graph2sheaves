# Is the graph better after the cut?

`../word_senses` cuts the stalk of a word into pieces with BERT's vectors. Its score belongs to BERT and
to ordinary clustering: a plain list of sentences would give the same one. This test asks about the sheaf.
Does the base graph get better when a blended point, such as `church`, is replaced by a point for each
piece?

## Test
- **Words**: the 166 nouns with two senses of `../word_senses`, at most 300 uses of each in Brown.
- **Graph**: a noun is linked to the words up to 5 places away, except the 100 commonest.
- **Question**: a neighbour is hidden in an unseen sentence. Its *kind* must be guessed: one of the
  WordNet categories, such as `noun.animal` or `verb.motion`. Nouns and verbs only.
- **Uncut graph**: guesses from all the links of the noun.
- **Cut graph**: the sentence is sent to the piece whose mean vector is nearest, and the guess comes from
  the links of that piece. BERT reads the sentence with the hidden word masked, so it cannot see the answer.
- **Unseen texts**: the sentences tested never come from a text that the graph learned from.

Two scores. *Bits* say how surprised the graph is by the hidden kind (less is better). *Right of two* is how
often it picks the hidden kind over that of a neighbour hidden in another text. The uncut graph gives the
same guess for every sentence of a noun, so it gets 50% there.

Compared with:
- pieces of the same sizes filled **at random**, which should gain nothing;
- pieces made from the **nearby words**, without BERT;
- the **nearest uses**: BERT's vectors with no pieces at all. The guess comes from the uses most like this one.

`predict.py` also checks, for every noun, that the counts are those of the library's base space, and that
gluing the pieces gives back the uncut graph.

## Can the test see a good cut?
`control.py` blends two different nouns in one stalk and cuts them apart perfectly. That is the size of gain
to expect from a perfect cut in two.

The first version asked for the hidden word itself. The control showed that it could hardly see anything: a
perfect cut saved 0.02 of 13 bits, as 77% of the hidden words had never been linked to the noun. So the
question was changed to the kind of word, before looking at the unseen half. The first version is kept as
`--words`.

## Rule, set before looking at the unseen half
Settings (pieces, and how far to trust small counts) are chosen on half of the nouns. On the other half:
1. The cut **helps** if it saves bits over the uncut graph, the random pieces and the nearby-words pieces,
   each with the 95% interval over nouns above zero.
2. The gain **matters** if it is at least half of what the control saves.
3. The graph is **not needed** for this if the nearest uses do better, with the interval above zero.

## Run
```
/tmp/bert/bin/python experiments/cut_graph/embed.py      # environment of ../word_senses, about 2 minutes
uv run --with scipy python experiments/cut_graph/control.py --unseen
uv run --with scipy python experiments/cut_graph/predict.py --unseen
uv run --with scipy python experiments/cut_graph/related.py
```
