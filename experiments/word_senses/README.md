# Seeing the senses of a word in its stalk

The stalk of a word holds all its uses. A language model such as BERT gives each use its own vector,
which depends on the sentence. Here the vectors are put on the stalk of `fly`, to see whether it falls
into pieces that match the senses of the word. The library does the sheaf part: it holds the uses,
proposes the pieces (`propose_split`), sends each to its own point (`pierce_similar`) and draws them
(`draw_stalk`). What the pieces know about meaning comes from BERT, not from the sheaf.

## Demo: `fly`
All 33 uses of `fly` in the Brown corpus, in 3 pieces. The number of pieces was chosen, and their names
given, after reading them.

## Check, on nouns chosen by a rule
One word proves little, so the split is also graded with SemCor, a part of Brown where people marked the
sense of each word. The nouns are all those whose two commonest categories of meaning in WordNet are both
noun categories, with 10 uses or more each: 166 nouns, such as `church`, a building or a group of
people. Both senses are nouns, so grammar does not give the answer. At most 50 uses of each sense.

BERT is `bert-base-uncased`, with the mean of its last four layers. A split in two pieces is graded by
the share of uses in the right piece, averaged over the two senses. Splitting at random does not give 50%
but somewhat more, since the pieces are named the best way: shuffled senses show how much.

The method (Ward clustering) was chosen on half of the nouns, where it was 76% right.

**Rule, set before looking at the other half**: the splits **pass** if they are at least 70% right on
average, at least 10 points above shuffled senses, and better than the same split of the nearby words (5 to
each side), with the 95% interval over nouns above zero.

## Run
```
uv venv --python 3.12 /tmp/bert
uv pip install --python /tmp/bert/bin/python torch transformers scipy networkx
/tmp/bert/bin/python experiments/word_senses/embed.py     # once, downloads BERT (440 MB)
uv run --with scipy --with matplotlib python experiments/word_senses/demo.py
uv run --with scipy python experiments/word_senses/check.py --unseen
```
