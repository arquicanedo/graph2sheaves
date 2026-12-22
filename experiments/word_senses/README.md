# Seeing the senses of a word in its stalk

The stalk of a word holds all its uses. A language model such as BERT gives each use its own vector,
which depends on the sentence. Here the vectors are put on the stalk of `fly`, to see whether it falls
into pieces that match the senses of the word. The library does the sheaf part: it holds the uses,
proposes the pieces (`propose_split`), sends each to its own point (`pierce_similar`) and draws them
(`draw_stalk`). What the pieces know about meaning comes from BERT, not from the sheaf.

## Demo: `fly`
All 33 uses of `fly` in the Brown corpus, in 3 pieces. The number of pieces was chosen, and their names
given, after reading them.

![The 33 uses of fly, in three clusters](stalk_of_fly.png)

- In two pieces, the split is exactly verb (18) and noun (15), though nobody gave it grammar.
- In three, the 5 baseball uses (`fly ball`, `pop fly`, `sacrifice fly`) stand alone.
- The other 10 nouns stay together: 3 insects, 3 `fly cutter` tools, and trousers, a tent and others. There
  are too few of each.

Each piece then gets its own point in the base space:

![The base space around fly, with a point for each piece](fly_split.png)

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

To see how much depends on uses that come from the same text (added after the result):
```
uv run --with scipy python experiments/word_senses/same_text.py
```

## Result (22 December 2026): pass

On the 83 unseen nouns, the share of uses in the right piece was:

| | Right |
|---|---|
| **BERT vectors** | **78.5%** |
| Nearby words | 59.1% |
| Shuffled senses | 55.8% |

BERT minus nearby words: +19.4 points (+16.5 to +22.2). 24 nouns are at least 90% right, such as `head`,
`figure`, `bank` and `plane`. 13 are under 60%, such as `fact`, `purpose`, `problem` and `voice`, whose two
senses are close.

**Part of this is the text and not the meaning.** Uses from one text tend to share a sense, and also a
subject. With at most one use per text, 44 nouns have enough uses, and BERT gets 71.6%, nearby words 58.1%
and shuffled senses 57.6%. The gain is smaller but stays.

This is BERT's knowledge, seen through a sheaf. That such vectors separate senses was known before.
