# Do stalks find word classes better than word pairs do?

## Question
A stalk keeps, for each occurrence of a word, all its connectors together: `dog` once had the
connectors {the, barks}. The projection only keeps the pairs: `dog` was next to `the`, and next to
`barks`. If the first says no more about words than the second, a sheaf of sentences has no use for
learning word classes that a plain graph of word pairs lacks.

## Data
The Brown corpus: 57,340 English sentences, each word tagged by hand with its part of speech, mapped
to the 12 universal tags. The tags are used only for scoring. Sentences become sections with
`section_from_text`, in lower case and with punctuation.

The words to compare are the 1,000 most frequent ones that have the same tag at least 90% of the
time. Tags with fewer than 11 of these words are left out.

## Methods
Each word gets a vector of counts, and each method counts something else:

| Method | What it counts for "the dog barks", word `dog` |
|---|---|
| pairs | `the`, `barks` |
| pairs, sided | `the` on the left, `barks` on the right |
| **stalk** | {`the`, `barks`} as one item |
| stalk, sided | (`the`, `barks`) as one item, in order |
| pairs + stalk | both, with equal weight |
| pairs + stalk, sided | both, with equal weight |

The library's connectors have no side. The sided methods show what is lost by that.
(They got sides after this test, because of its result. The sided methods now use them, and the
scores came out the same.)

All methods are treated the same from there: drop what occurs with a single word, weight the counts,
and compare words by cosine. Two weightings are tried, positive pointwise mutual information (PPMI)
and the square root, and each method is judged with the one that suits it best. PPMI alone would be
unfair: it favors rare items so much that `pairs` fails check 3 below.

## Score
For each word, the share of its 10 most similar words that have its tag. This is averaged within each
tag and then over the tags, so that nouns do not dominate.

## Rule, set before running on the corpus
Stalks **pass** if, on the whole corpus, `stalk` beats both `pairs` and `pairs, sided` by at least 2
points, and the 95% interval of each difference (bootstrap over words) is above zero.

They **help** if they do not pass, but `pairs + stalk` beats `pairs`, or `pairs + stalk, sided` beats
`pairs, sided`, by the same margin. Otherwise they **fail**.

The result is also given for a tenth and a third of the corpus, since whole items are rarer than
pairs and need more text, and for each weighting. Neither changes the verdict.

## Checks on the test itself
The script stops if any of these fails:
1. In made-up text where only the combination of neighbors tells two classes apart, `stalk` must
   score near 100% and `pairs` near chance.
2. Where one neighbor tells the class and the other never repeats, `pairs` must score near 100% and
   `stalk` near chance.
3. Where one neighbor tells the class and the other is noise, `pairs` must score near 100%.
4. With the tags shuffled among the words, every method must score near chance.

## Run
```
uv run --with scipy python experiments/word_classes/run.py --controls   # checks 1 to 3 only
uv run --with scipy python experiments/word_classes/run.py
```
The corpus is downloaded once into `data/`, which is not in the repository.

## Result (22 December 2026): they help, but do not pass

995 words in 9 classes. All the checks on the test passed. Scores with each method's best weighting:

| Method | Tenth of the corpus | Third | Whole |
|---|---|---|---|
| pairs | 44.0% | 56.0% | 62.7% |
| pairs, sided | 56.4% | 66.9% | 71.5% |
| **stalk** | 38.7% | 56.9% | **69.7%** |
| stalk, sided | 44.8% | 62.0% | 73.0% |
| pairs + stalk | 47.9% | 61.3% | 69.3% |
| pairs + stalk, sided | 56.6% | 67.8% | 73.9% |
| chance | 11.0% | 11.0% | 11.0% |

| Comparison on the whole corpus | Points | 95% interval |
|---|---|---|
| stalk against pairs | +6.9 | +5.4 to +8.4 |
| stalk against pairs, sided | -1.9 | -3.5 to -0.3 |
| pairs + stalk against pairs | +6.6 | +4.7 to +8.4 |
| pairs + stalk, sided against pairs, sided | +2.3 | +0.7 to +4.0 |

- Keeping connectors together does say more than the projection, which only keeps pairs.
- Knowing the side of a neighbor is worth more than that, and the library does not record it.
- With sides, stalks still add something to pairs, but only just over the 2 points required.
- Stalks need more text. They are behind on a tenth of the corpus and gain faster after that.

Limits: one corpus, one language, sections that are plain word sequences and not parses, and parts of
speech as the only classes. The intervals cover the choice of words, not the choice of text. All
numbers are in `results.json`.

# Second test: are the groups that the library proposes right?

`Sheaf.propose_groups()` turns the first result into groups. It compares stalks with
`pairs + stalk, sided`, the best method above, and joins the most similar groups first (average
linkage) until none are similar enough. Words with too little evidence stay out.

## Settings
The 2,000 most frequent words with one tag 90% of the time (1,995 after leaving out rare tags) were
split at random in two halves. The settings were chosen on the first half only:

- `similarity=.1`: a higher cut gives slightly better groups and covers far fewer words.
- `min_count=30`: with a tenth of the corpus, groups of words seen 5 times or more were 74% right,
  and of words seen 30 times or more, 80%. More evidence helps more than a stricter cut.

On that half, with the whole corpus, groups were 95% right and covered 52% of the words.

## Rule, set before looking at the unseen half
A group is graded word by word: the share of the rest of its group with the same tag. The proposals
**pass** if, on the unseen half, the average is at least 90% and at least 40% of the words are in a
group. For comparison, groups are made in the same way from `pairs, sided`, with the cut that covers
as many words, and the tags are shuffled to see what chance gives. Neither changes the verdict.

About half of the words of the unseen half were among the 995 of the first test, which chose the
method but not these settings.

```
uv run --with scipy python experiments/word_classes/grouping.py            # first half only
uv run --with scipy python experiments/word_classes/grouping.py --unseen
```

## Result (22 December 2026): pass

| | Right | Words in a group | Groups | Largest |
|---|---|---|---|---|
| **Unseen half (998 words)** | **96.3%** | **51%** | 187 | 14 |
| Sided pairs, same coverage | 96.4% | 51% | 102 | 38 |
| Shuffled tags | 39% | 51% | 187 | 14 |

- The groups are right, and often finer than parts of speech: {minutes, feet, inches, miles, months},
  {could, can, would, may}, {hands, arm, lips, chest, head, eyes}.
- Stalks are **not** more often right than sided pairs here. They make smaller groups, and nothing in
  this test says whether smaller is better: the tags only know parts of speech.
- Adjectives and adverbs are the weakest large classes, 85% and 87%. Sided pairs get 65% and 81%.

The numbers are in `grouping.json`.

# Third test: do stalks see meaning that word pairs miss?

In the second test stalks tied with sided pairs, but parts of speech cannot tell {minutes, months}
from {minutes, house}. WordNet can: it puts every sense of a word in a category of meaning, such as
time, body or person for nouns, and motion or perception for verbs.

## Labels
All the nouns and verbs that the second test would accept (one tag 90% of the time, seen 30 times or
more). The category of a word is the one that holds most of its uses in WordNet's own counts, for the
word or its base form (`minutes` counts as `minute`). It needs more than half of the uses, otherwise
the word is left out as ambiguous. Categories with fewer than 10 words are left out, and so is
`noun.Tops`, which holds unrelated general words.

## Score
For each word, the share of its 5 nearest words with its category. Nouns are compared only with nouns
and verbs with verbs, so that parts of speech do not help. Forms of the same word (`rate`, `rates`) are
not compared. The score is averaged within each category and then over the categories. Using nearest
words and not groups gives every method the same number of answers.

## Methods
- **library**: the similarity that `propose_groups` uses, as it is.
- `pairs, sided`: the method that tied in the second test, with the better of its two weightings.
- For context: `pairs`, `stalk, sided`, and pairs that look further, two words to each side with their
  position, or five words to each side without it.

## Rule, set before scoring
The difference is `library` minus `pairs, sided`, with a 95% bootstrap interval over words.
- **Pass**: at least 2 points, and the interval is above zero.
- **Fail**: the whole interval is below 2 points.
- **Undecided**: anything else.

If pairs that look further beat the library, a pass only says that whole places hold more than single
neighbors. It would not make stalks the best tool for meaning. The scores for 1 and 10 nearest words, and
for the groups that the library proposes, are reported and do not change the verdict.

The test stops if shuffled categories do not score near chance.

```
uv run --with scipy python experiments/word_classes/meaning.py --labels   # labels only, no scores
uv run --with scipy python experiments/word_classes/meaning.py
```

## Result (22 December 2026): fail

1,795 nouns and verbs in 32 categories. Share of the nearest words with the same category of meaning:

| Method | 1 nearest | **5 nearest** | 10 nearest |
|---|---|---|---|
| **library** | 31.1% | **24.6%** | 21.6% |
| pairs, sided | 27.8% | **23.6%** | 21.0% |
| pairs | 24.1% | 21.4% | 19.5% |
| stalk, sided | 26.6% | 20.9% | 18.1% |
| two words each side | 33.3% | 27.8% | 24.0% |
| five words each side | 26.9% | 24.3% | 22.0% |
| chance | | 6.0% | |

`library` minus `pairs, sided`: +0.9 points (0.0 to +1.8). The whole interval is below the 2 points
required.

- Stalks add little or nothing to what sided pairs say about meaning.
- Looking one word further helps more than keeping the places whole, at every number of nearest words.
- The two secondary scores lean to the library: +3.3 points for the single nearest word, and its groups
  share a category 47% of the time against 40% for groups from sided pairs (PPMI, a similar number of
  pairs). They were not the test, have no interval, and pairs that look further also win the first one.

This only covers sections that are plain word sequences. Vepstas uses parsed sentences, where a stalk
holds grammatical links and not just the two words next to it. That has not been tested.

The numbers are in `meaning.json`.

# Fourth test: do stalks see more meaning when sentences are trees?

The first three tests used words in a row, which the paper gives as its simple example. Its real
subject is parsed sentences, where a word is linked to the words it goes with, near or far.

## Trees
Brown is parsed with spaCy 3.8 and its model `en_core_web_sm`, which learned grammar from other texts
that people had parsed. Each link between a word and its head becomes a link of the section, without its
grammatical name. Links to punctuation are dropped. In all, 955,821 links, 51% of them between neighbors.

A parser knows parts of speech, so this test is only about meaning. Words, categories and score are those
of the third test, and nothing was adjusted to them.

## Methods
- **library on trees**: the similarity of `propose_groups`, as it is, on sections made of trees.
- `tree links`: the same links one by one, each with its side, with the better of two weightings.
- `two words each side`: the best method of the third test, without trees.
- For context: `stalk on trees`, and the two main methods of the third test.

## Rule, set before scoring
A win is a gain of at least 2 points on the 5 nearest words, with the 95% interval above zero.
- **Pass**: `library on trees` wins against both `tree links` and `two words each side`.
- **Help**: it wins only against `tree links`. Whole places then say more than their links, but a simpler
  method is as good.
- **Fail**: the interval against `tree links` is all below 2 points. Any gain then comes from the trees
  and not from the stalks.
- **Undecided**: anything else.

Trees learned from the text itself, which the paper also mentions, will be tried only after a pass.

```
uv venv --python 3.12 /tmp/spacy
uv pip install --python /tmp/spacy/bin/python spacy scipy networkx \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
PYTHONPATH=. /tmp/spacy/bin/python experiments/word_classes/parse.py     # once, writes to data/
uv run --with scipy python experiments/word_classes/trees.py
```

## Result (22 December 2026): fail

| Method | 1 nearest | **5 nearest** | 10 nearest |
|---|---|---|---|
| **library on trees** | 31.2% | **25.5%** | 22.9% |
| tree links | 34.5% | **28.0%** | 24.7% |
| two words each side | 33.3% | **27.8%** | 24.0% |
| stalk on trees | 25.3% | 20.3% | 17.1% |
| library on word order | 31.1% | 24.6% | 21.6% |
| pairs, sided | 27.8% | 23.6% | 21.0% |

`library on trees` minus `tree links`: -2.4 points (-3.5 to -1.3). Minus `two words each side`: -2.3
(-3.4 to -1.2).

- Trees do help: single links go from 23.6% on word order to 28.0%.
- Simply looking two words each way does as well as the trees, without a parser.
- The library loses by mixing in as much whole place as single links.

**Added after the verdict**, to find where the loss comes from. The weighting is not the cause: PPMI is
also the best one for tree links. The share of whole places in the mix is:

| Share of whole places | 0 | 10% | 25% | 50% (library) | 75% | 100% |
|---|---|---|---|---|---|---|
| 5 nearest, PPMI | 28.0% | 29.2% | 28.9% | 25.5% | 23.3% | 20.3% |

So a small share adds up to 1.3 points. That is still under the 2 required, and it is the best of several
shares chosen after seeing the scores, so it is a hint and not a result.

By the rule, trees learned from the text itself were not tried. What remains open is size: whole places
repeat less often than links, Brown has 1.2 million words, and the paper speaks of 10 million sentences.

The numbers are in `trees.json`.
