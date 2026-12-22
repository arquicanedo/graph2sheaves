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
