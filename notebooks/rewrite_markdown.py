"""One-off helper: replace the markdown cells of notebooks/src/*.py (by position) with plainer text.
Code cells are not touched."""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"

NEW = {
"00_setup.py": {
0: """# Applied NLP (PCAM* ZG514) - Assignment 1

**Name:** Nandhaluru Kishore  
**BITS ID:** 2025paml539  
**Dataset:** Twitter US Airline Sentiment (Tweets.csv from Kaggle)

In this notebook I clean noisy airline tweets, compare three tokenizers, build four text representations
(BoW, TF-IDF, GloVe, MiniLM), use them for sentiment classification and finally build a small search for similar
complaints.

Sections:
- Setup
- Part A - Problem formulation and EDA
- Part B - Pre-processing and tokenization
- Part C - Representations and classification
- Part D - Semantic search

I also save the tables and plots into `artifacts/` so I could use the same numbers in the report.""",
1: "## Setup",
},
"10_part_a.py": {
0: """---
# Part A - Problem formulation and EDA

## A.1 What are the NLP tasks here?

The airline team basically wants two things: know if a tweet is positive / neutral / negative, and find old tweets
that are similar to a new complaint.

| | Sentiment detection | Similar complaints |
|---|---|---|
| Task type | Multi-class text classification (3 classes) | Semantic search (find nearest tweets by similarity) |
| Input | one tweet | a new complaint + all old (training) tweets |
| Output | negative / neutral / positive | top 5 most similar old tweets with cosine score |

Both tasks need the same cleaning (Part B) and the same kind of vectors (Part C).""",
1: """## A.2 Metrics

**For classification** I use macro-F1 as the main metric and accuracy next to it. The data is imbalanced (around 63%
negative), so a model that always says "negative" already gets about 63% accuracy, which looks good but is useless.
Macro-F1 gives the same weight to each class so it catches this. I also check per-class F1 and the confusion matrix,
mainly to see if neutral gets mixed up with negative. Recall on negative is important for the airline because a missed
complaint is the costly mistake.

**For search** there are no relevance labels, so I do two things:
- read the top 5 results for the three queries given in the brief,
- a simple check using `negativereason`: for each negative test tweet I look at the top 5 results and count how many
  have the same reason (I call it label agreement@5). It is not perfect but gives a number to compare.""",
2: """## A.3 EDA

### Duplicates
Some tweets are repeated (retweets etc). If the same tweet is in train and test, the test score becomes too optimistic,
so I remove duplicates before splitting. A few duplicates had different labels for the same text, I dropped those
completely since I can't trust the label.""",
3: "### Class distribution",
4: "### Tweet length",
5: """Negative tweets are longer (median 21 words vs 14 for the others), people explain what went wrong. All tweets are
short (max 36 words) so MiniLM's 256 token limit is never a problem. Most negative reasons are Customer Service Issue
and Late Flight, and 1,176 are "Can't Tell".""",
6: """### How noisy is the text?
Percentage of tweets that have each type of noise.""",
7: "### Five noisy examples",
8: """## A.4 Train / test split

I make one stratified 80/20 split (seed 42) and use it for everything after this, so the comparisons are fair. For the
search in Part D the training tweets are the "old tweets" and test tweets are used as queries.""",
},
"20_part_b.py": {
0: """---
# Part B - Pre-processing and tokenization

## B.0 Something strange in the data

While looking at the tweets I noticed that the words "cancel", "late" and "booking" never appear normally. It looks
like the dataset replaced them with the reason names: "cancel" became "Cancelled Flight", "late" became "Late Flight"
and "booking" became "Flight Booking Problems". So "cancelled" shows up as "Cancelled Flightled", "later" as
"Late Flightr" and "rebooking" as "reFlight Booking Problems".

If I leave it like this, I get many junk words (flightled, flightr), and the query "my flight got cancelled" in Part D
would not match properly. Since the replacement can be reversed exactly, I fix it as the first cleaning step.""",
1: """## B.1 The preprocess() function

I wrote it as a list of small steps so I can check each one separately. Order matters, for example emoticons like
`:D` need to be handled before lowercasing and removing punctuation.

| Step | What I do | Why |
|---|---|---|
| Fix substitution | "Cancelled Flight" -> cancel etc. | see B.0 |
| HTML entities | `&amp;` -> `&` | about 5% of tweets have these |
| Unicode | NFKC, curly quotes to normal quotes | so `don’t` and `don't` are the same |
| URLs | replace with `<url>` | the link itself means nothing, but having a link can be a hint |
| @mentions | replace with `<user>` | otherwise the model learns which airline (US Airways is mostly negative) instead of the actual text |
| Emoticons | `:)` -> smile, `:(` -> sad, `<3` -> love | they carry sentiment and would be lost when removing punctuation |
| Emojis | `emoji.demojize`, e.g. 😡 -> enraged face | keeps the meaning as normal words. I also cut long runs of the same emoji (one tweet had 32 🙏) |
| Hashtags | remove #, split CamelCase: #UnitedFail -> united fail | hashtags often have the sentiment |
| Lowercase | after the steps above | reduces vocabulary. We lose some ALL CAPS anger but it is ok |
| Contractions | can't -> can not, dont -> do not | so "not" is a separate token and is not lost |
| Slang | u -> you, thx -> thanks, ridic -> ridiculous | maps to normal words that embeddings know |
| Elongation | sooooo -> soo, !!! -> ! | 3 or more repeats become 2 |
| Numbers | -> `<number>` | flight numbers and times don't carry sentiment |
| Punctuation | keep only ! and ? | they show emotion / questions |
| Stop words (optional) | NLTK list but I keep not, no, never, but, very, too ... | removing "not" can flip the sentiment. Off by default, tested in Part C |
| Lemmatization (optional) | spaCy | off by default, I only check how much it reduces the vocabulary |""",
2: """### Quick tests
Some small asserts to make sure each noise type is handled.""",
3: "### Example: one tweet step by step",
4: """## B.2 Cleaning all tweets

I keep three versions: default, without stop words (for the ablation in Part C) and lemmatized (only to compare
vocabulary size).""",
5: """### 10 raw tweets vs cleaned
I picked them so that each noise type shows up at least once.""",
6: """## B.3 Vocabulary after each step
Number of distinct words in the training set.""",
7: """## B.4 Tokenizer comparison

Three tokenizers on the cleaned training tweets:
- **Word-level** (NLTK TweetTokenizer): vocabulary is just the words in our training data, so any new word in the test
  set is unknown.
- **WordPiece** (bert-base-uncased): fixed vocab of 30,522 pieces. Unknown words are broken into pieces with `##`.
- **Byte-level BPE** (gpt2): fixed vocab of 50,257, works on bytes so it can encode anything. `Ġ` means a space before.

For BERT and GPT-2 I report both the full vocab size and how many pieces actually appear in our tweets. Unknown words
are counted on the test set.""",
8: """Note: for word-level, "unknown" means the word was not in the training set. For WordPiece it is `[UNK]`, and GPT-2
can't have unknowns.""",
9: """### Rare / misspelled words
Five words: an elongated typo, a CamelCase hashtag, a domain word, a common misspelling and a long joined hashtag.""",
10: """### How the subword tokenizers see my placeholders
BERT and GPT-2 don't know `<user>` or `<url>` so they split them into 3 pieces. This is part of why they produce more
tokens per tweet.""",
11: """## B.5 Which tokenizer handles unseen words best?

**Vocabulary:** after cleaning the word-level vocabulary is 9,802 (it was 14,766 on raw text, so cleaning removes
about a third). BERT and GPT-2 have big fixed vocabularies but on our tweets they use only about 8,300 - 8,600
different pieces, because rare words are built from common pieces.

**Tokens per tweet:** subword tokenizers give about 25% more tokens (23.7 vs 18.9). Partly because of the
placeholders, partly because rare words get split. Tweets are short so it is not a problem.

**Unseen words:** this is the main difference.
- Word-level: 30.1% of test tweets have at least one word not seen in training. BoW and TF-IDF just ignore those
  words. All my 5 rare words are unseen for it.
- WordPiece: no `[UNK]` in the test set. It splits words into known pieces and the first piece usually keeps the
  meaning, e.g. `delay ##y ##y ##yed`, `re ##book ##ed`.
- Byte-level BPE: can never have an unknown token. Splits are sometimes nicer (`# united fail`) but sometimes weird
  (`rec ieve`).

So I think **byte-level BPE handles unseen words best** since it can never fail, with WordPiece very close. Both are
much better than word-level. This is also why MiniLM (which uses WordPiece) can still understand "delayyyyed".
For BoW / TF-IDF / GloVe we still need whole words, so for them the cleaning steps are what help with unseen words.

Lemmatization reduces vocabulary by 17% and stop word removal cuts tokens per tweet from 18.9 to 11.7. I keep both
off by default.""",
},
"30_part_c.py": {
0: """---
# Part C - Representations and classification

| | Representation | Tool |
|---|---|---|
| R1 | Bag of Words | CountVectorizer |
| R2 | TF-IDF, unigrams + bigrams | TfidfVectorizer(ngram_range=(1,2)) |
| R3 | Average of GloVe word vectors | glove-twitter-100 (gensim) |
| R4 | Sentence embeddings | all-MiniLM-L6-v2 |

All four use the same cleaned text, the same split and the same classifier:
`LogisticRegression(class_weight="balanced")`, so only the representation changes. The vectorizers are fit on train
only. I used `min_df=2` for R1 and R2 to drop words that appear only once (mostly typos and IDs).""",
1: "## C.1 R1 BoW and R2 TF-IDF",
2: """## C.2 R3 GloVe average

I used the GloVe Twitter vectors because they were trained on tweets. They even have vectors for `<user>`, `<url>`
and `<number>`. Each tweet = average of the vectors of its words (unknown words skipped).""",
3: """## C.3 R4 MiniLM sentence embeddings

MiniLM is a small transformer (6 layers) trained to put sentences with similar meaning close together. Every word
vector depends on the whole sentence (attention), then they are averaged into one 384-d vector. I normalize the
vectors so dot product = cosine similarity, which I need in Part D.""",
4: "## C.4 Same classifier on each representation",
5: "### Confusion matrices (rows = true, columns = predicted)",
6: """## C.5 Ablation: TF-IDF with and without stop words

I compare three versions of R2:
1. no stop word removal (default)
2. remove stop words but keep negations (my list)
3. remove the full NLTK list, which also removes not, no, but ...

I also check the score only on test tweets that contain a negation word.""",
7: "## C.6 Tweets that R1/R2 get wrong but R4 gets right",
8: """**Why R4 is right on these three:**

1. *"I am completely **displeased** with the service..."* - the word *displeased* appears less than twice in
   training, so it is not a feature for R1/R2 (min_df=2). Without it the tweet looks neutral. This is the problem
   with sparse vectors: every word is its own column and a new word gets nothing. Dense vectors (GloVe, MiniLM) put
   *displeased* close to other negative words, so R3 and R4 get it right.
2. *"oh united, how much I **despise thee**!"* - R1, R2 and even R3 say positive. The pattern "how much I ... !" is
   usually positive ("how much I love ..."). GloVe knows *despise* but when you average it with 8 other neutral
   words the negative part gets diluted. MiniLM reads the whole sentence together (contextual), so *despise* wins.
   This shows static vs contextual.
3. *"I can't say what airline I am on right now, but I sincerely **miss you**. #bestairline"* - true label is
   positive. In airline tweets "not" and "miss" (missed flight) are strong negative words so bag-of-words models add
   them up and say negative. You need the order and context ("but ... miss you") to understand it, which only R4 has.

It is not one-sided though: there are 232 tweets where R4 is wrong and both R1 and R2 are right (349 the other way).""",
9: """## C.7 Part C summary

- **TF-IDF (R2) was the best** here: accuracy 0.801, macro-F1 0.762. MiniLM (R4) was close behind with 0.784 /
  0.752, then BoW 0.779 / 0.743 and GloVe 0.750 / 0.715. All of them are way better than always-negative (0.258).
- The brief said contextual embeddings should do best, but in my results TF-IDF was about 1 point higher. I think the
  reason is that this data has a lot of strong keyword phrases ("thank you", "the worst", "on hold", "<number>
  hours") which bigram TF-IDF picks up directly. MiniLM is not fine-tuned for sentiment, we just put a logistic
  regression on top of it.
- But MiniLM is clearly best on the **neutral** class (F1 0.651) and confuses neutral with negative much less (14.9%
  vs 22.2% for TF-IDF).
- GloVe average is the weakest, averaging loses word order and the few sentiment words get mixed with neutral ones.
- **Stop words:** removing them makes TF-IDF worse (0.762 -> 0.755 keeping negations, -> 0.748 with the full list).
  On tweets that contain a negation it drops from 0.654 to 0.611 with the full list, because "not", "no", "but" are
  removed and bigrams like "is not" or "the worst" can't be formed anymore. So I keep stop words.""",
},
"40_part_d.py": {
0: """---
# Part D - Semantic search

## D.1 Search function

The old tweets are the 11,521 training tweets. A new query goes through the same `preprocess()`, then gets turned
into a vector with the same R2 or R4, and I rank all training tweets by cosine similarity and take the top 5.""",
1: """## D.2 The three queries, R2 vs R4
The column "shared words" shows which words of the query also appear in the result. If it is empty ("-"), the result
was found only by meaning.""",
2: """### Two extra queries (my own)
The brief's queries have obvious keywords. I wanted to test queries that use different words than usual.""",
3: """## D.3 A number for search quality

For each negative test tweet with a known reason (not "Can't Tell") I take the top 5 training tweets and check how
many have the same `negativereason`. Random would give about the share of that reason in the data, I show that as
baseline.""",
4: "## D.4 GloVe nearest neighbours and analogies",
5: """## D.5 Limitations of static embeddings

**(a) One vector per word.** Airline names are also normal words (united, delta, virgin, spirit). GloVe has only one
vector for each and it mostly comes from the non-airline meaning.""",
6: """**(b) Opposite words get similar vectors.** good and bad appear in similar contexts so their vectors are close.
And averaging can't handle "not". MiniLM separates them better.""",
7: """## D.6 Discussion

**The three queries:**
- *"my flight got cancelled and nobody helped me"*: R2 matches words, so "Deborah helped me" (a positive tweet) comes
  4th just because of "helped". All 5 R4 results are cancellation complaints asking for help, which is the actual
  situation in the query.
- *"lost my bags again"*: both work well here (all 5 are Lost Luggage) because "lost" and "bags" are clear keywords.
- *"crew was amazing, thank you"*: R2's top 5 are all just "Thank you." - it only matched "thank you" and ignored
  crew/amazing. R4 gives 5 positive tweets praising the crew with different words (outstanding, fantastic, great).
- My extra query *"my suitcase never showed up"*: R2 returns "the pilot never showed up" (same words, different
  problem). R4 returns lost luggage tweets, one is "not my luggage" which has no word in common with the query.
  The second extra query was harder, R4 found tweets about attendants but 2 of 3 were negative, so it catches the
  topic more than the sentiment.

**Why R4 works by meaning:** in TF-IDF two tweets are similar only if they share words, and suitcase / luggage / bags
are completely separate columns. MiniLM was trained on a huge number of sentence pairs to put similar meanings close,
so synonyms end up near each other. You can also see it in the scores: R4's top results are 0.6 - 0.78, R2's are only
0.2 - 0.37.

**Label agreement@5 (1,565 test complaints):** R4 0.448, GloVe 0.323, TF-IDF 0.259, random 0.180. R4 is best for all
9 reasons, e.g. Lost Luggage 0.61 vs 0.24 and Cancelled Flight 0.48 vs 0.18.

**GloVe neighbours** look good: canceled (0.96), delayed, delays, suitcase, baggage. The analogy
delay : delayed :: cancel : ? gives "cancelled", which is correct. good : better :: bad : ? gives "worse" in 2nd
place. flight : pilot :: ship : ? did not work (no "captain").

**Limitations I saw:**
1. One vector per word: the neighbours of *united* are football clubs (manchester, liverpool, arsenal), *delta* gives
   Greek letters, *spirit* gives religious words. So in our tweets the airline name has a vector with a different
   meaning. MiniLM gives a different vector for "united" depending on the sentence.
2. Antonyms are close: good / bad have cosine 0.82. With averaged GloVe, "the flight was good" and "the flight was
   not good" are 0.99 similar. MiniLM gives 0.85, still the same topic but more separated. This also explains why
   GloVe was the weakest classifier.
3. Words not in GloVe get nothing (0.7% of test tokens, e.g. "fleek", "usairwaysfail").""",
8: """---
# Recommendation

My suggestion is to use the same `preprocess()` for everything but a different representation for each task.

**For sentiment: TF-IDF (unigrams + bigrams) + logistic regression.** It had the best results in my tests (accuracy
0.801, macro-F1 0.762, negative recall 0.837). It trains in less than a second, runs on a normal CPU, and you can look
at the weights to see why it decided something. MiniLM was about one macro-F1 point lower but handles neutral tweets,
negations and new words better, so fine-tuning it on the airline's own tweets would be a good next step.

**For finding similar complaints: MiniLM + cosine similarity.** Here meaning is more important than exact words. In
the top 5, MiniLM found complaints with the same reason 45% of the time vs 26% for TF-IDF, and it also finds
paraphrases (suitcase -> luggage). It is still cheap: a small 22M parameter model, around 0.5 ms per tweet on my
laptop, and about 17 MB of vectors for all 11,521 tweets, searched in under a millisecond.

I would not use averaged GloVe, it was the weakest in both tasks. And I would keep stop words, because removing them
reduced macro-F1, especially for tweets with negation.""",
},
}


def rewrite(path, new):
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(# %%.*)$", text)          # [pre, marker, body, marker, body, ...]
    k = 0
    for i in range(1, len(parts), 2):
        if parts[i].startswith("# %% [markdown]"):
            if k in new:
                body = "\n".join(("# " + l) if l else "#" for l in new[k].split("\n"))
                parts[i + 1] = "\n" + body + "\n\n"
            k += 1
    path.write_text("".join(parts), encoding="utf-8")
    print(path.name, "markdown cells:", k, "replaced:", len(new))


for name, new in NEW.items():
    rewrite(SRC / name, new)
