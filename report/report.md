<div class="title">
<h1>Applied NLP (PCAM* ZG514) – Assignment 1</h1>
<p>Pre-processing, representations, sentiment classification and semantic search on airline tweets</p>
<p>Nandhaluru Kishore &nbsp;|&nbsp; BITS ID: 2025paml539</p>
<p>GitHub: https://github.com/2025paml539-lab/anlp-a1-kishore</p>
</div>

## 1. Problem formulation and EDA (Part A)

The airline team wants two things from the tweets, so I treated it as two NLP tasks:

| | Sentiment detection | Finding similar complaints |
|---|---|---|
| Task type | Multi-class text classification (3 classes) | Semantic search (nearest neighbours by cosine similarity) |
| Input | One tweet | A new complaint + the old (training) tweets |
| Output | negative / neutral / positive | Top 5 most similar old tweets |
| Metrics | Macro-F1 (main), accuracy, per-class F1, confusion matrix | Reading the top 5 results, and "label agreement@5" (see Part D) |

**Why macro-F1:** the classes are imbalanced (63.0% negative, 21.1% neutral, 15.8% positive after cleaning). If a
model just predicts "negative" every time it gets 0.630 accuracy but only 0.258 macro-F1. So accuracy alone looks good
even for a useless model. Macro-F1 gives each class equal weight. I also used `class_weight="balanced"` in the
classifier.

**Data:** 14,640 tweets. 187 texts were repeated and 25 of them had different labels for the same text. I removed the
conflicting ones and kept one copy of the others, giving 14,402 tweets. Then one stratified 80/20 split (seed 42):
11,521 train and 2,881 test. Negative tweets are longer (median 21 words vs 14). Every tweet has an @mention, 16.3%
have hashtags, 8.1% URLs, 7.9% slang, 5.0% HTML entities like `&amp;`, 3.3% emojis, 2.6% emoticons and 1.5% elongated
words like "sooooo". The five noisy examples are in the notebook (A.3).

**A problem I found in the data:** the words "cancel", "late" and "booking" never appear normally. They were replaced
by the reason names "Cancelled Flight", "Late Flight" and "Flight Booking Problems" in 1,552 tweets, so "cancelled"
appears as "Cancelled Flightled", "later" as "Late Flightr" and "rebooking" as "reFlight Booking Problems". Since it
can be reversed exactly, I undo it as the first cleaning step.

## 2. Pre-processing and tokenization (Part B)

My `preprocess(text, remove_stopwords=False, lemmatize=False)` function runs these steps in order:

| Step | What I did | Why |
|---|---|---|
| Fix substitution, HTML, Unicode | undo the replacement above; `&amp;` → `&`; NFKC and normal quotes | get the real words back; `don’t` = `don't` |
| URLs and @mentions | replace with `<url>` and `<user>` | the link/handle itself is not useful. Keeping handles would make the model learn the airline (US Airways is 78% negative) instead of the text. GloVe Twitter has vectors for these placeholders |
| Emoticons and emojis | `:(` → sad, `<3` → love; `emoji.demojize`, 😡 → enraged face | they carry sentiment, so I turn them into words instead of deleting. I also cut long runs of one emoji (one tweet had 32 🙏) |
| Hashtags | remove # and split CamelCase: #UnitedFail → united fail | hashtags often have the sentiment |
| Lowercase | done after the emoticon step (because of `:D`) | smaller vocabulary; we lose some ALL CAPS anger |
| Contractions and slang | can't → can not, dont → do not; u → you, thx → thanks | "not" stays a separate word; slang maps to normal words |
| Elongation | 3+ repeated letters → 2 (sooooo → soo, !!! → !) | many spellings become one, but "good" is not changed |
| Numbers and punctuation | numbers → `<number>`; keep only ! and ? | flight numbers and times have no sentiment; ! and ? show emotion |
| Stop words (optional, off) | NLTK list but I keep not, no, never, but, very, too, etc. | removing "not" can flip the sentiment (tested in Part C) |
| Lemmatization (optional, off) | spaCy | reduces vocabulary 17% but removes tense; not needed for MiniLM |

{{table:vocab_stages}}

Example from the 10-tweet table in the notebook: *"@united having to pay for a hotel room in Cleveland because of last
minute Cancelled Flightled connecting flight. Booked through united..Unimpressed!"* becomes
`<user> having to pay for a hotel room in cleveland because of last minute cancelled connecting flight booked through united unimpressed !`

**Tokenizers** (on the cleaned training tweets, unknown words counted on the test set):

{{table:tokenizers}}

{{table:rare_words}}

The word-level tokenizer only knows words from the training set, and 30.1% of test tweets have at least one word it
has never seen (BoW and TF-IDF just ignore these). WordPiece and byte-level BPE had zero unknown tokens. They break a
new word into known pieces, and the first piece usually keeps the meaning (`delay ##y ##y ##yed`, `re ##book ##ed`).
They need about 25% more tokens per tweet (23.7 vs 18.9), partly because `<user>` is split into `< user >`, but they
use fewer different pieces (about 8,300–8,600) than the 9,802 words of the word-level vocabulary. In my opinion
**byte-level BPE handles unseen words best**: it works on bytes, so nothing can ever be unknown, and some splits are
cleaner (`# united fail`). WordPiece is very close but can still give `[UNK]` for strange characters. This is also why
MiniLM (WordPiece) can still read "delayyyyed" as "delay".

## 3. Representations and classification (Part C)

R1 is `CountVectorizer` and R2 is `TfidfVectorizer(ngram_range=(1,2))`, both with `min_df=2` and fitted on train only.
R3 is the average of `glove-twitter-100` vectors (99.3% of test words have a vector). R4 is `all-MiniLM-L6-v2`. All
four use the same cleaned text and the same `LogisticRegression(class_weight="balanced")`.

{{table:results}}

<div class="fig"><img src="../artifacts/figures/c_confusion_matrices.png"></div>
<p class="caption">Figure 1: Confusion matrices on the test set (rows = true, columns = predicted)</p>

**Results:** TF-IDF was the best (macro-F1 0.762), MiniLM was second (0.752), then BoW (0.743) and GloVe (0.715). I
expected MiniLM to win as the brief says, but here TF-IDF was about one point better. I think it is because this data
has many strong keyword phrases ("thank you", "the worst", "on hold", "&lt;number&gt; hours") that bigram TF-IDF catches
directly, while MiniLM is not fine-tuned for sentiment, we only put a logistic regression on top. MiniLM was still the
best on the neutral class (F1 0.651) and called only 14.9% of neutral tweets negative, compared with 22.2% for TF-IDF.
GloVe was the weakest because averaging loses the word order and the few sentiment words get mixed with neutral ones.

**Ablation – TF-IDF with and without stop words:**

{{table:ablation}}

Removing stop words made the results worse. With my list (keeping negations) macro-F1 went from 0.762 to 0.755, and
with the full NLTK list to 0.748. On the 986 test tweets with a negation word it dropped from 0.654 to 0.611, because
"not", "no" and "but" get removed and bigrams like "is not" or "the worst" can no longer be formed. Tweets are short,
so small words matter a lot. That is why I keep stop words.

**Three tweets that R1/R2 get wrong and R4 gets right** (349 tweets like this; 232 the other way round):

{{table:three_cases}}

1. *Sparse vs dense:* "displeased" is the only sentiment word but it is below `min_df`, so R1/R2 don't have it as a
   feature and the rest looks neutral. GloVe and MiniLM put "displeased" near other negative words, so R3 and R4 are right.
2. *Static vs contextual:* "despise thee" is unseen for R1/R2 and "how much I ... !" is usually positive. GloVe knows
   "despise" but after averaging with 8 neutral words it is diluted. MiniLM reads the whole sentence, so "despise" wins.
3. *Context:* "can not" and "miss" are strong negative words in airline tweets (missed flights), so the bag-of-words
   models say negative. Only MiniLM understands that "but ... I sincerely miss you" to an airline is positive.

## 4. Semantic search (Part D)

`search(query, rep, k=5)` cleans the query with the same `preprocess()`, turns it into a vector with R2 or R4, and
ranks the 11,521 training tweets by cosine similarity. Below are the top 3 (all 5 are in the notebook).

{{table:search}}

TF-IDF only matches words. For "crew was amazing, thank you" all its top 5 results are just "Thank you.", it ignored
"crew" and "amazing". For the cancelled query it put "Deborah helped me" (a positive tweet) 4th only because of
"helped". MiniLM found tweets praising the crew with different words (outstanding, fantastic, great) and five negative
cancellation complaints asking for help. I also tried my own query "my suitcase never showed up": TF-IDF returned "the
pilot never showed up" (same words, different problem) and MiniLM returned lost luggage tweets, including "not my
luggage", which has no word in common with the query. MiniLM was trained on many sentence pairs to put similar
meanings close together, so suitcase / luggage / bags end up near each other, while in TF-IDF they are just different
columns.

To get a number, for 1,565 negative test tweets I checked how many of the top 5 results have the same
`negativereason` (label agreement@5):

{{table:agreement}}

MiniLM was the best for all 9 reasons, e.g. Lost Luggage 0.61 vs 0.24 and Cancelled Flight 0.48 vs 0.18.

**GloVe neighbours (left 3 columns), polysemy check (right 4 columns) and analogies:**

{{table:glove}}

The neighbours make sense (canceled 0.96, suitcase, baggage). delay : delayed :: cancel : ? gives "cancelled", which
is right, and good : better :: bad : ? gives "worse" in 2nd place. flight : pilot :: ship : ? did not work.

**Limitation of static embeddings:** GloVe has only one vector per word. The airline names united, delta, virgin and
spirit are also normal words, and their neighbours are football clubs, Greek letters and religious words. So "united"
in "United lost my bag" gets the Manchester United vector. Another problem is that opposite words are close because
they appear in the same contexts:

{{table:sims}}

With averaged GloVe "the flight was good" and "the flight was not good" are 0.99 similar, adding "not" hardly changes
the average. MiniLM gives 0.85, still the same topic but more separated.

## 5. Errors and limitations

- Neutral is the hardest class for all models: 15–22% of neutral tweets are predicted negative. Many neutral tweets
  are questions about a problem ("is flight 882 cancelled?") and some labels are noisy (25 texts had two labels).
- I used MiniLM without fine-tuning and did not tune hyper-parameters (C=1.0 for all), to keep the comparison fair as
  the brief asks for the same classifier. Fine-tuning might change the ranking but I did not test it.
- The search check uses `negativereason` as a proxy, not real human relevance judgements. Lowercasing also loses ALL
  CAPS anger.

## 6. Recommendation

My suggestion is to use the same `preprocess()` for everything but a different representation for each task. For
sentiment, TF-IDF (unigrams + bigrams) with logistic regression. It had the best results in my tests (accuracy 0.801,
macro-F1 0.762, negative recall 0.837), it trains in less than a second, runs on a normal CPU, and you can look at the
weights to see why it decided something. MiniLM was about one macro-F1 point lower but handles neutral tweets,
negations and new words better, so fine-tuning it on the airline's own tweets would be a good next step. For finding
similar complaints, MiniLM with cosine similarity, because here meaning is more important than exact words. In the top
5, MiniLM found complaints with the same reason 45% of the time vs 26% for TF-IDF, and it finds paraphrases (suitcase →
luggage). It is still cheap: a small 22M-parameter model, around 0.5 ms per tweet on my laptop, and about 17 MB of
vectors for 11,521 tweets. I would not use averaged GloVe since it was the weakest in both tasks, and I would keep stop
words because removing them reduced macro-F1, especially for tweets with negation.

## References

1. CrowdFlower, Twitter US Airline Sentiment dataset, Kaggle (CC BY-NC-SA 4.0).
2. Pennington, Socher and Manning (2014), GloVe: Global Vectors for Word Representation (glove-twitter-100 via gensim).
3. Reimers and Gurevych (2019), Sentence-BERT; Wang et al. (2020), MiniLM (sentence-transformers/all-MiniLM-L6-v2).
4. Devlin et al. (2019), BERT (bert-base-uncased tokenizer); Radford et al. (2019), GPT-2 (gpt2 tokenizer).
5. Libraries: scikit-learn, NLTK, spaCy, emoji, Hugging Face transformers, sentence-transformers, gensim. Python {{python}}.

I used an AI assistant for help with the code and with wording the text, as declared in the README. I ran all the
experiments and checked the results myself.
