# Noisy airline tweets: pre-processing, representations, sentiment classification and semantic search

<div class="sub">Applied NLP (PCAM* ZG514) · EC-2 Assignment 1 · Nandhaluru Kishore, 2025paml539 · Notebook
<code>2025paml539_ANLP_A1.ipynb</code> · Code and every result file: https://github.com/2025paml539-lab/anlp-a1-kishore</div>

## 1. Problem formulation and data (Part A)

| | Task 1: sentiment detection | Task 2: similar complaints |
|---|---|---|
| Task type | Supervised 3-class, single-label text classification | Semantic search (nearest-neighbour retrieval over embeddings) |
| Input → output | One tweet → {negative, neutral, positive} | A new complaint → 5 most similar training tweets, ranked by cosine similarity |
| Metrics | **Macro-F1** (primary), accuracy, per-class F1, negative recall, confusion matrix | Qualitative relevance of the top 5; **label agreement@5**: share of the top 5 with the same `negativereason` as the query |

**Why macro-F1.** The classes are imbalanced: after de-duplication 63.0 % negative, 21.1 % neutral, 15.8 % positive.
A model that always answers *negative* already scores 0.630 accuracy but only 0.258 macro-F1. Macro-F1 weights the
small classes equally, so it exposes this failure. The classifier also uses `class_weight="balanced"`.

**Data.** 14,640 tweets; 187 texts occur more than once and 25 of them carry conflicting labels. I dropped the
conflicting texts and kept one copy of the others: **14,402 tweets**, split once, stratified 80/20 with seed 42, into
11,521 training and 2,881 test tweets with no text in both. Negative tweets are longer (median 21 words, against 14).
Noise: every tweet has an @mention; 16.3 % have hashtags, 8.1 % URLs, 7.9 % slang, 5.0 % HTML entities, 3.3 % emojis,
2.6 % emoticons and 1.5 % elongated words. Five noisy examples are in notebook A.3.

**A data problem.** The words *cancel*, *late* and *booking* never occur on their own. The file replaced the substring
*cancel* with "Cancelled Flight", *late* with "Late Flight" and *booking* with "Flight Booking Problems" (three of the
`negativereason` names), in 1,552 tweets. So *cancelled* reads "Cancelled Flightled", *later* "Late Flightr" and
*rebooking* "reFlight Booking Problems". The substitution is exactly reversible, so it is the first pre-processing step.

## 2. Pre-processing (Part B)

`preprocess(text, remove_stopwords=False, lemmatize=False, emoji_mode="words")` is an ordered list of named steps. A
`trace()` helper shows the output of each step, and 9 `assert` checks guard against regressions.

| Step | Choice | Justification |
|---|---|---|
| Repair, HTML, Unicode | undo the substitution; `&amp;`→`&`; NFKC, curly→straight quotes, skin tones dropped | restores real words; `don’t` = `don't` |
| URLs, @mentions | placeholders `<url>`, `<user>` | the presence of a link is a signal, its target is not; handles would teach *which airline* (US Airways is 78 % negative) instead of *what was said*. GloVe Twitter has vectors for both placeholders |
| Emoticons, emojis | `:(`→`sad`, `<3`→`love`; `emoji.demojize` 😡→`enraged face`; runs of one emoji cut to 2 | keeps strong sentiment cues as words every model can use. Without the cut, one tweet with 32 × 🙏 became 91 tokens |
| Hashtags | drop `#`, split CamelCase: `#UnitedFail`→`united fail` | one rare token becomes known words |
| Case | lower-case, *after* the emoticon step (`:D`) | halves case variants. Some ALL-CAPS emphasis is lost; accepted trade-off |
| Contractions, slang | `can't`→`can not`, `dont`→`do not`; `u`→`you`, `thx`→`thanks`, `ridic`→`ridiculous` | negation becomes an explicit `not` token; informal spellings map to words the embeddings know |
| Elongation | 3+ repeats → 2: `sooooo`→`soo`, `!!!`→`!` | merges unbounded variants, keeps a trace of emphasis and real double letters (`good`) |
| Numbers, punctuation | `<number>`; keep only `!` and `?` | flight numbers and prices are one-off IDs; `!` and `?` mark emotion and questions |
| Stop words *(optional, off)* | NLTK list **minus** not, no, nor, never, but, very, too, only, up, down … | removing *not* flips sentiment (measured in §4); off by default because bigrams and MiniLM need function words |
| Lemmatization *(optional, off)* | spaCy `en_core_web_sm` | vocabulary −17 %, but it erases tense and MiniLM works best on natural text |

{{table:vocab_stages}}

An example from the 10-tweet before/after table (notebook B.2): *"@united having to pay for a hotel room in Cleveland
because of last minute Cancelled Flightled connecting flight. Booked through united..Unimpressed!"* →
`<user> having to pay for a hotel room in cleveland because of last minute cancelled connecting flight booked through united unimpressed !`

### Tokenizer comparison (cleaned training set; unseen words measured on the test set)

{{table:tokenizers}}

{{table:rare_words}}

**Which handles unseen words best.** The word-level vocabulary is limited to the training data: 30.1 % of test tweets
contain a word never seen in training, and BoW and TF-IDF drop such words. Both subword tokenizers produced **no
unknown token**. They split rare words into known pieces whose first piece usually carries the meaning (`delay ##y ##y ##yed`,
`re ##book ##ed`). They need about 25 % more tokens per tweet (23.7 against 18.9), partly because `<user>`
becomes `< user >`, yet they use fewer distinct pieces (about 8,300–8,600) than there are distinct words (9,802).
**Byte-level BPE is the most robust**: it works on bytes, so no input can ever be unknown, and its splits are often
cleaner (`# united fail`). WordPiece can still fall back to `[UNK]` on characters outside its vocabulary, which the
emoji-to-words step avoids. Subword tokenization is what lets MiniLM (WordPiece) read *delayyyyed* as *delay*.

## 3. Representations and classification (Part C)

R1 `CountVectorizer`; R2 `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)`; both use `min_df=2` and are fitted
on the training set only. R3 is the mean of `glove-twitter-100` vectors; 99.3 % of test tokens have a vector. R4 is
`all-MiniLM-L6-v2`, mean-pooled and L2-normalised. All four use the same input text and the same classifier:
`LogisticRegression(class_weight="balanced", max_iter=3000, random_state=42)`.

{{table:results}}

<div class="fig"><img src="../artifacts/figures/c_confusion_matrices.png"></div>
<p class="caption">Figure 1. Test-set confusion matrices (rows = true class, columns = predicted).</p>

**Result.** **TF-IDF is the best single model** (macro-F1 0.762), one point ahead of MiniLM (0.752). BoW (0.743) and
averaged GloVe (0.715) follow. The brief expected contextual embeddings to win, and on this data they did not. The task
is dominated by strong domain phrases (*thank you*, *the worst*, *on hold*, *<number> hours*) that bigram TF-IDF
weights directly. MiniLM is a general-purpose encoder: it is frozen, never fine-tuned on sentiment, and a linear layer
on top can only use what its 384 dimensions already encode. MiniLM is still the best on the hardest class: neutral F1
0.651, and only 14.9 % of neutral tweets called negative, against 22.2 % for TF-IDF. Averaged GloVe is the weakest
because averaging discards word order and lets frequent neutral words dilute the few sentiment words.

**Ablation: R2 with and without stop words.**

{{table:ablation}}

Stop-word removal **hurts**. Keeping negations limits the loss (0.762 → 0.755). Removing the full NLTK list costs more
(0.748), and much more on the 986 test tweets that contain a negation (0.654 → 0.611). The list contains *not*, *no*
and *but*, and 8 of the 12 strongest negative bigrams (*is not*, *the worst*, *on hold*, *my bag* …) contain a stop
word, so these features can no longer be formed. Tweets are short, so function words carry much of the meaning.

**Three test tweets that R1/R2 get wrong and R4 gets right** (349 such tweets; 232 the other way round):

{{table:three_cases}}

1. *Sparse vs dense.* The only sentiment word, *displeased*, is below `min_df` and is not a feature of R1 or R2. What
   remains reads as a neutral report. Dense models place *displeased* near other negative words, so R3 and R4 are right.
2. *Static vs contextual.* *despise* and *thee* are unseen by the sparse models, and the leftover pattern *how much i
   … !* is typical of positive tweets. R3 knows *despise*, but one negative vector averaged with 8 neutral ones is
   diluted. R4 computes each token's vector from the whole sentence, so *despise* dominates the sentence vector.
3. *Context and contrast.* *can not* and *miss* are strong negative features in airline tweets (missed flights). Bag
   models add them up. Only the contextual model reads that *but … I sincerely miss you* addressed to an airline is
   affection.

## 4. Semantic similarity and search (Part D)

`search(query, rep, k=5)` cleans the query with the same `preprocess()`, encodes it with the fitted R2 or R4, and ranks
the 11,521 training tweets by cosine similarity. Top 3 of 5 are shown here; all 5 are in the notebook.

{{table:search}}

TF-IDF scores only shared words. For *crew was amazing, thank you* its top five are all the two-word tweet *"Thank
you."*, because *crew* and *amazing* are not matched. For the cancellation query it ranks *"Deborah helped me"*
(positive) 4th on the single word *helped*. MiniLM returns crew praise written with different words (*outstanding,
fantastic, great*) and five negative cancellation complaints asking for help. For a paraphrase with no shared keyword,
*"my suitcase never showed up"*, TF-IDF returns *"the pilot never showed up"* and MiniLM returns three Lost Luggage
tweets, one of them *"not my luggage"*. MiniLM was trained contrastively on about a billion sentence pairs to place
equal meanings close together, so synonyms such as *suitcase / luggage / bags* end up near each other. In TF-IDF they
are orthogonal dimensions.

**Measured over 1,565 negative test complaints with a known reason:**

{{table:agreement}}

MiniLM is best for all 9 reasons, for example Lost Luggage 0.61 against 0.24 for TF-IDF, and Cancelled Flight 0.48
against 0.18.

**GloVe (R3): neighbours (left), one vector per word (right), analogies.**

{{table:glove}}

Neighbours capture spelling variants (*canceled* 0.96), inflections and related objects (*suitcase*, *baggage*). The
analogy *delay : delayed :: cancel : ?* is solved (*cancelled*), and *worse* comes 2nd for *good : better :: bad*. The
role analogy *flight : pilot :: ship* fails.

**Limitation of static embeddings.** There is **one vector per word, whatever the sense.** The airline names *united*,
*delta*, *virgin* and *spirit* are ordinary English words, and their GloVe neighbours are football clubs, Greek letters
and religious terms. So the vector for *united* in *"United lost my bag"* is mostly about Manchester United. A second
limitation: **antonyms share contexts**.

{{table:sims}}

Averaged GloVe rates *good* and *not good* 0.99 similar. Adding *not* barely moves the average and cannot flip
*good*. MiniLM gives 0.85: still the same topic, but clearly separated.

## 5. Errors and limitations

* The neutral class is the main error source for every model: 15–22 % of neutral tweets are predicted negative.
  Neutral tweets are often questions about a problem (*"is flight 882 cancelled?"*), and the labels themselves are
  noisy (25 duplicated texts had conflicting labels).
* MiniLM is used frozen. Fine-tuning it might overtake TF-IDF, but that was not tested: the brief asks for the same
  classifier on every representation. No hyper-parameters were tuned (default `C=1.0` for all), so the comparison
  is fair but not maximal.
* Search is evaluated with a proxy (same `negativereason`) and on three hand-written queries, not with human relevance
  judgements. Lower-casing loses ALL-CAPS anger, and placeholders cost subword tokenizers two extra tokens each.

## 6. Recommendation to the airline team

Use one shared `preprocess()` step and **a different representation for each task**. **Sentiment routing: TF-IDF
(unigrams + bigrams) with balanced logistic regression.** It was the most accurate option (accuracy 0.801, macro-F1
0.762, negative recall 0.837). It trains in under a second, runs on a plain CPU and its weights can be audited (*the
worst*, *on hold*). MiniLM scored one macro-F1 point lower but handles neutral, negated and unseen phrasing better;
fine-tuning it on the team's own labelled tweets is the natural next step. **Similar-complaint search: MiniLM sentence
embeddings with cosine similarity.** Here meaning matters more than keywords. In the top five results MiniLM found
complaints with the same cause 45 % of the time, against 26 % for TF-IDF, and it retrieves paraphrases (*suitcase* →
*luggage*). The cost is small: a 22 M-parameter model encoding a tweet in about 0.5 ms on a laptop GPU, and 17 MB of
vectors for 11,521 tweets, searched in under a millisecond. Averaged GloVe is not recommended: it was the weakest on
both tasks. Keep stop words, because removing them lowered macro-F1, most on negated tweets.

## References and declaration

Dataset: CrowdFlower, *Twitter US Airline Sentiment*, Kaggle (CC BY-NC-SA 4.0). Pre-trained models and data: GloVe
Twitter (Pennington, Socher, Manning, 2014) via gensim `glove-twitter-100`; `sentence-transformers/all-MiniLM-L6-v2`
(Reimers & Gurevych, 2019; Wang et al., *MiniLM*, 2020); `bert-base-uncased` WordPiece (Devlin et al., 2019) and
`gpt2` byte-level BPE (Radford et al., 2019) tokenizers from Hugging Face; spaCy `en_core_web_sm`; NLTK stop words and
TweetTokenizer; `emoji`; scikit-learn. Python {{python}}; library versions in the README.
**AI-assistant use:** an AI coding assistant helped write code and draft text. I chose and checked the approach, ran
every experiment, verified each number against the result files, and can explain every part of the submission.
