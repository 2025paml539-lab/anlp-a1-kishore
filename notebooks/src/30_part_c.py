# %% [markdown]
# ---
# # Part C – Text representations and classification (M3)
#
# | # | Representation | Tool and settings | Kind |
# |---|---|---|---|
# | R1 | Bag of Words | `CountVectorizer`, unigrams, raw counts | sparse, word-level, no word order |
# | R2 | TF-IDF | `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` | sparse, unigrams + bigrams (local word order, e.g. *not good*) |
# | R3 | Static embeddings | mean of `glove-twitter-100` vectors over the tweet's words | dense (100-d), one fixed vector per word |
# | R4 | Contextual sentence embeddings | `sentence-transformers/all-MiniLM-L6-v2`, mean-pooled, L2-normalised | dense (384-d), each word read in context |
#
# **Same input, same split, same classifier.** All four are built from the default cleaned text (`clean`) of the
# split made in A.4. Every vectorizer is fitted on the training set only. The classifier is always
# `LogisticRegression(class_weight="balanced", max_iter=3000, random_state=42)` with default `C=1.0`, so differences come
# from the representation alone. `min_df=2` in R1 and R2 drops words seen only once in training (about half the
# vocabulary, see B.3), which are mostly typos and IDs that cannot generalise.

# %%
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

y_train = train_df["airline_sentiment"].to_numpy()
y_test = test_df["airline_sentiment"].to_numpy()


def make_classifier():
    """The one classifier used for every representation."""
    return LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEED)


def whitespace_tokens(text):
    """The cleaned text is already tokenized by preprocess(); split on spaces so placeholders like <user> stay whole."""
    return text.split()


VEC_ARGS = dict(tokenizer=whitespace_tokens, token_pattern=None, lowercase=False, min_df=2)

# %% [markdown]
# ## C.1 R1 Bag of Words and R2 TF-IDF

# %%
features, build_time = {}, {}

t0 = time.time()
bow = CountVectorizer(**VEC_ARGS)
features["R1 BoW"] = (bow.fit_transform(train_df["clean"]), bow.transform(test_df["clean"]))
build_time["R1 BoW"] = time.time() - t0

t0 = time.time()
tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, **VEC_ARGS)
features["R2 TF-IDF"] = (tfidf.fit_transform(train_df["clean"]), tfidf.transform(test_df["clean"]))
build_time["R2 TF-IDF"] = time.time() - t0

for name in features:
    Xtr, Xte = features[name]
    print(f"{name:10s} train {Xtr.shape}, non-zeros per tweet {Xtr.getnnz(axis=1).mean():.1f}, "
          f"density {100 * Xtr.nnz / (Xtr.shape[0] * Xtr.shape[1]):.3f} %")

# %% [markdown]
# ## C.2 R3 Static embeddings: averaged GloVe Twitter vectors
#
# `glove-twitter-100` was trained on 2 billion tweets, so it matches our domain and already has vectors for the
# placeholders `<user>`, `<url>` and `<number>` (the Stanford GloVe Twitter pre-processing used the same ones) and for
# `!` and `?`. A tweet is the mean of the vectors of its words that GloVe knows; words it does not know are skipped,
# and a tweet with no known word would get a zero vector.

# %%
import gensim.downloader as gensim_api

t0 = time.time()
glove = gensim_api.load("glove-twitter-100")     # ~387 MB, downloaded once to ~/gensim-data
print(f"GloVe Twitter: {len(glove.key_to_index):,} words x {glove.vector_size} dims, loaded in {time.time() - t0:.1f} s")


def glove_mean(text):
    vecs = [glove[w] for w in text.split() if w in glove.key_to_index]
    return np.mean(vecs, axis=0) if vecs else np.zeros(glove.vector_size, dtype=np.float32)


t0 = time.time()
features["R3 GloVe avg"] = (np.vstack(train_df["clean"].map(glove_mean)), np.vstack(test_df["clean"].map(glove_mean)))
build_time["R3 GloVe avg"] = time.time() - t0

tokens_test = [t for s in test_df["clean"] for t in s.split()]
glove_cov = {
    "test_tokens_in_glove_%": round(100 * np.mean([t in glove.key_to_index for t in tokens_test]), 2),
    "test_tweets_with_zero_vector": int((np.abs(features["R3 GloVe avg"][1]).sum(axis=1) == 0).sum()),
    "most_common_missing": Counter(t for t in tokens_test if t not in glove.key_to_index).most_common(10),
}
save_json(glove_cov, "c_glove_coverage")
glove_cov

# %% [markdown]
# ## C.3 R4 Contextual sentence embeddings: MiniLM
#
# `all-MiniLM-L6-v2` is a 6-layer, 22 M-parameter Transformer distilled from a larger model and fine-tuned on about
# 1 billion sentence pairs to put sentences with the same meaning close together. It tokenizes with WordPiece (Part B),
# runs self-attention so every token's vector depends on the whole tweet, and mean-pools the token vectors into one
# 384-d sentence vector. Embeddings are L2-normalised so a dot product is the cosine similarity (used in Part D).

# %%
import torch
from sentence_transformers import SentenceTransformer

torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
minilm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)


def encode(texts):
    return minilm.encode(list(texts), batch_size=128, normalize_embeddings=True, show_progress_bar=False,
                         convert_to_numpy=True)


t0 = time.time()
features["R4 MiniLM"] = (encode(train_df["clean"]), encode(test_df["clean"]))
build_time["R4 MiniLM"] = time.time() - t0
print(f"device {DEVICE}; encoded {len(train_df) + len(test_df):,} tweets in {build_time['R4 MiniLM']:.1f} s; "
      f"max sequence length {minilm.max_seq_length} tokens")

# %% [markdown]
# ## C.4 Train the same classifier on each representation

# %%
models, preds, rows = {}, {}, []
for name, (Xtr, Xte) in features.items():
    clf = make_classifier()
    t0 = time.time()
    clf.fit(Xtr, y_train)
    fit_s = time.time() - t0
    t0 = time.time()
    p = clf.predict(Xte)
    pred_ms = 1000 * (time.time() - t0) / len(y_test)
    models[name], preds[name] = clf, p
    report = classification_report(y_test, p, labels=LABELS, output_dict=True, zero_division=0)
    rows.append({
        "representation": name,
        "dimensions": Xtr.shape[1],
        "accuracy": round(report["accuracy"], 4),
        "macro-F1": round(report["macro avg"]["f1-score"], 4),
        **{f"F1 {l}": round(report[l]["f1-score"], 3) for l in LABELS},
        "recall negative": round(report["negative"]["recall"], 3),
        "build features (s)": round(build_time[name], 1),
        "fit (s)": round(fit_s, 1),
    })

results = pd.DataFrame(rows).set_index("representation")
results.loc["Majority class (always negative)"] = {"dimensions": 0, "accuracy": majority["accuracy"],
                                                   "macro-F1": majority["macro_f1"]}
results.to_csv(RESULTS / "c_results.csv")
results

# %% [markdown]
# ### Confusion matrices (test set, rows = true class, columns = predicted)

# %%
fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))
cms = {}
for ax, name in zip(axes, features):
    cm = confusion_matrix(y_test, preds[name], labels=LABELS)
    cms[name] = cm.tolist()
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{name}\nacc {results.loc[name, 'accuracy']:.3f} · macro-F1 {results.loc[name, 'macro-F1']:.3f}")
    ax.grid(False)                      # the seaborn grid would cross the cell values
    ax.set_xlabel("predicted")
    ax.set_ylabel("true" if ax is axes[0] else "")
plt.tight_layout()
save_fig(fig, "c_confusion_matrices")
save_json(cms, "c_confusion_matrices")
plt.show()

# %%
# Where the errors go: share of each true class predicted as each other class (row-normalised, %)
err = pd.concat({name: pd.DataFrame(np.array(cm) / np.array(cm).sum(axis=1, keepdims=True) * 100,
                                    index=LABELS, columns=LABELS).round(1) for name, cm in cms.items()}, axis=0)
err.index.names = ["representation", "true"]
err.to_csv(RESULTS / "c_confusion_row_pct.csv")
err.unstack(0).loc[:, (slice(None), slice(None))].round(1)

# %% [markdown]
# ## C.5 Ablation: R2 TF-IDF with and without stop-word removal
#
# Three variants of the same R2 pipeline, differing only in the stop-word step:
#
# 1. **no removal** (default),
# 2. **NLTK list minus negations and intensifiers** (`remove_stopwords=True`, the list defined in B.1),
# 3. **full NLTK list**, which also removes *not, no, nor, but, very, too ...* – the naive choice the brief warns about.
#
# Besides the whole test set, scores are reported on the test tweets that contain a negation word, where the effect of
# removing *not* should be visible.

# %%
FULL_NLTK = set(stopwords.words("english"))
NEGATIONS = {"not", "no", "nor", "never", "nothing", "nobody", "none", "cannot"}


def drop_words(text, words):
    return " ".join(t for t in text.split() if t not in words)


variants = {
    "1 no stop-word removal": (train_df["clean"], test_df["clean"]),
    "2 remove stop words, keep negations": (train_df["clean_nostop"], test_df["clean_nostop"]),
    "3 remove full NLTK list (incl. not, no)": (train_df["clean"].map(lambda t: drop_words(t, FULL_NLTK)),
                                                test_df["clean"].map(lambda t: drop_words(t, FULL_NLTK))),
}
neg_mask = test_df["clean"].map(lambda t: bool(NEGATIONS & set(t.split()))).to_numpy()

abl_rows, abl_preds = [], {}
for name, (tr, te) in variants.items():
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, **VEC_ARGS)
    Xtr, Xte = vec.fit_transform(tr), vec.transform(te)
    p = make_classifier().fit(Xtr, y_train).predict(Xte)
    abl_preds[name] = p
    abl_rows.append({
        "variant": name,
        "features": Xtr.shape[1],
        "tokens / tweet": round(tr.str.split().str.len().mean(), 1),
        "accuracy": round(accuracy_score(y_test, p), 4),
        "macro-F1": round(f1_score(y_test, p, average="macro"), 4),
        f"macro-F1, tweets with a negation (n={neg_mask.sum()})": round(f1_score(y_test[neg_mask], p[neg_mask], average="macro"), 4),
        "F1 neutral": round(f1_score(y_test, p, labels=["neutral"], average="macro"), 3),
    })
ablation = pd.DataFrame(abl_rows).set_index("variant")
ablation.to_csv(RESULTS / "c_ablation_stopwords.csv")
ablation

# %%
# Which highly weighted bigrams disappear when stop words are removed? Top bigrams of the default R2 model per class.
clf_r2 = models["R2 TF-IDF"]
vocab_r2 = np.array(tfidf.get_feature_names_out())
is_bigram = np.array([" " in f for f in vocab_r2])
top_bigrams = {}
for k, label in enumerate(clf_r2.classes_):
    w = clf_r2.coef_[k].copy()
    w[~is_bigram] = -np.inf
    top = vocab_r2[np.argsort(w)[::-1][:12]]
    top_bigrams[label] = [f"{b}{' *' if any(t in FULL_NLTK for t in b.split()) else ''}" for b in top]
top_bigrams_df = pd.DataFrame(top_bigrams)
top_bigrams_df.to_csv(RESULTS / "c_top_bigrams.csv", index=False)
print("* = bigram contains an NLTK stop word, so it cannot exist after full stop-word removal")
top_bigrams_df

# %% [markdown]
# ## C.6 Tweets that R1 or R2 misclassifies but R4 classifies correctly

# %%
r4_right = preds["R4 MiniLM"] == y_test
sparse_wrong = (preds["R1 BoW"] != y_test) | (preds["R2 TF-IDF"] != y_test)
cand = test_df.loc[r4_right & sparse_wrong, ["tweet_id", "text", "clean", "airline_sentiment"]].copy()
cand["R1"] = preds["R1 BoW"][r4_right & sparse_wrong]
cand["R2"] = preds["R2 TF-IDF"][r4_right & sparse_wrong]
cand["R3"] = preds["R3 GloVe avg"][r4_right & sparse_wrong]
cand["R4"] = preds["R4 MiniLM"][r4_right & sparse_wrong]
counts_c6 = {
    "R1_or_R2_wrong_R4_right": int(len(cand)),
    "R4_wrong_R1_and_R2_right": int(((~r4_right) & (preds["R1 BoW"] == y_test) & (preds["R2 TF-IDF"] == y_test)).sum()),
}
save_json(counts_c6, "c_disagreements")
print(counts_c6)

# %%
# Three cases chosen from the candidates above (fixed by tweet_id so the notebook always shows the same ones).
# Each illustrates a different reason; the "unseen by R1/R2" column lists words dropped because min_df=2 never kept them.
CASES = {
    568054330550587392: "unseen word",
    568731988082999296: "meaning of the whole sentence",
    568192942088843264: "contrast and context",
}
bow_vocab = set(bow.vocabulary_)
case_rows = []
for tid, why in CASES.items():
    r = cand.loc[cand["tweet_id"] == tid].iloc[0]
    case_rows.append({"reason": why, "tweet": r["text"], "true": r["airline_sentiment"],
                      "R1": r["R1"], "R2": r["R2"], "R3": r["R3"], "R4": r["R4"],
                      "unseen by R1/R2": ", ".join(w for w in r["clean"].split() if w not in bow_vocab) or "–"})
cases = pd.DataFrame(case_rows)
cases.to_csv(RESULTS / "c_three_cases.csv", index=False)
cases.style.hide(axis="index")

# %%
# Evidence for case 1: what each sparse model "sees" of the tweet, and the word's GloVe neighbours
case1_clean = cand.loc[cand["tweet_id"] == 568054330550587392, "clean"].iloc[0]
print("cleaned      :", case1_clean)
print("R1 keeps     :", " ".join(w for w in case1_clean.split() if w in bow_vocab))
print("GloVe 'displeased' neighbours:", [w for w, _ in glove.most_similar("displeased", topn=6)])

# %% [markdown]
# **Why R4 gets these right.**
#
# 1. **Unseen word – sparse vs dense.** *"I am completely **displeased** with the service I received …"*. The only
#    word that carries the sentiment, *displeased*, occurs at most once in training (below `min_df=2`), so it is not a column of R1 or R2.
#    What remains (*completely, with the service, received, yesterday flying*) reads like a neutral report, and both
#    sparse models say *neutral*. A sparse vector only knows the words it was fitted on; each word is an independent
#    dimension, so *displeased* cannot borrow anything from *unhappy* or *disappointed*. Dense representations place
#    words in a shared space learnt from far more text: GloVe's neighbours of *displeased* are other negative words, so
#    R3 also gets this tweet right, and R4 (WordPiece + a pre-trained encoder) reads it as negative.
# 2. **Whole-sentence meaning – static vs contextual.** *"oh united, how much I **despise thee**!"*. R1, R2 *and* R3 say
#    *positive*. *despise* and *thee* are unseen by the sparse models, and the remaining pattern *how much i … !* is
#    typical of positive tweets ("how much I love …"). R3 knows *despise*, but averaging 9 word vectors dilutes one
#    negative word among neutral ones (*oh, united, how, much, i, !*). R4 builds the vector of every token from the
#    whole sentence through self-attention and was trained to embed *meanings*, so *despise* dominates the sentence
#    vector. This is the static vs contextual difference: a static average treats the tweet as a bag of fixed vectors.
# 3. **Contrast and context.** *"I **can't** say what airline I am on right now, **but** I sincerely **miss you**.
#    #bestairline"*. True label positive; R1, R2 and R3 say *negative*. In this data *not*, *can not* and *miss*
#    (missed flights, missed connections) are strong negative features, and bag-of-words models simply add them up.
#    The positive meaning comes from structure: *but* overrides the first clause, and *miss you* addressed to an airline
#    is affection, not a missed flight. Only a contextual model that reads the words in order and in relation to each
#    other can resolve that the same word *miss* means something different here.
#
# The reverse also happens: R4 is wrong where R1 and R2 are both right on 232 test tweets (against 349 the other way),
# so neither family dominates. Where a single domain keyword decides the label, a sparse model weights that keyword
# directly, while MiniLM, which was never trained on airline sentiment, can blur it with the rest of the sentence.

# %% [markdown]
# ## C.7 Summary of Part C
#
# * **R2 TF-IDF is the strongest single model here** (accuracy 0.801, macro-F1 0.762), slightly ahead of
#   **R4 MiniLM** (0.784 / 0.752); R1 BoW (0.779 / 0.743) and R3 GloVe (0.750 / 0.715) follow. All are far above the
#   always-negative baseline (macro-F1 0.258). The brief expected contextual embeddings to be best; on this data they
#   are not, by one macro-F1 point.
# * **Why TF-IDF holds up:** the task is dominated by a few hundred strong, domain-specific cues (*thank you*,
#   *the worst*, *on hold*, *<number> hours*, *my bag*) that bigram TF-IDF captures directly, and with 11,521 training
#   tweets a linear model can weight 25,252 such features well. MiniLM is a *general* sentence encoder, frozen and not
#   fine-tuned on sentiment, so a linear layer on top can only use what its 384 dimensions happen to encode.
# * **Where R4 is better:** it has the best **neutral F1 (0.651)** and the least neutral→negative confusion
#   (14.9 % of neutral tweets against 22.2 % for R2), and it is the only representation that is robust to unseen
#   words, negation patterns and sentence structure (C.6). These are exactly the tweets the sparse models get wrong.
# * **R3 GloVe is weakest:** averaging static vectors throws away word order and lets frequent neutral words drown out
#   the few sentiment words, even though 99.3 % of test tokens have a GloVe vector.
# * **Stop-word ablation (C.5):** removing stop words *hurts* TF-IDF (macro-F1 0.762 → 0.755 when negations are kept,
#   → 0.748 with the full NLTK list). On the 986 test tweets containing a negation, the full NLTK list drops macro-F1
#   from 0.654 to 0.611, because *not*, *no* and *but* are removed and bigrams such as *is not*, *thank you* and
#   *the worst* can no longer be formed (8 of the 12 strongest negative bigrams contain a stop word). This is why
#   stop-word removal is off by default.
