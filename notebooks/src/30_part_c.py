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
