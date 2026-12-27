# %% [markdown]
# ---
# # Part C - Representations and classification
#
# | | Representation | Tool |
# |---|---|---|
# | R1 | Bag of Words | CountVectorizer |
# | R2 | TF-IDF, unigrams + bigrams | TfidfVectorizer(ngram_range=(1,2)) |
# | R3 | Average of GloVe word vectors | glove-twitter-100 (gensim) |
# | R4 | Sentence embeddings | all-MiniLM-L6-v2 |
#
# All four use the same cleaned text, the same split and the same classifier:
# `LogisticRegression(class_weight="balanced")`, so only the representation changes. The vectorizers are fit on train
# only. I used `min_df=2` for R1 and R2 to drop words that appear only once (mostly typos and IDs).

# %%
# Common settings: same classifier and same tokenization for every representation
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
# ## C.1 R1 BoW and R2 TF-IDF

# %%
# R1 Bag of Words and R2 TF-IDF (fit on train only, applied to test)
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
# ## C.2 R3 GloVe average
#
# I used the GloVe Twitter vectors because they were trained on tweets. They even have vectors for `<user>`, `<url>`
# and `<number>`. Each tweet = average of the vectors of its words (unknown words skipped).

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
# ## C.3 R4 MiniLM sentence embeddings
#
# MiniLM is a small transformer (6 layers) trained to put sentences with similar meaning close together. Every word
# vector depends on the whole sentence (attention), then they are averaged into one 384-d vector. I normalize the
# vectors so dot product = cosine similarity, which I need in Part D.

# %%
# R4: encode all tweets with MiniLM (uses GPU if available, otherwise CPU)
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
# ## C.4 Same classifier on each representation

# %%
# Train the same logistic regression on each representation and collect the metrics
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
# ### Confusion matrices (rows = true, columns = predicted)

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
# ## C.5 Ablation: TF-IDF with and without stop words
#
# I compare three versions of R2:
# 1. no stop word removal (default)
# 2. remove stop words but keep negations (my list)
# 3. remove the full NLTK list, which also removes not, no, but ...
#
# I also check the score only on test tweets that contain a negation word.

# %%
# Ablation: TF-IDF with no stop-word removal, my stop-word list, and the full NLTK list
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
# ## C.6 Tweets that R1/R2 get wrong but R4 gets right

# %%
# Find test tweets where R1 or R2 is wrong but R4 is right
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
# **Why R4 is right on these three:**
#
# 1. *"I am completely **displeased** with the service..."* - the word *displeased* appears less than twice in
#    training, so it is not a feature for R1/R2 (min_df=2). Without it the tweet looks neutral. This is the problem
#    with sparse vectors: every word is its own column and a new word gets nothing. Dense vectors (GloVe, MiniLM) put
#    *displeased* close to other negative words, so R3 and R4 get it right.
# 2. *"oh united, how much I **despise thee**!"* - R1, R2 and even R3 say positive. The pattern "how much I ... !" is
#    usually positive ("how much I love ..."). GloVe knows *despise* but when you average it with 8 other neutral
#    words the negative part gets diluted. MiniLM reads the whole sentence together (contextual), so *despise* wins.
#    This shows static vs contextual.
# 3. *"I can't say what airline I am on right now, but I sincerely **miss you**. #bestairline"* - true label is
#    positive. In airline tweets "not" and "miss" (missed flight) are strong negative words so bag-of-words models add
#    them up and say negative. You need the order and context ("but ... miss you") to understand it, which only R4 has.
#
# It is not one-sided though: there are 232 tweets where R4 is wrong and both R1 and R2 are right (349 the other way).

# %% [markdown]
# ## C.7 Part C summary
#
# - **TF-IDF (R2) was the best** here: accuracy 0.801, macro-F1 0.762. MiniLM (R4) was close behind with 0.784 /
#   0.752, then BoW 0.779 / 0.743 and GloVe 0.750 / 0.715. All of them are way better than always-negative (0.258).
# - The brief said contextual embeddings should do best, but in my results TF-IDF was about 1 point higher. I think the
#   reason is that this data has a lot of strong keyword phrases ("thank you", "the worst", "on hold", "<number>
#   hours") which bigram TF-IDF picks up directly. MiniLM is not fine-tuned for sentiment, we just put a logistic
#   regression on top of it.
# - But MiniLM is clearly best on the **neutral** class (F1 0.651) and confuses neutral with negative much less (14.9%
#   vs 22.2% for TF-IDF).
# - GloVe average is the weakest, averaging loses word order and the few sentiment words get mixed with neutral ones.
# - **Stop words:** removing them makes TF-IDF worse (0.762 -> 0.755 keeping negations, -> 0.748 with the full list).
#   On tweets that contain a negation it drops from 0.654 to 0.611 with the full list, because "not", "no", "but" are
#   removed and bigrams like "is not" or "the worst" can't be formed anymore. So I keep stop words.

