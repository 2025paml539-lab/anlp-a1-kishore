# %% [markdown]
# ---
# # Part D - Semantic search
#
# ## D.1 Search function
#
# The old tweets are the 11,521 training tweets. A new query goes through the same `preprocess()`, then gets turned
# into a vector with the same R2 or R4, and I rank all training tweets by cosine similarity and take the top 5.

# %%
from sklearn.preprocessing import normalize

INDEX = {
    "R2 TF-IDF": features["R2 TF-IDF"][0],          # sparse, rows already unit length
    "R3 GloVe avg": normalize(features["R3 GloVe avg"][0]),
    "R4 MiniLM": features["R4 MiniLM"][0],          # dense, rows already unit length
}


def embed_query(text, rep):
    clean = preprocess(text)
    if rep == "R2 TF-IDF":
        return tfidf.transform([clean])
    if rep == "R3 GloVe avg":
        return normalize(glove_mean(clean).reshape(1, -1))
    return encode([clean])


def search(query, rep="R4 MiniLM", k=5):
    """Return the k training tweets most similar to `query` under representation `rep`."""
    q = embed_query(query, rep)
    sims = np.asarray(INDEX[rep] @ q.T).ravel() if rep != "R2 TF-IDF" else (INDEX[rep] @ q.T).toarray().ravel()
    top = np.argsort(-sims)[:k]
    out = train_df.iloc[top][["text", "airline_sentiment", "negativereason"]].copy()
    out["text"] = out["text"].map(repair_substitution)        # show readable text (B.0 repair only)
    out.insert(0, "cosine", sims[top].astype(float).round(3))
    out.insert(0, "rank", range(1, k + 1))
    return out.reset_index(drop=True)


def content_words(text):
    return {w for w in preprocess(text, remove_stopwords=True).split() if w not in PLACEHOLDERS and w.isalpha()}


QUERIES = ["my flight got cancelled and nobody helped me", "lost my bags again", "crew was amazing, thank you"]

# %% [markdown]
# ## D.2 The three queries, R2 vs R4
# The column "shared words" shows which words of the query also appear in the result. If it is empty ("-"), the result
# was found only by meaning.

# %%
# Run the three queries from the brief with R2 and R4
search_rows = []
for q in QUERIES:
    for rep in ["R2 TF-IDF", "R4 MiniLM"]:
        res = search(q, rep)
        qw = content_words(q)
        res["shared words"] = res["text"].map(lambda t: ", ".join(sorted(qw & content_words(t))) or "–")
        res.insert(0, "representation", rep)
        res.insert(0, "query", q)
        search_rows.append(res)
search_results = pd.concat(search_rows, ignore_index=True)
search_results.to_csv(RESULTS / "d_search_results.csv", index=False)

for q in QUERIES:
    print(f"\nQUERY: {q!r}")
    with pd.option_context("display.max_colwidth", 115, "display.width", 250):
        display(search_results[search_results["query"] == q]
                .drop(columns="query").set_index(["representation", "rank"]))

# %%
# Summary per query: how many of the top 5 share no content word with the query, and how many are negative
summary_d = (search_results.assign(no_shared=search_results["shared words"].eq("–"),
                                   negative=search_results["airline_sentiment"].eq("negative"),
                                   positive=search_results["airline_sentiment"].eq("positive"))
             .groupby(["query", "representation"], sort=False)
             .agg(mean_cosine=("cosine", "mean"), results_sharing_no_word=("no_shared", "sum"),
                  negative=("negative", "sum"), positive=("positive", "sum")).round(3))
summary_d.to_csv(RESULTS / "d_search_summary.csv")
summary_d

# %% [markdown]
# ### Two extra queries (my own)
# The brief's queries have obvious keywords. I wanted to test queries that use different words than usual.

# %%
# Two extra queries that avoid the usual keywords
PARAPHRASES = ["my suitcase never showed up", "the attendants were so kind to my kids"]
para_rows = []
for q in PARAPHRASES:
    for rep in ["R2 TF-IDF", "R4 MiniLM"]:
        res = search(q, rep, k=3)
        qw = content_words(q)
        res["shared words"] = res["text"].map(lambda t: ", ".join(sorted(qw & content_words(t))) or "–")
        res.insert(0, "representation", rep)
        res.insert(0, "query", q)
        para_rows.append(res)
paraphrase_results = pd.concat(para_rows, ignore_index=True)
paraphrase_results.to_csv(RESULTS / "d_paraphrase_results.csv", index=False)
with pd.option_context("display.max_colwidth", 115, "display.width", 250):
    display(paraphrase_results.set_index(["query", "representation", "rank"]))

# %% [markdown]
# ## D.3 A number for search quality
#
# For each negative test tweet with a known reason (not "Can't Tell") I take the top 5 training tweets and check how
# many have the same `negativereason`. Random would give about the share of that reason in the data, I show that as
# baseline.

# %%
neg_train_reasons = train_df.loc[train_df["airline_sentiment"] == "negative", "negativereason"]
reason_share = neg_train_reasons.value_counts(normalize=True)
qmask = (test_df["airline_sentiment"] == "negative") & test_df["negativereason"].notna() & (test_df["negativereason"] != "Can't Tell")
q_idx = np.where(qmask)[0]
q_reason = test_df["negativereason"].to_numpy()[q_idx]
train_reason = train_df["negativereason"].to_numpy()

test_vectors = {
    "R2 TF-IDF": features["R2 TF-IDF"][1][q_idx],
    "R3 GloVe avg": normalize(features["R3 GloVe avg"][1][q_idx]),
    "R4 MiniLM": features["R4 MiniLM"][1][q_idx],
}
agree_rows = []
for rep, Q in test_vectors.items():
    t0 = time.time()
    S = INDEX[rep] @ Q.T
    S = S.toarray() if hasattr(S, "toarray") else np.asarray(S)
    top5 = np.argsort(-S, axis=0)[:5].T                       # (n_queries, 5) training indices
    ms_per_query = 1000 * (time.time() - t0) / len(q_idx)
    agree = (train_reason[top5] == q_reason[:, None]).mean(axis=1)
    agree_rows.append({"representation": rep, "label agreement@5": round(agree.mean(), 3),
                       "ms per query (ranking only)": round(ms_per_query, 2)})
agree_rows.append({"representation": "random baseline", "label agreement@5": round(float(reason_share.reindex(q_reason).mean()), 3)})
agreement = pd.DataFrame(agree_rows).set_index("representation")
agreement.loc["queries", "label agreement@5"] = len(q_idx)

# Per-reason breakdown for R2 and R4
per_reason = {}
for rep in ["R2 TF-IDF", "R4 MiniLM"]:
    S = INDEX[rep] @ test_vectors[rep].T
    S = S.toarray() if hasattr(S, "toarray") else np.asarray(S)
    top5 = np.argsort(-S, axis=0)[:5].T
    per_reason[rep] = pd.Series((train_reason[top5] == q_reason[:, None]).mean(axis=1)).groupby(q_reason).mean()
per_reason = pd.DataFrame(per_reason).round(3)
per_reason["test queries"] = pd.Series(q_reason).value_counts()
agreement.to_csv(RESULTS / "d_label_agreement.csv")
per_reason.to_csv(RESULTS / "d_label_agreement_per_reason.csv")
display(agreement)
per_reason.sort_values("test queries", ascending=False)

# %% [markdown]
# ## D.4 GloVe nearest neighbours and analogies

# %%
# Five nearest GloVe neighbours of delay, luggage and cancelled
neighbours = pd.DataFrame({w: [f"{n} ({s:.2f})" for n, s in glove.most_similar(w, topn=5)]
                           for w in ["delay", "luggage", "cancelled"]}, index=range(1, 6))
neighbours.to_csv(RESULTS / "d_glove_neighbours.csv")
neighbours

# %%
# Analogy a : b :: c : ?  solved as  vector(b) - vector(a) + vector(c), excluding the three input words
ANALOGIES = [
    ("delay", "delayed", "cancel"),      # verb -> past participle: expect "cancelled"
    ("good", "better", "bad"),           # comparative: expect "worse"
    ("flight", "pilot", "ship"),         # vehicle -> operator: expect "captain"
]
analogy_rows = []
for a, b, c in ANALOGIES:
    top = glove.most_similar(positive=[b, c], negative=[a], topn=3)
    analogy_rows.append({"analogy": f"{a} : {b} :: {c} : ?", "top-3 answers": ", ".join(f"{w} ({s:.2f})" for w, s in top)})
analogies = pd.DataFrame(analogy_rows)
analogies.to_csv(RESULTS / "d_glove_analogies.csv", index=False)
analogies.style.hide(axis="index")

# %% [markdown]
# ## D.5 Limitations of static embeddings
#
# **(a) One vector per word.** Airline names are also normal words (united, delta, virgin, spirit). GloVe has only one
# vector for each and it mostly comes from the non-airline meaning.

# %%
# Neighbours of airline names to show the one-vector-per-word problem
polysemy = pd.DataFrame({w: [n for n, _ in glove.most_similar(w, topn=8)] for w in ["united", "delta", "virgin", "spirit"]},
                        index=range(1, 9))
polysemy.to_csv(RESULTS / "d_glove_polysemy.csv")
polysemy

# %% [markdown]
# **(b) Opposite words get similar vectors.** good and bad appear in similar contexts so their vectors are close.
# And averaging can't handle "not". MiniLM separates them better.

# %%
# Cosine similarity of opposite words and opposite sentences, GloVe vs MiniLM
PAIRS = [("good", "bad"), ("best", "worst"), ("love", "hate")]
SENT_PAIRS = [("the flight was good", "the flight was not good"),
              ("the crew was great", "the crew was terrible"),
              ("my bag arrived", "my bag never arrived")]
word_sims = pd.DataFrame([{"word pair": f"{a} / {b}", "GloVe cosine": round(float(glove.similarity(a, b)), 3)} for a, b in PAIRS])


def cos(u, v):
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))


sent_sims = pd.DataFrame([{
    "sentence pair": f"“{a}” / “{b}”",
    "R3 GloVe average": round(cos(glove_mean(preprocess(a)), glove_mean(preprocess(b))), 3),
    "R4 MiniLM": round(cos(*encode([preprocess(a), preprocess(b)])), 3),
} for a, b in SENT_PAIRS])
word_sims.to_csv(RESULTS / "d_antonym_word_sims.csv", index=False)
sent_sims.to_csv(RESULTS / "d_sentence_pair_sims.csv", index=False)
display(word_sims.style.hide(axis="index"))
sent_sims.style.hide(axis="index")

# %% [markdown]
# ## D.6 Discussion
#
# **The three queries:**
# - *"my flight got cancelled and nobody helped me"*: R2 matches words, so "Deborah helped me" (a positive tweet) comes
#   4th just because of "helped". All 5 R4 results are cancellation complaints asking for help, which is the actual
#   situation in the query.
# - *"lost my bags again"*: both work well here (all 5 are Lost Luggage) because "lost" and "bags" are clear keywords.
# - *"crew was amazing, thank you"*: R2's top 5 are all just "Thank you." - it only matched "thank you" and ignored
#   crew/amazing. R4 gives 5 positive tweets praising the crew with different words (outstanding, fantastic, great).
# - My extra query *"my suitcase never showed up"*: R2 returns "the pilot never showed up" (same words, different
#   problem). R4 returns lost luggage tweets, one is "not my luggage" which has no word in common with the query.
#   The second extra query was harder, R4 found tweets about attendants but 2 of 3 were negative, so it catches the
#   topic more than the sentiment.
#
# **Why R4 works by meaning:** in TF-IDF two tweets are similar only if they share words, and suitcase / luggage / bags
# are completely separate columns. MiniLM was trained on a huge number of sentence pairs to put similar meanings close,
# so synonyms end up near each other. You can also see it in the scores: R4's top results are 0.6 - 0.78, R2's are only
# 0.2 - 0.37.
#
# **Label agreement@5 (1,565 test complaints):** R4 0.448, GloVe 0.323, TF-IDF 0.259, random 0.180. R4 is best for all
# 9 reasons, e.g. Lost Luggage 0.61 vs 0.24 and Cancelled Flight 0.48 vs 0.18.
#
# **GloVe neighbours** look good: canceled (0.96), delayed, delays, suitcase, baggage. The analogy
# delay : delayed :: cancel : ? gives "cancelled", which is correct. good : better :: bad : ? gives "worse" in 2nd
# place. flight : pilot :: ship : ? did not work (no "captain").
#
# **Limitations I saw:**
# 1. One vector per word: the neighbours of *united* are football clubs (manchester, liverpool, arsenal), *delta* gives
#    Greek letters, *spirit* gives religious words. So in our tweets the airline name has a vector with a different
#    meaning. MiniLM gives a different vector for "united" depending on the sentence.
# 2. Antonyms are close: good / bad have cosine 0.82. With averaged GloVe, "the flight was good" and "the flight was
#    not good" are 0.99 similar. MiniLM gives 0.85, still the same topic but more separated. This also explains why
#    GloVe was the weakest classifier.
# 3. Words not in GloVe get nothing (0.7% of test tokens, e.g. "fleek", "usairwaysfail").

# %% [markdown]
# ---
# # Recommendation
#
# My suggestion is to use the same `preprocess()` for everything but a different representation for each task.
#
# **For sentiment: TF-IDF (unigrams + bigrams) + logistic regression.** It had the best results in my tests (accuracy
# 0.801, macro-F1 0.762, negative recall 0.837). It trains in less than a second, runs on a normal CPU, and you can look
# at the weights to see why it decided something. MiniLM was about one macro-F1 point lower but handles neutral tweets,
# negations and new words better, so fine-tuning it on the airline's own tweets would be a good next step.
#
# **For finding similar complaints: MiniLM + cosine similarity.** Here meaning is more important than exact words. In
# the top 5, MiniLM found complaints with the same reason 45% of the time vs 26% for TF-IDF, and it also finds
# paraphrases (suitcase -> luggage). It is still cheap: a small 22M parameter model, around 0.5 ms per tweet on my
# laptop, and about 17 MB of vectors for all 11,521 tweets, searched in under a millisecond.
#
# I would not use averaged GloVe, it was the weakest in both tasks. And I would keep stop words, because removing them
# reduced macro-F1, especially for tweets with negation.

# %%
# Final record of the headline numbers used in the report
headline = {
    "rows_after_dedup": dedup_stats["rows_after_dedup"], "train": len(train_df), "test": len(test_df),
    "classification": results.drop(index="Majority class (always negative)")[["accuracy", "macro-F1"]].to_dict("index"),
    "label_agreement_at_5": agreement["label agreement@5"].drop("queries").to_dict(),
    "minilm_encode_seconds_all_tweets": round(build_time["R4 MiniLM"], 1),
}
save_json(headline, "headline")
headline
