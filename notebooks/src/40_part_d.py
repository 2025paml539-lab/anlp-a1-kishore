# %% [markdown]
# ---
# # Part D – Semantic similarity and search (M3)
#
# ## D.1 A search function over the training tweets
#
# The collection is the 11,521 training tweets, encoded once. A new complaint is cleaned with the same `preprocess()`,
# encoded with the same fitted representation, and compared with every tweet by **cosine similarity**. Both R2 and R4
# vectors are L2-normalised (TF-IDF by default, MiniLM by `normalize_embeddings=True`), so cosine similarity is a
# single matrix–vector product.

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
# ## D.2 The three queries: R2 against R4
# `shared words` lists the query's content words (stop words removed) that also appear in the result. A result with
# no shared word was found by meaning only.

# %%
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
# ### Two extra paraphrase queries
# The brief's queries share obvious keywords with many tweets (*cancelled*, *bags*, *thank you*), so both methods find
# matching tweets. These two queries avoid the usual words on purpose, to test retrieval by meaning alone.

# %%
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
# ## D.3 Quantitative check: does the search group complaints by their cause?
#
# For every negative **test** tweet whose `negativereason` is known (not *Can't Tell*), retrieve the top 5 training
# tweets and measure the share of them with the **same** `negativereason` (label agreement@5, a proxy for precision@5).
# A random pick would agree as often as the reason's share among negative training tweets (shown as the baseline).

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
# ## D.4 GloVe (R3): nearest neighbours and an analogy

# %%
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
# ## D.5 Limitations of static embeddings, observed
#
# **(a) One vector per word, whatever the meaning.** Airline names are ordinary English words. GloVe has one vector
# for *united*, *delta*, *virgin* and *spirit*, learnt mostly from their non-airline uses.

# %%
polysemy = pd.DataFrame({w: [n for n, _ in glove.most_similar(w, topn=8)] for w in ["united", "delta", "virgin", "spirit"]},
                        index=range(1, 9))
polysemy.to_csv(RESULTS / "d_glove_polysemy.csv")
polysemy

# %% [markdown]
# **(b) Opposite sentiment, near-identical vectors.** Words that appear in the same contexts get similar vectors even
# when they mean the opposite, and averaging cannot see negation. The contextual model separates them much better.

# %%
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
# ## D.6 Analysis of Part D
#
# **R2 against R4 on the three queries (D.2).**
#
# * *"my flight got cancelled and nobody helped me"* – R2 ranks by overlapping words, so a short tweet that shares only
#   *helped* ("Deborah helped me💁", **positive**) comes 4th, and only 3 of 5 results are negative. All 5 R4 results are
#   negative cancellation complaints asking for help (*"can't speak to anyone. Help!"*, *"can you guys help?"*), which
#   is the *situation* in the query, not just its words.
# * *"lost my bags again"* – both methods do well (5/5 Lost Luggage), because the key words *lost* and *bags* are
#   distinctive. R2 even returns *"you guys lost my luggage"* through the single word *lost*.
# * *"crew was amazing, thank you"* – R2's top 5 are all the identical two-word tweet *"Thank you."* (cosine 0.319
#   each, one of them labelled neutral): *thank you* dominates the TF-IDF vector and *crew* / *amazing* are not matched
#   at all. R4 returns 5 positive tweets **praising a crew**, using different words: *outstanding*, *fantastic*,
#   *great*, *rocked*.
# * **Paraphrases (D.2 extra).** For *"my suitcase never showed up"* R2 returns *"the pilot never showed up"* – same
#   words, different problem. R4 returns three Lost Luggage tweets, including *"not my luggage"*, which shares **no**
#   content word with the query. The second paraphrase is harder for both: R4 finds tweets about attendants, but two of
#   three are negative; a sentence encoder captures the *topic* (attendants) more strongly than the *sentiment*.
#
# **Why R4 retrieves by meaning.** TF-IDF similarity is non-zero only when two tweets share a word (or bigram), and
# synonyms such as *suitcase / luggage / bags* or *amazing / outstanding / fantastic* are orthogonal dimensions. MiniLM
# maps every tweet into one dense 384-d space; it was trained with a contrastive objective on ~1 billion sentence pairs
# (question–answer, paraphrase, title–body) to put sentences that *mean* the same thing close together, and
# self-attention lets each word's contribution depend on its context. Cosine scores show the difference in scale too:
# R4's top results sit at 0.6–0.78, R2's at 0.2–0.37, because most of each sparse vector does not overlap.
#
# **Measured over 1,565 negative test complaints (D.3).** The share of the top 5 neighbours that have the *same*
# complaint reason is **0.448 for R4**, 0.323 for R3 GloVe and 0.259 for R2 TF-IDF, against 0.180 for a random pick.
# R4 is best for every one of the 9 reasons, with the largest gains on *Lost Luggage* (0.61 vs 0.24),
# *Late Flight* (0.55 vs 0.28) and *Cancelled Flight* (0.48 vs 0.18). Ranking 11,521 tweets takes under 1 ms per
# query for all methods; MiniLM adds the time to encode the query (a few ms on this laptop).
#
# **GloVe neighbours and analogies (D.4).** Neighbours are sensible and show what static embeddings do well: spelling
# variants (*canceled* 0.96), inflections (*delayed*, *delays*) and related objects (*suitcase*, *carry-on*,
# *baggage*). The analogy *delay : delayed :: cancel : ?* is solved correctly (*cancelled*, 0.77) and
# *good : better :: bad : ?* gives *worse* as 2nd (after *either*). *flight : pilot :: ship : ?* fails (*ships*,
# *fictional*, *titanic* instead of *captain*): analogies work for frequent grammatical relations, less so for
# semantic roles.
#
# **Limitations of static embeddings observed (D.5).**
#
# 1. **One vector for a word with several meanings.** *united*'s neighbours are football clubs (*manchester,
#    liverpool, arsenal …*), *delta*'s are Greek letters, *virgin*'s relate to people and *spirit*'s to religion. On
#    Twitter these words are mostly *not* airlines, so in our tweets the airline name contributes a vector that means
#    something else. GloVe cannot tell *United lost my bag* from *Manchester United won*; MiniLM computes a different
#    vector for *united* in each context.
# 2. **Antonyms are neighbours.** *good / bad* have cosine 0.82: words used in the same contexts get similar vectors
#    regardless of polarity. Averaged GloVe rates *"the flight was good"* and *"the flight was **not** good"* as 0.99
#    similar – the average barely moves when one word is added, and *not* has no way to flip *good*. MiniLM gives 0.85
#    (and 0.79 against 0.97 for *great / terrible*): still similar (same topic), but clearly separated. This is why R3
#    is the weakest classifier in Part C and why R4 has the highest neutral F1.
# 3. **Fixed vocabulary.** Words absent from GloVe get no vector (0.7 % of test tokens: *fleek*, *usairwaysfail*,
#    *aadvantage*). Run-together hashtags are lost unless pre-processing splits them.

# %% [markdown]
# ---
# # Recommendation to the airline team
#
# Deploy one shared `preprocess()` step and **a different representation for each task**.
#
# **Sentiment routing: TF-IDF (unigrams + bigrams) with balanced logistic regression.** It was the most accurate
# option (accuracy 0.801, macro-F1 0.762, negative recall 0.837). It trains in under a second, runs on a plain CPU and
# its weights can be audited (*the worst*, *on hold*). MiniLM scored one macro-F1 point lower but handles neutral,
# negated and unseen phrasing better; fine-tuning it on the team's own labelled tweets is the natural next step.
#
# **Similar-complaint search: MiniLM sentence embeddings with cosine similarity.** Here meaning matters more than
# keywords. In the top five results MiniLM found complaints with the same cause 45 % of the time, against 26 % for
# TF-IDF, and it retrieves paraphrases (*suitcase* → *luggage*). The cost is small: a 22 M-parameter model encoding a
# tweet in about 0.5 ms on a laptop GPU, and 17 MB of vectors for 11,521 tweets, searched in under a millisecond.
#
# Averaged GloVe is not recommended: it was the weakest on both tasks. Keep stop words, because removing them lowered
# macro-F1, most on negated tweets.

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
