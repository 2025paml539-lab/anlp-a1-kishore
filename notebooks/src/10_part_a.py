# %% [markdown]
# ---
# # Part A – Problem formulation and EDA (M1)
#
# ## A.1 The business need as NLP tasks
#
# The customer experience team needs two things from each incoming tweet: *how does the customer feel* and *have we
# seen this complaint before*. These map to two standard NLP tasks.
#
# | | Task 1: Sentiment detection | Task 2: Finding similar complaints |
# |---|---|---|
# | **Task type** | Supervised **multi-class text classification** (3 classes, one label per tweet) | **Semantic search** (information retrieval / nearest-neighbour search over text embeddings) |
# | **Input** | One raw tweet (string, ≤ 186 characters in this data) | One new complaint (free text) and the collection of past (training) tweets |
# | **Output** | One label from {negative, neutral, positive} | The *k* = 5 most similar past tweets, ranked by cosine similarity, with their scores |
# | **Learning** | Representation + logistic regression trained on labelled tweets | No training: embed the collection once, embed the query, rank by cosine similarity |
# | **Business use** | Route negative tweets to agents first; track sentiment per airline | Show agents earlier, similar cases so they can reuse the resolution |
#
# Pre-processing and tokenization (Part B) and text representation (Part C) are shared by both tasks.

# %% [markdown]
# ## A.2 Evaluation metrics
#
# **Task 1 – classification.** The classes are imbalanced (about 63 % negative, see A.3), so accuracy alone is
# misleading: a model that always predicts *negative* already scores about 63 % accuracy while being useless for
# finding positive or neutral tweets (computed below).
#
# | Metric | Role | Why |
# |---|---|---|
# | **Macro-F1** | **Primary** | Mean of the per-class F1 scores, each class weighted equally. Penalises a model that ignores the small positive and neutral classes |
# | Accuracy | Secondary | Easy to explain to the business; reported because the brief asks for it, always next to macro-F1 |
# | Per-class precision, recall, F1 | Diagnostic | Shows *which* class fails. For this team, recall on *negative* matters most (a missed complaint is a lost customer) |
# | Confusion matrix | Diagnostic | Shows which classes are confused; neutral ↔ negative is expected to be the hardest pair |
#
# All classification metrics are computed on a held-out, **stratified** test set (same class proportions as the full
# data), and the classifier uses `class_weight="balanced"` so the loss is not dominated by the negative class.
#
# **Task 2 – semantic search.** There are no human relevance judgements for this data, so two kinds of evidence are used:
#
# | Metric | How |
# |---|---|
# | **Qualitative relevance** of the top-5 results | For the three queries in the brief, read the results and judge whether they describe the same problem |
# | **Label agreement@5** (proxy precision@5) | For each negative test tweet with a known `negativereason`, retrieve the top-5 training tweets and measure the share with the *same* `negativereason`. Higher means the search groups complaints by their actual cause |
# | Query latency | Time to embed a query and rank the collection; matters for a live agent tool |

# %% [markdown]
# ## A.3 Exploratory data analysis
#
# ### Duplicates
# Retweets and repeated tweets produce rows with identical text. If a tweet appears in both the training and the test
# set, test scores are inflated (the model has already seen the answer), so duplicates are removed **before** the split.
# Where copies of the same text carry *different* labels, the label is unreliable, so those texts are dropped entirely.

# %%
df = raw[COLS].copy()

dup_mask = df.duplicated("text", keep=False)
labels_per_text = df[dup_mask].groupby("text")["airline_sentiment"].nunique()
conflicting = set(labels_per_text[labels_per_text > 1].index)

dedup_stats = {
    "raw_rows": int(len(df)),
    "duplicate_tweet_id_rows": int(df.duplicated("tweet_id").sum()),
    "duplicate_text_rows": int(df.duplicated("text").sum()),
    "duplicate_text_groups": int(len(labels_per_text)),
    "groups_with_conflicting_labels": int(len(conflicting)),
}

df = df[~df["text"].isin(conflicting)]           # drop texts whose copies disagree on the label
df = df.drop_duplicates("text", keep="first")    # keep one copy of every other repeated text
df = df.reset_index(drop=True)
dedup_stats["rows_after_dedup"] = int(len(df))
save_json(dedup_stats, "a_dedup")
pd.Series(dedup_stats, name="count").to_frame()

# %% [markdown]
# ### Class distribution

# %%
LABELS = ["negative", "neutral", "positive"]          # fixed order used in every table and confusion matrix
PALETTE = {"negative": "#d9534f", "neutral": "#9e9e9e", "positive": "#5cb85c"}

class_counts = pd.DataFrame({
    "raw_count": raw["airline_sentiment"].value_counts().reindex(LABELS),
    "clean_count": df["airline_sentiment"].value_counts().reindex(LABELS),
})
class_counts["clean_share_%"] = (100 * class_counts["clean_count"] / class_counts["clean_count"].sum()).round(1)
class_counts.to_csv(RESULTS / "a_class_distribution.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(LABELS, class_counts["clean_count"], color=[PALETTE[l] for l in LABELS])
for i, (n, s) in enumerate(zip(class_counts["clean_count"], class_counts["clean_share_%"])):
    axes[0].text(i, n, f"{n:,}\n({s} %)", ha="center", va="bottom")
axes[0].set_title("Sentiment classes (after de-duplication)")
axes[0].set_ylabel("tweets")
axes[0].set_ylim(0, class_counts["clean_count"].max() * 1.2)

by_airline = pd.crosstab(df["airline"], df["airline_sentiment"], normalize="index")[LABELS] * 100
by_airline = by_airline.sort_values("negative")
by_airline.plot(kind="barh", stacked=True, ax=axes[1], color=[PALETTE[l] for l in LABELS], legend=False)
axes[1].set_title("Sentiment share by airline (%)")
axes[1].set_xlabel("% of the airline's tweets")
axes[1].legend(LABELS, loc="lower left", bbox_to_anchor=(0, -0.35), ncol=3)
plt.tight_layout()
save_fig(fig, "a_class_distribution")
plt.show()
class_counts

# %%
# Why accuracy alone misleads: score a "model" that always answers "negative"
from sklearn.metrics import accuracy_score, f1_score

y_all = df["airline_sentiment"]
always_negative = ["negative"] * len(y_all)
majority = {
    "accuracy": round(accuracy_score(y_all, always_negative), 3),
    "macro_f1": round(f1_score(y_all, always_negative, average="macro", labels=LABELS, zero_division=0), 3),
}
save_json(majority, "a_majority_baseline")
print(f"Always-'negative' baseline: accuracy {majority['accuracy']:.3f}, macro-F1 {majority['macro_f1']:.3f}")

# %% [markdown]
# ### Tweet length

# %%
df["n_chars"] = df["text"].str.len()
df["n_words"] = df["text"].str.split().str.len()

length_stats = df.groupby("airline_sentiment")[["n_words", "n_chars"]].agg(["mean", "median", "max"]).round(1).reindex(LABELS)
length_stats.loc["all"] = df[["n_words", "n_chars"]].agg(["mean", "median", "max"]).round(1).T.stack().values
length_stats.to_csv(RESULTS / "a_length_stats.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for lab in LABELS:
    sns.kdeplot(df.loc[df["airline_sentiment"] == lab, "n_words"], ax=axes[0], label=lab, color=PALETTE[lab], fill=True, alpha=0.2)
axes[0].set_title("Words per tweet, by class")
axes[0].set_xlabel("whitespace-separated words")
axes[0].legend()

reasons = df["negativereason"].value_counts()
axes[1].barh(reasons.index[::-1], reasons.values[::-1], color="#d9534f")
axes[1].set_title("negativereason (negative tweets only)")
axes[1].set_xlabel("tweets")
plt.tight_layout()
save_fig(fig, "a_length_and_reasons")
plt.show()
length_stats

# %% [markdown]
# Negative tweets are longer (median 21 words against 14 for neutral and positive): customers explain what went wrong,
# while thanks and questions are short. Length alone is therefore a weak sentiment signal that every representation
# will pick up. Every tweet is short (at most 36 words, 186 characters), so the 256-token input limit of MiniLM in
# Part C never truncates a tweet. Among negative tweets, *Customer Service Issue* and *Late Flight* dominate, and
# 1,176 are *Can't Tell*, which matters for the search evaluation in Part D.

# %% [markdown]
# ### How noisy is the text?
# Share of tweets containing each kind of noise the pre-processing in Part B must handle.

# %%
NOISE_PATTERNS = {
    "@mention":            r"@\w+",
    "URL":                 r"https?://\S+",
    "#hashtag":            r"#\w+",
    "emoji":               r"[\U0001F300-\U0001FAFF\u2600-\u27BF]",
    "emoticon :) :( :/":   r"(?<!http)(?<!https)[:;=]-?[()DPp/\\|]",   # lookbehind skips the "://" inside URLs
    "elongated (aaa)":     r"(\w)\1{2,}",                              # same character 3+ times
    "HTML entity (&amp;)": r"&(?:amp|gt|lt|quot);",
    "slang (u, ur, pls, thx, 2)": r"\b(?:u|ur|pls|plz|thx|omg|wtf|lol|2)\b",
    "ALL-CAPS word":       r"\b[A-Z]{4,}\b",
}
noise = pd.DataFrame({
    "tweets": {k: int(df["text"].map(lambda t, rx=re.compile(p): bool(rx.search(t))).sum())
               for k, p in NOISE_PATTERNS.items()},
})
noise["share_%"] = (100 * noise["tweets"] / len(df)).round(1)
noise.to_csv(RESULTS / "a_noise_profile.csv")
noise

# %% [markdown]
# ### Five examples of noisy text to handle

# %%
EXAMPLES = [
    ("heyyyy guyyyys",       "elongated words, emoticon `:/`"),
    ("you guys gave my seat away", "emoji `😡`, ellipsis, run-on text"),
    ("#fabulous #Seductive", "hashtags carrying sentiment, URL, slang `U`"),
    ("2 ur vegan",           "number-as-word `2`, slang `ur`, hashtag `#fail`"),
    ("plz help me win my bid", "HTML entity `&gt;`, slang `plz`, several emojis, repeated `!!!`"),
]
noisy_examples = pd.DataFrame(
    [{"tweet": df.loc[df["text"].str.contains(key, regex=False), "text"].iloc[0],
      "label": df.loc[df["text"].str.contains(key, regex=False), "airline_sentiment"].iloc[0],
      "noise to handle": why} for key, why in EXAMPLES]
)
noisy_examples.to_csv(RESULTS / "a_noisy_examples.csv", index=False)
noisy_examples

# %% [markdown]
# ## A.4 Train / test split
#
# One stratified 80 / 20 split, made once and reused by **every** experiment in Parts B–D, so that differences in the
# results come only from the pre-processing, tokenizer or representation being compared. The search collection in
# Part D is the training set; test tweets are only used as queries.

# %%
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(df, test_size=0.20, stratify=df["airline_sentiment"], random_state=SEED)
train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)

split_table = pd.DataFrame({
    "train": train_df["airline_sentiment"].value_counts().reindex(LABELS),
    "test": test_df["airline_sentiment"].value_counts().reindex(LABELS),
})
split_table.loc["total"] = split_table.sum()
split_table.to_csv(RESULTS / "a_split.csv")
assert not set(train_df["text"]) & set(test_df["text"]), "train and test share a tweet"
split_table
