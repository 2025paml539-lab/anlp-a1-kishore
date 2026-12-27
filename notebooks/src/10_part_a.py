# %% [markdown]
# ---
# # Part A - Problem formulation and EDA
#
# ## A.1 What are the NLP tasks here?
#
# The airline team basically wants two things: know if a tweet is positive / neutral / negative, and find old tweets
# that are similar to a new complaint.
#
# | | Sentiment detection | Similar complaints |
# |---|---|---|
# | Task type | Multi-class text classification (3 classes) | Semantic search (find nearest tweets by similarity) |
# | Input | one tweet | a new complaint + all old (training) tweets |
# | Output | negative / neutral / positive | top 5 most similar old tweets with cosine score |
#
# Both tasks need the same cleaning (Part B) and the same kind of vectors (Part C).

# %% [markdown]
# ## A.2 Metrics
#
# **For classification** I use macro-F1 as the main metric and accuracy next to it. The data is imbalanced (around 63%
# negative), so a model that always says "negative" already gets about 63% accuracy, which looks good but is useless.
# Macro-F1 gives the same weight to each class so it catches this. I also check per-class F1 and the confusion matrix,
# mainly to see if neutral gets mixed up with negative. Recall on negative is important for the airline because a missed
# complaint is the costly mistake.
#
# **For search** there are no relevance labels, so I do two things:
# - read the top 5 results for the three queries given in the brief,
# - a simple check using `negativereason`: for each negative test tweet I look at the top 5 results and count how many
#   have the same reason (I call it label agreement@5). It is not perfect but gives a number to compare.

# %% [markdown]
# ## A.3 EDA
#
# ### Duplicates
# Some tweets are repeated (retweets etc). If the same tweet is in train and test, the test score becomes too optimistic,
# so I remove duplicates before splitting. A few duplicates had different labels for the same text, I dropped those
# completely since I can't trust the label.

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
# Negative tweets are longer (median 21 words vs 14 for the others), people explain what went wrong. All tweets are
# short (max 36 words) so MiniLM's 256 token limit is never a problem. Most negative reasons are Customer Service Issue
# and Late Flight, and 1,176 are "Can't Tell".

# %% [markdown]
# ### How noisy is the text?
# Percentage of tweets that have each type of noise.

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
# ### Five noisy examples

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
# I make one stratified 80/20 split (seed 42) and use it for everything after this, so the comparisons are fair. For the
# search in Part D the training tweets are the "old tweets" and test tweets are used as queries.

# %%
# Stratified 80/20 split, same split used for all experiments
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
