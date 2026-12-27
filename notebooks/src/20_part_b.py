# %% [markdown]
# ---
# # Part B - Pre-processing and tokenization
#
# ## B.0 Something strange in the data
#
# While looking at the tweets I noticed that the words "cancel", "late" and "booking" never appear normally. It looks
# like the dataset replaced them with the reason names: "cancel" became "Cancelled Flight", "late" became "Late Flight"
# and "booking" became "Flight Booking Problems". So "cancelled" shows up as "Cancelled Flightled", "later" as
# "Late Flightr" and "rebooking" as "reFlight Booking Problems".
#
# If I leave it like this, I get many junk words (flightled, flightr), and the query "my flight got cancelled" in Part D
# would not match properly. Since the replacement can be reversed exactly, I fix it as the first cleaning step.

# %%
# Regex to find the replaced reason names and map them back to the original word
ARTIFACT_RX = re.compile(r"(cancelled flight|late flight|flight booking problems)", flags=re.IGNORECASE)
ORIGINAL = {"cancelled flight": "cancel", "late flight": "late", "flight booking problems": "booking"}


def repair_substitution(text: str) -> str:
    """Undo the dataset's substitution: 'Cancelled Flight' -> cancel, 'Late Flight' -> late,
    'Flight Booking Problems' -> booking (the substring that was replaced, so 'Cancelled Flightled' -> 'cancelled')."""
    return ARTIFACT_RX.sub(lambda m: ORIGINAL[m.group(1).lower()], text)


artifact_forms = Counter(m.lower() for t in df["text"]
                         for m in re.findall(r"\w*(?:Cancelled Flight|Late Flight|Flight Booking Problems)\w*", t, flags=re.I))
artifact = {
    "tweets_affected": int(df["text"].map(lambda t: bool(ARTIFACT_RX.search(t))).sum()),
    "tweets_with_cancel_late_booking_outside_the_artifact": int(df["text"].map(
        lambda t: bool(re.search(r"(?i)cancel(?!led flight)|late(?! flight)|booking(?! problems)", t))).sum()),
    "distinct_forms": len(artifact_forms),
}
save_json({**artifact, "top_forms": artifact_forms.most_common(15)}, "b_substitution_artifact")
print(artifact)
pd.DataFrame(
    [(form, n, repair_substitution(form)) for form, n in artifact_forms.most_common(10)],
    columns=["form in the file", "occurrences", "after repair"],
)

# %% [markdown]
# ## B.1 The preprocess() function
#
# I wrote it as a list of small steps so I can check each one separately. Order matters, for example emoticons like
# `:D` need to be handled before lowercasing and removing punctuation.
#
# | Step | What I do | Why |
# |---|---|---|
# | Fix substitution | "Cancelled Flight" -> cancel etc. | see B.0 |
# | HTML entities | `&amp;` -> `&` | about 5% of tweets have these |
# | Unicode | NFKC, curly quotes to normal quotes | so `don’t` and `don't` are the same |
# | URLs | replace with `<url>` | the link itself means nothing, but having a link can be a hint |
# | @mentions | replace with `<user>` | otherwise the model learns which airline (US Airways is mostly negative) instead of the actual text |
# | Emoticons | `:)` -> smile, `:(` -> sad, `<3` -> love | they carry sentiment and would be lost when removing punctuation |
# | Emojis | `emoji.demojize`, e.g. 😡 -> enraged face | keeps the meaning as normal words. I also cut long runs of the same emoji (one tweet had 32 🙏) |
# | Hashtags | remove #, split CamelCase: #UnitedFail -> united fail | hashtags often have the sentiment |
# | Lowercase | after the steps above | reduces vocabulary. We lose some ALL CAPS anger but it is ok |
# | Contractions | can't -> can not, dont -> do not | so "not" is a separate token and is not lost |
# | Slang | u -> you, thx -> thanks, ridic -> ridiculous | maps to normal words that embeddings know |
# | Elongation | sooooo -> soo, !!! -> ! | 3 or more repeats become 2 |
# | Numbers | -> `<number>` | flight numbers and times don't carry sentiment |
# | Punctuation | keep only ! and ? | they show emotion / questions |
# | Stop words (optional) | NLTK list but I keep not, no, never, but, very, too ... | removing "not" can flip the sentiment. Off by default, tested in Part C |
# | Lemmatization (optional) | spaCy | off by default, I only check how much it reduces the vocabulary |

# %%
import emoji
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import TweetTokenizer

for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

TWEET_TOK = TweetTokenizer(preserve_case=True, reduce_len=False)  # elongation is handled by our own step 11
NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])      # only the tagger + lemmatizer are needed

PLACEHOLDERS = {"<user>", "<url>", "<number>"}

# Words that negate, contrast or intensify: removing any of them can flip or weaken the sentiment
KEEP_WORDS = {"no", "not", "nor", "never", "none", "nothing", "nobody", "neither", "nowhere", "cannot",
              "but", "against", "very", "too", "most", "more", "only", "few", "off", "over", "again", "down", "up"}  # "up"/"down" keep "thumbs up" / "thumbs down"
STOPWORDS = {w for w in stopwords.words("english") if "'" not in w and w not in KEEP_WORDS}
# NLTK also lists apostrophe-less negation fragments ("don", "didn", "wasn"...). Step 9 has already turned these
# into "do not" etc., so dropping the fragments is safe; "not" itself is always kept.

EMOTICONS = {
    "smile": [":)", ":-)", ":]", "=)", ":o)", ":>"],
    "laugh": [":D", ":-D", "=D", "xD", "XD"],
    "wink": [";)", ";-)", ";D"],
    "sad": [":(", ":-(", ":[", "=(", ":<"],
    "cry": [":'(", ":'-("],
    "annoyed": [":/", ":-/", ":\\", ":|", ":-|"],
    "playful": [":P", ":p", ":-P", ":-p"],
    "surprised": [":O", ":-O", ":o"],
    "love": ["<3"],
}
EMOTICON_RX = re.compile(
    r"(?<!\S)(" + "|".join(re.escape(e) for es in EMOTICONS.values() for e in sorted(es, key=len, reverse=True)) + r")(?=\s|$|[.,!?])"
)
EMOTICON_WORD = {e: w for w, es in EMOTICONS.items() for e in es}

CONTRACTIONS = [
    (r"\bwon'?t\b", "will not"), (r"\bcan'?t\b", "can not"), (r"\bcannot\b", "can not"), (r"\bain'?t\b", "is not"),
    (r"\bshan'?t\b", "shall not"), (r"n't\b", " not"),
    (r"\b(do|does|did|is|was|were|are|has|have|had|could|would|should|must|need)nt\b", r"\1 not"),
    (r"\bim\b", "i am"), (r"\bive\b", "i have"), (r"\bidk\b", "i do not know"),
    (r"'re\b", " are"), (r"'m\b", " am"), (r"'ll\b", " will"), (r"'ve\b", " have"), (r"\b(i|you|he|she|we|they)'d\b", r"\1 would"),
    (r"\blet's\b", "let us"), (r"\b(it|that|what|there|here|he|she|who|where|how)'s\b", r"\1 is"),
]
CONTRACTION_RX = [(re.compile(p), r) for p, r in CONTRACTIONS]

SLANG = {
    "u": "you", "ur": "your", "r": "are", "y": "why", "pls": "please", "plz": "please", "thx": "thanks",
    "thnx": "thanks", "thanx": "thanks", "ty": "thank you", "luv": "love", "b4": "before", "2day": "today",
    "2morrow": "tomorrow", "2nite": "tonight", "tmrw": "tomorrow", "bc": "because", "cuz": "because",
    "ppl": "people", "hrs": "hours", "hr": "hour", "mins": "minutes", "min": "minutes", "msg": "message",
    "ridic": "ridiculous", "srsly": "seriously", "smh": "shaking my head", "omg": "oh my god",
    "gonna": "going to", "wanna": "want to", "gotta": "got to", "w/": "with", "w/o": "without",
    "recieve": "receive", "recieved": "received", "definately": "definitely", "thankyou": "thank you",
    "customerservice": "customer service", "asap": "as soon as possible", "dm": "direct message",
}
SLANG_RX = re.compile(r"(?<![\w<])(" + "|".join(re.escape(k) for k in sorted(SLANG, key=len, reverse=True)) + r")(?![\w>])")

URL_RX = re.compile(r"https?://\S+|www\.\S+")
MENTION_RX = re.compile(r"@\w+")
HASHTAG_RX = re.compile(r"#(\w+)")
CAMEL_RX = re.compile(r"[A-Z]{2,}(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|[A-Z]+|\d+")
EMOJI_RUN_RX = re.compile("([\U0001F300-\U0001FAFF\u2600-\u27BF])\\1{2,}")   # same emoji 3+ times in a row
SKIN_TONE_RX = re.compile("[\U0001F3FB-\U0001F3FF\uFE0F]")
ELONG_RX = re.compile(r"([a-z])\1{2,}")
REPEAT_PUNCT_RX = re.compile(r"([!?.])\1+")
NUMBER_RX = re.compile(r"\d+(?:[:/.,]\d+)*")
NON_TOKEN_RX = re.compile(r"[^a-z0-9<>!?\s]|<(?!(?:user|url|number)>)|(?<!<user)(?<!<url)(?<!<number)>")


def _split_hashtag(m):
    parts = CAMEL_RX.findall(m.group(1))
    return " " + " ".join(parts) + " " if parts else " "


# Each step is (name, function str -> str); steps 0-13 work on the string, 14-16 on the token list
STRING_STEPS = [
    ("repair_substitution", repair_substitution),
    ("html_entities", html.unescape),
    ("unicode_nfkc", lambda t: SKIN_TONE_RX.sub("", unicodedata.normalize("NFKC", t)
                                             .replace("\u2019", "'").replace("\u2018", "'")
                                             .replace("\u201c", '"').replace("\u201d", '"'))),
    ("urls", lambda t: URL_RX.sub(" <url> ", t)),
    ("mentions", lambda t: MENTION_RX.sub(" <user> ", t)),
    ("emoticons", lambda t: EMOTICON_RX.sub(lambda m: f" {EMOTICON_WORD[m.group(1)]} ", t)),
    ("emojis", lambda t: emoji.demojize(EMOJI_RUN_RX.sub(r"\1\1", t), delimiters=(" ", " ")).replace("_", " ")),
    ("hashtags", lambda t: HASHTAG_RX.sub(_split_hashtag, t)),
    ("lowercase", str.lower),
    ("contractions", lambda t: _apply_all(CONTRACTION_RX, t)),
    ("slang", lambda t: SLANG_RX.sub(lambda m: SLANG[m.group(1)], t)),
    ("elongation", lambda t: REPEAT_PUNCT_RX.sub(r"\1", ELONG_RX.sub(r"\1\1", t))),
    ("numbers", lambda t: NUMBER_RX.sub(" <number> ", t)),
    # drop possessive 's, then every character that is not a letter, digit, ! ? or part of a placeholder
    ("punctuation", lambda t: NON_TOKEN_RX.sub(" ", re.sub(r"'s\b", "", t))),
]


def _apply_all(rules, text):
    for rx, rep in rules:
        text = rx.sub(rep, text)
    return text


def lemmatize_tokens(tokens):
    """spaCy lemmas for a pre-tokenized tweet; placeholders and punctuation are left as they are."""
    doc = NLP(spacy.tokens.Doc(NLP.vocab, words=tokens))
    return [t.text if t.text in PLACEHOLDERS or not t.text.isalpha() else t.lemma_.lower() for t in doc]


def preprocess(text: str, remove_stopwords: bool = False, lemmatize: bool = False,
               emoji_mode: str = "words", return_tokens: bool = False):
    """Clean one noisy tweet.

    Args:
        text: the raw tweet.
        remove_stopwords: drop NLTK English stop words, keeping negations and intensifiers (KEEP_WORDS).
        lemmatize: replace each word by its spaCy lemma.
        emoji_mode: "words" converts emojis to their names, "remove" deletes them.
        return_tokens: return the token list instead of a space-joined string.
    Returns:
        The cleaned text as space-separated tokens (or the list of tokens).
    """
    for name, step in STRING_STEPS:
        if name == "emojis" and emoji_mode == "remove":
            text = emoji.replace_emoji(text, replace=" ")
            continue
        text = step(text)
    tokens = TWEET_TOK.tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if lemmatize and tokens:
        tokens = lemmatize_tokens(tokens)
    return tokens if return_tokens else " ".join(tokens)


def trace(text: str) -> pd.DataFrame:
    """Show the text after every step, to check and explain what each step does."""
    rows = [("raw", text)]
    for name, step in STRING_STEPS:
        new = step(text)
        if new != text:
            rows.append((name, re.sub(r"\s+", " ", new).strip()))
        text = new
    tokens = TWEET_TOK.tokenize(text)
    rows.append(("tokenize", str(tokens)))
    rows.append(("+ stop words removed", str([t for t in tokens if t not in STOPWORDS])))
    rows.append(("+ lemmatized", str(lemmatize_tokens([t for t in tokens if t not in STOPWORDS]))))
    return pd.DataFrame(rows, columns=["step (only steps that changed the text)", "output"])


print(len(STOPWORDS), "stop words used;", "kept on purpose:", sorted(KEEP_WORDS & set(stopwords.words("english"))))

# %% [markdown]
# ### Quick tests
# Some small asserts to make sure each noise type is handled.

# %%
CHECKS = [
    ("@united sooooo late!!!", "<user> soo late !"),
    ("Flight Cancelled Flightled again", "flight cancelled again"),
    ("I won't fly #UnitedFail http://t.co/x", "i will not fly united fail <url>"),
    ("thx u r the best :) 😍", "thanks you are the best smile smiling face with heart eyes"),
    ("dont   care, ur crew is ridic", "do not care your crew is ridiculous"),
    ("Fl 1234 at 6:30pm &amp; $99", "fl <number> at <number> pm <number>"),
    ("Don’t delay", "do not delay"),
    ("can I get reFlight Booking Problems &amp; a hotel?", "can i get rebooking a hotel ?"),
]
for raw_text, expected in CHECKS:
    got = preprocess(raw_text)
    assert got == expected, f"{raw_text!r} -> {got!r} (expected {expected!r})"
assert "not" in preprocess("this is not good", remove_stopwords=True).split(), "negation must survive stop-word removal"
assert preprocess("the bags were delayed", lemmatize=True) == "the bag be delay", preprocess("the bags were delayed", lemmatize=True)
print("all", len(CHECKS) + 2, "checks passed")

# %% [markdown]
# ### Example: one tweet step by step

# %%
trace_example = train_df.loc[train_df["text"].str.contains("Cancelled Flightled") & train_df["text"].str.contains("#"), "text"].iloc[0]
trace(trace_example)

# %% [markdown]
# ## B.2 Cleaning all tweets
#
# I keep three versions: default, without stop words (for the ablation in Part C) and lemmatized (only to compare
# vocabulary size).

# %%
# Clean train and test tweets: default, without stop words, and lemmatized
t0 = time.time()
for frame in (train_df, test_df):
    frame["clean"] = frame["text"].map(preprocess)
    frame["clean_nostop"] = frame["text"].map(lambda t: preprocess(t, remove_stopwords=True))
t_clean = time.time() - t0
t0 = time.time()
for frame in (train_df, test_df):
    frame["clean_lemma"] = frame["text"].map(lambda t: preprocess(t, lemmatize=True))
t_lemma = time.time() - t0
print(f"default + no-stop-word variants: {t_clean:.1f} s for {len(train_df) + len(test_df):,} tweets; lemmatized: {t_lemma:.1f} s")

empty = int((train_df["clean"].str.len() == 0).sum() + (test_df["clean"].str.len() == 0).sum())
print("tweets that became empty:", empty)

# %% [markdown]
# ### 10 raw tweets vs cleaned
# I picked them so that each noise type shows up at least once.

# %%
SHOWCASE = [  # (pattern to find a training tweet, what it demonstrates)
    (r"Cancelled Flightled", "substitution repair"),
    (r"Late Flightr", "substitution repair (later)"),
    (r"reFlight Booking", "substitution repair (rebooking)"),
    (r"(\w)\1{3,}", "elongation"),
    (r"[\U0001F600-\U0001F64F]", "emoji"),
    (r"(?<!\S)[:;]-?[()DP/](?=\s|$)", "emoticon"),
    (r"#[A-Z][a-z]+[A-Z]", "CamelCase hashtag"),
    (r"https?://", "URL"),
    (r"\b(?:ur|u|thx|pls|plz)\b", "slang"),
    (r"\b(?:can't|won't|didn't|don't)\b", "contraction / negation"),
]
used, rows = set(), []
for pattern, shows in SHOWCASE:
    hit = train_df["text"].map(lambda t, rx=re.compile(pattern): bool(rx.search(t)))
    pick = train_df[hit & ~train_df.index.isin(used)].iloc[0]
    used.add(pick.name)
    rows.append({"shows": shows, "raw tweet": pick["text"], "preprocess(text)": pick["clean"],
                 "stop words removed": pick["clean_nostop"]})
before_after = pd.DataFrame(rows)
before_after.to_csv(RESULTS / "b_before_after.csv", index=False)
with pd.option_context("display.max_colwidth", 140):
    display(before_after.style.set_properties(**{"text-align": "left", "white-space": "pre-wrap"}).hide(axis="index"))

# %% [markdown]
# ## B.3 Vocabulary after each step
# Number of distinct words in the training set.

# %%
# Count distinct words after each cleaning stage (training set only)
def vocab(texts, tok=str.split):
    c = Counter(t for s in texts for t in tok(s))
    return c

raw_vocab = vocab(train_df["text"].str.lower(), TWEET_TOK.tokenize)
stage_vocab = pd.DataFrame({
    "variant": ["raw (lower-cased)", "preprocess() default", "+ stop words removed", "+ lemmatized"],
    "vocabulary size": [len(raw_vocab), len(vocab(train_df["clean"])), len(vocab(train_df["clean_nostop"])),
                        len(vocab(train_df["clean_lemma"]))],
    "tokens per tweet": [round(np.mean([len(TWEET_TOK.tokenize(s)) for s in train_df["text"].str.lower()]), 1),
                         round(train_df["clean"].str.split().str.len().mean(), 1),
                         round(train_df["clean_nostop"].str.split().str.len().mean(), 1),
                         round(train_df["clean_lemma"].str.split().str.len().mean(), 1)],
    "words seen once": [sum(v == 1 for v in raw_vocab.values()), sum(v == 1 for v in vocab(train_df["clean"]).values()),
                        sum(v == 1 for v in vocab(train_df["clean_nostop"]).values()),
                        sum(v == 1 for v in vocab(train_df["clean_lemma"]).values())],
})
stage_vocab.to_csv(RESULTS / "b_vocab_by_stage.csv", index=False)
stage_vocab

# %% [markdown]
# ## B.4 Tokenizer comparison
#
# Three tokenizers on the cleaned training tweets:
# - **Word-level** (NLTK TweetTokenizer): vocabulary is just the words in our training data, so any new word in the test
#   set is unknown.
# - **WordPiece** (bert-base-uncased): fixed vocab of 30,522 pieces. Unknown words are broken into pieces with `##`.
# - **Byte-level BPE** (gpt2): fixed vocab of 50,257, works on bytes so it can encode anything. `Ġ` means a space before.
#
# For BERT and GPT-2 I report both the full vocab size and how many pieces actually appear in our tweets. Unknown words
# are counted on the test set.

# %%
# Load the three tokenizers and compute vocab size, tokens per tweet and unknown tokens
from transformers import AutoTokenizer

TOKENIZERS = {
    "Word-level (NLTK TweetTokenizer)": None,
    "WordPiece (bert-base-uncased)": AutoTokenizer.from_pretrained("bert-base-uncased"),
    "Byte-level BPE (gpt2)": AutoTokenizer.from_pretrained("gpt2"),
}
word_tok = TweetTokenizer(preserve_case=False)


def tokenize_all(name, texts):
    tok = TOKENIZERS[name]
    if tok is None:
        return [word_tok.tokenize(t) for t in texts]
    ids = tok(list(texts), add_special_tokens=False)["input_ids"]
    return [tok.convert_ids_to_tokens(x) for x in ids]


train_vocab_words = set(t for s in train_df["clean"] for t in word_tok.tokenize(s))
rows, tokenized_train = [], {}
for name, tok in TOKENIZERS.items():
    t0 = time.time()
    tr = tokenize_all(name, train_df["clean"])
    elapsed = time.time() - t0
    te = tokenize_all(name, test_df["clean"])
    tokenized_train[name] = tr
    lens = np.array([len(x) for x in tr])
    test_tokens = [t for x in te for t in x]
    if tok is None:
        unknown = [t for t in test_tokens if t not in train_vocab_words]
        tweets_unknown = np.mean([any(t not in train_vocab_words for t in x) for x in te])
    else:
        unknown = [t for t in test_tokens if t == tok.unk_token]
        tweets_unknown = np.mean([tok.unk_token in x for x in te]) if tok.unk_token else 0.0
    rows.append({
        "tokenizer": name,
        "full vocabulary": len(train_vocab_words) if tok is None else tok.vocab_size,
        "distinct tokens used on train": len(set(t for x in tr for t in x)),
        "avg tokens / tweet": round(lens.mean(), 2),
        "median": int(np.median(lens)), "max": int(lens.max()),
        "test tokens unknown (%)": round(100 * len(unknown) / len(test_tokens), 2),
        "test tweets with an unknown (%)": round(100 * tweets_unknown, 1),
        "ms per 1,000 tweets": round(1000 * elapsed / len(train_df) * 1000, 1),
    })
tok_compare = pd.DataFrame(rows).set_index("tokenizer")
tok_compare.to_csv(RESULTS / "b_tokenizer_comparison.csv")
tok_compare.T

# %% [markdown]
# Note: for word-level, "unknown" means the word was not in the training set. For WordPiece it is `[UNK]`, and GPT-2
# can't have unknowns.

# %% [markdown]
# ### Rare / misspelled words
# Five words: an elongated typo, a CamelCase hashtag, a domain word, a common misspelling and a long joined hashtag.

# %%
RARE = ["delayyyyed", "#UnitedFail", "rebooked", "recieve", "#neverflyvirginforbusiness"]
train_counts = Counter(t for s in train_df["clean"] for t in s.split())
rare_rows = []
for w in RARE:
    low = w.lower()
    word_tokens = word_tok.tokenize(low)
    rare_rows.append({
        "word": w,
        "preprocess() output": preprocess(w),
        "word-level tokens": " ".join(word_tokens),
        "seen in train (raw form)?": ", ".join(f"{t}: {train_counts.get(t, 0)}" for t in word_tokens),
        "seen in train (cleaned form)?": ", ".join(f"{t}: {train_counts.get(t, 0)}" for t in preprocess(w).split()),
        "WordPiece": " ".join(TOKENIZERS["WordPiece (bert-base-uncased)"].tokenize(low)),
        "Byte-level BPE": " ".join(TOKENIZERS["Byte-level BPE (gpt2)"].tokenize(low)),
    })
rare_words = pd.DataFrame(rare_rows)
rare_words.to_csv(RESULTS / "b_rare_words.csv", index=False)
rare_words.style.hide(axis="index")

# %% [markdown]
# ### How the subword tokenizers see my placeholders
# BERT and GPT-2 don't know `<user>` or `<url>` so they split them into 3 pieces. This is part of why they produce more
# tokens per tweet.

# %%
# How BERT and GPT-2 split my placeholders and an emoji word
pd.DataFrame({name: [" ".join(t.tokenize(x)) for x in ["<user>", "<url>", "<number>", "enraged face"]]
              for name, t in TOKENIZERS.items() if t is not None},
             index=["<user>", "<url>", "<number>", "enraged face"])

# %% [markdown]
# ## B.5 Which tokenizer handles unseen words best?
#
# **Vocabulary:** after cleaning the word-level vocabulary is 9,802 (it was 14,766 on raw text, so cleaning removes
# about a third). BERT and GPT-2 have big fixed vocabularies but on our tweets they use only about 8,300 - 8,600
# different pieces, because rare words are built from common pieces.
#
# **Tokens per tweet:** subword tokenizers give about 25% more tokens (23.7 vs 18.9). Partly because of the
# placeholders, partly because rare words get split. Tweets are short so it is not a problem.
#
# **Unseen words:** this is the main difference.
# - Word-level: 30.1% of test tweets have at least one word not seen in training. BoW and TF-IDF just ignore those
#   words. All my 5 rare words are unseen for it.
# - WordPiece: no `[UNK]` in the test set. It splits words into known pieces and the first piece usually keeps the
#   meaning, e.g. `delay ##y ##y ##yed`, `re ##book ##ed`.
# - Byte-level BPE: can never have an unknown token. Splits are sometimes nicer (`# united fail`) but sometimes weird
#   (`rec ieve`).
#
# So I think **byte-level BPE handles unseen words best** since it can never fail, with WordPiece very close. Both are
# much better than word-level. This is also why MiniLM (which uses WordPiece) can still understand "delayyyyed".
# For BoW / TF-IDF / GloVe we still need whole words, so for them the cleaning steps are what help with unseen words.
#
# Lemmatization reduces vocabulary by 17% and stop word removal cuts tokens per tweet from 18.9 to 11.7. I keep both
# off by default.

