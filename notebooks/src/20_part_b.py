# %% [markdown]
# ---
# # Part B – Pre-processing and tokenization (M2)
#
# ## B.0 A data problem found before cleaning: reason names pasted into the tweet text
#
# While exploring the text, the words *cancel*, *late* and *booking* never appear on their own. In the released file
# every occurrence of the substring **cancel** was replaced by **"Cancelled Flight"**, every **late** by
# **"Late Flight"** and every **booking** by **"Flight Booking Problems"** (three of the `negativereason` category
# names). So *cancelled* became *"Cancelled Flightled"*, *later* became *"Late Flightr"*, *related* became
# *"reLate Flightd"* and *rebooking* became *"reFlight Booking Problems"*. The other reason names (*Lost Luggage*,
# *Customer Service Issue* ...) occur only a handful of times, as normal phrases, so they were not substituted.
# Left alone, this would:
#
# * create hundreds of nonsense tokens (`flightled`, `flightr`, `flightd`) that no tokenizer or embedding knows;
# * make the Part D query *"my flight got cancelled"* match nothing, and give GloVe no vector for the real word;
# * add the word *flight* to tweets that never said it.
#
# The substitution is exactly reversible (replace the phrase by the original substring), so the first step of
# `preprocess()` undoes it. The counts below are computed on the full de-duplicated data.

# %%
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
# ## B.1 The `preprocess(text)` function
#
# The pipeline is a list of small, named steps so that each one can be justified, inspected on its own (`trace()`
# below) and switched on or off. Order matters: placeholders and emoticons must be handled **before** lower-casing and
# punctuation removal (`:D` and `#UnitedFail` need their case and symbols), and contractions must be expanded
# **before** stop-word removal so that *can't* survives as *can not*.
#
# | # | Step | Choice | Justification |
# |---|---|---|---|
# | 0 | Repair substitution | `Cancelled Flight` → `cancel`, `Late Flight` → `late`, `Flight Booking Problems` → `booking` | See B.0. Restores real words |
# | 1 | HTML entities | `&amp;` → `&`, `&gt;` → `>` | 5 % of tweets contain them; otherwise `amp` becomes a frequent fake word |
# | 2 | Unicode normalisation | NFKC, curly quotes → straight quotes, skin-tone modifiers dropped | `don’t` and `don't` must be the same token; full-width and ligature characters map to plain letters |
# | 3 | URLs | replace with placeholder `<url>` | The link target is meaningless, but *that* a link is present is a signal (news, neutral info). GloVe Twitter has a vector for `<url>` |
# | 4 | @mentions | replace with `<user>` | Every tweet starts with an airline handle. Keeping it would let the classifier learn *which airline* (US Airways is 78 % negative) instead of *what was said*, and would not generalise to new handles |
# | 5 | Emoticons | `:)` → `smile`, `:(` → `sad`, `:/` → `annoyed`, `<3` → `love` … | Strong sentiment cues that punctuation removal would destroy |
# | 6 | Emojis | `emoji.demojize`: 😡 → `enraged face`, 👍 → `thumbs up`; a run of the same emoji is cut to 2 first | Converting keeps their sentiment as ordinary words that every representation can use (removing would lose it). Without the cut, one tweet with 32 × 🙏 became 91 tokens |
# | 7 | Hashtags | drop `#`, split CamelCase: `#UnitedFail` → `united fail` | Hashtags often carry the sentiment (`#fail`, `#love`); splitting turns one rare token into known words |
# | 8 | Lower-casing | after 5–7 | Case adds little for sentiment here and doubles the vocabulary (`Thanks` / `thanks`). ALL-CAPS anger is partly lost; accepted trade-off |
# | 9 | Contractions | `can't` → `can not`, `n't` → ` not`, `i'm` → `i am`, also `dont`, `cant`, `im` | Makes negation an explicit `not` token that survives tokenization and stop-word removal |
# | 10 | Slang | `u` → `you`, `ur` → `your`, `pls` → `please`, `thx` → `thanks`, `ridic` → `ridiculous` … | Maps informal spellings onto the words the embeddings were trained on |
# | 11 | Elongation | 3+ repeats → 2: `sooooo` → `soo`, `!!!` → `!` | Collapses unbounded variants into one form while keeping a trace of emphasis (`soo` ≠ `so`) and real double letters (`good`) |
# | 12 | Numbers | → `<number>` | Flight numbers, times and prices are unique IDs with no sentiment; replacing them removes thousands of one-off tokens |
# | 13 | Punctuation | keep `!` and `?`, drop the rest | `!` and `?` mark emotion and questions (questions are often neutral) |
# | 14 | Tokenize | NLTK `TweetTokenizer` | Built for tweets: keeps `<user>`, `<url>`, `<3` and emoticons as single tokens |
# | 15 | Stop words *(optional, off by default)* | NLTK English list **minus negations and intensifiers** | `not`, `no`, `nor`, `never`, `but`, `very`, `too` … change or strengthen sentiment and are kept. Off by default because TF-IDF bigrams (`not good`) and MiniLM need function words; tested in the Part C ablation |
# | 16 | Lemmatization *(optional, off by default)* | spaCy `en_core_web_sm` | Merges `delays`/`delayed` → `delay`. Off by default: it removes tense (`was helpful` vs `is helpful`) and MiniLM works best on natural text; its effect on vocabulary is measured below |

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
# ### Unit checks
# Each noise type from the brief, checked with an `assert` so a regression would stop the notebook.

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
# ### Step-by-step trace of one tweet

# %%
trace_example = train_df.loc[train_df["text"].str.contains("Cancelled Flightled") & train_df["text"].str.contains("#"), "text"].iloc[0]
trace(trace_example)

# %% [markdown]
# ## B.2 Clean the whole dataset
#
# Three variants are kept: the **default** (used everywhere unless stated), **without stop words** (for the Part C
# ablation) and **lemmatized** (to measure the effect on vocabulary). Everything after this point uses only the
# training set to learn anything, the test set only to evaluate.

# %%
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
# ### Ten raw tweets next to their cleaned versions
# Chosen so that every noise type in the brief appears at least once.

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
# ## B.3 Effect of each cleaning stage on the vocabulary
# Word-level vocabulary (distinct `TweetTokenizer` tokens) on the **training set**. Raw text is only lower-cased.

# %%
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
# Three tokenizers on the cleaned training set (`clean`):
#
# * **Word-level** – NLTK `TweetTokenizer`. Its vocabulary is whatever distinct words the training set contains, so any
#   word not seen in training is *out of vocabulary* (OOV) at test time.
# * **WordPiece** – `bert-base-uncased`, fixed vocabulary of 30,522 pieces learned on Wikipedia and books.
#   Unknown words are split into known pieces marked `##`; a character it has never seen becomes `[UNK]`.
# * **Byte-level BPE** – `gpt2`, fixed vocabulary of 50,257 merges learned on web text, operating on **bytes**, so every
#   possible string can be encoded and there is no unknown token at all. `Ġ` marks a preceding space.
#
# For the subword tokenizers two vocabulary figures are reported: the tokenizer's full vocabulary and how many distinct
# pieces it actually uses on our training set. Unseen-word handling is measured on the **test set**.

# %%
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
# For the word-level tokenizer "unknown" means *not seen in the training set* (the vectorizers in Part C would drop
# it). For WordPiece it is the `[UNK]` token; for byte-level BPE it is zero by construction.

# %% [markdown]
# ### Rare and misspelled words
# Five words that occur in (or are typical of) the data: an elongated misspelling, a CamelCase hashtag, a correct but
# domain-specific word, a common misspelling and a run-together hashtag. Each is shown as the tokenizers see it
# (lower-cased, as in the cleaned set), with its training-set frequency for the word-level tokenizer.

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
# ### Placeholders and emoji words under the subword tokenizers
# The placeholders were chosen for the word-level pipeline and GloVe Twitter (which has vectors for `<user>`, `<url>`,
# `<number>`). Subword tokenizers do not know them and split them into pieces, which adds about two tokens per mention.

# %%
pd.DataFrame({name: [" ".join(t.tokenize(x)) for x in ["<user>", "<url>", "<number>", "enraged face"]]
              for name, t in TOKENIZERS.items() if t is not None},
             index=["<user>", "<url>", "<number>", "enraged face"])

# %% [markdown]
# ## B.5 Which tokenizer handles unseen words best, and why
#
# **Vocabulary size.** The word-level vocabulary is built from the training data: 9,802 distinct tokens after
# cleaning (14,766 on the raw text, so `preprocess()` alone removes a third of the vocabulary, mostly one-off handles,
# URLs, numbers and elongations). The subword tokenizers have fixed vocabularies of 30,522 (WordPiece) and 50,257
# (byte-level BPE) learned on general text, but use only about 8,300–8,600 distinct pieces on our tweets, *fewer*
# than the word-level vocabulary, because rare words are composed from shared pieces instead of getting an entry each.
#
# **Tokens per tweet.** Subwords cost about 25 % more tokens per tweet (23.7 against 18.9). Part of that is the
# placeholders: `<user>` becomes `< user >` (3 pieces) because neither subword vocabulary knows it. The rest is rare
# words being split. For a Transformer this means longer inputs, but tweets are short enough (max 58 pieces) that it
# does not matter here.
#
# **Unseen words.** This is the decisive difference.
#
# * **Word-level**: 2.27 % of test tokens, and **30.1 % of test tweets**, contain at least one word never seen in
#   training. BoW and TF-IDF in Part C silently drop such words. Misspellings, elongations and run-together hashtags
#   (`delayyyyed`, `#unitedfail`, `recieve`, `#neverflyvirginforbusiness`) are all unseen: each would be a new,
#   unrelated vocabulary entry or lost.
# * **WordPiece**: no `[UNK]` at all on the test set. Unknown words are split into known pieces, and the first piece is
#   usually the meaningful stem: `delay ##y ##y ##yed`, `re ##book ##ed`, `# never ##fly ##vir ##gin ...`. It falls
#   back to `[UNK]` only for characters outside its vocabulary (rare symbols or emojis it has not seen), which our
#   emoji-to-words step removes.
# * **Byte-level BPE**: unknown tokens are impossible because any byte sequence can be encoded. Its splits follow
#   frequent English chunks and are often cleaner (`# united fail`, `# never fly v irgin for business`), but it also
#   produces odd pieces (`rec ieve`, `en raged`) and spaces are part of tokens (`Ġface`), so the same word has two forms
#   depending on its position.
#
# **Conclusion.** Byte-level BPE handles unseen words best in the strict sense – it can never fail and needs no
# `[UNK]` – with WordPiece a close second on this cleaned English text. Both beat the word-level tokenizer, for which
# almost a third of test tweets contain an out-of-vocabulary word. Subword tokenization is why the contextual model in
# Part C (MiniLM uses WordPiece) can still read `delayyyyed` as *delay*. The word-level tokenizer remains the right
# input for BoW, TF-IDF and GloVe, which need whole words; for them, the cleaning steps (elongation, slang, hashtag
# splitting, substitution repair) are what reduce the unseen-word problem.
#
# **Lemmatization** (vocabulary 9,802 → 8,101, −17 %) and **stop-word removal** (tokens per tweet 18.9 → 11.7, −38 %)
# are measured above. Both stay switched off by default; stop-word removal is tested on classification in the Part C
# ablation.
