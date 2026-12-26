# Project plan: Applied NLP (PCAM\* ZG514), Assignment 1

| | |
|---|---|
| **Course** | Applied NLP (PCAM\* ZG514), EC-2, Assignment 1 |
| **Modules** | M1 Introduction to NLP, M2 Modern Text Pre-processing, M3 Word Representation and Embeddings (LO1, LO2) |
| **Student** | Nandhaluru Kishore, 2025paml539 |
| **Mode** | Individual, online submission on Taxila |
| **Marks** | 20 |
| **Due** | 5 January 2027 |
| **Target finish** | 28 December 2026 |

> Plan written on 26 Dec 2026. [`WORKLOG.md`](WORKLOG.md) is the live status and wins wherever the two disagree.

---

## 1. Problem

An airline's customer experience team receives thousands of short, informal tweets a day (@mentions, hashtags, URLs,
emojis, slang, misspellings, elongated words such as "sooooo late"). The team wants a system that:

1. cleans and tokenizes noisy tweets reliably,
2. turns each tweet into a numerical representation,
3. classifies each tweet as positive, neutral or negative,
4. retrieves past tweets similar to a new complaint so agents can reuse earlier resolutions.

| Task | Type | Input | Output | Metrics |
|---|---|---|---|---|
| Sentiment detection | 3-class single-label text classification | one tweet | positive / neutral / negative | macro-F1 (primary, classes are imbalanced), accuracy, per-class F1, confusion matrix |
| Similar complaints | semantic search / information retrieval | a new complaint | top-5 training tweets by cosine similarity | qualitative relevance of top 5, share of top-5 with the same `negativereason` |

## 2. Technical choices

| Item | Choice | Reason |
|---|---|---|
| Environment | Laptop, macOS arm64, Python 3.12.16 (`uv`), `.venv` | Whole workload is small: MiniLM encodes all 14,640 tweets in 8 s on the Mac GPU (MPS). Lab not needed |
| Split | Remove duplicate texts, then stratified 80/20 train/test, `random_state=42` | Prevents leakage; same split for every representation |
| Pre-processing | `preprocess(text, remove_stopwords=False, lemmatize=False)` | Optional steps can be switched on for the ablation |
| Stop words | NLTK English list **minus negations** (not, no, nor, never, n't forms) | Removing "not" flips sentiment |
| Tokenizers | NLTK `TweetTokenizer`, WordPiece `bert-base-uncased`, byte-level BPE `gpt2` | As required by the brief |
| R1 | `CountVectorizer` | Brief |
| R2 | `TfidfVectorizer(ngram_range=(1,2))` | Brief |
| R3 | Mean of `glove-twitter-100` vectors (gensim) | Pre-trained on 2B tweets, matches the domain |
| R4 | `sentence-transformers/all-MiniLM-L6-v2` | Brief |
| Classifier | `LogisticRegression(class_weight="balanced", max_iter=2000)` for all four | Same classifier so only the representation changes |
| Seeds | 42 everywhere | Reproducible results |

## 3. Rubric to evidence map

| Part | Criterion | Marks | Evidence in the notebook and report |
|---|---|---|---|
| A | Problem formulation and EDA | 2 | Task table, metric justification, class distribution chart, tweet-length chart, 5 noisy examples |
| B | Pre-processing pipeline | 3 | `preprocess()` handling all listed noise types, justification table, 10 raw vs cleaned tweets |
| B | Tokenizer comparison | 3 | Vocabulary size, tokens per tweet, 5 rare/misspelled words for all three tokenizers, explanation |
| C | Representations and classifier | 4 | R1-R4 with the same classifier |
| C | Results and analysis | 4 | Comparison table, 4 confusion matrices, stop-word ablation on R2, 3 tweets R1/R2 get wrong and R4 gets right |
| D | Semantic search and embeddings | 4 | R2 vs R4 search on the 3 queries, GloVe neighbours of delay/luggage/cancelled, one analogy, one limitation |
| — | Notebook runs top to bottom | −5 if not | Restart-and-run check with `nbconvert --execute` before submission |

## 4. Deliverables

ZIP named `2025paml539_ANLP_A1.zip` containing:

| # | File | Contents |
|---|---|---|
| 1 | `2025paml539_ANLP_A1.ipynb` | Self-contained (no local imports), runs top to bottom, outputs stored, sections Part A-D, commented |
| 2 | `2025paml539_ANLP_A1_Report.pdf` | Max 6 pages: formulation, pre-processing choices, tokenizer table, representation table, confusion matrices, search results, errors and limitations, 150-200 word recommendation |
| 3 | `README.md` | Python version, libraries and versions, steps to run, AI-assistant declaration, citations |

## 5. Timeline

| Date | Work |
|---|---|
| 26 Dec | Environment, dataset check, repository, Part A |
| 27 Dec | Parts B, C, D; restart-and-run check |
| 28 Dec | Report PDF, README, ZIP; student review; submit |
| 29 Dec - 5 Jan | Buffer |

## 6. Repository layout

```
anlp-a1-kishore/
├── notebooks/        the assignment notebook (the submitted file)
├── data/raw/         Tweets.csv (not in Git, see data/README.md)
├── artifacts/
│   ├── results/      every number in the report, as CSV/JSON written by the notebook
│   └── figures/      charts and confusion matrices written by the notebook
├── report/           report source and PDF builder
├── submission/       final ZIP (not in Git)
├── requirements.in   top-level libraries
├── requirements.txt  exact pinned versions
├── PROJECT_PLAN.md   this file
└── WORKLOG.md        live status
```
