# Work log: Applied NLP Assignment 1

Single source of truth for status. If this file and `PROJECT_PLAN.md` disagree, this file wins.

## Status

| # | Item | Status |
|---|---|---|
| 0 | Environment, models, dataset check, repository | ✅ 26 Dec |
| 1 | Part A: formulation and EDA | ✅ 26 Dec |
| 2 | Part B: pre-processing and tokenizers | ✅ 26 Dec |
| 3 | Part C: representations and classification | ✅ 26 Dec |
| 4 | Part D: semantic search and embedding analysis | ✅ 26 Dec |
| 5 | Restart-and-run check | ✅ 26 Dec |
| 6 | Report PDF | ✅ 26 Dec |
| 7 | Submission README and ZIP | ✅ 26 Dec |
| 8 | Student review and Taxila upload | ✅ 27 Dec |

## 26 Dec 2026

- Installed Python 3.12.16 with `uv` (no admin rights needed) and created `.venv`. The system Python (3.9.6) is too old
  for current transformers.
- Installed the libraries in `requirements.in`; exact versions frozen in `requirements.txt`. Key versions: pandas 3.1.2,
  numpy 2.5.5, scikit-learn 1.10.0, nltk 3.10.4, spaCy 3.8.21 + en_core_web_sm 3.8.0, emoji 2.16.0,
  transformers 5.27.1, sentence-transformers 6.3.0, torch 2.16.0, gensim 4.4.0.
- Downloaded and tested: NLTK stopwords, wordnet, omw-1.4, punkt; `bert-base-uncased` tokenizer (vocab 30,522);
  `gpt2` tokenizer (vocab 50,257); `all-MiniLM-L6-v2` (14,640 tweets encoded in 8.0 s on MPS);
  `glove-twitter-100` (387 MB, 1,193,514 words, 100 dims).
- Registered Jupyter kernel `anlp-a1` ("Python 3.12 (anlp-a1)").
- Dataset check: 14,640 rows x 15 columns; negative 9,178, neutral 3,099, positive 2,363 (matches the brief);
  155 duplicate `tweet_id`, 213 duplicate `text`.
- Created the repository structure, `PROJECT_PLAN.md`, this log.

### Part A done (26 Dec)

- Notebook is assembled from `notebooks/src/*.py` by `notebooks/build_notebook.py` (`--execute` runs it top to bottom
  with nbconvert). The submitted file is `notebooks/2025paml539_ANLP_A1.ipynb`; it has no local imports.
- De-duplication: 187 repeated texts, 25 of them with conflicting labels. Conflicting texts dropped, one copy of the
  rest kept: **14,640 → 14,402 rows** (negative 9,079 / neutral 3,046 / positive 2,277 = 63.0 / 21.1 / 15.8 %).
- Always-negative baseline: accuracy 0.630, macro-F1 0.258. This is why macro-F1 is the primary metric.
- Length: median 21 words for negative, 14 for neutral and positive; max 36 words, 186 characters.
- Noise profile: @mention 100 %, #hashtag 16.3 %, URL 8.1 %, slang 7.9 %, ALL-CAPS 5.6 %, HTML entity 5.0 %,
  emoji 3.3 %, emoticon 2.6 %, elongated 1.5 %.
- Split: stratified 80/20, seed 42 → train 11,521 / test 2,881. No text in both.
- Outputs: `artifacts/results/a_*.csv|json`, `artifacts/figures/a_*.png`, `versions.json`.

### Parts B, C, D, report and ZIP done (26 Dec)

- Found a second substitution: "Flight Booking Problems" replaced "booking" (as well as "Cancelled Flight" and
  "Late Flight"); 1,552 tweets repaired in total. Runs of one emoji are cut to 2 (one tweet had 32 × 🙏).
- Tokenizers (cleaned train): word-level 9,802 vocab, 18.9 tokens/tweet, 30.1 % of test tweets contain an unseen word;
  WordPiece 30,522 (8,266 used), 23.7; byte-level BPE 50,257 (8,623 used), 23.7; no unknown token for either.
- Classification (test): R1 0.779 / 0.743, **R2 0.801 / 0.762**, R3 0.750 / 0.715, R4 0.784 / 0.752 (acc / macro-F1).
  R4 is not best overall (brief expected it to be); it has the best neutral F1 (0.651). Reported as found.
  Tuning C by 5-fold CV changed nothing material (R2 0.763, R4 0.752), so defaults are kept for a like-for-like comparison.
- Stop-word ablation on R2: 0.762 → 0.755 (keep negations) → 0.748 (full NLTK list); on negation tweets 0.654 → 0.611.
- Search label agreement@5 over 1,565 negative test complaints: R4 0.448, R3 0.323, R2 0.259, random 0.180.
- Report `report/2025paml539_ANLP_A1_Report.pdf`, 4 pages, built from `report/report.md` by `build_report.py`
  (tables generated from `artifacts/results`). Recommendation 182 words.
- Clean-folder test: notebook + Tweets.csv only, nbconvert execute, 85 s, identical headline numbers.
- `submission/2025paml539_ANLP_A1.zip` = notebook + report PDF + README.md.

### 27 Dec - submitted

- Notebook and report text rewritten in plainer first-person wording; README provided as README.md (required .md)
  and README.html; a comment in every code cell; repository link added; notebook prints relative paths only.
- Submitted on Taxila: `submission/2025paml539_ANLP_A1.zip` (notebook, 5-page report PDF, README.md, README.html).
  The exact submitted ZIP is committed in `submission/` as a backup.
