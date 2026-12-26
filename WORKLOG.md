# Work log: Applied NLP Assignment 1

Single source of truth for status. If this file and `PROJECT_PLAN.md` disagree, this file wins.

## Status

| # | Item | Status |
|---|---|---|
| 0 | Environment, models, dataset check, repository | ✅ 26 Dec |
| 1 | Part A: formulation and EDA | ⏳ |
| 2 | Part B: pre-processing and tokenizers | ⏳ |
| 3 | Part C: representations and classification | ⏳ |
| 4 | Part D: semantic search and embedding analysis | ⏳ |
| 5 | Restart-and-run check | ⏳ |
| 6 | Report PDF | ⏳ |
| 7 | Submission README and ZIP | ⏳ |
| 8 | Student review and Taxila upload | ⏳ (Kishore) |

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
