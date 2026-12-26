# Noisy airline tweets: pre-processing, representations, sentiment classification and semantic search

**Applied NLP (PCAM\* ZG514), EC-2, Assignment 1 (individual). Nandhaluru Kishore, 2025paml539.**

A pre-processing and representation pipeline for noisy customer tweets (Twitter US Airline Sentiment), used for
3-class sentiment classification and for retrieving similar past complaints. Four representations are compared with
the same classifier: Bag of Words, TF-IDF, averaged GloVe Twitter vectors and MiniLM sentence embeddings.

Repository: https://github.com/2025paml539-lab/anlp-a1-kishore

## Submission contents (`2025paml539_ANLP_A1.zip`)

| File | What it is |
|---|---|
| `2025paml539_ANLP_A1.ipynb` | The notebook, Parts A–D, executed top to bottom with all outputs stored |
| `2025paml539_ANLP_A1_Report.pdf` | Report, 4 pages |
| `README.md` | This file |

## Headline results (test set, 2,881 tweets)

| Representation (same balanced logistic regression) | Accuracy | Macro-F1 | Search: same-cause share in top 5 |
|---|---|---|---|
| R1 Bag of Words | 0.779 | 0.743 | – |
| R2 TF-IDF (1–2 grams) | **0.801** | **0.762** | 0.259 |
| R3 GloVe Twitter average | 0.750 | 0.715 | 0.323 |
| R4 MiniLM sentence embeddings | 0.784 | 0.752 | **0.448** |
| Always "negative" | 0.630 | 0.258 | random: 0.180 |

Recommendation: TF-IDF for sentiment routing, MiniLM for similar-complaint search (report §6).

## Environment

Tested on macOS 27.3 (Apple Silicon, 16 GB RAM), **Python 3.12.16**. No GPU is needed; on a CPU the whole notebook
takes a few minutes (MiniLM encodes all 14,402 tweets in 6.3 s on the Apple GPU, and in under a minute on a CPU).

| Library | Version | Used for |
|---|---|---|
| pandas | 3.1.2 | data handling |
| numpy | 2.5.5 | arrays |
| matplotlib / seaborn | 3.11.2 / 0.13.2 | figures |
| scikit-learn | 1.10.0 | CountVectorizer, TfidfVectorizer, LogisticRegression, metrics, split |
| nltk | 3.10.4 | TweetTokenizer, stop words |
| spacy + en_core_web_sm | 3.8.21 + 3.8.0 | lemmatization |
| emoji | 2.16.0 | emoji to words |
| transformers | 5.27.1 | WordPiece (`bert-base-uncased`) and byte-level BPE (`gpt2`) tokenizers |
| sentence-transformers | 6.3.0 | `all-MiniLM-L6-v2` |
| torch | 2.16.0 | backend for sentence-transformers |
| gensim | 4.4.0 | `glove-twitter-100` |
| jupyter / notebook / nbconvert | 1.1.1 / 7.7.0 | running the notebook |

The full pinned list is `requirements.txt` in the repository.

## Steps to run the notebook

1. Install Python 3.12, then create an environment and install the libraries:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install pandas numpy matplotlib seaborn scikit-learn nltk spacy emoji transformers sentence-transformers torch gensim jupyter
   python -m spacy download en_core_web_sm
   ```
   (or, from the repository: `pip install -r requirements.txt`)
2. Download `Tweets.csv` from https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment and put it **in the
   same folder as the notebook** (the notebook also finds it in `data/raw/`).
3. Open the notebook and choose **Kernel → Restart & Run All**:
   ```bash
   jupyter notebook 2025paml539_ANLP_A1.ipynb
   ```
   Or run it without opening it:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace 2025paml539_ANLP_A1.ipynb
   ```
4. An internet connection is needed on the first run. The notebook downloads the NLTK stop words, the two Hugging Face
   tokenizers, `all-MiniLM-L6-v2` (about 90 MB) and `glove-twitter-100` (387 MB, saved to `~/gensim-data`).
   Results and figures are written to `artifacts/results/` and `artifacts/figures/` next to the notebook.

## Repository layout

```
notebooks/src/*.py            notebook source, one file per part (percent cell format)
notebooks/build_notebook.py   assembles the notebook; --execute runs it top to bottom
notebooks/2025paml539_ANLP_A1.ipynb   the submitted notebook
artifacts/results/            every number in the report (CSV/JSON written by the notebook)
artifacts/figures/            figures written by the notebook
report/report.md, build_report.py     report source; tables are generated from artifacts/results
data/README.md                dataset source and licence (Tweets.csv is not in Git)
PROJECT_PLAN.md, WORKLOG.md   plan and dated work log
```

## Declaration of AI-assistant use

An AI coding assistant (Kiro) helped me write the code, the notebook explanations and the report text. I set the
approach, checked the pre-processing outputs, ran every experiment, verified each number in the report against the
result files, and can explain every part of the submission.

## Citations

* Dataset: CrowdFlower, *Twitter US Airline Sentiment*, Kaggle, CC BY-NC-SA 4.0.
* J. Pennington, R. Socher, C. Manning, *GloVe: Global Vectors for Word Representation*, EMNLP 2014 (Twitter vectors via
  gensim `glove-twitter-100`).
* N. Reimers, I. Gurevych, *Sentence-BERT*, EMNLP 2019; W. Wang et al., *MiniLM*, NeurIPS 2020
  (`sentence-transformers/all-MiniLM-L6-v2`).
* J. Devlin et al., *BERT*, NAACL 2019 (`bert-base-uncased` WordPiece tokenizer); A. Radford et al., *Language Models
  are Unsupervised Multitask Learners*, 2019 (`gpt2` byte-level BPE tokenizer).
* Libraries: scikit-learn, NLTK, spaCy, emoji, Hugging Face transformers, sentence-transformers, gensim, PyTorch.
