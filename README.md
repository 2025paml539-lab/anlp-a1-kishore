# Noisy airline tweets: pre-processing, representations, sentiment classification and semantic search

**Applied NLP (PCAM\* ZG514), EC-2, Assignment 1 (individual). Nandhaluru Kishore, 2025paml539.**

A pre-processing and representation pipeline for noisy customer tweets (Twitter US Airline Sentiment, 14,640 tweets),
used for 3-class sentiment classification and for retrieving similar past complaints. Four representations are compared
with the same classifier: Bag of Words, TF-IDF, averaged GloVe Twitter vectors and MiniLM sentence embeddings.

> Work in progress. Status is in [`WORKLOG.md`](WORKLOG.md); the plan is in [`PROJECT_PLAN.md`](PROJECT_PLAN.md).

## Start here

| What you want | Where it is |
|---|---|
| The notebook (Parts A-D) | `notebooks/` |
| Every number behind the report | `artifacts/results/` |
| Charts and confusion matrices | `artifacts/figures/` |
| Report source | `report/` |
| Dataset source and licence | [`data/README.md`](data/README.md) |

## Setup

Python 3.12 is required (tested with 3.12.16).

```bash
git clone https://github.com/2025paml539-lab/anlp-a1-kishore.git
cd anlp-a1-kishore
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Put `Tweets.csv` in `data/raw/` (see [`data/README.md`](data/README.md)). The notebook downloads NLTK data, the two
Hugging Face tokenizers, `all-MiniLM-L6-v2` and `glove-twitter-100` (387 MB) on first run, so an internet connection is
needed the first time.

## Run

```bash
jupyter notebook notebooks/
```

Or run it end to end without opening it:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/2025paml539_ANLP_A1.ipynb
```
