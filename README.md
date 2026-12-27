# Applied NLP (PCAM* ZG514) - Assignment 1

**Name:** Nandhaluru Kishore  
**BITS ID:** 2025paml539  
**GitHub repository:** https://github.com/2025paml539-lab/anlp-a1-kishore  
**Topic:** Pre-processing, representations, sentiment classification and semantic search on airline tweets

## Files in the ZIP

| File | Description |
|---|---|
| 2025paml539_ANLP_A1.ipynb | Jupyter notebook with Part A to D, already run with all outputs |
| 2025paml539_ANLP_A1_Report.pdf | Report (5 pages) |
| README.md | This file |
| README.html | The same README as a web page |

## Python version

Python 3.12.16, on macOS (Apple M-series laptop, 16 GB RAM). No GPU is needed. The full notebook runs in about
1.5 minutes on my laptop.

## Libraries and versions

| Library | Version | Used for |
|---|---|---|
| pandas | 3.1.2 | loading and handling the data |
| numpy | 2.5.5 | arrays |
| matplotlib | 3.11.2 | plots |
| seaborn | 0.13.2 | plots |
| scikit-learn | 1.10.0 | CountVectorizer, TfidfVectorizer, LogisticRegression, metrics, train/test split |
| nltk | 3.10.4 | TweetTokenizer, stop words |
| spacy (+ en_core_web_sm 3.8.0) | 3.8.21 | lemmatization |
| emoji | 2.16.0 | converting emojis to words |
| transformers | 5.27.1 | BERT WordPiece and GPT-2 BPE tokenizers |
| sentence-transformers | 6.3.0 | all-MiniLM-L6-v2 sentence embeddings |
| torch | 2.16.0 | needed by sentence-transformers |
| gensim | 4.4.0 | GloVe Twitter vectors (glove-twitter-100) |
| jupyter / notebook | 1.1.1 / 7.7.0 | running the notebook |

## Steps to run

1. Install Python 3.12 and the libraries:
   ```
   python3.12 -m venv .venv
   source .venv/bin/activate        (on Windows: .venv\Scripts\activate)
   pip install pandas numpy matplotlib seaborn scikit-learn nltk spacy emoji transformers sentence-transformers torch gensim jupyter
   python -m spacy download en_core_web_sm
   ```
2. Download `Tweets.csv` from Kaggle (https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) and put
   it in the **same folder** as the notebook.
3. Open the notebook and run all cells (Kernel -> Restart & Run All):
   ```
   jupyter notebook 2025paml539_ANLP_A1.ipynb
   ```
4. Internet is needed the first time, because the notebook downloads the NLTK stop words, the BERT and GPT-2
   tokenizers, MiniLM (about 90 MB) and GloVe Twitter (about 387 MB).
5. The notebook saves its tables and plots in an `artifacts/` folder next to it.

## Main results (test set, 2,881 tweets)

| Representation | Accuracy | Macro-F1 |
|---|---|---|
| R1 Bag of Words | 0.779 | 0.743 |
| R2 TF-IDF (1-2 grams) | 0.801 | 0.762 |
| R3 GloVe average | 0.750 | 0.715 |
| R4 MiniLM | 0.784 | 0.752 |

For search, MiniLM was clearly better (45% of the top 5 had the same complaint reason vs 26% for TF-IDF).

## Use of AI assistant

I used an AI coding assistant (Kiro) for help with code syntax and for wording parts of the explanations. I decided
the approach, ran all the experiments, checked the outputs and numbers, and I can explain every part of the work.

## References

- Dataset: CrowdFlower, Twitter US Airline Sentiment, Kaggle (CC BY-NC-SA 4.0)
- GloVe: Pennington, Socher and Manning (2014), glove-twitter-100 via gensim
- MiniLM: sentence-transformers/all-MiniLM-L6-v2 (Reimers and Gurevych 2019; Wang et al. 2020)
- Tokenizers: bert-base-uncased (Devlin et al. 2019) and gpt2 (Radford et al. 2019) from Hugging Face
- Libraries: scikit-learn, NLTK, spaCy, emoji, transformers, sentence-transformers, gensim
