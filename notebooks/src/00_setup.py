# %% [markdown]
# # Applied NLP (PCAM\* ZG514) – Assignment 1
# ## Noisy airline tweets: pre-processing, representations, sentiment classification and semantic search
#
# | | |
# |---|---|
# | **Student** | Nandhaluru Kishore, 2025paml539 |
# | **Course** | Applied NLP (PCAM\* ZG514), EC-2, Assignment 1 |
# | **Dataset** | Twitter US Airline Sentiment, `Tweets.csv` (CrowdFlower via Kaggle, CC BY-NC-SA 4.0) |
#
# **Sections**
#
# 0. Setup: imports, seeds, paths, data loading
# 1. **Part A** – Problem formulation and exploratory data analysis (M1)
# 2. **Part B** – Pre-processing and tokenization (M2)
# 3. **Part C** – Text representations and classification (M3)
# 4. **Part D** – Semantic similarity and search (M3)
#
# Every table and figure used in the report is also written to `artifacts/results/` and `artifacts/figures/`, so each
# number in the report can be traced to a file.

# %% [markdown]
# ## 0. Setup

# %%
# Standard library
import html
import json
import random
import re
import time
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

# Data and plotting
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

# Quiet Hugging Face download messages so the stored outputs show results, not progress bars
import os
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
from huggingface_hub.utils import logging as hf_logging
hf_logging.set_verbosity_error()
pd.set_option("display.max_colwidth", 160)
sns.set_theme(style="whitegrid")

# One seed for every random step (split, classifiers, sampling) so results are reproducible
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# %%
# Paths. The notebook works from the repository's notebooks/ folder or from a folder that holds Tweets.csv directly.
CWD = Path.cwd()
ROOT = CWD.parent if CWD.name == "notebooks" else CWD
CANDIDATES = [ROOT / "data" / "raw" / "Tweets.csv", CWD / "Tweets.csv", ROOT / "Tweets.csv"]
DATA_PATH = next((p for p in CANDIDATES if p.exists()), None)
assert DATA_PATH is not None, "Tweets.csv not found. Put it in data/raw/ or next to this notebook (see README)."

RESULTS = ROOT / "artifacts" / "results"
FIGURES = ROOT / "artifacts" / "figures"
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def save_json(obj, name):
    """Write a result to artifacts/results/<name>.json so the report can cite it."""
    with open(RESULTS / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def save_fig(fig, name):
    """Write a figure to artifacts/figures/<name>.png at print quality."""
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")


print("data:", DATA_PATH)
print("results ->", RESULTS)

# %%
# Library versions, recorded for the README and for reproducibility
import sys, platform, sklearn, nltk, spacy, emoji, transformers, sentence_transformers, torch, gensim

VERSIONS = {
    "python": sys.version.split()[0], "platform": platform.platform(),
    "pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__,
    "nltk": nltk.__version__, "spacy": spacy.__version__, "emoji": emoji.__version__,
    "transformers": transformers.__version__, "sentence-transformers": sentence_transformers.__version__,
    "torch": torch.__version__, "gensim": gensim.__version__,
}
save_json(VERSIONS, "versions")
pd.Series(VERSIONS, name="version").to_frame()

# %%
# Load the dataset and keep the columns the brief asks for
raw = pd.read_csv(DATA_PATH)
print(f"raw file: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
COLS = ["tweet_id", "text", "airline_sentiment", "negativereason", "airline"]
raw[COLS].head()
