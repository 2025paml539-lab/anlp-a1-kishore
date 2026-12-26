# Data

| Item | Details |
|---|---|
| Dataset | Twitter US Airline Sentiment (CrowdFlower, February 2015) |
| Source | https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment |
| Licence | CC BY-NC-SA 4.0 |
| File | `Tweets.csv`, 14,640 rows x 15 columns, 3,421,431 bytes |
| Columns used | `text` (input), `airline_sentiment` (label), `negativereason` (analysis), `airline` |
| Class counts | negative 9,178, neutral 3,099, positive 2,363 |

The CSV is not stored in Git. To run the notebook:

1. Download the dataset from the Kaggle link above (free account needed) and unzip it.
2. Copy `Tweets.csv` to `data/raw/Tweets.csv` in this repository.

Checked on 26 Dec 2026: 155 duplicate `tweet_id` values and 213 duplicate `text` values. Duplicate texts are removed
before the train/test split so the same tweet cannot appear in both sets.
