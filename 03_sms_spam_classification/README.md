# 03 · SMS spam classification

Compares averaged Word2Vec vectors with TF-IDF as features for a class-balanced logistic regression spam filter. Duplicates are removed before a stratified split, all representations are fit on training data only, and preprocessing choices are selected by cross-validation.

**Test-set results (131 spam among 1,034 messages)**

| Model | Spam F1 | False positives |
|---|---|---|
| Word2Vec, 5 epochs (original) | 0.635 | 97 |
| Word2Vec, 50 epochs | 0.811 | 45 |
| TF-IDF, original cleaning | 0.904 | 12 |
| **TF-IDF, keeping stopwords** | **0.920** | **11** |

**Data:** `../data/spam.csv`. **Runtime:** about 2 minutes.

Notebook: [sms_spam_classification.ipynb](sms_spam_classification.ipynb)
