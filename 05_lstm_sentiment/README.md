# 05 · LSTM sentiment

Classifies IMDB movie reviews as positive or negative with a small LSTM (5,000-word vocabulary, 64-d embeddings, one 64-unit LSTM layer), compared with a TF-IDF + logistic regression baseline on the same split.

**Test-set results (25,000 reviews)**

| Model | Accuracy |
|---|---|
| LSTM, 100 tokens (original setup) | 0.798 |
| LSTM, 300 tokens | 0.857 |
| **TF-IDF + logistic regression** | **0.897** |

**Findings**
- 87% of reviews are longer than the original 100-token cut-off; reading 300 tokens adds 5.9 points.
- The LSTM overfits after 2 of its 5 epochs.
- Both models struggle with negation ("not great", "not bad at all").

**Data:** Large Movie Review Dataset (Maas et al., 2011), downloaded by the notebook into `../data/aclImdb/` (~80 MB, not in git). **Runtime:** about 12 minutes on a CPU.

Notebook: [lstm_sentiment.ipynb](lstm_sentiment.ipynb)
