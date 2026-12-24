# 04 · FAQ retrieval bot

Answers banking questions by finding the most similar stored question among 2,236 HDFC Bank FAQ entries and returning its answer, or declining when nothing is similar enough. Compares TF-IDF, DistilBERT mean pooling and MiniLM sentence embeddings on a small hand-written set of paraphrased queries.

**Findings**
- Top-1 hit rate: TF-IDF 33%, DistilBERT mean pooling 44%, MiniLM 83% (18 queries).
- With MiniLM, a similarity threshold of 0.45 declines every unrelated query without losing any banking query.
- Remaining failures come from questions with no FAQ counterpart that share words with another entry.

**Data:** `../data/HDFC_Faq.txt` (not in git). **Models:** `distilbert-base-uncased`, `sentence-transformers/all-MiniLM-L6-v2` (~350 MB). **Runtime:** about 2 minutes after download.

Notebook: [faq_retrieval_bot.ipynb](faq_retrieval_bot.ipynb)
