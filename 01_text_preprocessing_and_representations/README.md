# 01 · Text preprocessing and representations

Walks one sentence through lowercasing, punctuation and stopword removal, tokenisation, Porter stemming and WordNet lemmatisation, then measures each step on the 5,572-message SMS Spam Collection. Part II builds bag-of-words, TF-IDF and Word2Vec (CBOW and skip-gram) representations of the same corpus.

**Findings**
- Punctuation removal is the largest vocabulary reduction (13,496 → 9,562 types) but glues words together (`i'll → ill`).
- Stopword removal deletes 38.5% of tokens, including words strongly tied to spam (`to`, `your`, `won`).
- A naive POS mapping makes the WordNet lemmatizer crash on 42.3% of messages; the notebook uses a noun fallback.
- Word2Vec with the default 5 epochs does not converge on this small corpus (random word pairs have cosine 0.999); 50 epochs fix it.

**Data:** `../data/spam.csv`. **Runtime:** about 2 minutes, offline after the NLTK corpora download.

Notebook: [text_preprocessing_and_representations.ipynb](text_preprocessing_and_representations.ipynb)
