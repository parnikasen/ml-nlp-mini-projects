# Machine learning and NLP mini projects

Seven self-contained projects, each a Jupyter notebook that explains the idea, runs the experiment, and interprets the results. Every notebook was executed top to bottom and saved with its outputs, so it can be read on GitHub without running anything.

| # | Project | Techniques | Headline result |
|---|---|---|---|
| 01 | [Text preprocessing and representations](01_text_preprocessing_and_representations/) | tokenisation, stopwords, stemming, lemmatisation, bag of words, TF-IDF, Word2Vec | 5-epoch Word2Vec has not converged on 5.5k SMS messages; 50 epochs give a meaningful space |
| 02 | [House price regression](02_house_price_regression/) | linear regression, standardisation, cross-validation, log target | R² 0.65 on the test set; log-price model lowers CV MAE by 3.4% |
| 03 | [SMS spam classification](03_sms_spam_classification/) | Word2Vec vs TF-IDF, logistic regression, class weighting, ablation | TF-IDF + LR reaches spam F1 0.920; keeping stopwords helps |
| 04 | [FAQ retrieval bot](04_faq_retrieval_bot/) | TF-IDF, DistilBERT and MiniLM embeddings, cosine search, thresholds | MiniLM finds the right FAQ first for 83% of paraphrased queries |
| 05 | [LSTM sentiment](05_lstm_sentiment/) | embeddings, LSTM, TextVectorization, TF-IDF baseline | LSTM 0.857 test accuracy with 300 tokens; TF-IDF baseline still wins at 0.897 |
| 06 | [Transformer demos](06_transformer_demos/) | sentiment, fill-mask, translation, centroid summarisation | a catalogue of what pretrained models get right and confidently wrong |
| 07 | [Physics textbook RAG](07_physics_rag/) | chunking, FAISS, cross-encoder reranking, Flan-T5, Flask | relevant passage ranked first for 12/12 test questions after reranking |

## Repository layout

```text
data/                         shared datasets (see data/README.md)
NN_project_name/
    README.md                 what the project does and how to run it
    project_name.ipynb        the notebook, with saved outputs
requirements.txt              pinned packages (Python 3.12.8)
```

## Running the notebooks

```text
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m jupyter lab
```

Projects 01–03 run offline in a few minutes. Projects 04, 06 and 07 download pretrained models from Hugging Face (between 0.3 and 1.2 GB each) on first run; project 05 downloads the IMDB dataset (~80 MB). Everything runs on a CPU.

## Conventions

- Random seeds are fixed (42) wherever a library uses randomness.
- Vectorizers, scalers, tokenizers and embeddings are fit on training data only; test sets are used once.
- Every number quoted in a notebook's text comes from that notebook's own saved output.
