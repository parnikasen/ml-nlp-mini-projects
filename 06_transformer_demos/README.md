# 06 · Transformer demos

Four pretrained models probed with deliberately chosen inputs: DistilBERT sentiment (SST-2), BERT fill-mask, MarianMT English→Hindi translation, and centroid extractive summarisation with BERT and MiniLM sentence embeddings.

**Findings**
- Sentiment handles negation but labels sarcasm positive with 0.999 confidence and has no neutral class.
- BERT stores facts (`france` 0.95) and gender stereotypes (nurse → `she` 0.48).
- Translations are fluent but contain meaning errors ("leaves" → "comes", "cats" → "flies").
- Centroid summaries drop the one sentence with a counterpoint; BERT mean pooling barely separates sentences.

**Models:** about 1.1 GB from Hugging Face. **Runtime:** about 2 minutes after download.

Notebook: [transformer_demos.ipynb](transformer_demos.ipynb)
