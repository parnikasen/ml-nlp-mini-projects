# 07 · Physics textbook RAG

Retrieval-augmented question answering over *NCERT Physics, Class 12, Part 1*: sentence-aware chunking with page numbers, MiniLM embeddings in a FAISS index, cross-encoder reranking, and Flan-T5-base generation, plus a Flask web app.

**Findings**
- After reranking, a relevant passage is ranked first for 12/12 test questions (FAISS alone: 11/12).
- Generation is the weak stage: correct for simple facts ("1 farad"), but it often returns headings or equation numbers and ignored the "not found" instruction.
- Declining by reranker score (< 0) rejects out-of-book questions reliably.

**Files**
- `physics_rag.ipynb`: the notebook, with saved outputs
- `rag.py`: the pipeline, shared by the notebook and the app
- `app.py`, `templates/index.html`: the web app

**Run the app** (from this folder): `..\.venv\Scripts\python app.py`, then open http://127.0.0.1:5000.

**Data:** `../data/NCERT-Class-12-Physics-Part-1.pdf` (not in git). **Models:** about 1.2 GB from Hugging Face. **Runtime:** about 4 minutes on a CPU after download.
