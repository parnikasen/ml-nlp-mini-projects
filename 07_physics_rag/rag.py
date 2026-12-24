import os

os.environ.update({"HF_HUB_VERBOSITY": "error", "TRANSFORMERS_VERBOSITY": "error", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"})

from dataclasses import dataclass

import faiss
import nltk
import numpy as np
import torch
from pypdf import PdfReader
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GENERATOR_MODEL = "google/flan-t5-base"
NOT_FOUND = "Not found in book."

PROMPT = """You are answering questions from a physics textbook.

Rules:
- Use only the provided context.
- Give a direct answer.
- If useful, include formulas.
- If the answer is not in the context, say: {not_found}

Context:
{context}

Question:
{question}

Answer:"""


@dataclass
class Chunk:
    text: str
    page: int


def load_pages(pdf_path):
    reader = PdfReader(pdf_path)
    return [(number, page.extract_text() or "") for number, page in enumerate(reader.pages, start=1)]


def chunk_pages(pages, max_chars=500, overlap_sentences=1):
    nltk.download("punkt_tab", quiet=True)
    chunks = []
    for number, text in pages:
        sentences = [" ".join(s.split()) for s in nltk.sent_tokenize(text)]
        current = []
        for sentence in sentences:
            if current and len(" ".join(current + [sentence])) > max_chars:
                chunks.append(Chunk(" ".join(current), number))
                current = current[-overlap_sentences:] if overlap_sentences else []
            current.append(sentence)
        if current:
            chunks.append(Chunk(" ".join(current), number))
    return [c for c in chunks if len(c.text) >= 40]


class PhysicsRAG:
    def __init__(self, pdf_path, load_generator=True):
        self.chunks = chunk_pages(load_pages(pdf_path))
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        vectors = self.embed([c.text for c in self.chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL) if load_generator else None
        self.generator = AutoModelForSeq2SeqLM.from_pretrained(GENERATOR_MODEL).eval() if load_generator else None

    def embed(self, texts):
        vectors = self.embedder.encode(texts, batch_size=64, convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(vectors)
        return vectors

    def retrieve(self, question, k=10):
        scores, ids = self.index.search(self.embed([question]), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]

    def rerank(self, question, candidates, top=3):
        rerank_scores = self.reranker.predict([(question, self.chunks[i].text) for i, _ in candidates])
        ranked = sorted(
            ({"id": i, "faiss_score": s, "rerank_score": float(r)} for (i, s), r in zip(candidates, rerank_scores)),
            key=lambda row: row["rerank_score"],
            reverse=True,
        )
        return ranked[:top]

    @torch.no_grad()
    def generate(self, question, passages):
        context = "\n\n".join(self.chunks[p["id"]].text for p in passages)
        prompt = PROMPT.format(not_found=NOT_FOUND, context=context, question=question)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        output = self.generator.generate(**inputs, max_new_tokens=150, num_beams=4, early_stopping=True)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)

    def ask(self, question, k=10, top=3, min_rerank_score=0.0):
        passages = self.rerank(question, self.retrieve(question, k), top)
        for p in passages:
            p["page"] = self.chunks[p["id"]].page
            p["text"] = self.chunks[p["id"]].text
        if min_rerank_score is not None and passages[0]["rerank_score"] < min_rerank_score:
            answer = NOT_FOUND
        else:
            answer = self.generate(question, passages)
        return {"question": question, "answer": answer, "passages": passages}
