from pathlib import Path

from flask import Flask, jsonify, render_template, request

from rag import PhysicsRAG

HERE = Path(__file__).resolve().parent
PDF_PATH = HERE.parent / "data" / "NCERT-Class-12-Physics-Part-1.pdf"

app = Flask(__name__)
rag = PhysicsRAG(PDF_PATH)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    question = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "Please type a question."}), 400
    result = rag.ask(question)
    best = result["passages"][0]
    return jsonify({
        "answer": result["answer"],
        "rerank_score": best["rerank_score"],
        "faiss_score": best["faiss_score"],
        "page": best["page"],
        "chunk": best["text"],
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
