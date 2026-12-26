"""
Vellum — Python Companion RAG Backend (Flask + LangChain + FAISS / ChromaDB)
==========================================================================
Mirrors the live TypeScript RAG API so you can deploy or extend Vellum
using Python, Flask, LangChain, Hugging Face or OpenAI embeddings, and
FAISS or ChromaDB vector stores.

Run:
    pip install -r requirements.txt
    export LLM_PROVIDER=openai        # or "huggingface"
    export OPENAI_API_KEY=...         # if using OpenAI embeddings/LLM
    export VECTOR_BACKEND=faiss       # or "chroma"
    python app.py
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

from rag_pipeline import RAGPipeline

UPLOAD_DIR = Path("./data/uploads").resolve()
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB limit
CORS(app, resources={r"/api/*": {"origins": ["http://localhost:3000"]}})

pipeline = RAGPipeline(
    vector_backend=os.getenv("VECTOR_BACKEND", "faiss"),
    embedding_provider=os.getenv("EMBEDDING_PROVIDER", "huggingface"),
    llm_provider=os.getenv("LLM_PROVIDER", "openai"),
    persist_dir=os.getenv("PERSIST_DIR", "./data/vector_index"),
)


def is_allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "vector_backend": pipeline.vector_backend,
        "embedding_provider": pipeline.embedding_provider,
        "documents": len(pipeline.list_documents()),
    })


@app.get("/api/documents")
def list_documents():
    return jsonify({"documents": pipeline.list_documents()})


@app.post("/api/documents/upload")
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename or not is_allowed(file.filename):
        return jsonify({"error": "Unsupported file type. Use PDF, DOCX, TXT, MD, or CSV."}), 400

    safe_name = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    target_path = (UPLOAD_DIR / safe_name).resolve()
    if not str(target_path).startswith(str(UPLOAD_DIR) + os.sep):
        return jsonify({"error": "Invalid file path"}), 400

    file.save(target_path)
    try:
        doc_meta = pipeline.ingest_file(
            file_path=str(target_path),
            original_name=file.filename,
            chunk_size=int(request.form.get("chunkSize", 700)),
            chunk_overlap=int(request.form.get("chunkOverlap", 120)),
        )
        return jsonify({"document": doc_meta}), 201
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 500


@app.delete("/api/documents/<doc_id>")
def delete_document(doc_id: str):
    removed = pipeline.delete_document(doc_id)
    if not removed:
        return jsonify({"error": "Document not found"}), 404
    return jsonify({"deleted": doc_id})


@app.post("/api/documents/<doc_id>/summarize")
def summarize_document(doc_id: str):
    try:
        summary = pipeline.summarize_document(doc_id)
        return jsonify({"summary": summary})
    except KeyError:
        return jsonify({"error": "Document not found"}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/chat")
def rag_chat():
    payload = request.get_json(force=True, silent=True) or {}
    question = str(payload.get("message", "")).strip()
    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400

    doc_ids = payload.get("docIds") or None
    top_k = max(1, min(int(payload.get("topK", 5)), 12))

    try:
        result = pipeline.answer_query(
            question=question,
            doc_ids=doc_ids,
            top_k=top_k,
        )
        result["timestamp"] = datetime.now(timezone.utc).isoformat()
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", "5001"))
    app.run(host="127.0.0.1", port=port, debug=False)
