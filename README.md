# Vellum Python Companion Backend

This directory provides a runnable Python implementation of Vellum's RAG backend using **Flask** or **Streamlit**, **LangChain**, **Hugging Face** or **OpenAI** embeddings, and **FAISS** or **ChromaDB**.

## Setup

```bash
cd python_backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Flask API Server

```bash
export VECTOR_BACKEND=faiss             # or "chroma"
export EMBEDDING_PROVIDER=huggingface   # or "openai"
export LLM_PROVIDER=openai              # or "huggingface"
export OPENAI_API_KEY="your-key-here"
python app.py
```

The API listens on `http://127.0.0.1:5001` with endpoints matching the frontend:
- `GET  /api/health`
- `GET  /api/documents`
- `POST /api/documents/upload`
- `DELETE /api/documents/:id`
- `POST /api/documents/:id/summarize`
- `POST /api/chat`

## Run the Streamlit App

```bash
streamlit run streamlit_app.py
```
