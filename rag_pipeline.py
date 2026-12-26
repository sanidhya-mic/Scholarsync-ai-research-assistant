"""
Vellum — LangChain RAG Pipeline (Hugging Face / OpenAI + FAISS / ChromaDB)
==========================================================================
Handles document loading (PDF, DOCX, TXT, MD), recursive chunking, vector
embedding generation, persistent FAISS or ChromaDB storage, citation-grounded
question answering, and structured document summarization.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class DocumentRecord:
    id: str
    title: str
    file_name: str
    file_type: str
    pages: int
    chunk_count: int
    size_bytes: int
    uploaded_at: str
    summary: Optional[dict[str, Any]] = None


class RAGPipeline:
    """Modular RAG engine supporting FAISS/ChromaDB and Hugging Face/OpenAI."""

    def __init__(
        self,
        vector_backend: str = "faiss",
        embedding_provider: str = "huggingface",
        llm_provider: str = "openai",
        persist_dir: str = "./data/vector_index",
    ) -> None:
        self.vector_backend = vector_backend.lower()
        self.embedding_provider = embedding_provider.lower()
        self.llm_provider = llm_provider.lower()
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.persist_dir / "documents.json"

        self.embeddings = self._build_embeddings()
        self.llm = self._build_llm()
        self.documents: dict[str, DocumentRecord] = self._load_metadata()
        self.vectorstore = self._load_vectorstore()

    def _build_embeddings(self):
        if self.embedding_provider == "openai":
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(
                model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
            )
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=os.getenv(
                "HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            )
        )

    def _build_llm(self):
        if self.llm_provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0.2,
            )
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        endpoint = HuggingFaceEndpoint(
            repo_id=os.getenv(
                "HF_LLM_REPO", "mistralai/Mistral-7B-Instruct-v0.3"
            ),
            max_new_tokens=768,
            temperature=0.2,
        )
        return ChatHuggingFace(llm=endpoint)

    def _load_metadata(self) -> dict[str, DocumentRecord]:
        if not self.meta_path.exists():
            return {}
        raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
        return {k: DocumentRecord(**v) for k, v in raw.items()}

    def _save_metadata(self) -> None:
        serializable = {k: asdict(v) for k, v in self.documents.items()}
        self.meta_path.write_text(
            json.dumps(serializable, indent=2), encoding="utf-8"
        )

    def _load_vectorstore(self):
        if self.vector_backend == "chroma":
            return Chroma(
                collection_name="vellum_research",
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_dir / "chroma"),
            )
        faiss_index = self.persist_dir / "faiss"
        if faiss_index.exists():
            return FAISS.load_local(
                str(faiss_index),
                self.embeddings,
                allow_dangerous_deserialization=False,
            )
        return None

    def _persist_vectorstore(self) -> None:
        if self.vectorstore is None:
            return
        if self.vector_backend == "chroma":
            return  # Chroma persists automatically
        faiss_index = self.persist_dir / "faiss"
        self.vectorstore.save_local(str(faiss_index))

    def _load_file_documents(self, file_path: str) -> tuple[List[Document], int]:
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            return docs, max(1, len(docs))
        if ext == ".docx":
            loader = Docx2txtLoader(file_path)
            docs = loader.load()
            return docs, max(1, len(docs))
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
        return docs, 1

    def ingest_file(
        self,
        file_path: str,
        original_name: str,
        chunk_size: int = 700,
        chunk_overlap: int = 120,
    ) -> dict[str, Any]:
        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        raw_docs, page_count = self._load_file_documents(file_path)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )
        chunks = splitter.split_documents(raw_docs)

        for idx, chunk in enumerate(chunks):
            chunk.metadata.update({
                "doc_id": doc_id,
                "title": Path(original_name).stem,
                "file_name": original_name,
                "chunk_index": idx,
                "page": int(chunk.metadata.get("page", 0)) + 1,
            })

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)
        self._persist_vectorstore()

        record = DocumentRecord(
            id=doc_id,
            title=Path(original_name).stem.replace("_", " ").replace("-", " "),
            file_name=original_name,
            file_type=Path(original_name).suffix.lower().lstrip(".").upper(),
            pages=page_count,
            chunk_count=len(chunks),
            size_bytes=os.path.getsize(file_path),
            uploaded_at=datetime.now(timezone.utc).isoformat(),
        )
        self.documents[doc_id] = record
        self._save_metadata()
        return asdict(record)

    def list_documents(self) -> list[dict[str, Any]]:
        return [asdict(doc) for doc in self.documents.values()]

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        del self.documents[doc_id]
        self._save_metadata()
        return True

    def retrieve(
        self,
        question: str,
        doc_ids: Optional[list[str]] = None,
        top_k: int = 5,
    ) -> list[tuple[Document, float]]:
        if self.vectorstore is None:
            return []
        fetch_k = top_k * 3 if doc_ids else top_k
        results = self.vectorstore.similarity_search_with_score(question, k=fetch_k)
        if doc_ids:
            allowed = set(doc_ids)
            results = [
                (doc, score)
                for doc, score in results
                if doc.metadata.get("doc_id") in allowed
            ]
        return results[:top_k]

    def answer_query(
        self,
        question: str,
        doc_ids: Optional[list[str]] = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        matches = self.retrieve(question, doc_ids=doc_ids, top_k=top_k)
        if not matches:
            return {
                "answer": "No matching passages were found in the indexed documents.",
                "citations": [],
            }

        context_blocks = []
        citations = []
        for idx, (doc, score) in enumerate(matches, start=1):
            context_blocks.append(
                f"[{idx}] Source: {doc.metadata.get('file_name')} "
                f"(Page {doc.metadata.get('page', 1)})\n{doc.page_content}"
            )
            citations.append({
                "index": idx,
                "doc_id": doc.metadata.get("doc_id"),
                "title": doc.metadata.get("title"),
                "file_name": doc.metadata.get("file_name"),
                "page": doc.metadata.get("page", 1),
                "score": round(float(score), 4),
                "excerpt": doc.page_content,
            })

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are Vellum, a rigorous academic research assistant. "
                "Answer ONLY using the provided context passages. "
                "Cite every factual claim inline using bracketed markers like [1] or [2]. "
                "If the context does not contain enough evidence, say so explicitly.",
            ),
            (
                "human",
                "Context:\n{context}\n\nResearch Question: {question}",
            ),
        ])
        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "context": "\n\n---\n\n".join(context_blocks),
            "question": question,
        })
        return {"answer": answer, "citations": citations}

    def summarize_document(self, doc_id: str) -> dict[str, Any]:
        if doc_id not in self.documents:
            raise KeyError(doc_id)
        matches = self.retrieve(
            "core findings methodology conclusions contributions",
            doc_ids=[doc_id],
            top_k=8,
        )
        context = "\n\n".join(doc.page_content for doc, _ in matches)
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Synthesize the research excerpts into valid JSON with keys: "
                "executiveSummary (string), keyFindings (list of strings), "
                "importantPoints (list of strings), methodology (string).",
            ),
            ("human", "{context}"),
        ])
        chain = prompt | self.llm | StrOutputParser()
        raw = chain.invoke({"context": context})
        parsed = json.loads(raw)
        self.documents[doc_id].summary = parsed
        self._save_metadata()
        return parsed
