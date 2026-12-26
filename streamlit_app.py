"""
Vellum — Optional Streamlit UI for the Python RAG Backend
=========================================================
Run:
    streamlit run streamlit_app.py
"""

import os
import tempfile
from pathlib import Path

import streamlit as st
from rag_pipeline import RAGPipeline

st.set_page_config(
    page_title="Vellum — AI Research Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(
        vector_backend=os.getenv("VECTOR_BACKEND", "faiss"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "huggingface"),
        llm_provider=os.getenv("LLM_PROVIDER", "openai"),
    )


pipeline = get_pipeline()

with st.sidebar:
    st.title("Vellum")
    section = st.radio(
        "Workspace",
        ["Dashboard", "My Documents", "AI Research Chat", "Research History"],
    )
    uploaded = st.file_uploader(
        "Upload research papers",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Index Uploaded Files", use_container_width=True):
        for uf in uploaded:
            suffix = Path(uf.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uf.getbuffer())
                tmp_path = tmp.name
            try:
                pipeline.ingest_file(tmp_path, uf.name)
                st.success(f"Indexed {uf.name}")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

if section == "Dashboard":
    st.header("Research Synthesis & Search")
    query = st.text_input("Ask a question across your uploaded documents")
    if query:
        with st.spinner("Retrieving relevant passages..."):
            res = pipeline.answer_query(query)
        st.markdown(res["answer"])
        with st.expander("Source Citations"):
            for cite in res["citations"]:
                st.markdown(
                    f"**[{cite['index']}] {cite['file_name']} — Page {cite['page']}**\n\n"
                    f"> {cite['excerpt']}"
                )

elif section == "My Documents":
    st.header("Document Library")
    docs = pipeline.list_documents()
    if not docs:
        st.info("Upload PDF, DOCX, TXT, or Markdown files in the sidebar to begin.")
    for doc in docs:
        col1, col2 = st.columns([4, 1])
        col1.subheader(doc["title"])
        col1.caption(f"{doc['file_type']} · {doc['pages']} pages · {doc['chunk_count']} chunks")
        if col2.button("Summarize", key=f"sum_{doc['id']}"):
            with st.spinner("Generating summary..."):
                summary = pipeline.summarize_document(doc["id"])
            st.json(summary)

elif section == "AI Research Chat":
    st.header("Interactive Research Chat")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    if prompt := st.chat_input("Ask a follow-up question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            res = pipeline.answer_query(prompt)
            st.markdown(res["answer"])
            st.session_state.messages.append({"role": "assistant", "content": res["answer"]})

else:
    st.header("Research History")
    history = st.session_state.get("messages", [])
    if not history:
        st.info("No queries logged yet.")
    for item in history:
        if item["role"] == "user":
            st.write(f"- {item['content']}")
