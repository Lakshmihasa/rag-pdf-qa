# app.py
# -----------------------------------------------------------
# RAG PDF Q&A — Streamlit + LangChain (no native builds)
# Uses DocArrayInMemorySearch instead of Chroma to avoid
# Windows C++ compiler issues. Persistence is disabled.
# -----------------------------------------------------------

import os
import tempfile
from typing import List

import streamlit as st

# ✅ New LangChain split imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Loaders & Vector Store (✅ in-memory store, no compilation)
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_community.embeddings import SentenceTransformerEmbeddings

# LLM (OpenAI)
from langchain_openai import ChatOpenAI


# ---------------- UI CONFIG ----------------
st.set_page_config(page_title="RAG PDF Q&A", page_icon="📄", layout="wide")
st.title("📄🔎 RAG PDF Q&A — LangChain (In-Memory Vector Store)")
st.caption("Upload PDFs → Build vector store → Ask context-grounded questions")

with st.sidebar:
    st.header("⚙️ Settings")
    openai_key = st.text_input("OpenAI API Key", type="password", help="Required for generation.")
    model_name = st.selectbox("Chat Model", ["gpt-4o-mini", "gpt-4o"], index=0)

    chunk_size = st.slider("Chunk size", 300, 1500, 800, 50)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, 10)
    top_k = st.slider("Top-k retrieval", 1, 10, 4, 1)
    search_type = st.selectbox("Search type", ["similarity"], index=0)
    st.caption("Note: Using in-memory vector store (no persistence across restarts).")

# Keep state across interactions
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "files_indexed" not in st.session_state:
    st.session_state.files_indexed = []


# --------------- HELPERS -------------------
def load_pdf_docs_from_uploads(uploads) -> List[Document]:
    """Convert uploaded PDFs to LangChain Documents via PyPDFLoader (using temp files)."""
    docs: List[Document] = []
    for up in uploads:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(up.read())
            tmp.flush()
            loader = PyPDFLoader(tmp.name)
            file_docs = loader.load()
            # Attach original filename to metadata for transparency
            for d in file_docs:
                d.metadata = d.metadata or {}
                d.metadata["source"] = up.name
            docs.extend(file_docs)
    return docs


def build_or_update_index(docs: List[Document], chunk_size: int, chunk_overlap: int):
    """Split -> embed -> store in an in-memory vector DB (no persistence)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", ".", " "],
    )
    chunks = splitter.split_documents(docs)

    embedder = SentenceTransformerEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # ✅ In-memory vector store (no native binaries)
    vectordb = DocArrayInMemorySearch.from_documents(chunks, embedder)
    return vectordb


def get_retriever(vectordb, top_k: int, search_type: str):
    """Return a configured retriever (similarity for this store)."""
    # DocArrayInMemorySearch supports similarity search
    return vectordb.as_retriever(search_kwargs={"k": top_k})


def format_docs_for_prompt(docs: List[Document]) -> str:
    """Pretty print retrieved chunks with page + source."""
    formatted = []
    for i, d in enumerate(docs):
        page = d.metadata.get("page", "?")
        source = d.metadata.get("source", "?")
        formatted.append(f"[{i+1}] (p{page}, {source})\n{d.page_content}")
    return "\n\n".join(formatted)


def make_rag_chain(retriever, model_name: str, openai_key: str):
    """Compose retrieval -> prompt -> LLM into a single chain."""
    if not openai_key:
        st.warning("Please provide an OpenAI API key in the sidebar to generate answers.")

    system_prompt = (
        "You are a helpful assistant. Answer ONLY using the provided context.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    )
    prompt = ChatPromptTemplate.from_template(system_prompt)
    llm = ChatOpenAI(model=model_name, temperature=0, api_key=openai_key)

    def _format_docs(docs: List[Document]):
        return format_docs_for_prompt(docs)

    chain = ({"context": retriever | _format_docs, "question": RunnablePassthrough()} | prompt | llm)
    return chain


# --------------- SIDEBAR: FILES ---------------
with st.sidebar:
    st.subheader("📥 Upload PDFs")
    uploads = st.file_uploader("Choose one or more PDF files", type=["pdf"], accept_multiple_files=True)
    index_btn = st.button("Build / Update Index")

if index_btn:
    if not uploads:
        st.warning("Please upload at least one PDF.")
    else:
        with st.spinner("Indexing PDFs (chunking → embeddings → in-memory store)..."):
            docs = load_pdf_docs_from_uploads(uploads)
            st.session_state.vectordb = build_or_update_index(docs, chunk_size, chunk_overlap)
            st.session_state.retriever = get_retriever(st.session_state.vectordb, top_k, "similarity")
            st.session_state.files_indexed = sorted({d.metadata.get("source", "?") for d in docs})
        st.success("Index built/updated successfully!")


# --------------- MAIN Q&A UI -------------------
left, right = st.columns([2, 1])

with left:
    st.subheader("❓ Ask a question about your PDFs")
    question = st.text_input("Your question", placeholder="e.g., What are the key points about leave policy?")
    ask = st.button("🔎 Retrieve & Answer", type="primary")

    if ask:
        if not st.session_state.retriever:
            st.warning("Please upload PDFs and build the index first.")
        elif not openai_key:
            st.warning("Enter your OpenAI API key in the sidebar to get answers.")
        else:
            with st.spinner("Retrieving context and generating answer..."):
                chain = make_rag_chain(st.session_state.retriever, model_name, openai_key)
                response = chain.invoke(question)
            st.markdown("### ✅ Answer")
            st.write(response.content)

with right:
    st.subheader("📚 Indexed Files")
    if st.session_state.files_indexed:
        for f in st.session_state.files_indexed:
            st.markdown(f"- {f}")
    else:
        st.caption("No files indexed yet.")

    st.divider()
    st.subheader("🔎 Top Retrieved Chunks (Preview)")
    if st.session_state.retriever and "question" in locals() and question:
        with st.spinner("Fetching sources..."):
            docs = st.session_state.retriever.get_relevant_documents(question)
        for i, d in enumerate(docs[:top_k]):
            with st.expander(f"Source [{i+1}] • p{d.metadata.get('page','?')} • {d.metadata.get('source','?')}"):
                st.write(d.page_content)

st.divider()
st.caption("Tip: If answers miss details, lower chunk size (e.g., 600) or increase Top-k (e.g., 5).")


