"""Public portfolio demonstration: document retrieval only, no external LLM calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib

import streamlit as st
from rag_engine import build_index, retrieve, EMBEDDING_MODEL, MAX_BYTES

SAMPLE = Path(__file__).parent / "sample.pdf"

st.set_page_config(page_title="AI PDF Assistant | Sure Pramod", page_icon="📄", layout="wide")
st.title("AI PDF Assistant")
st.caption("Sure Pramod · Generative AI project")
st.markdown("Upload a text-based PDF, ask a question, and explore the passages that support the answer.")
st.info("Public demo: semantic retrieval only. Gemini generation is available in the original local application. No API key is required here.")
st.caption("Do not upload confidential documents. Scanned PDFs without selectable text are not supported.")

with st.sidebar:
    st.header("Document")
    mode = st.radio("Choose a document", ["Sample PDF", "Upload PDF"])
    file = st.file_uploader("PDF file (up to 25 MB)", type="pdf") if mode == "Upload PDF" else None
    if mode == "Sample PDF":
        data, name = SAMPLE.read_bytes(), SAMPLE.name
        st.caption("Fictional community library project — two pages")
        st.download_button("Download sample PDF", data, file_name=name, mime="application/pdf")
    elif file is not None and file.size <= MAX_BYTES:
        data, name = file.getvalue(), file.name
    else:
        data, name = None, None
        if file is not None:
            st.error("PDF must be 25 MB or smaller.")
    fingerprint = hashlib.sha256(data).hexdigest() if data else None
    if st.session_state.get("fingerprint") != fingerprint:
        st.session_state.pop("doc", None)
        st.session_state.pop("results", None)
        st.session_state["fingerprint"] = fingerprint
    if st.button("Build index", disabled=data is None, type="primary", use_container_width=True):
        st.session_state.pop("doc", None)
        st.session_state.pop("results", None)
        with st.spinner("Extracting text and building semantic index. The first run downloads the model."):
            try:
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / "document.pdf"
                    path.write_bytes(data)
                    st.session_state["doc"] = build_index(str(path))
            except ValueError as exc:
                st.error(str(exc))
            except Exception:
                st.error("Indexing failed. Please retry or try a smaller PDF.")
    doc = st.session_state.get("doc")
    if doc:
        st.success(f"Indexed {name}")
        st.metric("PDF pages", doc.page_count)
        st.metric("Text chunks", len(doc.chunks))
    if st.button("Clear index", use_container_width=True):
        st.session_state.pop("doc", None)
        st.session_state.pop("results", None)
        st.rerun()
    st.divider()
    st.caption(f"Embeddings: {EMBEDDING_MODEL.split('/')[-1]} · FAISS cosine similarity")
    st.link_button("Original GitHub project", "https://github.com/saipramod149/Gemini_RAG_Project")
    st.link_button("My portfolio", "https://saipramod149.github.io/")

st.subheader("Ask a question")
with st.form("query"):
    question = st.text_input("Question", placeholder="What is the project budget?", max_chars=1500)
    k = st.slider("Number of results", 1, 5, 3)
    submitted = st.form_submit_button("Find relevant passages", type="primary", disabled=doc is None)
if doc is None:
    st.info("Select a document and click Build index to begin.")
elif submitted:
    st.session_state.pop("results", None)
    try:
        with st.spinner("Searching the indexed passages…"):
            st.session_state["results"] = (question, retrieve(doc, question, k))
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        st.error("Retrieval failed. Try rebuilding the index.")

if doc and st.session_state.get("results"):
    asked, matches = st.session_state["results"]
    st.subheader("Retrieved evidence")
    st.caption(f"Question: {asked}")
    st.caption("Passages are ranked by semantic similarity, not accuracy. No AI-generated answer is shown.")
    for i, match in enumerate(matches, 1):
        with st.expander(f"Source {i} · PDF page {match.chunk.page} · Similarity {match.score:.3f}", expanded=i==1):
            st.text(match.chunk.text)
