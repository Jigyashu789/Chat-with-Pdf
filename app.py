"""Streamlit front end for Chat with PDFs (RAG over multiple documents)."""

import streamlit as st
from dotenv import load_dotenv

import rag

load_dotenv()
st.set_page_config(page_title="Chat with multiple PDFs", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model…")
def get_encoder(model_name: str):
    # Caching the encoder avoids reloading it on every Streamlit rerun.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner="Loading language model…")
def get_generator(backend: str, model_id: str) -> rag.Generator:
    return rag.Generator(backend=backend, model_id=model_id)


def build_index(files, chunk_size: int, overlap: int) -> tuple[rag.VectorIndex, int, int]:
    pages = []
    for f in files:
        pages.extend(rag.extract_pages(f, f.name))
    chunks = rag.split_pages(pages, chunk_size=chunk_size, chunk_overlap=overlap)

    index = rag.VectorIndex(encoder=get_encoder(rag.DEFAULT_EMBEDDING_MODEL))
    index.add(chunks)
    return index, len(pages), len(chunks)


# ------------------------------- session state ------------------------------ #
st.session_state.setdefault("index", None)
st.session_state.setdefault("messages", [])

# ---------------------------------- sidebar --------------------------------- #
with st.sidebar:
    st.header("📄 Your documents")
    files = st.file_uploader("Upload one or more PDFs", type="pdf", accept_multiple_files=True)

    with st.expander("Settings"):
        backend = st.radio(
            "LLM backend",
            ["api", "local"],
            index=0 if rag.DEFAULT_LLM_BACKEND == "api" else 1,
            help="api = Hugging Face Inference API (needs HUGGINGFACEHUB_API_TOKEN); "
            "local = run Flan-T5 on your machine.",
        )
        default_model = rag.DEFAULT_API_MODEL if backend == "api" else rag.DEFAULT_LOCAL_MODEL
        model_id = st.text_input("Model", value=default_model)
        chunk_size = st.slider("Chunk size (characters)", 300, 2000, 1000, 100)
        overlap = st.slider("Chunk overlap", 0, 400, 150, 50)
        top_k = st.slider("Chunks retrieved per question (k)", 1, 10, 4)

    if st.button("Process", type="primary", disabled=not files):
        with st.spinner("Reading, chunking and embedding…"):
            index, n_pages, n_chunks = build_index(files, chunk_size, overlap)
        if n_chunks == 0:
            st.error("No text found. Scanned PDFs need OCR first.")
        else:
            st.session_state.index = index
            st.session_state.messages = []
            st.success(f"Indexed {len(files)} file(s): {n_pages} pages → {n_chunks} chunks.")

    if st.button("Clear chat"):
        st.session_state.messages = []

# ----------------------------------- chat ----------------------------------- #
st.title("📚 Chat with multiple PDFs")
st.caption("Retrieval-augmented generation with sentence-transformers, FAISS and Hugging Face.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your documents")
if question:
    if st.session_state.index is None:
        st.warning("Upload PDFs and click **Process** first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking…"):
                generator = get_generator(backend, model_id)
                result = rag.answer_question(question, st.session_state.index, generator, k=top_k)
        except Exception as exc:  # noqa: BLE001 - show any API / model error in the UI
            st.error(f"Could not generate an answer: {exc}")
            st.stop()
        st.markdown(result.text)
        with st.expander("Sources"):
            for chunk, score in result.sources:
                st.markdown(f"**{chunk.citation}** · similarity {score:.2f}")
                st.caption(chunk.text[:400] + ("…" if len(chunk.text) > 400 else ""))

    st.session_state.messages.append({"role": "assistant", "content": result.text})
