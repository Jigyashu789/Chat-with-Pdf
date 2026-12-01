"""Core retrieval-augmented generation helpers for the Chat with PDFs app.

Kept free of Streamlit so the pieces can be tested on their own.
Heavy dependencies (embeddings, FAISS, Hugging Face client) are imported
lazily inside the functions that need them.
"""
from __future__ import annotations

import os
from typing import Iterable, List, Sequence

from pypdf import PdfReader

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM_PROMPT = (
    "You answer questions about the user's documents. Use only the provided "
    "context. If the answer is not in the context, say you don't know."
)


def extract_pdf_text(pdf_files: Iterable) -> str:
    """Concatenate the text of every page of every PDF (paths or file-like objects)."""
    parts: List[str] = []
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page in reader.pages:
            # extract_text() can return None/"" for scanned pages
            parts.append(page.extract_text() or "")
    return "\n".join(parts).strip()


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks for embedding."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)


def build_vectorstore(chunks: Sequence[str], model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Embed chunks locally with sentence-transformers and index them in FAISS."""
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return FAISS.from_texts(texts=list(chunks), embedding=embeddings)


def build_messages(question: str, context_chunks: Sequence[str], history: Sequence[tuple] = ()) -> list:
    """Build chat messages: system prompt, recent history, then context + question."""
    context = "\n\n---\n\n".join(context_chunks) if context_chunks else "(no relevant context found)"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for role, content in list(history)[-6:]:  # last 3 exchanges keep follow-ups working
        messages.append({"role": "user" if role == "user" else "assistant", "content": content})
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    return messages


def get_hf_token() -> str | None:
    return os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")


def answer_question(question: str, vectorstore, history: Sequence[tuple] = (), k: int = 4,
                    client=None, model: str | None = None) -> tuple[str, List[str]]:
    """Retrieve the top-k chunks and ask the LLM. Returns (answer, source_chunks)."""
    docs = vectorstore.similarity_search(question, k=k)
    sources = [d.page_content for d in docs]
    messages = build_messages(question, sources, history)

    if client is None:
        from huggingface_hub import InferenceClient

        client = InferenceClient(token=get_hf_token())
    response = client.chat_completion(
        messages,
        model=model or os.getenv("HF_MODEL", DEFAULT_LLM),
        max_tokens=512,
        temperature=0.3,
    )
    return response.choices[0].message.content.strip(), sources
