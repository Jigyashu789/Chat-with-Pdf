"""Core retrieval-augmented generation (RAG) pipeline for Chat with PDFs.

Kept free of Streamlit so it can be tested and reused from a notebook or CLI.
Heavy dependencies (sentence-transformers, FAISS, Hugging Face) are imported
lazily so the lightweight parts (PDF parsing, chunking, prompt building) can be
unit-tested without downloading models.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from collections.abc import Iterable
from typing import BinaryIO

DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_LLM_BACKEND = os.getenv("LLM_BACKEND", "api")  # "api" or "local"
DEFAULT_API_MODEL = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
DEFAULT_LOCAL_MODEL = os.getenv("LOCAL_MODEL_ID", "google/flan-t5-base")

SYSTEM_PROMPT = (
    "You answer questions using ONLY the context taken from the user's PDFs. "
    "If the answer is not in the context, say you could not find it in the documents. "
    "Be concise and cite sources in the form [file, page N]."
)


@dataclass
class Chunk:
    """A piece of text with the place it came from."""

    text: str
    source: str
    page: int
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"{self.source}, page {self.page}"


# --------------------------------------------------------------------------- #
# 1. Ingestion
# --------------------------------------------------------------------------- #
def extract_pages(pdf_file: BinaryIO, name: str | None = None) -> list[Chunk]:
    """Extract text page by page, keeping file name and page number."""
    from pypdf import PdfReader

    name = name or getattr(pdf_file, "name", "document.pdf")
    reader = PdfReader(pdf_file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:  # skip blank / image-only pages
            pages.append(Chunk(text=text, source=os.path.basename(name), page=i))
    return pages


def split_pages(
    pages: Iterable[Chunk], chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[Chunk]:
    """Split pages into overlapping chunks without losing their citation."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for page in pages:
        for piece in splitter.split_text(page.text):
            chunks.append(Chunk(text=piece, source=page.source, page=page.page))
    return chunks


# --------------------------------------------------------------------------- #
# 2. Indexing & retrieval
# --------------------------------------------------------------------------- #
class VectorIndex:
    """Thin wrapper around a FAISS cosine-similarity index."""

    def __init__(self, embedding_model: str = DEFAULT_EMBEDDING_MODEL, encoder=None):
        if encoder is None:  # pass a pre-loaded encoder to avoid reloading it
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(embedding_model)
        self.encoder = encoder
        self.index = None
        self.chunks: list[Chunk] = []

    def _embed(self, texts: list[str]):
        return self.encoder.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")

    def add(self, chunks: list[Chunk]) -> None:
        import faiss

        if not chunks:
            return
        vectors = self._embed([c.text for c in chunks])
        if self.index is None:
            # Inner product on normalised vectors == cosine similarity
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.index is None or not self.chunks:
            return []
        scores, ids = self.index.search(self._embed([query]), min(k, len(self.chunks)))
        return [
            (self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1
        ]


# --------------------------------------------------------------------------- #
# 3. Generation
# --------------------------------------------------------------------------- #
def build_prompt(question: str, contexts: list[Chunk]) -> str:
    """Format retrieved chunks and the question into one prompt."""
    blocks = [f"[{c.citation}]\n{c.text}" for c in contexts]
    context = "\n\n---\n\n".join(blocks) if blocks else "(no relevant context found)"
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


class Generator:
    """Generates answers with either the Hugging Face Inference API or a local model."""

    def __init__(self, backend: str = DEFAULT_LLM_BACKEND, model_id: str | None = None):
        self.backend = backend
        if backend == "api":
            from huggingface_hub import InferenceClient

            self.model_id = model_id or DEFAULT_API_MODEL
            self.client = InferenceClient(
                model=self.model_id, token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
            )
        elif backend == "local":
            from transformers import pipeline

            self.model_id = model_id or DEFAULT_LOCAL_MODEL
            self.pipe = pipeline("text2text-generation", model=self.model_id)
        else:
            raise ValueError(f"Unknown backend: {backend!r} (use 'api' or 'local')")

    def generate(self, prompt: str, max_new_tokens: int = 384) -> str:
        if self.backend == "api":
            response = self.client.chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_new_tokens,
                temperature=0.2,
            )
            return response.choices[0].message.content.strip()
        # Flan-T5 is instruction-tuned but has no system role, so prepend it.
        out = self.pipe(f"{SYSTEM_PROMPT}\n\n{prompt}", max_new_tokens=max_new_tokens)
        return out[0]["generated_text"].strip()


@dataclass
class Answer:
    text: str
    sources: list[tuple[Chunk, float]]


def answer_question(
    question: str, index: VectorIndex, generator: Generator, k: int = 4
) -> Answer:
    hits = index.search(question, k=k)
    prompt = build_prompt(question, [c for c, _ in hits])
    return Answer(text=generator.generate(prompt), sources=hits)
