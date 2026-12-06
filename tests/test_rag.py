"""Fast unit tests: no model downloads needed (a tiny fake encoder stands in)."""

import numpy as np
import pytest

import rag


class FakeEncoder:
    """Bag-of-words hashing encoder, deterministic and offline."""

    dim = 64

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, sum(map(ord, word)) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def test_citation_format():
    assert rag.Chunk("x", "report.pdf", 3).citation == "report.pdf, page 3"


def test_split_keeps_source_and_page():
    page = rag.Chunk("word " * 600, "a.pdf", 7)
    chunks = rag.split_pages([page], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.source == "a.pdf" and c.page == 7 for c in chunks)
    assert all(len(c.text) <= 200 for c in chunks)


def test_split_rejects_bad_overlap():
    with pytest.raises(ValueError):
        rag.split_pages([], chunk_size=100, chunk_overlap=100)


def test_prompt_contains_context_and_question():
    prompt = rag.build_prompt("What is FAISS?", [rag.Chunk("FAISS is a library", "f.pdf", 1)])
    assert "[f.pdf, page 1]" in prompt and "What is FAISS?" in prompt


def test_prompt_without_context():
    assert "no relevant context" in rag.build_prompt("q", [])


def test_index_returns_most_relevant_chunk():
    index = rag.VectorIndex(encoder=FakeEncoder())
    index.add([
        rag.Chunk("the cat sat on the mat", "pets.pdf", 1),
        rag.Chunk("quarterly revenue grew ten percent", "finance.pdf", 4),
    ])
    best, score = index.search("revenue growth this quarter", k=1)[0]
    assert best.source == "finance.pdf" and score > 0


def test_empty_index_search():
    assert rag.VectorIndex(encoder=FakeEncoder()).search("anything") == []


def test_answer_question_uses_retrieved_context():
    class EchoGenerator:
        def generate(self, prompt):
            return prompt

    index = rag.VectorIndex(encoder=FakeEncoder())
    index.add([rag.Chunk("streamlit builds data apps", "docs.pdf", 2)])
    answer = rag.answer_question("what does streamlit build", index, EchoGenerator(), k=1)
    assert "docs.pdf, page 2" in answer.text
    assert answer.sources[0][0].page == 2
