import io
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rag  # noqa: E402


def make_pdf(pages):
    reportlab = pytest.importorskip("reportlab.pdfgen.canvas")
    buf = io.BytesIO()
    c = reportlab.Canvas(buf)
    for text in pages:
        c.drawString(72, 720, text)
        c.showPage()
    c.save()
    buf.seek(0)
    return buf


def test_extract_text_from_multiple_pdfs():
    a = make_pdf(["Invoices are due in 30 days.", "Late fees are 2 percent."])
    b = make_pdf(["Support hours are 9 to 5."])
    text = rag.extract_pdf_text([a, b])
    assert "Invoices are due in 30 days." in text
    assert "Late fees are 2 percent." in text
    assert "Support hours are 9 to 5." in text


def test_extract_text_handles_blank_pages():
    assert rag.extract_pdf_text([make_pdf([""])]) == ""


def test_build_messages_includes_context_history_and_question():
    msgs = rag.build_messages(
        "When are invoices due?",
        ["Invoices are due in 30 days."],
        history=[("user", "hi"), ("assistant", "hello")],
    )
    assert msgs[0]["role"] == "system"
    assert [m["role"] for m in msgs[1:3]] == ["user", "assistant"]
    assert "Invoices are due in 30 days." in msgs[-1]["content"]
    assert msgs[-1]["content"].endswith("Question: When are invoices due?")


def test_build_messages_truncates_long_history():
    history = [("user", f"q{i}") if i % 2 == 0 else ("assistant", f"a{i}") for i in range(20)]
    msgs = rag.build_messages("q", ["c"], history)
    assert len(msgs) == 1 + 6 + 1


def test_answer_question_uses_retrieved_chunks():
    class FakeStore:
        def similarity_search(self, q, k):
            return [SimpleNamespace(page_content="Invoices are due in 30 days.")]

    captured = {}

    class FakeClient:
        def chat_completion(self, messages, **kwargs):
            captured["messages"] = messages
            captured["kwargs"] = kwargs
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=" 30 days. "))])

    answer, sources = rag.answer_question("When?", FakeStore(), client=FakeClient(), model="test/model")
    assert answer == "30 days."
    assert sources == ["Invoices are due in 30 days."]
    assert captured["kwargs"]["model"] == "test/model"
    assert "Invoices are due in 30 days." in captured["messages"][-1]["content"]


def test_hf_token_env_fallback(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGINGFACEHUB_API_TOKEN", "legacy")
    assert rag.get_hf_token() == "legacy"
    monkeypatch.setenv("HF_TOKEN", "new")
    assert rag.get_hf_token() == "new"
