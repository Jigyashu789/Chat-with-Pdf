# 📚 Chat with Multiple PDFs: a RAG App

[![tests](https://github.com/Jigyashu789/Chat-with-Pdf/actions/workflows/tests.yml/badge.svg)](https://github.com/Jigyashu789/Chat-with-Pdf/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Upload any number of PDFs and ask questions about them in plain English. The app finds the
most relevant passages with **semantic search (sentence-transformers + FAISS)** and has an LLM
answer **only from those passages**. Every answer comes with **citations to the file and page**
it came from.

## How it works

```
 PDFs ──► pypdf (page by page) ──► recursive chunking (size / overlap)
                                          │
                                          ▼
                     sentence-transformers embeddings (all-MiniLM-L6-v2)
                                          │
                                          ▼
                      FAISS IndexFlatIP (cosine similarity on normalised vectors)
                                          │
 question ──► embed ──► top-k chunks ─────┘
                           │
                           ▼
     prompt = system rules + cited context + question ──► LLM ──► answer + [file, page] sources
```

| Stage | Choice | Why |
|---|---|---|
| Parsing | `pypdf`, page by page | keeps the page number so answers can be cited |
| Chunking | `RecursiveCharacterTextSplitter` (1000 / 150 by default, adjustable in the UI) | splits on paragraphs → lines → sentences, so it rarely cuts a sentence in half |
| Embeddings | `all-MiniLM-L6-v2` (384-dim) | small, fast on CPU, strong for semantic search |
| Vector store | FAISS `IndexFlatIP` + normalised vectors | exact cosine search; fast enough for thousands of chunks |
| Generation | Hugging Face Inference API (`Qwen2.5-7B-Instruct` by default) **or** local `flan-t5-base` | free hosted option plus a fully offline option |
| Grounding | system prompt tells the model to answer only from context and say when it can't | fewer hallucinations |

## Features

- Multi-PDF upload; skips blank or image-only pages and warns if no text was found
- Source citations with similarity scores for every answer
- Adjustable chunk size, overlap and top-k, so you can see how retrieval settings change answers
- Two LLM backends: hosted (`api`) or local (`local`), set by an env var or in the sidebar
- Models are cached with `st.cache_resource`, so they load once instead of on every rerun
- Core logic (`rag.py`) is separate from the UI (`app.py`) and unit-tested in CI with a fake
  encoder, so tests run in seconds with no model downloads

## Quick start

```bash
git clone https://github.com/Jigyashu789/Chat-with-Pdf.git
cd Chat-with-Pdf
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # add requirements-local.txt for the offline backend
cp .env.example .env                     # then paste your Hugging Face token
streamlit run app.py
```

Open the app, upload PDFs in the sidebar, click **Process**, and start asking questions.

### Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `HUGGINGFACEHUB_API_TOKEN` | none | needed for the `api` backend |
| `LLM_BACKEND` | `api` | `api` or `local` |
| `HF_MODEL_ID` | `Qwen/Qwen2.5-7B-Instruct` | any chat model served by HF Inference |
| `LOCAL_MODEL_ID` | `google/flan-t5-base` | seq2seq model for the offline backend |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | embedding model |

## Project structure

```
├── app.py                 # Streamlit UI: upload, settings, chat, sources
├── rag.py                 # ingestion → chunking → FAISS index → prompt → generation
├── tests/test_rag.py      # offline unit tests (fake encoder, no downloads)
├── requirements.txt       # hosted-LLM setup
├── requirements-local.txt # + transformers/torch for the offline Flan-T5 backend
└── .github/workflows/     # CI: ruff + pytest
```

## Run the tests

```bash
pip install pytest
pytest -q
```

## What I learned / design notes

- **Keep page metadata through chunking.** Splitting the whole document as one string loses
  the page numbers that make citations possible.
- **Normalise embeddings and use inner product.** On unit vectors this is the same as cosine
  similarity, and it lets FAISS use its simplest exact index.
- **Separate retrieval from generation.** It makes each part testable and lets you swap the LLM
  without touching the index.

## Limitations & next steps

- Scanned PDFs need OCR (e.g. Tesseract) before they can be indexed
- The index is in memory; persisting it (FAISS `write_index`) would avoid re-embedding
- Add a re-ranker (cross-encoder) and an evaluation set (e.g. RAGAS) to measure answer quality
- Multi-turn memory, so follow-up questions can refer to earlier answers

## License

MIT, see [LICENSE](LICENSE).
