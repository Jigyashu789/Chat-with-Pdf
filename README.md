# Chat with Multiple PDFs

A Streamlit app that lets you upload several PDFs and ask questions about them. It uses retrieval-augmented generation (RAG): text is split into chunks, embedded locally, indexed in FAISS, and the most relevant chunks are sent to an LLM on the Hugging Face Inference API to write the answer.

## Features

- Upload and index multiple PDFs at once
- Local embeddings with `sentence-transformers/all-MiniLM-L6-v2` (no API cost for indexing)
- FAISS vector search over overlapping text chunks
- Chat interface with follow-up questions (recent history is sent with each question)
- "Sources" panel showing which chunks the answer came from
- Clear messages for empty uploads, scanned PDFs without text, and API errors

## How it works

```
PDFs ─► pypdf text extraction ─► RecursiveCharacterTextSplitter ─► MiniLM embeddings ─► FAISS
                                                                                         │
question ─────────────────────────────────────────────► similarity search (top 4) ◄──────┘
                                                                   │
                                                   Hugging Face chat model ─► answer + sources
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your Hugging Face token
streamlit run app.py
```

Create a token at https://huggingface.co/settings/tokens (a fine-grained token with "Make calls to Inference Providers" is enough).

### Configuration

| Variable | Purpose | Default |
|---|---|---|
| `HF_TOKEN` | Hugging Face token (`HUGGINGFACEHUB_API_TOKEN` also works) | none |
| `HF_MODEL` | Chat model used for answers | `Qwen/Qwen2.5-7B-Instruct` |

## Project structure

```
app.py            Streamlit UI
rag.py            PDF extraction, chunking, vector store and LLM call
tests/            pytest suite (runs offline)
requirements.txt
```

## Tests

```bash
pip install pytest reportlab
pytest
```

## Limitations

- Scanned PDFs need OCR before their text can be extracted.
- The vector index lives in memory and is rebuilt when you click Process.

## License

MIT
