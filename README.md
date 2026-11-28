# 🤖 RAG Bot — PDF Question-Answering Assistant

A Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **LangChain**, **FAISS** and **Groq-hosted LLMs**. Upload one or more PDFs, ask questions in natural language (English, Hindi or Hinglish), and get streamed answers grounded in your documents, with page-level source citations.

---

## 📌 Project status

### ✅ Done

**Phase 0 — Core app**
- [x] Multi-PDF upload, chunking and local embeddings (`all-MiniLM-L6-v2`)
- [x] In-memory FAISS index with top-k retrieval
- [x] History-aware retriever (follow-up questions work)
- [x] Source citations (file, page, snippet)
- [x] Light / Dark theme, stats cards, chat export, Clear / Reset controls
- [x] Safe API-key handling (server `.env`, or bring-your-own key)

**Phase 1 — Quality, testing and DevOps**
- [x] Token-by-token streaming answers
- [x] MMR retrieval (relevant *and* diverse chunks)
- [x] Fixed: citations showed 0-indexed pages; duplicate sources collapsed
- [x] Fixed: sidebar settings (model / temperature / k) now apply without re-processing PDFs
- [x] Chat history trimmed to save free-tier tokens
- [x] Friendly errors (rate limit, bad key, retired model)
- [x] Unit tests (pytest + coverage) and lint (ruff)
- [x] Dockerfile (CPU-only PyTorch, non-root, healthcheck) and docker-compose
- [x] GitHub Actions CI: lint → tests → Docker build
- [x] Security scans on every PR: Semgrep (SAST) and TruffleHog (secrets)

**Phase 2 — Chat experience**
- [x] Replies in the user's language (Hindi / Hinglish / English)
- [x] Auto document summary after processing
- [x] Suggested starter questions (click to ask)
- [x] 👍 / 👎 feedback on every answer
- [x] 🔄 Regenerate the last answer
- [x] Every interaction logged to SQLite (question, answer, model, latency, sources, feedback)

### 🚧 Next up
- [ ] Persistent chat history (resume old conversations)
- [ ] Edit a previous question and re-run
- [ ] Analytics dashboard page (latency trends, top topics, unanswered questions, feedback ratio)
- [ ] Hybrid search (BM25 + vectors) with a local cross-encoder reranker
- [ ] RAGAS-style evaluation set that runs in CI

### 📋 Planned
- [ ] Click a source → open the PDF page with the passage highlighted
- [ ] Per-document filter ("answer only from this file")
- [ ] `.docx`, `.txt`, web URL ingestion; OCR for scanned PDFs
- [ ] FastAPI backend + separate frontend
- [ ] Persistent vector DB (Qdrant / pgvector) and background ingestion jobs
- [ ] Authentication, per-user document collections, rate limiting
- [ ] Prompt-injection defence and PII masking
- [ ] Monitoring: Prometheus + Grafana, Langfuse tracing
- [ ] Kubernetes manifests / Helm chart and automated CD
- [ ] Fallback models (Ollama) and answer caching

---

## How it works

```
Upload PDF → PyPDFLoader → RecursiveCharacterTextSplitter → HuggingFace embeddings → FAISS index
                                                                                        │
Question → history-aware query rewrite → MMR retrieval (top-k) → Groq LLM (streamed) → answer + sources
                                                                                        │
                                                          SQLite log (latency, feedback) ◄┘
```

## Tech stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain (`langchain`, `langchain-classic`, `langchain-core`, `langchain-text-splitters`) |
| LLM | Groq-hosted models (GPT-OSS 20B/120B, Llama 3.3 70B) |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` (local, free) |
| Vector store | FAISS (in-memory) |
| Analytics log | SQLite (standard library) |
| PDF parsing | `pypdf` via `PyPDFLoader` |
| Testing / lint | pytest, pytest-cov, ruff |
| DevOps | Docker, docker-compose, GitHub Actions, Semgrep, TruffleHog |

## Project structure

```
├── app.py                    # Streamlit UI and orchestration
├── requirements.txt          # Runtime dependencies
├── requirements-dev.txt      # Test / lint dependencies
├── pyproject.toml            # ruff + pytest config
├── Dockerfile / docker-compose.yml
├── .github/workflows/ci.yml  # Lint → test → Docker build
├── src/
│   ├── document_loader.py    # PDF → chunks
│   ├── vectorstore.py        # chunks → FAISS (+ save/load helpers)
│   ├── rag_chain.py          # MMR retriever + Groq LLM chain
│   ├── chat_features.py      # document summary + suggested questions
│   ├── analytics_db.py       # SQLite interaction + feedback log
│   └── utils.py              # source formatting, history trimming, error messages
└── tests/                    # pytest suite
```

## Run locally

Prerequisites: Python 3.10+ and a free [Groq API key](https://console.groq.com).

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env
streamlit run app.py
```

Run the checks:

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

Run with Docker:

```bash
docker compose up --build        # app on http://localhost:8501 (reads .env)
```

## Configuration

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq API key from console.groq.com |
| `ANALYTICS_DB` | No | Path of the SQLite log (default `data/analytics.db`) |

Model, temperature, chunk size/overlap and retrieval `k` are adjustable live from the sidebar.

## Usage

1. Upload one or more PDFs and click **🚀 Process documents**.
2. Read the auto summary, or click one of the suggested questions.
3. Ask anything in your own language; answers stream in with expandable source excerpts.
4. Rate answers with 👍 / 👎, or click **🔄 Regenerate**.
5. **🧹 Clear chat** keeps the documents; **♻️ Reset all** removes them. **⬇️ Download chat** saves a transcript.

## Deploying to Streamlit Community Cloud

1. Push the repo to GitHub (`.env` is gitignored).
2. On [share.streamlit.io](https://share.streamlit.io) create a new app with `app.py` as the main file.
3. Add `GROQ_API_KEY = "your_key_here"` under **Advanced settings → Secrets**.

Note: free hosting has an ephemeral disk, so the SQLite log and any saved index reset on restart.

## Security notes

- The Groq key lives only in `.env` (local) or the platform's secrets panel — never in code or the UI.
- Never commit `.env`. TruffleHog runs on every pull request to catch leaked secrets.
- Without a server-side key, every visitor is asked to paste their own key.

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `No module named 'langchain.chains'` | LangChain 1.0 moved legacy chains | Already handled: code imports from `langchain_classic` |
| Rate-limit message | Groq free-tier limit | Wait a minute or pick a smaller model |
| `No readable text found in this PDF` | Scanned / image-only PDF | OCR it first (OCR support is planned) |
| Slow first upload | Embedding model downloads once | Cached afterwards (baked into the Docker image) |
| No summary / suggestions shown | The extra summary call failed (e.g. rate limit) | Chat still works; re-process the documents |
| Colors look off | Stale browser CSS | Hard refresh (Ctrl/Cmd+Shift+R) |