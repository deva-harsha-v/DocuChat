# DocuChat — Local RAG Pipeline

Chat with your PDFs using a fully local RAG pipeline. No API keys. No internet. Everything runs on your machine.

**Stack:** Flask · ChromaDB · sentence-transformers · BM25 · Ollama (llama3.2)

---

## Setup

### 1. Install Ollama and pull the model
Download Ollama from https://ollama.com, then:
```bash
ollama pull llama3.2
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
python app.py
```

Open http://localhost:5000 in your browser.

---

## How it works

**Ingestion phase** (when you upload a PDF):
1. PDF text is extracted page-by-page using PyMuPDF
2. Text is split into sentence-aware overlapping chunks (no mid-word cuts), tagged with the page number they came from
3. Each chunk is embedded using `all-MiniLM-L6-v2` (runs locally, loaded once and shared across modules)
4. Embeddings + text stored in ChromaDB (persisted to `./chroma_db`, pinned to cosine distance)

**Query phase** (when you ask a question):
1. Question is embedded with the same model
2. **Hybrid search**: vector similarity runs independently of a full-corpus BM25 keyword search, then results are merged and re-ranked (60% vector / 40% keyword) — a strong keyword match can no longer be discarded just because it wasn't in the vector top-N
3. Top-5 chunks retrieved and re-ranked
4. Confidence score computed from cosine similarity distance (bounded 0-100%)
5. Chunks + question sent to Ollama (llama3.2) as context
6. Answer streamed token-by-token back to the UI via `/api/ask/stream`, with source attribution including page numbers

---

## Recent fixes
- **Real streaming**: `/api/ask/stream` streams tokens from Ollama as newline-delimited JSON, replacing the old non-streaming call that the README previously (incorrectly) described as streaming
- **Hybrid search bug**: BM25 now searches the full corpus instead of only the vector search's pre-filtered results
- **Sentence-aware chunking**: chunks no longer get cut mid-word/mid-sentence
- **Page-level source attribution**: answers cite which page(s) of a document they came from
- **Shared model/client singletons**: the embedding model and ChromaDB client are loaded once instead of duplicated across modules
- **Security**: `debug=False` in production, uploaded filenames are sanitized, document IDs are validated before deletion
- **Theme**: restyled to an "Aurora Blossom" palette (deep navy → teal → pink gradient)

---

## Features
- Upload multiple PDFs and query across all of them
- Filter queries to a specific document
- Confidence score per answer (based on retrieval similarity)
- Hybrid BM25 + semantic search over the full corpus
- Page-level source citations
- Delete documents from the index
- Drag & drop upload
- Streaming responses
- 100% offline — zero API costs

---

## Resume bullet points

> **DocuChat — RAG-powered document Q&A** · [github link]
> *Full-Stack AI · Flask, ChromaDB, sentence-transformers, BM25, Ollama*
> — Built end-to-end local RAG pipeline with hybrid BM25 + semantic search over the full corpus; re-ranks top-k chunks before LLM generation, achieving higher answer relevance than pure vector retrieval
> — Zero-API-cost architecture using Ollama (llama3.2) + sentence-transformers; supports multi-doc querying with per-source/page filtering, confidence scoring from cosine similarity distances, and token-level streaming responses

---

## Project structure
```
docuchat/
├── app.py              # Flask API (upload, ask, ask/stream, status endpoints)
├── requirements.txt
├── rag/
│   ├── shared.py       # Shared embedding model + ChromaDB client/collection singletons
│   ├── ingest.py       # PDF extraction, sentence-aware chunking, embedding, ChromaDB storage
│   └── retriever.py    # Hybrid search, Ollama LLM call (streaming + non-streaming), confidence scoring
├── templates/
│   └── index.html      # Full chat UI (drag-drop upload, streaming chat, source display) — Aurora Blossom theme
├── uploads/            # Uploaded PDFs (auto-created)
└── chroma_db/          # Vector store (auto-created)
```
