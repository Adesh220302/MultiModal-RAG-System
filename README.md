<div align="center">

# 🧠 MultiModal RAG System

**Answer questions from any PDF — text, tables, charts, images — with zero hallucination.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Groq](https://img.shields.io/badge/LLM-Groq%20%2F%20Mistral-ff6b6b?style=flat-square)](https://console.groq.com)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange?style=flat-square)](https://trychroma.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## 📖 What Is This?

A **production-ready Retrieval-Augmented Generation (RAG)** system that:

- 📄 Accepts any PDF (digital, scanned, or mixed)
- 🔍 Extracts **text**, **tables**, **charts**, and **images** from every page
- 🧠 Answers natural language questions **strictly from the document**
- 📌 Returns the **exact page number and source type** for every fact
- 🚫 Never guesses — returns *"Not available in the document."* if info is missing

Built entirely with **free and open-source tools**. No paid vector database. No proprietary embeddings.

---

## 🗺️ Full System Flow

> Read this once — you will understand the entire system.

```
╔══════════════════════════════════════════════════════════════════╗
║                     INGESTION PIPELINE                           ║
║                   (runs once per document)                       ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  📄 PDF File                                                     ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 1 — PDF Loader  (ingestion/pdf_loader.py)     │        ║
║  │                                                     │        ║
║  │  • Opens PDF with PyMuPDF                           │        ║
║  │  • Loops through every page                         │        ║
║  │  • If page has no text → routes to OCR              │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 2 — OCR Service  (ingestion/ocr_service.py)   │        ║
║  │                                                     │        ║
║  │  • Only runs on scanned / image-only pages          │        ║
║  │  • Renders page → PNG image at 150 DPI              │        ║
║  │  • Runs Tesseract OCR → extracts text               │        ║
║  │  • Saves to temp dir (Windows-safe)                 │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 3 — Multi-Modal Extraction (per page)         │        ║
║  │                                                     │        ║
║  │   ┌──────────┐  ┌──────────┐  ┌────────┐  ┌─────┐ │        ║
║  │   │   TEXT   │  │  TABLES  │  │ CHARTS │  │ IMG │ │        ║
║  │   │          │  │          │  │        │  │     │ │        ║
║  │   │ Headings │  │pdfplumber│  │ OCR on │  │ Min │ │        ║
║  │   │ Sections │  │→ JSON    │  │ image  │  │100px│ │        ║
║  │   │ Paragraphs│ │ headers  │  │ labels │  │ OCR │ │        ║
║  │   │          │  │ + rows   │  │        │  │ cap │ │        ║
║  │   └──────────┘  └──────────┘  └────────┘  └─────┘ │        ║
║  │                                                     │        ║
║  │  → table_parser.py  · image_extractor.py            │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 4 — Chunking & Normalization                  │        ║
║  │                                                     │        ║
║  │  Text   → text_chunker.py                          │        ║
║  │    • Split into 512-char overlapping chunks         │        ║
║  │    • 64-char overlap between chunks                 │        ║
║  │    • Preserves page + section metadata              │        ║
║  │                                                     │        ║
║  │  Tables → table_processor.py                       │        ║
║  │    • JSON table → embeddable text summary           │        ║
║  │    • Markdown table stored for LLM context          │        ║
║  │    • Content hash → unique chunk ID                 │        ║
║  │                                                     │        ║
║  │  Charts/Images → chart_processor.py                │        ║
║  │    • Caption becomes embeddable content             │        ║
║  │    • Values stored in metadata                      │        ║
║  │    • Content hash → unique chunk ID                 │        ║
║  │                                                     │        ║
║  │  Every chunk has:                                   │        ║
║  │    chunk_id · content · modality · page · section   │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 5 — Embedding Generation                      │        ║
║  │           (embeddings/embedding_model.py)           │        ║
║  │                                                     │        ║
║  │  • Model: all-MiniLM-L6-v2 (free, HuggingFace)     │        ║
║  │  • Every chunk → 384-dimensional float vector       │        ║
║  │  • Batched processing (fast, efficient)             │        ║
║  │  • Same model used for query embedding at query time│        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 6 — Vector Database Storage                   │        ║
║  │           (vectorstore/chroma_store.py)             │        ║
║  │                                                     │        ║
║  │  • ChromaDB persistent local database               │        ║
║  │  • Stores: embedding + content + metadata           │        ║
║  │  • Cosine similarity index (HNSW)                   │        ║
║  │  • Upsert-safe: re-ingestion never creates dupes    │        ║
║  │  • Saved to: data/chroma_db/                        │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 7 — BM25 Keyword Index Built                  │        ║
║  │           (retrieval/hybrid_retriever.py)           │        ║
║  │                                                     │        ║
║  │  • All chunks loaded from ChromaDB                  │        ║
║  │  • BM25Okapi index built for keyword search         │        ║
║  │  • Great for: exact numbers, names, codes, dates    │        ║
║  │  • Rebuilt automatically after each ingestion       │        ║
║  └─────────────────────────────────────────────────────┘        ║
║                                                                  ║
║  ✅ INGESTION COMPLETE — document is indexed and ready           ║
╚══════════════════════════════════════════════════════════════════╝


╔══════════════════════════════════════════════════════════════════╗
║                      QUERY PIPELINE                              ║
║                   (runs on every question)                       ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  💬 User Question: "What was Q3 revenue?"                        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 8 — Query Embedding                           │        ║
║  │                                                     │        ║
║  │  • Same all-MiniLM-L6-v2 model embeds the question  │        ║
║  │  • Produces 384-dim vector matching chunk space     │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 9 — Hybrid Retrieval                          │        ║
║  │           (retrieval/hybrid_retriever.py)           │        ║
║  │                                                     │        ║
║  │  ┌──────────────────┐    ┌──────────────────┐      │        ║
║  │  │  Vector Search   │    │  BM25 Keyword    │      │        ║
║  │  │                  │    │  Search          │      │        ║
║  │  │ Query embedding  │    │ Query tokenized  │      │        ║
║  │  │ vs all chunks    │    │ vs BM25 index    │      │        ║
║  │  │ (cosine sim)     │    │ (exact terms)    │      │        ║
║  │  │ → top 10         │    │ → top 10         │      │        ║
║  │  └────────┬─────────┘    └────────┬─────────┘      │        ║
║  │           │                       │                 │        ║
║  │           └──────────┬────────────┘                 │        ║
║  │                      ▼                              │        ║
║  │          Reciprocal Rank Fusion (RRF)               │        ║
║  │          score = Σ 1 / (60 + rank)                  │        ║
║  │          → merged + deduplicated list               │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 10 — Cross-Encoder Re-Ranking                 │        ║
║  │            (retrieval/reranker.py)                  │        ║
║  │                                                     │        ║
║  │  • Model: ms-marco-MiniLM-L-6-v2                   │        ║
║  │  • Reads (question, chunk) together — more accurate │        ║
║  │  • Scores all 10 candidates                         │        ║
║  │  • Returns TOP 5 most relevant chunks               │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 11 — Context Builder                          │        ║
║  │            (rag/context_builder.py)                 │        ║
║  │                                                     │        ║
║  │  Each chunk formatted by modality:                  │        ║
║  │    TEXT   → shown as-is                             │        ║
║  │    TABLE  → rendered as markdown table              │        ║
║  │    CHART  → "Chart Description: ..."                │        ║
║  │    IMAGE  → "Image Caption: ..."                    │        ║
║  │                                                     │        ║
║  │  All chunks assembled into one context block        │        ║
║  │  Context capped at 5000 chars (token limit safe)    │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 12 — Grounded LLM Generation                  │        ║
║  │            (services/llm_service.py)                │        ║
║  │                                                     │        ║
║  │  Strict system prompt rules:                        │        ║
║  │    ✅ Answer ONLY from the provided context         │        ║
║  │    ✅ Do NOT use external knowledge                 │        ║
║  │    ✅ Do NOT guess or assume                        │        ║
║  │    ✅ If not in context → "Not available."          │        ║
║  │    ✅ Always cite the page number                   │        ║
║  │                                                     │        ║
║  │  temperature = 0.0  (deterministic, factual)        │        ║
║  │  max_tokens  = 1024                                 │        ║
║  │  Provider: Groq (llama-3.3-70b) or Mistral         │        ║
║  │  Retry: 3 attempts on API failure                   │        ║
║  └─────────────────────────────────────────────────────┘        ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────┐        ║
║  │  STEP 13 — Output: RAGResponse                      │        ║
║  │                                                     │        ║
║  │  {                                                  │        ║
║  │    answer:   "Revenue in Q3 was $4M, a 33%..."      │        ║
║  │    citations: [                                     │        ║
║  │      { page: 6, modality: TABLE, section: "Rev" }  │        ║
║  │      { page: 4, modality: TEXT,  section: "Fin" }  │        ║
║  │    ],                                               │        ║
║  │    supporting_context: ["Table with columns..."]   │        ║
║  │  }                                                  │        ║
║  └─────────────────────────────────────────────────────┘        ║
║                                                                  ║
║  ✅ QUERY COMPLETE — answer with page citations returned         ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 📁 Project Structure

```
multimodal_rag/
│
├── 📁 core/                        # Config & logging
│   ├── config.py                   # All settings, env vars, paths
│   └── logging.py                  # Rotating file + console logger
│
├── 📁 ingestion/                   # STEP 1–3: Extract from PDF
│   ├── pdf_loader.py               # Main entry — routes pages to extractors
│   ├── ocr_service.py              # Tesseract OCR for scanned pages
│   ├── table_parser.py             # pdfplumber → structured JSON tables
│   └── image_extractor.py         # Extract & caption embedded images
│
├── 📁 processing/                  # STEP 4: Convert assets → chunks
│   ├── text_chunker.py             # Sliding window sentence chunking
│   ├── table_processor.py          # Table JSON → embeddable chunk
│   └── chart_processor.py         # Image/chart → captioned chunk
│
├── 📁 embeddings/                  # STEP 5: Generate vectors
│   └── embedding_model.py         # all-MiniLM-L6-v2 singleton wrapper
│
├── 📁 vectorstore/                 # STEP 6: Persist vectors
│   └── chroma_store.py            # ChromaDB CRUD + vector search
│
├── 📁 retrieval/                   # STEP 9–10: Find relevant chunks
│   ├── hybrid_retriever.py         # Vector + BM25 → RRF fusion
│   └── reranker.py                 # Cross-encoder precision ranking
│
├── 📁 rag/                         # STEP 11–12: Build context & call LLM
│   ├── context_builder.py          # Format chunks by modality
│   └── rag_pipeline.py            # Full orchestrator (ingest + query)
│
├── 📁 services/                    # Public API layer
│   ├── llm_service.py              # Groq/Mistral API + strict prompt
│   └── query_service.py           # Clean ingest/ask interface
│
├── 📁 schema/                      # Typed data models
│   └── models.py                   # Pydantic schemas for all data
│
├── 📁 utils/                       # Helpers
│   ├── file_utils.py               # File I/O utilities
│   └── chunk_utils.py             # Chunk filtering, dedup, stats
│
├── 📁 data/
│   ├── uploads/                    # Put your PDFs here
│   └── chroma_db/                  # Auto-created vector index
│
├── 📁 logs/
│   └── rag_system.log             # Auto-created rotating log file
│
├── main.py                         # CLI entry point
├── app_ui.py                       # Gradio web UI entry point
├── requirements.txt
└── .env.example                    # Copy to .env and add your key
```

---

## ⚙️ Installation — Step by Step

### Prerequisites

| Requirement | Version | Check |
|---|---|---|
| Python | 3.10+ | `python --version` |
| Tesseract OCR | Any | `tesseract --version` |

### Install Tesseract OCR

```bash
# Ubuntu / Debian
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract

# Windows — download installer from:
# https://github.com/UB-Mannheim/tesseract/wiki
# Default installs to: C:\Program Files\Tesseract-OCR\
```

### Install Python dependencies

```bash
# 1. Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate          # Linux / macOS
venv\Scripts\activate             # Windows

# OR with conda
conda activate your_env_name

# 2. Install all dependencies
pip install -r requirements.txt
```

> ⏳ First run downloads ML models (~90MB). This happens once automatically.

### Configure API key

```bash
# Copy example config
cp .env.example .env
```

Open `.env` and fill in:

```env
# ── Required ──────────────────────────────────
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_key_here          # Get free at: https://console.groq.com
GROQ_MODEL=llama-3.3-70b-versatile

# ── Optional: Mistral instead of Groq ─────────
# LLM_PROVIDER=mistral
# MISTRAL_API_KEY=your_key_here
# MISTRAL_MODEL=mistral-small-latest

# ── Windows: Tesseract path ────────────────────
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

---

## 🚀 How to Run

### Option A — Web UI (recommended)

```bash
python app_ui.py
```

Browser opens automatically at **http://localhost:7860**

```
┌────────────────────────────────────────────────┐
│  1. Drag & drop your PDF on the left panel     │
│  2. Click "⚡ Ingest Document"                 │
│  3. Wait for ingestion (shows chunk counts)    │
│  4. Type your question on the right            │
│  5. Press Enter or click "🔍 Get Answer"       │
│  6. See answer + page citations below          │
└────────────────────────────────────────────────┘
```

---

### Option B — Interactive CLI

```bash
python main.py
```

```
📂 Enter path to PDF file: data\uploads\my_report.pdf
🆔 Document ID (press Enter to use filename): [Enter]

✅ Ingestion complete!
   Total chunks: 142

❓ Your question: What was the total revenue in FY2024?

💬 Answer:
The total revenue in FY2024 was ₹45,200 crore, representing a 23% 
increase over the previous year. Source: Page 6

📄 Sources:
   • Page 6 [TABLE] — Revenue Summary
   • Page 4 [TEXT]  — Financial Highlights
```

---

### Option C — Single command

```bash
# Ingest + ask in one shot
python main.py --pdf data/uploads/report.pdf --question "What is the profit margin?"

# Ingest only (no question)
python main.py --pdf data/uploads/report.pdf --ingest-only

# With custom document ID
python main.py --pdf data/uploads/report.pdf --doc-id fy2024 --question "Key risks?"
```

---

### Option D — Python API

```python
from services.query_service import QueryService

service = QueryService()

# Ingest a document
service.ingest_document("data/uploads/report.pdf", document_id="fy2024")

# Ask questions
response = service.ask("What was the revenue growth in Q3?")

print(response.answer)
print(response.citations)   # [Citation(page=6, modality=TABLE, ...)]
```

---

## 🔑 Getting a Free API Key

| Provider | Free Tier | Get Key |
|---|---|---|
| **Groq** ⭐ recommended | Fast, generous free tier | https://console.groq.com |
| **Mistral** | Good quality, free tier | https://console.mistral.ai |

---

## ❌ Common Errors & Fixes

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` | Dependencies not installed | `pip install -r requirements.txt` |
| `GROQ_API_KEY not set` | Missing .env config | Copy `.env.example` → `.env`, add key |
| `model decommissioned` | Old model name | Set `GROQ_MODEL=llama-3.3-70b-versatile` in `.env` |
| `tesseract not found` | OCR not installed | Install Tesseract + set `TESSERACT_CMD` in `.env` |
| `[WinError 5] Access denied` | Windows permission issue | Update `ocr_service.py` to use temp dir fix |
| `DuplicateIDError` (ChromaDB) | Multiple tables/images on same page | Update `table_processor.py` + `chart_processor.py` with hash fix |
| `400 Bad Request` (Groq) | Context too long | Update `llm_service.py` with context truncation fix |
| `sentence_transformers` import error | Old package version | `pip install --upgrade sentence-transformers huggingface_hub` |
| `Total chunks: 0` | Scanned PDF, OCR not working | Check Tesseract installation |

---

## ⚙️ Configuration Reference

All settings live in `.env`:

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` or `mistral` |
| `GROQ_API_KEY` | — | Your Groq API key |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model name |
| `MISTRAL_API_KEY` | — | Your Mistral API key |
| `ENABLE_VISION_LLM` | `false` | Enable vision model for charts |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` |
| `TESSERACT_CMD` | `tesseract` | Full path on Windows |

Advanced settings in `core/config.py`:

| Variable | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | `512` | Characters per text chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `TOP_K_VECTOR` | `10` | Vector search results |
| `TOP_K_KEYWORD` | `10` | BM25 keyword results |
| `TOP_K_RERANK` | `5` | Final results after reranking |

---

## 🧩 Models Used

| Component | Model | Why |
|---|---|---|
| Embeddings | `all-MiniLM-L6-v2` | Fast, free, 384-dim, great semantic similarity |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Precise relevance scoring |
| LLM | `llama-3.3-70b-versatile` | Fast, free on Groq, excellent reasoning |
| OCR | Tesseract 5.x | Free, accurate, supports 100+ languages |

---

## 📊 What to Expect — Performance

| PDF Type | Ingestion Time | Query Time |
|---|---|---|
| 10–20 pages, digital | ~10 seconds | ~2–3 seconds |
| 100–200 pages, digital | ~2–5 minutes | ~2–3 seconds |
| 100+ pages, scanned | ~10–20 minutes | ~2–3 seconds |

> Ingestion is one-time. ChromaDB persists the index — subsequent runs skip re-ingestion unless you change the document.

---

## 🔒 Anti-Hallucination Guarantee

The LLM prompt enforces strict rules on every query:

```
1. Answer ONLY using information present in the provided context.
2. Do NOT use external knowledge or assumptions.
3. Do NOT guess or extrapolate.
4. If the answer is not in the document → say "Not available in the document."
5. Always cite the page number for every fact.
```

`temperature = 0.0` ensures fully deterministic, reproducible answers.

---

## 🏗️ Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| PDF parsing | PyMuPDF (fitz) | Fast text + image extraction |
| Table extraction | pdfplumber | Structured table detection |
| OCR | Tesseract + pytesseract | Scanned page text extraction |
| Image processing | Pillow | Image rendering and processing |
| Embeddings | sentence-transformers | Vector representations |
| Vector database | ChromaDB | Persistent similarity search |
| Keyword search | rank-bm25 | Lexical matching |
| Re-ranking | sentence-transformers CrossEncoder | Precision scoring |
| LLM (primary) | Groq API | Fast inference, free tier |
| LLM (alternate) | Mistral API | Alternative provider |
| Web UI | Gradio | Simple browser interface |
| Data validation | Pydantic v2 | Typed schemas throughout |
| Config | python-dotenv | Environment management |

---

<div align="center">

**Built with ❤️ using only free and open-source tools**

*Answers are strictly grounded in document content — no hallucination*

</div>