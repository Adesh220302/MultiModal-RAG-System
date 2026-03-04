"""
core/config.py
==============
Central configuration for the Multi-Modal RAG system.
All environment variables and constants are defined here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# Base Paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"

# Create directories if they don't exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# LLM API Configuration
# ─────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")

# Primary LLM provider: "groq" or "mistral"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")

# Groq model
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Mistral model
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"

# ─────────────────────────────────────────────
# Embedding Configuration
# ─────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ─────────────────────────────────────────────
# Chunking Configuration
# ─────────────────────────────────────────────
CHUNK_SIZE = 512          # tokens/chars per chunk
CHUNK_OVERLAP = 64        # overlap between consecutive chunks
MIN_CHUNK_LENGTH = 50     # discard chunks shorter than this

# ─────────────────────────────────────────────
# Retrieval Configuration
# ─────────────────────────────────────────────
TOP_K_VECTOR = 10         # number of vector-search results
TOP_K_KEYWORD = 10        # number of BM25 keyword results
TOP_K_RERANK = 5          # number of results after re-ranking

# ─────────────────────────────────────────────
# Re-Ranker Configuration
# ─────────────────────────────────────────────
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ─────────────────────────────────────────────
# ChromaDB Configuration
# ─────────────────────────────────────────────
CHROMA_COLLECTION_NAME = "multimodal_rag"

# ─────────────────────────────────────────────
# OCR Configuration
# ─────────────────────────────────────────────
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "tesseract")  # path or command name

# ─────────────────────────────────────────────
# Vision LLM (for chart/image interpretation)
# Uses Groq or Mistral vision endpoint if available
# Falls back to OCR-only if not configured
# ─────────────────────────────────────────────
ENABLE_VISION_LLM = os.getenv("ENABLE_VISION_LLM", "false").lower() == "true"

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = BASE_DIR / "logs" / "rag_system.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
