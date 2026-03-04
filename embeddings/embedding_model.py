"""
embeddings/embedding_model.py
==============================
Wraps the sentence-transformers embedding model.
Provides a simple interface to generate embeddings for:
  - A single text string
  - A batch of strings (more efficient)

Model: sentence-transformers/all-MiniLM-L6-v2
  - Output dimension: 384
  - Lightweight, fast, and free to use
  - Well-suited for semantic similarity tasks
"""

from typing import List

from sentence_transformers import SentenceTransformer

from core.config import EMBEDDING_MODEL
from core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingModel:
    """
    Singleton-style embedding model wrapper.
    The model is loaded once and reused across calls.
    """

    _instance = None

    def __new__(cls):
        """Ensure only one instance (model loaded once)."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self._initialized = True
        logger.info("Embedding model loaded successfully.")

    def embed(self, text: str) -> List[float]:
        """
        Generate an embedding for a single text string.

        Args:
            text: Input text to embed.

        Returns:
            List of floats representing the embedding vector.
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.
        Batching is significantly faster than individual calls.

        Args:
            texts: List of input strings.

        Returns:
            List of embedding vectors (one per input string).
        """
        if not texts:
            return []

        logger.debug(f"Embedding batch of {len(texts)} texts...")
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 50,
        )
        return [e.tolist() for e in embeddings]
