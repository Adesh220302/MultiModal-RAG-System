"""
retrieval/reranker.py
======================
Re-ranks retrieved chunks using a cross-encoder model.

Why re-rank?
  Bi-encoder models (used for vector search) embed query and document
  independently. Cross-encoders attend to BOTH simultaneously, giving
  much more precise relevance scores — at the cost of higher latency.

  By applying the cross-encoder only to the top-K candidates from
  hybrid retrieval (not the whole corpus), we get the best of both:
  fast retrieval + precise ranking.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - Trained on MS MARCO passage ranking
  - Lightweight and fast
  - Free to use via sentence-transformers
"""

from typing import Any, Dict, List

from sentence_transformers import CrossEncoder

from core.config import RERANKER_MODEL, TOP_K_RERANK
from core.logging import get_logger

logger = get_logger(__name__)


class Reranker:
    """
    Re-ranks a list of retrieved chunks using a cross-encoder model.
    """

    _instance = None

    def __new__(cls):
        """Load model only once (singleton)."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        logger.info(f"Loading cross-encoder reranker: {RERANKER_MODEL}")
        self.model = CrossEncoder(RERANKER_MODEL)
        self._initialized = True
        logger.info("Reranker model loaded successfully.")

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = TOP_K_RERANK,
    ) -> List[Dict[str, Any]]:
        """
        Re-rank a list of candidate chunks against the query.

        Args:
            query:      The user's original question.
            candidates: List of chunk dicts from hybrid retrieval.
                        Each must have a 'content' key.
            top_k:      Number of top results to return after re-ranking.

        Returns:
            Top-k chunks sorted by cross-encoder score (highest = most relevant).
            Each dict gains a 'rerank_score' field.
        """
        if not candidates:
            return []

        # Build (query, passage) pairs for the cross-encoder
        pairs = [(query, c["content"]) for c in candidates]

        logger.debug(f"Re-ranking {len(pairs)} candidates...")
        scores = self.model.predict(pairs)

        # Attach scores to candidates
        scored = [
            {**candidate, "rerank_score": float(score)}
            for candidate, score in zip(candidates, scores)
        ]

        # Sort descending by rerank score
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)

        top = scored[:top_k]
        logger.info(
            f"Reranking complete: {len(candidates)} → top {len(top)} selected. "
            f"Top score: {top[0]['rerank_score']:.4f}"
        )
        return top
