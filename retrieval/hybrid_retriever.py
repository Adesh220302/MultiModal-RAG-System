"""
retrieval/hybrid_retriever.py
==============================
Implements Hybrid Retrieval by combining:
  1. Vector search  (semantic similarity via ChromaDB)
  2. Keyword search (lexical matching via BM25)

Both result sets are merged and deduplicated using Reciprocal Rank
Fusion (RRF), a parameter-free score fusion technique that works
well when combining results from heterogeneous sources.

RRF formula:
  score(d) = Σ  1 / (k + rank(d))
             where k=60 is a smoothing constant
"""

from typing import Any, Dict, List

from rank_bm25 import BM25Okapi

from core.config import TOP_K_VECTOR, TOP_K_KEYWORD
from core.logging import get_logger
from embeddings.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaStore

logger = get_logger(__name__)

RRF_K = 60   # smoothing constant for Reciprocal Rank Fusion


class HybridRetriever:
    """
    Retrieves relevant chunks using a combination of vector search
    and BM25 keyword search, fused via Reciprocal Rank Fusion.
    """

    def __init__(self, chroma_store: ChromaStore):
        self.chroma_store = chroma_store
        self.embedding_model = EmbeddingModel()
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: List[Dict[str, Any]] = []

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def build_bm25_index(self) -> None:
        """
        Build a BM25 index from all chunks currently in ChromaDB.
        Call this after ingestion or at startup.
        """
        logger.info("Building BM25 index from ChromaDB...")
        all_chunks = self.chroma_store.get_all_chunks()

        if not all_chunks:
            logger.warning("No chunks found in ChromaDB. BM25 index will be empty.")
            self._bm25 = None
            self._bm25_corpus = []
            return

        self._bm25_corpus = all_chunks
        tokenized_corpus = [
            c["content"].lower().split() for c in all_chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25 index built with {len(all_chunks)} documents.")

    def retrieve(
        self,
        query: str,
        top_k_vector: int = TOP_K_VECTOR,
        top_k_keyword: int = TOP_K_KEYWORD,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks using hybrid search (vector + BM25).

        Args:
            query:         The user's natural language question.
            top_k_vector:  Number of results from vector search.
            top_k_keyword: Number of results from BM25 keyword search.

        Returns:
            Deduplicated, RRF-fused list of chunk dicts sorted by score.
            Each dict contains: chunk_id, content, metadata, rrf_score.
        """
        logger.info(f"Hybrid retrieval for query: '{query}'")

        # ── 1. Vector search ──────────────────────
        query_embedding = self.embedding_model.embed(query)
        vector_results = self.chroma_store.vector_search(
            query_embedding=query_embedding,
            top_k=top_k_vector,
        )

        # ── 2. BM25 keyword search ─────────────────
        keyword_results = self._bm25_search(query, top_k=top_k_keyword)

        # ── 3. Fuse with RRF ──────────────────────
        fused = self._reciprocal_rank_fusion(vector_results, keyword_results)

        logger.info(
            f"Retrieved {len(vector_results)} vector + "
            f"{len(keyword_results)} keyword → "
            f"{len(fused)} fused results"
        )
        return fused

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Run BM25 keyword search and return top-k results."""
        if self._bm25 is None or not self._bm25_corpus:
            logger.debug("BM25 index not available, skipping keyword search.")
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        # Pair each chunk with its BM25 score, sort descending
        scored = sorted(
            zip(self._bm25_corpus, scores),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        results = []
        for chunk, score in scored:
            if score > 0:  # Only include chunks with non-zero relevance
                results.append({
                    "chunk_id": chunk["chunk_id"],
                    "content": chunk["content"],
                    "metadata": chunk["metadata"],
                    "bm25_score": float(score),
                })

        return results

    @staticmethod
    def _reciprocal_rank_fusion(
        vector_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Merge two ranked lists using Reciprocal Rank Fusion (RRF).

        RRF score for document d:
            score(d) = Σ 1 / (k + rank_i(d))

        Documents not present in a list are not penalized —
        they simply don't contribute from that source.
        """
        rrf_scores: Dict[str, float] = {}
        chunk_data: Dict[str, Dict[str, Any]] = {}

        # Process vector search results
        for rank, item in enumerate(vector_results, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            chunk_data[cid] = item

        # Process keyword search results
        for rank, item in enumerate(keyword_results, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            if cid not in chunk_data:
                chunk_data[cid] = item

        # Sort by RRF score (highest first)
        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

        fused_results = []
        for cid in sorted_ids:
            item = dict(chunk_data[cid])
            item["rrf_score"] = rrf_scores[cid]
            fused_results.append(item)

        return fused_results
