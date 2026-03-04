"""
vectorstore/chroma_store.py
============================
Manages the ChromaDB vector database.

Responsibilities:
  - Initialize / connect to the persistent ChromaDB collection.
  - Insert chunks with their embeddings and metadata.
  - Perform vector similarity search (top-k nearest neighbours).
  - Delete a document's chunks (for re-ingestion).

Each stored record includes:
  - id          → chunk_id
  - embedding   → vector from the embedding model
  - document    → the chunk's text content
  - metadata    → document_id, page, modality, section
"""

from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

from core.config import CHROMA_DIR, CHROMA_COLLECTION_NAME
from core.logging import get_logger
from schema.models import Chunk

logger = get_logger(__name__)


class ChromaStore:
    """
    Persistent ChromaDB vector store for all document chunks.
    """

    def __init__(self):
        logger.info(f"Connecting to ChromaDB at: {CHROMA_DIR}")
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},   # cosine similarity
        )
        logger.info(
            f"ChromaDB collection '{CHROMA_COLLECTION_NAME}' ready "
            f"({self.collection.count()} existing records)"
        )

    # ──────────────────────────────────────────
    # Write operations
    # ──────────────────────────────────────────

    def add_chunks(
        self,
        chunks: List[Chunk],
        embeddings: List[List[float]],
    ) -> None:
        """
        Insert chunks and their embeddings into ChromaDB.

        Args:
            chunks:     List of Chunk objects (must match length of embeddings).
            embeddings: Corresponding embedding vectors.
        """
        if not chunks:
            logger.warning("add_chunks called with empty list, nothing to insert.")
            return

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length."
            )

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [self._build_metadata(c) for c in chunks]

        # ChromaDB upsert (insert or update if ID already exists)
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info(f"Inserted/updated {len(chunks)} chunks in ChromaDB.")

    def delete_document(self, document_id: str) -> None:
        """
        Delete all chunks belonging to a specific document.
        Useful for re-ingestion without duplicates.

        Args:
            document_id: The document whose chunks should be removed.
        """
        self.collection.delete(where={"document_id": document_id})
        logger.info(f"Deleted all chunks for document_id='{document_id}'.")

    # ──────────────────────────────────────────
    # Read operations
    # ──────────────────────────────────────────

    def vector_search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Find the top-k most similar chunks to a query embedding.

        Args:
            query_embedding:  The embedding vector of the user's query.
            top_k:            Number of results to return.
            filter_metadata:  Optional dict to filter by metadata fields
                              e.g. {"document_id": "sales_report"}.

        Returns:
            List of dicts, each containing:
              - chunk_id, content, metadata, distance (lower = more similar)
        """
        query_params: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self.collection.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_metadata:
            query_params["where"] = filter_metadata

        results = self.collection.query(**query_params)

        # Unpack ChromaDB results format
        retrieved = []
        if results and results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                retrieved.append({
                    "chunk_id": chunk_id,
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                })

        logger.debug(f"Vector search returned {len(retrieved)} results.")
        return retrieved

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """
        Retrieve all stored chunks (used to build BM25 index).

        Returns:
            List of dicts with chunk_id, content, and metadata.
        """
        results = self.collection.get(include=["documents", "metadatas"])
        chunks = []
        for i, chunk_id in enumerate(results["ids"]):
            chunks.append({
                "chunk_id": chunk_id,
                "content": results["documents"][i],
                "metadata": results["metadatas"][i],
            })
        return chunks

    def count(self) -> int:
        """Return total number of stored chunks."""
        return self.collection.count()

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    @staticmethod
    def _build_metadata(chunk: Chunk) -> Dict[str, Any]:
        """
        Build a ChromaDB-compatible metadata dict from a Chunk.
        ChromaDB metadata values must be str, int, float, or bool.
        """
        return {
            "document_id": chunk.document_id,
            "page": chunk.page,
            "modality": chunk.modality.value,
            "section": chunk.section or "Unknown",
        }
