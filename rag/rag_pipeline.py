"""
rag/rag_pipeline.py
====================
Orchestrates the full RAG pipeline end-to-end:

  1. Ingestion   → Load PDF, extract modalities
  2. Processing  → Chunk text, structure tables/charts/images
  3. Embedding   → Generate embeddings for all chunks
  4. Storage     → Upsert into ChromaDB
  5. BM25 Index  → Build keyword index
  ── (above runs at ingest time) ──────────────────────────

  6. Retrieval   → Hybrid search (vector + BM25)
  7. Reranking   → Cross-encoder precision ranking
  8. Context     → Format top chunks into prompt context
  9. LLM Call    → Strict grounded generation
  10. Response   → Structured RAGResponse with citations
  ── (above runs at query time) ───────────────────────────
"""

import time
from pathlib import Path
from typing import List, Optional

from core.logging import get_logger
from embeddings.embedding_model import EmbeddingModel
from ingestion.pdf_loader import PDFLoader
from processing.chart_processor import ChartProcessor
from processing.table_processor import TableProcessor
from processing.text_chunker import TextChunker
from rag.context_builder import ContextBuilder
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import Reranker
from schema.models import Chunk, Modality, RAGResponse, Citation, QueryMetrics
from services.llm_service import LLMService
from vectorstore.chroma_store import ChromaStore

logger = get_logger(__name__)


class RAGPipeline:
    """
    Full Multi-Modal RAG Pipeline.

    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest("path/to/document.pdf", document_id="my_doc")
        response = pipeline.query("What was the revenue in Q1?")
        print(response.answer)
        print(response.citations)
    """

    def __init__(self):
        # Infrastructure
        self.chroma_store = ChromaStore()
        self.embedding_model = EmbeddingModel()

        # Ingestion
        # (PDFLoader is instantiated per document to carry document_id)

        # Processing
        self.text_chunker = TextChunker()
        self.table_processor = TableProcessor()
        self.chart_processor = ChartProcessor()

        # Retrieval
        self.retriever = HybridRetriever(self.chroma_store)
        self.reranker = Reranker()

        # Generation
        self.context_builder = ContextBuilder()
        self.llm_service = LLMService()

        # Build BM25 index from any existing chunks at startup
        self.retriever.build_bm25_index()

    # ══════════════════════════════════════════
    # INGEST
    # ══════════════════════════════════════════

    def ingest(self, pdf_path: str, document_id: Optional[str] = None) -> dict:
        """
        Ingest a PDF document into the RAG system.

        Steps:
          1. Load and extract all modalities from the PDF.
          2. Convert assets into Chunks.
          3. Generate embeddings for all Chunks.
          4. Store in ChromaDB.
          5. Rebuild BM25 index.

        Args:
            pdf_path:    Path to the PDF file.
            document_id: Unique identifier for this document.
                         Defaults to the filename stem.

        Returns:
            Summary dict with counts of ingested chunks per modality.
        """
        path = Path(pdf_path)
        if document_id is None:
            document_id = path.stem

        logger.info(f"=== INGESTION START: {path.name} (id={document_id}) ===")

        # ── Step 1: Extract assets ─────────────────────────────────
        loader = PDFLoader(document_id=document_id)
        assets = loader.load(str(path))

        text_assets = assets["text_assets"]
        table_assets = assets["table_assets"]
        image_assets = assets["image_assets"]

        # ── Step 2: Convert assets to Chunks ──────────────────────
        all_chunks: List[Chunk] = []

        # Text chunks
        text_chunks = self.text_chunker.chunk_all(text_assets)
        all_chunks.extend(text_chunks)
        logger.info(f"Text chunks: {len(text_chunks)}")

        # Table chunks
        table_chunks = self.table_processor.process_all(table_assets)
        all_chunks.extend(table_chunks)
        logger.info(f"Table chunks: {len(table_chunks)}")

        # Image/chart chunks — treat all extracted images as potential charts
        image_chunks = []
        for idx, img_asset in enumerate(image_assets):
            chunk = self.chart_processor.process_image_as_chart(img_asset, index=idx)
            image_chunks.append(chunk)
        all_chunks.extend(image_chunks)
        logger.info(f"Image/Chart chunks: {len(image_chunks)}")

        if not all_chunks:
            logger.warning("No chunks produced from document. Nothing to index.")
            return {"total": 0, "text": 0, "table": 0, "image": 0}

        # ── Step 3: Generate embeddings ────────────────────────────
        logger.info(f"Generating embeddings for {len(all_chunks)} chunks...")
        contents = [c.content for c in all_chunks]
        embeddings = self.embedding_model.embed_batch(contents)

        # ── Step 4: Store in ChromaDB ──────────────────────────────
        # Delete old chunks for this document first (safe re-ingestion)
        self.chroma_store.delete_document(document_id)
        self.chroma_store.add_chunks(all_chunks, embeddings)

        # ── Step 5: Rebuild BM25 index ─────────────────────────────
        self.retriever.build_bm25_index()

        summary = {
            "total": len(all_chunks),
            "text": len(text_chunks),
            "table": len(table_chunks),
            "image": len(image_chunks),
            "document_id": document_id,
        }
        logger.info(f"=== INGESTION COMPLETE: {summary} ===")
        return summary

    # ══════════════════════════════════════════
    # QUERY
    # ══════════════════════════════════════════

    def query(self, question: str) -> RAGResponse:
        """
        Answer a question using the RAG pipeline.

        Steps:
          1. Hybrid retrieval (vector + BM25).
          2. Cross-encoder re-ranking.
          3. Context building.
          4. Strict grounded LLM generation.
          5. Return structured RAGResponse.

        Args:
            question: The user's natural language question.

        Returns:
            RAGResponse with answer, citations, and supporting context.
        """
        start_time = time.time()
        logger.info(f"=== QUERY: '{question}' ===")

        # ── Step 1: Hybrid Retrieval ───────────────────────────────
        candidates = self.retriever.retrieve(query=question)

        if not candidates:
            logger.warning("No candidates retrieved. Returning 'not available' response.")
            return RAGResponse(
                question=question,
                answer="Not available in the document.",
                citations=[],
                supporting_context=[],
            )

        # ── Step 2: Re-ranking ─────────────────────────────────────
        top_chunks = self.reranker.rerank(query=question, candidates=candidates)

        # ── Step 3: Context Building ───────────────────────────────
        context_str = self.context_builder.build(top_chunks)
        citations_raw = self.context_builder.build_citations(top_chunks)

        # ── Step 4: LLM Generation ─────────────────────────────────
        answer = self.llm_service.generate(
            question=question,
            context=context_str,
        )

        # ── Step 5: Assemble Response ──────────────────────────────
        citations = [
            Citation(
                chunk_id=c["chunk_id"],
                page=c["page"],
                modality=Modality(c["modality"]),
                section=c.get("section"),
            )
            for c in citations_raw
        ]

        supporting = [c.get("content", "")[:300] for c in top_chunks]

        elapsed = time.time() - start_time
        logger.info(f"Query answered in {elapsed:.2f}s | Answer length: {len(answer)} chars")

        # Log metrics
        self._log_metrics(
            question=question,
            retrieval_count=len(candidates),
            rerank_count=len(top_chunks),
            latency=elapsed,
            citations=citations,
        )

        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations,
            supporting_context=supporting,
        )

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    @staticmethod
    def _log_metrics(
        question: str,
        retrieval_count: int,
        rerank_count: int,
        latency: float,
        citations: List[Citation],
    ) -> None:
        """Log observability metrics for this query."""
        metrics = QueryMetrics(
            query=question,
            retrieval_count=retrieval_count,
            rerank_count=rerank_count,
            latency_seconds=round(latency, 3),
            answer_generated=True,
            cited_pages=[c.page for c in citations],
        )
        logger.info(f"METRICS: {metrics.model_dump()}")
