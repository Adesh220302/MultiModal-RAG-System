"""
services/query_service.py
==========================
Public service layer that exposes clean ingest and query methods
to callers (main.py, REST API, CLI, etc.).

Acts as a thin facade over RAGPipeline, adding:
  - Input validation
  - Friendly error messages
  - Formatted response printing
"""

from pathlib import Path

from core.logging import get_logger
from rag.rag_pipeline import RAGPipeline
from schema.models import RAGResponse

logger = get_logger(__name__)


class QueryService:
    """
    High-level service for interacting with the Multi-Modal RAG system.

    This is the only class that external callers need to import.
    """

    def __init__(self):
        logger.info("Initializing QueryService...")
        self.pipeline = RAGPipeline()
        logger.info("QueryService ready.")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def ingest_document(self, pdf_path: str, document_id: str = None) -> dict:
        """
        Ingest a PDF document into the system.

        Args:
            pdf_path:    Path to the PDF file.
            document_id: Optional document identifier.
                         Defaults to the file name without extension.

        Returns:
            Ingestion summary dict.

        Raises:
            FileNotFoundError: If the PDF path does not exist.
            ValueError:        If the file is not a PDF.
        """
        path = Path(pdf_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {pdf_path}")

        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

        if document_id is None:
            document_id = path.stem

        logger.info(f"Starting ingestion: {path.name} → id='{document_id}'")
        summary = self.pipeline.ingest(str(path), document_id=document_id)

        print(f"\n✅ Ingestion complete for '{path.name}'")
        print(f"   Document ID  : {summary['document_id']}")
        print(f"   Total chunks : {summary['total']}")
        print(f"   Text chunks  : {summary['text']}")
        print(f"   Table chunks : {summary['table']}")
        print(f"   Image chunks : {summary['image']}")

        return summary

    def ask(self, question: str, verbose: bool = True) -> RAGResponse:
        """
        Ask a question and get a grounded answer.

        Args:
            question: The natural language question to answer.
            verbose:  If True, print formatted output to console.

        Returns:
            RAGResponse with answer, citations, and supporting context.

        Raises:
            ValueError: If the question is empty.
        """
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        logger.info(f"Processing question: '{question}'")
        response = self.pipeline.query(question)

        if verbose:
            self._print_response(response)

        return response

    # ──────────────────────────────────────────
    # Formatting helpers
    # ──────────────────────────────────────────

    @staticmethod
    def _print_response(response: RAGResponse) -> None:
        """Print a nicely formatted response to the console."""
        print("\n" + "=" * 60)
        print(f"❓ Question: {response.question}")
        print("=" * 60)
        print(f"\n💬 Answer:\n{response.answer}")

        if response.citations:
            print("\n📄 Sources:")
            for c in response.citations:
                source_line = f"   • Page {c.page} [{c.modality.value.upper()}]"
                if c.section:
                    source_line += f" — {c.section}"
                print(source_line)
        else:
            print("\n📄 Sources: None cited.")

        print("=" * 60 + "\n")
