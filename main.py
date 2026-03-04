"""
main.py
=======
Entry point for the Multi-Modal RAG system.

Supports two modes:
  1. Interactive CLI  (no arguments → prompts user for input)
  2. Single query     (pass --pdf and --question as CLI arguments)

Examples:
  # Interactive mode
  python main.py

  # Single query mode
  python main.py --pdf reports/annual_report.pdf --question "What was Q3 revenue?"

  # With custom document ID
  python main.py --pdf reports/annual_report.pdf --doc-id annual_2023 --question "What was Q3 revenue?"

  # Ingest only (no query)
  python main.py --pdf reports/annual_report.pdf --ingest-only
"""

import argparse
import sys

from core.logging import get_logger
from services.query_service import QueryService

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Modal RAG System — Answer questions from PDF documents.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--pdf",
        type=str,
        help="Path to the PDF file to ingest.",
        default=None,
    )
    parser.add_argument(
        "--doc-id",
        type=str,
        help="Optional document ID (default: PDF filename stem).",
        default=None,
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Question to ask after ingestion.",
        default=None,
    )
    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Ingest the PDF without asking a question.",
    )
    return parser.parse_args()


def run_interactive(service: QueryService) -> None:
    """Interactive CLI loop: ingest a document then answer questions."""
    print("\n" + "=" * 60)
    print("  Multi-Modal RAG System  —  Interactive Mode")
    print("=" * 60)
    print("Type 'exit' or 'quit' to stop.\n")

    # Ingest a document
    pdf_path = input("📂 Enter path to PDF file: ").strip()
    if pdf_path.lower() in ("exit", "quit"):
        sys.exit(0)

    doc_id = input("🆔 Document ID (press Enter to use filename): ").strip() or None

    try:
        service.ingest_document(pdf_path, document_id=doc_id)
    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)

    # Question-answering loop
    print("\n💡 Document ingested! You can now ask questions.")
    print("   (Type 'exit' to quit)\n")

    while True:
        question = input("❓ Your question: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("\nGoodbye!")
            break
        try:
            service.ask(question)
        except ValueError as e:
            print(f"❌ {e}")


def run_cli(service: QueryService, args: argparse.Namespace) -> None:
    """Single-shot CLI mode: ingest + optional query."""
    try:
        service.ingest_document(args.pdf, document_id=args.doc_id)
    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ Error during ingestion: {e}")
        sys.exit(1)

    if args.ingest_only:
        print("\n✅ Ingestion complete. Exiting (--ingest-only flag set).")
        return

    if args.question:
        try:
            service.ask(args.question)
        except ValueError as e:
            print(f"\n❌ Error: {e}")
            sys.exit(1)
    else:
        print("\n⚠️  No --question provided. Use --question to ask something.")


def main() -> None:
    args = parse_args()

    logger.info("Starting Multi-Modal RAG System")
    service = QueryService()

    if args.pdf:
        run_cli(service, args)
    else:
        run_interactive(service)


if __name__ == "__main__":
    main()
