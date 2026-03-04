"""
ingestion/pdf_loader.py
=======================
Loads a PDF file using PyMuPDF (fitz) and routes each page to the
correct extractor:
  - Text  → text_blocks
  - Tables → detected by pdfplumber, extracted by table_parser
  - Images → extracted by image_extractor
  - Scanned pages → routed to OCR service

Returns a list of raw asset dicts that are later processed and chunked.
"""

from pathlib import Path
from typing import List

import fitz  # PyMuPDF

from core.logging import get_logger
from ingestion.ocr_service import OCRService
from ingestion.table_parser import TableParser
from ingestion.image_extractor import ImageExtractor
from schema.models import TextAsset, TableAsset, ImageAsset

logger = get_logger(__name__)


class PDFLoader:
    """
    Entry point for ingesting a PDF document.

    Steps per page:
        1. Check if the page has selectable text. If not, run OCR.
        2. Extract raw text blocks.
        3. Extract tables via pdfplumber.
        4. Extract embedded images.
    """

    def __init__(self, document_id: str):
        self.document_id = document_id
        self.ocr_service = OCRService()
        self.table_parser = TableParser()
        self.image_extractor = ImageExtractor()

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def load(self, pdf_path: str) -> dict:
        """
        Load a PDF and return extracted assets categorized by modality.

        Returns:
            {
                "text_assets":  [TextAsset, ...],
                "table_assets": [TableAsset, ...],
                "image_assets": [ImageAsset, ...],
            }
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Loading PDF: {path.name}  (doc_id={self.document_id})")

        text_assets: List[TextAsset] = []
        table_assets: List[TableAsset] = []
        image_assets: List[ImageAsset] = []

        doc = fitz.open(str(path))
        total_pages = len(doc)
        logger.info(f"Total pages: {total_pages}")

        for page_num in range(total_pages):
            page = doc[page_num]
            page_number = page_num + 1   # human-readable (1-indexed)

            logger.debug(f"Processing page {page_number}/{total_pages}")

            # ── 1. Text extraction ─────────────────────────────
            page_text = page.get_text("text").strip()

            if not page_text:
                # No selectable text → scanned page, use OCR
                logger.debug(f"Page {page_number}: no text found, routing to OCR")
                page_text = self.ocr_service.extract_text_from_page(page)

            if page_text:
                text_assets.append(
                    TextAsset(
                        content=page_text,
                        page=page_number,
                        section=self._detect_section(page_text),
                        document_id=self.document_id,
                    )
                )

            # ── 2. Table extraction ────────────────────────────
            page_tables = self.table_parser.extract_tables(
                pdf_path=str(path),
                page_number=page_number,
                document_id=self.document_id,
            )
            table_assets.extend(page_tables)

            # ── 3. Image extraction ────────────────────────────
            page_images = self.image_extractor.extract_images(
                page=page,
                page_number=page_number,
                document_id=self.document_id,
            )
            image_assets.extend(page_images)

        doc.close()

        logger.info(
            f"Extraction complete | "
            f"text={len(text_assets)} | "
            f"tables={len(table_assets)} | "
            f"images={len(image_assets)}"
        )

        return {
            "text_assets": text_assets,
            "table_assets": table_assets,
            "image_assets": image_assets,
        }

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    @staticmethod
    def _detect_section(text: str) -> str:
        """
        Heuristic: use the first non-empty line as the section title
        if it looks like a heading (short, no period at end).
        """
        for line in text.splitlines():
            line = line.strip()
            if line and len(line) < 100 and not line.endswith("."):
                return line
        return "Unknown Section"
