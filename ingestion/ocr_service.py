"""
ingestion/ocr_service.py
========================
Handles OCR for scanned PDF pages using Tesseract via pytesseract.
Converts a PyMuPDF page to a PIL Image and runs OCR on it.
"""

from typing import Optional

import fitz  # PyMuPDF
from PIL import Image
import pytesseract
import io

from core.config import TESSERACT_CMD
from core.logging import get_logger

logger = get_logger(__name__)

# Point pytesseract to the tesseract binary
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


class OCRService:
    """
    Extracts text from a scanned (image-based) PDF page using Tesseract OCR.
    """

    def extract_text_from_page(self, page: fitz.Page, dpi: int = 200) -> str:
        """
        Render a PyMuPDF page to a PIL image and run OCR.

        Args:
            page: A fitz.Page object from PyMuPDF.
            dpi:  Resolution for rendering the page (higher = better accuracy).

        Returns:
            Extracted text string, or empty string on failure.
        """
        try:
            # Render page to pixel map
            mat = fitz.Matrix(dpi / 72, dpi / 72)   # scale factor from 72 DPI base
            pix = page.get_pixmap(matrix=mat)

            # Convert pixmap bytes → PIL Image
            img_bytes = pix.tobytes("png")
            image = Image.open(io.BytesIO(img_bytes))

            # Run Tesseract OCR
            text = pytesseract.image_to_string(image, lang="eng")
            text = text.strip()

            logger.debug(f"OCR extracted {len(text)} characters from page {page.number + 1}")
            return text

        except Exception as e:
            logger.warning(f"OCR failed for page {page.number + 1}: {e}")
            return ""

    def extract_text_from_image_file(self, image_path: str) -> str:
        """
        Run OCR directly on an image file path.

        Args:
            image_path: Path to the image file.

        Returns:
            Extracted text string.
        """
        try:
            image = Image.open(image_path)
            text = pytesseract.image_to_string(image, lang="eng").strip()
            logger.debug(f"OCR extracted {len(text)} characters from {image_path}")
            return text
        except Exception as e:
            logger.warning(f"OCR failed for image {image_path}: {e}")
            return ""
