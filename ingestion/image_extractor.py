"""
ingestion/image_extractor.py
============================
Extracts embedded images from a PyMuPDF page.
Each extracted image is either:
  - Passed to a vision LLM for captioning (if ENABLE_VISION_LLM=true)
  - Or processed with OCR to extract any embedded text (fallback)

Heuristic: Small images (< 100×100 px) are likely decorative and skipped.
"""

import io
from typing import List

import fitz  # PyMuPDF
from PIL import Image

from core.config import ENABLE_VISION_LLM
from core.logging import get_logger
from schema.models import ImageAsset

logger = get_logger(__name__)

# Minimum image dimensions to process (skip icons/decorations)
MIN_WIDTH = 100
MIN_HEIGHT = 100


class ImageExtractor:
    """
    Extracts images from a PDF page and generates captions.
    """

    def __init__(self):
        # Lazy-load vision captioner to avoid import cost when not needed
        self._captioner = None

    def extract_images(
        self,
        page: fitz.Page,
        page_number: int,
        document_id: str,
    ) -> List[ImageAsset]:
        """
        Extract all significant images from a page and caption them.

        Args:
            page:        fitz.Page object.
            page_number: 1-indexed page number.
            document_id: Parent document identifier.

        Returns:
            List of ImageAsset objects.
        """
        image_assets: List[ImageAsset] = []
        doc = page.parent  # get the parent document for image lookup

        image_list = page.get_images(full=True)
        if not image_list:
            return image_assets

        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]

            try:
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                img_width = base_image.get("width", 0)
                img_height = base_image.get("height", 0)

                # Skip small/decorative images
                if img_width < MIN_WIDTH or img_height < MIN_HEIGHT:
                    logger.debug(
                        f"Skipping small image ({img_width}×{img_height}) "
                        f"on page {page_number}"
                    )
                    continue

                # Generate caption
                caption = self._caption_image(image_bytes, page_number, img_index)

                image_assets.append(
                    ImageAsset(
                        caption=caption,
                        page=page_number,
                        document_id=document_id,
                    )
                )
                logger.debug(
                    f"Extracted image {img_index + 1} from page {page_number} "
                    f"({img_width}×{img_height})"
                )

            except Exception as e:
                logger.warning(
                    f"Failed to extract image {img_index + 1} "
                    f"on page {page_number}: {e}"
                )

        return image_assets

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _caption_image(
        self,
        image_bytes: bytes,
        page_number: int,
        img_index: int,
    ) -> str:
        """
        Generate a caption for an image.

        Strategy:
          1. If ENABLE_VISION_LLM=true → use vision LLM (via chart_processor logic).
          2. Fallback → OCR to extract any text present in the image.
          3. If OCR returns nothing → generic placeholder caption.
        """
        if ENABLE_VISION_LLM:
            caption = self._vision_llm_caption(image_bytes)
            if caption:
                return caption

        # Fallback: OCR
        ocr_text = self._ocr_caption(image_bytes)
        if ocr_text:
            return f"Image containing text: {ocr_text[:300]}"

        return f"Image on page {page_number} (index {img_index + 1})"

    @staticmethod
    def _ocr_caption(image_bytes: bytes) -> str:
        """Run OCR on image bytes and return extracted text."""
        try:
            import pytesseract
            image = Image.open(io.BytesIO(image_bytes))
            text = pytesseract.image_to_string(image, lang="eng").strip()
            return text
        except Exception:
            return ""

    @staticmethod
    def _vision_llm_caption(image_bytes: bytes) -> str:
        """
        Caption an image using a vision-capable LLM.
        Currently a placeholder — extend with Groq/Mistral vision API
        when ENABLE_VISION_LLM=true.
        """
        # NOTE: Groq and Mistral vision APIs can be integrated here.
        # For now, return empty string to fall back to OCR.
        logger.debug("Vision LLM captioning not yet implemented; falling back to OCR.")
        return ""
