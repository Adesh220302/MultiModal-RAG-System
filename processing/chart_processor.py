"""
processing/chart_processor.py
==============================
Fix: chunk_id now includes a content hash to ensure uniqueness
even when multiple images/charts appear on the same page.
"""

import hashlib
from typing import List, Optional

from core.config import ENABLE_VISION_LLM, GROQ_API_KEY, GROQ_API_URL, GROQ_MODEL
from core.logging import get_logger
from schema.models import ChartAsset, ImageAsset, Chunk, Modality

logger = get_logger(__name__)


class ChartProcessor:

    def process_image_as_chart(
        self,
        asset: ImageAsset,
        image_bytes: Optional[bytes] = None,
        index: int = 0,
    ) -> Chunk:
        description = asset.caption

        if ENABLE_VISION_LLM and image_bytes:
            vision_desc = self._call_vision_llm(image_bytes)
            if vision_desc:
                description = vision_desc

        # Add index to handle multiple identical images/charts on the same page
        content_hash = hashlib.md5(description.encode()).hexdigest()[:8]
        chunk_id = f"{asset.document_id}_p{asset.page}_chart_{content_hash}_{index}"

        chunk = Chunk(
            chunk_id=chunk_id,
            content=description,
            modality=Modality.CHART,
            document_id=asset.document_id,
            page=asset.page,
            section=asset.section,
        )
        logger.debug(f"Chart processed → chunk_id={chunk_id} (page {asset.page})")
        return chunk

    def process_chart_asset(self, asset: ChartAsset, index: int = 0) -> Chunk:
        content_parts = [asset.caption]
        if asset.values:
            values_text = ", ".join(f"{k}: {v}" for k, v in asset.values.items())
            content_parts.append(f"Data values: {values_text}.")

        content = " ".join(content_parts)
        # Add index to handle multiple identical charts on the same page
        content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
        chunk_id = f"{asset.document_id}_p{asset.page}_chart_{content_hash}_{index}"

        chunk = Chunk(
            chunk_id=chunk_id,
            content=content,
            modality=Modality.CHART,
            document_id=asset.document_id,
            page=asset.page,
            section=asset.section,
            extra_metadata={"values": asset.values},
        )
        logger.debug(f"ChartAsset processed → chunk_id={chunk_id}")
        return chunk

    def process_all_charts(self, assets: List[ChartAsset]) -> List[Chunk]:
        return [self.process_chart_asset(a, index=idx) for idx, a in enumerate(assets)]

    @staticmethod
    def _call_vision_llm(image_bytes: bytes) -> str:
        logger.debug("Vision LLM chart analysis not yet implemented.")
        return ""