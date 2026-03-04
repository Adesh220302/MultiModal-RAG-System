"""
processing/text_chunker.py
==========================
Converts TextAsset objects into smaller, overlapping Chunk objects
suitable for embedding and retrieval.

Strategy:
  - Split on sentence boundaries (using simple heuristics).
  - Apply a sliding window with configurable size and overlap.
  - Preserve document hierarchy metadata (page, section, document_id).
"""

import re
import uuid
from typing import List

from core.config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_LENGTH
from core.logging import get_logger
from schema.models import TextAsset, Chunk, Modality

logger = get_logger(__name__)


class TextChunker:
    """
    Splits long text assets into overlapping semantic chunks.
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        min_chunk_length: int = MIN_CHUNK_LENGTH,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_length = min_chunk_length

    def chunk(self, asset: TextAsset) -> List[Chunk]:
        """
        Split a TextAsset into a list of Chunk objects.

        Args:
            asset: A TextAsset from the ingestion layer.

        Returns:
            List of Chunk objects.
        """
        text = self._clean_text(asset.content)

        if len(text) < self.min_chunk_length:
            logger.debug(f"Text too short to chunk (page {asset.page}), skipping.")
            return []

        # Split into sentences first, then group into chunks
        sentences = self._split_into_sentences(text)
        raw_chunks = self._group_sentences_into_chunks(sentences)

        chunks: List[Chunk] = []
        for idx, chunk_text in enumerate(raw_chunks):
            if len(chunk_text.strip()) < self.min_chunk_length:
                continue

            chunk_id = f"{asset.document_id}_p{asset.page}_tc{idx:04d}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    content=chunk_text.strip(),
                    modality=Modality.TEXT,
                    document_id=asset.document_id,
                    page=asset.page,
                    section=asset.section,
                )
            )

        logger.debug(
            f"Text page {asset.page} → {len(chunks)} chunks "
            f"(chunk_size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        return chunks

    def chunk_all(self, assets: List[TextAsset]) -> List[Chunk]:
        """Chunk a list of TextAssets."""
        all_chunks: List[Chunk] = []
        for asset in assets:
            all_chunks.extend(self.chunk(asset))
        return all_chunks

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Basic text normalization:
          - Collapse multiple blank lines to one.
          - Strip leading/trailing whitespace.
          - Remove null bytes.
        """
        text = text.replace("\x00", "")                     # null bytes
        text = re.sub(r"\n{3,}", "\n\n", text)              # excess blank lines
        text = re.sub(r"[ \t]+", " ", text)                 # collapse spaces
        return text.strip()

    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """
        Split text into sentences using punctuation heuristics.
        Handles: '. ', '! ', '? ', and newlines.
        """
        # Split on sentence-ending punctuation followed by space or newline
        parts = re.split(r"(?<=[.!?])\s+|\n", text)
        return [p.strip() for p in parts if p.strip()]

    def _group_sentences_into_chunks(self, sentences: List[str]) -> List[str]:
        """
        Group sentences into chunks of ~chunk_size characters with overlap.

        Sliding window approach:
          - Accumulate sentences until the character count exceeds chunk_size.
          - Then start a new chunk, back-tracking by chunk_overlap chars.
        """
        chunks: List[str] = []
        current_sentences: List[str] = []
        current_length = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            if current_length + sentence_len > self.chunk_size and current_sentences:
                # Save current chunk
                chunks.append(" ".join(current_sentences))

                # Apply overlap: keep sentences from the end until overlap budget
                overlap_sentences: List[str] = []
                overlap_length = 0
                for s in reversed(current_sentences):
                    if overlap_length + len(s) > self.chunk_overlap:
                        break
                    overlap_sentences.insert(0, s)
                    overlap_length += len(s)

                current_sentences = overlap_sentences
                current_length = overlap_length

            current_sentences.append(sentence)
            current_length += sentence_len

        # Don't forget the last chunk
        if current_sentences:
            chunks.append(" ".join(current_sentences))

        return chunks
