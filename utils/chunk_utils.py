"""
utils/chunk_utils.py
=====================
Utility functions for working with Chunk objects and chunk lists.
"""

from typing import Any, Dict, List

from schema.models import Chunk, Modality


def filter_chunks_by_modality(
    chunks: List[Chunk],
    modality: Modality,
) -> List[Chunk]:
    """
    Filter a list of Chunks to only those of a specific modality.

    Args:
        chunks:   Input chunk list.
        modality: The modality to keep (TEXT, TABLE, CHART, IMAGE).

    Returns:
        Filtered list.
    """
    return [c for c in chunks if c.modality == modality]


def filter_chunks_by_page(
    chunks: List[Chunk],
    page: int,
) -> List[Chunk]:
    """Return all chunks from a specific page number."""
    return [c for c in chunks if c.page == page]


def deduplicate_chunks(chunks: List[Chunk]) -> List[Chunk]:
    """
    Remove duplicate chunks based on chunk_id.
    Keeps the first occurrence.

    Args:
        chunks: Potentially duplicated chunk list.

    Returns:
        Deduplicated list preserving original order.
    """
    seen_ids: set = set()
    unique: List[Chunk] = []
    for chunk in chunks:
        if chunk.chunk_id not in seen_ids:
            seen_ids.add(chunk.chunk_id)
            unique.append(chunk)
    return unique


def chunk_to_dict(chunk: Chunk) -> Dict[str, Any]:
    """
    Serialize a Chunk to a plain dictionary (for logging or JSON output).

    Args:
        chunk: Chunk object.

    Returns:
        Dict representation.
    """
    return {
        "chunk_id": chunk.chunk_id,
        "modality": chunk.modality.value,
        "document_id": chunk.document_id,
        "page": chunk.page,
        "section": chunk.section,
        "content_preview": chunk.content[:100] + "..." if len(chunk.content) > 100 else chunk.content,
    }


def get_chunk_statistics(chunks: List[Chunk]) -> Dict[str, Any]:
    """
    Return summary statistics for a list of chunks.

    Returns:
        Dict with counts per modality and total character length.
    """
    stats: Dict[str, Any] = {
        "total": len(chunks),
        "text": 0,
        "table": 0,
        "chart": 0,
        "image": 0,
        "total_chars": 0,
        "pages_covered": set(),
    }

    for chunk in chunks:
        stats[chunk.modality.value] += 1
        stats["total_chars"] += len(chunk.content)
        stats["pages_covered"].add(chunk.page)

    stats["pages_covered"] = sorted(stats["pages_covered"])
    return stats
