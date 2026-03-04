"""
rag/context_builder.py
=======================
Assembles the final context string from the top re-ranked chunks.

Each modality is formatted differently to maximize clarity for the LLM:
  - Text  → presented as-is
  - Table → presented as a formatted text table
  - Chart → presented with its description and values
  - Image → presented as a caption

The output is a structured context block ready to be injected into
the grounded LLM prompt.
"""

from typing import Any, Dict, List

from core.logging import get_logger
from schema.models import Modality

logger = get_logger(__name__)


class ContextBuilder:
    """
    Builds a formatted context string from re-ranked retrieval results.
    """

    def build(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Format retrieved chunks into a context string for the LLM prompt.

        Args:
            retrieved_chunks: List of chunk dicts (from Reranker).
                Each dict has: chunk_id, content, metadata, rerank_score.

        Returns:
            A formatted multi-section context string.
        """
        if not retrieved_chunks:
            return "No relevant context found in the document."

        context_sections: List[str] = []

        for idx, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk.get("metadata", {})
            modality = metadata.get("modality", "text")
            page = metadata.get("page", "?")
            section = metadata.get("section", "Unknown Section")
            content = chunk.get("content", "")

            # Format header
            header = (
                f"[Context {idx} | Page {page} | "
                f"Section: {section} | Type: {modality.upper()}]"
            )

            # Format body based on modality
            body = self._format_by_modality(modality, content, chunk)

            context_sections.append(f"{header}\n{body}")

        context_str = "\n\n" + "\n\n---\n\n".join(context_sections) + "\n"
        logger.debug(
            f"Context built from {len(retrieved_chunks)} chunks "
            f"({len(context_str)} characters total)"
        )
        return context_str

    def build_citations(self, retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract citation information from retrieved chunks.

        Returns:
            List of citation dicts: {chunk_id, page, modality, section}.
        """
        citations = []
        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})
            citations.append({
                "chunk_id": chunk.get("chunk_id", ""),
                "page": metadata.get("page", "?"),
                "modality": metadata.get("modality", "text"),
                "section": metadata.get("section", ""),
            })
        return citations

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    @staticmethod
    def _format_by_modality(
        modality: str,
        content: str,
        chunk: Dict[str, Any],
    ) -> str:
        """
        Apply modality-specific formatting to the chunk content.

        Text  → return as-is
        Table → re-render from table_data if available
        Chart → prefix with 'Chart Description:'
        Image → prefix with 'Image Caption:'
        """
        if modality == Modality.TABLE.value:
            # Try to re-render the table from structured data
            extra = chunk.get("extra_metadata") or {}
            table_data = extra.get("table_data")
            if table_data:
                return _render_table(table_data)
            return content  # fallback to text summary

        elif modality == Modality.CHART.value:
            return f"Chart Description: {content}"

        elif modality == Modality.IMAGE.value:
            return f"Image Caption: {content}"

        else:
            # TEXT modality
            return content


# ──────────────────────────────────────────────
# Module-level helper (not a method — reusable)
# ──────────────────────────────────────────────

def _render_table(table_data: Dict[str, Any]) -> str:
    """
    Render table JSON as a markdown-style table for the LLM.

    Example:
        | Quarter | Revenue | Growth |
        |---------|---------|--------|
        | Q1      | 2M      | 5%     |
    """
    headers = table_data.get("headers", [])
    rows = table_data.get("rows", [])

    if not headers:
        return str(table_data)

    col_widths = [max(len(h), 4) for h in headers]
    for row in rows:
        for i, h in enumerate(headers):
            col_widths[i] = max(col_widths[i], len(str(row.get(h, ""))))

    def fmt_row(values: List[str]) -> str:
        cells = [str(v).ljust(col_widths[i]) for i, v in enumerate(values)]
        return "| " + " | ".join(cells) + " |"

    lines = [
        fmt_row(headers),
        "|" + "|".join("-" * (w + 2) for w in col_widths) + "|",
    ]
    for row in rows:
        lines.append(fmt_row([str(row.get(h, "")) for h in headers]))

    return "\n".join(lines)
