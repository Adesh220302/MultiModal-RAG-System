"""
processing/table_processor.py
==============================
Fix: chunk_id now includes a content hash to ensure uniqueness
even when multiple tables appear on the same page.
"""

import hashlib
from typing import List

from core.logging import get_logger
from schema.models import TableAsset, Chunk, Modality

logger = get_logger(__name__)


class TableProcessor:

    def process(self, asset: TableAsset, index: int = 0) -> Chunk:
        if asset.summary:
            content = asset.summary
        else:
            headers = asset.table_data.get("headers", [])
            content = f"Table with columns: {', '.join(headers)}." if headers else "Table."

        rows_text = self._table_to_text(asset.table_data)
        full_content = f"{content}\n\n{rows_text}".strip()

        # Hash content to make ID unique per table even on same page
        # Add index to handle multiple identical tables on the same page
        content_hash = hashlib.md5(full_content.encode()).hexdigest()[:8]
        chunk_id = f"{asset.document_id}_p{asset.page}_table_{content_hash}_{index}"

        chunk = Chunk(
            chunk_id=chunk_id,
            content=full_content,
            modality=Modality.TABLE,
            document_id=asset.document_id,
            page=asset.page,
            section=asset.section,
            extra_metadata={"table_data": asset.table_data},
        )

        logger.debug(
            f"Table processed → chunk_id={chunk_id} "
            f"(page {asset.page}, {len(asset.table_data.get('rows', []))} rows)"
        )
        return chunk

    def process_all(self, assets: List[TableAsset]) -> List[Chunk]:
        return [self.process(a, index=idx) for idx, a in enumerate(assets)]

    @staticmethod
    def _table_to_text(table_data: dict) -> str:
        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])

        if not headers:
            return ""

        lines = []
        header_line = " | ".join(headers)
        lines.append(header_line)
        lines.append("-" * len(header_line))

        for row in rows:
            row_line = " | ".join(str(row.get(h, "")) for h in headers)
            lines.append(row_line)

        return "\n".join(lines)