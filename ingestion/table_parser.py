"""
ingestion/table_parser.py
=========================
Extracts tables from PDF pages using pdfplumber.
Tables are stored as structured JSON (NOT flattened into text) so that
numeric data and structure are preserved.

A plain-language summary is generated for each table so it can be
embedded and retrieved semantically.
"""

from typing import Any, Dict, List, Optional

import pdfplumber

from core.logging import get_logger
from schema.models import TableAsset

logger = get_logger(__name__)


class TableParser:
    """
    Detects and extracts tables from a PDF page using pdfplumber.
    """

    def extract_tables(
        self,
        pdf_path: str,
        page_number: int,           # 1-indexed
        document_id: str,
    ) -> List[TableAsset]:
        """
        Extract all tables from a specific page.

        Args:
            pdf_path:    Path to the PDF file.
            page_number: 1-indexed page number.
            document_id: Identifier for the parent document.

        Returns:
            List of TableAsset objects (one per detected table).
        """
        table_assets: List[TableAsset] = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                # pdfplumber pages are 0-indexed
                page = pdf.pages[page_number - 1]
                raw_tables = page.extract_tables()

                for idx, raw_table in enumerate(raw_tables):
                    if not raw_table:
                        continue

                    table_json = self._raw_table_to_json(raw_table)
                    summary = self._generate_summary(table_json)

                    table_assets.append(
                        TableAsset(
                            table_data=table_json,
                            summary=summary,
                            page=page_number,
                            document_id=document_id,
                        )
                    )
                    logger.debug(
                        f"Extracted table {idx + 1} from page {page_number} "
                        f"({len(raw_table)} rows)"
                    )

        except Exception as e:
            logger.warning(f"Table extraction failed on page {page_number}: {e}")

        return table_assets

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    @staticmethod
    def _raw_table_to_json(raw_table: List[List[Optional[str]]]) -> Dict[str, Any]:
        """
        Convert pdfplumber raw table (list of rows) into a structured dict.

        First row is treated as the header.
        Subsequent rows become records.

        Example:
            raw_table = [["Quarter", "Revenue"], ["Q1", "2M"], ["Q2", "3M"]]
            →  {
                   "headers": ["Quarter", "Revenue"],
                   "rows": [
                       {"Quarter": "Q1", "Revenue": "2M"},
                       {"Quarter": "Q2", "Revenue": "3M"},
                   ]
               }
        """
        if not raw_table:
            return {"headers": [], "rows": []}

        # Clean None values → empty string
        cleaned = [
            [cell.strip() if cell else "" for cell in row]
            for row in raw_table
        ]

        headers = cleaned[0]
        rows = []
        for row in cleaned[1:]:
            # Pad row if shorter than headers
            padded = row + [""] * (len(headers) - len(row))
            record = {headers[i]: padded[i] for i in range(len(headers))}
            rows.append(record)

        return {"headers": headers, "rows": rows}

    @staticmethod
    def _generate_summary(table_json: Dict[str, Any]) -> str:
        """
        Create a plain-text summary of the table for semantic embedding.

        Example:
            "Table with columns: Quarter, Revenue, Growth.
             Contains 4 rows of data.
             Sample values — Quarter: Q1, Revenue: 2M, Growth: 5%."
        """
        headers = table_json.get("headers", [])
        rows = table_json.get("rows", [])

        if not headers:
            return "Empty table."

        summary_parts = [
            f"Table with columns: {', '.join(headers)}.",
            f"Contains {len(rows)} rows of data.",
        ]

        # Add a sample row for context
        if rows:
            sample = rows[0]
            sample_str = ", ".join(f"{k}: {v}" for k, v in sample.items() if v)
            summary_parts.append(f"Sample values — {sample_str}.")

        return " ".join(summary_parts)
