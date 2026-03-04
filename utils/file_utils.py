"""
utils/file_utils.py
====================
General-purpose file handling utilities used across the system.
"""

import hashlib
import shutil
from pathlib import Path
from typing import Optional

from core.logging import get_logger

logger = get_logger(__name__)


def ensure_dir(path: str | Path) -> Path:
    """
    Create a directory (and all parents) if it does not exist.

    Args:
        path: Directory path as str or Path.

    Returns:
        The Path object of the created/existing directory.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def file_md5(path: str | Path) -> str:
    """
    Compute the MD5 hash of a file's contents.
    Useful for deduplication — don't re-ingest unchanged files.

    Args:
        path: Path to the file.

    Returns:
        Hex MD5 string.
    """
    hash_md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def copy_to_upload_dir(src_path: str | Path, upload_dir: str | Path) -> Path:
    """
    Copy a file into the system's upload directory.

    Args:
        src_path:   Source file path.
        upload_dir: Destination directory.

    Returns:
        Destination Path.
    """
    src = Path(src_path)
    dst_dir = ensure_dir(upload_dir)
    dst = dst_dir / src.name

    shutil.copy2(src, dst)
    logger.debug(f"Copied {src.name} → {dst}")
    return dst


def get_file_stem(path: str | Path) -> str:
    """
    Return the filename without its extension.

    Example:
        "reports/annual_report_2023.pdf" → "annual_report_2023"
    """
    return Path(path).stem


def is_pdf(path: str | Path) -> bool:
    """Return True if the file has a .pdf extension (case-insensitive)."""
    return Path(path).suffix.lower() == ".pdf"


def list_pdfs(directory: str | Path) -> list[Path]:
    """
    List all PDF files in a directory (non-recursive).

    Args:
        directory: Directory to scan.

    Returns:
        Sorted list of PDF file paths.
    """
    d = Path(directory)
    if not d.is_dir():
        logger.warning(f"Directory not found: {directory}")
        return []
    return sorted(d.glob("*.pdf"))
