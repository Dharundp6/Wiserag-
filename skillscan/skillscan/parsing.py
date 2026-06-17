"""Text extraction from uploaded resume files (PDF, DOCX, TXT)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def extract_text(file_path: Path | str) -> str:
    """Return plain text extracted from *file_path*.

    Supports:
      - ``.pdf``  via pypdf (falls back to pdfminer.six if available)
      - ``.docx`` via python-docx
      - ``.txt``  plain read
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(path)
    elif suffix == ".docx":
        return _extract_docx(path)
    elif suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported file type: {suffix!r}")


def _extract_pdf(path: Path) -> str:
    """Extract text from a PDF file using pypdf."""
    try:
        import pypdf  # type: ignore

        reader = pypdf.PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    except ImportError:
        pass

    # Fallback: pdfminer.six
    try:
        from pdfminer.high_level import extract_text as pdfminer_extract  # type: ignore

        return pdfminer_extract(str(path)).strip()
    except ImportError:
        raise ImportError(
            "No PDF parser found. Install pypdf or pdfminer.six."
        ) from None


def _extract_docx(path: Path) -> str:
    """Extract text from a DOCX file using python-docx."""
    try:
        import docx  # type: ignore

        doc = docx.Document(str(path))
        paragraphs = [para.text for para in doc.paragraphs]
        return "\n".join(paragraphs).strip()
    except ImportError:
        raise ImportError(
            "python-docx is required for DOCX support. Install it with: pip install python-docx"
        ) from None


def extract_text_from_bytes(data: bytes, filename: str) -> str:
    """Extract text from raw bytes given the original *filename* for extension detection."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".txt":
        return data.decode("utf-8", errors="replace").strip()

    # Write to a temp file for parsers that need a file path
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        return extract_text(tmp_path)
    finally:
        os.unlink(tmp_path)
