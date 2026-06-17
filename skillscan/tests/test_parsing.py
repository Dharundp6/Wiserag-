"""Tests for skillscan.parsing — all offline, no network required."""

from __future__ import annotations

import io
import pytest

from skillscan.parsing import extract_text_from_bytes


# ---------------------------------------------------------------------------
# TXT extraction
# ---------------------------------------------------------------------------


def test_txt_extraction_basic():
    content = "John Doe\nSoftware Engineer\nPython, Go, Rust"
    data = content.encode("utf-8")
    result = extract_text_from_bytes(data, "resume.txt")
    assert "John Doe" in result
    assert "Software Engineer" in result


def test_txt_extraction_unicode():
    content = "Résumé: Développeur logiciel avec 5 ans d'expérience."
    data = content.encode("utf-8")
    result = extract_text_from_bytes(data, "resume.txt")
    assert "Développeur" in result


def test_txt_extraction_strips_whitespace():
    content = "   Data Scientist   "
    data = content.encode("utf-8")
    result = extract_text_from_bytes(data, "resume.txt")
    assert result == "Data Scientist"


def test_txt_empty_file():
    result = extract_text_from_bytes(b"", "empty.txt")
    assert result == ""


# ---------------------------------------------------------------------------
# DOCX extraction
# ---------------------------------------------------------------------------


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    """Create an in-memory DOCX file with the given paragraphs."""
    docx = pytest.importorskip("docx", reason="python-docx not installed")
    doc = docx.Document()
    for para in paragraphs:
        doc.add_paragraph(para)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_docx_extraction():
    data = _make_docx_bytes(["Jane Smith", "Data Analyst", "SQL, Python, Tableau"])
    result = extract_text_from_bytes(data, "resume.docx")
    assert "Jane Smith" in result
    assert "Data Analyst" in result
    assert "SQL" in result


def test_docx_extraction_multiple_paragraphs():
    paragraphs = [
        "Skills: Python, R, SAS",
        "Experience: 3 years at Acme Corp",
        "Education: BSc Statistics",
    ]
    data = _make_docx_bytes(paragraphs)
    result = extract_text_from_bytes(data, "profile.docx")
    assert "Python" in result
    assert "Acme Corp" in result
    assert "Statistics" in result


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------


def test_pdf_extraction_skipped_if_no_parser():
    """If neither pypdf nor pdfminer is installed, skip gracefully."""
    try:
        import pypdf  # noqa: F401
        has_pdf = True
    except ImportError:
        has_pdf = False

    if not has_pdf:
        pytest.skip("pypdf not installed")

    # Create a minimal PDF in memory using pypdf
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    buf = io.BytesIO()
    writer.write(buf)
    pdf_bytes = buf.getvalue()

    # Blank page yields empty or whitespace text — just check it doesn't raise
    result = extract_text_from_bytes(pdf_bytes, "blank.pdf")
    assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Unsupported format
# ---------------------------------------------------------------------------


def test_unsupported_format_raises():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text_from_bytes(b"some data", "resume.xyz")
