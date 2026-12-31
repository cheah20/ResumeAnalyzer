"""Read the text out of a PDF or DOCX resume."""

from pathlib import Path

import pdfplumber
from docx import Document
from docx.table import Table

SUPPORTED_TYPES = (".pdf", ".docx")


def extract_text(path):
    """Return the text inside a PDF or DOCX file.

    Returns "" if nothing can be read: no path, another file type, a damaged or
    locked file, or a scanned PDF that only contains pictures.
    """
    if not path:
        return ""
    suffix = Path(path).suffix.lower()
    try:
        if suffix == ".pdf":
            return _read_pdf(path).strip()
        if suffix == ".docx":
            return _read_docx(path).strip()
    except Exception:
        # The libraries raise many different errors for damaged files.
        # All of them mean the same thing to the user: we cannot read it.
        return ""
    return ""


def _read_pdf(path):
    """Join the text of every page of a PDF."""
    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _read_docx(path):
    """Read a DOCX file: page header first, then paragraphs and tables in order."""
    document = Document(path)
    lines = []
    for section in document.sections:
        # Many resumes put the name and contact details in the page header.
        lines.extend(_read_blocks(section.header))
    lines.extend(_read_blocks(document))
    return "\n".join(lines)


def _read_blocks(container):
    """Return the text lines of a document, header or table cell.

    Tables are read cell by cell because many resume templates use them for
    layout. This function calls itself for tables inside tables.
    """
    lines = []
    for block in container.iter_inner_content():
        if isinstance(block, Table):
            seen = set()  # a merged cell is listed more than once
            for row in block.rows:
                for cell in row.cells:
                    if cell._tc not in seen:
                        seen.add(cell._tc)
                        lines.extend(_read_blocks(cell))
        elif block.text.strip():
            lines.append(block.text)
    return lines
