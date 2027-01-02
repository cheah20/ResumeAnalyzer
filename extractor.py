"""Get text out of PDF and DOCX resumes."""

from pathlib import Path

import pdfplumber
from docx import Document
from docx.table import Table

SUPPORTED_TYPES = (".pdf", ".docx")


def extract_text(path):
    """Text of a PDF or DOCX, "" if it cannot be read."""
    if not path:
        return ""
    suffix = Path(path).suffix.lower()
    try:
        if suffix == ".pdf":
            return _read_pdf(path).strip()
        if suffix == ".docx":
            return _read_docx(path).strip()
    except Exception:
        # broken files throw all sorts of errors, treat them the same
        return ""
    return ""


def _read_pdf(path):
    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _read_docx(path):
    document = Document(path)
    lines = []
    for section in document.sections:
        # contact details often sit in the page header
        lines.extend(_read_blocks(section.header))
    lines.extend(_read_blocks(document))
    return "\n".join(lines)


def _read_blocks(container):
    lines = []
    for block in container.iter_inner_content():
        if isinstance(block, Table):
            seen = set()  # merged cells repeat
            for row in block.rows:
                for cell in row.cells:
                    if cell._tc not in seen:
                        seen.add(cell._tc)
                        lines.extend(_read_blocks(cell))
        elif block.text.strip():
            lines.append(block.text)
    return lines
