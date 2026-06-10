"""Text extraction from uploaded resume / job-description files.

Accepts Streamlit ``UploadedFile`` objects (or anything with ``.read()`` and a
``.name``) and returns plain text. Scanned/image-only PDFs have no embedded text
and raise ``ExtractionError`` (OCR is out of scope).
"""

from __future__ import annotations

import io
from typing import Protocol

import pdfplumber


class ExtractionError(Exception):
    """Raised when a file can't be read or contains no extractable text."""


class _Uploaded(Protocol):
    name: str

    def read(self) -> bytes: ...


def _raw_bytes(file: _Uploaded) -> bytes:
    data = file.read()
    # Streamlit UploadedFile may be read more than once across reruns; reset.
    try:
        file.seek(0)  # type: ignore[attr-defined]
    except Exception:
        pass
    if not data:
        raise ExtractionError("The uploaded file is empty.")
    return data


def extract_text_from_pdf(file: _Uploaded) -> str:
    """Extract text from a PDF upload. Raises ExtractionError if none found."""
    data = _raw_bytes(file)
    try:
        parts: list[str] = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    parts.append(text)
    except ExtractionError:
        raise
    except Exception as exc:  # pdfplumber / pdfminer parse failure
        raise ExtractionError(f"Could not read the PDF: {exc}") from exc

    joined = "\n".join(parts).strip()
    if not joined:
        raise ExtractionError(
            "No selectable text found in this PDF. It may be a scanned image — "
            "OCR is not supported. Please upload a text-based PDF."
        )
    return joined


def _extract_text_from_plain(file: _Uploaded) -> str:
    data = _raw_bytes(file)
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            text = data.decode(encoding).strip()
            if text:
                return text
        except UnicodeDecodeError:
            continue
    raise ExtractionError("Could not decode the text file.")


def extract_text_from_upload(file: _Uploaded) -> str:
    """Dispatch by file extension. Supports .pdf, .txt, .md."""
    name = (getattr(file, "name", "") or "").lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(file)
    if name.endswith((".txt", ".md")):
        return _extract_text_from_plain(file)
    raise ExtractionError(f"Unsupported file type: {name or 'unknown'}")
