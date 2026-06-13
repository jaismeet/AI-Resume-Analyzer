from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document
from fastapi import HTTPException, UploadFile
from PyPDF2 import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


async def extract_resume_text(upload: UploadFile) -> str:
    """Extract plain text from supported resume file formats."""
    filename = upload.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Please upload one of: {supported}.",
        )

    content = await upload.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded resume file is empty.")

    try:
        if extension == ".pdf":
            return _extract_pdf_text(content)
        if extension == ".docx":
            return _extract_docx_text(content)
        return _extract_txt_text(content)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail="Could not parse the resume file. Try exporting it again as PDF or DOCX.",
        ) from exc


def _extract_pdf_text(content: bytes) -> str:
    reader = PdfReader(BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(page.strip() for page in pages if page.strip())
    if not text:
        raise HTTPException(
            status_code=422,
            detail="No selectable text found in the PDF. Please upload a text-based PDF.",
        )
    return text


def _extract_docx_text(content: bytes) -> str:
    document = Document(BytesIO(content))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    table_cells = []
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                value = cell.text.strip()
                if value:
                    table_cells.append(value)
    text = "\n".join([*paragraphs, *table_cells]).strip()
    if not text:
        raise HTTPException(status_code=422, detail="No text found in the DOCX resume.")
    return text


def _extract_txt_text(content: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            text = content.decode(encoding).strip()
            if text:
                return text
        except UnicodeDecodeError:
            continue
    raise HTTPException(status_code=422, detail="Could not decode the TXT resume.")
